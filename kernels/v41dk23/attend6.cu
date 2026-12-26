// SPDX-License-Identifier: Apache-2.0
// A target layer's attention for the six rows of a round, in one launch: from the rotated
// queries and the keys' numbers to the quantized output that the output projection reads.
//
// It stands for tile_keys, qk6, _sink_softmax, pv6 and
// _astra_inverse_qdq. Those five gather each row's 640 keys as FP16 in memory, 3.75 MiB, and
// read them twice. Here a lane reads its own key as it is stored, 4 bits a value, and expands
// it between two tensor-core steps. The packed row format, decode4, expand and e4_scale are
// those of tiles.cu.
//
// The bytes are the same because every order is: both products run over their inner index in
// steps of four, ascending, in one chain; the softmax adds eight neighbours in a thread, then
// lanes 16, 8, 4, 2, 1 apart, then the groups of 256 keys as (0 + 2) + 1, with the
// instructions of the server's program; every FP16 rounding is where it was.
//
// 60 blocks, ten a row. Each forms the scores of 64 keys. The first eight then wait for the
// other scores of their row and form 128 output columns of eight heads. All 60 fit on the 80
// SMs at once, so a block that waits never keeps another out.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "draft.h"
#include "mma.cuh"

namespace {
constexpr int Heads = 16, Dim = 512, Rows = 6;
constexpr int Near = 128, Far = 512, Keys = Near + Far;  // the window, then the chosen keys
constexpr int Slices = 10, Slice = Keys / Slices;
constexpr int Outs = 8, Out = 128, Half = Heads / 2;  // two halves of the heads, four of 128
constexpr int Threads = 256, Warps = Threads / 32, Work = 4;
constexpr int Packed = 288, Stage = 80;  // a key's bytes; its part of 128 values, scales as FP16
constexpr float Scale = 0.04419417382415922f;  // 512 ** -0.5
constexpr float ToLog2 = 1.4426950216293335f;  // 0x3fb8aa3b, as in the server's program

using Args = dk::Attend6Args;

__device__ __forceinline__ float expo(float a) {
  float z;
  asm("ex2.approx.f32 %0,%1;" : "=f"(z) : "f"(__fmul_rn(a, ToLog2)));
  return z;
}
__device__ __forceinline__ float div_full(float a, float b) {
  float z;
  asm("div.full.f32 %0,%1,%2;" : "=f"(z) : "f"(a), "f"(b));
  return z;
}
__device__ __forceinline__ float add(float a, float b) { return __fadd_rn(a, b); }

// Four FP4 codes, low nibble first, as the high bytes of four FP16 numbers.
__device__ __forceinline__ unsigned decode4(unsigned q) {
  const unsigned mag = __byte_perm(0x3e3c3800u, 0x46444240u, q & 0x7777u);
  return mag | __byte_perm(0, 0x80808080u, (q >> 1) & 0x4444u);
}
__device__ __forceinline__ uint2 expand4(unsigned q, half2 scale) {
  const unsigned a = decode4(q);
  const unsigned lo = __byte_perm(0, a, 0x5040), hi = __byte_perm(0, a, 0x7060);
  return make_uint2(dk::as_bits(__hmul2(dk::as_half2(lo), scale)),
                    dk::as_bits(__hmul2(dk::as_half2(hi), scale)));
}
__device__ __forceinline__ half e4_scale(unsigned b) {
  const unsigned v = b & 127;
  return v == 127 ? __ushort_as_half(0x7fff)
                  : __hmul(__ushort_as_half(v << 7), __ushort_as_half(0x5c00));
}
__device__ __forceinline__ half2 twice(half h) { return __halves2half2(h, h); }

// A key the row may see, or null.
__device__ __forceinline__ const half* near_key(const Args& a, int row, int k) {
  const int p = int(a.positions[row]), start = int(a.positions[0]), at = p - (Near - 1) + k;
  if (!(a.valid[row] && at >= 0 && at - start < Rows)) return nullptr;
  return at >= start ? a.values + (at - start) * Dim : a.ring + (at & 255) * Dim;
}
__device__ __forceinline__ const uint8_t* far_key(const Args& a, int row, int k) {
  const int r = __ldg(a.topk + row * Far + k);
  const int seen = (int(a.positions[row]) + 1) >> (a.ratio - 1);
  if (!(a.valid[row] && r >= 0 && r < seen)) return nullptr;
  return a.hot + size_t(r & (a.rows - 1)) * Packed;
}

// Scores of one warp: eight heads, 32 keys, one chain over the 512 values. Four pieces of 32
// values are on their way while one is multiplied.
__device__ __forceinline__ void near_scores(float (&c)[8], const half* q, const half* key) {
  struct Piece {
    uint4 q[4], k[4];
  } p[4];
  auto fetch = [&](Piece& to, int i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      to.q[j] = __ldg(reinterpret_cast<const uint4*>(q) + i * 4 + j);
      to.k[j] = key ? __ldg(reinterpret_cast<const uint4*>(key) + i * 4 + j) : make_uint4(0, 0, 0, 0);
    }
  };
#pragma unroll
  for (int i = 0; i < 4; ++i) fetch(p[i], i);
#pragma unroll 1
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 x = p[i].q[j], k = p[i].k[j];
        DK_MMA(c, x.x, x.y, k.x, k.y);
        DK_MMA(c, x.z, x.w, k.z, k.w);
      }
      if (m < 3) fetch(p[i], m * 4 + 4 + i);
    }
  }
}
__device__ __forceinline__ void far_scores(float (&c)[8], const half* q, const uint8_t* key) {
  struct Piece {
    uint4 q[4], code;
    unsigned scale;
  } p[4];
  auto fetch = [&](Piece& to, int i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) to.q[j] = __ldg(reinterpret_cast<const uint4*>(q) + i * 4 + j);
    to.code = make_uint4(0, 0, 0, 0), to.scale = 0;
    if (key) {
      to.code = __ldg(reinterpret_cast<const uint4*>(key) + i);
      to.scale = __ldg(reinterpret_cast<const uint16_t*>(key + 256) + i);
    }
  };
#pragma unroll
  for (int i = 0; i < 4; ++i) fetch(p[i], i);
#pragma unroll 1
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const unsigned w[4] = {p[i].code.x, p[i].code.y, p[i].code.z, p[i].code.w};
      const half2 scale[2] = {twice(e4_scale(p[i].scale)), twice(e4_scale(p[i].scale >> 8))};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 x = p[i].q[j];
        const uint2 lo = expand4(w[j], scale[j >> 1]), hi = expand4(w[j] >> 16, scale[j >> 1]);
        DK_MMA(c, x.x, x.y, lo.x, lo.y);
        DK_MMA(c, x.z, x.w, hi.x, hi.y);
      }
      if (m < 3) fetch(p[i], m * 4 + 4 + i);
    }
  }
}

// The four warps that do not multiply bring this block's 128 values of the 512 chosen keys
// for the second product: 64 bytes of codes and eight scales a key.
__device__ __forceinline__ void bring(const Args& a, int row, int part, uint8_t* stage) {
  const int u = threadIdx.x & 127;
  uint4 code[16];
  uint2 scale[4];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const uint8_t* key = far_key(a, row, i * 32 + (u >> 2));
    code[i] = key ? __ldg(reinterpret_cast<const uint4*>(key) + part * 4 + (u & 3)) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint8_t* key = far_key(a, row, i * 128 + u);
    scale[i] = key ? __ldg(reinterpret_cast<const uint2*>(key + 256) + part) : make_uint2(0, 0);
  }
#pragma unroll
  for (int i = 0; i < 16; ++i)
    reinterpret_cast<uint4*>(stage + (i * 32 + (u >> 2)) * Stage)[u & 3] = code[i];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    half h[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) h[j] = e4_scale((j < 4 ? scale[i].x : scale[i].y) >> (j % 4 * 8));
    uint4 v;
    v.x = dk::as_bits(__halves2half2(h[0], h[1])), v.y = dk::as_bits(__halves2half2(h[2], h[3]));
    v.z = dk::as_bits(__halves2half2(h[4], h[5])), v.w = dk::as_bits(__halves2half2(h[6], h[7]));
    *reinterpret_cast<uint4*>(stage + (i * 128 + u) * Stage + 64) = v;
  }
}

template <int Top, bool Max>
__device__ __forceinline__ float over(float x) {
#pragma unroll
  for (int i = Top; i; i >>= 1) {
    const float y = __shfl_xor_sync(~0u, x, i);
    x = Max ? fmaxf(x, y) : add(x, y);
  }
  return x;
}

// Probabilities of eight heads. A thread holds eight neighbouring keys; lane = that group's
// number modulo 32. Rounds 0 and 1 take keys 0..511, round 2 the last 128 of two heads.
__device__ __forceinline__ void probabilities(const Args& a, int row, int head0, half* prob,
                                              float (*part)[3]) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  struct Job {
    int head, third, group;
  } job[3];
  float e[3][8];
#pragma unroll
  for (int r = 0; r < 2; ++r) job[r] = {(warp + r * Warps) >> 1, warp & 1, (warp & 1) * 32 + lane};
  job[2] = {warp * 2 + (lane >> 4), 2, 64 + (lane & 15)};
  const bool last = warp < Half / 2;
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    const float4* s = reinterpret_cast<const float4*>(
        a.scores + (size_t(row * Heads + head0) + job[r].head) * Keys + job[r].group * 8);
    float4 v[2] = {make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0)};
    if (r < 2 || last) v[0] = __ldcg(s), v[1] = __ldcg(s + 1);
#pragma unroll
    for (int i = 0; i < 2; ++i)
      e[r][i * 4] = v[i].x, e[r][i * 4 + 1] = v[i].y, e[r][i * 4 + 2] = v[i].z, e[r][i * 4 + 3] = v[i].w;
  }
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    float m = e[r][0];
#pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, e[r][i]);
    m = r < 2 ? over<16, true>(m) : over<8, true>(m);
    if ((r < 2 || last) && !(lane & (r < 2 ? 31 : 15))) part[job[r].head][job[r].third] = m;
  }
  __syncthreads();
  float peak[3];
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    if (r == 2 && !last) break;
    const float* m = part[job[r].head];
    peak[r] = fmaxf(fmaxf(fmaxf(m[0], m[2]), m[1]), __ldg(a.sink + head0 + job[r].head));
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      e[r][i] = expo(__fsub_rn(e[r][i], peak[r]));
      sum = i ? add(sum, e[r][i]) : e[r][0];
    }
    sum = r < 2 ? over<16, false>(sum) : over<8, false>(sum);
    if ((r < 2 || last) && !(lane & (r < 2 ? 31 : 15))) part[job[r].head][job[r].third] = sum;
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    if (r == 2 && !last) break;
    const float* s = part[job[r].head];
    const float z = __ldg(a.sink + head0 + job[r].head);
    const float total = add(add(add(s[0], s[2]), s[1]), expo(__fsub_rn(z, peak[r])));
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      w[i] = dk::as_bits(__floats2half2_rn(div_full(e[r][2 * i], total), div_full(e[r][2 * i + 1], total)));
    *reinterpret_cast<uint4*>(prob + job[r].head * Keys + job[r].group * 8) = make_uint4(w[0], w[1], w[2], w[3]);
  }
  __syncthreads();
}

__device__ __forceinline__ float2 rotate(float2 v, float c, float s) {
  return make_float2(__fsub_rn(__fmul_rn(v.x, c), __fmul_rn(v.y, s)),
                     __fadd_rn(__fmul_rn(v.x, s), __fmul_rn(v.y, c)));
}
// E4M3 round trip with an exact power-of-two scale, as astra_rope._qdq_groups.
__device__ __forceinline__ int trip_exponent(float amax) {
  const float t = __fmul_rn(fmaxf(amax, 1.0e-4f), 1.0f / 448.0f);
  return ((__float_as_int(t) + 0x7fffff) & 0x7f800000) - (6 << 23);
}
__device__ __forceinline__ float trip(float x, int lowest) {
  const float a = fabsf(x);
  const int e = max(__float_as_int(a) & 0x7f800000, lowest);
  const float bias = __int_as_float(e + (20 << 23));
  return copysignf(__fsub_rn(__fadd_rn(a, bias), bias), x);
}

// Eight heads by 32 columns, one chain over the 640 keys.
__device__ __forceinline__ void values(const Args& a, int row, int part, const half* prob,
                                       const uint8_t* stage, float (&c)[8]) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int k = lane & 3, col = warp * 32 + ((lane >> 2) & 3) * 8 + (lane >> 4) * 4;
  const uint2* p = reinterpret_cast<const uint2*>(prob + (k + (lane >> 4) * 4) * Keys);
  constexpr int Ahead = 8;
  auto fetch = [&](int i) {
    const half* key = near_key(a, row, i * 4 + k);
    return key ? __ldg(reinterpret_cast<const uint2*>(key + part * Out + col)) : make_uint2(0, 0);
  };
  uint2 b[Ahead];
#pragma unroll
  for (int i = 0; i < Ahead; ++i) b[i] = fetch(i);
#pragma unroll 1
  for (int m = 0; m < Near / 4; m += Ahead) {
#pragma unroll
    for (int i = 0; i < Ahead; ++i) {
      const uint2 w = p[m + i];
      DK_MMA_RR(c, w.x, w.y, b[i].x, b[i].y);
      if (m + Ahead < Near / 4) b[i] = fetch(m + Ahead + i);
    }
  }
  p += Near / 4;
  const uint8_t* s = stage + k * Stage;
#pragma unroll 1
  for (int m = 0; m < Far / 4; m += Ahead) {
#pragma unroll
    for (int i = 0; i < Ahead; ++i) {
      const uint8_t* at = s + i * 4 * Stage;
      const unsigned code = *reinterpret_cast<const uint16_t*>(at + col / 2);
      const half scale = *reinterpret_cast<const half*>(at + 64 + col / 16 * 2);
      b[i] = expand4(code, twice(scale));
    }
#pragma unroll
    for (int i = 0; i < Ahead; ++i) {
      const uint2 w = p[m + i];
      DK_MMA_RR(c, w.x, w.y, b[i].x, b[i].y);
    }
    s += Ahead * 4 * Stage;
  }
}

constexpr int SharedBytes = Far * Stage + Half * Keys * sizeof(half);

__global__ void __launch_bounds__(Threads, 1) attend6_kernel(const __grid_constant__ Args a) {
  extern __shared__ __align__(16) uint8_t shared[];
  __shared__ bool kept[Slice];
  __shared__ float part[Half][3], peak[Work][Half];
  uint8_t* stage = shared;
  half* prob = reinterpret_cast<half*>(shared + Far * Stage);
  float* score = reinterpret_cast<float*>(prob);  // [16, 64], before the probabilities
  static_assert(Heads * Slice * sizeof(float) <= Half * Keys * sizeof(half));
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int row = blockIdx.x / Slices, slice = blockIdx.x % Slices;
  const int out = slice & 3, head0 = (slice >> 2) * Half;  // of the first eight blocks
  const bool second = slice < Outs, work = warp < Work;

  if (work) {
    const int r = (lane & 3) + (lane >> 4) * 4, half0 = (warp >> 1) * Half;
    const int key = (warp & 1) * 32 + ((lane >> 2) & 3) * 8 + r;
    const half* q = a.q + (size_t(row) * Heads + half0 + r) * Dim;
    float c[8] = {};
    bool seen;
    if (slice < Near / Slice) {
      const half* at = near_key(a, row, slice * Slice + key);
      near_scores(c, q, at);
      seen = at != nullptr;
    } else {
      const uint8_t* at = far_key(a, row, slice * Slice + key - Near);
      far_scores(c, q, at);
      seen = at != nullptr;
    }
    if (!half0) kept[key] = seen;
#pragma unroll
    for (int i = 0; i < 8; i += 2)
      *reinterpret_cast<float2*>(score + (half0 + dk::frag_row(lane, i)) * Slice + (warp & 1) * 32 +
                                 dk::frag_col(lane, i)) = make_float2(c[i], c[i + 1]);
  } else if (second) {
    bring(a, row, out, stage);
  }
  __syncthreads();
  {
    const int head = t >> 4, k = (t & 15) * 4;
    const float4 v = *reinterpret_cast<const float4*>(score + head * Slice + k);
    float s[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = kept[k + i] ? __fmul_rn(Scale, s[i]) : -INFINITY;
    *reinterpret_cast<float4*>(a.scores + (size_t(row) * Heads + head) * Keys + slice * Slice + k) =
        make_float4(s[0], s[1], s[2], s[3]);
  }
  __threadfence();
  __syncthreads();
  // A row's counter: ten arrivals, then one by each of the eight that saw them, and it is
  // zero again for the next launch. None of the eight counts before it has seen ten.
  unsigned* arrived = a.arrived + row;
  if (!t) atomicInc(arrived, Slices + Outs - 1);
  if (!second) {
    // The window ring takes the row's own key. Its place held position - 256, which no row
    // of this round sees.
    if (a.insert && slice == Outs && t < Dim / 8) {
      const int64_t p = a.positions[row];
      if (a.valid[row] && p >= 0)
        reinterpret_cast<uint4*>(a.ring + (p & 255) * Dim)[t] =
            __ldg(reinterpret_cast<const uint4*>(a.values + row * Dim) + t);
    }
    return;
  }
  if (!t) {
    while (*const_cast<const volatile unsigned*>(arrived) < Slices) {
    }
    __threadfence();
    atomicInc(arrived, Slices + Outs - 1);
  }
  __syncthreads();
  probabilities(a, row, head0, prob, part);

  float2 v[4];
  if (work) {  // every thread of the block meets at the one barrier below
    float c[8] = {};
    values(a, row, out, prob, stage, c);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __half22float2(__floats2half2_rn(c[2 * i], c[2 * i + 1]));
    if (out == 3 && warp >= 2) {  // columns 448..511 turn back
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float* cs = a.angles + row * 64 + (warp - 2) * 16 + dk::frag_col(lane, 2 * i) / 2;
        // 0 - s, as the server writes it: at position 0 the sine stays +0.
        const float2 u = rotate(v[i], __ldg(cs), __fsub_rn(0.f, __ldg(cs + 32)));
        v[i] = __half22float2(__floats2half2_rn(u.x, u.y));
      }
    }
    // A lane holds rows (lane & 1) + (i & 2) + 4 * (lane >> 4): lanes that differ in bits 1
    // to 3 share them.
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float m = fmaxf(fmaxf(fabsf(v[h].x), fabsf(v[h].y)), fmaxf(fabsf(v[h + 2].x), fabsf(v[h + 2].y)));
#pragma unroll
      for (int i = 2; i <= 8; i <<= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, i));
      if (!(lane & 14)) peak[warp][(lane & 1) + h * 2 + (lane >> 4) * 4] = m;
    }
  }
  __syncthreads();
  if (!work) return;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = dk::frag_row(lane, 2 * i);
    const int lowest = trip_exponent(fmaxf(fmaxf(peak[0][r], peak[1][r]), fmaxf(peak[2][r], peak[3][r])));
    const int col = out * Out + warp * 32 + dk::frag_col(lane, 2 * i);
    *reinterpret_cast<half2*>(a.out + (size_t(row) * Heads + head0 + r) * Dim + col) =
        __floats2half2_rn(trip(v[i].x, lowest), trip(v[i].y, lowest));
  }
}
}  // namespace

void dk::attend6(const Attend6Args& a, cudaStream_t stream) {
  static const cudaError_t room = cudaFuncSetAttribute(
      attend6_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes);
  if (room == cudaSuccess) attend6_kernel<<<Rows * Slices, Threads, SharedBytes, stream>>>(a);
}
