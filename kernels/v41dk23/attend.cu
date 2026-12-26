// SPDX-License-Identifier: Apache-2.0
// Window attention of a V4.1 draft layer on sm_70, one launch.
//
// All draft rows see the same keys: the 128 accepted positions before the first row and
// the rows' own keys. So one key matrix [<= 134, 512] serves every row and head, and the
// block works on eight (row, head) queries at once. The rounding points are those of
// V41DraftAttention: FP16 after the rotation, FP32 scores, FP16 probabilities, FP16 after
// the weighted sum, FP16 after the inverse rotation, then E4M3 round trip per 128 values.
#include <cuda_fp16.h>

#include <cstdint>

#include "draft.h"
#include "mma.cuh"

namespace {
using dk::kContext;
using dk::kDim;
using dk::kHeads;

constexpr float kEps = 1.0e-20f;

using dk::as_half2;
__device__ __forceinline__ float rsqrt_ftz(float a) {
  float z;
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(a));
  return z;
}
__device__ __forceinline__ float2 rotate(float2 v, float c, float s) {
  return make_float2(__fsub_rn(__fmul_rn(v.x, c), __fmul_rn(v.y, s)),
                     __fadd_rn(__fmul_rn(v.x, s), __fmul_rn(v.y, c)));
}
// E4M3 round trip with an exact power-of-two scale. In the value's own unit one step is
// 2^(max(ilogb|x|, ilogb(scale) - 6) - 3). Adding and removing a power of two with that
// ulp rounds to the step, ties to even. amax fixes the scale, so nothing clips.
__device__ __forceinline__ int trip_exponent(float amax) {
  const float t = __fmul_rn(fmaxf(amax, 1.0e-4f), 1.0f / 448.0f);
  return ((__float_as_int(t) + 0x7fffff) & 0x7f800000) - (6 << 23);
}
__device__ __forceinline__ float trip(float x, int lowest) {
  const float a = fabsf(x);
  const int e = max(__float_as_int(a) & 0x7f800000, lowest);
  const float bias = __int_as_float(e + (20 << 23));
  const float near = __fsub_rn(__fadd_rn(a, bias), bias);
  return copysignf(near, x);
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = __fadd_rn(x, __shfl_xor_sync(~0u, x, i));
  return x;
}
__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = fmaxf(x, __shfl_xor_sync(~0u, x, i));
  return x;
}

// Blocks 0..rows-1: query norm. Blocks rows..2*rows-1: key norm, rotation, round trip.
__global__ void __launch_bounds__(128)
    draft_prepare_kernel(const __grid_constant__ dk::PrepareArgs a) {
  __shared__ float part[4];
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const bool key = int(blockIdx.x) >= a.rows;
  const int row = blockIdx.x - (key ? a.rows : 0);
  if (!key) {
    constexpr int H = 1280, P = H / 256;
    const half2* x = reinterpret_cast<const half2*>(a.q + row * H) + t;
    const float2* w = reinterpret_cast<const float2*>(a.qnorm) + t;
    float2 v[P];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < P; ++i) {
      v[i] = __half22float2(__ldg(x + i * 128));
      ss = __fadd_rn(ss, __fadd_rn(__fmul_rn(v[i].x, v[i].x), __fmul_rn(v[i].y, v[i].y)));
    }
    ss = warp_sum(ss);
    if (!lane) part[warp] = ss;
    __syncthreads();
    ss = __fadd_rn(__fadd_rn(part[0], part[2]), __fadd_rn(part[1], part[3]));
    const float inv = rsqrt_ftz(__fadd_rn(ss / float(H), kEps));
#pragma unroll
    for (int i = 0; i < P; ++i) {
      const float2 n = __ldg(w + i * 128);
      reinterpret_cast<half2*>(a.qout + row * H)[t + i * 128] =
          __floats2half2_rn(__fmul_rn(__fmul_rn(v[i].x, inv), n.x),
                            __fmul_rn(__fmul_rn(v[i].y, inv), n.y));
    }
    return;
  }
  float2 v[2];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    v[i] = __half22float2(
        __ldg(reinterpret_cast<const half2*>(a.kv + row * kDim) + t + i * 128));
    ss = __fadd_rn(ss, __fadd_rn(__fmul_rn(v[i].x, v[i].x), __fmul_rn(v[i].y, v[i].y)));
  }
  ss = warp_sum(ss);
  if (!lane) part[warp] = ss;
  __syncthreads();
  ss = __fadd_rn(__fadd_rn(part[0], part[2]), __fadd_rn(part[1], part[3]));
  const float inv = rsqrt_ftz(__fadd_rn(ss / float(kDim), kEps));
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float2 n = __ldg(reinterpret_cast<const float2*>(a.knorm) + t + i * 128);
    v[i] = __half22float2(__floats2half2_rn(__fmul_rn(__fmul_rn(v[i].x, inv), n.x),
                                            __fmul_rn(__fmul_rn(v[i].y, inv), n.y)));
  }
  // Pairs 224..255 rotate: warp 3 of the second half.
  if (warp == 3) {
    const int64_t pos = a.positions[row];
    float c, s;
    if (pos < a.length) {
      c = __ldg(a.table + pos * 64 + lane);
      s = __ldg(a.table + pos * 64 + 32 + lane);
    } else {
      const float angle = __fmul_rn(float(pos), __ldg(a.table + a.length * 64 + lane));
      c = cosf(angle);
      s = sinf(angle);
    }
    a.cs[row * 64 + lane] = c;
    a.cs[row * 64 + 32 + lane] = s;
    v[1] = __half22float2(
        [](float2 f) { return __floats2half2_rn(f.x, f.y); }(rotate(v[1], c, s)));
  }
  __syncthreads();
  // Two warps hold one group of 128 values.
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float m = warp_max(fmaxf(fabsf(v[i].x), fabsf(v[i].y)));
    if (!lane) part[warp] = m;
    __syncthreads();
    const int lowest = trip_exponent(fmaxf(part[warp & 2], part[(warp & 2) + 1]));
    reinterpret_cast<half2*>(a.kout + row * kDim)[t + i * 128] =
        __floats2half2_rn(trip(v[i].x, lowest), trip(v[i].y, lowest));
    __syncthreads();
  }
}

// 640 threads: twenty warps. A warp takes a quarter of the 512 dimensions for 32 keys.
constexpr int kSeg = 4, kKeyWarps = 5, kWarps = kSeg * kKeyWarps;
constexpr int kKeys = kKeyWarps * 32, kSteps = kDim / kSeg / 8;
constexpr int kPvWarps = kDim / 32;

__global__ void __launch_bounds__(kWarps * 32, 1)
    draft_attend_kernel(const __grid_constant__ dk::AttendArgs a) {
  __shared__ float score[kSeg][8][kKeys];
  __shared__ half prob[8][kKeys];
  __shared__ float share[8][kKeyWarps];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int token = blockIdx.x / 2, head0 = (blockIdx.x & 1) * 8;
  const int r = (lane & 3) + (lane >> 4) * 4;
  const int keys = kContext + a.rows;
  const bool query_live = a.valid[token];

  // A key's row, or null when the drafter may not see it.
  __shared__ const half* key_row[kKeys];
  if (t < kKeys) {
    const half* row = nullptr;
    if (t < kContext) {
      const int at = int(a.positions[0]) - kContext + t;
      if (at >= 0) {
        const int in = __ldg(a.table + at / a.block);
        if (in >= 0) row = a.cache + in * a.stride + size_t(at % a.block) * kDim;
      }
    } else if (t < keys && a.valid[t - kContext]) {
      row = a.kv + (t - kContext) * kDim;
    }
    key_row[t] = row;
  }
  __syncthreads();
  {
    const int seg = warp % kSeg, group = warp / kSeg;
    const int k = group * 32 + r + ((lane >> 2) & 3) * 8;
    const half* key = key_row[k];
    const uint4* kp = reinterpret_cast<const uint4*>(key + seg * (kDim / kSeg));
    const half* qr = a.q + (size_t(token) * kHeads + head0 + r) * kDim;
    const uint4* qp = reinterpret_cast<const uint4*>(qr + seg * (kDim / kSeg));
    // Four 8-wide steps are read while the four before them are multiplied.
    constexpr int Ahead = 4;
    struct Piece {
      uint4 k, q;
    } now[Ahead], later[Ahead];
    auto fetch = [&](Piece& p, int i) {
      p.q = __ldg(qp + i);
      p.k = key ? __ldg(kp + i) : make_uint4(0, 0, 0, 0);
    };
#pragma unroll
    for (int i = 0; i < Ahead; ++i) fetch(now[i], i);
    float c[8] = {};
#pragma unroll 1
    for (int base = 0; base < kSteps; base += Ahead) {
      if (base + Ahead < kSteps) {
#pragma unroll
        for (int i = 0; i < Ahead; ++i) fetch(later[i], base + Ahead + i);
      }
#pragma unroll
      for (int i = 0; i < Ahead; ++i) {
        uint32_t w[4] = {now[i].q.x, now[i].q.y, now[i].q.z, now[i].q.w};
        if (seg == kSeg - 1 && base >= kSteps / 2) {
          // Dimensions 448..511 of the query turn by the row's angle.
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float* cs = a.cs + token * 64 + (base + i - kSteps / 2) * 4 + j;
            const float2 v =
                rotate(__half22float2(as_half2(w[j])), __ldg(cs), __ldg(cs + 32));
            w[j] = dk::as_bits(__floats2half2_rn(v.x, v.y));
          }
        }
        DK_MMA(c, w[0], w[1], now[i].k.x, now[i].k.y);
        DK_MMA(c, w[2], w[3], now[i].k.z, now[i].k.w);
        now[i] = later[i];
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
      score[seg][dk::frag_row(lane, i)][group * 32 + dk::frag_col(lane, i)] = c[i];
  }
  __syncthreads();
  // Forty pieces of (query, 32 keys), two a warp.
  float e[2], top[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int piece = warp + p * kWarps, q = piece / kKeyWarps, g = piece % kKeyWarps;
    const int k = g * 32 + lane;
    float s = __fadd_rn(__fadd_rn(__fadd_rn(score[0][q][k], score[1][q][k]),
                                  score[2][q][k]),
                        score[3][q][k]);
    s = __fmul_rn(s, 0.04419417382415922f);
    const bool seen = query_live && key_row[k] != nullptr;
    e[p] = seen ? s : -INFINITY;
    top[p] = warp_max(e[p]);
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int piece = warp + p * kWarps;
    if (!lane) share[piece / kKeyWarps][piece % kKeyWarps] = top[p];
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int q = (warp + p * kWarps) / kKeyWarps;
    float m = __ldg(a.sink + head0 + q);
#pragma unroll
    for (int g = 0; g < kKeyWarps; ++g) m = fmaxf(m, share[q][g]);
    top[p] = m;
    e[p] = expf(__fsub_rn(e[p], m));
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int piece = warp + p * kWarps;
    const float s = warp_sum(e[p]);
    if (!lane) share[piece / kKeyWarps][piece % kKeyWarps] = s;
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int piece = warp + p * kWarps, q = piece / kKeyWarps, g = piece % kKeyWarps;
    float sum = share[q][0];
#pragma unroll
    for (int i = 1; i < kKeyWarps; ++i) sum = __fadd_rn(sum, share[q][i]);
    sum = __fadd_rn(sum, expf(__fsub_rn(__ldg(a.sink + head0 + q), top[p])));
    prob[q][g * 32 + lane] = __float2half_rn(e[p] / sum);
  }
  __syncthreads();
  constexpr int Quads = (kContext + 8) / 4;
  __shared__ float peak[kPvWarps][8];
  const bool sums = warp < kPvWarps;
  float2 v[4];
  if (sums) {  // every thread of the block meets at the one barrier below
    // Weighted sum: 32 columns a warp, keys four at a time in ascending order.
    float c[8] = {};
    {
      const int col = warp * 32 + ((lane >> 2) & 3) * 8 + (lane >> 4) * 4;
      constexpr int Ahead = 8;
      auto fetch = [&](int i) {
        const half* key = i < Quads ? key_row[i * 4 + (lane & 3)] : nullptr;
        return key ? __ldg(reinterpret_cast<const uint2*>(key + col)) : make_uint2(0, 0);
      };
      uint2 now[Ahead];
#pragma unroll
      for (int i = 0; i < Ahead; ++i) now[i] = fetch(i);
#pragma unroll 1
      for (int base = 0; base < Quads; base += Ahead) {
        uint2 later[Ahead];
#pragma unroll
        for (int i = 0; i < Ahead; ++i) later[i] = fetch(base + Ahead + i);
#pragma unroll
        for (int i = 0; i < Ahead; ++i) {
          if (base + i < Quads) {
            const uint2 p = *reinterpret_cast<const uint2*>(&prob[r][(base + i) * 4]);
            DK_MMA_RR(c, p.x, p.y, now[i].x, now[i].y);
          }
          now[i] = later[i];
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] = __half22float2(__floats2half2_rn(c[2 * i], c[2 * i + 1]));
    if (warp >= kPvWarps - 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int pair = (warp - (kPvWarps - 2)) * 16 + dk::frag_col(lane, 2 * i) / 2;
        const float* cs = a.cs + token * 64 + pair;
        // 0 - s, as the server writes it: at position 0 the sine stays +0.
        const float2 u = rotate(v[i], __ldg(cs), __fsub_rn(0.f, __ldg(cs + 32)));
        v[i] = __half22float2(__floats2half2_rn(u.x, u.y));
      }
    }
    // Largest value of each query's 128-wide group: four warps share a group. A lane holds
    // rows (lane & 1) + (i & 2) + 4 * (lane >> 4), so lanes that differ in bits 1..3 share.
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float m = fmaxf(fmaxf(fabsf(v[h].x), fabsf(v[h].y)),
                      fmaxf(fabsf(v[h + 2].x), fabsf(v[h + 2].y)));
#pragma unroll
      for (int i = 2; i <= 8; i <<= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, i));
      if ((lane & 14) == 0) peak[warp][(lane & 1) + h * 2 + (lane >> 4) * 4] = m;
    }
  }
  __syncthreads();
  if (!sums) return;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = dk::frag_row(lane, 2 * i), g = warp & ~3;
    const int lowest = trip_exponent(fmaxf(fmaxf(peak[g][row], peak[g + 1][row]),
                                           fmaxf(peak[g + 2][row], peak[g + 3][row])));
    const int col = warp * 32 + dk::frag_col(lane, 2 * i);
    *reinterpret_cast<half2*>(a.out + (size_t(token) * kHeads + head0 + row) * kDim + col) =
        __floats2half2_rn(trip(v[i].x, lowest), trip(v[i].y, lowest));
  }
}
}  // namespace

void dk::draft_prepare(const PrepareArgs& a, cudaStream_t stream) {
  draft_prepare_kernel<<<2 * a.rows, 128, 0, stream>>>(a);
}
void dk::draft_attend(const AttendArgs& a, cudaStream_t stream) {
  draft_attend_kernel<<<2 * a.rows, kWarps * 32, 0, stream>>>(a);
}
