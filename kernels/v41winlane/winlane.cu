// SPDX-License-Identifier: Apache-2.0
// The attention of a prompt step's rows over their 128 window keys alone, in one launch (DeepSeek-V4.1 on SM70: layers 0 and 1, which pick no keys), and the
// shared expert's SwiGLU on gate and up as their joined product leaves them.
//
// attend: a block has one query of 16 heads of 512. It turns the query (step_rope._turn), multiplies it with the keys, makes the soft-max, multiplies the
// values, turns the answer back and rounds it (astra_rope._astra_inverse_qdq). The lanes, the turn and the rounding are those of v41pf25_attn (ATTN_LANE).
// Same numbers as today's launches, bit for bit:
//   scores: one FP32 chain a (head, key) over the 512 numbers, four a step, from +0;
//   soft-max: attention_ops._sink_softmax at 128 keys, one key a thread: 32 lanes 16, 8, 4, 2, 1 apart, then (warp 0 + warp 2) + (warp 1 + warp 3);
//   values: one FP32 chain a (head, column) over the 128 key slots, four a step, from +0, rounded once to FP16.
//
// mma.m8n8k4 (PTX ISA 9.7.15.4.1): lanes 4 g + 0..3 and 16 + 4 g + 0..3 form group g. A by rows: lane gives row a = (l & 3) + 4 (l >> 4).
// B by columns: the lane gives column a. B by rows: the lane gives row l & 3, columns 0..3 (l < 16) or 4..7. C: rows (l & 1) + (i & 2) + 4 (l >> 4),
// columns (i & 4) + (l & 2) + (i & 1).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#ifndef BREAK  // 1 to 8: builds that must fail the test
#define BREAK 0
#endif

#ifndef BLOCKS
#define BLOCKS 4  // queries of a unit at a time
#endif

namespace {
constexpr int Heads = 16, Dim = 512, Window = 128, Ring = 256, Turned = 64, Inner = 576;

struct Step {
  const uint4* q;        // FP16 [tokens, 16, 512], not turned yet
  const float4* angles;  // [tokens, 64]: 32 cosines, 32 sines of the row's position
  const half* before;    // the keys of earlier steps: a ring FP16 [256, 512], or with a table the paged cache, this step's rows in it too
  const half* values;    // FP16 [tokens, 512]: this step's own keys; not read with a table
  const int* table;      // pages of the cache, -1: none; nullptr: a ring
  const int64_t* pos;    // consecutive
  const bool* valid;
  const float* sink;
  int tokens, page, apart;  // page: positions of a page; apart: rows from page to page
};
// Which row slot k of query t reads; -1: none, zeros. Under 256 (or any with a table): a row of `before`; else row - 256 of this step.
__device__ __forceinline__ int slot(const Step& s, int t, int k) {
  const int p = int(__ldg(s.pos + t)), start = int(__ldg(s.pos)), at = p - Window + 1 + k;
  if (!__ldg(reinterpret_cast<const uint8_t*>(s.valid) + t) || at < 0) return -1;
  if (s.table) {
    const int whole = at / s.page, page = __ldg(s.table + whole), rest = at - whole * s.page;
    return page < 0 ? -1 : page * s.apart + (BREAK == 7 && k == 77 ? rest ^ 1 : rest);
  }
  if (at - start >= s.tokens) return -1;
  return (BREAK == 6 ? at > start : at >= start) ? at - start + Ring : at & (Ring - 1);
}
__device__ __forceinline__ const uint4* row_of(const Step& s, int id) {
  if (id < 0) id = 0;
  return reinterpret_cast<const uint4*>(s.table || id < Ring ? s.before + int64_t(id) * Dim : s.values + int64_t(id - Ring) * Dim);
}

#ifdef SIM  // tests/v41_cut: this source on the CPU
inline void mma_rc(float (&v)[8], unsigned a, unsigned b, unsigned c, unsigned d) { sim_mma<true>(v, a, b, c, d); }
inline void mma_rr(float (&v)[8], unsigned a, unsigned b, unsigned c, unsigned d) { sim_mma<false>(v, a, b, c, d); }
inline float ex2(float x) { return exp2f(x); }
inline float over(float a, float b) { return a / b; }
#else
__device__ __forceinline__ void mma_rc(float (&v)[8], unsigned a, unsigned b, unsigned c, unsigned d) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
      : "r"(a), "r"(b), "r"(c), "r"(d));
}
__device__ __forceinline__ void mma_rr(float (&v)[8], unsigned a, unsigned b, unsigned c, unsigned d) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
      : "r"(a), "r"(b), "r"(c), "r"(d));
}
__device__ __forceinline__ float ex2(float x) {
  asm("ex2.approx.f32 %0, %1;" : "=f"(x) : "f"(x));
  return x;
}
__device__ __forceinline__ float over(float a, float b) {
  asm("div.full.f32 %0, %1, %2;" : "=f"(a) : "f"(a), "f"(b));
  return a;
}
#endif
__device__ __forceinline__ unsigned two(float a, float b) {
  const half2 h = __halves2half2(__float2half_rn(a), __float2half_rn(b));
  return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float2 halves(unsigned x) { return __half22float2(*reinterpret_cast<const half2*>(&x)); }
// _turn of a pair: FP32 products and one FP32 sum, each rounded, then FP16.
__device__ __forceinline__ unsigned turned(float2 a, float co, float si) {
  return two(__fsub_rn(__fmul_rn(a.x, co), __fmul_rn(a.y, si)), __fadd_rn(__fmul_rn(a.x, si), __fmul_rn(a.y, co)));
}
// The rounding of _astra_inverse_qdq: to four bits of e4m3 on a power of two taken from the greatest of a row's 128 numbers.
__device__ __forceinline__ float nearest(float x, int least) {
  const int bits = __float_as_int(fabsf(x)) & 0x7F800000;
  const float bias = __int_as_float((bits > least ? bits : least) + (20 << 23));
  const float near = __fsub_rn(__fadd_rn(fabsf(x), bias), bias);
  return __int_as_float(__float_as_int(near) | (__float_as_int(x) & int(0x80000000)));
}

__global__ void __launch_bounds__(128, BLOCKS) attend(const Step step, half* __restrict__ out) {
  // The query: eight numbers, half of the heads, head: turned by the first index so that a warp's stores and loads meet few banks. Then in the same room the
  // scores FP32 [16, 128], and behind them the probabilities: eight keys, half of the heads, head, turned likewise.
  __shared__ uint4 room[64][2][8];
  __shared__ int id[Window];
  float* const score = reinterpret_cast<float*>(room);
  uint4(*const prob)[2][8] = room + 32;
  const int t = blockIdx.x, tid = threadIdx.x, l = tid & 31, w = tid >> 5, a = (l & 3) + ((l >> 4) << 2);
#pragma unroll 1
  for (int i = tid; i < Heads * 64; i += 128) {
    const int h = i >> 6, j = i & 63;
    uint4 v = __ldg(step.q + (int64_t(t) * Heads + h) * 64 + j);
    if (j >= 64 - Turned / 8) {
      const float4* at = step.angles + int64_t(t) * (Turned / 4) + (j - (64 - Turned / 8));
      const float4 c = __ldg(at), s = __ldg(at + 8);
      v = make_uint4(turned(halves(v.x), c.x, s.x), turned(halves(v.y), c.y, s.y), turned(halves(v.z), c.z, s.z), turned(halves(v.w), c.w, s.w));
    }
    room[j][h >> 3][(h ^ j) & 7] = v;
  }
  id[tid] = slot(step, t, tid);
  __syncthreads();

  {  // scores. A lane owns a key; a stage is two of the 64 steps of eight numbers.
    const int g = (l >> 2) & 3, mine = id[32 * w + (g << 3) + ((a & 1) | ((a >> 1) & 2) | ((a & 2) << 1))];
    const uint4* p = row_of(step, mine);
    struct Two { uint4 k[2]; } next[2];
    auto fetch = [&](int stage) {
      Two f;
#pragma unroll
      for (int j = 0; j < 2; j++) f.k[j] = mine >= 0 ? __ldg(p + 2 * stage + j) : make_uint4(0, 0, 0, 0);
      return f;
    };
    next[0] = fetch(0);
    next[1] = fetch(1);
    float acc[2][8] = {};
#pragma unroll 1
    for (int stage = 0; stage < 32; stage += 2)
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const Two f = next[i];
        if (stage + 2 < 32) next[i] = fetch(stage + i + 2);
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const int s = 2 * (stage + i) + j;
          uint4 u[2];
#pragma unroll
          for (int hs = 0; hs < 2; hs++) u[hs] = room[s][hs][(a ^ s) & 7];
#pragma unroll
          for (int hs = 0; hs < 2; hs++) mma_rc(acc[hs], u[hs].x, u[hs].y, f.k[j].x, f.k[j].y);
#pragma unroll
          for (int hs = 0; hs < 2; hs++) mma_rc(acc[hs], u[hs].z, u[hs].w, BREAK == 1 && s == 40 ? 0u : f.k[j].z, f.k[j].w);
        }
      }
    __syncthreads();  // the room changes hands
    const int head = (l & 1) + ((l >> 4) << 2), at = 32 * w + (g << 3) + ((l & 2) << 1);
#pragma unroll
    for (int hs = 0; hs < 2; hs++)
#pragma unroll
      for (int i = 0; i < 4; i += 2)
        *reinterpret_cast<float4*>(score + (hs * 8 + head + i) * Window + at) = make_float4(acc[hs][i], acc[hs][i + 1], acc[hs][i + 4], acc[hs][i + 5]);
  }
  __syncthreads();

  {  // soft-max: a warp has four heads, one after the other; part p stands for warp p of _sink_softmax
    constexpr float Scale = 0.044194173824159216f, Log2e = 1.4426950408889634f;
#pragma unroll 1
    for (int h = 4 * w; h < 4 * w + 4; h++) {
      const float z = __ldg(step.sink + h);
      float e[4], part[4], top = z;
#pragma unroll
      for (int p = 0; p < 4; p++) {
        e[p] = id[32 * p + l] < 0 && !(BREAK == 3 && p == 1) ? -INFINITY : score[h * Window + 32 * p + l] * Scale;
        top = fmaxf(top, e[p]);
      }
#pragma unroll
      for (int d = 16; d; d >>= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, d));
#pragma unroll
      for (int p = 0; p < 4; p++) {
        part[p] = e[p] = ex2((e[p] - top) * Log2e);
#pragma unroll
        for (int d = 16; d; d >>= 1) part[p] = part[p] + __shfl_xor_sync(~0u, part[p], d);
      }
      const float all = (BREAK == 2 ? (part[0] + part[1]) + (part[2] + part[3]) : (part[0] + part[2]) + (part[1] + part[3])) + ex2((z - top) * Log2e);
#pragma unroll
      for (int p = 0; p < 4; p++) {
        const int eight = 4 * p + (l >> 3);
        reinterpret_cast<half*>(&prob[eight][h >> 3][(h ^ eight) & 7])[l & 7] = __float2half_rn(over(e[p], all));
      }
    }
  }
  __syncthreads();

  // values. Warp w: columns 128 w .. + 128 of all heads. A lane holds sixteen neighbouring columns of two keys of every eight.
  const int side = ((l >> 2) & 3) + ((l >> 4) << 2);
  float acc[4][2][8] = {};
  {
    struct Two { uint4 v[2][2]; } next;
    auto fetch = [&](int at) {
      Two f;
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int r = id[8 * at + 4 * (BREAK == 4 && at == 9 ? k ^ 1 : k) + (l & 3)];
        const uint4* p = row_of(step, r) + 16 * w + 2 * side;
#pragma unroll
        for (int i = 0; i < 2; i++) f.v[k][i] = r >= 0 ? __ldg(p + i) : make_uint4(0, 0, 0, 0);
      }
      return f;
    };
    next = fetch(0);
#pragma unroll 1
    for (int at = 0; at < Window / 8; at++) {
      const Two f = next;
      if (at + 1 < Window / 8) next = fetch(at + 1);
      uint4 u[2];
#pragma unroll
      for (int hs = 0; hs < 2; hs++) u[hs] = prob[at][hs][(a ^ at) & 7];
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const unsigned v[8] = {f.v[k][0].x, f.v[k][0].y, f.v[k][0].z, f.v[k][0].w, f.v[k][1].x, f.v[k][1].y, f.v[k][1].z, f.v[k][1].w};
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
          for (int hs = 0; hs < 2; hs++) mma_rr(acc[n][hs], k ? u[hs].z : u[hs].x, k ? u[hs].w : u[hs].y, v[2 * n], v[2 * n + 1]);
      }
    }
  }

  // A lane has rows (l & 1) + 4 (l >> 4) and + 2, and of each four columns the two from l & 2 on. FP16 first, then the last 64 columns turn back, then the
  // rounding; then it gives its neighbour l ^ 2 half of them, and each stores eight neighbouring columns: the 32 lanes of a store fill whole lines.
  half* to = out + int64_t(t) * Heads * Dim + 128 * w;
  const int row = (l & 1) + ((l >> 4) << 2), group = (l >> 2) & 3, mine = l & 2;
  float cosine[4], sine[4];
  if (w == 3) {
    const float* at = reinterpret_cast<const float*>(step.angles) + int64_t(t) * Turned + 8 * group + (mine >> 1);
#pragma unroll
    for (int n = 0; n < 4; n++) cosine[n] = __ldg(at + 2 * n), sine[n] = -__ldg(at + 32 + 2 * n);
  }
#pragma unroll 1
  for (int two_rows = 0; two_rows < 4; two_rows++) {  // rows row + 0, 2, 8, 10. The sums of the next ones move up, so that this is one piece of program, not four.
    float2 v[2][4];
    float most = 1.0e-4f;
#pragma unroll
    for (int c = 0; c < 2; c++)
#pragma unroll
      for (int n = 0; n < 4; n++) {
        unsigned x = two(acc[n][0][4 * c], acc[n][0][4 * c + 1]);
        if (c == 1 && w == 3) x = turned(halves(x), cosine[n], sine[n]);
        v[c][n] = halves(x);
        most = fmaxf(most, fmaxf(fabsf(v[c][n].x), fabsf(v[c][n].y)));
#pragma unroll
        for (int i = 0; i < 2; i++) {
          acc[n][0][4 * c + i] = acc[n][0][4 * c + 2 + i];
          acc[n][0][4 * c + 2 + i] = acc[n][1][4 * c + i];
          acc[n][1][4 * c + i] = acc[n][1][4 * c + 2 + i];
        }
      }
#pragma unroll
    for (int d = 2; d < 16; d <<= 1) most = fmaxf(most, __shfl_xor_sync(~0u, most, BREAK == 5 && d == 8 ? 0 : d));
    const int least = ((__float_as_int(most * (1.0f / 448.0f)) + 0x7FFFFF) & 0x7F800000) - (6 << 23);
    half* line = to + (8 * (two_rows >> 1) + 2 * (two_rows & 1) + row) * Dim + 16 * group + (mine << 2);
#pragma unroll
    for (int c = 0; c < 2; c++) {
      unsigned x[4], y[2];
#pragma unroll
      for (int n = 0; n < 4; n++) x[n] = two(nearest(v[c][n].x, least), nearest(v[c][n].y, least));
#pragma unroll
      for (int n = 0; n < 2; n++) y[n] = __shfl_xor_sync(~0u, mine ? x[n] : x[n + 2], 2);
      *reinterpret_cast<uint4*>(line + 64 * c) = mine ? make_uint4(y[0], x[2], y[1], x[3]) : make_uint4(x[0], y[0], x[1], y[1]);
    }
  }
}

// v41_shared_swiglu (gguf_dp4a_sm70.cu) of rows [gate 576 | up 576], four numbers a thread.
__global__ void swiglu(half* __restrict__ out, const half* __restrict__ both, int fours) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= fours) return;
  const int row = i / (Inner / 4), c = 4 * (i % (Inner / 4));
  const uint2 g = __ldg(reinterpret_cast<const uint2*>(both + int64_t(row) * 2 * Inner + c));
  const uint2 u = __ldg(reinterpret_cast<const uint2*>(both + int64_t(row) * 2 * Inner + Inner + (BREAK == 8 ? c ^ 4 : c)));
  auto pair = [](unsigned gates, unsigned ups) {
    auto one = [](float gate, float up) {
      gate = gate > 10.f ? 10.f : gate;
      up = up > 10.f ? 10.f : up;
      up = up < -10.f ? -10.f : up;
      return __fmul_rn(__fdiv_rn(gate, __fadd_rn(1.f, expf(-gate))), up);
    };
    const float2 x = halves(gates), y = halves(ups);
    return two(one(x.x, y.x), one(x.y, y.y));
  };
  *reinterpret_cast<uint2*>(out + int64_t(row) * Inner + c) = make_uint2(pair(g.x, u.x), pair(g.y, u.y));
}
}  // namespace

#ifndef SIM
#define API extern "C" __attribute__((visibility("default"))) int
// Rows 0 .. rows are made; tokens is the step's. out FP16 [rows, 16, 512] may be q: a block reads and writes its own query only.
API v41winlane_attend(const void* q, const void* angles, const void* before, const void* values, const void* table, const void* pos, const void* valid, const void* sink, void* out,
                      int rows, int tokens, int page, int apart, cudaStream_t stream) {
  for (const void* p : {q, angles, before, static_cast<const void*>(out)})
    if (!p || reinterpret_cast<uintptr_t>(p) % 16) return cudaErrorInvalidValue;
  if (!pos || !valid || !sink || rows < 1 || rows > tokens || tokens > 4096 || (table ? page < 1 || apart < page : !values || reinterpret_cast<uintptr_t>(values) % 16))
    return cudaErrorInvalidValue;
  const Step step{static_cast<const uint4*>(q), static_cast<const float4*>(angles), static_cast<const half*>(before), static_cast<const half*>(values), static_cast<const int*>(table),
                  static_cast<const int64_t*>(pos), static_cast<const bool*>(valid), static_cast<const float*>(sink), tokens, page, apart};
  attend<<<rows, 128, 0, stream>>>(step, static_cast<half*>(out));
  return cudaGetLastError();
}
// both FP16 [rows, 1152], out FP16 [rows, 576].
API v41winlane_swiglu(const void* both, void* out, int rows, cudaStream_t stream) {
  if (!both || !out || reinterpret_cast<uintptr_t>(both) % 8 || reinterpret_cast<uintptr_t>(out) % 8 || rows < 1 || rows > 4096) return cudaErrorInvalidValue;
  const int fours = rows * (Inner / 4);
  swiglu<<<(fours + 255) / 256, 256, 0, stream>>>(static_cast<half*>(out), static_cast<const half*>(both), fours);
  return cudaGetLastError();
}
#endif
