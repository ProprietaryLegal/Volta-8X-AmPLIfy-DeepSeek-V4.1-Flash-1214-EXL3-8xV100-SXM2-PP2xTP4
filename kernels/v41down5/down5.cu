// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// VLLM_V41_DRAFT_DOWN5: the end of the expert half of a layer of the V4.1 drafter in one launch, where v41dk23 takes three: the gated product of 20 rows, the
// second matrix of the routed experts, the shared expert's second matrix. A block makes 64 outputs of one expert for up to eight rows at a time. It makes
// those rows' gated products itself, in shared memory: they are few (15 routes over all groups), and nobody has to wait for a launch that does it.
//
// Every row is the same bytes as experts.cu's draft_swiglu and draft_down and dense8.cuh's nine parts; the four-bit code is adapted from the grouped SM70 MoE and
// QPN code in vLLM, derived from dnv2003/v100-skinny (MIT; LICENSE.v100-skinny beside v41dk23).
#include "card.h"

namespace {
constexpr int Hidden = 5120, Inner = 576, Routes = 15, Rows = 5, Batch = 8, Tiles = 2, Pairs = Hidden / 64, Warps = 8, Threads = Warps * 32;
constexpr int Groups = Inner / 16, Steps = Inner / 32, Parts = 9;

struct Args {
  const half* both;       // [20, 1152]: gate and up, rows 0 to 14 the routes', 15 to 19 the shared expert's
  const float* weight;    // [15]: a route's share
  const int *perm, *ids, *off;  // [15], [15], [16]: routes by expert, the experts, where each begins
  const uint2* code;      // the routed experts, as draft_pack.pack_experts lays them
  const uint8_t* scale;
  const float* factor;    // [experts]
  const uint4* shared;    // the shared expert, as pack_dense8 lays it
  const uint8_t* shared_scale;
  half* out;              // [20, 5120]
};
struct Room {
  float2 part[Parts][Tiles][Batch][16];
  half x[Batch][Inner];
};

__device__ __forceinline__ float2 halves(uint32_t bits) {
  return make_float2(__half2float(__ushort_as_half(uint16_t(bits))), __half2float(__ushort_as_half(uint16_t(bits >> 16))));
}
__device__ __forceinline__ uint32_t rounded(float2 v) {
  return uint32_t(__half_as_ushort(__float2half_rn(v.x))) | uint32_t(__half_as_ushort(__float2half_rn(v.y))) << 16;
}
__device__ __forceinline__ float gated(float a, float b, float scale) {
  a = fminf(a, 10.f);
  const float s = a / (1.f + expf(-a));
  return s * fmaxf(fminf(b, 10.f), -10.f) * scale;
}
// Eight FP4 values as the high bytes of eight FP16 ones, inputs in pairs.
__device__ __forceinline__ void spread(uint32_t q, uint32_t* out) {
  const uint32_t evens = ((q << 4) & 0x80808080u) | ((q << 1) & 0x0e0e0e0eu), odds = (q & 0x80808080u) | ((q >> 3) & 0x0e0e0e0eu);
  out[0] = __byte_perm(evens, 0, 0x2404), out[1] = __byte_perm(odds, 0, 0x2404);
  out[2] = __byte_perm(evens, 0, 0x3414), out[3] = __byte_perm(odds, 0, 0x3414);
}
__device__ __forceinline__ uint32_t power(uint8_t scale) { return ((uint32_t(scale) - 112u) << 10) * 0x10001u; }
// Four FP8 values as FP16 ones 2^8 too small, inputs in pairs (attend5.cu).
__device__ __forceinline__ void pairs(uint32_t w, uint32_t& lo, uint32_t& hi) {
  lo = ((w & 0x007f007fu) << 7) | ((w << 8) & 0x80008000u);
  hi = ((w & 0x7f007f00u) >> 1) | (w & 0x80008000u);
}

__global__ void __launch_bounds__(Threads, 3) down5_kernel(const __grid_constant__ Args a) {
  __shared__ __align__(16) Room m;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, group = int(blockIdx.x) / Pairs - 1, first_tile = int(blockIdx.x) % Pairs * Tiles;
  const bool shared = group < 0;
  const int first = shared ? Routes : a.off[group], end = shared ? Routes + Rows : a.off[group + 1];
  if (end <= first) return;
  const int own = (lane & 3) + (lane >> 4) * 4, expert = shared ? 0 : a.ids[group];
#pragma unroll 1
  for (int beg = first; beg < end; beg += Batch) {
    const int rows = min(Batch, end - beg);
#pragma unroll 1
    for (int i = t; i < rows * (Inner / 2); i += Threads) {
      const int row = i / (Inner / 2), at = i % (Inner / 2), slot = shared ? beg + row : a.perm[beg + row];
      const uint32_t* const from = reinterpret_cast<const uint32_t*>(a.both + slot * 2 * Inner) + at;
      const float2 g = halves(__ldcg(from)), u = halves(__ldcg(from + Inner / 2));
      const float scale = shared ? 1.f : a.weight[slot];
      reinterpret_cast<uint32_t*>(m.x[row])[at] = rounded(make_float2(gated(g.x, u.x, scale), gated(g.y, u.y, scale)));
    }
    __syncthreads();
    const uint4* const x = reinterpret_cast<const uint4*>(m.x[own < rows ? own : 0]);
    float c[Tiles][8] = {};
    if (shared) {
#pragma unroll 1
      for (int turn = warp; turn < Tiles * Parts; turn += Warps) {  // two or three of the 18 pieces of 64 inputs
        const int nth = turn / Parts, part = turn % Parts, tile = own_block() % Pairs * Tiles + nth, from = part * (Steps / Parts);
        const uint4* const code = a.shared + (size_t(tile) * Groups + from * 2) * 32 + lane;
        int unit = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) c[0][i] = 0.f;
#pragma unroll 1
        for (int g = 0; g < Groups / Parts; ++g) {
          const uint4 q = __ldcs(code + g * 32);
          if (g % 2 == 0) {
            const int next = __ldcs(a.shared_scale + tile * Steps + from + g / 2);
            const float move = __uint_as_float(uint32_t(127 + unit - next) << 23);
            unit = next;
#pragma unroll
            for (int i = 0; g && i < 8; ++i) c[0][i] = __fmul_rn(c[0][i], move);
          }
          const int at = (from * 2 + g) * 2;
          const uint4 x0 = own < rows ? x[at] : make_uint4(0u, 0u, 0u, 0u), x1 = own < rows ? x[at + 1] : make_uint4(0u, 0u, 0u, 0u);
          const uint32_t y[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w}, word[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            uint32_t lo, hi;
            pairs(word[k], lo, hi);
            MMA(c[0], y[2 * k], y[2 * k + 1], lo, hi);
          }
        }
        const float last = __uint_as_float(uint32_t(unit + 8) << 23);
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
          const int row = (lane & 1) + (i & 2) + (lane >> 4) * 4, pair = (lane & 12) + (lane & 2) / 2 + (i >> 2) * 2;
          m.part[part][nth][row][pair ^ (row & 1) * 2] = make_float2(__fmul_rn(c[0][i], last), __fmul_rn(c[0][i + 1], last));
        }
      }
    } else {  // every warp five groups of 16 inputs, the last one the 36th alone
      const int tile = expert * (Hidden / 32) + own_block() % Pairs * Tiles;
      const uint2* const code = a.code + size_t(tile) * Groups * 32 + lane;
      const uint8_t* const scale = a.scale + size_t(tile) * Steps * 32 + lane;
      const uint32_t whole = uint32_t(__half_as_ushort(__float2half_rn(__ldg(a.factor + expert) * 16384.f))) * 0x10001u;
      uint32_t factor[Tiles][3];
#pragma unroll
      for (int n = 0; n < Tiles; ++n)
#pragma unroll
        for (int j = 0; j < 3; ++j) factor[n][j] = times(power(__ldcs(scale + (min(warp * 5 / 2 + j, Steps - 1) + n * Steps) * 32)), whole);
#pragma unroll
      for (int j = 0; j < 5; ++j) {
        const int g = warp * 5 + j;
        if (j && warp == Warps - 1) break;
        uint2 q[Tiles];
#pragma unroll
        for (int n = 0; n < Tiles; ++n) q[n] = __ldcs(code + (g + n * Groups) * 32);
        const uint4 x0 = own < rows ? x[g * 2] : make_uint4(0u, 0u, 0u, 0u), x1 = own < rows ? x[g * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int n = 0; n < Tiles; ++n) {
          const uint32_t by = j % 2 && warp % 2 ? factor[n][j / 2 + 1] : factor[n][j / 2];
          uint32_t v[8];
          spread(q[n].x, v), spread(q[n].y, v + 4);
#pragma unroll
          for (int i = 0; i < 8; ++i) v[i] = times(v[i], by);
          MMA(c[n], x0.x, x0.y, v[0], v[1]);
          MMA(c[n], x0.z, x0.w, v[2], v[3]);
          MMA(c[n], x1.x, x1.y, v[4], v[5]);
          MMA(c[n], x1.z, x1.w, v[6], v[7]);
        }
      }
#pragma unroll
      for (int n = 0; n < Tiles; ++n)
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
          const int row = (lane & 1) + (i & 2) + (lane >> 4) * 4, pair = (lane & 12) + (lane & 2) / 2 + (i >> 2) * 2;
          m.part[warp][n][row][pair ^ (row & 1) * 2] = make_float2(c[n][i], c[n][i + 1]);
        }
    }
    __syncthreads();
    const int row = t / (Tiles * 16), n = t / 16 % Tiles, col = t % 16;
    if (row < rows) {
      float2 v = make_float2(0.f, 0.f);
#pragma unroll 1
      for (int k = 0; k < (shared ? Parts : Warps); ++k) {
        const float2 p = m.part[k][n][row][col ^ (row & 1) * 2];
        v.x = __fadd_rn(v.x, p.x), v.y = __fadd_rn(v.y, p.y);
      }
      const int slot = shared ? beg + row : a.perm[beg + row];
      reinterpret_cast<uint32_t*>(a.out + slot * Hidden)[(first_tile + n) * 16 + col] = rounded(v);
    }
    // The next eight rows' products go to x, which nobody reads any more; their parts are written behind the next barrier.
  }
}
}  // namespace

extern "C" long long down5_size() { return sizeof(Args); }
extern "C" int down5(const Args* a, cudaStream_t stream) {
  down5_kernel<<<(Routes + 1) * Pairs, Threads, 0, stream>>>(*a);
  return cudaGetLastError();
}
