// SPDX-License-Identifier: Apache-2.0
// Derived from V4.1's v41pidx, Copyright contributors to the vLLM project.
// One TP4 rank, eight heads, 128 coordinates and ilp4 head reduction.
#include <cuda_fp16.h>
#include <stdint.h>

#include "astra.h"

namespace {
__device__ __forceinline__ void mma(float (&v)[8], unsigned a, unsigned b,
                                    unsigned c, unsigned d) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]),
        "+f"(v[6]), "+f"(v[7])
      : "r"(a), "r"(b), "r"(c), "r"(d));
}

__device__ __forceinline__ float ilp4(const float (&p)[8]) {
  float s[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) s[i] = __fadd_rn(__fadd_rn(0.f, p[i]), p[i + 4]);
  return __fadd_rn(__fadd_rn(__fadd_rn(s[0], s[1]), s[2]), s[3]);
}

// Every warp processes 32 keys at a time for all eight queries.
// Four warps reuse the same query tile for eight passes.
constexpr int Warps = 4, Passes = 8;
__global__ void __launch_bounds__(32 * Warps, 3)
    head_scores(half* __restrict__ out, const uint4* __restrict__ q,
                const half* __restrict__ weights,
                const uint4* __restrict__ keys, int width, int live) {
  constexpr int Threads = 32 * Warps;
  const int row = 8 * blockIdx.x;
  const int tid = threadIdx.x, l = tid & 31;
  __shared__ uint4 sq[8][16][8];
  // 16-byte stores by eight adjacent lanes touch all banks once.
  // Each four-feature pair is reused by every warp of this block.
#pragma unroll
  for (int i = tid; i < 1024; i += Threads) {
    int h = (i >> 4) & 7, j = i & 15, t = i >> 7;
    sq[h][j][(t ^ j) & 7] = q[128 * row + i];
  }
  __syncthreads();
  // A lane supplies row a of the query panel and column b of the
  // key panel. Its eight accumulators cover two rows, each holding
  // adjacent column pairs (cc,cc+1) and (cc+4,cc+5).
  const int a = (l & 3) + ((l >> 4) * 4);
  const int b = (l & 12) * 2 + a;
  const int cr = (l & 1) + ((l >> 4) * 4);
  const int cc = (l & 12) * 2 + (l & 2);
  half2 w[2][8];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const auto raw = reinterpret_cast<const uint4*>(weights)[row + cr + 2 * i];
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int h = 0; h < 8; h++)
      w[i][h] = __half2half2(__ushort_as_half(words[h / 2] >> ((h & 1) * 16)));
  }
#pragma unroll 1
  for (int pass = 0; pass < Passes; ++pass) {
    const int first = (blockIdx.y * Passes + pass) * Threads + (tid & ~31);
    if (first >= width) break;
    const int key = first + b;
    float acc[8][8] = {};
#pragma unroll 4
    for (int j = 0; j < 16; ++j) {
      const uint4 kv =
          key < live ? __ldg(keys + key * 16 + j) : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int h = 0; h < 8; h++) {
        auto u = sq[h][j][(a ^ j) & 7];
        mma(acc[h], u.x, u.y, kv.x, kv.y);
        mma(acc[h], u.z, u.w, kv.z, kv.w);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const int col = first + cc + (i & 4);
      const int t = row + cr + (i & 2);
      float p[8], r[8];
#pragma unroll
      for (int h = 0; h < 8; ++h) {
        // ReLU commutes with rounding on finite dot products.
        // A product of two halves fits exactly in float before
        // rounding to half. Keep each leaf and addition ordered.
        auto sum =
            __floats2half2_rn(fmaxf(acc[h][i], 0.f), fmaxf(acc[h][i + 1], 0.f));
        auto product = __half22float2(__hmul2(sum, w[(i & 2) >> 1][h]));
        p[h] = product.x;
        r[h] = product.y;
      }
      // Predicated integer masks preserve every bit of live scores.
      auto lr = __floats2half2_rn(ilp4(p), ilp4(r));
      unsigned mask =
          (col < live ? 65535u : 0u) | (col + 1 < live ? 0xffff0000u : 0u);
      const auto lo = __ushort_as_half(__half_as_ushort(__low2half(lr)) & mask);
      const auto hi =
          __ushort_as_half(__half_as_ushort(__high2half(lr)) & (mask >> 16));
      if (col < width) out[t * width + col] = lo;
      if (col + 1 < width) out[t * width + col + 1] = hi;
    }
  }
}

// Keep this launch separate. Sharing a common device body changes
// the original scorer even with the pair switch disabled.
// Saving four stores per warp iteration and limiting register use to
// 128 per lane lets four blocks keep their query tile resident on SM70.
__global__ void __launch_bounds__(32 * Warps, 4)
    paired_scores(half* __restrict__ out, const uint4* __restrict__ q,
                  const half* __restrict__ weights,
                  const uint4* __restrict__ keys, int width, int live) {
  constexpr int Threads = 32 * Warps;
  const int row = 8 * blockIdx.x;
  const int tid = threadIdx.x, l = tid & 31;
  __shared__ uint4 sq[8][16][8];
  // 16-byte stores by eight adjacent lanes touch all banks once.
  // Each four-feature pair is reused by every warp of this block.
#pragma unroll
  for (int i = tid; i < 1024; i += Threads) {
    int h = (i >> 4) & 7, j = i & 15, t = i >> 7;
    sq[h][j][(t ^ j) & 7] = q[128 * row + i];
  }
  __syncthreads();
  // A lane supplies row a of the query panel and column b of the
  // key panel. Its eight accumulators cover two rows, each holding
  // adjacent column pairs (cc,cc+1) and (cc+4,cc+5).
  const int a = (l & 3) + ((l >> 4) * 4);
  const int b = (l & 12) * 2 + a;
  const int cr = (l & 1) + ((l >> 4) * 4);
  const int cc = (l & 12) * 2 + (l & 2);
  half2 w[2][8];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const auto raw = reinterpret_cast<const uint4*>(weights)[row + cr + 2 * i];
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int h = 0; h < 8; h++)
      w[i][h] = __half2half2(__ushort_as_half(words[h / 2] >> ((h & 1) * 16)));
  }
#pragma unroll 1
  for (int pass = 0; pass < Passes; ++pass) {
    const int first = (blockIdx.y * Passes + pass) * Threads + (tid & ~31);
    if (first >= width) break;
    const int key = first + b;
    float acc[8][8] = {};
    uint4 pending;
    pending = key < live ? __ldg(keys + key * 16) : make_uint4(0, 0, 0, 0);
#pragma unroll 4
    for (int j = 0; j < 16; ++j) {
      const uint4 kv = pending;
      pending = key < live && j + 1 < 16 ? __ldg(keys + key * 16 + j + 1)
                                         : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int h = 0; h < 8; h++) {
        auto u = sq[h][j][(a ^ j) & 7];
        mma(acc[h], u.x, u.y, kv.x, kv.y);
        mma(acc[h], u.z, u.w, kv.z, kv.w);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const int col = first + cc + (i & 4);
      const int t = row + cr + (i & 2);
      float p[8], r[8];
#pragma unroll
      for (int h = 0; h < 8; ++h) {
        // ReLU commutes with rounding on finite dot products.
        // A product of two halves fits exactly in float before
        // rounding to half. Keep each leaf and addition ordered.
        auto sum =
            __floats2half2_rn(fmaxf(acc[h][i], 0.f), fmaxf(acc[h][i + 1], 0.f));
        auto product = __half22float2(__hmul2(sum, w[(i & 2) >> 1][h]));
        p[h] = product.x;
        r[h] = product.y;
      }
      // Predicated integer masks preserve every bit of live scores.
      auto lr = __floats2half2_rn(ilp4(p), ilp4(r));
      unsigned mask =
          (col < live ? 65535u : 0u) | (col + 1 < live ? 0xffff0000u : 0u);
      // The binding checks both alignment and even width, so the
      // second column always exists. An odd live count masks it.
      if (col < width) {
        unsigned bits = __half_as_ushort(__low2half(lr)) |
                        (unsigned(__half_as_ushort(__high2half(lr))) << 16);
        reinterpret_cast<unsigned*>(out)[(t * width + col) >> 1] = bits & mask;
      }
    }
  }
}
}  // namespace

namespace astra1217 {
void score_prefill(void* out, const void* q, const void* weights,
                   const void* keys, int rows, int width, int live,
                   cudaStream_t stream) {
  constexpr int Keys = Warps * 32 * Passes;
  head_scores<<<dim3(rows / 8, (width + Keys - 1) / Keys), Warps * 32, 0,
                stream>>>(static_cast<half*>(out), static_cast<const uint4*>(q),
                          static_cast<const half*>(weights),
                          static_cast<const uint4*>(keys), width, live);
}
void score_pairs(void* out, const void* q, const void* weights,
                 const void* keys, int rows, int width, int live,
                 cudaStream_t stream) {
  constexpr int Keys = Warps * 32 * Passes;
  paired_scores<<<dim3(rows / 8, (width + Keys - 1) / Keys), Warps * 32, 0,
                  stream>>>(static_cast<half*>(out),
                            static_cast<const uint4*>(q),
                            static_cast<const half*>(weights),
                            static_cast<const uint4*>(keys), width, live);
}
}  // namespace astra1217
