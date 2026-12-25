// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Adapted from the grouped SM70 MoE and QPN code in vLLM, derived from
// dnv2003/v100-skinny (MIT) with the grouped MoE kernel and the MXFP4 scale
// mode added by its contributors. See LICENSE.v100-skinny here
// for the retained MIT notice.
//
// Weights are prepacked once at load into the fragment order of the card's
// tensor-core MMA ([tile N/32][group K/16][lane 32] x 8B codes plus 32 scale
// bytes per tile and scale group): mma.m8n8k4 on SM70, mma.m16n8k8 from SM75
// on (mma_fragments_sm70.cuh). The permutation lives in
// vllm/model_executor/layers/fused_moe/experts/skinny_sm70_moe.py.
#include <cuda_fp16.h>

#include "mma_fragments_sm70.cuh"

namespace {

using vllm::sm70::fp4x8_to_half2x4;
// Rebased E8M0 to binary16. The destination stores exponent + 15, so the field
// is b - 112 and the mantissa stays 0 -- one shift, no multiply. Callers keep
// the checkpoint's global factor in gm2, which is what holds b - 112 inside
// fp16's normal range (1..30).
__device__ __forceinline__ half2 e8m0_to_half2(unsigned char b) {
  const unsigned short hb = (unsigned short)(((int)b - 112) << 10);
  const half hs = __ushort_as_half(hb);
  return __halves2half2(hs, hs);
}
// With the 2^14 bias folded into the scale, out[i] holds codes (i, i+4) of the
// 8-code word.
__device__ __forceinline__ void dequant8_tm(unsigned q, half2 sc2p,
                                            half2 out[4]) {
  fp4x8_to_half2x4(q, out);
#pragma unroll
  for (int i = 0; i < 4; ++i) out[i] = __hmul2(out[i], sc2p);
}

// ---------------------------------------------------------------------------
// Each quadpair computes one 8-by-8 product. The four share A rows.
#define SKINNY_MMA_8N8K4(C, A0, A1, B0, B1)                         \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ void dot16(float (&c)[8], uint4 a, uint4 b, uint2 v,
                                      half2 sc) {
  half2 w[8];
  dequant8_tm(v.x, sc, w);
  dequant8_tm(v.y, sc, w + 4);
  auto t = reinterpret_cast<const unsigned*>(w);
  SKINNY_MMA_8N8K4(c, a.x, a.y, t[0], t[1]);
  SKINNY_MMA_8N8K4(c, a.z, a.w, t[2], t[3]);
  SKINNY_MMA_8N8K4(c, b.x, b.y, t[4], t[5]);
  SKINNY_MMA_8N8K4(c, b.z, b.w, t[6], t[7]);
}

// One CTA per (route group, output column tile). W13 uses one N tile
// for more parallelism. W2 shares activations across two. Neither reads
// offset or slot padding. Multiple tiles per group cover repeated routes.
template <bool W2>
__global__ void __launch_bounds__(256, 4)
    narrow(const uint2* __restrict__ code, const uint8_t* __restrict__ scale,
           const float* __restrict__ gs, const half* __restrict__ x,
           half* __restrict__ y, const int* __restrict__ perm,
           const int* __restrict__ ids, const int* __restrict__ off) {
  constexpr int NT = W2 ? 2 : 1, UNROLL = W2 ? 5 : 8;
  constexpr int K = W2 ? 576 : 5120, N = W2 ? 5120 : 1152, G = K / 16,
                STEP = W2 ? 5 : 40;
  int grp = blockIdx.y, l = threadIdx.x & 31, w = threadIdx.x >> 5;
  int beg = off[grp], count = off[grp + 1] - beg;
  if (count <= 0) return;
  int e = ids[grp], tile = e * (N / 32) + blockIdx.x * NT;
  const uint2* cb = code + tile * G * 32 + l;
  const uint8_t* sb = scale + tile * (G / 2) * 32 + l;
  half2 gm = __float2half2_rn(gs[e] * 16384.f);
  int r = (l & 3) + (l >> 4) * 4;
  auto run = [&](int beg, int rows) {
    int slot = r < rows ? perm[beg + r] : 0;
    const half* xr = x + (W2 ? slot : slot / 6) * K;
    float c[NT][8] = {};
#pragma unroll UNROLL
    for (int j = 0; j < STEP; j++) {
      int g = w * STEP + j;
      // Keep the padded K=640 split points on physical K=576.
      // The last four groups have zero A. Reuse the last in-range
      // code address, never read a padded scale or activation.
      int idx = W2 ? min(g, 35) : g;
      uint2 v[NT];
      unsigned char s[NT];
#pragma unroll
      for (int t = 0; t < NT; t++) {
        v[t] = __ldcs(cb + (idx + t * G) * 32);
        s[t] = __ldg(sb + ((idx + t * G) >> 1) * 32);
      }
      uint4 a{}, b{};
      if (!W2 || (g < G && r < rows)) {
        a = *reinterpret_cast<const uint4*>(xr + g * 16);
        b = *reinterpret_cast<const uint4*>(xr + g * 16 + 8);
      }
#pragma unroll
      for (int t = 0; t < NT; t++)
        dot16(c[t], a, b, v[t], __hmul2(e8m0_to_half2(s[t]), gm));
    }
    // Exchange adjacent column pairs. XOR the low row bit into
    // the missing column bit so each half-warp stores to distinct banks.
    // Only live rows participate in the ordered FP32 reduction.
    __shared__ float2 parts[8][NT][8][16];
#pragma unroll
    for (int t = 0; t < NT; t++) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        int row = (l & 1) + (i & 2) + (l >> 4) * 4;
        int pair = ((l & 12) + (l & 2) / 2 + (i >> 2) * 2) ^ ((row & 1) * 2);
        if (row < rows)
          parts[w][t][row][pair] = make_float2(c[t][i], c[t][i + 1]);
      }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < rows * NT * 16; idx += 256) {
      int row = idx / (NT * 16), t = (idx / 16) % NT, col = idx % 16;
      int dest = perm[beg + row];
      float2 v{};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        float2 p = parts[k][t][row][col ^ ((row & 1) * 2)];
        v.x += p.x;
        v.y += p.y;
      }
      reinterpret_cast<half2*>(
          y)[dest * (N / 2) + (blockIdx.x * NT + t) * 16 + col] =
          __floats2half2_rn(v.x, v.y);
    }
  };
  for (int i = 0; i < count; i += 8) {
    if (i) __syncthreads();
    run(beg + i, min(count - i, 8));
  }
}

// One warp owns a 32-column output. Keep the 8 partials and add in order.
template <bool W2, int W>
__global__ void __launch_bounds__(W * 32)
    wide(const uint2* __restrict__ code, const uint8_t* __restrict__ scale,
         const float* __restrict__ gs, const half* __restrict__ x,
         half* __restrict__ y, const int* __restrict__ perm,
         const int* __restrict__ ids, const int* __restrict__ off, int slots) {
  constexpr int RB = W;
  constexpr int K = W2 ? 576 : 5120, N = W2 ? 5120 : 1152, G = K / 16,
                M = RB * 8;
  int tid = threadIdx.x, l = tid & 31, w = tid >> 5;
  // The prefix off[g] / M + g leaves at least ceil((off[g+1]-off[g])/M) slots.
  int groups = min(384, slots);
  int label = blockIdx.y;
  int grp = 0;
#pragma unroll
  for (int jump = 256; jump > 0; jump /= 2) {
    int k = min(grp + jump, groups - 1);
    if (k + off[k] / M <= label) grp = k;
  }
  int g0 = off[grp];
  int beg = g0 + (label - grp - g0 / M) * M;
  int rows = min(M, off[grp + 1] - beg);
  if (rows <= 0) return;
  int e = ids[grp], nt = blockIdx.x * W + w;
  const uint2* cb = code + (e * (N / 32) + nt) * G * 32 + l;
  const uint8_t* sb = scale + (e * (N / 32) + nt) * (G / 2) * 32 + l;
  half2 gm = __float2half2_rn(gs[e] * 16384.f);
  int r = (l & 3) + (l >> 4) * 4;
  __shared__ uint4 smem[2][M][5];
  // Four lanes load each row as uint4 slices. All W warps share
  // the same activation tile, double buffered with one pad per row.
  // A final short tile repeats its last valid load and masks the store.
  int slot = perm[beg + min(tid >> 2, rows - 1)];
  const uint4* xp = reinterpret_cast<const uint4*>(x) +
                    (W2 ? slot : slot / 6) * (K / 8) + (tid & 3);
  {
    uint2 q[2];
    uint8_t sc;
    uint4 a0;
    auto load = [&](int i) {
      q[0] = __ldcs(cb + i * 64);
      q[1] = __ldcs(cb + i * 64 + 32);
      sc = __ldg(sb + i * 32);
      a0 = xp[4 * i];
    };
    load(0);
    float sum[RB][8] = {};
    auto add = [&](float (&c)[RB][8]) {
#pragma unroll
      for (int m = 0; m < RB; m++) {
#pragma unroll
        for (int j = 0; j < 8; j++) sum[m][j] += c[m][j];
      }
    };
    auto step = [&](int i, float (&c)[RB][8]) {
      int buf = i & 1;
      smem[buf][tid >> 2][tid & 3] = a0;
      __syncthreads();
      uint2 v[2] = {q[0], q[1]};
      half2 s = __hmul2(e8m0_to_half2(sc), gm);
      if (i + 1 < G / 2) load(i + 1);
#pragma unroll
      for (int j = 0; j < 2; j++) {
#pragma unroll
        for (int m = 0; m < RB; m++) {
          auto p = smem[buf][8 * m + r];
          dot16(c[m], p[2 * j], p[2 * j + 1], v[j], s);
        }
        if (W2 && (2 * i + j) % 5 == 4) {
          add(c);
#pragma unroll
          for (int m = 0; m < RB; m++) {
#pragma unroll
            for (int t = 0; t < 8; t++) c[m][t] = 0.f;
          }
        }
      }
    };
    // A step covers two K=16 groups. A W13 partial has 40 groups.
    // W2 has seven partials of five, then one group followed by
    // four zero groups. Both merges visit the original warp order.
    if constexpr (W2) {
      float c[RB][8] = {};
#pragma unroll 1
      for (int i = 0; i < 18; i++) step(i, c);
      add(c);
    } else {
#pragma unroll 1
      for (int i = 0; i < 160; i += 20) {
        float c[RB][8] = {};
#pragma unroll 1
        for (int j = 0; j < 20; j++) step(i + j, c);
        add(c);
      }
    }
#pragma unroll
    for (int m = 0; m < RB; m++) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        int row = 8 * m + (l & 1) + (i & 2) + (l >> 4) * 4;
        int pair = (l & 12) + (l & 2) / 2 + (i >> 2) * 2;
        if (row < rows) {
          int slot = perm[beg + row];
          reinterpret_cast<half2*>(y)[slot * (N / 2) + nt * 16 + pair] =
              __floats2half2_rn(sum[m][i], sum[m][i + 1]);
        }
      }
    }
  }
}

template <bool W2>
void launch(const void* q, const uint8_t* scale, const float* gs,
            const void* input, void* output, const int* perm, const int* ids,
            const int* off, int m, cudaStream_t stream) {
  auto code = static_cast<const uint2*>(q);
  auto x = static_cast<const half*>(input);
  auto y = static_cast<half*>(output);
  const int slots = m * 6;
  const int groups = min(slots, 384);
  constexpr int tiles = W2 ? 160 : 36;
  if (m < 192) {
    narrow<W2><<<dim3(W2 ? 80 : 36, groups), 256, 0, stream>>>(
        code, scale, gs, x, y, perm, ids, off);
  } else if (m < 384) {
    wide<W2, 2><<<dim3(tiles / 2, groups + slots / 16), 64, 0, stream>>>(
        code, scale, gs, x, y, perm, ids, off, slots);
  } else {
    wide<W2, 4><<<dim3(tiles / 4, groups + slots / 32), 128, 0, stream>>>(
        code, scale, gs, x, y, perm, ids, off, slots);
  }
}
}  // namespace

#include "tiles.h"
void launch_experts(bool w2, const void* q, const uint8_t* scale,
                    const float* gs, const void* x, void* y, const int* perm,
                    const int* ids, const int* off, int m,
                    cudaStream_t stream) {
  if (w2)
    launch<true>(q, scale, gs, x, y, perm, ids, off, m, stream);
  else
    launch<false>(q, scale, gs, x, y, perm, ids, off, m, stream);
}
