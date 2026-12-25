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
#include "fp4.cuh"
#include "tiles.h"

namespace {
// Six tokens yield 36 routed slots. Adjacent K=16 steps share one scale.
// Each of eight warps owns exactly the original 40 steps. Merge in warp order.
__global__ void __launch_bounds__(256, 2)
    astra1217_up(const uint2* __restrict__ code,
                 const uint8_t* __restrict__ scale,
                 const float* __restrict__ gs, const half* __restrict__ x,
                 half* __restrict__ y, const int* __restrict__ perm,
                 const int* __restrict__ ids, const int* __restrict__ off) {
  constexpr int K = 5120, N = 1152, G = 320;
  int grp = blockIdx.y;
  int n = blockIdx.x;
  int l = threadIdx.x & 31, w = threadIdx.x >> 5;
  int first = off[grp], end = off[grp + 1];
  if (end <= first) return;
  int e = ids[grp];
  const uint2* cb = code + ((e * 36 + n) * G + w * 40) * 32 + l;
  const uint8_t* sb = scale + ((e * 36 + n) * (G / 2) + w * 20) * 32 + l;
  half2 gm = __float2half2_rn(gs[e] * 16384.f);
  int r = (l & 3) + (l >> 4) * 4;
  __shared__ float2 parts[8][8][16];
  for (int beg = first; beg < end; beg += 8) {
    if (beg != first) __syncthreads();
    int rows = min(8, end - beg);
    int slot = perm[beg + min(r, rows - 1)];
    const uint4* xr =
        reinterpret_cast<const uint4*>(x) + (slot / 6) * (K / 8) + w * 80;
    float c[8] = {};
#pragma unroll
    for (int j = 0; j < 20; j++) {
      uint2 v[2];
      unsigned char sc = __ldg(sb + j * 32);
#pragma unroll
      for (int i = 0; i < 2; i++) {
        auto p = cb + j * 64 + i * 32;
        v[i] = __ldcg(p);
      }
      half2 sm = __hmul2(e8m0_to_half2(sc), gm);
#pragma unroll
      for (int i = 0; i < 2; i++) {
        dot16byte(c, xr[4 * j + 2 * i], xr[4 * j + 2 * i + 1], v[i], sm);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      int row = (l & 1) + (i & 2) + (l >> 4) * 4;
      int pair = (l & 12) + (l & 2) / 2 + (i >> 2) * 2;
      if (row < rows)
        parts[w][row][pair ^ ((row & 1) * 2)] = make_float2(c[i], c[i + 1]);
    }
    __syncthreads();
    int row = threadIdx.x / 16, col = threadIdx.x % 16;
    if (row < rows) {
      int dest = perm[beg + row];
      float2 v{};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        float2 p = parts[k][row][col ^ ((row & 1) * 2)];
        v.x += p.x;
        v.y += p.y;
      }
      reinterpret_cast<half2*>(y)[dest * (N / 2) + n * 16 + col] =
          __floats2half2_rn(v.x, v.y);
    }
  }
}

// Two adjacent W2 tiles share the activation load. Preserve seven groups of
// five K steps, then the final step in warp 7. This last warp must not read
// past the end of the weight or activation segment.
__global__ void __launch_bounds__(256, 3)
    astra1217_down(const uint2* __restrict__ code,
                   const uint8_t* __restrict__ scale,
                   const float* __restrict__ gs, const half* __restrict__ x,
                   half* __restrict__ y, const int* __restrict__ perm,
                   const int* __restrict__ ids, const int* __restrict__ off) {
  constexpr int NT = 2, K = 576, N = 5120, G = 36;
  int grp = blockIdx.y, l = threadIdx.x & 31, w = threadIdx.x >> 5;
  int first = off[grp], end = off[grp + 1];
  if (end <= first) return;
  int e = ids[grp], tile = e * (N / 32) + blockIdx.x * NT;
  const uint2* cb = code + tile * G * 32 + l;
  const uint8_t* sb = scale + tile * (G / 2) * 32 + l;
  half2 gm = __float2half2_rn(gs[e] * 16384.f);
  int r = (l & 3) + (l >> 4) * 4;
  for (int beg = first; beg < end; beg += 8) {
    if (beg != first) __syncthreads();
    int rows = min(8, end - beg);
    int slot = (r < rows ? perm[beg + r] : 0);
    const half* xr = x + slot * K;
    float c[NT][8] = {};
    // Every warp handles five consecutive groups. These consume only
    // three different scales, with parity determined by the warp ID.
    half2 factors[NT][3];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
      for (int j = 0; j < 3; j++) {
        auto s = __ldg(sb + ((min((w * 5) / 2 + j, 17)) + t * 18) * 32);
        factors[t][j] = __hmul2(e8m0_to_half2(s), gm);
      }
    }
#pragma unroll
    for (int j = 0; j < 5; j++) {
      int g = w * 5 + j;
      if (j && w == 7) break;

      uint2 v[NT];
#pragma unroll
      for (int t = 0; t < NT; t++) v[t] = __ldcs(cb + (g + t * G) * 32);
      uint4 a{}, b{};
      if (r < rows) {
        a = *reinterpret_cast<const uint4*>(xr + g * 16);
        b = *reinterpret_cast<const uint4*>(xr + g * 16 + 8);
      }
#pragma unroll
      for (int t = 0; t < NT; t++) {
        half2 factor = factors[t][j / 2];
        if (j % 2 && w % 2) factor = factors[t][j / 2 + 1];
        dot16byte(c[t], a, b, v[t], factor);
      }
    }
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
  }
}
}  // namespace

void launch_six(bool w2, const void* q, const uint8_t* scale, const float* gs,
                const void* x, void* y, const int* perm, const int* ids,
                const int* off, int m, cudaStream_t stream) {
  auto code = static_cast<const uint2*>(q);
  auto input = static_cast<const half*>(x);
  auto output = static_cast<half*>(y);
  if (w2)
    astra1217_down<<<dim3(80, 36), 256, 0, stream>>>(code, scale, gs, input,
                                                     output, perm, ids, off);
  else
    astra1217_up<<<dim3(36, 36), 256, 0, stream>>>(code, scale, gs, input,
                                                   output, perm, ids, off);
}
