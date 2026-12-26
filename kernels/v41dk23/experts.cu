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

#include <cstdint>

#include "draft.h"
#include "fp4.cuh"

namespace {
// Five draft rows yield 15 routed slots, x is indexed by slot / 3. The arithmetic is the
// target kernel's (the earlier build, v41tiles/decode.cu). Adjacent K=16 steps share one scale.
// Each of eight warps owns exactly the original 40 steps. Merge in warp order.
__global__ void __launch_bounds__(256, 2)
    draft_up_kernel(const uint2* __restrict__ code,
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
        reinterpret_cast<const uint4*>(x) + (slot / dk::kTop) * (K / 8) + w * 80;
    float c[8] = {};
#pragma unroll
    for (int j = 0; j < 20; j++) {
      uint2 v[2];
      unsigned char sc = ONCE(__ldg, sb + j * 32);
#pragma unroll
      for (int i = 0; i < 2; i++) {
        auto p = cb + j * 64 + i * 32;
        v[i] = ONCE(__ldcg, p);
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
    draft_down_kernel(const uint2* __restrict__ code,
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
        auto s = ONCE(__ldg, sb + ((min((w * 5) / 2 + j, 17)) + t * 18) * 32);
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

__global__ void __launch_bounds__(144)
    draft_swiglu_kernel(const half* __restrict__ in, const float* __restrict__ p,
                        half* __restrict__ out, int weighted) {
  const int row = blockIdx.x, t = threadIdx.x;
  const float scale = row < weighted ? __ldg(p + row) : 1.f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int at = i * 144 + t;
    const half2* x = reinterpret_cast<const half2*>(in + row * 2 * dk::kInner);
    const float2 g = __half22float2(x[at]);
    const float2 u = __half22float2(x[at + dk::kInner / 2]);
    auto one = [&](float a, float b) {
      a = fminf(a, 10.f);
      const float s = a / (1.f + expf(-a));
      return s * fmaxf(fminf(b, 10.f), -10.f) * scale;
    };
    reinterpret_cast<half2*>(out + row * dk::kInner)[at] =
        __floats2half2_rn(one(g.x, u.x), one(g.y, u.y));
  }
}
}  // namespace

void dk::draft_up(const ExpertArgs& a, int routes, cudaStream_t stream) {
  draft_up_kernel<<<dim3(2 * kInner / 32, routes), 256, 0, stream>>>(
      a.code, a.scale, a.global, a.x, a.y, a.perm, a.groups, a.off);
}
void dk::draft_down(const ExpertArgs& a, int routes, cudaStream_t stream) {
  draft_down_kernel<<<dim3(kHidden / 64, routes), 256, 0, stream>>>(
      a.code, a.scale, a.global, a.x, a.y, a.perm, a.groups, a.off);
}
void dk::draft_swiglu(const half* gate_up, const float* p, half* out, int n, int weighted,
                      cudaStream_t stream) {
  draft_swiglu_kernel<<<n, 144, 0, stream>>>(gate_up, p, out, weighted);
}
