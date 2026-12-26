// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The routed experts' two multiplies of a six-row round in little program: the earlier build's decode.cu (astra1217_up,
// astra1217_down), adapted from the grouped SM70 MoE and QPN code in vLLM, derived from dnv2003/v100-skinny
// (MIT). See LICENSE.v100-skinny here for the retained notice.
//
// The sums and their order are those of decode.cu. There the first multiply's twenty steps are written out one
// after the other, 34.6 KB of program, which every unit has to fetch again in every layer. Here a loop body holds
// Unroll steps. About 64 warps share a unit, so another warp works while one waits for its weights.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "fp4.cuh"

namespace {
struct Six {
  const uint2* code;
  const uint8_t* scale;
  const float* gs;
  const half* x;
  half* y;
  const int *perm, *ids, *off;
};

template <int Unroll>
__global__ void __launch_bounds__(256, 2) slim_up(const Six p) {
  constexpr int K = 5120, N = 1152, G = 320;
  const int grp = blockIdx.y, n = blockIdx.x, l = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int first = p.off[grp], end = p.off[grp + 1];
  if (end <= first) return;
  const int e = p.ids[grp], r = (l & 3) + (l >> 4) * 4;
  const uint2* cb = p.code + ((e * 36 + n) * G + w * 40) * 32 + l;
  const uint8_t* sb = p.scale + ((e * 36 + n) * (G / 2) + w * 20) * 32 + l;
  const half2 gm = __float2half2_rn(p.gs[e] * 16384.f);
  __shared__ float2 parts[8][8][16];
#pragma unroll 1
  for (int beg = first; beg < end; beg += 8) {
    if (beg != first) __syncthreads();
    const int rows = min(8, end - beg);
    const uint4* xr = reinterpret_cast<const uint4*>(p.x) + (p.perm[beg + min(r, rows - 1)] / 6) * (K / 8) + w * 80;
    float c[8] = {};
#pragma unroll Unroll
    for (int j = 0; j < 20; j++) {
      const unsigned char sc = __ldg(sb + j * 32);
      uint2 v[2];
      uint4 a[4];
#pragma unroll
      for (int i = 0; i < 2; i++) v[i] = __ldcg(cb + j * 64 + i * 32);
#pragma unroll
      for (int i = 0; i < 4; i++) a[i] = xr[4 * j + i];
      const half2 sm = __hmul2(e8m0_to_half2(sc), gm);
#pragma unroll
      for (int i = 0; i < 2; i++) dot16byte(c, a[2 * i], a[2 * i + 1], v[i], sm);
    }
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const int row = (l & 1) + (i & 2) + (l >> 4) * 4, pair = (l & 12) + (l & 2) / 2 + (i >> 2) * 2;
      if (row < rows) parts[w][row][pair ^ ((row & 1) * 2)] = make_float2(c[i], c[i + 1]);
    }
    __syncthreads();
    const int row = threadIdx.x / 16, col = threadIdx.x % 16;
    if (row < rows) {
      float2 v{};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float2 q = parts[k][row][col ^ ((row & 1) * 2)];
        v.x += q.x, v.y += q.y;
      }
      reinterpret_cast<half2*>(p.y)[p.perm[beg + row] * (N / 2) + n * 16 + col] = __floats2half2_rn(v.x, v.y);
    }
  }
}

// Two adjacent tiles share the inputs. Warp w holds steps 5 w .. 5 w + 4 of 36; warp 7 has one.
template <int Unroll>
__global__ void __launch_bounds__(256, 3) slim_down(const Six p) {
  constexpr int NT = 2, K = 576, N = 5120, G = 36;
  const int grp = blockIdx.y, l = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int first = p.off[grp], end = p.off[grp + 1];
  if (end <= first) return;
  const int e = p.ids[grp], tile = e * (N / 32) + blockIdx.x * NT, r = (l & 3) + (l >> 4) * 4;
  const uint2* cb = p.code + tile * G * 32 + l;
  const uint8_t* sb = p.scale + tile * (G / 2) * 32 + l;
  const half2 gm = __float2half2_rn(p.gs[e] * 16384.f);
  __shared__ float2 parts[8][NT][8][16];
#pragma unroll 1
  for (int beg = first; beg < end; beg += 8) {
    if (beg != first) __syncthreads();
    const int rows = min(8, end - beg);
    const half* xr = p.x + (r < rows ? p.perm[beg + r] : 0) * K;
    float c[NT][8] = {};
#pragma unroll Unroll
    for (int g = w * 5; g < min(w * 5 + 5, G); g++) {
      uint2 v[NT];
      half2 factor[NT];
#pragma unroll
      for (int t = 0; t < NT; t++) {
        v[t] = __ldcs(cb + (g + t * G) * 32);
        factor[t] = __hmul2(e8m0_to_half2(__ldg(sb + (g / 2 + t * 18) * 32)), gm);
      }
      uint4 a{}, b{};
      if (r < rows) {
        a = *reinterpret_cast<const uint4*>(xr + g * 16);
        b = *reinterpret_cast<const uint4*>(xr + g * 16 + 8);
      }
#pragma unroll
      for (int t = 0; t < NT; t++) dot16byte(c[t], a, b, v[t], factor[t]);
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int row = (l & 1) + (i & 2) + (l >> 4) * 4, pair = (l & 12) + (l & 2) / 2 + (i >> 2) * 2;
        if (row < rows) parts[w][t][row][pair ^ ((row & 1) * 2)] = make_float2(c[t][i], c[t][i + 1]);
      }
    }
    __syncthreads();
    const int row = threadIdx.x / 32, t = (threadIdx.x / 16) % NT, col = threadIdx.x % 16;
    if (row < rows) {
      float2 v{};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float2 q = parts[k][t][row][col ^ ((row & 1) * 2)];
        v.x += q.x, v.y += q.y;
      }
      reinterpret_cast<half2*>(p.y)[p.perm[beg + row] * (N / 2) + (blockIdx.x * NT + t) * 16 + col] = __floats2half2_rn(v.x, v.y);
    }
  }
}
}  // namespace

// down 0: the first multiply (36 tiles an expert), 1: the second (80 pairs of tiles). `unroll` steps in a loop body.
extern "C" int slim_six(int down, int unroll, const void* const* p, void* y, cudaStream_t stream) {
  const Six s{static_cast<const uint2*>(p[0]), static_cast<const uint8_t*>(p[1]), static_cast<const float*>(p[2]), static_cast<const half*>(p[3]),
              static_cast<half*>(y), static_cast<const int*>(p[4]), static_cast<const int*>(p[5]), static_cast<const int*>(p[6])};
  const dim3 grid(down ? 80 : 36, 36);
  switch (down * 100 + unroll) {
#define CASE(DOWN, U, K) \
  case DOWN * 100 + U: K<U><<<grid, 256, 0, stream>>>(s); break;
    CASE(0, 1, slim_up) CASE(0, 2, slim_up) CASE(0, 4, slim_up) CASE(0, 5, slim_up) CASE(1, 1, slim_down) CASE(1, 2, slim_down)
#undef CASE
    default: return -1;
  }
  return cudaGetLastError();
}
