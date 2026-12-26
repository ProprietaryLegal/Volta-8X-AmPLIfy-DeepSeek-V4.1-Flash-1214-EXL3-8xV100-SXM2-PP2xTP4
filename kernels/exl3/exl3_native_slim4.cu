// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// exl3_native_rows4.so (VLLM_V41_EXL3_NATIVE_ROWS4): the native experts' two multiplies of a six-row round, with the words of exl3_native.so's four
// launches. The multiplies are astra1217_up and astra1217_down in the little programs of v41slim's slim_experts.cu, adapted from
// the grouped SM70 MoE and QPN code in vLLM, derived from dnv2003/v100-skinny (MIT). The notice is LICENSES/MIT-v100-skinny.txt of this repository.
//
// Three things are other here, no sum and no order in a sum:
// - A tile has four rows. A multiply of the card makes eight in four machine steps; the steps 1 and 3 make its rows 2, 3, 6 and 7. Here a tile's rows
//   are the other four, nobody reads those, and kernels/halve.py takes the two steps out of the machine code. Most experts of a round have
//   one or two rows; one with five or six goes through its weights twice.
// - No plan. Row r of the grid stands for route r: its blocks find in the 36 ids which routes have the same expert, and leave if one of them comes
//   before r or the expert is not native. The first multiply's block 0 of a row writes down what it found, for the second.
// - The first multiply makes the activation too: gate's and up's tile with the same columns meet in one word a pair of values.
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
  half* y;            // first multiply: the activation; second: the routes' rows
  const int *ids, *slot;
  int count;
  unsigned* met;      // [36 routes][288], Empty between launches
  uint4* found;       // [36]: the routes same_expert gives for a route, a byte each, the expert, how many; the first multiply leaves them for the second
};

// The native routes with this one's expert, as bits; none where one of them comes before it.
__device__ __forceinline__ uint64_t same_expert(const Six& p, int route, int& e) {
  const int l = threadIdx.x & 31, id = p.ids[route];
  e = p.slot[id];
  const unsigned low = __ballot_sync(~0u, p.ids[l] == id), high = __ballot_sync(~0u, l < 4 && p.ids[32 + (l & 3)] == id);
  const uint64_t all = static_cast<uint64_t>(high) << 32 | low;
  return e < p.count && __ffsll(all) == route + 1 ? all : 0;
}
// The k-th of these routes, k < 4.
__device__ __forceinline__ int route_of(uint64_t left, int k) {
#pragma unroll
  for (int i = 0; i < 3; i++) left = i < k ? left & (left - 1) : left;
  return __ffsll(left) - 1;
}
__device__ __forceinline__ uint64_t after(uint64_t left) {  // the tile's four
#pragma unroll
  for (int i = 0; i < 4; i++) left &= left - 1;
  return left;
}

constexpr unsigned Empty = 0x7f7f7f7fu;  // a NaN that rounding never makes
// act.cu's words. Its division has a second road for divisors out of the common range, a call; here the inputs come from FP16, so |a| is 0 or at least
// 2^-24, and below a = -40 the quotient times b, |b| <= 10, is a zero in FP16 with its sign, as is the product written for it. In between the steps are
// the ones the compiler writes for the common range, which round once.
__device__ __forceinline__ float activation(float a, float b) {
  a = a > 10.f ? 10.f : a;
  b = b > 10.f ? 10.f : b;
  b = b < -10.f ? -10.f : b;
  const float by = __fadd_rn(1.f, expf(-a));
  float inverse;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inverse) : "f"(by));
  inverse = __fmaf_rn(inverse, __fmaf_rn(-by, inverse, 1.f), inverse);
  const float near = __fmaf_rn(a, inverse, 0.f);
  const float quotient = __fmaf_rn(inverse, __fmaf_rn(-by, near, a), near);
  return __fmul_rn((a < -40.f && a >= -65504.f) || a == 0.f ? __fmul_rn(a, 1e-20f) : quotient, b);
}
// Two columns of a route's row, from a tile of gate or from the tile of up with the same columns. The first of the two leaves its value in the word
// both know; the second finds it there, makes the activation of both and leaves the word empty: no launch stands between the two multiplies.
__device__ __forceinline__ void meet(const Six& p, int route, int n, int col, half2 mine) {
  const int at = route * 288 + n % 18 * 16 + col;
  const unsigned found = atomicExch(p.met + at, *reinterpret_cast<const unsigned*>(&mine));
  if (found == Empty) return;
  asm volatile("st.volatile.global.u32 [%0], %1;" : : "l"(p.met + at), "r"(Empty) : "memory");
  const half2 other = *reinterpret_cast<const half2*>(&found);
  const float2 a = __half22float2(n < 18 ? mine : other), b = __half22float2(n < 18 ? other : mine);
  reinterpret_cast<half2*>(p.y)[at] = __floats2half2_rn(activation(a.x, b.x), activation(a.y, b.y));
}

// A pointer that the compiler keeps and steps; else it makes the address anew from the index before every load, a tenth of the loop.
#ifndef STEP
#define STEP(p) asm("" : "+l"(p))
#endif

constexpr int MT = 4;
// The row of its tile whose inputs this lane gives the multiply; MT where that is one of the rows without steps.
__device__ __forceinline__ int row_of(int l) { return l & 2 ? MT : (l & 1) + (l >> 4) * 2; }

template <int Unroll>
__global__ void __launch_bounds__(256, 2) up_four(const Six p) {
  constexpr int K = 5120, G = 320;
  const int n = blockIdx.x, l = threadIdx.x & 31, w = threadIdx.x >> 5, r = row_of(l);
  int e;
  uint64_t left = same_expert(p, blockIdx.y, e);
  if (!n && !threadIdx.x) {
    uint64_t routes = 0;
    int k = 0;
#pragma unroll 1
    for (uint64_t m = left; m; m &= m - 1, k++) routes |= static_cast<uint64_t>(__ffsll(m) - 1) << 8 * k;
    p.found[blockIdx.y] = make_uint4(static_cast<unsigned>(routes), static_cast<unsigned>(routes >> 32), e, k);
  }
  if (!left) return;
  const uint2* cb = p.code + ((e * 36 + n) * G + w * 40) * 32 + l;
  const uint8_t* sb = p.scale + ((e * 36 + n) * (G / 2) + w * 20) * 32 + l;
  const half2 gm = __float2half2_rn(p.gs[e] * 16384.f);
  __shared__ float2 parts[8][MT][16];
#pragma unroll 1
  while (true) {
    const int rows = min(MT, __popcll(left));
    const uint4* xr = reinterpret_cast<const uint4*>(p.x) + (route_of(left, min(r, rows - 1)) / 6) * (K / 8) + w * 80;
    float c[8] = {};
    const uint2* code = cb;
    const uint8_t* scale = sb;
#pragma unroll 1
    for (int turns = 20 / Unroll; turns; turns--) {
      STEP(code); STEP(scale); STEP(xr);
#pragma unroll
      for (int j = 0; j < Unroll; j++) {
        const unsigned char sc = __ldg(scale + j * 32);
        uint2 v[2];
        uint4 a[4];
#pragma unroll
        for (int i = 0; i < 2; i++) v[i] = __ldcg(code + j * 64 + i * 32);
        if (r < rows) {  // the other lanes' words would go into rows nobody reads: half of the card's work for its first cache
#pragma unroll
          for (int i = 0; i < 4; i++) a[i] = __ldg(xr + 4 * j + i);
        }
        const half2 sm = __hmul2(e8m0_to_half2(sc), gm);
#pragma unroll
        for (int i = 0; i < 2; i++) dot16byte(c, a[2 * i], a[2 * i + 1], v[i], sm);
      }
      code += 64 * Unroll, scale += 32 * Unroll, xr += 4 * Unroll;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
      const int row = (l & 1) + (l >> 4) * 2, pair = (l & 12) + (l & 2) / 2 + (i >> 2) * 2;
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
      meet(p, route_of(left, row), n, col, __floats2half2_rn(v.x, v.y));
    }
    if (rows < MT || !(left = after(left))) return;
    __syncthreads();
  }
}

// Two adjacent tiles share the inputs. Warp w holds steps 5 w .. 5 w + 4 of 36; warp 7 has one.
__global__ void __launch_bounds__(256, 4) down_four(const Six p) {
  constexpr int NT = 2, K = 576, N = 5120, G = 36;
  const int l = threadIdx.x & 31, w = threadIdx.x >> 5, r = row_of(l);
  const uint4 same = p.found[blockIdx.y];
  if (!same.w) return;
  const int e = same.z;
  const int tile = e * (N / 32) + blockIdx.x * NT;
  const uint2* cb = p.code + tile * G * 32 + l;
  const uint8_t* sb = p.scale + tile * (G / 2) * 32 + l;
  const half2 gm = __float2half2_rn(p.gs[e] * 16384.f);
  __shared__ float2 parts[8][NT][MT][16];
#pragma unroll 1
  for (int left = same.w;;) {
    const int rows = min(MT, left);
    const unsigned routes = left == static_cast<int>(same.w) ? same.x : same.y;
    const half* xr = p.x + (routes >> 8 * (r & 3) & 255) * K + w * 5 * 16;
    float c[NT][8] = {};
    const uint2* code = cb + w * 5 * 32;
#pragma unroll 1
    for (unsigned g = w * 5; g < min(w * 5 + 5, G); g++) {
      STEP(code); STEP(xr);
      const uint8_t* scale = sb + g / 2 * 32;
      uint2 v[NT];
      half2 factor[NT];
#pragma unroll
      for (int t = 0; t < NT; t++) {
        v[t] = __ldcs(code + t * G * 32);
        factor[t] = __hmul2(e8m0_to_half2(__ldg(scale + t * 18 * 32)), gm);
      }
      uint4 a, b;
      if (r < rows) {
        a = __ldg(reinterpret_cast<const uint4*>(xr));
        b = __ldg(reinterpret_cast<const uint4*>(xr + 8));
      }
#pragma unroll
      for (int t = 0; t < NT; t++) dot16byte(c[t], a, b, v[t], factor[t]);
      code += 32, xr += 16;
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
#pragma unroll
      for (int i = 0; i < 8; i += 4) {
        const int row = (l & 1) + (l >> 4) * 2, pair = (l & 12) + (l & 2) / 2 + (i >> 2) * 2;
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
      reinterpret_cast<half2*>(p.y)[(routes >> 8 * row & 255) * (N / 2) + (blockIdx.x * NT + t) * 16 + col] = __floats2half2_rn(v.x, v.y);
    }
    if ((left -= MT) <= 0) return;
    __syncthreads();
  }
}
}  // namespace

// x, y: down 0 the round's inputs [6, 5120] and the activations [36, 576], down 1 these and the routes' rows [36, 5120].
extern "C" int slim_four(int down, const void* codes, const void* scales, const void* globals, const void* x, const int* ids, const int* slot, int count,
                         void* met, void* found, void* y, cudaStream_t stream) {
  const Six s{static_cast<const uint2*>(codes), static_cast<const uint8_t*>(scales), static_cast<const float*>(globals), static_cast<const half*>(x),
              static_cast<half*>(y), ids, slot, count, static_cast<unsigned*>(met), static_cast<uint4*>(found)};
  if (down)
    down_four<<<dim3(80, 36), 256, 0, stream>>>(s);
  else
    up_four<4><<<dim3(36, 36), 256, 0, stream>>>(s);
  return cudaGetLastError();
}
