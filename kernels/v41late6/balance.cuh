// SPDX-License-Identifier: Apache-2.0
// The next half's coefficients of a round's six rows, from the partial sums that settle.cu left in card memory: one block of
// another launch, which waits for nothing and for which nothing waits. slim_settle.cu's sums and instructions.
#pragma once
#include <cuda_runtime.h>

namespace late6 {
constexpr int Sums = 26, Rows = 6, Chunks = 20, Hidden = Chunks * 256;  // a row's 24 products and two squares, over twenty blocks of 256 columns
constexpr int Threads = Rows * 32;
struct Late {
  const float* sums;           // [6, 20, 26], null: no settle is waiting for this launch
  const float *scale, *base;   // [3], [24]
  float *pre, *post, *comb;    // [6, 4], [6, 4], [6, 4, 4]
};

__device__ __forceinline__ float mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float div_full(float a, float b) {
  float z;
  asm("div.full.f32 %0,%1,%2;" : "=f"(z) : "f"(a), "f"(b));
  return z;
}
__device__ __forceinline__ float invrms(float sq, int n) {
  float z;
  const float mean = add(div_full(sq, float(n)), 1.0e-20f);
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(mean));
  return z;
}
__device__ __forceinline__ float expo(float a) {
  float z;
  asm("ex2.approx.f32 %0,%1;" : "=f"(z) : "f"(mul(a, __uint_as_float(0x3fb8aa3b))));
  return z;
}
template <int Off>
__device__ __forceinline__ float sum4(float a) {
  const float b = add(a, __shfl_xor_sync(0xffffu, a, Off * 2));
  return add(b, __shfl_xor_sync(0xffffu, b, Off));
}
__device__ __forceinline__ float balance(float x) {
  constexpr float eps = 1.e-6f;
  float h = fmaxf(x, __shfl_xor_sync(0xffffu, x, 2));
  h = fmaxf(h, __shfl_xor_sync(0xffffu, h, 1));
  float s = expo(add(x, -h));
  s = add(div_full(s, sum4<1>(s)), eps);
  s = div_full(s, add(sum4<4>(s), eps));
#pragma unroll 1
  for (int i = 1; i < 20; ++i) {
    s = div_full(s, add(sum4<1>(s), eps));
    s = div_full(s, add(sum4<4>(s), eps));
  }
  return s;
}

// A warp a row, the first 192 threads of its block. Lanes 0 to 15 hold the 4 x 4 grid, the next eight its weights before and after.
__device__ __forceinline__ void coefficients(const Late& a) {
  const int row = threadIdx.x >> 5, lane = threadIdx.x & 31, k = lane < 16 ? lane + 8 : lane & 7;
  if (row >= Rows || lane >= 24) return;
  const float* from = a.sums + row * (Chunks * Sums);
  float kind = 0.f, square = 0.f;
#pragma unroll 5
  for (int i = 0; i < Chunks; ++i) {
    kind = add(kind, __ldg(from + i * Sums + k));
    square = add(square, __ldg(from + i * Sums + 24));
  }
  const float c = __ldg(a.scale + (k < 8 ? k / 4 : 2)), b = __ldg(a.base + k);
  const float x = add(mul(mul(kind, invrms(square, 4 * Hidden)), c), b);
  const float sig = div_full(1.f, add(1.f, expo(-x)));
  if (lane < 16)
    a.comb[row * 16 + lane] = balance(x);
  else if (lane < 20)
    a.pre[row * 4 + k] = add(sig, 1.e-6f);
  else
    a.post[row * 4 + k - 4] = mul(2.f, sig);
}
}  // namespace late6
