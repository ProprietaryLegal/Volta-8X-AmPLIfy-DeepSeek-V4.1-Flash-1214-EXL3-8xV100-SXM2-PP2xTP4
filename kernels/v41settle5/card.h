// SPDX-License-Identifier: Apache-2.0
// What settle5.cu needs of SM70 beyond CUDA C++: guess6's packets and waits, and the short forms of a root, a quotient and e^x that the target's transition uses.
#pragma once
#include <cstdint>

#include "../v41guess6/card.h"

__device__ __forceinline__ float rsqrt_ftz(float a) {
  float z;
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(a));
  return z;
}
__device__ __forceinline__ float div_full(float a, float b) {
  float z;
  asm("div.full.f32 %0,%1,%2;" : "=f"(z) : "f"(a), "f"(b));
  return z;
}
__device__ __forceinline__ float exponential(float a) {
  float z;
  asm("ex2.approx.f32 %0,%1;" : "=f"(z) : "f"(__fmul_rn(a, __uint_as_float(0x3fb8aa3b))));
  return z;
}
