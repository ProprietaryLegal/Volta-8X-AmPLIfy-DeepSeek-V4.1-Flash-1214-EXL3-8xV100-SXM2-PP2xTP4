// SPDX-License-Identifier: Apache-2.0
// What down5.cu needs of SM70 beyond settle5's: the product of two pairs of FP16. on_cpu/card.h has the same for a CPU run.
#pragma once
#include "../v41settle5/card.h"

__device__ __forceinline__ uint32_t times(uint32_t a, uint32_t b) {
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(a) : "r"(a), "r"(b));
  return a;
}
// The block's number, read again where it is asked for: what the compiler sees as the same in each turn of a loop it computes before the loop and keeps in
// registers, and there are none to spare.
__device__ __forceinline__ int own_block() {
  int b;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(b));
  return b;
}
