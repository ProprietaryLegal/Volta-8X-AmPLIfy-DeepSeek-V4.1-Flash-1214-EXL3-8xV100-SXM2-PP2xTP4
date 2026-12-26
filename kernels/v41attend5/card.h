// SPDX-License-Identifier: Apache-2.0
// What attend5.cu needs of SM70 beyond settle5's: a tensor-core step whose second factor comes by rows.
#pragma once
#include "../v41settle5/card.h"

// As MMA, but the lane brings four columns, 4 (lane >> 4) + 0..3, of the one input lane & 3.
#define MMA_ROWS(C, A0, A1, B0, B1)                                                                                                        \
  asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};" \
               : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                           \
               : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// The thread's and the block's number, read again where they are asked for. What the compiler sees in the loop over the phases as the same each time it
// computes once before the loop, for all phases, and there are no registers to keep all of that.
__device__ __forceinline__ int own_thread() {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}
__device__ __forceinline__ int own_block() {
  int b;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(b));
  return b;
}
