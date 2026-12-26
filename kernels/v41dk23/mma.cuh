// SPDX-License-Identifier: Apache-2.0
// One tensor-core step on sm_70: C[8 x 8] += A[8 x 4] B[4 x 8], FP16 in, FP32 sums.
// Each quad pair (lanes q*4..q*4+3 and 16+q*4..16+q*4+3) runs its own product.
//   A, row order: the lane holds row (lane & 3) + 4 * (lane >> 4), K 0..3 in two registers.
//   B, col order: the lane holds column (lane & 3) + 4 * (lane >> 4), K 0..3.
//   B, row order: the lane holds K = lane & 3, columns 4 * (lane >> 4) + 0..3.
//   C: register i of the lane is row (lane & 1) + (i & 2) + 4 * (lane >> 4),
//      column (lane & 2) + 4 * (i >> 2) + (i & 1).
// The tests check every one of these positions against FP64 products.
#pragma once
#include <cuda_fp16.h>

#include <cstdint>

#define DK_MMA_ORDER(ORDER, C, A0, A1, B0, B1)                      \
  asm volatile("mma.sync.aligned.m8n8k4." ORDER                     \
               ".f32.f16.f16.f32 "                                  \
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "    \
               "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                       \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))
#define DK_MMA(C, A0, A1, B0, B1) DK_MMA_ORDER("row.col", C, A0, A1, B0, B1)
#define DK_MMA_RR(C, A0, A1, B0, B1) DK_MMA_ORDER("row.row", C, A0, A1, B0, B1)

namespace dk {
__device__ __forceinline__ half2 as_half2(uint32_t v) {
  return *reinterpret_cast<const half2*>(&v);
}
__device__ __forceinline__ uint32_t as_bits(half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ int frag_row(int lane, int i) {
  return (lane & 1) + (i & 2) + (lane >> 4) * 4;
}
__device__ __forceinline__ int frag_col(int lane, int i) {
  return ((lane >> 2) & 3) * 8 + (lane & 2) + (i >> 2) * 4 + (i & 1);
}
}  // namespace dk
