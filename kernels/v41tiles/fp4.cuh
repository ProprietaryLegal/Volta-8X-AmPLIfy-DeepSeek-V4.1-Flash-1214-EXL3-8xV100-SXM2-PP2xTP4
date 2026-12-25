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
#pragma once
#include <cuda_fp16.h>

namespace {

// Rebased E8M0 to binary16. The destination stores exponent + 15, so the field
// is b - 112 and the mantissa stays 0 -- one shift, no multiply. Callers keep
// the checkpoint's global factor in gm2, which is what holds b - 112 inside
// fp16's normal range (1..30).
__device__ __forceinline__ half2 e8m0_to_half2(unsigned char b) {
  const unsigned short hb = (unsigned short)((unsigned(b) - 112u) << 10);
  const half hs = __ushort_as_half(hb);
  return __halves2half2(hs, hs);
}

__device__ __forceinline__ unsigned as_uint(half2 h) {
  return __half_as_ushort(__low2half(h)) |
         (unsigned(__half_as_ushort(__high2half(h))) << 16);
}

// Eight FP4 values occupy the high bytes of eight half words before scaling.
// Form their high bytes in parallel. PRMT places zero in each low byte.
__device__ __forceinline__ void byte_fp4(unsigned q, unsigned out[4]) {
  const unsigned evens = ((q << 4) & 0x80808080u) | ((q << 1) & 0x0e0e0e0eu);
  const unsigned odds = (q & 0x80808080u) | ((q >> 3) & 0x0e0e0e0eu);
  out[0] = __byte_perm(evens, 0, 0x2404);
  out[1] = __byte_perm(odds, 0, 0x2404);
  out[2] = __byte_perm(evens, 0, 0x3414);
  out[3] = __byte_perm(odds, 0, 0x3414);
}

// Each quadpair computes one 8-by-8 product. The four share A rows.
#define SKINNY_MMA_8N8K4(C, A0, A1, B0, B1)                         \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ void dot16byte(float (&c)[8], uint4 a, uint4 b,
                                          uint2 v, half2 sc) {
  unsigned t[8];
  byte_fp4(v.x, t);
  byte_fp4(v.y, t + 4);
  // Keep pairs in their original bit layout through the scale multiply.
  // Splitting a pair and repacking it adds shifts and permutes to each MMA.
  unsigned scale = as_uint(sc);
#pragma unroll
  for (int i = 0; i < 8; i++)
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(t[i]) : "r"(t[i]), "r"(scale));
  SKINNY_MMA_8N8K4(c, a.x, a.y, t[0], t[1]);
  SKINNY_MMA_8N8K4(c, a.z, a.w, t[2], t[3]);
  SKINNY_MMA_8N8K4(c, b.x, b.y, t[4], t[5]);
  SKINNY_MMA_8N8K4(c, b.z, b.w, t[6], t[7]);
}

#undef SKINNY_MMA_8N8K4
}  // namespace
