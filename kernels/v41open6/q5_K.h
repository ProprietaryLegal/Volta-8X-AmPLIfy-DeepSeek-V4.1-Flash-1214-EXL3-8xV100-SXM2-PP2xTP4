// SPDX-License-Identifier: Apache-2.0
// A packed block of 256 values of the embedding (Q5_K), for open6.cu and ../v41tail6/tail6.cu. It must give the bytes of
// dequantize_block_q5_K<half> (csrc/quantization/gguf/dequantize.cuh) as _C_gguf.abi3.so holds it: that is built with
// --use_fast_math, which leaves out the FP16 roundings its source asks for between the steps. Read from its machine code
// (I2F, FMUL, FFMA, F2F.F16.F32): both products in FP32, where they are exact, one fused step, then to FP16.
#pragma once
struct Super {
  half2 dm;
  uint8_t scales[12], high[32], low[128];
};
static_assert(sizeof(Super) == 11 * sizeof(uint4));
__device__ __forceinline__ void scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63, m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}
// The value of one code: its four low bits are half ``k`` of ``low``, the fifth is bit ``bit`` of ``high``.
__device__ __forceinline__ half decoded(float scale, float least, uint8_t low, uint8_t high, int k, int bit) {
  return __float2half_rn(fmaf(scale, float((low >> 4 * k & 15) + (high >> bit & 1) * 16), -least));
}
