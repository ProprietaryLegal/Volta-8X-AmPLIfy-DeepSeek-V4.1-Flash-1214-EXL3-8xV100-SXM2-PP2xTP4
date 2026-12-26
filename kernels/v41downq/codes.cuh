// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// The shared expert's second matrix as its file has it (Q5_K): 28 bytes for 32 weights of one output column, 2.6 MB a card for 5.9 in FP16.
// Written by v41downq_bind.pack; a weight comes out with the bits that the loader's FP16 matrix has (checked at the start for every weight).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

constexpr int Rows = 6, Groups = 18, K = 32 * Groups, N = 5120, Tile = 32, Tiles = N / Tile;

// Planes of [160 tiles][18 groups][32 lanes]; lane l of a tile holds column 8 ((l >> 2) & 3) + (l & 3) + 4 (l >> 4), as mma.sync wants it.
struct Planes {
  const uint4* low;    // four words of codes
  const uint2* scale;  // step x 2^130 and offset, FP32
  const uint32_t* top; // the fifth word
};
struct Codes {
  uint32_t word[5];
  float step, offset;
};

__device__ __forceinline__ int own_column(int lane) { return 8 * ((lane >> 2) & 3) + (lane & 3) + (lane >> 4) * 4; }

__device__ __forceinline__ Codes load(const Planes& p, int tile, int group, int lane) {
  const int at = (tile * Groups + group) * Tile + lane;
  const uint4 low = __ldcs(p.low + at);
  const uint2 scale = __ldcs(p.scale + at);
  return {{low.x, low.y, low.z, low.w, __ldcs(p.top + at)}, __uint_as_float(scale.x), __uint_as_float(scale.y)};
}

// Places 6 w to 6 w + 5 lie in word w from bit 2 on, five bits each; places 30 and 31 in the words' lowest two bits.
// A code at bits 19 to 23 of a float IS the number code x 2^-130 (up to 2^-125 floats are evenly spaced), so one fused multiply-add gives
// code x step + offset, rounded once.
__device__ __forceinline__ float weight(const Codes& c, int place) {
  uint32_t bits;
  if (place < 30) {
    const int from = 2 + 5 * (place % 6), left = 19 - from;
    bits = (left >= 0 ? c.word[place / 6] << (left >= 0 ? left : 0) : c.word[place / 6] >> (left < 0 ? -left : 0)) & 0xf80000u;
  } else if (place == 30) {
    bits = (c.word[0] & 3) << 19 | (c.word[1] & 3) << 21 | (c.word[2] & 1) << 23;
  } else {
    bits = (c.word[2] & 2) << 18 | (c.word[3] & 3) << 20 | (c.word[4] & 3) << 22;
  }
  return __fmaf_rn(__uint_as_float(bits), c.step, c.offset);
}

__device__ __forceinline__ void unpack(const Codes& c, uint32_t (&w)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const half2 two = __floats2half2_rn(weight(c, 2 * i), weight(c, 2 * i + 1));
    w[i] = *reinterpret_cast<const uint32_t*>(&two);
  }
}
