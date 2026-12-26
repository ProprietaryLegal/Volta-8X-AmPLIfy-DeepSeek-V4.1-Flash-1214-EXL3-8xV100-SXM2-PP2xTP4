// SPDX-License-Identifier: Apache-2.0
// Block-FP8 matrix kernels for the V4.1 drafter on sm_70 tensor cores, one to six rows.
//
// Weights: E4M3 codes with one UE8M0 scale per 32 x 32 block, packed once at load as
// [tile N/32][group K/16][lane 32] x 16 codes, in the operand order of mma.m8n8k4.
// A code turns into binary16 by moving bits: ((b & 0x7f) << 7) | ((b & 0x80) << 8) is the
// code's value times 2^-8, exact, subnormals included. The block scale never touches the
// FP16 weight. It is a power of two, so the FP32 accumulator is moved from one block's unit
// to the next block's by an exact multiply, and to the true unit once at the end.
//
// Sum of an output: each of W warps adds its own K segment in ascending K, then the W
// partials are added in warp order in FP32 and rounded once to FP16.
//
// Several weights with one K share a launch (wq_a with wkv, gate with up, three wkv).
// The idea of tensor cores for block FP8 from two rows on, with the scale as a factor on
// 32-wide sums, was published in 1CatAI/1CatRT #2063. No code of it was copied.
#pragma once
#include <cuda_fp16.h>

#include <cstdint>

#include "draft.h"
#include "mma.cuh"

namespace {
// Bytes 0 and 2 hold one adjacent-K pair, bytes 1 and 3 the next one.
__device__ __forceinline__ void pairs(uint32_t w, uint32_t& lo, uint32_t& hi) {
  const uint32_t a = (w & 0x007f007fu) << 7;
  const uint32_t s = w << 8;
  lo = a | (s & 0x80008000u);
  hi = ((w & 0x7f007f00u) >> 1) | (w & 0x80008000u);
}

struct Block {
  uint4 w[2], x[4];
  int s;
};

// One 32-column tile, W * 32 threads. `block` counts the tiles of all segments.
template <int W, int B, int Depth>
__device__ __forceinline__ void dense8_tile(const dk::DenseArgs& a, int block) {
  constexpr int K = W * B * 32;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int id = 0;
#pragma unroll
  for (int i = 1; i < dk::kSegs; ++i)
    if (i < a.nseg && block >= a.s[i].tile0) id = i;
  const dk::DenseSeg& sg = a.s[id];
  const int tile = block - sg.tile0;
  const int r = (lane & 3) + (lane >> 4) * 4;
  const bool live = r < a.rows;
  const uint4* wp = sg.w + (size_t(tile) * (K / 16) + warp * B * 2) * 32 + lane;
  const uint8_t* sp = sg.scale + tile * (K / 32) + warp * B;
  const uint4* xp = reinterpret_cast<const uint4*>(sg.x + size_t(r) * sg.xld +
                                                   warp * B * 32);
  auto fetch = [&](Block& b, int j) {
    b.s = __ldg(sp + j);
#pragma unroll
    for (int i = 0; i < 2; ++i) b.w[i] = ONCE(__ldcg, wp + (j * 2 + i) * 32);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      b.x[i] = live ? __ldg(xp + j * 4 + i) : make_uint4(0, 0, 0, 0);
  };
  float c[8] = {};
  Block ring[Depth];
#pragma unroll
  for (int d = 0; d < Depth; ++d)
    if (d < B) fetch(ring[d], d);
  int unit = ring[0].s;
#pragma unroll 1
  for (int j0 = 0; j0 < B; j0 += Depth) {
#pragma unroll
    for (int d = 0; d < Depth; ++d) {
      const int j = j0 + d;
      if (j >= B) break;
      const Block b = ring[d];
      if (j) {
        const int next = b.s;
        const float move = __uint_as_float(uint32_t(127 + unit - next) << 23);
        unit = next;
#pragma unroll
        for (int i = 0; i < 8; ++i) c[i] = __fmul_rn(c[i], move);
      }
      if (j + Depth < B) fetch(ring[d], j + Depth);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t q[4] = {b.w[i].x, b.w[i].y, b.w[i].z, b.w[i].w};
        const uint4 x0 = b.x[2 * i], x1 = b.x[2 * i + 1];
        const uint32_t xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          uint32_t lo, hi;
          pairs(q[k], lo, hi);
          DK_MMA(c, xv[2 * k], xv[2 * k + 1], lo, hi);
        }
      }
    }
  }
  const float last = __uint_as_float(uint32_t(unit + 8) << 23);
  __shared__ float2 part[W][dk::kMaxRows][16];
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    const int row = (lane & 1) + (i & 2) + (lane >> 4) * 4;
    const int pair = (lane & 12) + (lane & 2) / 2 + (i >> 2) * 2;
    if (row < a.rows)
      part[warp][row][pair] =
          make_float2(__fmul_rn(c[i], last), __fmul_rn(c[i + 1], last));
  }
  __syncthreads();
  const int row = threadIdx.x / 16, pair = threadIdx.x % 16;
  if (row < a.rows) {
    float2 v = part[0][row][pair];
#pragma unroll
    for (int w = 1; w < W; ++w) {
      const float2 p = part[w][row][pair];
      v.x = __fadd_rn(v.x, p.x);
      v.y = __fadd_rn(v.y, p.y);
    }
    *reinterpret_cast<half2*>(sg.y + size_t(row) * sg.yld + tile * 32 + pair * 2) =
        __floats2half2_rn(v.x, v.y);
  }
}
}  // namespace
