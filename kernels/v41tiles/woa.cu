// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "dmv_load.cuh"
#include "tiles.h"

namespace {

// Wo_a consists of two disjoint 4096-by-1024 products. A CTA owns
// one 32-column tile and keeps the two original splits in shared memory.
// Warp w still accumulates groups w and w+8 within its half of K.
__global__ void __launch_bounds__(512)
    astra1217_woa(XSegs segs, const half* __restrict__ x) {
  constexpr int groups = 32, ldx = 8192;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int sp = warp / 8, k = warp % 8;
  const int id = blockIdx.x >= segs.s[1].tile0;
  const XSeg& sg = segs.s[id];
  const int t = blockIdx.x - sg.tile0;
  x += sg.x_off;
  int row = (lane & 3) + (lane >> 4) * 4;
  const int span = groups / 2;
  const int end = (sp + 1) * span;
  float acc[8] = {};

  __shared__ float2 red[16 * 128];
  XLd<kXQ5K> a;
#pragma unroll 1
  for (int g = sp * span + k; g < end; g += 8) {
    x_load<kXQ5K>(a, sg, t, g, groups, lane);
#pragma unroll
    for (int st = 0; st < 4; st++) {
      uint32_t hw[16];
      x_decode<kXQ5K>(a, st, hw);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        int c = st * 4 + j;

        uint4 v = __ldg(
            reinterpret_cast<const uint4*>(x + min(row, 5) * ldx + g * 128) +
            c);
        x_mma(acc, v.x, v.y, hw[j * 4], hw[j * 4 + 1]);
        x_mma(acc, v.z, v.w, hw[j * 4 + 2], hw[j * 4 + 3]);
      }
    }
  }
  // Preserve both eight-way reductions and the final FP32 split sum.
#pragma unroll
  for (int j = 0; j < 4; j++)
    red[(warp * 4 + j) * 32 + lane] = make_float2(acc[2 * j], acc[2 * j + 1]);
  __syncthreads();
  if (threadIdx.x < 128) {
    int v = threadIdx.x;
    int j = v / 32;
    int m = (lane & 1) + (lane >> 4) * 4 + 2 * (j & 1);
    int col = 8 * ((lane >> 2) & 3) + (lane & 2) + 4 * (j >> 1);
    if (m < 6) {
      float2 sums[2] = {};
#pragma unroll
      for (int split = 0; split < 2; split++) {
#pragma unroll
        for (int z = 0; z < 8; z++) {
          float2 p = red[(split * 8 + z) * 128 + v];
          sums[split].x += p.x;
          sums[split].y += p.y;
        }
      }
      *reinterpret_cast<half2*>(sg.out + sg.out_ld * m + t * 32 + col) =
          __floats2half2_rn(sums[0].x + sums[1].x, sums[0].y + sums[1].y);
    }
  }
}
}  // namespace

void launch_woa6(DensePlanes planes, const void* x, void* y,
                 cudaStream_t stream) {
  XSegs segs{};
  segs.nseg = 2;
  for (int i = 0; i < 2; i++) {
    segs.s[i] = {static_cast<const uint4*>(planes.codes[i]),
                 static_cast<const uint4*>(planes.high[i]),
                 static_cast<const uint4*>(planes.scale[i]),
                 static_cast<half*>(y) + 1024 * i,
                 2048,
                 4096 * i,
                 1024,
                 32 * i};
  }
  astra1217_woa<<<64, 512, 0, stream>>>(segs, static_cast<const half*>(x));
}
