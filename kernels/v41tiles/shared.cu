// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "dmv_load.cuh"
#include "tiles.h"
namespace {
// 36 tiles x two blocks. The eight warps retain the original 20-group
// split and accumulate groups (warp, warp+8, warp+16) in that order.
// Six active rows are contiguous within each of two warp-local stages.
__global__ void __launch_bounds__(256)
    astra1217_shared(XSegs segs, const half* __restrict__ x, int ldx,
                     float2* __restrict__ ws, int* __restrict__ cnt) {
  constexpr int F = kXQ5K, G = 40;
  int sp = blockIdx.y, tg = blockIdx.x;
  __shared__ int last;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int id = blockIdx.x >= segs.s[1].tile0;
  const XSeg& sg = segs.s[id];
  const int t = blockIdx.x - sg.tile0;
  int row = (lane & 3) + (lane >> 4) * 4;
  const int start = 20 * sp + warp, end = 20 * (sp + 1);
  float acc[8] = {};
  constexpr int COLS = 128;
  __shared__ uint4 data[16 * COLS];
  uint4* tile = data + warp * COLS * 2;
  auto slot = [](int c, int r) { return r * 16 + c; };
  XLd<F> a;
  x_load<F>(a, sg, t, start, G, lane);
  auto get = [&](uint4(&buf)[3], int g) {
#pragma unroll
    for (int i = 0; i < 3; i++) {
      int r = (lane >> 4) + 2 * i;
      buf[i] = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + g * 128) +
                     (lane & 15));
    }
  };
  auto put = [&](int offset, const uint4(&buf)[3]) {
#pragma unroll
    for (int i = 0; i < 3; i++) {
      int r = (lane >> 4) + 2 * i;
      tile[offset + slot(lane & 15, r)] = buf[i];
    }
  };
  int off = 0;
  {
    uint4 buf[3];
    get(buf, start);
    put(0, buf);
    __syncwarp();
  }
#pragma unroll 1
  for (int g = start; g < end; g += 8) {
    XLd<F> next;
    {
      if (g + 8 < end) x_load<F>(next, sg, t, g + 8, G, lane);
    }
    uint4 buf[3];
    {
      if (g + 8 < end) get(buf, g + 8);
    }
#pragma unroll
    for (int st = 0; st < 4; st++) {
      uint4 vec[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        int c = st * 4 + j;
        vec[j] = tile[off + slot(c, min(row, 5))];
      }
      uint32_t hw[16];
      x_decode<F>(a, st, hw);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint4 v = vec[j];
        x_mma(acc, v.x, v.y, hw[j * 4], hw[j * 4 + 1]);
        x_mma(acc, v.z, v.w, hw[j * 4 + 2], hw[j * 4 + 3]);
      }
    }
    {
      if (g + 8 < end) {
        off = COLS - off;
        put(off, buf);
        __syncwarp();
      }
    }
    {
      if (g + 8 < end) a = next;
    }
  }

  __syncthreads();
  float2* red = reinterpret_cast<float2*>(data);
#pragma unroll
  for (int j = 0; j < 4; j++)
    red[(warp * 4 + j) * 32 + lane] = make_float2(acc[2 * j], acc[2 * j + 1]);
  __syncthreads();
  int j = warp;
  int m = (lane & 1) + (lane >> 4) * 4 + 2 * (j & 1);
  int col = 8 * ((lane >> 2) & 3) + (lane & 2) + 4 * (j >> 1);
  const int v = threadIdx.x;
  const bool active = v < 128 && m < 6;
  float2 sum{};
  if (active) {
#pragma unroll
    for (int z = 0; z < 8; z++) {
      float2 p = red[z * 128 + v];
      sum.x += p.x;
      sum.y += p.y;
    }
    __stcg(ws + (tg * 2 + sp) * 128 + v, sum);
  }
  __syncthreads();
  // Publish all 96 pairs before claiming the ticket. Exactly two
  // blocks per tile. The second arrival wraps the ticket to zero.
  // No workspace slot can be reused until the next stream launch.
  if (v == 0) {
    __threadfence();
    last = atomicInc(reinterpret_cast<unsigned*>(cnt + tg), 1) == 1;
    if (last) __threadfence();
  }
  __syncthreads();
  if (!last) return;
  if (active) {
    // Only reload the other block. Keep the original order and
    // trailing zero for dmv13 split padding (including signed zero).
    float2 other = __ldcg(ws + (tg * 2 + (sp ^ 1)) * 128 + v);
    float2 a = sp ? other : sum, b = sp ? sum : other;
    *reinterpret_cast<half2*>(sg.out + sg.out_ld * m + t * 32 + col) =
        __floats2half2_rn(((0.f + a.x) + b.x) + 0.f, ((0.f + a.y) + b.y) + 0.f);
  }
}
}  // namespace

void launch_shared6(DensePlanes planes, const void* input, void* y0, void* y1,
                    void* ws, int* counters, cudaStream_t stream) {
  XSegs segs{};
  for (int i = 0; i < 2; i++) {
    segs.s[i] = {static_cast<const uint4*>(planes.codes[i]),
                 static_cast<const uint4*>(planes.high[i]),
                 static_cast<const uint4*>(planes.scale[i]),
                 static_cast<half*>(i ? y1 : y0),
                 576,
                 0,
                 576,
                 i * 18};
  }
  segs.nseg = 2;
  astra1217_shared<<<dim3(36, 2), 256, 0, stream>>>(
      segs, static_cast<const half*>(input), 5120, static_cast<float2*>(ws),
      counters);
}
