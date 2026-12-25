// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "dmv_load.cuh"
#include "tiles.h"
namespace {
// Four warps accumulate every fourth group in order. Each warp owns
// its 128-vector stage, or two such stages for the pipelined variants.
// A load reads two contiguous rows. Every lane participates in the MMA,
// and the final store masks the two unused rows.
template <int F, int G, bool Pipeline, bool BankXor = false>
__global__ void __launch_bounds__(128)
    astra1217_dense(XSegs segs, const half* __restrict__ x, int ldx) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int id = F == kXQ8 && blockIdx.x >= segs.s[1].tile0;
  const XSeg& sg = segs.s[id];
  const int t = blockIdx.x - sg.tile0;
  int row = (lane & 3) + (lane >> 4) * 4;
  const int end = G;
  float acc[8] = {};
  __shared__ uint4 data[Pipeline ? 1024 : 512];
  uint4* tile = data + ((Pipeline ? 256 : 128) * warp);
  XLd<F> a;
  if constexpr (Pipeline) x_load<F>(a, sg, t, warp, G, lane);
  auto get = [&](uint4(&buf)[3], int g) {
#pragma unroll
    for (int i = 0; i < 3; i++) {
      int r = (lane >> 4) + 2 * i;
      buf[i] = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + g * 128) +
                     (lane & 15));
    }
  };
  // In each eight-lane write group, steer each vector to a different
  // group of four 32-bit banks. Keep the reads at fixed c broadcasts.
  auto slot = [](int c, int r) {
    return c * 8 + (BankXor ? (r ^ (c & 7)) : r);
  };
  auto put = [&](int offset, const uint4(&buf)[3]) {
#pragma unroll
    for (int i = 0; i < 3; i++) {
      int r = (lane >> 4) + 2 * i;
      tile[offset + slot(lane & 15, r)] = buf[i];
    }
  };
  int off = 0;
  if constexpr (Pipeline) {
    uint4 buf[3];
    get(buf, warp);
    put(0, buf);
    __syncwarp();
  }
#pragma unroll 1
  for (int g = warp; g < end; g += 4) {
    XLd<F> next;
    if constexpr (Pipeline) {
      if (g + 4 < end) x_load<F>(next, sg, t, g + 4, G, lane);
    } else
      x_load<F>(a, sg, t, g, G, lane);
    uint4 buf[3];
    if constexpr (!Pipeline) {
      get(buf, g);
      put(0, buf);
      __syncwarp();
    }
    if constexpr (Pipeline) {
      if (g + 4 < end) get(buf, g + 4);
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
    if constexpr (!Pipeline) __syncwarp();
    if constexpr (Pipeline) {
      if (g + 4 < end) {
        off ^= 128;
        put(off, buf);
        __syncwarp();
      }
    }
    if constexpr (Pipeline) {
      if (g + 4 < end) a = next;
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
  if (m < 6) {
    float2 sum{};
#pragma unroll
    for (int z = 0; z < 4; z++) {
      float2 p = red[z * 128 + threadIdx.x];
      sum.x += p.x;
      sum.y += p.y;
    }
    *reinterpret_cast<half2*>(sg.out + sg.out_ld * m + t * 32 + col) =
        __floats2half2_rn(sum.x, sum.y);
  }
}
}  // namespace

void launch_dense6(DenseInput width, bool bank_xor, DensePlanes planes,
                   const void* input, void* y0, void* y1, cudaStream_t stream) {
  const auto* x = static_cast<const half*>(input);
  XSegs segs{};
  auto set = [&](int i, int n, int tile0, void* dest) {
    segs.s[i] = {static_cast<const uint4*>(planes.codes[i]),
                 static_cast<const uint4*>(planes.high[i]),
                 static_cast<const uint4*>(planes.scale[i]),
                 static_cast<half*>(dest),
                 n,
                 0,
                 n,
                 tile0};
  };
  switch (width) {
    case DenseInput::Qkv:
      segs.nseg = 2;
      set(0, 1280, 0, y0);
      set(1, 512, 40, y1);
      astra1217_dense<kXQ8, 40, true><<<56, 128, 0, stream>>>(segs, x, 5120);
      break;
    case DenseInput::Query:
      segs.nseg = 1;
      set(0, 8192, 0, y0);
      if (bank_xor)
        astra1217_dense<kXQ5K, 10, false, true>
            <<<256, 128, 0, stream>>>(segs, x, 1280);
      else
        astra1217_dense<kXQ5K, 10, false>
            <<<256, 128, 0, stream>>>(segs, x, 1280);
      break;
    case DenseInput::Output:
      segs.nseg = 1;
      set(0, 5120, 0, y0);
      if (bank_xor)
        astra1217_dense<kXQ5K, 16, true, true>
            <<<160, 128, 0, stream>>>(segs, x, 2048);
      else
        astra1217_dense<kXQ5K, 16, true>
            <<<160, 128, 0, stream>>>(segs, x, 2048);
      break;
  }
}
