// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// The six-row dense projections in little program. Sums and their order are those of the earlier build's dense.cu,
// woa.cu (Apache-2.0) and retry.cu: only what is written once instead of several times differs.
//
// Why: between two uses of a launch the experts empty the card's second-level cache and the layer's other
// programs (about 240 KB) the 128 KB of program a compute unit keeps. A launch then waits for its own
// program: about 0.5 us a KB, 20 us a layer for the four projections (gap_code.py). Here wq_b, wo_a and
// wo_b (all Q5_K) are ONE program, so the second and third find it in the unit, and the four 32-weight
// steps of a group are one loop body, the group's planes handed down a step each time.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "dmv_load.cuh"

namespace {
struct Slim {
  XSeg s[2];
  const half* x;
  int ldx, groups;
  int chains;  // warps that share a split: warp w adds groups w, w + chains, ... in order
  int splits;  // halves of K with a sum of their own, added last
};

template <int F>
__device__ __forceinline__ void hand_down(XLd<F>& a) {
#pragma unroll
  for (int st = 0; st < 3; ++st)
#pragma unroll
    for (int j = 0; j < (F == kXQ8 ? 2 : 1); ++j) a.c[st][j] = a.c[st + 1][j];
  a.sc.x = a.sc.y, a.sc.y = a.sc.z, a.sc.z = a.sc.w;
  if constexpr (F == kXQ5K) a.hi.x = a.hi.y, a.hi.y = a.hi.z, a.hi.z = a.hi.w;
}

// One 32-column tile a block; 4 KB of shared memory a warp hold this group's inputs and the next one's.
__global__ void slim5(Slim p) {
  extern __shared__ uint4 data[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const XSeg& sg = p.s[blockIdx.x >= p.s[1].tile0];
  const int t = blockIdx.x - sg.tile0, row = min((lane & 3) + (lane >> 4) * 4, 5);
  const half* x = p.x + sg.x_off;
  const int part = warp / p.chains, span = p.groups / p.splits;
  const int first = part * span + warp % p.chains, end = (part + 1) * span;
  uint4* tile = data + 256 * warp;
  auto slot = [](int c, int r) { return c * 8 + (r ^ (c & 7)); };
  XLd<kXQ5K> now, next;
  uint4 buf[3];
  float acc[8] = {};
  int off = 0;
#pragma unroll 1
  for (int g = first - p.chains;;) {
    const int ahead = g + p.chains;
    if (ahead < end) {
      x_load<kXQ5K>(next, sg, t, ahead, p.groups, lane);
#pragma unroll
      for (int i = 0; i < 3; ++i)
        buf[i] = __ldg(reinterpret_cast<const uint4*>(x + ((lane >> 4) + 2 * i) * p.ldx + ahead * 128) + (lane & 15));
    }
    if (g >= first) {
#pragma unroll 1
      for (int st = 0; st < 4; ++st) {
        uint4 vec[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) vec[j] = tile[off + slot(st * 4 + j, row)];
        uint32_t hw[16];
        x_decode<kXQ5K>(now, 0, hw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          x_mma(acc, vec[j].x, vec[j].y, hw[j * 4], hw[j * 4 + 1]);
          x_mma(acc, vec[j].z, vec[j].w, hw[j * 4 + 2], hw[j * 4 + 3]);
        }
        hand_down(now);
      }
    }
    if (ahead >= end) break;
    g = ahead;
    now = next;
    off ^= 128;
#pragma unroll
    for (int i = 0; i < 3; ++i) tile[off + slot(lane & 15, (lane >> 4) + 2 * i)] = buf[i];
    __syncwarp();
  }
  __syncthreads();
  float2* red = reinterpret_cast<float2*>(data);
#pragma unroll
  for (int j = 0; j < 4; ++j) red[(warp * 4 + j) * 32 + lane] = make_float2(acc[2 * j], acc[2 * j + 1]);
  __syncthreads();
  const int m = (lane & 1) + (lane >> 4) * 4 + 2 * (warp & 1);
  const int col = 8 * ((lane >> 2) & 3) + (lane & 2) + 4 * (warp >> 1);
  if (warp < 4 && m < 6) {
    float2 total{};
    const float2* from = red + threadIdx.x;
#pragma unroll 1
    for (int s = 0; s < p.splits; ++s) {
      float2 sum{};
#pragma unroll 1
      for (int z = 0; z < p.chains; ++z, from += 128) sum.x += from->x, sum.y += from->y;
      total.x = s ? total.x + sum.x : sum.x;
      total.y = s ? total.y + sum.y : sum.y;
    }
    *reinterpret_cast<half2*>(sg.out + sg.out_ld * m + t * 32 + col) = __floats2half2_rn(total.x, total.y);
  }
}

// Q8, query and key/value in one launch: retry.cu's qkv6<2, 17, false>, two blocks a tile, 16 columns each.
__global__ void __launch_bounds__(64) slim8(Slim p) {
  constexpr int Pitch = 17, stripe = 6 * Pitch;
  const int block = blockIdx.x / 2, half_col = blockIdx.x % 2;
  const XSeg& sg = p.s[block >= 40];
  const int tile = block - sg.tile0;
  const int lane = threadIdx.x & 31, chain = (threadIdx.x / 32) * 2 + ((lane >> 3) & 1);
  const int src_lane = (lane & 23) + half_col * 8;
  const int row = min((lane & 3) + (lane >> 4) * 4, 5), c = (lane & 7) + (lane >> 4) * 8;
  __shared__ uint4 data[8 * stripe];
  uint4* local = data + 2 * stripe * chain;
  const uint4* x = reinterpret_cast<const uint4*>(p.x);
  XLd<kXQ8> now, next;
  uint4 buf[6];
  float acc[8] = {};
  int off = stripe;
#pragma unroll 1
  for (int g = chain - 4;;) {
    const int ahead = g + 4;
    if (ahead < 40) {
      x_load<kXQ8>(next, sg, tile, ahead, 40, src_lane);
#pragma unroll
      for (int r = 0; r < 6; ++r) buf[r] = __ldg(x + 640 * r + ahead * 16 + c);
    }
    if (g >= 0) {
#pragma unroll 1
      for (int st = 0; st < 4; ++st) {
        uint4 a[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) a[j] = local[off + row * Pitch + st * 4 + j];
        uint32_t b[16];
        x_decode<kXQ8>(now, 0, b);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          x_mma(acc, a[j].x, a[j].y, b[4 * j], b[4 * j + 1]);
          x_mma(acc, a[j].z, a[j].w, b[4 * j + 2], b[4 * j + 3]);
        }
        hand_down(now);
      }
    }
    if (ahead >= 40) break;
    g = ahead;
    now = next;
    off = stripe - off;
#pragma unroll
    for (int r = 0; r < 6; ++r) local[off + r * Pitch + c] = buf[r];
    __syncwarp();
  }
  __syncthreads();
  float2* red = reinterpret_cast<float2*>(data);
  const int at = (lane & 7) + (lane >> 4) * 8;
#pragma unroll
  for (int j = 0; j < 4; ++j) red[chain * 64 + j * 16 + at] = make_float2(acc[2 * j], acc[2 * j + 1]);
  __syncthreads();
  const int j = threadIdx.x / 16, l = threadIdx.x % 16;
  const int m = (l & 1) + 4 * (l / 8) + 2 * (j & 1), col = (l & 2) + 4 * (j >> 1) + 8 * ((l >> 2) & 1);
  if (m < 6) {
    float2 sum{};
#pragma unroll 1
    for (int z = 0; z < 4; ++z) {
      const float2 part = red[z * 64 + threadIdx.x];
      sum.x += part.x, sum.y += part.y;
    }
    *reinterpret_cast<half2*>(sg.out + m * sg.out_ld + tile * 32 + half_col * 16 + col) = __floats2half2_rn(sum.x, sum.y);
  }
}

XSeg segment(const void* codes, const void* high, const void* scale, void* out, long long out_ld, long long x_off, int tile0) {
  return {static_cast<const uint4*>(codes), static_cast<const uint4*>(high), static_cast<const uint4*>(scale), static_cast<half*>(out), out_ld, x_off, 0, tile0};
}
}  // namespace

// planes: codes, high and scale of the first segment, then of the second (qkv: high is null).
// kind 0: qkv, 1: wq_b, 2: wo_a, 3: wo_b, 4: the shared expert's first multiply (the earlier build's shared.cu). Each returns the runtime's error.
extern "C" int slim_dense(int kind, const void* x, const void* const* planes, void* y0, void* y1, cudaStream_t stream) {
  constexpr int none = 1 << 30;
  const auto* in = static_cast<const half*>(x);
  // slim5 takes its shared memory at the launch. Above 48 KB (wo_a and up, 64 KB) a card refuses the launch, inside a
  // graph too, unless the kernel has asked for it on that device. The call only sets a host-side limit.
  constexpr int kMost = 16 * 4096;
  if (kind == 2 || kind == 4)
    if (const auto rc = cudaFuncSetAttribute(slim5, cudaFuncAttributeMaxDynamicSharedMemorySize, kMost)) return rc;
  Slim p{};
  p.x = in;
  switch (kind) {
    case 0:
      p.s[0] = segment(planes[0], nullptr, planes[2], y0, 1280, 0, 0);
      p.s[1] = segment(planes[3], nullptr, planes[5], y1, 512, 0, 40);
      slim8<<<112, 64, 0, stream>>>(p);
      break;
    case 1:
    case 3: {
      const int width = kind == 1 ? 8192 : 5120;
      p.s[0] = segment(planes[0], planes[1], planes[2], y0, width, 0, 0);
      p.s[1].tile0 = none;
      p.ldx = kind == 1 ? 1280 : 2048, p.groups = p.ldx / 128, p.chains = 4, p.splits = 1;
      slim5<<<width / 32, 128, 4 * 4096, stream>>>(p);
      break;
    }
    case 2:
      p.s[0] = segment(planes[0], planes[1], planes[2], y0, 2048, 0, 0);
      p.s[1] = segment(planes[3], planes[4], planes[5], static_cast<half*>(y0) + 1024, 2048, 4096, 32);
      p.ldx = 8192, p.groups = 32, p.chains = 8, p.splits = 2;
      slim5<<<64, 512, kMost, stream>>>(p);
      break;
    case 4:
      p.s[0] = segment(planes[0], planes[1], planes[2], y0, 576, 0, 0);
      p.s[1] = segment(planes[3], planes[4], planes[5], y1, 576, 0, 18);
      p.ldx = 5120, p.groups = 40, p.chains = 8, p.splits = 2;
      slim5<<<36, 512, kMost, stream>>>(p);
      break;
    default:
      return -1;
  }
  return cudaGetLastError();
}
