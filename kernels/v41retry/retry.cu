// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Exact six-row projections for SM70. Arithmetic follows the Apache-2.0
// the earlier build's dense.cu / routing.cu. No inter-CTA state or split-K atomics.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "dmv_load.cuh"

namespace {
struct Qkv {
  const uint4* x;
  const uint4* codes[2];
  const uint4* scales[2];
  half* out[2];
};

// Each Volta MMA has four independent eight-thread groups. For Halves=2,
// use bit 3 for K-chain parity instead of output column bit 4. Two CTAs
// own disjoint 16-column slices. Each chain still visits k, k+4, ... and
// each reduction still adds chains 0, 1, 2, 3 in order.
template <int Halves, int Pitch, bool Early>
__global__ void __launch_bounds__(128 / Halves) qkv6(Qkv p) {
  constexpr int threads = 128 / Halves, stripe = 6 * Pitch;
  constexpr int columns = 32 / Halves;
  const int block = blockIdx.x / Halves;
  const int half_col = blockIdx.x % Halves;
  const int seg = block >= 40;
  const int tile = block - 40 * seg;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  const int chain = warp * Halves + ((lane >> 3) & (Halves - 1));
  const int src_lane = Halves == 1 ? lane : (lane & 23) + half_col * 8;
  const int row = min((lane & 3) + (lane >> 4) * 4, 5);
  const XSeg sg{seg ? p.codes[1] : p.codes[0], nullptr,
                seg ? p.scales[1] : p.scales[0], seg ? p.out[1] : p.out[0],
                seg ? 512 : 1280, 0, seg ? 512 : 1280, 0};
  // 8 contiguous 16-byte stores fill a 128-byte bank transaction.
  // An odd row pitch separates broadcasts of the same K across rows.
  __shared__ uint4 data[8 * stripe];
  uint4* local = data + 2 * stripe * chain;
  float acc[8] = {};
  XLd<kXQ8> weights;
  x_load<kXQ8>(weights, sg, tile, chain, 40, src_lane);

  constexpr int fetches = 3 * Halves;
  const int start = Halves == 1 ? lane >> 4 : 0;
  const int c = Halves == 1 ? lane & 15 : (lane & 7) + (lane >> 4) * 8;
  auto read_x = [&](uint4 (&buf)[fetches], int group) {
#pragma unroll
    for (int i = 0; i < fetches; ++i) {
      const int r = start + (2 / Halves) * i;
      buf[i] = __ldg(p.x + 640 * r + group * 16 + c);
    }
  };
  auto stage = [&](const uint4 (&buf)[fetches], int off) {
#pragma unroll
    for (int i = 0; i < fetches; ++i) {
      const int r = start + (2 / Halves) * i;
      local[off + r * Pitch + c] = buf[i];
    }
  };
  uint4 buf[fetches];
  read_x(buf, chain);
  stage(buf, 0);
  __syncwarp();
  int off = 0;
#pragma unroll 1
  for (int g = chain; g < 40; g += 4) {
    XLd<kXQ8> next;
    if (g < 36) {
      read_x(buf, g + 4);
      x_load<kXQ8>(next, sg, tile, g + 4, 40, src_lane);
    }
    if constexpr (Early) {
      if (g < 36) stage(buf, stripe - off);
    }
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      uint4 a[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        a[j] = local[off + row * Pitch + st * 4 + j];
      uint32_t b[16];
      x_decode<kXQ8>(weights, st, b);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        x_mma(acc, a[j].x, a[j].y, b[4*j], b[4*j+1]);
        x_mma(acc, a[j].z, a[j].w, b[4*j+2], b[4*j+3]);
      }
    }
    if (g < 36) {
      off = stripe - off;
      if constexpr (!Early) stage(buf, off);
      weights = next;
      __syncwarp();
    }
  }
  __syncthreads();
  float2* red = reinterpret_cast<float2*>(data);
  constexpr int width = 32 / Halves;
  const int slot = Halves == 1 ? lane : (lane & 7) + (lane >> 4) * 8;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    red[chain * threads + j * width + slot] = make_float2(acc[2*j], acc[2*j+1]);
  __syncthreads();
  const int j = threadIdx.x / width, l = threadIdx.x % width;
  const int m = (l & 1) + 4 * (l / (width/2)) + 2 * (j & 1);
  const int col = (l & 2) + 4 * (j >> 1) + 8 * ((l >> 2) & (columns/8-1));
  if (m < 6) {
    float2 total{};
#pragma unroll
    for (int z = 0; z < 4; ++z) {
      float2 part = red[z * threads + threadIdx.x];
      total.x += part.x;
      total.y += part.y;
    }
    const int index = m * sg.out_ld + tile * 32 + half_col * columns + col;
    *reinterpret_cast<half2*>(sg.out + index) = __floats2half2_rn(total.x, total.y);
  }
}

// Twenty warp partials per output. A warp reads five groups of four as
// float4s. Each group is folded in the original XOR-2, XOR-1 order before
// the first six lanes accumulate the five results in projection order.
template <int Cols, int Rows, bool Parallel>
__global__ void __launch_bounds__(640)
gate6(const uint4* __restrict__ x, const uint4* __restrict__ w,
      float* __restrict__ out) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int first = Cols * blockIdx.x, base = Rows * blockIdx.y;
  __shared__ __align__(16) float sm[Cols][Rows][20];
  uint4 weight[Cols], input[Rows];
#pragma unroll
  for (int c = 0; c < Cols; ++c)
    weight[c] = __ldcs(w + (first + c) * 640 + threadIdx.x);
#pragma unroll
  for (int r = 0; r < Rows; ++r)
    input[r] = __ldg(x + (base + r) * 640 + threadIdx.x);
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    float dots[Cols] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float a = __half2float(reinterpret_cast<const half*>(&input[r])[i]);
#pragma unroll
      for (int c = 0; c < Cols; ++c) {
        unsigned b = reinterpret_cast<const unsigned short*>(&weight[c])[i];
        dots[c] = fmaf(a, __uint_as_float(b << 16), dots[c]);
      }
    }
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
#pragma unroll
      for (int k = 16; k; k >>= 1)
        dots[c] += __shfl_xor_sync(0xffffffff, dots[c], k);
      if (!lane) sm[c][r][warp] = dots[c];
    }
  }
  __syncthreads();
  if (warp < Cols) {
    int r = lane % Rows;
    auto group = [&](int k) {
      float4 v = reinterpret_cast<const float4*>(sm[warp][r])[k];
      return (v.x + v.z) + (v.y + v.w);
    };
    float total = 0.f;
    if constexpr (Parallel) {
      const float piece = group(min(lane / Rows, 4));
#pragma unroll
      for (int k = 0; k < 5; ++k)
        total += __shfl_sync(0xffffffff, piece, k * Rows + r);
    } else if (lane < Rows) {
#pragma unroll
      for (int k = 0; k < 5; ++k) total += group(k);
    }
    if (lane < Rows) out[(base + r) * 384 + first + warp] = total;
  }
}

// Each original 32-lane dot is folded by a group of 16 or 8 physical
// lanes. Dot 0 pairs with 16 before it can pair with 8. Warp sums are
// still written in the twenty original slots, in order by K.
template <int Cols, int Parts>
__global__ void __launch_bounds__(640 / Parts)
folded(const uint4* __restrict__ x, const uint4* __restrict__ w,
       float* __restrict__ out) {
  static_assert(Parts == 2 || Parts == 4);
  constexpr int width = 32 / Parts;
  const int logical = threadIdx.x / width, lane = threadIdx.x % width;
  const int col = blockIdx.x * Cols, start = logical * 32 + lane;
  __shared__ __align__(16) float sm[Cols][6][20];
  uint4 weight[Cols][Parts];
#pragma unroll
  for (int c = 0; c < Cols; ++c) {
#pragma unroll
    for (int p = 0; p < Parts; ++p)
      weight[c][p] = __ldcs(w + (col + c) * 640 + start + p * width);
  }
#pragma unroll
  for (int r = 0; r < 6; ++r) {
    float dots[Cols][Parts] = {};
#pragma unroll
    for (int p = 0; p < Parts; ++p) {
      const uint4 a = __ldg(x + r * 640 + start + p * width);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float value = __half2float(reinterpret_cast<const half*>(&a)[i]);
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
          const unsigned b =
              reinterpret_cast<const unsigned short*>(&weight[c][p])[i];
          dots[c][p] = fmaf(value, __uint_as_float(b << 16), dots[c][p]);
        }
      }
    }
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
#pragma unroll
      for (int span = Parts / 2; span; span /= 2) {
#pragma unroll
        for (int p = 0; p < span; ++p)
          dots[c][p] += dots[c][p + span];
      }
      float dot = dots[c][0];
#pragma unroll
      for (int k = width / 2; k; k /= 2)
        dot += __shfl_xor_sync(0xffffffff, dot, k, width);
      if (!lane) sm[c][r][logical] = dot;
    }
  }
  __syncthreads();
  const int c = threadIdx.x / 32, r = threadIdx.x % 32;
  if (c < Cols && r < 6) {
    float total = 0.f;
#pragma unroll
    for (int g = 0; g < 5; ++g) {
      const float4 v = reinterpret_cast<const float4*>(sm[c][r])[g];
      total += (v.x + v.z) + (v.y + v.w);
    }
    out[r * 384 + col + c] = total;
  }
}
}  // namespace

extern "C" int retry_qkv(const uint4* x, const uint4* a, const uint4* b,
                         const uint4* sa, const uint4* sb, half* ya, half* yb,
                         int variant, cudaStream_t stream) {
  const Qkv p{x, {a,b}, {sa,sb}, {ya,yb}};
  switch (variant) {
    case 0: qkv6<1,17,false><<<56,128,0,stream>>>(p); break;
    case 1: qkv6<1,17,true><<<56,128,0,stream>>>(p); break;
    case 2: qkv6<2,17,false><<<112,64,0,stream>>>(p); break;
    case 3: qkv6<2,17,true><<<112,64,0,stream>>>(p); break;
    default: return -1;
  }
  return cudaGetLastError();
}

extern "C" int retry_gate(const uint4* x, const uint4* w, float* out,
                          int variant, cudaStream_t stream) {
  switch (variant) {
    case 0: gate6<1,6,true><<<384,640,0,stream>>>(x,w,out); break;
    case 1: gate6<2,6,true><<<192,640,0,stream>>>(x,w,out); break;
    case 2: gate6<2,3,true><<<dim3(192,2),640,0,stream>>>(x,w,out); break;
    case 3: gate6<2,6,false><<<192,640,0,stream>>>(x,w,out); break;
    case 4: folded<1,2><<<384,320,0,stream>>>(x,w,out); break;
    case 5: folded<2,2><<<192,320,0,stream>>>(x,w,out); break;
    case 6: folded<3,2><<<128,320,0,stream>>>(x,w,out); break;
    case 7: folded<1,4><<<384,160,0,stream>>>(x,w,out); break;
    case 8: folded<2,4><<<192,160,0,stream>>>(x,w,out); break;
    default: return -1;
  }
  return cudaGetLastError();
}
