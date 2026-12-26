// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// VLLM_V41_LEAN6: wq_b, wo_a, wo_b and the shared expert's gate + up for a round's six rows, one program for the four launches.
// The planes, products, sums and their order are v41slim.so's (slim.cu's slim5): the same bytes in every output.
//
// Why: such a launch waits for its own work, not for the memory. Of slim5's 175 instructions for 32 weights 32 multiply and about 90 unpack
// the 5-bit codes. Here it is 118: a code becomes a number in one fused multiply-add behind two logic steps (unpack), two steps of a group
// are one turn of the loop, a row's inputs lie at fixed places, and the warps' groups turn from block to block, because ten groups on four
// warps are 3, 3, 2, 2 and the blocks of one unit would all give the same quarter of it the longer share.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int Rows = 6, Pitch = 17, Half = Rows * Pitch;  // one group's inputs, 16 places of 16 bytes a row; a warp holds two groups
constexpr int WarpBytes = 4096;

struct Plane {  // Q5_K, tiles of 32 columns: codes, high bits, then step and offset, 16 bytes a lane; a group is four steps of 32 weights
  const uint4 *codes, *high, *scale;
  half* out;
  long long out_ld, x_off;
  int tile0;
};
struct Launch {
  Plane s[2];
  const half* x;
  int ldx, groups;
  int chains;  // 4 or 8 warps that share a split: chain c adds groups c, c + chains, ... in order
  int splits;  // halves of the width with a sum of their own, added last
  int span;    // groups of a split
};
struct Group {
  uint4 code[4], scale, high;
};

__device__ __forceinline__ void row_col(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}
__device__ __forceinline__ half2 as_half2(uint32_t v) { return *reinterpret_cast<half2*>(&v); }
__device__ __forceinline__ uint32_t as_bits(half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

// 32 weights of a lane, code x step + offset rounded once. A code (0 to 31) laid at bit p of a half, p at most 6, IS the number
// code x 2^(p - 24): below 2048 every half counts in steps of 2^-24. So one fused multiply-add with step x 2^(24 - p) gives the weight.
// step x 2^20 must be finite: the binding refuses a plane with a step of 0.0625 or more (the largest of 1214's is 0.049).
// The four codes of a word go to p = 4, 4, 5 and 6. The fifth bits lie side by side in the group's high bits, so three of them need one shift.
__device__ __forceinline__ uint32_t moved(uint32_t v, int left) { return left > 0 ? v << (left > 0 ? left : 0) : v >> (left < 0 ? -left : 0); }
__device__ __forceinline__ void unpack(const uint4& code, uint32_t high, uint32_t scale, uint32_t (&w)[16]) {
  constexpr int P[4] = {4, 4, 5, 6};
  const half2 offset = as_half2(__byte_perm(scale, scale, 0x3232)), up = as_half2(0x60006000u);  // 512
  half2 by[7];  // step x 2^(24 - p)
  by[6] = __hmul2(__hmul2(as_half2(__byte_perm(scale, scale, 0x1010)), up), up), by[5] = __hadd2(by[6], by[6]), by[4] = __hadd2(by[5], by[5]);
  const uint32_t codes[4] = {code.x, code.y, code.z, code.w};
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int p = P[j], n = 4 * i + j;
      const uint32_t bits = (moved(codes[i], p - 4 * j) & (0x000f000fu << p)) | (moved(high, p + 4 - n) & (0x00100010u << p));
      w[n] = as_bits(__hfma2(as_half2(bits), by[p], offset));
    }
}

__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i ? v.y : v.x; }

__global__ void lean6(Launch p) {
  extern __shared__ uint4 data[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const Plane& plane = p.s[blockIdx.x >= p.s[1].tile0];
  const int tile = blockIdx.x - plane.tile0, row = min((lane & 3) + (lane >> 4) * 4, Rows - 1);
  const half* x = p.x + plane.x_off;
  const int turn = blockIdx.x + blockIdx.x / 80;  // the blocks of a unit come 80 apart, or one after the other
  const int part = warp & -p.chains, chain = (warp + turn) & (p.chains - 1), from_k = part ? p.span : 0;
  const int first = from_k + chain, end = from_k + p.span;
  uint4* inputs = data + 2 * Half * warp;
  Group now, next;
  uint4 rows[Rows / 2];
  float sum[8] = {};
  int held = 0;
#pragma unroll 1
  for (int g = first - p.chains;;) {
    const int ahead = g + p.chains;
    if (ahead < end) {  // one group on its way while one is multiplied
      const size_t at = static_cast<size_t>(tile) * p.groups + ahead;
      next.scale = __ldcs(plane.scale + at * 32 + lane);
      next.high = __ldcs(plane.high + at * 32 + lane);
#pragma unroll
      for (int i = 0; i < 4; ++i) next.code[i] = __ldcs(plane.codes + (at * 4 + i) * 32 + lane);
#pragma unroll
      for (int i = 0; i < Rows / 2; ++i) rows[i] = __ldg(reinterpret_cast<const uint4*>(x + ((lane >> 4) + 2 * i) * p.ldx + ahead * 128) + (lane & 15));
    }
    if (g >= first) {
#pragma unroll 1
      for (int step = 0; step < 4; step += 2) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          uint4 in[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) in[j] = inputs[held + row * Pitch + (step + u) * 4 + j];
          uint32_t w[16];
          unpack(now.code[u], word(now.high, u), word(now.scale, u), w);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            row_col(sum, in[j].x, in[j].y, w[4 * j], w[4 * j + 1]);
            row_col(sum, in[j].z, in[j].w, w[4 * j + 2], w[4 * j + 3]);
          }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) now.code[u] = now.code[u + 2];
        now.scale.x = now.scale.z, now.scale.y = now.scale.w, now.high.x = now.high.z, now.high.y = now.high.w;
      }
    }
    if (ahead >= end) break;
    g = ahead;
    now = next;
    held = Half - held;
#pragma unroll
    for (int i = 0; i < Rows / 2; ++i) inputs[held + ((lane >> 4) + 2 * i) * Pitch + (lane & 15)] = rows[i];
    __syncwarp();
  }
  __syncthreads();
  float2* sums = reinterpret_cast<float2*>(data);
#pragma unroll
  for (int j = 0; j < 4; ++j) sums[((part + chain) * 4 + j) * 32 + lane] = make_float2(sum[2 * j], sum[2 * j + 1]);
  __syncthreads();
  const int m = (lane & 1) + (lane >> 4) * 4 + 2 * (warp & 1), column = 8 * ((lane >> 2) & 3) + (lane & 2) + 4 * (warp >> 1);
  if (warp < 4 && m < Rows) {
    float2 total{};
    const float2* from = sums + threadIdx.x;
#pragma unroll 1
    for (int s = 0; s < p.splits; ++s) {
      float2 one{};
#pragma unroll 1
      for (int c = 0; c < p.chains; ++c, from += 128) one.x += from->x, one.y += from->y;
      total.x = s ? total.x + one.x : one.x;
      total.y = s ? total.y + one.y : one.y;
    }
    *reinterpret_cast<half2*>(plane.out + plane.out_ld * m + tile * 32 + column) = __floats2half2_rn(total.x, total.y);
  }
}

struct Shape {
  int columns, width, groups, chains, splits;  // columns: of each of its planes
  int planes, x_off, out_ld;
};
// As v41slim_bind counts them: 1 wq_b, 2 wo_a (two planes, each on its half of the inputs, one output), 3 wo_b, 4 the shared expert's gate and up.
constexpr Shape Shapes[] = {{8192, 1280, 10, 4, 1, 1, 0, 8192}, {1024, 8192, 32, 8, 2, 2, 4096, 2048}, {5120, 2048, 16, 4, 1, 1, 0, 5120}, {576, 5120, 40, 8, 2, 2, 0, 576}};
}  // namespace

// planes: codes, high bits and scales of the first plane, then of the second. y1: the second output, for kind 4. Returns the runtime's error.
extern "C" int lean_dense(int kind, const void* x, const void* const* planes, void* y0, void* y1, cudaStream_t stream) {
  if (kind < 1 || kind > 4) return -1;
  const Shape& shape = Shapes[kind - 1];
  const int warps = shape.chains * shape.splits;
  // Above 48 KB of shared memory a card refuses a launch, inside a graph too, unless the kernel has asked for it. A limit on the host's side only.
  if (warps * WarpBytes > 48 << 10)
    if (const auto rc = cudaFuncSetAttribute(lean6, cudaFuncAttributeMaxDynamicSharedMemorySize, warps * WarpBytes)) return rc;
  Launch p{};
  p.x = static_cast<const half*>(x), p.ldx = shape.width, p.groups = shape.groups, p.chains = shape.chains, p.splits = shape.splits, p.span = shape.groups / shape.splits;
  p.s[1].tile0 = 1 << 30;
  for (int i = 0; i < shape.planes; ++i) {
    half* out = i == 0 ? static_cast<half*>(y0) : kind == 4 ? static_cast<half*>(y1) : static_cast<half*>(y0) + shape.columns;
    p.s[i] = {static_cast<const uint4*>(planes[3 * i]), static_cast<const uint4*>(planes[3 * i + 1]), static_cast<const uint4*>(planes[3 * i + 2]), out, shape.out_ld, i * shape.x_off, i * shape.columns / 32};
  }
  lean6<<<shape.planes * shape.columns / 32, 32 * warps, warps * WarpBytes, stream>>>(p);
  return cudaGetLastError();
}
