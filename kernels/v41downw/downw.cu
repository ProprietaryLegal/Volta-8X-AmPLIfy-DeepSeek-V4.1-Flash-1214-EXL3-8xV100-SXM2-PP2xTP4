// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// VLLM_V41_DOWN_WIDE: VLLM_V41_DOWN_Q5's multiply for a round's six rows, y [6, 5120] = x [6, 576] w^T from w's codes, with 18 chains a sum for one.
//
// Why: in one chain of 144 steps the block's warps take turns, so the launch lasts as long as the chain. Here a warp has a chain of its own of
// eight steps, and all of a block's weights are on their way at once, evict-first: this is their only reader in a round. A whole layer on a card
// (us, measured): one chain 347.9, nine 346.6, eighteen 345.4.
// Chain c adds group c of 32 places, four places at a time in FP32; then the chains in line, rounded to FP16 once. An output's last
// bit may differ from cuBLAS's; it lies nearer to the exact sum.
#include "codes.cuh"

namespace {
constexpr int Chains = Groups;  // a group each

__device__ __forceinline__ void row_col(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}

__global__ void downw(half* out, const half* x, Planes planes) {
  __shared__ float2 sums[Chains][4 * 32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tile = blockIdx.x;
  const uint4* rows = reinterpret_cast<const uint4*>(x + min((lane & 3) + (lane >> 4) * 4, Rows - 1) * K);
  const Codes codes = load(planes, tile, warp, lane);
  uint4 in[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) in[j] = __ldg(rows + 4 * warp + j);
  uint32_t w[16];
  unpack(codes, w);
  float sum[8] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    row_col(sum, in[j].x, in[j].y, w[4 * j], w[4 * j + 1]);
    row_col(sum, in[j].z, in[j].w, w[4 * j + 2], w[4 * j + 3]);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) sums[warp][32 * j + lane] = make_float2(sum[2 * j], sum[2 * j + 1]);
  __syncthreads();
  const int row = (lane & 1) + (lane >> 4) * 4 + 2 * (warp & 1), column = tile * Tile + 8 * ((lane >> 2) & 3) + (lane & 2) + 4 * (warp >> 1);
  if (warp < 4 && row < Rows) {
    float2 v = sums[0][threadIdx.x];
#pragma unroll
    for (int c = 1; c < Chains; ++c) v.x += sums[c][threadIdx.x].x, v.y += sums[c][threadIdx.x].y;
    *reinterpret_cast<half2*>(out + row * N + column) = __floats2half2_rn(v.x, v.y);
  }
}

bool odd(const void* p, size_t to) { return reinterpret_cast<uintptr_t>(p) % to; }
}  // namespace

// x FP16 [6, 576]; low, scale, top: codes.cuh's planes; out FP16 [6, 5120]. Returns the runtime's error, or -1 for an address off its step.
extern "C" int downq_run(const void* x, const void* low, const void* scale, const void* top, void* out, cudaStream_t stream) {
  if (odd(x, 16) || odd(low, 16) || odd(scale, 8) || odd(out, 4)) return -1;
  downw<<<Tiles, Chains * 32, 0, stream>>>(static_cast<half*>(out), static_cast<const half*>(x), {static_cast<const uint4*>(low), static_cast<const uint2*>(scale), static_cast<const uint32_t*>(top)});
  return cudaGetLastError();
}
