// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// VLLM_V41_DOWN_Q5: the shared expert's second multiply for a round's six rows, y [6, 5120] = x [6, 576] w^T, from w's codes and with cuBLAS's bytes.
//
// Why: the launch waits for the card's memory beside the experts' own, and cuBLAS reads 5.9 MB of FP16 where the file has 2.6 MB. They are read once a
// round, so they are the first to leave the second cache again (ld.global.cs).
// The sum is cuBLAS's: one chain over the 576 places, four at a time in line, FP32, rounded to FP16 once at the end (measured with numbers
// that cancel). A chain has one place at a time, so the block's warps take turns, a group of 32 places each:
// in one turn a warp multiplies and asks for its next group, the next warp turns its codes into numbers, and the others' groups are on their way.
#include "codes.cuh"

namespace {
constexpr int Warps = 6;

__device__ __forceinline__ void row_col(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}

__global__ void downq(half* out, const half* x, Planes planes) {
  __shared__ float2 carried[4 * 32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tile = blockIdx.x;
  const uint4* rows = reinterpret_cast<const uint4*>(x + min((lane & 3) + (lane >> 4) * 4, Rows - 1) * K);
  int group = warp;  // this warp's next one, -1 after its last
  Codes codes = load(planes, tile, group, lane);
  uint32_t w[16];
  uint4 in[4];
#pragma unroll 1
  for (int turn = -1; turn < Groups; ++turn) {
    if (turn == group) {
      float sum[8] = {};
      if (turn)
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[2 * j] = carried[32 * j + lane].x, sum[2 * j + 1] = carried[32 * j + lane].y;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        row_col(sum, in[j].x, in[j].y, w[4 * j], w[4 * j + 1]);
        row_col(sum, in[j].z, in[j].w, w[4 * j + 2], w[4 * j + 3]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) carried[32 * j + lane] = make_float2(sum[2 * j], sum[2 * j + 1]);
      group = group + Warps < Groups ? group + Warps : -1;
      if (group > 0) codes = load(planes, tile, group, lane);
    } else if (turn + 1 == group) {
      unpack(codes, w);
#pragma unroll
      for (int j = 0; j < 4; ++j) in[j] = __ldg(rows + 4 * group + j);
    }
    __syncthreads();
  }
  const int row = (lane & 1) + (lane >> 4) * 4 + 2 * (warp & 1), column = tile * Tile + 8 * ((lane >> 2) & 3) + (lane & 2) + 4 * (warp >> 1);
  if (warp < 4 && row < Rows) {
    const float2 v = carried[threadIdx.x];
    *reinterpret_cast<half2*>(out + row * N + column) = __floats2half2_rn(v.x, v.y);
  }
}

// The FP16 matrix [5120, 576] for all other numbers of rows.
__global__ void whole(half* out, Planes planes) {
  const int lane = threadIdx.x & 31, tile = blockIdx.x;
  uint4* to = reinterpret_cast<uint4*>(out + (tile * Tile + own_column(lane)) * K);
#pragma unroll 1
  for (int group = threadIdx.x >> 5; group < Groups; group += Warps) {
    uint32_t w[16];
    unpack(load(planes, tile, group, lane), w);
#pragma unroll
    for (int j = 0; j < 4; ++j) to[4 * group + j] = make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
  }
}

bool odd(const void* p, size_t to) { return reinterpret_cast<uintptr_t>(p) % to; }
}  // namespace

// x FP16 [6, 576]; low, scale, top: codes.cuh's planes; out FP16 [6, 5120]. Returns the runtime's error, or -1 for an address off its step.
extern "C" int downq_run(const void* x, const void* low, const void* scale, const void* top, void* out, cudaStream_t stream) {
  if (odd(x, 16) || odd(low, 16) || odd(scale, 8)) return -1;
  downq<<<Tiles, Warps * 32, 0, stream>>>(static_cast<half*>(out), static_cast<const half*>(x), {static_cast<const uint4*>(low), static_cast<const uint2*>(scale), static_cast<const uint32_t*>(top)});
  return cudaGetLastError();
}

extern "C" int downq_whole(const void* low, const void* scale, const void* top, void* out, cudaStream_t stream) {
  if (odd(out, 16) || odd(low, 16) || odd(scale, 8)) return -1;
  whole<<<Tiles, Warps * 32, 0, stream>>>(static_cast<half*>(out), {static_cast<const uint4*>(low), static_cast<const uint2*>(scale), static_cast<const uint32_t*>(top)});
  return cudaGetLastError();
}
