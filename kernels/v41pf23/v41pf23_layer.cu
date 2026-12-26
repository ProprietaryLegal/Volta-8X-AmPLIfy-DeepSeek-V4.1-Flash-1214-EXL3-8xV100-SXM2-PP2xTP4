// SPDX-License-Identifier: Apache-2.0
// Two sums inside a layer of a V4.1 prompt chunk, with the engine's bits.
//
// ffn_sum: v41tiles' rank_sum (panels.cu) wrote the routed experts' sum in FP32; PyTorch then rounded it to FP16 in one launch and added the shared
// expert's FP16 output in another. Here the thread that holds the sum does both roundings, in that order.
//
// fold: v41mhc's coefficient_partials (v41mhc.cu, adapted there from 1CatAI/1Cat-vLLM PR 1588) adds 200 sums of 32 lanes a block, each by five exchanges
// of its own. A sum by lane distances 16, 8, 4, 2, 1 leaves the same value in all lanes that differ in the distances done so far, because a + b and b + a
// are the same FP32 number. So half the lanes can carry the first sum and half the second from the first exchange on, and so on: eight rows' sums take
// nine exchanges instead of forty, and each sum keeps its tree.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#ifndef BREAK
#define BREAK 0  // 1 to 4: broken on purpose, the test must see it
#endif

namespace {

constexpr int H = 5120, Top = 6;

__global__ void __launch_bounds__(256) ffn_sum(const uint2* __restrict__ down, const float* __restrict__ weights, const uint2* __restrict__ shared,
                                               uint2* __restrict__ out) {
  const int token = blockIdx.y, col = blockIdx.x * 256 + threadIdx.x;
  uint2 terms[Top];
  float w[Top];
#pragma unroll
  for (int j = 0; j < Top; ++j) {
    terms[j] = __ldg(down + (token * Top + j) * (H / 4) + col);
    w[j] = weights[token * Top + j];
  }
  const uint2 s = __ldg(shared + token * (H / 4) + col);
  float acc[4] = {};
#pragma unroll
  for (int j = 0; j < Top; ++j) {
    const half2 lo = *reinterpret_cast<const half2*>(&terms[j].x), hi = *reinterpret_cast<const half2*>(&terms[j].y);
    const float2 a = __half22float2(lo), b = __half22float2(hi);
    acc[0] = __fmaf_rn(w[j], a.x, acc[0]);
    acc[1] = __fmaf_rn(w[j], a.y, acc[1]);
    acc[2] = __fmaf_rn(w[j], b.x, acc[2]);
    acc[3] = __fmaf_rn(w[j], b.y, acc[3]);
  }
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&s.x)), s1 = __half22float2(*reinterpret_cast<const half2*>(&s.y));
#if BREAK == 1  // one rounding instead of two
  const half2 lo = __floats2half2_rn(s0.x + acc[0], s0.y + acc[1]), hi = __floats2half2_rn(s1.x + acc[2], s1.y + acc[3]);
#else
  const float2 r0 = __half22float2(__floats2half2_rn(acc[0], acc[1])), r1 = __half22float2(__floats2half2_rn(acc[2], acc[3]));
  const half2 lo = __floats2half2_rn(s0.x + r0.x, s0.y + r0.y), hi = __floats2half2_rn(s1.x + r1.x, s1.y + r1.y);
#endif
  out[size_t(token) * (H / 4) + col] = make_uint2(*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi));
}

constexpr int Streams = 4, Mixes = 24, Columns = 256, Tiles = H / Columns, Rows = 8, Threads = Columns / 2, Warps = Threads / 32, Partials = Mixes + 1;

__device__ __forceinline__ float pair_dot(const float2 (&a)[Streams], const float2 (&b)[Streams]) {
  const float even = a[0].x * b[0].x + a[1].x * b[1].x + a[2].x * b[2].x + a[3].x * b[3].x;
  const float odd = a[0].y * b[0].y + a[1].y * b[1].y + a[2].y * b[2].y + a[3].y * b[3].y;
  return even + odd;
}

// Lane l keeps the sum of row (l & 16 ? 1 : 0) + (l & 8 ? 2 : 0) + (l & 4 ? 4 : 0).
__device__ __forceinline__ float fold8(const float (&v)[Rows], int lane) {
#if BREAK == 2
  constexpr int first = 8, second = 16;  // another tree
#else
  constexpr int first = 16, second = 8;
#endif
  float a[4], b[2];
  const bool one = lane & 16, two = lane & 8, four = lane & 4;
#if BREAK == 2
  const bool p = two, q = one;
#else
  const bool p = one, q = two;
#endif
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float x = v[2 * k], y = v[2 * k + 1];
    a[k] = (p ? y : x) + __shfl_xor_sync(0xffffffffu, p ? x : y, first);
  }
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const float x = a[2 * k], y = a[2 * k + 1];
    b[k] = (q ? y : x) + __shfl_xor_sync(0xffffffffu, q ? x : y, second);
  }
  float s = (four ? b[1] : b[0]) + __shfl_xor_sync(0xffffffffu, four ? b[0] : b[1], 4);
  s += __shfl_xor_sync(0xffffffffu, s, 2);
#if BREAK == 3
  return s;  // the last exchange forgotten
#else
  return s + __shfl_xor_sync(0xffffffffu, s, 1);
#endif
}

__global__ void __launch_bounds__(Threads) fold(const float* __restrict__ residual, const float* __restrict__ fn, float* __restrict__ dots,
                                                float* __restrict__ squares, int rows) {
  __shared__ float part[Warps][Rows * Partials];
  const int tile = blockIdx.x, first = blockIdx.y * Rows, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int col = tile * Columns + 2 * tid;
#if BREAK == 2
  const int mine = (lane & 8 ? 1 : 0) + (lane & 16 ? 2 : 0) + (lane & 4 ? 4 : 0);
#else
  const int mine = (lane & 16 ? 1 : 0) + (lane & 8 ? 2 : 0) + (lane & 4 ? 4 : 0);
#endif
  float2 n[Rows][Streams];
  float v[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    const bool there = first + r < rows;
#pragma unroll
    for (int s = 0; s < Streams; ++s)
      n[r][s] = there ? *reinterpret_cast<const float2*>(residual + (size_t(first + r) * Streams + s) * H + col) : make_float2(0.f, 0.f);
    v[r] = pair_dot(n[r], n[r]);
  }
  float sum = fold8(v, lane);
  if (!(lane & 3)) part[warp][mine * Partials + Mixes] = sum;
#pragma unroll 2
  for (int m = 0; m < Mixes; ++m) {
    float2 w[Streams];
#pragma unroll
    for (int s = 0; s < Streams; ++s) w[s] = __ldg(reinterpret_cast<const float2*>(fn + (m * Streams + s) * H + col));
#pragma unroll
    for (int r = 0; r < Rows; ++r) v[r] = pair_dot(w, n[r]);
    sum = fold8(v, lane);
    if (!(lane & 3)) part[warp][mine * Partials + m] = sum;
  }
  __syncthreads();
#pragma unroll
  for (int at = tid; at < Rows * Partials; at += Threads) {
    const int row = first + at / Partials, mix = at % Partials;
    if (row >= rows) continue;
#if BREAK == 4
    const float total = (part[0][at] + part[1][at]) + (part[2][at] + part[3][at]);
#else
    const float total = (part[0][at] + part[2][at]) + (part[1][at] + part[3][at]);
#endif
    const size_t to = size_t(row) * Tiles + tile;
    if (mix == Mixes)
      squares[to] = total;
    else
      dots[to * Mixes + mix] = total;
  }
}

bool aligned(const void* p, int by) { return p && reinterpret_cast<uintptr_t>(p) % by == 0; }
}  // namespace

// down FP16 [rows * 6, 5120], weights FP32 [rows, 6], shared FP16 [rows, 5120] -> out FP16 [rows, 5120]
extern "C" int v41pf23_ffn_sum(const void* down, const void* weights, const void* shared, void* out, int rows, cudaStream_t stream) {
  if (rows < 1 || rows > 4096 || !aligned(down, 8) || !aligned(weights, 4) || !aligned(shared, 8) || !aligned(out, 8)) return cudaErrorInvalidValue;
  ffn_sum<<<dim3(H / 4 / 256, rows), 256, 0, stream>>>(static_cast<const uint2*>(down), static_cast<const float*>(weights),
                                                        static_cast<const uint2*>(shared), static_cast<uint2*>(out));
  return cudaGetLastError();
}

// residual FP32 [rows, 4, 5120], fn FP32 [24, 20480] -> dots FP32 [rows, 20, 24], squares FP32 [rows, 20]
extern "C" int v41pf23_fold(const void* residual, const void* fn, void* dots, void* squares, int rows, cudaStream_t stream) {
  if (rows < 1 || rows > 4096 || !aligned(residual, 8) || !aligned(fn, 8) || !aligned(dots, 4) || !aligned(squares, 4)) return cudaErrorInvalidValue;
  fold<<<dim3(Tiles, (rows + Rows - 1) / Rows), Threads, 0, stream>>>(static_cast<const float*>(residual), static_cast<const float*>(fn),
                                                                        static_cast<float*>(dots), static_cast<float*>(squares), rows);
  return cudaGetLastError();
}
