// SPDX-License-Identifier: Apache-2.0
// First launch of a draft layer's expert half: the router's 128 FP32 rows and the shared
// expert's gate and up side by side. 43 gate blocks and 36 matrix tiles fill 79 of 80 SMs.
// The gate block that finishes last picks the routes and groups them, so the expert launch
// that follows finds them ready.
#include <cuda_fp16.h>

#include <cstdint>

#include "dense8.cuh"

namespace {
constexpr int kRowsMax = dk::kMaxRoutes / dk::kTop;
constexpr int kOut = 3, kGateBlocks = (dk::kExperts + kOut - 1) / kOut;
constexpr int kThreads = 512, kWarps = kThreads / 32, kSteps = dk::kHidden / 2 / kThreads;

// One warp a row picks its three experts: largest score + bias, lowest id on a tie.
// Then fifteen lanes rank the routes by (expert, route) and publish the groups.
__device__ __forceinline__ void choose(const dk::RouteArgs& a) {
  constexpr int N = dk::kMaxRoutes;
  __shared__ int id[N], sorted[N];
  const int t = threadIdx.x, row = t >> 5, lane = t & 31, n = a.rows * dk::kTop;
  if (row < a.rows) {
    float score[4];
    int64_t key[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = i * 32 + lane;
      const float g = __ldcg(a.logits + row * dk::kExperts + e);
      const float soft = g > 20.f ? g : logf(1.f + expf(fminf(g, 20.f)));
      score[i] = sqrtf(soft);
      const int bits = __float_as_int(score[i] + __ldg(a.bias + e));
      const int order = bits >= 0 ? bits : bits ^ 0x7fffffff;
      key[i] = (int64_t(order) << 32) | int64_t(dk::kExperts - 1 - e);
    }
    float v[dk::kTop], total = 0.f;
    int pick[dk::kTop];
#pragma unroll
    for (int j = 0; j < dk::kTop; ++j) {
      long long best = max(max(key[0], key[1]), max(key[2], key[3]));
#pragma unroll
      for (int s = 16; s; s >>= 1) best = max(best, __shfl_xor_sync(~0u, best, s));
      const int e = dk::kExperts - 1 - int(best & 0xffffffffll);
      const float mine = score[e >> 5];
      v[j] = __shfl_sync(~0u, mine, e & 31);
      pick[j] = e;
      total = __fadd_rn(total, v[j]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (i * 32 + lane == e) key[i] = INT64_MIN;
    }
    if (lane < dk::kTop) {
      id[row * dk::kTop + lane] = pick[lane];
      a.probs[row * dk::kTop + lane] = v[lane] / (total + 1e-20f) * 1.5f;
    }
  }
  __syncthreads();
  if (t < n) {
    const int mine = id[t] * 16 + t;
    int rank = 0;
#pragma unroll
    for (int i = 0; i < N; ++i)
      if (i < n) rank += id[i] * 16 + i < mine;
    a.perm[rank] = t;
    sorted[rank] = id[t];
  }
  __syncthreads();
  if (t < n) {
    int group = 0, first = t == 0 || sorted[t] != sorted[t - 1];
#pragma unroll
    for (int i = 1; i < N; ++i) group += i <= t && sorted[i] != sorted[i - 1];
    if (first) {
      a.groups[group] = sorted[t];
      a.off[group] = t;
    }
  } else if (t < 2 * n + 1) {
    // Groups past the last one are empty: both of their bounds are n.
    const int g = t - n;
    int count = 1;
#pragma unroll
    for (int i = 1; i < N; ++i) count += i < n && sorted[i] != sorted[i - 1];
    if (g >= count) {
      a.off[g] = n;
      if (g < n) a.groups[g] = 0;
    }
  }
}

__device__ __forceinline__ void gate_block(const dk::RouteArgs& a, int block) {
  __shared__ float part[kWarps][kRowsMax * kOut];
  __shared__ int done;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, first = block * kOut;
  float2 w[kSteps][kOut], x[kSteps][kRowsMax];
#pragma unroll
  for (int i = 0; i < kSteps; ++i) {
#pragma unroll
    for (int o = 0; o < kOut; ++o)
      w[i][o] = first + o < dk::kExperts
                    ? ONCE(__ldg, reinterpret_cast<const float2*>(a.gate + (first + o) * dk::kHidden) +
                            i * kThreads + t)
                    : make_float2(0.f, 0.f);
#pragma unroll
    for (int r = 0; r < kRowsMax; ++r)
      x[i][r] = r < a.rows ? __half22float2(__ldg(
                                 reinterpret_cast<const half2*>(a.x + r * dk::kHidden) +
                                 i * kThreads + t))
                           : make_float2(0.f, 0.f);
  }
#pragma unroll
  for (int r = 0; r < kRowsMax; ++r) {
#pragma unroll
    for (int o = 0; o < kOut; ++o) {
      float u = __fmul_rn(x[0][r].x, w[0][o].x), v = __fmul_rn(x[0][r].y, w[0][o].y);
#pragma unroll
      for (int i = 1; i < kSteps; ++i) {
        u = fmaf(x[i][r].x, w[i][o].x, u);
        v = fmaf(x[i][r].y, w[i][o].y, v);
      }
      u = __fadd_rn(u, v);
#pragma unroll
      for (int s = 16; s; s >>= 1) u = __fadd_rn(u, __shfl_xor_sync(~0u, u, s));
      if (!lane) part[warp][r * kOut + o] = u;
    }
  }
  __syncthreads();
  if (t < a.rows * kOut) {
    float v[kWarps];
#pragma unroll
    for (int i = 0; i < kWarps; ++i) v[i] = part[i][t];
#pragma unroll
    for (int s = kWarps / 2; s; s >>= 1)
#pragma unroll
      for (int i = 0; i < s; ++i) v[i] = __fadd_rn(v[i], v[i + s]);
    if (first + t % kOut < dk::kExperts)
      a.logits[t / kOut * dk::kExperts + first + t % kOut] = v[0];
  }
  __threadfence();
  __syncthreads();
  if (!t) {
    done = atomicAdd(a.count, 1);
    if (done == kGateBlocks - 1) *a.count = 0;
  }
  __syncthreads();
  if (done == kGateBlocks - 1) choose(a);
}

__global__ void __launch_bounds__(kThreads, 1)
    draft_open_kernel(const __grid_constant__ dk::DenseArgs d,
                      const __grid_constant__ dk::RouteArgs a) {
  if (int(blockIdx.x) < kGateBlocks)
    gate_block(a, blockIdx.x);
  else
    dense8_tile<16, 10, 2>(d, blockIdx.x - kGateBlocks);
}
}  // namespace

void dk::draft_open(const DenseArgs& d, int tiles, const RouteArgs& a, cudaStream_t stream) {
  draft_open_kernel<<<kGateBlocks + tiles, kThreads, 0, stream>>>(d, a);
}
