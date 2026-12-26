// SPDX-License-Identifier: Apache-2.0
// Checks a round's drafts from the four vocabulary shards in one launch: each verify row's
// token is argmax(logits), or argmax(logits / T + G(key, position)) for a sampled request,
// lowest id on a tie. The longest draft prefix that equals those tokens is kept and the
// token at the first difference is the round's last one.
//
// These are the tokens the engine's gathered path (T = 0) and its shard path (T > 0) give,
// so the text does not change. What goes: the all-gather of 6 x 129,280 logits, the block
// statistics, the rejection and resampling kernels.
#include <cuda_fp16.h>

#include "pick.cuh"

namespace {
constexpr int kSpan = 2048, kThreads = 256, kEach = kSpan / 2 / kThreads;

__global__ void __launch_bounds__(kThreads, 2)
    accept_kernel(const __grid_constant__ dk::AcceptArgs a) {
  __shared__ Best part[dk::kPickRows > kThreads / 32 ? dk::kPickRows : kThreads / 32];
  __shared__ int turn;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int row = blockIdx.x, chunk = blockIdx.y, chunks = gridDim.y;
  Best best{-INFINITY, 0x7fffffff};
  {
    const half2* x = reinterpret_cast<const half2*>(a.logits + row * a.stride + chunk * kSpan);
    const float temperature = *a.temperature;
    const bool noisy = temperature > 0.f;
    const uint32_t seed = noisy ? row_seed(*a.key, a.positions[row] + 1) : 0u;
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
      const int at = i * kThreads + t, id = chunk * kSpan + 2 * at;
      if (id >= a.count) break;
      float2 v = __half22float2(__ldg(x + at));
      if (noisy) {
        v.x = __fadd_rn(v.x / temperature, keyed_noise(seed, uint32_t(a.start + id)));
        v.y = __fadd_rn(v.y / temperature, keyed_noise(seed, uint32_t(a.start + id + 1)));
      }
      best = better(best, {v.x, a.start + id});
      if (id + 1 < a.count) best = better(best, {v.y, a.start + id + 1});
    }
  }
  best = warp_best(best);
  if (!lane) part[warp] = best;
  __syncthreads();
  if (!t) {
    best = part[0];
#pragma unroll
    for (int i = 1; i < kThreads / 32; ++i) best = better(best, part[i]);
    a.scratch[row * chunks + chunk] = {__float_as_int(best.value), best.id};
    __threadfence();
    turn = atomicAdd(a.arrived, 1);
  }
  __syncthreads();
  if (turn != a.rows * chunks - 1) return;  // the whole block leaves or stays
  // The block that came last does the rest.
  if (!t) *a.arrived = 0;
  if (warp < a.rows) {
    Best v{-INFINITY, 0x7fffffff};
#pragma unroll 1
    for (int c = lane; c < chunks; c += 32) {
      const int2 s = __ldcg(a.scratch + warp * chunks + c);
      v = better(v, {__int_as_float(s.x), s.y});
    }
    v = warp_best(v);
    if (!lane) part[warp] = v;
  }
  __syncthreads();
  exchange(a.box, a.rank, part, a.rows);
  __syncthreads();
  if (!t) {
    int kept = 0;
    bool same = true;
#pragma unroll 1
    for (int r = 0; r < a.rows; ++r) {
      a.tokens[r] = part[r].id;
      if (r + 1 < a.rows) {
        same = same && a.drafts[r + 1] == part[r].id && part[r].id != a.dead;
        kept += same;
      }
    }
    for (int r = a.rows; r < a.width; ++r) a.tokens[r] = 0;
    *a.kept = kept + 1;
  }
}
}  // namespace

void dk::accept(const AcceptArgs& a, cudaStream_t stream) {
  accept_kernel<<<dim3(a.rows, (a.count + kSpan - 1) / kSpan), kThreads, 0, stream>>>(a);
}
cudaError_t dk::pick_reset(void* own) {
  auto* box = static_cast<PickBox*>(own);
  cudaError_t rc = cudaMemset(box->epoch, 0, sizeof(box->epoch));
  if (rc == cudaSuccess) rc = cudaMemset(box->data, 0x7f, sizeof(box->data));
  return rc == cudaSuccess ? cudaDeviceSynchronize() : rc;
}
