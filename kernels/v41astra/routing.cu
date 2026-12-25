// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "astra.h"
namespace astra1217 {
namespace {
constexpr int E = 384;
constexpr unsigned all_lanes = 0xffffffffu;
__device__ __forceinline__ int scan32(int v) {
  int lane = threadIdx.x % 32;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    int x = __shfl_up_sync(all_lanes, v, d);
    if (lane >= d) v += x;
  }
  return v;
}
// Low 16 bits count routes, high bits count distinct slots. An inclusive
// scan yields both the next group index and next route start.
__device__ __forceinline__ int publish(int n, int count, int* gid, int* off,
                                       int* sums) {
  int t = threadIdx.x, lane = t % 32, warp = t / 32;
  int sum = 0;
  if (t < E) {
    sum = scan32(count + (count ? 65536 : 0));
    if (lane == 31) sums[warp] = sum;
  }
  __syncthreads();
  int c = scan32(lane < 12 ? sums[lane] : 0);
  int carry = __shfl_sync(all_lanes, c, (warp + 31) % 32);
  if (warp) sum += carry;
  int first = (sum & 65535) - count;
  if (t < E && count) {
    int g = (sum >> 16) - 1;
    gid[g] = t;
    off[g] = first;
  }
  int groups = __shfl_sync(all_lanes, c, 11) >> 16;
  for (int i = groups + t; i < n; i += blockDim.x) {
    gid[i] = 0;
    off[i] = n;
  }
  if (!t) off[n] = n;
  return first;
}
__global__ void histogram(const int* ids, const int* slot, int* totals, int n) {
  __shared__ int freq[E];
  int t = threadIdx.x;
  if (t < E) freq[t] = 0;
  __syncthreads();
  int i = blockIdx.x * 1024 + t;
  if (i < n) atomicAdd(freq + slot[ids[i]], 1);
  __syncthreads();
  if (t < E) totals[blockIdx.x * E + t] = freq[t];
}
__global__ void offsets(int* totals, int* gid, int* off, int n, int num) {
  __shared__ int sums[12];
  int t = threadIdx.x;
  int v[24], count = 0;
#pragma unroll
  for (int i = 0; i < 24; i++) {
    v[i] = count;
    if (i < num) count += totals[i * E + t];
  }
  int base = publish(n, count, gid, off, sums);
#pragma unroll
  for (int i = 0; i < 24; i++) {
    if (i < num) totals[i * E + t] = base + v[i];
  }
}
template <int T, bool single>
__global__ void scatter(const int* ids, const int* slot, int* perm, int* gid,
                        int* off, const int* totals, int n) {
  __shared__ unsigned short counts[T / 32][E];
  __shared__ int sums[12], start[E];
  int t = threadIdx.x, l = t % 32, w = t / 32, i = blockIdx.x * T + t;
  int k = i < n ? slot[ids[i]] : E;
  unsigned eq = __match_any_sync(all_lanes, k);
  int before = __popc(eq & ((1u << l) - 1));
#pragma unroll
  for (int j = 0; j < E; j += 32) counts[w][j + l] = 0;
  __syncwarp();
  if (!before && k < E) counts[w][k] = __popc(eq);
  __syncthreads();
  int count = 0;
  if (t < E) {
#pragma unroll
    for (int j = 0; j < T / 32; j++) {
      int add = counts[j][t];
      counts[j][t] = count;
      count += add;
    }
  }
  int base = 0;
  if constexpr (single)
    base = publish(n, count, gid, off, sums);
  else if (t < E)
    base = totals[blockIdx.x * E + t];
  if (t < E) start[t] = base;
  __syncthreads();
  if (i < n) perm[start[k] + counts[w][k] + before] = i;
}
}  // namespace
int prefill(const int* ids, const int* slot, int* perm, int* gids, int* off,
            int* totals, int n, cudaStream_t s) {
  if (n < 1 || n > 24576) return -1;
  if (n <= 512)
    scatter<512, true><<<1, 512, 0, s>>>(ids, slot, perm, gids, off, totals, n);
  else if (n <= 1024)
    scatter<1024, true>
        <<<1, 1024, 0, s>>>(ids, slot, perm, gids, off, totals, n);
  else {
    int blocks = (n + 1023) / 1024;
    histogram<<<blocks, 1024, 0, s>>>(ids, slot, totals, n);
    if (int rc = cudaGetLastError()) return rc;
    offsets<<<1, E, 0, s>>>(totals, gids, off, n, blocks);
    if (int rc = cudaGetLastError()) return rc;
    scatter<1024, false>
        <<<blocks, 1024, 0, s>>>(ids, slot, perm, gids, off, totals, n);
  }
  return cudaGetLastError();
}

// Same permutation as stable sort by (bank slot, route index).

__global__ void build(const int* __restrict__ ids,
                      const int* __restrict__ slots, int* perm, int* gids,
                      int* off) {
  constexpr unsigned full = ~0u;
  const int t = threadIdx.x, lane = t & 31;
  __shared__ int key[36], sorted[36];
  if (t < 36) key[t] = (slots[ids[t]] << 6) + t;
  __syncthreads();
  constexpr int stride = 18;
  int k = key[lane], h = lane < 4 ? key[32 + lane] : 0x7fffffff;
#pragma unroll
  for (int i = 0; i < 36; i += stride) {
    int my = i + (t >> 5), v = key[my];
    int rank =
        __popc(__ballot_sync(full, k < v)) + __popc(__ballot_sync(full, h < v));
    if (!lane) {
      sorted[rank] = v >> 6;
      perm[rank] = my;
    }
  }
  __syncthreads();
  if (t < 32) {
    bool first0 = !t || sorted[t - 1] != sorted[t];
    bool first1 = t < 4 && sorted[31 + t] != sorted[32 + t];
    unsigned a = __ballot_sync(full, first0), b = __ballot_sync(full, first1);
    int g = __popc(a) + __popc(b);
    unsigned below = (1u << t) - 1;
    if (first0) {
      int p = __popc(a & below);
      off[p] = t;
      gids[p] = sorted[t];
    }
    if (first1) {
      int p = __popc(a) + __popc(b & below);
      off[p] = t + 32;
      gids[p] = sorted[32 + t];
    }
    if (t >= g) {
      off[t] = 36;
      gids[t] = 0;
    }
    if (t < 4 && t + 32 >= g) {
      off[t + 32] = 36;
      gids[t + 32] = 0;
    }
    if (!t) off[36] = 36;
  }
}

void groups(const int* ids, const int* slots, int* perm, int* gids, int* off,
            cudaStream_t str) {
  build<<<1, 576, 0, str>>>(ids, slots, perm, gids, off);
}

__global__ void __launch_bounds__(640)
    gate(const uint4* __restrict__ x, const uint4* __restrict__ w,
         float* __restrict__ o) {
  constexpr int R = 6, C = 1;
  int l = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int col = blockIdx.x * C, row = blockIdx.y * R;
  // 5 chunks, each 128x8. Warp reductions match the original row projection.
  uint4 W[C], X[R];
#pragma unroll
  for (int c = 0; c < C; c++) W[c] = __ldcs(w + (col + c) * 640 + threadIdx.x);
#pragma unroll
  for (int r = 0; r < R; r++) X[r] = __ldg(x + (row + r) * 640 + threadIdx.x);
  __shared__ float sm[C][R][20];
#pragma unroll
  for (int c = 0; c < C; c++) {
    float b[8];
#pragma unroll
    for (int j = 0; j < 8; j++)
      b[j] = __uint_as_float(
          unsigned(reinterpret_cast<unsigned short*>(&W[c])[j]) << 16);
#pragma unroll
    for (int r = 0; r < R; r++) {
      float dot = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        float v = __half2float(reinterpret_cast<half*>(&X[r])[j]);
        // FP16 x BF16 needs at most 19 significand bits. The normal
        // 1214 gate products fit FP32 before each ordered addition.
        dot = fmaf(v, b[j], dot);
      }
#pragma unroll
      for (int s = 16; s; s /= 2) dot += __shfl_xor_sync(0xffffffff, dot, s);
      if (l == 0) sm[c][r][warp] = dot;
    }
  }
  __syncthreads();
  if (threadIdx.x < C * R) {
    int c = threadIdx.x / R, r = threadIdx.x % R;
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 20; i += 4) {
      auto p = sm[c][r] + i;
      sum += (p[0] + p[2]) + (p[1] + p[3]);
    }
    o[(row + r) * 384 + col + c] = sum;
  }
}

void project(const void* x, const void* weight, float* out, cudaStream_t s) {
  gate<<<384, 640, 0, s>>>(static_cast<const uint4*>(x),
                           static_cast<const uint4*>(weight), out);
}
}  // namespace astra1217
