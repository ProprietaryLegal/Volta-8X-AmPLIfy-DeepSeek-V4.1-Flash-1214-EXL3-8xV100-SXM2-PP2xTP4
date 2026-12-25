// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp16.h>

#include <cstdint>

#include "astra.h"

namespace astra1217 {
namespace projection {
constexpr int H = 5120;
__device__ __forceinline__ float add(float x, float y) {
  return __fadd_rn(x, y);
}
__device__ __forceinline__ float mul(float x, float y) {
  return __fmul_rn(x, y);
}
__device__ __forceinline__ float2 pair(const float* __restrict__ a) {
  return __ldg(reinterpret_cast<const float2*>(a));
}
__device__ __forceinline__ float dot(const float2 (&a)[4],
                                     const float2 (&b)[4]) {
  float x = mul(a[0].x, b[0].x);
  float y = mul(a[0].y, b[0].y);
#pragma unroll
  for (int i = 1; i < 4; i++) {
    x = add(x, mul(a[i].x, b[i].x));
    y = add(y, mul(a[i].y, b[i].y));
  }
  return add(x, y);
}
template <int P>
__device__ __forceinline__ void merge(const float2 (&a)[P][4],
                                      const float2 (&b)[P][4], float* sm) {
  float d[P];
#pragma unroll
  for (int i = 0; i < P; ++i) d[i] = dot(a[i], b[i]);
  if constexpr (P == 2) d[0] = add(d[0], d[1]);
#pragma unroll
  for (int offset = 16 / P; offset > 0; offset /= 2)
    d[0] = add(d[0], __shfl_xor_sync(0xffffffff, d[0], offset));
  if (threadIdx.x % (32 / P) == 0) *sm = d[0];
}
// For a short tail, give two blocks different halves of the 24 columns.
// For a full chunk put two original lanes in one thread. Combine the
// first XOR pair locally, then keep exactly the remaining XOR tree.
template <int P>
__global__ void weights(const float* __restrict__ v,
                        const float* __restrict__ fn, float* __restrict__ dots,
                        float* __restrict__ sq, int count) {
  static_assert(P == 1 || P == 2);
  constexpr int R = 5, G = P == 1 ? 2 : 1, U = P == 1 ? 4 : 2;
  const int x = threadIdx.x;
  int rows = (count + R - 1) / R;
  int blocks = 20 * rows;
  int bid = blockIdx.x % blocks;
  int group = blockIdx.x / blocks;
  int k = P == 1 ? bid % 20 : bid / rows;
  int row0 = (P == 1 ? bid / 20 : bid % rows) * R;
  int virt = x / (32 / P), lane = x % (32 / P);
  int col = k * 256 + virt * 64 + 2 * lane;
  // Each group writes its own columns. Only the first writes the norm.
  __shared__ float values[4][R * 25];
  float2 a[R][P][4];
#pragma unroll
  for (int r = 0; r < R; r++) {
#pragma unroll
    for (int p = 0; p < P; p++) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        a[r][p][j] = (row0 + r < count)
                         ? pair(v + ((row0 + r) * 4 + j) * H + col + p * 32)
                         : make_float2(0, 0);
      }
    }
    if (!group) merge<P>(a[r], a[r], &values[virt][r * 25 + 24]);
  }
#pragma unroll U
  for (int mi = 0; mi < 24 / G; mi++) {
    int m = mi + group * (24 / G);
    float2 w[P][4];
#pragma unroll
    for (int p = 0; p < P; p++) {
#pragma unroll
      for (int j = 0; j < 4; j++)
        w[p][j] = pair(fn + (m * 4 + j) * H + col + p * 32);
    }
#pragma unroll
    for (int r = 0; r < R; r++) merge<P>(a[r], w, &values[virt][r * 25 + m]);
  }
  __syncthreads();
#pragma unroll
  for (int u = x; u < R * (24 / G + 1); u += 128 / P) {
    const int local = u % (24 / G + 1);
    const int t = (u / (24 / G + 1)) * 25 +
                  (local == 24 / G ? 24 : local + group * 24 / G);
    if (local == 24 / G && group) continue;
    int r = row0 + t / 25;
    if (r < count) {
      float z =
          add(add(values[0][t], values[2][t]), add(values[1][t], values[3][t]));
      if (t % 25 == 24)
        sq[r * 20 + k] = z;
      else
        dots[(r * 20 + k) * 24 + t % 25] = z;
    }
  }
}
}  // namespace projection

void hc_project(const float* v, const float* fn, float* dots, float* sq, int n,
                cudaStream_t stream) {
  const int blocks = 20 * ((n + 4) / 5);
  if (n <= 64)
    projection::weights<1><<<2 * blocks, 128, 0, stream>>>(v, fn, dots, sq, n);
  else
    projection::weights<2><<<blocks, 64, 0, stream>>>(v, fn, dots, sq, n);
}
}  // namespace astra1217
