// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "tiles.h"
namespace {
// Each row has 288 gate pairs followed by 288 up pairs. Each lane
// computes V pairs. The vector cannot straddle two different rows.
// Match the original Triton clamp, libdevice expf and RN operations.
template <int B, int V>
__global__ void astra1217_swiglu(const half* __restrict__ in,
                                 half* __restrict__ out, int pairs) {
  static_assert(288 % V == 0);
  int base = (blockIdx.x * B + threadIdx.x) * V;
  if (base >= pairs) return;
  int row = base / 288;
  half2 g[V], u[V];
#pragma unroll
  for (int i = 0; i < V; i++) {
    int p = base + row * 288 + i;
    g[i] = reinterpret_cast<const half2*>(in)[p];
    u[i] = reinterpret_cast<const half2*>(in)[p + 288];
  }
  auto apply = [](float a, float b) {
    a = a > 10.f ? 10.f : a;
    b = b > 10.f ? 10.f : b;
    b = b < -10.f ? -10.f : b;
    return __fmul_rn(__fdiv_rn(a, __fadd_rn(1.f, expf(-a))), b);
  };
#pragma unroll
  for (int i = 0; i < V; i++) {
    float2 a = __half22float2(g[i]), b = __half22float2(u[i]);
    reinterpret_cast<half2*>(out)[base + i] =
        __floats2half2_rn(apply(a.x, b.x), apply(a.y, b.y));
  }
}

}  // namespace

void launch_swiglu(const void* in, void* out, int rows, cudaStream_t stream) {
  const auto* gate = static_cast<const half*>(in);
  auto* result = static_cast<half*>(out);
  const int pairs = rows * 288;
  if (rows == 36) {
    astra1217_swiglu<192, 1><<<54, 192, 0, stream>>>(gate, result, 36 * 288);
    return;
  }
  constexpr int B = 256, V = 1;
  astra1217_swiglu<B, V>
      <<<(pairs + B * V - 1) / (B * V), B, 0, stream>>>(gate, result, pairs);
}
