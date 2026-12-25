// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp16.h>

#include <cstdint>

#include "astra.h"
namespace astra1217 {
namespace {
// Keep the Triton launcher's binary tree and FP32 rounding boundaries.
// Six rows have twenty 256-column chunks. Each lane owns adjacent columns.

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
__device__ __forceinline__ float down(float x) {
#pragma unroll
  for (int i = 16; i > 0; i /= 2) x = add(x, __shfl_xor_sync(0xffffffff, x, i));
  return x;
}
__device__ __forceinline__ void next4(const float* v,
                                      const half* __restrict__ y,
                                      const float* __restrict__ post,
                                      const float* __restrict__ comb, int row,
                                      int col, float2 (&n)[4]) {
  float2 a[4];
#pragma unroll
  for (int i = 0; i < 4; i++)
    a[i] = *reinterpret_cast<const float2*>(v + (row * 4 + i) * H + col);
  float2 update =
      __half22float2(__ldg(reinterpret_cast<const half2*>(y + row * H + col)));
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float scale = __ldg(comb + row * 16 + j);
    float x = mul(a[0].x, scale), z = mul(a[0].y, scale);
#pragma unroll
    for (int i = 1; i < 4; i++) {
      scale = __ldg(comb + row * 16 + 4 * i + j);
      x = add(x, mul(a[i].x, scale));
      z = add(z, mul(a[i].y, scale));
    }
    scale = __ldg(post + row * 4 + j);
    n[j] =
        make_float2(add(x, mul(scale, update.x)), add(z, mul(scale, update.y)));
  }
}
__device__ __forceinline__ float2 linear(const float2 (&n)[4],
                                         const float* __restrict__ c) {
  float x = mul(n[0].x, c[0]), y = mul(n[0].y, c[0]);
#pragma unroll
  for (int j = 1; j < 4; j++) {
    x = add(x, mul(n[j].x, c[j]));
    y = add(y, mul(n[j].y, c[j]));
  }
  return make_float2(x, y);
}
// Each block reuses three rows of the expanded residual for two weights.
// Only the first weight pair writes the collapsed rows and squared norms.
__global__ void partials(const float* v, const half* y, const float* post,
                         const float* comb, const float* fn,
                         const float* collapse, float* cbuf, float* dots,
                         float* sq, float* csq) {
  constexpr int T = 3, G = 2;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int batch = blockIdx.x / (20 * 6 / T);
  const int b = (blockIdx.x % (6 / T)) * T;
  const int k = (blockIdx.x / (6 / T)) % 20;
  const int col = k * 256 + 2 * tid;
  __shared__ float data[4][T][G + 2];
  float2 n[T][4];
#pragma unroll
  for (int r = 0; r < T; r++) {
    next4(v, y, post, comb, b + r, col, n[r]);
    if (batch == 0) {
      float2 c = linear(n[r], collapse + (b + r) * 4);
      *reinterpret_cast<float2*>(cbuf + (b + r) * H + col) = c;
      float a = down(dot(n[r], n[r]));
      float d = down(add(mul(c.x, c.x), mul(c.y, c.y)));
      if (!lane) {
        data[warp][r][G] = a;
        data[warp][r][G + 1] = d;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < G; m++) {
    float2 weight[4];
#pragma unroll
    for (int j = 0; j < 4; j++)
      weight[j] = pair(fn + ((batch * G + m) * 4 + j) * H + col);
#pragma unroll
    for (int r = 0; r < T; r++) {
      float d = down(dot(n[r], weight));
      if (!lane) data[warp][r][m] = d;
    }
  }
  __syncthreads();
  const int r = tid / (G + 2), m = tid % (G + 2);
  if (r < T && (batch == 0 || m < G)) {
    float sum = add(add(data[0][r][m], data[2][r][m]),
                    add(data[1][r][m], data[3][r][m]));
    int dst = (b + r) * 20 + k;
    if (m < G)
      dots[dst * 24 + batch * G + m] = sum;
    else if (m == G)
      sq[dst] = sum;
    else
      csq[dst] = sum;
  }
}
__device__ __forceinline__ float div_full(float a, float b) {
  // Match the original PTX division, inverse square root and exponential.
  float z;
  asm("div.full.f32 %0,%1,%2;" : "=f"(z) : "f"(a), "f"(b));
  return z;
}
__device__ __forceinline__ float invrms(float sq, int n) {
  float z;
  float mean = add(div_full(sq, float(n)), 1.0e-20f);
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(mean));
  return z;
}
__device__ __forceinline__ float expo(float a) {
  float z;
  asm("ex2.approx.f32 %0,%1;"
      : "=f"(z)
      : "f"(mul(a, __uint_as_float(0x3fb8aa3b))));
  return z;
}
template <int Off>
__device__ __forceinline__ float sum4(float a) {
  float b = add(a, __shfl_xor_sync(0xffffu, a, Off * 2));
  return add(b, __shfl_xor_sync(0xffffu, b, Off));
}
__device__ __forceinline__ float normalize(float x) {
  constexpr float eps = 1.e-6f;
  float h = fmaxf(x, __shfl_xor_sync(0xffffu, x, 2));
  h = fmaxf(h, __shfl_xor_sync(0xffffu, h, 1));
  float e = expo(add(x, -h));
  float s = add(div_full(e, sum4<1>(e)), eps);
  s = div_full(s, add(sum4<4>(s), eps));
#pragma unroll 19
  for (int i = 1; i < 20; ++i) {
    s = div_full(s, add(sum4<1>(s), eps));
    s = div_full(s, add(sum4<4>(s), eps));
  }
  return s;
}
__device__ __forceinline__ void coeff(int row, const float* __restrict__ dots,
                                      const float* __restrict__ sq,
                                      const float* scale, const float* base,
                                      float* pre, float* post, float* comb) {
  int lane = threadIdx.x & 31;
  // First 16 lanes carry the 4x4 matrix. Next eight carry pre/post.
  int k = lane < 16 ? lane + 8 : lane & 7;
  float ss = 0.f, dd = 0.f;
#pragma unroll
  for (int i = 0; i < 20; ++i) {
    ss = add(ss, __ldg(sq + row * 20 + i));
    dd = add(dd, __ldg(dots + row * 480 + 24 * i + k));
  }
  float c = __ldg(scale + (k < 8 ? k / 4 : 2));
  float b = __ldg(base + k);
  float x = add(mul(mul(dd, invrms(ss, 20480)), c), b);
  float sig = div_full(1.f, add(1.f, expo(-x)));
  if (lane < 16)
    comb[row * 16 + lane] = normalize(x);
  else if (lane < 20)
    pre[row * 4 + k] = add(sig, 1.e-6f);
  else if (lane < 24)
    post[row * 4 + k - 4] = mul(2.f, sig);
}
// Launch the coefficient work first. No block reads another block’s output.
__global__ void finish(float* v, const half* y, const float* pin,
                       const float* cin, const float* dots, const float* sq,
                       const float* csq, const float* buf, const float* w,
                       half* out, const float* scale, const float* base,
                       float* pre, float* post, float* comb) {
  int blk = blockIdx.x;
  if (blk < 6) {
    if (threadIdx.x < 32) coeff(blk, dots, sq, scale, base, pre, post, comb);
    return;
  }
  int tile = blk - 6;
  int r = tile / 20;
  int col = (tile % 20) * 256 + threadIdx.x * 2;
  float2 n[4];
  next4(v, y, pin, cin, r, col, n);
  float2 x = pair(buf + r * H + col);
  float2 norm = pair(w + col);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 20; i++) ss = add(ss, __ldg(csq + r * 20 + i));
  float inv = invrms(ss, H);
  *reinterpret_cast<half2*>(out + r * H + col) =
      __floats2half2_rn(mul(mul(x.x, inv), norm.x), mul(mul(x.y, inv), norm.y));
#pragma unroll
  for (int s = 0; s < 4; s++)
    *reinterpret_cast<float2*>(v + (r * 4 + s) * H + col) = n[s];
}

__global__ void mix(const float* dots, const float* sq, const float* scale,
                    const float* base, float* pre, float* post, float* comb,
                    int n) {
  int row = blockIdx.x * 4 + threadIdx.x / 32;
  if (row < n) coeff(row, dots, sq, scale, base, pre, post, comb);
}
}  // namespace

void hc6_parts(const float* v, const void* y, const float* post,
               const float* comb, const float* fn, const float* collapse,
               float* cbuf, float* dots, float* sq, float* csq,
               cudaStream_t stream) {
  partials<<<480, 128, 0, stream>>>(v, static_cast<const half*>(y), post, comb,
                                    fn, collapse, cbuf, dots, sq, csq);
}
void hc6_finish(float* v, const void* y, const float* pin, const float* cin,
                const float* dots, const float* sq, const float* csq,
                const float* buf, const float* w, void* out, const float* scale,
                const float* base, float* pre, float* post, float* comb,
                cudaStream_t stream) {
  finish<<<126, 128, 0, stream>>>(
      v, static_cast<const half*>(y), pin, cin, dots, sq, csq, buf, w,
      static_cast<half*>(out), scale, base, pre, post, comb);
}
void hc_mix(const float* dots, const float* sq, const float* scale,
            const float* base, float* pre, float* post, float* comb, int n,
            cudaStream_t stream) {
  mix<<<(n + 3) / 4, 128, 0, stream>>>(dots, sq, scale, base, pre, post, comb,
                                       n);
}
}  // namespace astra1217
