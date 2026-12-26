// SPDX-License-Identifier: Apache-2.0
// Two small steps of an index layer of a DeepSeek-V4.1 prompt chunk or turn on SM70, a warp a row instead of a program of 128 threads for 16 or 32 numbers.
//   ask:  step_rope._turn of the index query and quant_rope._qdq with fp4, group 32: E2M1 on the least power of two that holds a sixth of the greatest;
//   keep: kv_store._insert_c without its host copy: E2M1 codes by 16 with an E4M3 scale, 256 + 32 bytes a row, into the hot ring.
// The same bytes. Lane l of a warp holds columns 128 j + 4 l + 0..3.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#ifndef BREAK  // 1 to 6: builds that must fail the test
#define BREAK 0
#endif

namespace {
struct Four { float v[4]; };
__device__ __forceinline__ Four load(const half* p) {
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&raw.x)), b = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
  return {{a.x, a.y, b.x, b.y}};
}
__device__ __forceinline__ float greatest(const Four& f) { return fmaxf(fmaxf(fabsf(f.v[0]), fabsf(f.v[1])), fmaxf(fabsf(f.v[2]), fabsf(f.v[3]))); }

// E2M1's code of |a|: 0, .5, 1, 1.5, 2, 3, 4, 6 by nearest, ties to even, as _fp4_code.
__device__ __forceinline__ int code(float a) {
#if BREAK == 1  // a tie the other way
  return (a >= 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
#else
  return (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
#endif
}
__device__ __forceinline__ float value(int m) { return m < 4 ? 0.5f * m : m < 6 ? float(m - 2) : m == 6 ? 4.0f : 6.0f; }  // codes 4, 5, 6, 7: 2, 3, 4, 6

// fp32_to_fp8_e4m3fn_bits for a finite x > 0, up to 448.
__device__ __forceinline__ int e4m3(float x) {
  x = fminf(x, 448.0f);
  if (x < 0.015625f) return int(rintf(__fmul_rn(x, 512.0f)));  // steps of 2^-9; eight of them are the first normal code
  const int bits = __float_as_int(x), low = bits & 0xFFFFF;
  int up = bits >> 20;  // sign, exponent and three bits
#if BREAK == 2  // cut off, not rounded
  up += 0;
#else
  up += low > 0x80000 || (low == 0x80000 && (up & 1));
#endif
  up -= (127 - 7) << 3;
  return up > 0x7E ? 0x7E : up;
}
__device__ __forceinline__ float from_e4m3(int b) { return b < 8 ? __fmul_rn(float(b), 0.001953125f) : __int_as_float((b + ((127 - 7) << 3)) << 20); }

__global__ void __launch_bounds__(128) ask(const half* __restrict__ x, const float* __restrict__ angles, half* out, int heads, int all) {
  const int at = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;  // head `at` of all rows
  if (at >= all) return;
  Four f = load(x + int64_t(at) * 128 + 4 * l);
  if (l >= 16) {
    const float* turn = angles + int64_t(at / heads) * 64;
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const int n = 2 * (l - 16) + k;
      const float c = turn[n], s = turn[32 + n], a = f.v[2 * k], b = f.v[2 * k + 1];
#if BREAK == 3  // no rounding to FP16 between turn and rounding
      f.v[2 * k] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)), f.v[2 * k + 1] = __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c));
#else
      const float2 r = __half22float2(__floats2half2_rn(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)), __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c))));
      f.v[2 * k] = r.x, f.v[2 * k + 1] = r.y;
#endif
    }
  }
  float m = greatest(f);
#pragma unroll
  for (int o = BREAK == 4 ? 2 : 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));  // eight lanes are a group; break 4: four
  const int scale = (__float_as_int(__fmul_rn(fmaxf(m, 7.052966104933725e-38f), 1.0f / 6.0f)) + 0x7FFFFF) & 0x7F800000;  // 6 * 2^-126 at least
  const float by = __int_as_float(scale), over = __int_as_float((254 << 23) - scale);
  float r[4];
#pragma unroll
  for (int i = 0; i < 4; i++) r[i] = copysignf(__fmul_rn(value(code(__fmul_rn(fabsf(f.v[i]), over))), by), f.v[i]);
  uint2 raw;
  *reinterpret_cast<half2*>(&raw.x) = __floats2half2_rn(r[0], r[1]), *reinterpret_cast<half2*>(&raw.y) = __floats2half2_rn(r[2], r[3]);
  *reinterpret_cast<uint2*>(out + int64_t(at) * 128 + 4 * l) = raw;
}

__global__ void __launch_bounds__(128)
    keep(const half* __restrict__ x, const int64_t* __restrict__ positions, const bool* __restrict__ valid, uint8_t* __restrict__ hot, int hot_rows, int ratio, int rows) {
  const int t = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  if (t >= rows) return;
  const int64_t position = positions[t];
  if (!valid[t] || position < 0 || (position + 1) % ratio) return;
#if BREAK == 5  // the ring forgotten by one
  uint8_t* row = hot + ((position / ratio + 1) % hot_rows) * 288;
#else
  uint8_t* row = hot + ((position / ratio) % hot_rows) * 288;
#endif
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const Four f = load(x + int64_t(t) * 512 + 128 * j + 4 * l);
    float m = greatest(f);
#pragma unroll
    for (int o = 2; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));  // four lanes are a group
    const int bits = e4m3(__fdiv_rn(fmaxf(m, 0.01171875f), 6.0f));  // 6 * 2^-9 at least
    const float scale = from_e4m3(bits);
    unsigned c = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) c |= (unsigned(__float_as_int(f.v[i])) >> 31 << 3 | code(__fdiv_rn(fabsf(f.v[i]), scale))) << (4 * (BREAK == 6 ? i ^ 1 : i));
    *reinterpret_cast<uint16_t*>(row + 64 * j + 2 * l) = c;
    if (!(l & 3)) row[256 + 8 * j + (l >> 2)] = bits;
  }
}
}  // namespace

#define API extern "C" __attribute__((visibility("default"))) int
// x, out FP16 [rows, heads, 128], out may be x; angles FP32 [rows or more, 64].
API v41pf25_ask(const void* x, const void* angles, void* out, int rows, int heads, cudaStream_t stream) {
  if (!x || !angles || !out || rows < 1 || rows > 4096 || heads < 1 || heads > 32 || reinterpret_cast<uintptr_t>(x) % 8 || reinterpret_cast<uintptr_t>(out) % 8 || reinterpret_cast<uintptr_t>(angles) % 4)
    return cudaErrorInvalidValue;
  ask<<<(rows * heads + 3) / 4, 128, 0, stream>>>(static_cast<const half*>(x), static_cast<const float*>(angles), static_cast<half*>(out), heads, rows * heads);
  return cudaGetLastError();
}
// x FP16 [rows, 512], positions INT64 [rows], valid BOOL [rows], hot UINT8 [hot_rows, 288]. No two valid rows may share a place of the ring.
API v41pf25_keep(const void* x, const void* positions, const void* valid, void* hot, int rows, int hot_rows, int ratio, cudaStream_t stream) {
  if (!x || !positions || !valid || !hot || rows < 1 || rows > 4096 || ratio < 1 || ratio > 2 || int64_t(hot_rows) * ratio < rows || reinterpret_cast<uintptr_t>(x) % 8 ||
      reinterpret_cast<uintptr_t>(positions) % 8 || reinterpret_cast<uintptr_t>(hot) % 2)
    return cudaErrorInvalidValue;
  keep<<<(rows + 3) / 4, 128, 0, stream>>>(static_cast<const half*>(x), static_cast<const int64_t*>(positions), static_cast<const bool*>(valid), static_cast<uint8_t*>(hot), hot_rows, ratio, rows);
  return cudaGetLastError();
}
