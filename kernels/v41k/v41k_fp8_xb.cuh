// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
// fp8_gemv for M = 1..24 rows (several requests'
// draft rows stacked), each row's output bit-identical to fp8_gemv_kernel<m>
// on that row's request alone (m = 1..8).
//
// fp8_gemv_kernel computes, per (output row n, token m), with the lane's K
// chunks k0 = kbeg + lane * 16 + 512 j in order:
//   dot = 0; for i = 0..15: dot = fmaf(w[n][k0 + i], x[m][k0 + i], dot)
//   acc = fmaf(dot, scale(n, k0), acc)
// then the xor-shuffle sum over lanes (offsets 16, 8, 4, 2, 1), then either a
// direct fp16 store (split 1, no bias) or partials reduced by fp8_reduce in
// split order. None of those statements involves another token, and grid,
// ksplit and the direct/partials choice depend on N, K, split and bias only.
// fp8_gemv_xb keeps every one of those statements and runs the tokens in
// chunks of up to 8 per decoded weight chunk (M is a template parameter, so
// no padded token is computed): the four 16-byte weight words of a k0 step
// are loaded once for all M tokens.
// Scheduling differences only: x is held as fp16 per chunk and widened with
// __half2float (exact, the same value __half22float2 gives).

template <int M>
__global__ void __launch_bounds__(256)
    fp8_gemv_xb_kernel(float* __restrict__ partials, half* __restrict__ out,
                       const half* __restrict__ x, const uint8_t* __restrict__ w,
                       const uint8_t* __restrict__ scales, int N, int K,
                       int direct, int ksplit) {
  constexpr int CH = (M + 7) / 8;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = blockIdx.x * 32 + warp * 4;
  const int s = blockIdx.y;
  const int kbeg = s * ksplit, k_end = min(K, kbeg + ksplit);
  const int sgroups = K / 32;
  float acc[4][M];
#pragma unroll
  for (int r = 0; r < 4; ++r)
#pragma unroll
    for (int m = 0; m < M; ++m) acc[r][m] = 0.f;
  for (int k0 = kbeg + lane * 16; k0 < k_end; k0 += 512) {
    uint32_t words[4][4] = {};  // rows past N decode zeros, never stored
    float scale[4] = {};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int n = n0 + r;
      if (n >= N) break;
      const uint4 q =
          __ldg(reinterpret_cast<const uint4*>(w + int64_t(n) * K + k0));
      words[r][0] = q.x;
      words[r][1] = q.y;
      words[r][2] = q.z;
      words[r][3] = q.w;
      const int e = scales[(n / 32) * sgroups + k0 / 32];
      scale[r] = e + 8 < 255 ? __int_as_float((e + 8) << 23)
                             : __int_as_float(e << 23) * 256.f;
    }
#pragma unroll
    for (int c = 0; c < CH; ++c) {
      constexpr int J = 8;  // chunk width; rows >= M are skipped at compile time
      half xh[J][16];
#pragma unroll
      for (int j = 0; j < J; ++j) {
        const int m = c * 8 + j;
        if (m >= M) break;
        const uint4 a =
            __ldg(reinterpret_cast<const uint4*>(x + int64_t(m) * K + k0));
        const uint4 b =
            __ldg(reinterpret_cast<const uint4*>(x + int64_t(m) * K + k0 + 8));
        const half* ha = reinterpret_cast<const half*>(&a);
        const half* hb = reinterpret_cast<const half*>(&b);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          xh[j][i] = ha[i];
          xh[j][8 + i] = hb[i];
        }
      }
      // i outermost: each x element is widened once per k0 step and the
      // four rows' dot products advance together. Per (r, token) the fmaf
      // sequence over i = 0..15 is unchanged.
      float dot[4][J];
#pragma unroll
      for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int j = 0; j < J; ++j) dot[r][j] = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        float xf[J];
#pragma unroll
        for (int j = 0; j < J; ++j)
          if (c * 8 + j < M) xf[j] = __half2float(xh[j][i]);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const uint32_t b = (words[r][i / 4] >> (8 * (i % 4))) & 0xffu;
          const uint16_t bits =
              uint16_t(((b & 0x7fu) << 7) | ((b & 0x80u) << 8));
          const float v = __half2float(__ushort_as_half(bits));
#pragma unroll
          for (int j = 0; j < J; ++j)
            if (c * 8 + j < M) dot[r][j] = fmaf(v, xf[j], dot[r][j]);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (n0 + r >= N) break;
#pragma unroll
        for (int j = 0; j < J; ++j)
          if (c * 8 + j < M)
            acc[r][c * 8 + j] = fmaf(dot[r][j], scale[r], acc[r][c * 8 + j]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 4; ++r)
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float v = acc[r][m];
#pragma unroll
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffU, v, o);
      acc[r][m] = v;
    }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int n = n0 + r;
      if (n >= N) break;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        if (direct)
          out[int64_t(m) * N + n] = __float2half_rn(acc[r][m]);
        else
          partials[(int64_t(s) * M + m) * N + n] = acc[r][m];
      }
    }
  }
}
