// SPDX-License-Identifier: Apache-2.0
// K2 staged PV (1014), specialized for 16 heads and 640 gathered keys.
// One warp owns one 16-column output tile. Keep the 40 WMMA steps in
// increasing K order and convert to half only after the last FP32 sum.
#include <cuda_fp16.h>
#include <mma.h>

#include "astra.h"

using namespace nvcuda;
namespace {
constexpr int D = 512, H = 16;
__global__ void __launch_bounds__(32) astra_chain_pv(const half* __restrict__ p, const half* __restrict__ keys,
                                                      half* __restrict__ o) {
  constexpr int W = 640, DEP = 4, KT = W / 16;
  __shared__ __align__(32) half sa[16 * 16];
  __shared__ __align__(32) half sb[16 * 16];
  __shared__ __align__(32) float st[16 * 16];
  const int b = blockIdx.x, lane = threadIdx.x, nt = blockIdx.y;
  const int r = lane >> 1, part = (lane & 1) * 8;
  const half* prow = p + (size_t)b * H * W + (size_t)r * W + part;        // P row r, k cols
  const half* krow = keys + ((size_t)b * W + r) * D + nt * 16 + part;     // keys row k0+r, n cols
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(c, 0.0f);
  uint4 ra[DEP], rb[DEP];
#pragma unroll
  for (int d = 0; d < DEP; ++d) {
    ra[d] = __ldg(reinterpret_cast<const uint4*>(prow + d * 16));
    rb[d] = __ldg(reinterpret_cast<const uint4*>(krow + (size_t)d * 16 * D));
  }
#pragma unroll
  for (int i = 0; i < KT; i += DEP) {
#pragma unroll
    for (int d = 0; d < DEP; ++d) {
      *reinterpret_cast<uint4*>(&sa[r * 16 + part]) = ra[d];
      *reinterpret_cast<uint4*>(&sb[r * 16 + part]) = rb[d];
      __syncwarp();
      wmma::load_matrix_sync(a, sa, 16);
      wmma::load_matrix_sync(bf, sb, 16);
      __syncwarp();
      const int nx = i + d + DEP;
      if (nx < KT) {
        ra[d] = __ldg(reinterpret_cast<const uint4*>(prow + nx * 16));
        rb[d] = __ldg(reinterpret_cast<const uint4*>(krow + (size_t)nx * 16 * D));
      }
      wmma::mma_sync(c, a, bf, c);
    }
  }
  wmma::store_matrix_sync(st, c, 16, wmma::mem_row_major);
  __syncwarp();
  for (int e = lane; e < 128; e += 32) {
    const int rr = e >> 3, cc = (e & 7) * 2;
    const half2 v = __floats2half2_rn(st[rr * 16 + cc], st[rr * 16 + cc + 1]);
    *reinterpret_cast<half2*>(o + (size_t)b * H * D + (size_t)rr * D + nt * 16 + cc) = v;
  }
}
}

void astra1217::pv_decode(const void* p, const void* keys, void* out, int n,
                          cudaStream_t stream) {
  astra_chain_pv<<<dim3(n, D / 16), 32, 0, stream>>>(
      static_cast<const half*>(p), static_cast<const half*>(keys), static_cast<half*>(out));
}

namespace {
// Six-row QK. Four adjacent 16-wide steps are read together. Stage each
// on a 72-half pitch and alternate buffers, so the next warp barrier also
// orders reads from the previous buffer before its reuse two steps later.
__global__ void __launch_bounds__(32) astra_chain_qk6(
    const half* __restrict__ q, const half* __restrict__ keys, float* __restrict__ s) {
  constexpr int W = 640, Pitch = 72;
  __shared__ __align__(32) half sa[2][16 * Pitch];
  __shared__ __align__(32) half sb[2][16 * Pitch];
  const int b = blockIdx.x, tile = blockIdx.y;
  const int r = threadIdx.x / 8, col = (threadIdx.x % 8) * 8;
  const half* qa = q + (b * H + r) * D + col;
  const half* kb = keys + (b * W + tile * 16 + r) * D + col;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(c, 0.0f);
  uint4 ra[4], rb[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    ra[i] = __ldg(reinterpret_cast<const uint4*>(qa + i * 4 * D));
    rb[i] = __ldg(reinterpret_cast<const uint4*>(kb + i * 4 * D));
  }
#pragma unroll
  for (int h = 0; h < D / 64; ++h) {
    half* pa = sa[h % 2];
    half* pb = sb[h % 2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int offset = (r + i * 4) * Pitch + col;
      *reinterpret_cast<uint4*>(pa + offset) = ra[i];
      *reinterpret_cast<uint4*>(pb + offset) = rb[i];
      if (h + 1 < D / 64) {
        ra[i] = __ldg(reinterpret_cast<const uint4*>(qa + i * 4 * D + (h + 1) * 64));
        rb[i] = __ldg(reinterpret_cast<const uint4*>(kb + i * 4 * D + (h + 1) * 64));
      }
    }
    __syncwarp();
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      wmma::load_matrix_sync(a, pa + d * 16, Pitch);
      wmma::load_matrix_sync(bf, pb + d * 16, Pitch);
      wmma::mma_sync(c, a, bf, c);
    }
  }
  wmma::store_matrix_sync(s + b * H * W + tile * 16, c, W, wmma::mem_row_major);
}
}  // namespace

void astra1217::qk6(const void* q, const void* keys, float* out, cudaStream_t stream) {
  astra_chain_qk6<<<dim3(6, 40), 32, 0, stream>>>(
      static_cast<const half*>(q), static_cast<const half*>(keys), out);
}
