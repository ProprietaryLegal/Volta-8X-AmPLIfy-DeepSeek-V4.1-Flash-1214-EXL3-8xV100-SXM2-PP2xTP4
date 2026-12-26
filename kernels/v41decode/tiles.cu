// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from the earlier build's v41astra/attention.cu and v41astra/chain.cu.
// Only the transient key representation and operand movement change.
#include <cuda_fp16.h>
#include <mma.h>

#include <type_traits>

#include "decode.h"

namespace decode1220 {
namespace {
using namespace nvcuda;
constexpr int W = 640, D = 512, H = 16;
constexpr int tile = 16, group = 4, depth = 2;
constexpr int pitch = tile * group + 8;
constexpr int area = tile * tile;

// Storage order is [token][key tile][feature tile][key][feature].
// For QK the second grid axis fixes the key tile. For PV it fixes the
// feature tile. The same flat 512-byte region is B transposed for QK
// and B as stored for PV. Increasing the inner index preserves K order.
template <bool PV>
__global__ void __launch_bounds__(32)
    tiled_multiply(const half* __restrict__ x, const half* __restrict__ k,
                   void* __restrict__ o) {
  constexpr int K = PV ? W : D;
  constexpr int slices = K / (tile * group);
  constexpr int stride = (PV ? D / tile : 1) * area;
  static_assert(K % (tile * group) == 0);
  const int t = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
  const half* ap = x + t * H * K;
  const half* bp = k + t * D * W + b * (PV ? 1 : D / tile) * area;
  using B =
      typename std::conditional<PV, wmma::row_major, wmma::col_major>::type;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, B> bf;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(c, 0.f);
  __shared__ __align__(32) half sa[2][16 * pitch];
  __shared__ __align__(32) half sb[2][area * group];
  uint4 ax[depth][group], bx[depth][group];
  const int row = lane / 8, col = (lane % 8) * 8;
  auto fetch = [&](int h, int i) {
#pragma unroll
    for (int j = 0; j < group; j++) {
      const int d = (row + j * 4) * K + col;
      ax[h][j] =
          __ldg(reinterpret_cast<const uint4*>(ap + d + i * tile * group));
      bx[h][j] = __ldg(
          reinterpret_cast<const uint4*>(bp + (i * group + j) * stride) + lane);
    }
  };
#pragma unroll
  for (int h = 0; h < depth; h++) fetch(h, h);
#pragma unroll
  for (int i = 0; i < slices; i++) {
    int h = i % depth;
#pragma unroll
    for (int j = 0; j < group; j++) {
      const int u = (row + j * 4) * pitch + col;
      *reinterpret_cast<uint4*>(sa[i & 1] + u) = ax[h][j];
      reinterpret_cast<uint4*>(sb[i & 1] + j * area)[lane] = bx[h][j];
    }
    // The next iteration's barrier also protects these reads before reuse.
    __syncwarp();
#pragma unroll
    for (int j = 0; j < group; j++) {
      wmma::load_matrix_sync(a, sa[i & 1] + j * tile, pitch);
      wmma::load_matrix_sync(bf, sb[i & 1] + j * area, tile);
      wmma::mma_sync(c, a, bf, c);
    }
    if (i + depth < slices) fetch(h, i + depth);
  }
  if constexpr (PV) {
    __shared__ __align__(32) float st[area];
    wmma::store_matrix_sync(st, c, tile, wmma::mem_row_major);
    __syncwarp();
#pragma unroll
    for (int e = lane; e < 128; e += 32) {
      auto dst =
          static_cast<half*>(o) + (t * H + e / 8) * D + b * tile + 2 * (e % 8);
      *reinterpret_cast<half2*>(dst) =
          __floats2half2_rn(st[2 * e], st[2 * e + 1]);
    }
  } else {
    wmma::store_matrix_sync(static_cast<float*>(o) + t * H * W + b * tile, c, W,
                            wmma::mem_row_major);
  }
}

// Two FP4 pairs, low nibble first. Magnitude fits in the high byte of
// the FP16 bit pattern, including 0. The sign is bit 7 of that byte.
__device__ __forceinline__ unsigned decode4(unsigned q) {
  unsigned mag = __byte_perm(0x3e3c3800u, 0x46444240u, q & 0x7777u);
  return mag | __byte_perm(0, 0x80808080u, (q >> 1) & 0x4444u);
}
__device__ __forceinline__ uint4 expand8(unsigned q, half2 scale) {
  unsigned a = decode4(q), b = decode4(q >> 16);
  uint4 w = make_uint4(__byte_perm(0, a, 0x5040), __byte_perm(0, a, 0x7060),
                       __byte_perm(0, b, 0x5040), __byte_perm(0, b, 0x7060));
  auto h = reinterpret_cast<half2*>(&w);
#pragma unroll
  for (int i = 0; i < 4; i++) h[i] = __hmul2(h[i], scale);
  return w;
}
__device__ __forceinline__ half2 e4_scale(unsigned b) {
  unsigned v = b & 127;
  half s = v == 127
               ? __ushort_as_half(0x7fff)
               : __hmul(__ushort_as_half(v << 7), __ushort_as_half(0x5c00));
  return __halves2half2(s, s);
}
__global__ void gather_hot(
    const half* __restrict__ ring, const half* __restrict__ values,
    const int64_t* __restrict__ pos, const bool* __restrict__ valid,
    const int* __restrict__ idx, const uint8_t* __restrict__ hot,
    half* __restrict__ keys, bool* __restrict__ mask, int ratio, int rows) {
  const int t = blockIdx.y, lane = threadIdx.x % 64;
  const int k = blockIdx.x * 4 + threadIdx.x / 64;
  const int p = pos[t], row = blockIdx.y * 640 + k;
  bool keep = valid[t];
  uint4 a = {};
  if (k < 128) {
    int start = pos[0], at = p - 127 + k;
    keep = keep && at >= 0 && at - start < 6;
    if (keep) {
      auto src =
          at >= start ? values + (at - start) * 512 : ring + (at & 255) * 512;
      a = __ldg(reinterpret_cast<const uint4*>(src) + lane);
    }
  } else {
    int r = idx[t * 512 + k - 128];
    keep = keep && r >= 0 && r < ((p + 1) >> (ratio - 1));
    if (keep) {
      auto src = hot + int64_t(r & (rows - 1)) * 288;
      auto q = __ldg(reinterpret_cast<const unsigned*>(src) + lane);
      half2 sc = e4_scale(__ldg(src + 256 + (lane >> 1)));
      a = expand8(q, sc);
    }
  }
  reinterpret_cast<uint4*>(
      keys)[(row / 16) * 1024 + (lane / 2) * 32 + (row % 16) * 2 + (lane % 2)] =
      a;
  if (!lane) mask[row] = !keep;
}
}  // namespace
cudaError_t gather6(const void* ring, const void* values, const int64_t* pos,
                    const bool* valid, const int* selected, const uint8_t* hot,
                    void* keys, bool* mask, int ratio, int rows, int width,
                    cudaStream_t stream) {
  gather_hot<<<dim3(width / 4, 6), 256, 0, stream>>>(
      static_cast<const half*>(ring), static_cast<const half*>(values), pos,
      valid, selected, hot, static_cast<half*>(keys), mask, ratio, rows);
  return cudaGetLastError();
}
cudaError_t qk6(const void* q, const void* keys, float* scores,
                cudaStream_t stream) {
  tiled_multiply<false><<<dim3(6, W / tile), 32, 0, stream>>>(
      static_cast<const half*>(q), static_cast<const half*>(keys), scores);
  return cudaGetLastError();
}
cudaError_t pv6(const void* p, const void* keys, void* out,
                cudaStream_t stream) {
  tiled_multiply<true><<<dim3(6, D / tile), 32, 0, stream>>>(
      static_cast<const half*>(p), static_cast<const half*>(keys), out);
  return cudaGetLastError();
}
}  // namespace decode1220
