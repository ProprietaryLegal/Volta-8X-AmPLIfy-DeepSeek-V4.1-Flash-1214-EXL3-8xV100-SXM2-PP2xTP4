// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda_fp16.h>
#include <mma.h>

#include <cmath>
#include <cstdint>

// From the production mode 3 WMMA schedule in ds41_sparse_prefill_sm70.cu.
// Window = 128, packed rows = 512. All four warps see the same key
// sequence. Each one owns a 128-element slice of the latent dimension.
#include "astra.h"
namespace astra1217 {
using namespace nvcuda;

constexpr int kD = 512;  // latent width (K = V)
constexpr int kHG = 16;  // heads per CTA = WMMA M
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kDW = kD / kWarps;  // 128 latent dims per warp
constexpr int kKT = kDW / 16;     // QK k-steps per warp
constexpr int kNT = kDW / 16;     // PV n-tiles per warp
constexpr int kLdK = kDW + 8;     // half, per-warp K/V slice row
using FragA = wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>;
using FragBc =
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major>;
using FragBr =
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major>;
using FragC = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

__device__ __forceinline__ uint32_t pack_half2(float a, float b) {
  const half2 h = __halves2half2(__float2half_rn(a), __float2half_rn(b));
  return *reinterpret_cast<const uint32_t*>(&h);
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
constexpr int kBN3 = 16;                  // keys per block (one WMMA n-tile)
constexpr int kSlice3 = kBN3 * kLdK * 2;  // 4,352 B per warp slice
constexpr int kOffH3 =
    kWarps * kSlice3;  // handoff accumulators: 3 boundaries x 2 buffers
constexpr int kSmem3QK = kOffH3 + (kWarps - 1) * 2 * 16 * 16 * 4;
constexpr int kSmem3PV =
    kWarps * kSlice3;  // epilogue stages 16 x 16 tiles in the warp's slice
static_assert(kSlice3 % 32 == 0 && kOffH3 % 32 == 0,
              "WMMA pointers need 256-bit alignment");

// Gather this warp's 128-dim slice of the 16 rows of a block; lane j < 16 holds
// row id j (-1 -> +0.0 row).
__device__ __forceinline__ void gather16(half* sK, long long row, int warp,
                                         int lane,
                                         const half* __restrict__ swa) {
  const unsigned full = 0xffffffffu;
  const int sub = lane & 15,
            rsel = lane >> 4;  // 16 lanes x 16 B per row, 2 rows per pass
  uint4 v[8];
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const long long r = __shfl_sync(full, row, p * 2 + rsel);
    v[p] = make_uint4(0u, 0u, 0u, 0u);
    if (r >= 0)
      v[p] = __ldg(
          reinterpret_cast<const uint4*>(swa + r * kD + warp * kDW + sub * 8));
  }
#pragma unroll
  for (int p = 0; p < 8; ++p)
    *reinterpret_cast<uint4*>(sK + (p * 2 + rsel) * kLdK + sub * 8) = v[p];
}

// All codes and finite scales are exactly representable in half. Shifting the
// seven scale bits and multiplying by 256 also preserves E4M3FN subnormals.
// The low seven bits 0x7f denote NaN. A negative row id stages positive zeros.
struct PackedStage {
  uint2 q[4];
  unsigned s[4];
  int row;
  template <bool Primed = false>
  __device__ __forceinline__ void prefetch(const int64_t* ids, int block,
                                           int warp, int lane,
                                           const uint8_t* hot) {
    int bb = lane & 7;
#pragma unroll
    for (int p = 0; p < 4; p++) {
      int64_t r;
      if constexpr (Primed)
        r = __shfl_sync(0xffffffffu, row, p * 4 + (lane >> 3));
      else
        r = ids[16 * block + p * 4 + (lane >> 3)];
      q[p] = {};
      s[p] = 0;
      if (r >= 0) {
        auto base = hot + r * 288;
        q[p] = __ldg(reinterpret_cast<const uint2*>(base) + 8 * warp + bb);
        s[p] = __ldg(base + 256 + 8 * warp + bb);
      }
    }
  }
  template <bool Banks = false>
  __device__ __forceinline__ void emit(half* sk, int lane) {
#pragma unroll
    for (int p = 0; p < 4; p++) {
      half2 sc = e4_scale(s[p]);
      uint4* d = reinterpret_cast<uint4*>(sk + (4 * p + (lane >> 3)) * kLdK +
                                          (lane & 7) * 16);
      // A lane stores two adjacent 16-byte vectors. Starting lanes
      // 4..7 on their second vector makes each 8-lane transaction use
      // all 32 shared banks once. The two vectors keep their addresses.
      const int second = Banks ? (lane >> 2) & 1 : 0;
      d[second] = expand8(second ? q[p].y : q[p].x, sc);
      d[1 - second] = expand8(second ? q[p].x : q[p].y, sc);
    }
  }
};
template <bool Raw, bool Banks>
__device__ __forceinline__ void qk3_body(
    const half* __restrict__ q, int64_t q_st, int64_t q_sh,
    const half* __restrict__ swa, const int64_t* __restrict__ widx,
    int64_t widx_st, int nw, const uint8_t* __restrict__ ckv,
    const int64_t* __restrict__ cidx, int64_t cidx_st, int nc,
    float* __restrict__ scores, int64_t s_st, int heads) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int t = blockIdx.x, h0 = Banks ? 0 : blockIdx.y * kHG;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  half* sK = reinterpret_cast<half*>(smem + warp * kSlice3);
  float* hand = reinterpret_cast<float*>(smem + kOffH3);
  const int W = nw + nc, nb = W / kBN3;
  FragA qa[kKT];
  const half* qb = q + static_cast<int64_t>(t) * q_st +
                   static_cast<int64_t>(h0) * q_sh + warp * kDW;
#pragma unroll
  for (int kk = 0; kk < kKT; ++kk)
    wmma::load_matrix_sync(qa[kk], qb + kk * 16, static_cast<unsigned>(q_sh));
  const int64_t* wrow = widx + static_cast<int64_t>(t) * widx_st;
  const int64_t* crow = cidx + static_cast<int64_t>(t) * cidx_st;
  PackedStage next;
  if constexpr (Banks) next = {};
  float* srow =
      scores + static_cast<int64_t>(t) * s_st + static_cast<int64_t>(h0) * W;
  for (int i = 0; i < nb + kWarps - 1; ++i) {
    const int b = i - warp;
    if (b >= 0 && b < nb) {
      if constexpr (Banks) {
        // Start the next packed load before expanding this block. Each
        // warp first visits eight window blocks, then 32 packed blocks.
        PackedStage previous = next;
        if (b >= 7 && b < 39) next.prefetch(crow, b - 7, warp, lane, ckv);
        if (b < 8)
          gather16(sK, lane < 16 ? wrow[16 * b + lane] : -1, warp, lane, swa);
        else
          previous.emit<true>(sK, lane);
      } else {
        if (b < 8) {
          gather16(sK, lane < 16 ? wrow[16 * b + lane] : -1, warp, lane, swa);
        } else {
          next.emit<Banks>(sK, lane);
        }
        if (b >= 7 && b < 39) next.prefetch(crow, b - 7, warp, lane, ckv);
      }
      __syncwarp();
      FragC acc;
      if (warp == 0)
        wmma::fill_fragment(acc, 0.0f);
      else if constexpr (Raw) {
        // The next warp consumes exactly the same fragment in the same
        // lane layout. Keep two parity buffers as on the row-major path.
        static_assert(FragC::num_elements == 8);
        auto src = reinterpret_cast<const float4*>(
            hand + ((warp - 1) * 2 + (b & 1)) * 256);
#pragma unroll
        for (int j = 0; j < 2; j++) {
          float4 v = src[j * 32 + lane];
          acc.x[j * 4] = v.x;
          acc.x[j * 4 + 1] = v.y;
          acc.x[j * 4 + 2] = v.z;
          acc.x[j * 4 + 3] = v.w;
        }
      } else
        wmma::load_matrix_sync(acc, hand + ((warp - 1) * 2 + (b & 1)) * 256, 16,
                               wmma::mem_row_major);
#pragma unroll
      for (int kk = 0; kk < kKT; ++kk) {
        FragBc kf;
        wmma::load_matrix_sync(kf, sK + kk * 16, kLdK);
        wmma::mma_sync(acc, qa[kk], kf, acc);
      }
      if (warp < kWarps - 1 && Raw) {
        auto dst = reinterpret_cast<float4*>(hand + (warp * 2 + (b & 1)) * 256);
#pragma unroll
        for (int j = 0; j < 2; j++)
          dst[j * 32 + lane] = make_float4(acc.x[j * 4], acc.x[j * 4 + 1],
                                           acc.x[j * 4 + 2], acc.x[j * 4 + 3]);
      } else if (warp < kWarps - 1)
        wmma::store_matrix_sync(hand + (warp * 2 + (b & 1)) * 256, acc, 16,
                                wmma::mem_row_major);
      else
        wmma::store_matrix_sync(srow + b * kBN3, acc, static_cast<unsigned>(W),
                                wmma::mem_row_major);
      __syncwarp();  // this warp's sK reads before its next gather overwrites
                     // the slice
    }
    __syncthreads();  // handoff i -> i + 1
  }
}

template <bool Raw>
__global__ void __launch_bounds__(kThreads, 4)
    qk3_kernel(const half* __restrict__ q, int64_t q_st, int64_t q_sh,
               const half* __restrict__ swa, const int64_t* __restrict__ widx,
               int64_t widx_st, int nw, const uint8_t* __restrict__ ckv,
               const int64_t* __restrict__ cidx, int64_t cidx_st, int nc,
               float* __restrict__ scores, int64_t s_st, int heads) {
  qk3_body<Raw, false>(q, q_st, q_sh, swa, widx, widx_st, nw, ckv, cidx,
                       cidx_st, nc, scores, s_st, heads);
}

__global__ void __launch_bounds__(kThreads, 4)
    qk_banks(const half* __restrict__ q, const half* __restrict__ swa,
             const int64_t* __restrict__ widx, const uint8_t* __restrict__ ckv,
             const int64_t* __restrict__ cidx, float* __restrict__ out) {
  qk3_body<true, true>(q, 8192, 512, swa, widx, 128, 128, ckv, cidx, 512, 512,
                       out, 10240, 16);
}

template <bool Prime, bool Banks>
__device__ __forceinline__ void pv3_body(
    const half* __restrict__ probs, int64_t p_st, const half* __restrict__ swa,
    const int64_t* __restrict__ widx, int64_t widx_st, int nw,
    const uint8_t* __restrict__ ckv, const int64_t* __restrict__ cidx,
    int64_t cidx_st, int nc, half* __restrict__ out, int64_t o_st,
    int64_t o_sh) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int t = blockIdx.x, h0 = Banks ? 0 : blockIdx.y * kHG;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  half* sK = reinterpret_cast<half*>(smem + warp * kSlice3);
  const int W = nw + nc, nb = W / kBN3;
  const int64_t* wrow = widx + static_cast<int64_t>(t) * widx_st;
  const int64_t* crow = cidx + static_cast<int64_t>(t) * cidx_st;
  PackedStage next;
  const half* prow =
      probs + static_cast<int64_t>(t) * p_st + static_cast<int64_t>(h0) * W;
  FragC o[kNT];
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt) wmma::fill_fragment(o[nt], 0.0f);
  for (int b = 0; b < nb; ++b) {
    if (b < 8) {
      gather16(sK, lane < 16 ? wrow[16 * b + lane] : -1, warp, lane, swa);
    } else {
      next.emit<Banks>(sK, lane);
    }
    if (b >= 7 && b < 39) next.prefetch<Prime>(crow, b - 7, warp, lane, ckv);
    if constexpr (Prime) {
      // One compressed-row number per lane, fetched before the next
      // iteration needs its address. Positions are -1 or in the hot ring.
      if (b >= 6 && b < 38)
        next.row = static_cast<int>(__ldg(crow + (b - 6) * 16 + (lane & 15)));
    }
    __syncwarp();
    FragA pa;
    wmma::load_matrix_sync(pa, prow + b * kBN3, static_cast<unsigned>(W));
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
      FragBr vf;
      wmma::load_matrix_sync(vf, sK + nt * 16, kLdK);
      wmma::mma_sync(o[nt], pa, vf, o[nt]);
    }
    __syncwarp();
  }
  // Epilogue: FP32 -> FP16 round-to-nearest (torch.bmm FP16 out), one 16 x 16
  // tile at a time through the warp's own slice (1 KB of its 4,352 B;
  // warp-private, so no CTA barrier).
  float* stage = reinterpret_cast<float*>(sK);
  half* ob = out + static_cast<int64_t>(t) * o_st +
             static_cast<int64_t>(h0) * o_sh + warp * kDW;
  const int r = lane >> 1, c8 = (lane & 1) * 8;
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt) {
    wmma::store_matrix_sync(stage, o[nt], 16, wmma::mem_row_major);
    __syncwarp();
    const float* s = stage + r * 16 + c8;
    *reinterpret_cast<uint4*>(ob + r * o_sh + nt * 16 + c8) =
        make_uint4(pack_half2(s[0], s[1]), pack_half2(s[2], s[3]),
                   pack_half2(s[4], s[5]), pack_half2(s[6], s[7]));
    __syncwarp();
  }
}

template <bool Prime>
__global__ void __launch_bounds__(kThreads, 4)
    pv3_kernel(const half* __restrict__ probs, int64_t p_st,
               const half* __restrict__ swa, const int64_t* __restrict__ widx,
               int64_t widx_st, int nw, const uint8_t* __restrict__ ckv,
               const int64_t* __restrict__ cidx, int64_t cidx_st, int nc,
               half* __restrict__ out, int64_t o_st, int64_t o_sh) {
  pv3_body<Prime, false>(probs, p_st, swa, widx, widx_st, nw, ckv, cidx,
                         cidx_st, nc, out, o_st, o_sh);
}

__global__ void __launch_bounds__(kThreads, 4)
    pv_banks(const half* __restrict__ probs, const half* __restrict__ swa,
             const int64_t* __restrict__ widx, const uint8_t* __restrict__ ckv,
             const int64_t* __restrict__ cidx, half* __restrict__ out) {
  pv3_body<true, true>(probs, 10240, swa, widx, 128, 128, ckv, cidx, 512, 512,
                       out, 8192, 512);
}

template <bool WarpPass>
void launch_attention(bool pv, const void* x, const void* rows,
                      const int64_t* widx, const uint8_t* hot,
                      const int64_t* cidx, void* out, int m,
                      cudaStream_t stream) {
  auto in = static_cast<const half*>(x);
  auto swa = static_cast<const half*>(rows);
  if (pv)
    pv3_kernel<WarpPass><<<m, kThreads, kSmem3PV, stream>>>(
        in, 10240, swa, widx, 128, 128, hot, cidx, 512, 512,
        static_cast<half*>(out), 8192, 512);
  else
    qk3_kernel<WarpPass><<<m, kThreads, kSmem3QK, stream>>>(
        in, 8192, 512, swa, widx, 128, 128, hot, cidx, 512, 512,
        static_cast<float*>(out), 10240, 16);
}

void attend(bool pv, const void* x, const void* rows, const int64_t* widx,
            const uint8_t* hot, const int64_t* cidx, void* out, int m,
            cudaStream_t stream, bool warp_pass, bool banks) {
  if (banks) {
    auto in = static_cast<const half*>(x);
    auto swa = static_cast<const half*>(rows);
    if (pv)
      pv_banks<<<m, kThreads, kSmem3PV, stream>>>(in, swa, widx, hot, cidx,
                                                  static_cast<half*>(out));
    else
      qk_banks<<<m, kThreads, kSmem3QK, stream>>>(in, swa, widx, hot, cidx,
                                                  static_cast<float*>(out));
  } else if (warp_pass)
    launch_attention<true>(pv, x, rows, widx, hot, cidx, out, m, stream);
  else
    launch_attention<false>(pv, x, rows, widx, hot, cidx, out, m, stream);
}

// All reachable compressed rows are resident. The gather writes the
// original 640-key layout in 16-byte stripes, with no 'selected' copy.
// Ring positions use the start of the whole chunk, even for its tail.
__global__ void gather_hot(const half* __restrict__ ring,
                           const half* __restrict__ values,
                           const int64_t* __restrict__ pos,
                           const bool* __restrict__ valid,
                           const int* __restrict__ idx,
                           const uint8_t* __restrict__ hot,
                           half* __restrict__ keys, bool* __restrict__ mask,
                           int ratio, int first, int rows, int tokens) {
  const int t = first + blockIdx.y, lane = threadIdx.x % 64;
  const int k = blockIdx.x * 4 + threadIdx.x / 64;
  const int p = pos[t], row = blockIdx.y * 640 + k;
  bool keep = valid[t];
  uint4 a = {};
  if (k < 128) {
    int start = pos[0], at = p - 127 + k;
    keep = keep && at >= 0 && at - start < tokens;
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
  reinterpret_cast<uint4*>(keys)[row * 64 + lane] = a;
  if (!lane) mask[row] = !keep;
}

// Write an entire 128-index stripe per CTA and materialize the matching
// softmax mask at the same time. No temporary int64 concatenation.
__global__ void setup_indices(const int64_t* __restrict__ pos,
                              const bool* __restrict__ valid,
                              const int* __restrict__ idx,
                              int64_t* __restrict__ w, int64_t* __restrict__ c,
                              bool* __restrict__ mask, int rows, int ratio,
                              int tokens) {
  const int t = blockIdx.y, j = blockIdx.x * 128 + threadIdx.x;
  int p = pos[t];
  bool keep = valid[t];
  if (j < 128) {
    int at = p - 127 + j, start = pos[0];
    keep = keep && at >= 0 && at - start < tokens;
    w[t * 128 + j] = keep ? (at >= start ? at - start + 256 : at & 255) : -1;
  } else {
    int k = t * 512 + j - 128, r = idx[k];
    keep = keep && r >= 0 && r < ((p + 1) >> (ratio - 1));
    c[k] = keep ? (r & (rows - 1)) : -1;
  }
  mask[t * 640 + j] = !keep;
}

void gather(const void* ring, const void* values, const int64_t* pos,
            const bool* valid, const int* idx, const uint8_t* hot, void* keys,
            bool* mask, int n, int rows, int ratio, int first, int tokens,
            int width, cudaStream_t stream) {
  gather_hot<<<dim3(width / 4, n), 256, 0, stream>>>(
      static_cast<const half*>(ring), static_cast<const half*>(values), pos,
      valid, idx, hot, static_cast<half*>(keys), mask, ratio, first, rows,
      tokens);
}

void prepare(const int64_t* pos, const bool* valid, const int* idx, int64_t* w,
             int64_t* c, bool* mask, int tokens, int rows, int ratio,
             cudaStream_t stream) {
  setup_indices<<<dim3(5, tokens), 128, 0, stream>>>(pos, valid, idx, w, c,
                                                     mask, rows, ratio, tokens);
}
}  // namespace astra1217
