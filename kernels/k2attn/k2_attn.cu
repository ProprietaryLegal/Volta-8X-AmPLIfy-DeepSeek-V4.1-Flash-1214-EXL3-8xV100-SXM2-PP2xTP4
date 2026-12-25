// SPDX-License-Identifier: Apache-2.0
// Decode attention QK and PV as the exact HMMA chain production's
// cuBLAS runs (order measured by decode_probe.py at decode
// shapes: one wmma 16x16x16 chain per 16x16 output tile, k ascending, from
// zero; PV rounded to FP16 once at the end).
//
//   qk(q [n,16,512] f16, keys [n,W,512] f16, scores [n,16,W] f32, cfg, order)
//   pv(p [n,16,W] f16, keys [n,W,512] f16, out [n,16,512] f16, cfg, order)
//
// One warp per 16x16 output tile. cfg picks the load schedule only:
// 1000 * staged + 10 * warps_per_cta + depth (direct: wmma loads from global,
// `depth` steps grouped ahead of their mma calls; staged: one 16-byte load per
// lane per step, `depth` steps in flight, through a per-warp shared tile). In
// every cfg the mma calls on the accumulator are one chain in k order, so all
// cfgs have the same bits. order 0 = the chain (candidate); order 1 = even/odd
// split accumulators summed at the end (a real alternative order, the test's
// mutant; cfg 11 only). Launches go to the current stream (graph safe).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <type_traits>

using namespace nvcuda;

namespace {

constexpr int D = 512;  // latent width
constexpr int H = 16;   // heads per rank = one m tile

// Direct variant: wmma fragments loaded straight from global memory, U steps
// of loads grouped ahead of their mma calls.
template <int WPC, int U, int ORDER>
__global__ void __launch_bounds__(WPC * 32) qk_direct(const half* __restrict__ q, const half* __restrict__ keys,
                                                      float* __restrict__ s, int W) {
  const int b = blockIdx.x;
  const int tile = blockIdx.y * WPC + (threadIdx.x >> 5);
  if (tile * 16 >= W) return;  // whole warp
  const half* qb = q + (size_t)b * H * D;
  const half* kb = keys + ((size_t)b * W + (size_t)tile * 16) * D;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[U];
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf[U];
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;
  wmma::fill_fragment(c0, 0.0f);
  if (ORDER == 1) wmma::fill_fragment(c1, 0.0f);
  for (int i = 0; i < D / 16; i += U) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      wmma::load_matrix_sync(a[u], qb + (i + u) * 16, D);
      wmma::load_matrix_sync(bf[u], kb + (i + u) * 16, D);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (ORDER == 1 && ((i + u) & 1))
        wmma::mma_sync(c1, a[u], bf[u], c1);
      else
        wmma::mma_sync(c0, a[u], bf[u], c0);
    }
  }
  if (ORDER == 1)
    for (int e = 0; e < c0.num_elements; ++e) c0.x[e] = c0.x[e] + c1.x[e];
  wmma::store_matrix_sync(s + (size_t)b * H * W + (size_t)tile * 16, c0, W, wmma::mem_row_major);
}

// Staged variant: per k step a 16x16 tile of each operand is 16 rows x 32 B,
// i.e. one 16-byte load per lane (lane l: row l/2, half l%2). The warp keeps
// DEP steps of loads in flight in registers, writes a step to its own shared
// buffer and runs the same wmma load + mma on it. The mma chain is unchanged.
template <int WPC, int DEP, int PROBE = 0>
__global__ void __launch_bounds__(WPC * 32) qk_staged(const half* __restrict__ q, const half* __restrict__ keys,
                                                      float* __restrict__ s, int W) {
  __shared__ __align__(32) half sa[WPC][16 * 16];
  __shared__ __align__(32) half sb[WPC][16 * 16];
  const int b = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.y * WPC + w;
  if (tile * 16 >= W) return;
  const int r = lane >> 1, part = (lane & 1) * 8;
  const half* qrow = q + (size_t)b * H * D + (size_t)r * D + part;
  const half* krow = keys + ((size_t)b * W + (size_t)tile * 16 + r) * D + part;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(c, 0.0f);
  uint4 ra[DEP], rb[DEP];
#pragma unroll
  for (int d = 0; d < DEP; ++d) {
    ra[d] = __ldg(reinterpret_cast<const uint4*>(qrow + d * 16));
    rb[d] = __ldg(reinterpret_cast<const uint4*>(krow + d * 16));
  }
  constexpr int KT = D / 16;
  for (int i = 0; i < KT; i += DEP) {
#pragma unroll
    for (int d = 0; d < DEP; ++d) {
      *reinterpret_cast<uint4*>(&sa[w][r * 16 + part]) = ra[d];
      *reinterpret_cast<uint4*>(&sb[w][r * 16 + part]) = rb[d];
      __syncwarp();
      wmma::load_matrix_sync(a, sa[w], 16);
      wmma::load_matrix_sync(bf, sb[w], 16);
      __syncwarp();
      const int nx = PROBE == 1 ? (d % DEP) : i + d + DEP;  // PROBE 1: chain only (L1-resident loads)
      if (nx < KT) {
        ra[d] = __ldg(reinterpret_cast<const uint4*>(qrow + nx * 16));
        rb[d] = __ldg(reinterpret_cast<const uint4*>(krow + nx * 16));
      }
      if (PROBE != 2) wmma::mma_sync(c, a, bf, c);  // PROBE 2: loads only
      else c.x[0] += __half2float(a.x[0]) + __half2float(bf.x[0]);
    }
  }
  wmma::store_matrix_sync(s + (size_t)b * H * W + (size_t)tile * 16, c, W, wmma::mem_row_major);
}

template <int WPC, int U, int ORDER>
__global__ void __launch_bounds__(WPC * 32) pv_direct(const half* __restrict__ p, const half* __restrict__ keys,
                                                      half* __restrict__ o, int W) {
  __shared__ float st[WPC][16 * 16];
  const int b = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nt = blockIdx.y * WPC + w;  // 32 column tiles of 16
  const half* pb = p + (size_t)b * H * W;
  const half* kb = keys + (size_t)b * W * D + nt * 16;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[U];
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf[U];
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;
  wmma::fill_fragment(c0, 0.0f);
  if (ORDER == 1) wmma::fill_fragment(c1, 0.0f);
  const int KT = W / 16;
  int i = 0;
  for (; i + U <= KT; i += U) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      wmma::load_matrix_sync(a[u], pb + (i + u) * 16, W);
      wmma::load_matrix_sync(bf[u], kb + (size_t)(i + u) * 16 * D, D);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (ORDER == 1 && ((i + u) & 1))
        wmma::mma_sync(c1, a[u], bf[u], c1);
      else
        wmma::mma_sync(c0, a[u], bf[u], c0);
    }
  }
  for (; i < KT; ++i) {
    wmma::load_matrix_sync(a[0], pb + i * 16, W);
    wmma::load_matrix_sync(bf[0], kb + (size_t)i * 16 * D, D);
    if (ORDER == 1 && (i & 1))
      wmma::mma_sync(c1, a[0], bf[0], c1);
    else
      wmma::mma_sync(c0, a[0], bf[0], c0);
  }
  if (ORDER == 1)
    for (int e = 0; e < c0.num_elements; ++e) c0.x[e] = c0.x[e] + c1.x[e];
  wmma::store_matrix_sync(st[w], c0, 16, wmma::mem_row_major);
  __syncwarp();
  for (int e = lane; e < 128; e += 32) {
    const int rr = e >> 3, cc = (e & 7) * 2;
    const half2 v = __floats2half2_rn(st[w][rr * 16 + cc], st[w][rr * 16 + cc + 1]);
    *reinterpret_cast<half2*>(o + (size_t)b * H * D + (size_t)rr * D + nt * 16 + cc) = v;
  }
}

template <int WPC, int DEP, int PROBE = 0>
__global__ void __launch_bounds__(WPC * 32) pv_staged(const half* __restrict__ p, const half* __restrict__ keys,
                                                      half* __restrict__ o, int W) {
  __shared__ __align__(32) half sa[WPC][16 * 16];
  __shared__ __align__(32) half sb[WPC][16 * 16];
  __shared__ float st[WPC][16 * 16];
  const int b = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nt = blockIdx.y * WPC + w;
  const int r = lane >> 1, part = (lane & 1) * 8;
  const half* prow = p + (size_t)b * H * W + (size_t)r * W + part;        // P row r, k cols
  const half* krow = keys + ((size_t)b * W + r) * D + nt * 16 + part;     // keys row k0+r, n cols
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(c, 0.0f);
  const int KT = W / 16;
  uint4 ra[DEP], rb[DEP];
#pragma unroll
  for (int d = 0; d < DEP; ++d) {
    if (d < KT) {
      ra[d] = __ldg(reinterpret_cast<const uint4*>(prow + d * 16));
      rb[d] = __ldg(reinterpret_cast<const uint4*>(krow + (size_t)d * 16 * D));
    }
  }
  for (int i = 0; i < KT; i += DEP) {
#pragma unroll
    for (int d = 0; d < DEP; ++d) {
      if (i + d < KT) {
        *reinterpret_cast<uint4*>(&sa[w][r * 16 + part]) = ra[d];
        *reinterpret_cast<uint4*>(&sb[w][r * 16 + part]) = rb[d];
        __syncwarp();
        wmma::load_matrix_sync(a, sa[w], 16);
        wmma::load_matrix_sync(bf, sb[w], 16);
        __syncwarp();
        const int nx = PROBE == 1 ? (d % DEP) : i + d + DEP;
        if (nx < KT) {
          ra[d] = __ldg(reinterpret_cast<const uint4*>(prow + nx * 16));
          rb[d] = __ldg(reinterpret_cast<const uint4*>(krow + (size_t)nx * 16 * D));
        }
        if (PROBE != 2) wmma::mma_sync(c, a, bf, c);
        else c.x[0] += __half2float(a.x[0]) + __half2float(bf.x[0]);
      }
    }
  }
  wmma::store_matrix_sync(st[w], c, 16, wmma::mem_row_major);
  __syncwarp();
  for (int e = lane; e < 128; e += 32) {
    const int rr = e >> 3, cc = (e & 7) * 2;
    const half2 v = __floats2half2_rn(st[w][rr * 16 + cc], st[w][rr * 16 + cc + 1]);
    *reinterpret_cast<half2*>(o + (size_t)b * H * D + (size_t)rr * D + nt * 16 + cc) = v;
  }
}

// Fragment-direct variant: on sm_70 each lane's matrix_a row_major and
// matrix_b col_major fragment is one 16-element row (two 16-byte runs);
// matrix_b row_major is four runs of 4 (frag_layout.py dumps them). The warp learns which runs once (it
// loads a tile of element indices through wmma and checks the contiguity,
// trapping if it does not hold), then loads each step's fragments straight
// from global memory (two 16-byte loads per operand per lane), DEP steps in
// flight. The mma calls are the same chain.
template <class Frag>
__device__ __forceinline__ void frag_runs(const half* idx, int ld_unused, int& r0, int& r1, Frag& f) {
  static_assert(Frag::num_elements == 16, "expected 16 halves per lane");
  r0 = (int)__half2float(f.x[0]);
  r1 = (int)__half2float(f.x[8]);
  if ((r0 & 7) || (r1 & 7)) __trap();  // each run must be one aligned 16-byte chunk of a row
#pragma unroll
  for (int e = 1; e < 8; ++e)
    if ((int)__half2float(f.x[e]) != r0 + e || (int)__half2float(f.x[8 + e]) != r1 + e) __trap();
}

// matrix_b row_major (sm_70): four runs of 4 contiguous elements per lane.
template <class Frag>
__device__ __forceinline__ void frag_runs4(int (&r)[4], Frag& f) {
  static_assert(Frag::num_elements == 16, "expected 16 halves per lane");
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    r[j] = (int)__half2float(f.x[4 * j]);
    if (r[j] & 3) __trap();  // one aligned 8-byte chunk of a row
#pragma unroll
    for (int e = 1; e < 4; ++e)
      if ((int)__half2float(f.x[4 * j + e]) != r[j] + e) __trap();
  }
}

__device__ __forceinline__ void put4(half* x, const uint2& v) {
  const half* h = reinterpret_cast<const half*>(&v);
#pragma unroll
  for (int e = 0; e < 4; ++e) x[e] = h[e];
}

__device__ __forceinline__ void put8(half* x, const uint4& v) {
  const half* h = reinterpret_cast<const half*>(&v);
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] = h[e];
}

template <int DEP>
__global__ void __launch_bounds__(32) qk_frag(const half* __restrict__ q, const half* __restrict__ keys,
                                              float* __restrict__ s, int W) {
  __shared__ __align__(32) half idx[256];
  const int b = blockIdx.x, tile = blockIdx.y, lane = threadIdx.x;
  for (int e = lane; e < 256; e += 32) idx[e] = __int2half_rn(e);
  __syncwarp();
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
  wmma::load_matrix_sync(a, idx, 16);
  wmma::load_matrix_sync(bf, idx, 16);
  int a0, a1, b0, b1;
  frag_runs(idx, 16, a0, a1, a);
  frag_runs(idx, 16, b0, b1, bf);
  // a: element (row, col) = row * 16 + col of q rows; b col_major: (k, n) = n * 16 + k of key rows
  const half* qb = q + (size_t)b * H * D;
  const half* kb = keys + ((size_t)b * W + (size_t)tile * 16) * D;
  const half* pa0 = qb + (a0 >> 4) * D + (a0 & 15);
  const half* pa1 = qb + (a1 >> 4) * D + (a1 & 15);
  const half* pb0 = kb + (b0 >> 4) * D + (b0 & 15);
  const half* pb1 = kb + (b1 >> 4) * D + (b1 & 15);
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(c, 0.0f);
  uint4 ra0[DEP], ra1[DEP], rb0[DEP], rb1[DEP];
#pragma unroll
  for (int d = 0; d < DEP; ++d) {
    ra0[d] = __ldg(reinterpret_cast<const uint4*>(pa0 + d * 16));
    ra1[d] = __ldg(reinterpret_cast<const uint4*>(pa1 + d * 16));
    rb0[d] = __ldg(reinterpret_cast<const uint4*>(pb0 + d * 16));
    rb1[d] = __ldg(reinterpret_cast<const uint4*>(pb1 + d * 16));
  }
  constexpr int KT = D / 16;
  for (int i = 0; i < KT; i += DEP) {
#pragma unroll
    for (int d = 0; d < DEP; ++d) {
      put8(a.x, ra0[d]);
      put8(a.x + 8, ra1[d]);
      put8(bf.x, rb0[d]);
      put8(bf.x + 8, rb1[d]);
      const int nx = i + d + DEP;
      if (nx < KT) {
        ra0[d] = __ldg(reinterpret_cast<const uint4*>(pa0 + nx * 16));
        ra1[d] = __ldg(reinterpret_cast<const uint4*>(pa1 + nx * 16));
        rb0[d] = __ldg(reinterpret_cast<const uint4*>(pb0 + nx * 16));
        rb1[d] = __ldg(reinterpret_cast<const uint4*>(pb1 + nx * 16));
      }
      wmma::mma_sync(c, a, bf, c);
    }
  }
  wmma::store_matrix_sync(s + (size_t)b * H * W + (size_t)tile * 16, c, W, wmma::mem_row_major);
}

template <int DEP>
__global__ void __launch_bounds__(32) pv_frag(const half* __restrict__ p, const half* __restrict__ keys,
                                              half* __restrict__ o, int W) {
  __shared__ __align__(32) half idx[256];
  __shared__ float st[256];
  const int b = blockIdx.x, nt = blockIdx.y, lane = threadIdx.x;
  for (int e = lane; e < 256; e += 32) idx[e] = __int2half_rn(e);
  __syncwarp();
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf;
  wmma::load_matrix_sync(a, idx, 16);
  wmma::load_matrix_sync(bf, idx, 16);
  int a0, a1, rb[4];
  frag_runs(idx, 16, a0, a1, a);
  frag_runs4(rb, bf);
  // a: (h, k) = h * 16 + k of P rows (ld W); b row_major: (k, n) = k * 16 + n of key rows (ld D)
  const half* pb = p + (size_t)b * H * W;
  const half* kb = keys + (size_t)b * W * D + nt * 16;
  const half* pa0 = pb + (size_t)(a0 >> 4) * W + (a0 & 15);
  const half* pa1 = pb + (size_t)(a1 >> 4) * W + (a1 & 15);
  const half* pk[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) pk[j] = kb + (size_t)(rb[j] >> 4) * D + (rb[j] & 15);
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(c, 0.0f);
  const int KT = W / 16;
  uint4 ra0[DEP], ra1[DEP];
  uint2 rk[DEP][4];
#pragma unroll
  for (int d = 0; d < DEP; ++d) {
    if (d < KT) {
      ra0[d] = __ldg(reinterpret_cast<const uint4*>(pa0 + d * 16));
      ra1[d] = __ldg(reinterpret_cast<const uint4*>(pa1 + d * 16));
#pragma unroll
      for (int j = 0; j < 4; ++j) rk[d][j] = __ldg(reinterpret_cast<const uint2*>(pk[j] + (size_t)d * 16 * D));
    }
  }
  for (int i = 0; i < KT; i += DEP) {
#pragma unroll
    for (int d = 0; d < DEP; ++d) {
      if (i + d < KT) {
        put8(a.x, ra0[d]);
        put8(a.x + 8, ra1[d]);
#pragma unroll
        for (int j = 0; j < 4; ++j) put4(bf.x + 4 * j, rk[d][j]);
        const int nx = i + d + DEP;
        if (nx < KT) {
          ra0[d] = __ldg(reinterpret_cast<const uint4*>(pa0 + nx * 16));
          ra1[d] = __ldg(reinterpret_cast<const uint4*>(pa1 + nx * 16));
#pragma unroll
          for (int j = 0; j < 4; ++j) rk[d][j] = __ldg(reinterpret_cast<const uint2*>(pk[j] + (size_t)nx * 16 * D));
        }
        wmma::mma_sync(c, a, bf, c);
      }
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

// Smem variant: the CTA's NW warps load the tile's whole K range (and the
// shared operand) into shared memory with every 16-byte load in flight, then
// T warps run the same chain from shared memory (padded rows: no bank
// conflicts). QK: T key tiles of one token per CTA (q shared). PV: T column
// tiles of one token per CTA (P shared).
constexpr int QLD = D + 8;  // 520 halves

template <int T, int NW>
__global__ void __launch_bounds__(NW * 32) qk_smem(const half* __restrict__ q, const half* __restrict__ keys,
                                                   float* __restrict__ s, int W) {
  extern __shared__ __align__(32) unsigned char smraw[];
  half* sm = reinterpret_cast<half*>(smraw);  // rows 0..15 q, then 16*T key rows
  const int b = blockIdx.x, w = threadIdx.x >> 5;
  const int tile0 = blockIdx.y * T;
  const int tiles = min(T, W / 16 - tile0);
  const int rows = 16 + 16 * tiles;
  const half* qb = q + (size_t)b * H * D;
  const half* kb = keys + ((size_t)b * W + (size_t)tile0 * 16) * D;
  const int n16 = rows * (D / 8);
  // batches of 8 loads per thread in flight, then their stores
  for (int i0 = threadIdx.x; i0 < n16; i0 += 8 * NW * 32) {
    uint4 v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int i = i0 + u * NW * 32;
      if (i < n16) {
        const int row = i >> 6, c = (i & 63) * 8;
        const half* src = row < 16 ? qb + (size_t)row * D + c : kb + (size_t)(row - 16) * D + c;
        v[u] = __ldg(reinterpret_cast<const uint4*>(src));
      }
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int i = i0 + u * NW * 32;
      if (i < n16) *reinterpret_cast<uint4*>(sm + (i >> 6) * QLD + (i & 63) * 8) = v[u];
    }
  }
  __syncthreads();
  if (w >= tiles) return;
  const half* sk = sm + (16 + 16 * w) * QLD;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(c, 0.0f);
#pragma unroll 4
  for (int kk = 0; kk < D / 16; ++kk) {
    wmma::load_matrix_sync(a, sm + kk * 16, QLD);
    wmma::load_matrix_sync(bf, sk + kk * 16, QLD);
    wmma::mma_sync(c, a, bf, c);
  }
  wmma::store_matrix_sync(s + (size_t)b * H * W + (size_t)(tile0 + w) * 16, c, W, wmma::mem_row_major);
}

template <int T, int NW>
__global__ void __launch_bounds__(NW * 32) pv_smem(const half* __restrict__ p, const half* __restrict__ keys,
                                                   half* __restrict__ o, int W) {
  extern __shared__ __align__(32) unsigned char smraw[];
  constexpr int KLD = T == 1 ? 16 : 16 * T + 8;
  const int PLD = W + 8;
  half* sp = reinterpret_cast<half*>(smraw);  // 16 rows x PLD
  half* sk = sp + 16 * PLD;                   // W rows x KLD
  float* st = reinterpret_cast<float*>(sk + (size_t)W * KLD);  // T x 256
  const int b = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col0 = blockIdx.y * T * 16;
  const half* pb = p + (size_t)b * H * W;
  const half* kb = keys + (size_t)b * W * D + col0;
  const int pv16 = W / 8;               // uint4 per P row
  const int np = 16 * pv16;
  const int nk = W * 2 * T;             // uint4 of the key slab
  for (int i0 = threadIdx.x; i0 < np + nk; i0 += 8 * NW * 32) {
    uint4 v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int i = i0 + u * NW * 32;
      if (i < np) {
        const int row = i / pv16, c = (i - row * pv16) * 8;
        v[u] = __ldg(reinterpret_cast<const uint4*>(pb + (size_t)row * W + c));
      } else if (i < np + nk) {
        const int j = i - np, row = j / (2 * T), c = (j - row * 2 * T) * 8;
        v[u] = __ldg(reinterpret_cast<const uint4*>(kb + (size_t)row * D + c));
      }
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int i = i0 + u * NW * 32;
      if (i < np) {
        const int row = i / pv16, c = (i - row * pv16) * 8;
        *reinterpret_cast<uint4*>(sp + row * PLD + c) = v[u];
      } else if (i < np + nk) {
        const int j = i - np, row = j / (2 * T), c = (j - row * 2 * T) * 8;
        *reinterpret_cast<uint4*>(sk + row * KLD + c) = v[u];
      }
    }
  }
  __syncthreads();
  if (w >= T) return;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(c, 0.0f);
  const int KT = W / 16;
#pragma unroll 4
  for (int kk = 0; kk < KT; ++kk) {
    wmma::load_matrix_sync(a, sp + kk * 16, PLD);
    wmma::load_matrix_sync(bf, sk + (size_t)kk * 16 * KLD + w * 16, KLD);
    wmma::mma_sync(c, a, bf, c);
  }
  wmma::store_matrix_sync(st + w * 256, c, 16, wmma::mem_row_major);
  __syncwarp();
  const int nt = blockIdx.y * T + w;
  for (int e = lane; e < 128; e += 32) {
    const int rr = e >> 3, cc = (e & 7) * 2;
    const half2 v = __floats2half2_rn(st[w * 256 + rr * 16 + cc], st[w * 256 + rr * 16 + cc + 1]);
    *reinterpret_cast<half2*>(o + (size_t)b * H * D + (size_t)rr * D + nt * 16 + cc) = v;
  }
}

template <class K>
void smem_launch(K kern, dim3 g, int threads, size_t bytes, cudaStream_t st) {
  TORCH_CHECK(bytes <= 96 * 1024, "smem variant needs ", bytes, " bytes of shared memory (max 96 KB)");
  if (bytes > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

void check_common(const torch::Tensor& t, const char* name, at::ScalarType dt, int64_t d0, int64_t d1, int64_t d2) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == dt, name, ": wrong device or dtype");
  TORCH_CHECK(t.dim() == 3 && t.size(0) == d0 && t.size(1) == d1 && t.size(2) == d2, name, ": shape ",
              t.sizes(), " expected [", d0, ",", d1, ",", d2, "]");
  TORCH_CHECK(t.is_contiguous(), name, ": must be contiguous");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 32 == 0, name, ": must be 32-byte aligned");
}

// cfg = 1000 * S + 10 * A + B. S 0 direct (A warps/CTA, B steps grouped);
// S 1 staged (A warps/CTA, B steps in flight); S 2 smem (A tiles/CTA, B warps);
// S 3 fragment-direct (A = 1, B steps in flight).
// order 1 (mutant) only at cfg 11; orders 2 / 3 = timing probes at cfg 1014
// (chain only / loads only; not exact, never in the test).
#define K2_CFGS(X)                                                                                \
  X(0, 1, 1) X(0, 1, 2) X(0, 1, 4) X(0, 1, 8) X(0, 2, 1) X(0, 2, 4) X(0, 4, 1) X(0, 4, 4) X(0, 8, 1) \
  X(0, 8, 4) X(1, 1, 1) X(1, 1, 2) X(1, 1, 4) X(1, 1, 8) X(1, 2, 2) X(1, 2, 4) X(1, 2, 8) X(1, 4, 4) \
  X(1, 4, 8) X(1, 8, 4) X(2, 1, 1) X(2, 1, 2) X(2, 1, 4) X(2, 2, 2) X(2, 2, 4) X(2, 2, 8) X(3, 1, 2) X(3, 1, 4) X(3, 1, 8)

template <class F>
void with_cfg(int64_t cfg, int64_t order, F&& f) {
  if (order == 2 || order == 3) {  // timing probes (NOT exact): staged 1014 chain-only / loads-only
    TORCH_CHECK(cfg == 1014, "probes exist only at cfg 1014");
    if (order == 2)
      f(std::integral_constant<int, 7>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
    else
      f(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
    return;
  }
  if (order == 1) {
    TORCH_CHECK(cfg == 11, "order 1 (mutant) exists only at cfg 11");
    f(std::integral_constant<int, 9>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    return;
  }
  TORCH_CHECK(order == 0, "order must be 0 or 1");
#define K2_CASE(S, WPC, DEP)                                                                         \
  if (cfg == 1000 * S + 10 * WPC + DEP) {                                                          \
    f(std::integral_constant<int, S>{}, std::integral_constant<int, WPC>{}, std::integral_constant<int, DEP>{}); \
    return;                                                                                        \
  }
  K2_CFGS(K2_CASE)
#undef K2_CASE
  TORCH_CHECK(false, "unknown cfg ", cfg);
}

}  // namespace

void k2_qk(torch::Tensor q, torch::Tensor keys, torch::Tensor scores, int64_t cfg, int64_t order) {
  const int64_t n = q.size(0), W = keys.size(1);
  TORCH_CHECK(n >= 1 && W >= 16 && W % 16 == 0, "qk: n >= 1 and W % 16 == 0 required, got W ", W);
  check_common(q, "q", at::kHalf, n, H, D);
  check_common(keys, "keys", at::kHalf, n, W, D);
  check_common(scores, "scores", at::kFloat, n, H, W);
  const at::cuda::CUDAGuard guard(q.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  auto qp = (const half*)q.data_ptr<at::Half>();
  auto kp = (const half*)keys.data_ptr<at::Half>();
  float* sp = scores.data_ptr<float>();
  const int Wi = (int)W;
  with_cfg(cfg, order, [&](auto S, auto WPC, auto DEP) {
    dim3 g(n, (W / 16 + WPC - 1) / WPC);
    if constexpr (S == 3) {
      qk_frag<DEP><<<dim3(n, W / 16), 32, 0, st>>>(qp, kp, sp, Wi);
    } else if constexpr (S == 7 || S == 8) {
      qk_staged<1, 4, S - 6><<<g, 32, 0, st>>>(qp, kp, sp, Wi);
    } else if constexpr (S == 9) {
      qk_direct<1, 1, 1><<<g, 32, 0, st>>>(qp, kp, sp, Wi);
    } else if constexpr (S == 2) {
      dim3 g2(n, (W / 16 + WPC - 1) / WPC);
      const size_t bytes = (size_t)(16 + 16 * WPC) * QLD * sizeof(half);
      smem_launch(qk_smem<WPC, DEP>, g2, DEP * 32, bytes, st);
      qk_smem<WPC, DEP><<<g2, DEP * 32, bytes, st>>>(qp, kp, sp, Wi);
    } else if constexpr (S == 1) {
      qk_staged<WPC, DEP><<<g, WPC * 32, 0, st>>>(qp, kp, sp, Wi);
    } else {
      qk_direct<WPC, DEP, 0><<<g, WPC * 32, 0, st>>>(qp, kp, sp, Wi);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void k2_pv(torch::Tensor p, torch::Tensor keys, torch::Tensor out, int64_t cfg, int64_t order) {
  const int64_t n = p.size(0), W = keys.size(1);
  TORCH_CHECK(n >= 1 && W >= 16 && W % 16 == 0, "pv: n >= 1 and W % 16 == 0 required, got W ", W);
  check_common(p, "p", at::kHalf, n, H, W);
  check_common(keys, "keys", at::kHalf, n, W, D);
  check_common(out, "out", at::kHalf, n, H, D);
  const at::cuda::CUDAGuard guard(p.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  auto pp = (const half*)p.data_ptr<at::Half>();
  auto kp = (const half*)keys.data_ptr<at::Half>();
  auto op = (half*)out.data_ptr<at::Half>();
  const int Wi = (int)W;
  with_cfg(cfg, order, [&](auto S, auto WPC, auto DEP) {
    dim3 g(n, D / 16 / WPC);
    if constexpr (S == 3) {
      pv_frag<DEP><<<dim3(n, D / 16), 32, 0, st>>>(pp, kp, op, Wi);
    } else if constexpr (S == 7 || S == 8) {
      pv_staged<1, 4, S - 6><<<g, 32, 0, st>>>(pp, kp, op, Wi);
    } else if constexpr (S == 9) {
      pv_direct<1, 1, 1><<<g, 32, 0, st>>>(pp, kp, op, Wi);
    } else if constexpr (S == 2) {
      constexpr int KLD = WPC == 1 ? 16 : 16 * WPC + 8;
      const size_t bytes = (size_t)16 * (W + 8) * sizeof(half) + (size_t)W * KLD * sizeof(half) + WPC * 256 * sizeof(float);
      smem_launch(pv_smem<WPC, DEP>, g, DEP * 32, bytes, st);
      pv_smem<WPC, DEP><<<g, DEP * 32, bytes, st>>>(pp, kp, op, Wi);
    } else if constexpr (S == 1) {
      pv_staged<WPC, DEP><<<g, WPC * 32, 0, st>>>(pp, kp, op, Wi);
    } else {
      pv_direct<WPC, DEP, 0><<<g, WPC * 32, 0, st>>>(pp, kp, op, Wi);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY(k2attn, m) {
  m.def("qk(Tensor q, Tensor keys, Tensor(a!) scores, int cfg, int order) -> ()");
  m.def("pv(Tensor p, Tensor keys, Tensor(a!) out, int cfg, int order) -> ()");
}

TORCH_LIBRARY_IMPL(k2attn, CUDA, m) {
  m.impl("qk", &k2_qk);
  m.impl("pv", &k2_pv);
}
