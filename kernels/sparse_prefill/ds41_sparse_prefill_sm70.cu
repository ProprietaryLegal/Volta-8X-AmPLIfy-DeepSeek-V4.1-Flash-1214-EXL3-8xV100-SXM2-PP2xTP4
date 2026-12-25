// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// From philbert440/deepseek-v4.1-v100, csrc/ds41_sparse_prefill_sm70.cu at 23cec6a9fc (Apache-2.0). Changed by PLI Labs in November 2026:
// the exact mode (kExact, mode 2: the softmax in two passes, each probability rounded once), its choice of exp and division, and a
// __syncwarp before the gather.
//
// DS-V4.1 fused sparse PREFILL attention for SM70 (V100), VLLM_DS41_ATTN_FUSED_PREFILL.
//
// Per query token t (one CTA per (t, 16-head group)): the 16 local heads attend over <= NW window rows (fp16 SWA
// cache records) + <= NC compressed rows (packed FP4 E2M1 x E4M3/16 records, 288 B, unpacked in-kernel with the
// qat math), row ids by index (-1 = invalid, -> +0.0 row, score -inf), plus the per-head attention sink in the
// denominator only. K = V = the 512-wide latent (MQA): every K/V block is loaded once and used by all 16 heads,
// which are the WMMA M dimension (16 rows).
//
//   s_j = scale * q . k_j (FP32)    m = max(-1e30, max_j s_j)    o = sum_j exp(s_j - m) k_j / (sum_j exp(s_j - m)
//                                                                                         + exp(sink - m))
//
// Tiling: 4 warps; warp w owns latent dims [128w, 128w + 128) for BOTH products, so it gathers (and unpacks) only
// its own 128-dim slice of each 32-key block into a warp-private smem slice (no CTA barrier around the gather):
//   QK : S_w[16 x 32] = Q[:, slice_w] . K[32, slice_w]^T     (Q fragments held in registers for the whole loop)
//   CTA: S = sum_w S_w (fixed order) -> online softmax in FP32 (running max floored at -1e30, as the reference)
//   PV : O[:, slice_w] (registers, 8 accumulator fragments) = alpha * O + P[16 x 32] . V[32, slice_w]
// P is fed to the tensor cores as fp16 hi + fp16 lo (P_SPLIT, default) so the product carries ~22 bits of P
// (the cuBLAS bmm path rounds P to fp16 once); the denominator sums the FP32 p. Two __syncthreads per block.
// A block whose 32 row ids are all -1 is skipped (CTA-uniform: every warp reads the same ids).
//
// kExact (mode 2, the production default of the kit): the PRODUCTION rounding of
// attention_ops._attend_fused instead of the online form above. Pass 0 runs QK over every block for the FP32
// softmax statistics only (running max m and sum l); between passes m = max(m, sink) and l is rescaled and gets
// the sink term; pass 1 recomputes QK (identical order -> identical scores), forms the normalised probability
// p = exp(s - m) / l in FP32 and rounds it to FP16 ONCE (the PV boundary of _sink_softmax), and accumulates
// P . V in FP32 with no rescaling; the output is rounded to FP16 once (torch.bmm fp16 out). exp / div follow
// Triton's lowering of tl.exp / '/' (ex2.approx of x * log2 e; div.full.f32), selectable by `flavor` for tests.
// What remains different from production is FP32 summation order only (QK k-order, l order).
//
// Resources (sm_70): 128 threads, 46,912 B static-size dynamic smem (< 48 KB, no opt-in), __launch_bounds__(128, 2)
// -> 2 CTAs / SM (8 warps). No workspace, no allocation: CUDA-graph safe.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cmath>
#include <cstdint>

namespace ds41_sparse_prefill {
using namespace nvcuda;

constexpr int kD = 512;                 // latent width (K = V)
constexpr int kHG = 16;                 // heads per CTA = WMMA M
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kDW = kD / kWarps;        // 128 latent dims per warp
constexpr int kBN = 32;                 // keys per block
constexpr int kPacked = kD / 2 + kD / 16;   // 288 B per packed record
constexpr int kKT = kDW / 16;           // QK k-steps per warp
constexpr int kNT = kDW / 16;           // PV n-tiles per warp
constexpr int kLdK = kDW + 8;           // half, per-warp K/V slice row
constexpr int kLdS = kBN + 4;           // float, partial scores
constexpr int kLdP = kBN + 8;           // half, probabilities
constexpr int kLdO = kDW + 4;           // float, output staging (aliases the warp's K slice)
constexpr float kRunningMaxFloor = -1e30f;

constexpr int kSliceBytes = kBN * kLdK * 2;
constexpr int kOffK = 0;
constexpr int kOffS = kOffK + kWarps * kSliceBytes;
constexpr int kOffP = kOffS + kWarps * kHG * kLdS * 4;
constexpr int kOffPlo = kOffP + kHG * kLdP * 2;
constexpr int kOffM = kOffPlo + kHG * kLdP * 2;
constexpr int kOffL = kOffM + kHG * 4;
constexpr int kOffA = kOffL + kHG * 4;
constexpr int kOffValid = kOffA + kHG * 4;
constexpr int kSmemBytes = kOffValid + kBN * 4;
static_assert(kOffS % 32 == 0 && kOffP % 32 == 0 && kOffPlo % 32 == 0 && kSliceBytes % 32 == 0,
              "WMMA pointers need 256-bit alignment");
static_assert(kHG * kLdO * 4 <= kSliceBytes, "output staging must fit in the warp's K slice");
static_assert(kHG * 16 * 4 <= kWarps * kHG * kLdS * 4, "row-id table must fit in the score area");
static_assert(kSmemBytes <= 48 * 1024, "keep under the default 48 KB so 2 CTAs fit per SM");

using FragA = wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>;
using FragBc = wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major>;
using FragBr = wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major>;
using FragC = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

// qat.e2m1_value: 4-bit code -> FP32 (exact), sign from bit 3 (keeps -0.0).
__device__ __forceinline__ float e2m1_value(uint32_t code) {
  const uint32_t m = code & 7u;
  const float v = m < 4u ? 0.5f * static_cast<float>(m) : (m == 7u ? 6.0f : static_cast<float>(m - 2u));
  return __uint_as_float(__float_as_uint(v) | ((code & 8u) << 28));
}

// qat.e4m3_value: E4M3FN byte (sign ignored) -> FP32 (exact); 0x7F -> NaN.
__device__ __forceinline__ float e4m3_value(uint32_t b) {
  const uint32_t e = (b >> 3) & 0xFu, m = b & 7u;
  const float v = e == 0u ? static_cast<float>(m) * 0.001953125f       // m * 2^-9
                          : __uint_as_float(((e + 120u) << 23) | (m << 20));
  return (b & 0x7Fu) == 0x7Fu ? __int_as_float(0x7fc00000) : v;
}

// Triton's f32 tl.exp: ex2.approx.f32(x * log2 e) (flavor bit 0), else IEEE-accurate expf.
__device__ __forceinline__ float exp_f(float x, int flavor) {
  if (flavor & 1) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x * 1.4426950408889634f));
    return y;
  }
  return expf(x);
}

// Triton's f32 '/': div.full.f32 (flavor bit 1), else IEEE round-to-nearest division.
__device__ __forceinline__ float div_f(float a, float b, int flavor) {
  if (flavor & 2) {
    float y;
    asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
  }
  return a / b;
}

__device__ __forceinline__ uint32_t pack_half2(float a, float b) {
  const half2 h = __halves2half2(__float2half_rn(a), __float2half_rn(b));
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <bool kPSplit, bool kExact>
__global__ void __launch_bounds__(kThreads, 2) ds41_sparse_prefill_kernel(
    const half* __restrict__ q, int64_t q_st, int64_t q_sh,
    const half* __restrict__ swa, const int64_t* __restrict__ widx, int64_t widx_st, int nw,
    const uint8_t* __restrict__ ckv, const int64_t* __restrict__ cidx, int64_t cidx_st, int nc,
    const float* __restrict__ sink, float scale,
    half* __restrict__ out, int64_t o_st, int64_t o_sh, int flavor) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int t = blockIdx.x;
  const int h0 = blockIdx.y * kHG;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  half* sK = reinterpret_cast<half*>(smem + kOffK + warp * kSliceBytes);
  float* sS = reinterpret_cast<float*>(smem + kOffS);
  half* sP = reinterpret_cast<half*>(smem + kOffP);
  half* sPlo = reinterpret_cast<half*>(smem + kOffPlo);
  float* sM = reinterpret_cast<float*>(smem + kOffM);
  float* sL = reinterpret_cast<float*>(smem + kOffL);
  float* sA = reinterpret_cast<float*>(smem + kOffA);
  int* sValid = reinterpret_cast<int*>(smem + kOffValid);
  const unsigned full = 0xffffffffu;

  // Row index of every accumulator element: load a [16 x 16] table of row ids through the same fragment type
  // (element <-> (row, col) mapping is identical for identical fragment types; no layout assumption).
  for (int i = tid; i < kHG * 16; i += kThreads) sS[i] = static_cast<float>(i / 16);
  if (tid < kHG) {
    sM[tid] = kRunningMaxFloor;
    sL[tid] = 0.0f;
  }
  __syncthreads();
  FragC rowf;
  wmma::load_matrix_sync(rowf, sS, 16, wmma::mem_row_major);

  FragA qa[kKT];
  const half* qb = q + static_cast<int64_t>(t) * q_st + static_cast<int64_t>(h0) * q_sh + warp * kDW;
#pragma unroll
  for (int kk = 0; kk < kKT; ++kk) wmma::load_matrix_sync(qa[kk], qb + kk * 16, static_cast<unsigned>(q_sh));
  FragC o[kNT];
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt) wmma::fill_fragment(o[nt], 0.0f);
  __syncthreads();                                   // every warp has its row table before sS is reused

  const int nbw = (nw + kBN - 1) / kBN, nbc = (nc + kBN - 1) / kBN;
  const int64_t* wrow = widx + static_cast<int64_t>(t) * widx_st;
  const int64_t* crow = cidx + static_cast<int64_t>(t) * cidx_st;
  const int nb = nbw + nbc;
  auto row_of = [&](int b) -> long long {                        // lane j: row id of key j of block b
    if (b >= nb) return -1;
    const bool pk = b >= nbw;
    const int k = (pk ? b - nbw : b) * kBN + lane;
    if (k >= (pk ? nc : nw)) return -1;
    return pk ? crow[k] : wrow[k];
  };
  for (int pass = kExact ? 0 : 1; pass < 2; ++pass) {
  const bool stats = kExact && pass == 0;   // kExact pass 0: softmax statistics only
  long long row_next = row_of(0);
  for (int b = 0; b < nb; ++b) {
    const bool packed = b >= nbw;
    const long long row = row_next;
    row_next = row_of(b + 1);                                    // prefetch: consumed one block later
    if (__ballot_sync(full, row >= 0) == 0u) continue;          // uniform across the CTA
    // Order this warp's previous wmma reads of sK (PV / QK) before the gather overwrites it
    // (racecheck: intra-warp WAR at the gather store in upstream; shfl/ballot give no memory ordering).
    __syncwarp();
    if (warp == 0) sValid[lane] = row >= 0 ? 1 : 0;

    // ---- gather this warp's 128-dim slice of the 32 rows (invalid rows -> +0.0) ----
    if (!packed) {
      const int sub = lane & 15, rsel = lane >> 4;               // 16 lanes x 16 B per row, 2 rows per pass
#pragma unroll
      for (int p0 = 0; p0 < 16; p0 += 4) {
        uint4 v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const long long r = __shfl_sync(full, row, (p0 + u) * 2 + rsel);
          v[u] = make_uint4(0u, 0u, 0u, 0u);
          if (r >= 0) v[u] = __ldg(reinterpret_cast<const uint4*>(swa + r * kD + warp * kDW + sub * 8));
        }
#pragma unroll
        for (int u = 0; u < 4; ++u)
          *reinterpret_cast<uint4*>(sK + ((p0 + u) * 2 + rsel) * kLdK + sub * 8) = v[u];
      }
    } else {
      const int bb = lane & 7, jq = lane >> 3;                   // (key, 16-dim scale block): 8 lanes per row
      uint2 nib[8];
      uint32_t sb[8];
      bool ok[8];
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const long long r = __shfl_sync(full, row, p * 4 + jq);
        ok[p] = r >= 0;
        nib[p] = make_uint2(0u, 0u);
        sb[p] = 0u;
        if (ok[p]) {
          const uint8_t* base = ckv + r * kPacked;
          nib[p] = __ldg(reinterpret_cast<const uint2*>(base + warp * (kDW / 2) + bb * 8));
          sb[p] = __ldg(base + kD / 2 + warp * (kDW / 16) + bb);
        }
      }
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const float sc = e4m3_value(sb[p]);
        uint32_t h[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint32_t byte = ((i < 4 ? nib[p].x : nib[p].y) >> (8 * (i & 3))) & 0xFFu;
          // byte i of the block holds dims 2i (low nibble) and 2i + 1 (high), as qat._unpack_ckv_kernel
          h[i] = ok[p] ? pack_half2(e2m1_value(byte & 0xFu) * sc, e2m1_value(byte >> 4) * sc) : 0u;
        }
        uint4* dst = reinterpret_cast<uint4*>(sK + (p * 4 + jq) * kLdK + bb * 16);
        dst[0] = make_uint4(h[0], h[1], h[2], h[3]);
        dst[1] = make_uint4(h[4], h[5], h[6], h[7]);
      }
    }
    __syncwarp();

    // ---- partial scores over this warp's dims ----
#pragma unroll
    for (int nt = 0; nt < kBN / 16; ++nt) {
      FragC s;
      wmma::fill_fragment(s, 0.0f);
#pragma unroll
      for (int kk = 0; kk < kKT; ++kk) {
        FragBc kf;
        wmma::load_matrix_sync(kf, sK + nt * 16 * kLdK + kk * 16, kLdK);
        wmma::mma_sync(s, qa[kk], kf, s);
      }
      wmma::store_matrix_sync(sS + warp * kHG * kLdS + nt * 16, s, kLdS, wmma::mem_row_major);
    }
    __syncthreads();

    // ---- softmax: 8 threads per head row, 4 keys each ----
    {
      const int r = tid >> 3, c0 = (tid & 7) * 4;
      float sv[4];
      float mx = -INFINITY;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c = c0 + u;
        float a = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) a += sS[w * kHG * kLdS + r * kLdS + c];
        sv[u] = sValid[c] ? a * scale : -INFINITY;
        mx = fmaxf(mx, sv[u]);
      }
      if (kExact && !stats) {
        // Production: p = exp(s - m) / (sum + exp(sink - m)) in FP32, rounded to FP16 once; no rescaling.
        const float m = sM[r], l = sL[r];
#pragma unroll
        for (int u = 0; u < 4; ++u)
          sP[r * kLdP + c0 + u] = __float2half_rn(div_f(exp_f(sv[u] - m, flavor), l, flavor));
      } else {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(full, mx, off));
        const float m_old = sM[r];
        const float m_new = fmaxf(m_old, mx);                     // finite: m_old >= -1e30
        float sum = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const float p = kExact ? exp_f(sv[u] - m_new, flavor) : expf(sv[u] - m_new);  // exp(-inf) = 0
          sum += p;
          if (!stats) {
            const half ph = __float2half_rn(p);
            sP[r * kLdP + c0 + u] = ph;
            if (kPSplit) sPlo[r * kLdP + c0 + u] = __float2half_rn(p - __half2float(ph));
          }
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(full, sum, off);
        __syncwarp();
        if ((tid & 7) == 0) {
          const float alpha = kExact ? exp_f(m_old - m_new, flavor) : expf(m_old - m_new);
          sL[r] = sL[r] * alpha + sum;
          sM[r] = m_new;
          sA[r] = alpha;
        }
      }
    }
    __syncthreads();
    if (stats) continue;                     // pass 0 stops here: no P, no PV

    // ---- O = alpha * O + P V over this warp's dims ----
    if (!kExact) {
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
        for (int i = 0; i < o[nt].num_elements; ++i) o[nt].x[i] *= sA[static_cast<int>(rowf.x[i])];
    }
#pragma unroll
    for (int kk = 0; kk < kBN / 16; ++kk) {
      FragA pa, pl;
      wmma::load_matrix_sync(pa, sP + kk * 16, kLdP);
      if (kPSplit && !kExact) wmma::load_matrix_sync(pl, sPlo + kk * 16, kLdP);
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt) {
        FragBr vf;
        wmma::load_matrix_sync(vf, sK + kk * 16 * kLdK + nt * 16, kLdK);
        wmma::mma_sync(o[nt], pa, vf, o[nt]);
        if (kPSplit && !kExact) wmma::mma_sync(o[nt], pl, vf, o[nt]);
      }
    }
  }
  if (stats) {
    // Between passes: m = max(running max, sink) (production's max includes the sink), l rescaled + sink term.
    if (tid < kHG) {
      const float z = sink[h0 + tid];
      const float m = fmaxf(sM[tid], z);
      sL[tid] = sL[tid] * exp_f(sM[tid] - m, flavor) + exp_f(z - m, flavor);
      sM[tid] = m;
    }
    __syncthreads();
  }
  }  // pass

  // ---- epilogue: denominator with the sink, normalise, fp16 out ----
  if (!kExact && tid < kHG) sL[tid] = sL[tid] + expf(sink[h0 + tid] - sM[tid]);
  __syncthreads();
  float* stage = reinterpret_cast<float*>(sK);
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt) {
#pragma unroll
    if (!kExact)
      for (int i = 0; i < o[nt].num_elements; ++i) o[nt].x[i] = o[nt].x[i] / sL[static_cast<int>(rowf.x[i])];
    wmma::store_matrix_sync(stage + nt * 16, o[nt], kLdO, wmma::mem_row_major);
  }
  __syncwarp();
  half* ob = out + static_cast<int64_t>(t) * o_st + static_cast<int64_t>(h0) * o_sh + warp * kDW;
#pragma unroll
  for (int it = 0; it < kHG * kDW / 8 / 32; ++it) {
    const int g = it * 32 + lane, r = g / (kDW / 8), c8 = (g % (kDW / 8)) * 8;
    const float* s = stage + r * kLdO + c8;
    *reinterpret_cast<uint4*>(ob + r * o_sh + c8) =
        make_uint4(pack_half2(s[0], s[1]), pack_half2(s[2], s[3]), pack_half2(s[4], s[5]), pack_half2(s[6], s[7]));
  }
}

// ======================================================================================================
// mode 3 (kBitwise): production's attention_ops._attend_fused bit for bit, without the gathered
// [64, 640, 512] key tile. Measured on a V100 with the real V41PackedKV geometry: production's cuBLAS
// QK (torch.bmm, FP32 out) and PV (torch.bmm, FP16 out) equal ONE sequential HMMA chain (wmma 16x16x16, k ascending,
// accumulator starting at 0, round-to-nearest FP16 at the end for PV) on 100.000% of elements; any split of the
// k range into partial sums (what modes 0..2 do for QK: 4 warps x 128 dims, partials added in FP32) matches
// only 6-23%. Mode 3 is three launches per token slice:
//   K1 qk3: gather + QK. Warp w owns dims [128w, 128w + 128) (as modes 0..2) and the warps form a pipeline:
//           at step i warp w runs its 8 k-steps of key block b = i - w on the FP32 accumulator warp w - 1 handed
//           over through shared memory (store/load of the same fragment type: exact), so every score is ONE chain
//           over k = 0..511 in production's order. Warp 3 writes the raw FP32 scores [T, H, W].
//   K2      production's own Triton _sink_softmax (called from Python with production's arguments): P identical.
//   K3 pv3: gather + P.V, warp w owns output dims [128w, 128w + 128) (independent chains), keys ascending in
//           16-key tiles over ALL W slots (dead slots are +0.0 rows with P = 0, as production's gather writes zeros).
// Window and compressed slots keep production's column order: [window nw][compressed nc].
constexpr int kBN3 = 16;                                   // keys per block (one WMMA n-tile)
constexpr int kSlice3 = kBN3 * kLdK * 2;                   // 4,352 B per warp slice
constexpr int kOffH3 = kWarps * kSlice3;                   // handoff accumulators: 3 boundaries x 2 buffers
constexpr int kSmem3QK = kOffH3 + (kWarps - 1) * 2 * 16 * 16 * 4;
constexpr int kSmem3PV = kWarps * kSlice3;                 // epilogue stages 16 x 16 tiles in the warp's slice
static_assert(kSlice3 % 32 == 0 && kOffH3 % 32 == 0, "WMMA pointers need 256-bit alignment");

// Gather this warp's 128-dim slice of the 16 rows of a block; lane j < 16 holds row id j (-1 -> +0.0 row).
__device__ __forceinline__ void gather16(half* sK, long long row, bool packed, int warp, int lane,
                                         const half* __restrict__ swa, const uint8_t* __restrict__ ckv) {
  const unsigned full = 0xffffffffu;
  if (!packed) {
    const int sub = lane & 15, rsel = lane >> 4;               // 16 lanes x 16 B per row, 2 rows per pass
    uint4 v[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const long long r = __shfl_sync(full, row, p * 2 + rsel);
      v[p] = make_uint4(0u, 0u, 0u, 0u);
      if (r >= 0) v[p] = __ldg(reinterpret_cast<const uint4*>(swa + r * kD + warp * kDW + sub * 8));
    }
#pragma unroll
    for (int p = 0; p < 8; ++p) *reinterpret_cast<uint4*>(sK + (p * 2 + rsel) * kLdK + sub * 8) = v[p];
  } else {
    const int bb = lane & 7, jq = lane >> 3;                   // (key, 16-dim scale block): 8 lanes per row
    uint2 nib[4];
    uint32_t sb[4];
    bool ok[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const long long r = __shfl_sync(full, row, p * 4 + jq);
      ok[p] = r >= 0;
      nib[p] = make_uint2(0u, 0u);
      sb[p] = 0u;
      if (ok[p]) {
        const uint8_t* base = ckv + r * kPacked;
        nib[p] = __ldg(reinterpret_cast<const uint2*>(base + warp * (kDW / 2) + bb * 8));
        sb[p] = __ldg(base + kD / 2 + warp * (kDW / 16) + bb);
      }
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float sc = e4m3_value(sb[p]);
      uint32_t h[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t byte = ((i < 4 ? nib[p].x : nib[p].y) >> (8 * (i & 3))) & 0xFFu;
        h[i] = ok[p] ? pack_half2(e2m1_value(byte & 0xFu) * sc, e2m1_value(byte >> 4) * sc) : 0u;
      }
      uint4* dst = reinterpret_cast<uint4*>(sK + (p * 4 + jq) * kLdK + bb * 16);
      dst[0] = make_uint4(h[0], h[1], h[2], h[3]);
      dst[1] = make_uint4(h[4], h[5], h[6], h[7]);
    }
  }
}

// Row id of key slot `key` of token t: [window nw][compressed nc]; lanes >= 16 return -1.
__device__ __forceinline__ long long row3(int b, int lane, const int64_t* wrow, int nw, const int64_t* crow) {
  if (lane >= kBN3) return -1;
  const int key = b * kBN3 + lane;
  return key < nw ? wrow[key] : crow[key - nw];
}

__global__ void __launch_bounds__(kThreads, 4) qk3_kernel(
    const half* __restrict__ q, int64_t q_st, int64_t q_sh,
    const half* __restrict__ swa, const int64_t* __restrict__ widx, int64_t widx_st, int nw,
    const uint8_t* __restrict__ ckv, const int64_t* __restrict__ cidx, int64_t cidx_st, int nc,
    float* __restrict__ scores, int64_t s_st, int heads) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int t = blockIdx.x, h0 = blockIdx.y * kHG;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  half* sK = reinterpret_cast<half*>(smem + warp * kSlice3);
  float* hand = reinterpret_cast<float*>(smem + kOffH3);
  const int W = nw + nc, nb = W / kBN3;
  FragA qa[kKT];
  const half* qb = q + static_cast<int64_t>(t) * q_st + static_cast<int64_t>(h0) * q_sh + warp * kDW;
#pragma unroll
  for (int kk = 0; kk < kKT; ++kk) wmma::load_matrix_sync(qa[kk], qb + kk * 16, static_cast<unsigned>(q_sh));
  const int64_t* wrow = widx + static_cast<int64_t>(t) * widx_st;
  const int64_t* crow = cidx + static_cast<int64_t>(t) * cidx_st;
  float* srow = scores + static_cast<int64_t>(t) * s_st + static_cast<int64_t>(h0) * W;
  for (int i = 0; i < nb + kWarps - 1; ++i) {
    const int b = i - warp;
    if (b >= 0 && b < nb) {
      gather16(sK, row3(b, lane, wrow, nw, crow), b * kBN3 >= nw, warp, lane, swa, ckv);
      __syncwarp();
      FragC acc;
      if (warp == 0) wmma::fill_fragment(acc, 0.0f);
      else wmma::load_matrix_sync(acc, hand + ((warp - 1) * 2 + (b & 1)) * 256, 16, wmma::mem_row_major);
#pragma unroll
      for (int kk = 0; kk < kKT; ++kk) {
        FragBc kf;
        wmma::load_matrix_sync(kf, sK + kk * 16, kLdK);
        wmma::mma_sync(acc, qa[kk], kf, acc);
      }
      if (warp < kWarps - 1)
        wmma::store_matrix_sync(hand + (warp * 2 + (b & 1)) * 256, acc, 16, wmma::mem_row_major);
      else
        wmma::store_matrix_sync(srow + b * kBN3, acc, static_cast<unsigned>(W), wmma::mem_row_major);
      __syncwarp();                          // this warp's sK reads before its next gather overwrites the slice
    }
    __syncthreads();                         // handoff i -> i + 1
  }
}

__global__ void __launch_bounds__(kThreads, 4) pv3_kernel(
    const half* __restrict__ probs, int64_t p_st,
    const half* __restrict__ swa, const int64_t* __restrict__ widx, int64_t widx_st, int nw,
    const uint8_t* __restrict__ ckv, const int64_t* __restrict__ cidx, int64_t cidx_st, int nc,
    half* __restrict__ out, int64_t o_st, int64_t o_sh) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int t = blockIdx.x, h0 = blockIdx.y * kHG;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  half* sK = reinterpret_cast<half*>(smem + warp * kSlice3);
  const int W = nw + nc, nb = W / kBN3;
  const int64_t* wrow = widx + static_cast<int64_t>(t) * widx_st;
  const int64_t* crow = cidx + static_cast<int64_t>(t) * cidx_st;
  const half* prow = probs + static_cast<int64_t>(t) * p_st + static_cast<int64_t>(h0) * W;
  FragC o[kNT];
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt) wmma::fill_fragment(o[nt], 0.0f);
  for (int b = 0; b < nb; ++b) {
    gather16(sK, row3(b, lane, wrow, nw, crow), b * kBN3 >= nw, warp, lane, swa, ckv);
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
  // Epilogue: FP32 -> FP16 round-to-nearest (torch.bmm FP16 out), one 16 x 16 tile at a time through the warp's
  // own slice (1 KB of its 4,352 B; warp-private, so no CTA barrier).
  float* stage = reinterpret_cast<float*>(sK);
  half* ob = out + static_cast<int64_t>(t) * o_st + static_cast<int64_t>(h0) * o_sh + warp * kDW;
  const int r = lane >> 1, c8 = (lane & 1) * 8;
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt) {
    wmma::store_matrix_sync(stage, o[nt], 16, wmma::mem_row_major);
    __syncwarp();
    const float* s = stage + r * 16 + c8;
    *reinterpret_cast<uint4*>(ob + r * o_sh + nt * 16 + c8) =
        make_uint4(pack_half2(s[0], s[1]), pack_half2(s[2], s[3]), pack_half2(s[4], s[5]), pack_half2(s[6], s[7]));
    __syncwarp();
  }
}

template <bool kPSplit, bool kExact>
void launch(const at::Tensor& q, const at::Tensor& swa, const at::Tensor& widx, const at::Tensor& ckv,
            const at::Tensor& cidx, const at::Tensor& sink, double scale, at::Tensor& out, int flavor,
            cudaStream_t stream) {
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(ds41_sparse_prefill_kernel<kPSplit, kExact>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
    configured = true;
  }
  const int64_t T = q.size(0), H = q.size(1);
  const int nc = ckv.defined() && ckv.numel() ? static_cast<int>(cidx.size(1)) : 0;
  const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(H / kHG));
  ds41_sparse_prefill_kernel<kPSplit, kExact><<<grid, kThreads, kSmemBytes, stream>>>(
      reinterpret_cast<const half*>(q.data_ptr()), q.stride(0), q.stride(1),
      reinterpret_cast<const half*>(swa.data_ptr()), widx.data_ptr<int64_t>(), widx.stride(0),
      static_cast<int>(widx.size(1)),
      nc ? ckv.data_ptr<uint8_t>() : nullptr, nc ? cidx.data_ptr<int64_t>() : nullptr, nc ? cidx.stride(0) : 0, nc,
      sink.data_ptr<float>(), static_cast<float>(scale),
      reinterpret_cast<half*>(out.data_ptr()), out.stride(0), out.stride(1), flavor);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static bool aligned(const at::Tensor& x, int bytes) {
  return reinterpret_cast<uintptr_t>(x.data_ptr()) % bytes == 0;
}

// q [T, H, 512] fp16; swa [N, 512] fp16 + widx [T, NW] int64; ckv [M, 288] uint8 + cidx [T, NC] int64 (or empty
// tensors for a window-only layer); sink [>= H] fp32; out [T, H, 512] fp16 (may be a row slice of a larger buffer).
void fwd(const at::Tensor& q, const at::Tensor& swa, const at::Tensor& widx, const at::Tensor& ckv,
         const at::Tensor& cidx, const at::Tensor& sink, double scale, at::Tensor& out, int64_t mode,
         int64_t flavor) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 3 && q.size(2) == kD,
              "q must be CUDA fp16 [T, H, 512]");
  TORCH_CHECK(q.size(1) % kHG == 0, "local heads must be a multiple of 16, got ", q.size(1));
  TORCH_CHECK(q.stride(2) == 1 && q.stride(1) % 16 == 0 && q.stride(0) % 16 == 0 && aligned(q, 32),
              "q rows must be contiguous, 32-byte aligned, strides multiples of 16 elements");
  TORCH_CHECK(swa.is_cuda() && swa.scalar_type() == at::kHalf && swa.dim() == 2 && swa.size(1) == kD &&
                  swa.is_contiguous() && aligned(swa, 16),
              "window rows must be contiguous fp16 [N, 512]");
  const int64_t T = q.size(0);
  TORCH_CHECK(widx.is_cuda() && widx.scalar_type() == at::kLong && widx.dim() == 2 && widx.size(0) == T &&
                  widx.stride(1) == 1,
              "window ids must be int64 [T, NW] with unit inner stride");
  if (ckv.defined() && ckv.numel()) {
    TORCH_CHECK(ckv.is_cuda() && ckv.scalar_type() == at::kByte && ckv.dim() == 2 && ckv.size(1) == kPacked &&
                    ckv.is_contiguous() && aligned(ckv, 8),
                "compressed rows must be contiguous packed uint8 [M, 288]");
    TORCH_CHECK(cidx.is_cuda() && cidx.scalar_type() == at::kLong && cidx.dim() == 2 && cidx.size(0) == T &&
                    cidx.stride(1) == 1,
                "compressed ids must be int64 [T, NC] with unit inner stride");
  }
  TORCH_CHECK(sink.is_cuda() && sink.scalar_type() == at::kFloat && sink.is_contiguous() &&
                  sink.numel() >= q.size(1),
              "sink must be contiguous fp32 [>= H]");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kHalf && out.sizes() == q.sizes() && out.stride(2) == 1 &&
                  out.stride(1) % 8 == 0 && out.stride(0) % 8 == 0 && aligned(out, 16),
              "out must be fp16 shaped like q, 16-byte aligned rows");
  if (T == 0) return;
  const at::cuda::OptionalCUDAGuard guard(q.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  // mode 0: online softmax, P fp16 hi + lo (upstream default); 1: online, P fp16; 2: production rounding (kExact).
  TORCH_CHECK(mode >= 0 && mode <= 2 && flavor >= 0 && flavor <= 3, "mode must be 0..2 and flavor 0..3");
  const int fl = static_cast<int>(flavor);
  if (mode == 0)
    launch<true, false>(q, swa, widx, ckv, cidx, sink, scale, out, fl, stream);
  else if (mode == 1)
    launch<false, false>(q, swa, widx, ckv, cidx, sink, scale, out, fl, stream);
  else
    launch<false, true>(q, swa, widx, ckv, cidx, sink, scale, out, fl, stream);
}


// Mode 3 host entry points. q [T, H, 512] fp16; scores [T, H, W] fp32 contiguous, W = NW + NC;
// probs [T, H, W] fp16 contiguous (production _sink_softmax output); out [T, H, 512] fp16 (row slice allowed).
static void check_rows(const at::Tensor& swa, const at::Tensor& widx, const at::Tensor& ckv, const at::Tensor& cidx,
                       int64_t T) {
  TORCH_CHECK(swa.is_cuda() && swa.scalar_type() == at::kHalf && swa.dim() == 2 && swa.size(1) == kD &&
                  swa.is_contiguous() && aligned(swa, 16),
              "window rows must be contiguous fp16 [N, 512]");
  TORCH_CHECK(widx.is_cuda() && widx.scalar_type() == at::kLong && widx.dim() == 2 && widx.size(0) == T &&
                  widx.stride(1) == 1 && widx.size(1) % kBN3 == 0,
              "window ids must be int64 [T, NW], unit inner stride, NW a multiple of 16");
  TORCH_CHECK(cidx.is_cuda() && cidx.scalar_type() == at::kLong && cidx.dim() == 2 && cidx.size(0) == T &&
                  (cidx.size(1) == 0 || cidx.stride(1) == 1) && cidx.size(1) % kBN3 == 0,
              "compressed ids must be int64 [T, NC], unit inner stride, NC a multiple of 16");
  if (cidx.size(1))
    TORCH_CHECK(ckv.is_cuda() && ckv.scalar_type() == at::kByte && ckv.dim() == 2 && ckv.size(1) == kPacked &&
                    ckv.is_contiguous() && aligned(ckv, 8),
                "compressed rows must be contiguous packed uint8 [M, 288]");
}

void fwd_qk(const at::Tensor& q, const at::Tensor& swa, const at::Tensor& widx, const at::Tensor& ckv,
            const at::Tensor& cidx, at::Tensor& scores) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 3 && q.size(2) == kD &&
                  q.size(1) % kHG == 0 && q.stride(2) == 1 && q.stride(1) % 16 == 0 && q.stride(0) % 16 == 0 &&
                  aligned(q, 32),
              "q must be CUDA fp16 [T, H, 512], H % 16 == 0, 32-byte aligned rows");
  const int64_t T = q.size(0), H = q.size(1);
  check_rows(swa, widx, ckv, cidx, T);
  const int nw = static_cast<int>(widx.size(1)), nc = static_cast<int>(cidx.size(1));
  TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == at::kFloat && scores.is_contiguous() &&
                  scores.dim() == 3 && scores.size(0) == T && scores.size(1) == H && scores.size(2) == nw + nc &&
                  aligned(scores, 32),
              "scores must be contiguous fp32 [T, H, NW + NC]");
  if (T == 0) return;
  const at::cuda::OptionalCUDAGuard guard(q.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  qk3_kernel<<<dim3(static_cast<unsigned>(T), static_cast<unsigned>(H / kHG)), kThreads, kSmem3QK, stream>>>(
      reinterpret_cast<const half*>(q.data_ptr()), q.stride(0), q.stride(1),
      reinterpret_cast<const half*>(swa.data_ptr()), widx.data_ptr<int64_t>(), widx.stride(0), nw,
      nc ? ckv.data_ptr<uint8_t>() : nullptr, nc ? cidx.data_ptr<int64_t>() : nullptr, nc ? cidx.stride(0) : 0, nc,
      scores.data_ptr<float>(), H * (nw + nc), static_cast<int>(H));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fwd_pv(const at::Tensor& probs, const at::Tensor& swa, const at::Tensor& widx, const at::Tensor& ckv,
            const at::Tensor& cidx, at::Tensor& out) {
  const int64_t T = probs.size(0), H = probs.size(1);
  check_rows(swa, widx, ckv, cidx, T);
  const int nw = static_cast<int>(widx.size(1)), nc = static_cast<int>(cidx.size(1));
  TORCH_CHECK(probs.is_cuda() && probs.scalar_type() == at::kHalf && probs.is_contiguous() && probs.dim() == 3 &&
                  H % kHG == 0 && probs.size(2) == nw + nc && aligned(probs, 32),
              "probs must be contiguous fp16 [T, H, NW + NC], H % 16 == 0");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kHalf && out.dim() == 3 && out.size(0) == T &&
                  out.size(1) == H && out.size(2) == kD && out.stride(2) == 1 && out.stride(1) % 8 == 0 &&
                  out.stride(0) % 8 == 0 && aligned(out, 16),
              "out must be fp16 [T, H, 512], 16-byte aligned rows");
  if (T == 0) return;
  const at::cuda::OptionalCUDAGuard guard(probs.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  pv3_kernel<<<dim3(static_cast<unsigned>(T), static_cast<unsigned>(H / kHG)), kThreads, kSmem3PV, stream>>>(
      reinterpret_cast<const half*>(probs.data_ptr()), H * (nw + nc),
      reinterpret_cast<const half*>(swa.data_ptr()), widx.data_ptr<int64_t>(), widx.stride(0), nw,
      nc ? ckv.data_ptr<uint8_t>() : nullptr, nc ? cidx.data_ptr<int64_t>() : nullptr, nc ? cidx.stride(0) : 0, nc,
      reinterpret_cast<half*>(out.data_ptr()), out.stride(0), out.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace ds41_sparse_prefill

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fwd", &ds41_sparse_prefill::fwd, "DS-V4.1 fused sparse prefill attention (SM70 WMMA, FP32 online softmax)");
  m.attr("latent_dim") = ds41_sparse_prefill::kD;
  m.attr("heads_per_cta") = ds41_sparse_prefill::kHG;
  m.attr("keys_per_block") = ds41_sparse_prefill::kBN;
  m.attr("smem_bytes") = ds41_sparse_prefill::kSmemBytes;
  m.def("fwd_qk", &ds41_sparse_prefill::fwd_qk, "mode 3 K1: gather + production-order QK -> FP32 scores");
  m.def("fwd_pv", &ds41_sparse_prefill::fwd_pv, "mode 3 K3: gather + production-order P.V -> FP16 out");
  m.attr("version") = 3;  // + fwd_qk / fwd_pv (mode 3 bitwise); fwd(..., mode, flavor) unchanged
}
