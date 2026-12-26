// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Adapted from the grouped SM70 MoE and QPN code in vLLM, derived from
// dnv2003/v100-skinny (MIT) with the grouped MoE kernel and the MXFP4 scale
// mode added by its contributors. See LICENSE.v100-skinny here
// for the retained MIT notice.
//
// Weights are prepacked once at load into the fragment order of the card's
// tensor-core MMA ([tile N/32][group K/16][lane 32] x 8B codes plus 32 scale
// bytes per tile and scale group): mma.m8n8k4 on SM70, mma.m16n8k8 from SM75
// on (mma_fragments_sm70.cuh). The permutation lives in
// vllm/model_executor/layers/fused_moe/experts/skinny_sm70_moe.py.
#include "fp4.cuh"
#include "w2.h"

namespace {
// A 128-thread block produces 128 columns. Shrink a short tile to one
// or two 8-row panels, also three for K80. Only RB warps stage input, but all
// four compute columns and all reach every barrier.
template <int RB>
__device__ __forceinline__ void panel80(
    const uint2* __restrict__ code, const uint8_t* __restrict__ scale,
    const float* __restrict__ gs, const half* __restrict__ x,
    half* __restrict__ y, const int* __restrict__ perm,
    const int* __restrict__ ids, int grp, int beg, int rows, int column,
    uint4 (&smem)[2][32][11]) {
  constexpr int K = 576, N = 5120, G = K / 16;
  int tid = threadIdx.x, l = tid & 31, w = tid >> 5;
  int e = ids[grp], nt = column * 4 + w;
  const uint2* cb = code + (e * (N / 32) + nt) * G * 32 + l;
  const uint8_t* sb = scale + (e * (N / 32) + nt) * (G / 2) * 32 + l;
  half2 gm = __float2half2_rn(gs[e] * 16384.f);
  int r = (l & 3) + (l >> 4) * 4;

  // Four lanes load each row as uint4 slices. All four warps share
  // the same activation tile, double buffered with one pad per row.
  // A final short tile repeats its last valid load and masks the store.
  int slot = perm[beg + min(tid >> 2, rows - 1)];
  const uint4* xp =
      reinterpret_cast<const uint4*>(x) + slot * (K / 8) + (tid & 3);
  {
    uint2 q[5];
    uint8_t sc[3];
    uint4 a0[3]{};
    auto load = [&](int i) {
#pragma unroll
      for (int j = 0; j < 5; j++) q[j] = __ldg(cb + (5 * i + j) * 32);
#pragma unroll
      for (int j = 0; j < 3; j++) {
        sc[j] = __ldg(sb + (5 * i / 2 + j) * 32);
        if (w < RB && (j < 2 || (tid & 3) < 2))
          a0[j] = xp[10 * i + 4 * j];
      }
    };
    load(0);
    float sum[RB][8] = {};
    auto add = [&](float (&c)[RB][8]) {
#pragma unroll
      for (int m = 0; m < RB; m++) {
#pragma unroll
        for (int j = 0; j < 8; j++) sum[m][j] += c[m][j];
      }
    };
    // Seven groups of 80 followed by the last 16. Each tile owns one
    // partial in the original sum. Odd tiles begin at the second half of
    // the first scale. Reuse that scale from the preceding 32-wide group.
#pragma unroll 1
    for (int i = 0; i < 7; i++) {
      const int buf = i & 1;
#pragma unroll
      for (int j = 0; j < 3; j++)
        if (w < RB && (j < 2 || (tid & 3) < 2))
          smem[buf][tid >> 2][(tid & 3) + j * 4] = a0[j];
      __syncthreads();
      uint2 v[5];
#pragma unroll
      for (int j = 0; j < 5; j++) v[j] = q[j];
      const half2 a = __hmul2(e8m0_to_half2(sc[0]), gm);
      const half2 b = __hmul2(e8m0_to_half2(sc[1]), gm);
      const half2 d = __hmul2(e8m0_to_half2(sc[2]), gm);
      const half2 scales[5] = {a, buf ? b : a, b, buf ? d : b, d};
      if (i < 6) load(i + 1);
      float c[RB][8] = {};
#pragma unroll
      for (int j = 0; j < 5; j++) {
#pragma unroll
        for (int m = 0; m < RB; m++) {
          auto p = smem[buf][8 * m + r];
          dot16byte(c[m], p[2 * j], p[2 * j + 1], v[j], scales[j]);
        }
      }
      add(c);
    }
    const uint2 last = __ldg(cb + 35 * 32);
    const half2 last_s = __hmul2(e8m0_to_half2(__ldg(sb + 17 * 32)), gm);
    if (w < RB && (tid & 3) < 2)
      smem[1][tid >> 2][tid & 3] = xp[70];
    __syncthreads();
    float tail[RB][8] = {};
#pragma unroll
    for (int m = 0; m < RB; m++) {
      auto p = smem[1][8 * m + r];
      dot16byte(tail[m], p[0], p[1], last, last_s);
    }
    add(tail);

    // Lanes differing in bit 1 own alternating half2 values in one row.
    // Exchange the inner two pairs to store a contiguous uint2 per lane.
    // The shuffle precedes the mask even on the last incomplete panel.
#pragma unroll
    for (int m = 0; m < RB; m++) {
#pragma unroll
      for (int i = 0; i < 4; i += 2) {
        int row = 8 * m + (l & 1) + i + (l >> 4) * 4;
        int outpair = (l & 14) >> 1;
        half2 left = __floats2half2_rn(sum[m][i], sum[m][i + 1]);
        half2 right = __floats2half2_rn(sum[m][i + 4], sum[m][i + 5]);
        unsigned lo = as_uint(left);
        unsigned hi = as_uint(right);
        unsigned peer = __shfl_xor_sync(0xffffffffu, (l & 2) ? lo : hi, 2);
        if (row < rows) {
          int dst = perm[beg + row];
          reinterpret_cast<uint2*>(y)[dst * (N / 4) + nt * 8 + outpair] =
              (l & 2) ? make_uint2(peer, hi) : make_uint2(lo, peer);
        }
      }
    }
  }
}

__global__ void __launch_bounds__(128, 3)
    expert_down80(const uint2* __restrict__ code,
                    const uint8_t* __restrict__ scale,
                    const float* __restrict__ gs, const half* __restrict__ x,
                    half* __restrict__ y, const int* __restrict__ perm,
                    const int* __restrict__ ids, const int* __restrict__ off) {
  // off[g]/32 + g reserves at least ceil((off[g+1] - off[g])/32)
  // consecutive labels per group. Two ballots locate the last start
  // no greater than the label. Group 0 starts at 0 so neither is empty.
  const int label = blockIdx.y;
  const int column = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int g = min(lane, 23) * 16;
  unsigned coarse =
      __ballot_sync(0xffffffffu, lane < 24 && g + off[g] / 32 <= label);
  int first = (31 - __clz(coarse)) * 16;
  int k = first + (lane & 15);
  // Each half-warp evaluates all 16 members of the selected section.
  unsigned fine = __ballot_sync(0xffffffffu, k + off[k] / 32 <= label);
  int grp = first + (15 - __clz(fine));
  int g0 = off[grp];
  int beg = g0 + (label - grp - g0 / 32) * 32;
  int rows = min(32, off[grp + 1] - beg);
  if (rows <= 0) return;

  __shared__ uint4 smem[2][32][11];
  if (rows <= 8)
    panel80<1>(code, scale, gs, x, y, perm, ids, grp, beg, rows, column, smem);
  else if (rows <= 16)
    panel80<2>(code, scale, gs, x, y, perm, ids, grp, beg, rows, column, smem);
  else if (rows <= 24)
    panel80<3>(code, scale, gs, x, y, perm, ids, grp, beg, rows, column, smem);
  else
    panel80<4>(code, scale, gs, x, y, perm, ids, grp, beg, rows, column, smem);
}
}  // namespace

void launch_w2(const void* q, const uint8_t* scale, const float* gs,
                    const void* input, void* output, const int* perm,
                    const int* ids, const int* off, int m,
                    cudaStream_t stream) {
  const int labels = 384 + 6 * m / 32;
  expert_down80<<<dim3(40, labels), 128, 0, stream>>>(
      static_cast<const uint2*>(q), scale, gs, static_cast<const half*>(input),
      static_cast<half*>(output), perm, ids, off);
}
