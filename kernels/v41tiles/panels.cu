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
#include "tiles.h"

namespace {
// A 128-thread block produces 128 columns. Shrink a short tile to one
// or two 8-row panels. Only the first RB warps stage the input, but all
// four compute columns and all reach every barrier.
template <bool W2, int RB>
__device__ __forceinline__ void panel(
    const uint2* __restrict__ code, const uint8_t* __restrict__ scale,
    const float* __restrict__ gs, const half* __restrict__ x,
    half* __restrict__ y, const int* __restrict__ perm,
    const int* __restrict__ ids, int grp, int beg, int rows, int column,
    uint4 (&smem)[2][32][5]) {
  constexpr int K = W2 ? 576 : 5120, N = W2 ? 5120 : 1152, G = K / 16;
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
  const uint4* xp = reinterpret_cast<const uint4*>(x) +
                    (W2 ? slot : slot / 6) * (K / 8) + (tid & 3);
  {
    uint2 q[2];
    uint8_t sc;
    uint4 a0{};
    auto load = [&](int i) {
      q[0] = __ldg(cb + i * 64);
      q[1] = __ldg(cb + i * 64 + 32);
      sc = __ldg(sb + i * 32);
      if (w < RB) a0 = xp[4 * i];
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
    auto step = [&](int i, float (&c)[RB][8]) {
      int buf = i & 1;
      if (w < RB) smem[buf][tid >> 2][tid & 3] = a0;
      __syncthreads();
      uint2 v[2] = {q[0], q[1]};
      half2 s = __hmul2(e8m0_to_half2(sc), gm);
      if (i + 1 < G / 2) load(i + 1);
#pragma unroll
      for (int j = 0; j < 2; j++) {
#pragma unroll
        for (int m = 0; m < RB; m++) {
          auto p = smem[buf][8 * m + r];
          dot16byte(c[m], p[2 * j], p[2 * j + 1], v[j], s);
        }
        if (W2 && (2 * i + j) % 5 == 4) {
          add(c);
#pragma unroll
          for (int m = 0; m < RB; m++) {
#pragma unroll
            for (int t = 0; t < 8; t++) c[m][t] = 0.f;
          }
        }
      }
    };
    // A step covers two K=16 groups. A W13 partial has 40 groups.
    // W2 has seven partials of five, then one group followed by
    // four zero groups. Both merges visit the original warp order.
    if constexpr (W2) {
      float c[RB][8] = {};
#pragma unroll 1
      for (int i = 0; i < 18; i++) step(i, c);
      add(c);
    } else {
#pragma unroll 1
      for (int i = 0; i < 160; i += 20) {
        float c[RB][8] = {};
#pragma unroll 1
        for (int j = 0; j < 20; j++) step(i + j, c);
        add(c);
      }
    }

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

template <bool W2>
__global__ void __launch_bounds__(128)
    expert_panels(const uint2* __restrict__ code,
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

  __shared__ uint4 smem[2][32][5];
  if (rows <= 8)
    panel<W2, 1>(code, scale, gs, x, y, perm, ids, grp, beg, rows, column,
                 smem);
  else if (rows <= 16)
    panel<W2, 2>(code, scale, gs, x, y, perm, ids, grp, beg, rows, column,
                 smem);
  else
    panel<W2, 4>(code, scale, gs, x, y, perm, ids, grp, beg, rows, column,
                 smem);
}
}  // namespace

void launch_panels(bool w2, const void* q, const uint8_t* scale,
                   const float* gs, const void* input, void* output,
                   const int* perm, const int* ids, const int* off, int m,
                   cudaStream_t stream) {
  auto code = static_cast<const uint2*>(q);
  auto x = static_cast<const half*>(input);
  auto y = static_cast<half*>(output);
  int labels = 384 + 6 * m / 32;
  if (w2)
    expert_panels<true><<<dim3(40, labels), 128, 0, stream>>>(
        code, scale, gs, x, y, perm, ids, off);
  else
    expert_panels<false><<<dim3(9, labels), 128, 0, stream>>>(
        code, scale, gs, x, y, perm, ids, off);
}

namespace {
// Keep the K64 variant separate. The larger register budget needed
// to stage two K blocks reduces the residency of both original paths
// when the three kernels use a single templated launch bound.
// A 128-thread block produces 128 columns. Shrink a short tile to one
// or two 8-row panels, also three for K64. Only RB warps stage input, but all
// four compute columns and all reach every barrier.
template <int RB>
__device__ __forceinline__ void panel64(
    const uint2* __restrict__ code, const uint8_t* __restrict__ scale,
    const float* __restrict__ gs, const half* __restrict__ x,
    half* __restrict__ y, const int* __restrict__ perm,
    const int* __restrict__ ids, int grp, int beg, int rows, int column,
    uint4 (&smem)[2][2][32][5]) {
  constexpr int K = 5120, N = 1152, G = K / 16;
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
      reinterpret_cast<const uint4*>(x) + (slot / 6) * (K / 8) + (tid & 3);
  {
    uint2 q[4];
    uint8_t sc[2];
    uint4 a0[2]{};
    auto load = [&](int i) {
#pragma unroll
      for (int j = 0; j < 2; j++) {
        q[2 * j] = __ldg(cb + (i + j) * 64);
        q[2 * j + 1] = __ldg(cb + (i + j) * 64 + 32);
        sc[j] = __ldg(sb + (i + j) * 32);
        if (w < RB) a0[j] = xp[4 * (i + j)];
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
    auto step = [&](int i, float (&c)[RB][8]) {
      int buf = (i / 2) & 1;
#pragma unroll
      for (int j = 0; j < 2; j++)
        if (w < RB) smem[buf][j][tid >> 2][tid & 3] = a0[j];
      __syncthreads();
      uint2 v[4];
      half2 scales[2];
#pragma unroll
      for (int j = 0; j < 2; j++) {
        v[2 * j] = q[2 * j];
        v[2 * j + 1] = q[2 * j + 1];
        scales[j] = __hmul2(e8m0_to_half2(sc[j]), gm);
      }
      if (i + 2 < G / 2) load(i + 2);
#pragma unroll
      for (int j = 0; j < 4; j++) {
#pragma unroll
        for (int m = 0; m < RB; m++) {
          auto p = smem[buf][j / 2][8 * m + r];
          dot16byte(c[m], p[2 * (j % 2)], p[2 * (j % 2) + 1], v[j],
                    scales[j / 2]);
        }
      }
    };
    // One barrier per two K=32 blocks. Ten barriers cover one of
    // the same eight partial sums. Keep the original merge order.
#pragma unroll 1
    for (int i = 0; i < 160; i += 20) {
      float c[RB][8] = {};
#pragma unroll 1
      for (int j = 0; j < 20; j += 2) step(i + j, c);
      add(c);
    }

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
    expert_panels64(const uint2* __restrict__ code,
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

  __shared__ uint4 smem[2][2][32][5];
  if (rows <= 8)
    panel64<1>(code, scale, gs, x, y, perm, ids, grp, beg, rows, column, smem);
  else if (rows <= 16)
    panel64<2>(code, scale, gs, x, y, perm, ids, grp, beg, rows, column, smem);
  else if (rows <= 24)
    panel64<3>(code, scale, gs, x, y, perm, ids, grp, beg, rows, column, smem);
  else
    panel64<4>(code, scale, gs, x, y, perm, ids, grp, beg, rows, column, smem);
}
}  // namespace

void launch_w13_k64(bool, const void* q, const uint8_t* scale, const float* gs,
                    const void* input, void* output, const int* perm,
                    const int* ids, const int* off, int m,
                    cudaStream_t stream) {
  const int labels = 384 + 6 * m / 32;
  expert_panels64<<<dim3(9, labels), 128, 0, stream>>>(
      static_cast<const uint2*>(q), scale, gs, static_cast<const half*>(input),
      static_cast<half*>(output), perm, ids, off);
}

namespace {
// Read four adjacent channels from each expert at once. The original
// Triton reduction starts from +0 and emits six fma.rn.f32 in slot order.
// Keep that order independently for each of the four channels.
__global__ void __launch_bounds__(256)
    rank_sum(const uint2* __restrict__ down, const float* __restrict__ weights,
             float4* __restrict__ out) {
  const int token = blockIdx.y;
  const int col = blockIdx.x * 256 + threadIdx.x;
  uint2 terms[6];
  float w[6];
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    const int slot = token * 6 + j;
    terms[j] = __ldg(down + slot * 1280 + col);
    w[j] = weights[slot];
  }
  float4 acc = {};
#pragma unroll
  for (int j = 0; j < 6; j++) {
    uint2 v = terms[j];
    acc.x = __fmaf_rn(w[j], __half2float(__ushort_as_half(v.x)), acc.x);
    acc.y = __fmaf_rn(w[j], __half2float(__ushort_as_half(v.x >> 16)), acc.y);
    acc.z = __fmaf_rn(w[j], __half2float(__ushort_as_half(v.y)), acc.z);
    acc.w = __fmaf_rn(w[j], __half2float(__ushort_as_half(v.y >> 16)), acc.w);
  }
  out[token * 1280 + col] = acc;
}
}  // namespace

void launch_reduce_prefill(const void* down, const float* weights, float* out,
                           int rows, cudaStream_t stream) {
  rank_sum<<<dim3(5, rows), 256, 0, stream>>>(
      static_cast<const uint2*>(down), weights, reinterpret_cast<float4*>(out));
}
