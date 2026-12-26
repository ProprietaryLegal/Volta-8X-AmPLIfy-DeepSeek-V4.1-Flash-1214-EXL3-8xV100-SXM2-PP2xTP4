// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// exl3_send.so (VLLM_V41_EXL3_SEND6): exl3_slim's kernels, and in place of the last launch of a round's experts one that
// also does the two behind it: a row's EXL3 routes summed (exl3_slim's `finish`), the native routes' rows added
// (exl3_native's `add_routes`), the shared expert's row added, and the card's part written to the four cards, where
// slim_settle's first step sends it. Every sum keeps its order and its roundings, so the bytes on the way are the same.
#include "exl3_slim.cu"
#include "exl3_box.cuh"

namespace {
struct Sending {
  PushBox* box[4];
  int rank, count;       // count: native experts of the layer
  const float* down;     // null: the layer has no EXL3 expert
  const int *inverse, *expert;
  const half* scale;
  const half* wide;      // [36, H], the native routes' rows; null: the layer has no native expert
  const int *ids, *slot;
  const float* weights;  // [6, 6]
  const half* shared;    // [6, H], the shared expert
};

// One warp: 128 columns of a row.
__global__ void __launch_bounds__(kGlueWarps * 32) send_rows(const __grid_constant__ Sending a) {
  const int row = blockIdx.y, o = glue_offset(), slots = TOP * ROWS6;
  float sum[4] = {};
  if (a.down) {
#pragma unroll 1
    for (int j = 0; j < TOP; ++j) {
      const int r = a.inverse[TOP * row + j];
      if (r < 0) continue;
      float v[4] = {}, scale[4];
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const float4 part = *reinterpret_cast<const float4*>(a.down + (z * slots + r) * H + o);
        v[0] += part.x;
        v[1] += part.y;
        v[2] += part.z;
        v[3] += part.w;
      }
      fwht128(v);
      load4h(a.scale + a.expert[r] * PITCH + o, scale);
      const float weight = a.weights[TOP * row + j];
#pragma unroll
      for (int i = 0; i < 4; ++i) sum[i] = __fmaf_rn(__fmul_rn(weight, v[i]), scale[i], sum[i]);
    }
  }
  if (a.wide) {
    float all[4] = {};
#pragma unroll 1
    for (int j = 0; j < TOP; ++j) {
      const int route = TOP * row + j;
      if (a.slot[a.ids[route]] >= a.count) continue;
      float v[4];
      load4h(a.wide + route * H + o, v);
      const float weight = a.weights[route];
#pragma unroll
      for (int i = 0; i < 4; ++i) all[i] = __fmaf_rn(weight, v[i], all[i]);
    }
    if (a.down) {
      const half2 x = rounded(sum[0], sum[1]), y = rounded(sum[2], sum[3]);
      const float part[4] = {__half2float(__low2half(x)), __half2float(__high2half(x)), __half2float(__low2half(y)), __half2float(__high2half(y))};
#pragma unroll
      for (int i = 0; i < 4; ++i) all[i] = __fadd_rn(all[i], part[i]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) sum[i] = all[i];
  }
  const uint2 value = joined(*reinterpret_cast<const uint2*>(a.shared + row * H + o), sum);
  post(a.box, a.rank, a.box[a.rank]->epoch[row / 2 * (H / COLS) + o / COLS], row, o, value);
}
}  // namespace

// exl3_run without its last launch. The scratch then holds what exl3_send reads.
extern "C" int exl3_products_held(cudaStream_t stream, const uint32_t* tr, const half* scales, const int64_t* off, const int* bits,
                                  const int* local, const half* x, const int* ids, uint8_t* scratch, int capacity, int tokens, int held) {
  if (!exl3_scratch(capacity) || tokens != ROWS6 || held < 1 || held > E) return cudaErrorInvalidValue;
  products(stream, tr, scales, off, bits, local, x, ids, scratch, tokens, held);
  return cudaGetLastError();
}

extern "C" int exl3_products(cudaStream_t stream, const uint32_t* tr, const half* scales, const int64_t* off, const int* bits,
                             const int* local, const half* x, const int* ids, uint8_t* scratch, int capacity, int tokens) {
  return exl3_products_held(stream, tr, scales, off, bits, local, x, ids, scratch, capacity, tokens, E);
}

// scratch and scales null: no EXL3 expert in the layer. wide and slot null, count 0: no native one.
extern "C" int exl3_send_held(cudaStream_t stream, void* const* box, int rank, uint8_t* scratch, const half* scales, const half* wide,
                              const int* slot, int count, const int* ids, const float* weights, const half* shared, int held) {
  if (rank < 0 || rank > 3 || !scratch != !scales || !wide != !slot || !wide != !count || (!scratch && !wide) || held < 1 || held > E) return cudaErrorInvalidValue;
  Sending a{};
  for (int i = 0; i < 4; ++i) a.box[i] = static_cast<PushBox*>(box[i]);
  a.rank = rank, a.count = count;
  if (scratch) {
    const Places p = places(scratch, ROWS6);
    a.down = p.down, a.inverse = p.inverse, a.expert = p.expert, a.scale = scales + 2 * held * PITCH + I;
  }
  a.wide = wide, a.ids = ids, a.slot = slot, a.weights = weights, a.shared = shared;
  send_rows<<<dim3(glue_blocks(H), ROWS6), kGlueWarps * 32, 0, stream>>>(a);
  return cudaGetLastError();
}

extern "C" int exl3_send(cudaStream_t stream, void* const* box, int rank, uint8_t* scratch, const half* scales, const half* wide,
                         const int* slot, int count, const int* ids, const float* weights, const half* shared) {
  return exl3_send_held(stream, box, rank, scratch, scales, wide, slot, count, ids, weights, shared, E);
}
