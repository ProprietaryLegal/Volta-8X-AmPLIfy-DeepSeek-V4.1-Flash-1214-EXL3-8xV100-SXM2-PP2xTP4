// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// exl3_split_send.so (VLLM_V41_EXL3_SPLIT_SEND): exl3_split's launches, and in place of the last one of a round's six rows one that also does the
// two behind it, as exl3_send.cu does for whole experts: a row's EXL3 routes summed (split_finish), the native routes' rows added (exl3_native's
// `add_routes`), the shared expert's row added, and the card's part written to the four cards. Every sum keeps its order and its roundings, so the
// bytes on the way are those of exl3_split.so.
//
// Here a card has a part of every route, up to six a row, so each route has a warp of its own: the launch waits for the memory once, not once a
// route, and its program holds one transform.
#include "exl3_split.cu"
#include "exl3_box.cuh"

namespace {
struct Sending {
  PushBox* box[4];
  int rank, count;    // count: native experts of the layer
  const float* down;  // [36, H], a route's output before it is turned; the routes sorted by expert
  const int *inverse, *expert;
  const half* scale;  // of down's outputs, SCALES apart
  const half* wide;   // [36, H], the native routes' rows; null: the layer has no native expert
  const int *ids, *slot;
  const float* weights;  // [6, 6]
  const half* shared;    // [6, H], the shared expert
};
enum Kind { None, Parted, Native };

// 128 columns of a row, a warp a route. Each warp leaves two factors a column; the first adds the products, the two kinds each for itself.
__global__ void __launch_bounds__(TOP * 32) split_send(const __grid_constant__ Sending a) {
  __shared__ float4 factor[TOP][2][32];
  __shared__ int kind[TOP];
  const int row = blockIdx.y, mine = threadIdx.x >> 5, lane = threadIdx.x & 31, o = blockIdx.x * BLOCK + 4 * lane;
  const int route = TOP * row + mine, place = a.inverse[route];
  const float weight = a.weights[route];
  uint2 shared = {};
  unsigned epoch = 0;
  if (!mine) {  // asked for now, used behind the barrier
    shared = *reinterpret_cast<const uint2*>(a.shared + row * H + o);
    epoch = a.box[a.rank]->epoch[row / 2 * (H / COLS) + o / COLS];
  }
  float v[4], by[4];
  Kind found = None;
  if (place >= 0) {
    const float4 y = *reinterpret_cast<const float4*>(a.down + place * H + o);
    load4h(a.scale + static_cast<int64_t>(a.expert[place]) * SCALES + o, by);
    v[0] = y.x, v[1] = y.y, v[2] = y.z, v[3] = y.w;
    fwht128(v);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(weight, v[i]);
    found = Parted;
  } else if (a.wide && a.slot[a.ids[route]] < a.count) {
    load4h(a.wide + route * H + o, by);
    v[0] = v[1] = v[2] = v[3] = weight;
    found = Native;
  }
  if (found) {
    factor[mine][0][lane] = make_float4(v[0], v[1], v[2], v[3]);
    factor[mine][1][lane] = make_float4(by[0], by[1], by[2], by[3]);
  }
  if (!lane) kind[mine] = found;
  __syncthreads();
  if (mine) return;
  float sum[4] = {}, all[4] = {};
#pragma unroll 1
  for (int j = 0; j < TOP; ++j) {
    const int k = kind[j];
    if (!k) continue;
    const float4 x = factor[j][0][lane], y = factor[j][1][lane];
    auto add = [&](float (&to)[4]) {
      to[0] = __fmaf_rn(x.x, y.x, to[0]), to[1] = __fmaf_rn(x.y, y.y, to[1]);
      to[2] = __fmaf_rn(x.z, y.z, to[2]), to[3] = __fmaf_rn(x.w, y.w, to[3]);
    };
    if (k == Parted) add(sum);
    else add(all);
  }
  if (a.wide) {  // EXL3's sum is rounded before the native one gets it
    const half2 x = rounded(sum[0], sum[1]), y = rounded(sum[2], sum[3]);
    sum[0] = __fadd_rn(all[0], __half2float(__low2half(x)));
    sum[1] = __fadd_rn(all[1], __half2float(__high2half(x)));
    sum[2] = __fadd_rn(all[2], __half2float(__low2half(y)));
    sum[3] = __fadd_rn(all[3], __half2float(__high2half(y)));
  }
  post(a.box, a.rank, epoch, row, o, joined(shared, sum));
}
}  // namespace

// exl3_split_run of six rows without its last launch. The scratch then holds what exl3_split_send reads.
extern "C" int exl3_split_products(cudaStream_t stream, const uint32_t* tr, const half* scales, const int64_t* off, const int* bits, const int* blocks,
                                   const int* local, int held, const half* x, const int* ids, uint8_t* scratch) {
  if (held < 1 || held > 384) return cudaErrorInvalidValue;
  split_products(stream, Parts{tr, scales, off, bits, blocks, local, held}, room(scratch, SLOTS), x, ids, SLOTS);
  return cudaGetLastError();
}

// wide and slot null, count 0: the layer has no native expert.
extern "C" int exl3_split_send(cudaStream_t stream, void* const* box, int rank, uint8_t* scratch, const half* scales, int held, const half* wide,
                               const int* slot, int count, const int* ids, const float* weights, const half* shared) {
  if (rank < 0 || rank > 3 || held < 1 || held > 384 || !wide != !slot || !wide != !count) return cudaErrorInvalidValue;
  const Room r = room(scratch, SLOTS);
  Sending a{{}, rank, count, r.down, r.inverse, r.expert, scales + 2 * static_cast<int64_t>(held) * SCALES + WIDE, wide, ids, slot, weights, shared};
  for (int i = 0; i < 4; ++i) a.box[i] = static_cast<PushBox*>(box[i]);
  split_send<<<dim3(H / BLOCK, ROWS6), TOP * 32, 0, stream>>>(a);
  return cudaGetLastError();
}
