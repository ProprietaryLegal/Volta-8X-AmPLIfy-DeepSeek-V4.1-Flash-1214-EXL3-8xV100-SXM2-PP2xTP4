// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// The mailbox of v41_push_hc6 and slim_settle, for the launch that ends a round's experts and writes this card's part itself (exl3_send.cu for
// whole experts, exl3_split_send.cu for those in four parts). After exl3_slim.cu, whose H it uses.
//
// A card's own part goes into its own box too, for the settle that follows does not have it (its argument x is null: it only receives). The epoch
// of a box is turned by that settle, so a send belongs to the next settle of its stream, and there is one settle for each send.
#pragma once

namespace {
constexpr int ROWS6 = 6, COLS = 256, PACK = 8, PACKS = H * ROWS6 / PACK;
constexpr uint32_t Empty = 0x7f7f7f7fu;  // "nothing yet"
struct alignas(16) PushBox {
  unsigned epoch[64];  // [3 pairs of rows][20 blocks of 256 columns]
  uint4 data[2][4][PACKS];
};
static_assert(sizeof(PushBox) == 256 + 8 * ROWS6 * H * sizeof(half));

__device__ __forceinline__ uint32_t escape(uint32_t word) {
  // Reserve one NaN bit pattern, as slim_settle does.
  return word ^ (__vcmpeq2(word, Empty) & 0x017f017fu);
}
__device__ __forceinline__ void send(uint2* to, uint2 value) {
  asm volatile("st.volatile.global.v2.b32 [%0], {%1,%2};" : : "l"(to), "r"(value.x), "r"(value.y) : "memory");
}
__device__ __forceinline__ half2 rounded(float x, float y) { return __floats2half2_rn(x, y); }

// Four columns of the shared expert's row and the rounded sum of the routed ones, as they go into the boxes.
__device__ __forceinline__ uint2 joined(uint2 shared, const float (&sum)[4]) {
  const half2 x = __hadd2(*reinterpret_cast<const half2*>(&shared.x), rounded(sum[0], sum[1]));
  const half2 y = __hadd2(*reinterpret_cast<const half2*>(&shared.y), rounded(sum[2], sum[3]));
  return make_uint2(escape(*reinterpret_cast<const uint32_t*>(&x)), escape(*reinterpret_cast<const uint32_t*>(&y)));
}
// `box`: the four cards' boxes. Columns o to o + 3 of a row, on the side the epoch names; the next card's box first.
__device__ __forceinline__ void post(PushBox* const (&box)[4], int rank, unsigned epoch, int row, int o, uint2 value) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
    send(reinterpret_cast<uint2*>(reinterpret_cast<half*>(box[(rank + 1 + i) & 3]->data[epoch][rank]) + row * H + o), value);
}
}  // namespace
