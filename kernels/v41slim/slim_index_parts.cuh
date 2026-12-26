// SPDX-License-Identifier: Apache-2.0
// The mailboxes of the index search over four cards (slim_index.cu): where a card's part of a score goes.
#pragma once
#include <cuda_fp16.h>

#include <cstdint>

namespace {
constexpr int Rows = 6, Cards = 4, Top = 512, Stripe = Top / Cards;
constexpr unsigned Empty = 0xffffu;  // a half that no scorer makes: a NaN with every bit set

// Place n belongs to card (n >> 7) & 3. Its mailbox takes the four cards' parts of a stretch of 128 places side by side.
struct Parts {
  uint16_t* box[Cards];  // [6, pitch]
  int rank, pitch;
  __device__ __forceinline__ void put(int row, int n, half part) const {
    put(box[(n / Stripe) % Cards] + row * pitch + (n & ~(Top - 1)) + rank * Stripe + n % Stripe, part);
  }
  __device__ __forceinline__ static void put(volatile uint16_t* at, half part) {  // another card looks at it meanwhile
    const unsigned u = __half_as_ushort(part);
    *at = uint16_t(u == Empty ? 0x7fffu : u);
  }
};
}  // namespace
