// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>

namespace decode1220 {
// The first eight FP16 rows in the index bank remain scratch. Both
// kernels get this geometry by value. Only the active length and the
// incoming epoch can change between replays of the same CUDA graph.
struct Layout {
  int width;
  int pitch;
  int small;
  int odd_short;
  int odd_long;

  explicit Layout(int w, int ratio) : width(w), pitch((w + 511) & ~511) {
    // A short pull may still be in flight when the next score starts.
    // Write from the left on even epochs, right on odd. Even a full
    // long write must leave space for either ratio's last short read.
    // Long writes themselves finish with a second TP4 rendezvous.
    const int available = ((8 * w - 6 * pitch) / 6) & ~7;
    small = std::min(ratio == 2 ? 81920 : 40960, available);
    odd_short = 8 * w - 6 * small;
    odd_long = 8 * w - 6 * pitch;
  }
};
}  // namespace decode1220
