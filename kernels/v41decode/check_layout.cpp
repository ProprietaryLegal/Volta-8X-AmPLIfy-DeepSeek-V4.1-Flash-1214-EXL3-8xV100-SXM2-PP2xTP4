// SPDX-License-Identifier: Apache-2.0
// g++ -O2 -std=c++17 check_layout.cpp -o /tmp/check_layout
// Verify that either next write leaves the preceding pull's reads intact.
#include <cassert>
#include <cstdio>
#include <initializer_list>

#include "score_layout.h"

int main() {
  using decode1220::Layout;
  int checked = 0;
  for (int w = 2048; w <= 524296; w += 8) {
    for (int ratio : {1, 2}) {
      Layout a(w, ratio);
      assert(a.width == w);
      assert(a.pitch >= w && a.pitch < w + 512 && a.pitch % 512 == 0);
      assert(a.small >= 0 && a.small % 8 == 0 && a.small <= w);
      if (w >= 262152) assert(a.small == (ratio == 2 ? 81920 : 40960));
      assert(a.odd_short % 8 == 0 && a.odd_long % 8 == 0);
      assert(a.odd_short + 6 * a.small <= 8 * w);
      assert(a.odd_long + 6 * a.pitch <= 8 * w);
      for (int preceding : {1, 2}) {
        Layout b(w, preceding);
        // If last epoch was even, reads start at zero.
        assert(6 * b.small <= a.odd_short && 6 * b.small <= a.odd_long);
        // After an odd epoch, both kinds of write start at zero.
        assert(6 * a.small <= b.odd_short && 6 * a.pitch <= b.odd_short);
        ++checked;
      }
    }
  }
  std::printf("PASS %d width and compression combinations\n", checked);
}
