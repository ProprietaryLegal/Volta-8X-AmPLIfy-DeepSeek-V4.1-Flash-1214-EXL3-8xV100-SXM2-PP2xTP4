// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_COPY_GUESSES: where a chat goes on as it already stands somewhere in itself (a name, a quote, a file read back), the round's guesses are
// copied from there. The drafter has to agree on the first word: it stays, and the four behind it are replaced. One card's text decides, and the four
// cards of the board have the same text, so nothing passes between them.
//
// take   The words written since the last round come from the request's row in host memory into this card's copy of it (all of them for a new request).
// seek   The longest earlier place whose words are the same as the text's last ones, up to kReach of them; the latest of equals. The same rule as
//        vllm/v1/v41_shadow.py's goes_on.
// put    If it is long enough and its first word is the drafter's first guess: guesses 2 to 5 become the words that follow there.
//
// The law. VLLM_V41_MAX_COUPLING and VLLM_V41_BLOCK_CHECK keep a guess by the law q it was drawn from. A copied word is drawn from a law too: all of
// it on that word. `put` writes that law where the check reads q (0 for the word, minus infinity for the others), so both checks stay exact as they
// are. Two things matter. The first guess keeps its own law, because whether the copy is used depends on it. And nothing here may look at the
// drafter's other guesses: a copy used only when they differ would bend the law.
#include <cstdint>

#include "card.h"

namespace copies {
constexpr int kGuesses = 5, kReach = 64, kThreads = 256, kEach = 16, kSpan = kThreads * kEach, kScores = 2048;

struct Work {
  const int32_t* row;    // [most], the request's text in host memory
  int32_t* words;        // [most], this card's copy
  int32_t* known;        // [1]: so many are here
  const int32_t* total;  // [1]: the text's length, this round's words with it
  uint64_t* best;        // [1]: alike << 32 | the place behind the match
  int32_t* state;        // [4]: the text's length, rounds, rounds with copied guesses, faults
  int64_t* tokens;       // [5], the drafter's guesses, changed in place
  float* score;          // [5, pitch], what they were drawn from (this card's words from `start` on), or null
  int64_t* drawn;        // [5, 2]: each guess and its place, or null
  int32_t start, count, pitch;
  int32_t fresh;         // a request that was not here before
  int32_t most, least, dead;
};
}  // namespace copies

namespace {
using namespace copies;

__global__ void __launch_bounds__(kThreads) take_kernel(const __grid_constant__ Work a, const int bound) {
  const int t = threadIdx.x, n = *a.total, m = a.fresh ? 0 : *a.known;
  const bool whole = m <= n && n <= bound && n <= a.most;
  __syncthreads();
  if (whole)
#pragma unroll 1
    for (int i = m + blockIdx.x * kThreads + t; i < n; i += gridDim.x * kThreads) a.words[i] = a.row[i];
  if (!blockIdx.x && !t) {
    *a.known = whole ? n : 0;
    *a.best = 0;
    a.state[0] = whole ? n : 0;
    a.state[1] += 1;
    if (!whole) a.state[3] += 1;
  }
}

__global__ void __launch_bounds__(kThreads) seek_kernel(const __grid_constant__ Work a) {
  const int n = a.state[0];
  if (n < 2) return;
  const int32_t* const w = a.words;
  const int last = w[n - 1];
  uint64_t best = 0;
#pragma unroll
  for (int i = 0; i < kEach; ++i) {
    const int at = blockIdx.x * kSpan + i * kThreads + threadIdx.x;  // the match's last word
#ifdef BREAK_OWN_END
    if (at >= n || w[at] != last) continue;
#else
    if (at >= n - 1 || w[at] != last) continue;
#endif
    int alike = 1;
    while (alike < kReach && alike <= at && w[at - alike] == w[n - 1 - alike]) ++alike;
#ifdef BREAK_EARLIEST
    const uint64_t one = uint64_t(alike) << 32 | uint32_t(n - at);
#else
    const uint64_t one = uint64_t(alike) << 32 | uint32_t(at + 1);
#endif
    if (alike >= a.least && one > best) best = one;
  }
  if (best) atomicMax(reinterpret_cast<unsigned long long*>(a.best), static_cast<unsigned long long>(best));
}

__global__ void __launch_bounds__(kThreads) put_kernel(const __grid_constant__ Work a) {
  const uint64_t best = *a.best;
  const int t = threadIdx.x, n = a.state[0];
  if (!best) return;
#ifdef BREAK_EARLIEST
  const int from = n - int(uint32_t(best)) + 1;
#else
  const int from = int(uint32_t(best));
#endif
  int word[kGuesses];
#pragma unroll
  for (int i = 0; i < kGuesses; ++i) {
    // A copy may run on into the words it has itself just given: they stand behind the text's last one.
#ifdef BREAK_RUN_ON
    word[i] = a.words[min(from + i, n - 1)];
#else
    word[i] = a.words[from + i % (n - from)];
#endif
    if (word[i] == a.dead) return;
  }
#ifndef BREAK_NO_GATE
  if (a.tokens[0] != word[0]) return;  // also a first guess that is not worth its experts (dead)
#endif
#ifdef BREAK_LOOKS_ON
  if (a.tokens[1] == word[1]) return;
#endif
  if (a.score)
#pragma unroll 1
    for (int v = blockIdx.x * kScores + t; v < min(a.count, (int(blockIdx.x) + 1) * kScores); v += kThreads)
#pragma unroll
      for (int i = 1; i < kGuesses; ++i)
#ifndef BREAK_OLD_LAW
        a.score[i * a.pitch + v] = a.start + v == word[i] ? 0.f : -INFINITY;
#else
        ;
#endif
#ifndef BREAK_LOOKS_ON
  if (blockIdx.x || t) return;  // the others read nothing of what follows
#else
  __syncthreads();
  if (blockIdx.x || t) return;
#endif
#pragma unroll
  for (int i = 1; i < kGuesses; ++i) {
    a.tokens[i] = word[i];
#ifndef BREAK_FOREIGN
    if (a.drawn) a.drawn[2 * i] = word[i];
#endif
  }
  a.state[2] += 1;
}
}  // namespace

extern "C" int copies_size() { return sizeof(Work); }
// `bound`: no fewer than the text has words now. The caller knows it without asking the card.
extern "C" int copies_run(const Work* a, int bound, cudaStream_t stream) {
  take_kernel<<<a->fresh ? (bound + kThreads - 1) / kThreads : 1, kThreads, 0, stream>>>(*a, bound);
  seek_kernel<<<(bound + kSpan - 1) / kSpan, kThreads, 0, stream>>>(*a);
  put_kernel<<<a->score ? (a->count + kScores - 1) / kScores : 1, kThreads, 0, stream>>>(*a);
  return cudaGetLastError();
}
