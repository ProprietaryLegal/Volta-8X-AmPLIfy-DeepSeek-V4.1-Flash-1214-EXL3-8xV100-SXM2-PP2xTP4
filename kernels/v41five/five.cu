// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_BLOCK_CHECK: a sampled round's five guesses judged together (block verification: Sun, Mendlovic, Leviathan, Aharoni, Ro, Beirami, Suresh,
// "Block Verification Accelerates Speculative Decoding", 2024, algorithm 2). Made from coupling.cu (VLLM_V41_MAX_COUPLING), which judges one after another.
//
// draw    The drafter's five picks. Pick s is argmax over the vocabulary of score(s, v) / T + G(round, s, v), a draw from q = softmax(score / T).
//         score = base logits + scale (q4 . e8) se: the 4-bit copy of the Markov table by itself. The check needs the law that was drawn from, over the
//         whole vocabulary, so the scores drawn from are kept, one set a request slot.
// check   c0 = 1, ci = min(1, c(i-1) p(xi) / q(xi)). For i < n: Ri = max(ci p - q, 0), Si = sum Ri, hi = Si / (Si + 1 - ci); hn = cn; h0 = 1.
//         Kept: the LARGEST i whose own uniform number falls under hi; then one word from Ri / Si, or from p behind all n. law.py proves by enumeration
//         that the text keeps the target's law. Two launches: `weigh` (sums of both laws, c) and `last` (all Ri at once, the choice, the word).
//
// The noise. Every guess is looked at here, so nothing drawn for a place may serve it again in the next round: the round's START is part of every key
// (law.py: a place's noise used twice bends the law). A round that the engine's keyed choice will check (top-p, grammar, penalties) needs the shared noise
// of a place instead: *slot says so, and a guess drawn that way is never judged here.
//
// How many guesses are looked at may depend on the ones before only: `worth` stops at the first guess that does not raise tokens per time. The rate has
// one peak, so that is also the best of all.
//
// Everything a card decides it decides from the same sixteen bytes a row and card, added in the same order: four cards agree.
#include <cstdint>

#include "card.h"

namespace five {
constexpr int kCards = 4, kGuesses = 5, kRows = kGuesses + 1, kLaws = kRows + kGuesses, kRank = 256;
constexpr uint32_t kNone = 0x7f7f7f7fu;  // "nothing yet": 3.4e38 as a value and no token id

struct Mail {
  uint32_t epoch[4];
  uint4 data[2][kCards][kLaws];
};

struct Draw {
  Mail* box[kCards];
  int32_t rank, start, count, stride, vocab, dead;
  float scale, keyed;    // the draft temperature is T * scale; T * keyed for a round the keyed choice checks
  int32_t pitch;         // of score
  const half* logits;    // [5, stride], this card's base logits
  const uint4* code;     // [count, 8], 4-bit rows, value + 8
  const float4* row;     // [count], x: the row's scale
  const half* embed;     // [vocab, 256]
  const float4* token;   // [vocab]: se, 1 / se, unused, sum of e8
  const int64_t *anchor, *key, *positions;  // [1], [1], [5]
  const float* temperature;                 // [1], above 0
  const int32_t* slot;                      // [1]: the request's slot, + kKeyed: this round is checked by the keyed choice
  int2* best;                               // [blocks]
  int32_t *arrived, *flag;                  // zero between launches; [2], free running
  int64_t* tokens;                          // [5], what the next round is given
  float* score;                             // [slots, 5, pitch]
  int64_t* drawn;                           // [slots, 5, 2]: the token drawn and its place
  float* trust;                             // [10] or null; as in tokens.cu
  const float *trust_embed, *row_cost;      // [256], [1]
};

struct Check {
  Mail* box[kCards];
  int32_t rank, start, count, stride, rows, width, dead, slot;
  float scale;
  int32_t pitch;
  const half* logits;                       // [rows, stride], this card's target logits
  const float* temperature;                 // [1], above 0
  const int64_t *key, *positions;           // [1], [rows]: row i gives the token after positions[i]
  const int32_t* drafts;                    // [rows], the round's input ids
  const float* score;
  int64_t* drawn;                           // a check uses the draws up: their places are -1 after it
  float2* part;                             // [kLaws, kChunks]
  int32_t *arrived, *state;                 // zero between launches; [4]: guesses judged, the last one is the placeholder, rounds with a foreign guess, unused
  float* norm;                              // [kLaws + kRows]: log sums of the rows of p, then of q; c
  uint4* best;                              // [kPieces, kRows]
  int64_t* tokens;                          // [width]
  int32_t* kept;                            // [1], tokens written this round
};
}  // namespace five

namespace {
using namespace five;
constexpr float kLow = -INFINITY;
constexpr int kNoId = 0x7fffffff;
constexpr int kKeyed = 1 << 16;
constexpr int64_t kFresh = 1ll << 40;  // on the place of a guess whose noise carries the round's start: only such a guess is judged here

struct Best {
  float value;
  int id;
};
// Largest value, lowest id on a tie: torch.argmax's order.
__device__ __forceinline__ Best better(Best a, Best b) {
  return b.value > a.value || (b.value == a.value && b.id < a.id) ? b : a;
}
__device__ __forceinline__ Best warp_best(Best a) {
#pragma unroll
  for (int i = 16; i; i >>= 1) a = better(a, {__shfl_xor_sync(~0u, a.value, i), __shfl_xor_sync(~0u, a.id, i)});
  return a;
}
__device__ __forceinline__ float warp_sum(float a) {
#pragma unroll
  for (int i = 16; i; i >>= 1) a += __shfl_xor_sync(~0u, a, i);
  return a;
}

// The four cards' packets, without a collective (pick.cuh's protocol: two epochs, one writer a slot, a reserved word for
// "nothing yet"). Threads 0..n-1 of one block bring a packet each; got[k][t] is card k's. Every thread of the block calls.
__device__ __forceinline__ void gather(Mail* const* box, int rank, uint4 own, uint4 (*got)[kLaws], int n) {
  const int t = threadIdx.x;
  const uint32_t epoch = box[rank]->epoch[0] & 1u;
  __syncthreads();
  if (t < n) {
#pragma unroll
    for (int k = 0; k < kCards; ++k)
      if (k != rank) put_packet(&box[k]->data[epoch][rank][t], own);
    got[rank][t] = own;
#pragma unroll
    for (int k = 0; k < kCards; ++k) {
      if (k == rank) continue;
      uint4* const from = &box[rank]->data[epoch][k][t];
      uint4 w = get_packet(from);
      for (const long long since = now(); w.x == kNone || w.y == kNone || w.z == kNone || w.w == kNone; w = get_packet(from)) look(since, from, own);
      put_packet(from, make_uint4(kNone, kNone, kNone, kNone));
      got[k][t] = w;
    }
  }
  __syncthreads();
  if (!t) box[rank]->epoch[0] = epoch ^ 1u;
}

// The engine's keyed draws (vllm/v1/spec_decode/coupled_draw.py) on 32-bit lanes.
__device__ __forceinline__ uint32_t mix32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7FEB352Du;
  x ^= x >> 15;
  x *= 0x846CA68Bu;
  return x ^ (x >> 16);
}
__device__ __forceinline__ uint32_t row_seed(int64_t key, int64_t position) {
  const uint32_t hi = mix32(uint32_t(uint64_t(key) >> 32) ^ 0x9E3779B9u);
  return mix32(mix32(uint32_t(key) ^ hi) ^ uint32_t(position));
}
__device__ __forceinline__ float uniform(uint32_t seed, uint32_t token) {
  const uint32_t h = mix32(mix32(seed ^ token) ^ (seed + 0x6A09E667u));
  return (float(h >> 9) + 0.5f) * (1.0f / 8388608.0f);
}
// Row s of the round that starts at `start`: no other round of this request has the same noise anywhere.
__device__ __forceinline__ uint32_t round_seed(int64_t key, int64_t start, int s) {
  return mix32(row_seed(key, start) + 0x9E3779B9u * uint32_t(s + 1));
}
__device__ __forceinline__ float keyed_noise(uint32_t seed, uint32_t token) { return -logf(-logf(uniform(seed, token))); }
constexpr int64_t kAcceptKey = 0x5D588B656C078965ll, kLastKey = 0x27BB2EE687B0B0FDll;  // u's and G's keys: the request's, changed

constexpr int kIdBits = 20, kIdMask = (1 << kIdBits) - 1;
__device__ __forceinline__ int worth(const float* trust, float cost) {
  if (cost < 0.f) return kGuesses;  // this request's guesses are checked elsewhere
  float chain = 1.f, tokens = 1.f, best = 1.f / (1.f - kGuesses * cost);
  int n = 0;
  for (; n < kGuesses; ++n) {
    chain /= 1.f + expf(-trust[n]);
    tokens += chain;
    const float rate = tokens / (1.f - (kGuesses - 1 - n) * cost);
#ifdef BREAK_PEEK
    if (trust[kGuesses - 1] > 0.f) return kGuesses;
#endif
    if (!(rate > best)) break;
    best = rate;
  }
  return n;
}

constexpr int kWide = 768, kWideWarps = kWide / 32;

__global__ void __launch_bounds__(kWide, 1) draw_kernel(const __grid_constant__ Draw a) {
  __shared__ union { signed char byte[kRank]; int word[kRank / 4]; } e8;
  __shared__ float e[kRank], sure[kWideWarps];
  __shared__ Best part[kWideWarps];
  __shared__ uint4 got[kCards][kLaws];
  __shared__ int token, turn;
  __shared__ uint32_t begin;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, blocks = gridDim.x;
  const int v = blockIdx.x * kWide + t;
  const bool live = v < a.count;
  volatile int* const flag = a.flag;
  const int slot = *a.slot & (kKeyed - 1);
  const bool fresh = *a.slot < kKeyed;
  const float temperature = *a.temperature * (fresh ? a.scale : a.keyed), scale = live ? a.row[v].x : 0.f;
  float x[kGuesses];
#pragma unroll
  for (int s = 0; s < kGuesses; ++s) x[s] = live ? __half2float(a.logits[s * a.stride + v]) : kLow;
  if (!t) {
    begin = uint32_t(flag[0]);  // before this block's first arrival, so before anyone can raise it
    const int64_t first = *a.anchor;
    token = int(first < 0 ? 0 : first >= a.vocab ? a.vocab - 1 : first);
  }
  __syncthreads();

#pragma unroll 1
  for (int s = 0; s < kGuesses; ++s) {
    const float4 prev = a.token[token];
    if (t < kRank) {
      const float value = __half2float(a.embed[int64_t(token) * kRank + t]);
      e[t] = value;
      e8.byte[t] = static_cast<signed char>(__float2int_rn(value * prev.y));
    }
    __syncthreads();
    Best best{kLow, kNoId};
#ifdef BREAK_PLACE_NOISE
    const uint32_t seed = row_seed(*a.key, a.positions[s]);
#else
    const uint32_t seed = fresh ? round_seed(*a.key, a.positions[0], s) : row_seed(*a.key, a.positions[s]);
#endif
    if (live) {
      const uint4* code = a.code + size_t(v) * (kRank / 32);
      int sum = 0;
#pragma unroll
      for (int i = 0; i < kRank / 32; ++i) {
        const uint4 q = __ldg(code + i);
        const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sum = dot4(w[j] & 0x0f0f0f0fu, e8.word[8 * i + 2 * j], sum);
          sum = dot4((w[j] >> 4) & 0x0f0f0f0fu, e8.word[8 * i + 2 * j + 1], sum);
        }
      }
      const float score = x[s] + scale * prev.x * float(sum - 8 * __float2int_rn(prev.w));  // the nibbles are value + 8
      a.score[(size_t(slot) * kGuesses + s) * a.pitch + v] = score;
      best = better(best, {score / temperature + keyed_noise(seed, uint32_t(a.start + v)), a.start + v});
    }
    best = warp_best(best);
    if (!lane) part[warp] = best;
    __syncthreads();
    if (!t) {
      best = part[0];
#pragma unroll
      for (int i = 1; i < kWideWarps; ++i) best = better(best, part[i]);
      a.best[blockIdx.x] = {__float_as_int(best.value), best.id};
      __threadfence();
      turn = atomicAdd(a.arrived, 1);
    }
    __syncthreads();
    if (turn == blocks - 1) {
      best = {kLow, kNoId};
#pragma unroll 1
      for (int b = t; b < blocks; b += kWide) {
        const int2 one = __ldcg(a.best + b);
        best = better(best, {__int_as_float(one.x), one.y});
      }
      best = warp_best(best);
      const float sum = warp_sum(a.trust && t < kRank ? e[t] * a.trust_embed[t] : 0.f);
      if (!lane) part[warp] = best, sure[warp] = sum;
      __syncthreads();
      uint4 own = make_uint4(0u, 0u, 0u, 0u);
      if (!t) {
        float chance = sure[0];
#pragma unroll
        for (int i = 1; i < kWideWarps; ++i) best = better(best, part[i]), chance += sure[i];
        if (a.trust) {
          float* const all = a.trust + kGuesses;  // the last block is another one each time
          all[s] = chance + a.trust[s];
          // The winner's count goes with its id, so the four cards cannot disagree.
          if (s == kGuesses - 1) best.id = (best.id & kIdMask) | worth(all, *a.row_cost) << kIdBits;
        }
        own = make_uint4(__float_as_uint(best.value), uint32_t(best.id), 0u, 0u);
      }
      gather(a.box, a.rank, own, got, 1);
      __syncthreads();
      if (!t) {
        best = {__uint_as_float(got[0][0].x), int(got[0][0].y)};
#pragma unroll
        for (int k = 1; k < kCards; ++k) best = better(best, {__uint_as_float(got[k][0].x), int(got[k][0].y)});
        int id = best.id, n = kGuesses;
        if (a.trust) {
          if (s == kGuesses - 1) n = id >> kIdBits;
          id &= kIdMask;
        }
        id = min(id, a.vocab - 1);  // no number at all in the logits
        int64_t* const drawn = a.drawn + (slot * kGuesses + s) * 2;
        drawn[0] = id, drawn[1] = a.positions[s] + (fresh ? kFresh : 0);
        a.tokens[s] = id == a.dead ? 0 : id;
        for (int i = n; i < kGuesses; ++i) a.tokens[i] = a.dead;
        token = id;
        *a.arrived = 0;
        flag[1] = id;
        __threadfence();
        flag[0] = int(begin + s + 1);
      }
    } else if (s + 1 < kGuesses && !t) {
      for (const long long since = now(); uint32_t(flag[0]) != begin + s + 1;) look(since);
      __threadfence();
      token = flag[1];
    }
    __syncthreads();
  }
}

constexpr int kSpan = 2048, kThreads = 256, kEach = kSpan / kThreads, kWarps = kThreads / 32, kChunks = 16;  // at most 32,768 words a card
constexpr int kPiece = 512, kOwn = kPiece / kThreads, kPieces = kChunks * kSpan / kPiece;
constexpr int kCarry = kLaws;  // norm[kCarry + i] = c of the first i guesses

// Row r of p, or row r - rows of q: this chunk's largest scaled logit m and sum exp(value - m).
__global__ void __launch_bounds__(kThreads, 2) weigh_kernel(const __grid_constant__ Check a) {
  __shared__ float high[kWarps], sum[kWarps];
  __shared__ uint4 got[kCards][kLaws];
  __shared__ float total[kLaws], at[kLaws];
  __shared__ float top;
  __shared__ int turn;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int chunks = (a.count + kSpan - 1) / kSpan, laws = 2 * a.rows - 1;
  const int law = blockIdx.x / chunks, chunk = blockIdx.x % chunks;
  const float heat = *a.temperature;
  const float* const score = a.score + size_t(a.slot) * kGuesses * a.pitch;
  const auto value = [&](int l, int v) {
    return l < a.rows ? __half2float(a.logits[size_t(l) * a.stride + v]) / heat : score[size_t(l - a.rows) * a.pitch + v] / (heat * a.scale);
  };
  float x[kEach], m = kLow;
#pragma unroll
  for (int i = 0; i < kEach; ++i) {
    const int v = chunk * kSpan + i * kThreads + t;
    x[i] = v < a.count ? value(law, v) : kLow;
    m = fmaxf(m, x[i]);
  }
#pragma unroll
  for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, i));
  if (!lane) high[warp] = m;
  __syncthreads();
  if (!t) {
    m = high[0];
#pragma unroll
    for (int i = 1; i < kWarps; ++i) m = fmaxf(m, high[i]);
    top = m;
  }
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < kEach; ++i) s += x[i] > kLow ? expf(x[i] - top) : 0.f;
  s = warp_sum(s);
  if (!lane) sum[warp] = s;
  __syncthreads();
  if (!t) {
    s = sum[0];
#pragma unroll
    for (int i = 1; i < kWarps; ++i) s += sum[i];
    a.part[law * chunks + chunk] = {top, s};
    __threadfence();
    turn = atomicAdd(a.arrived, 1);
  }
  __syncthreads();
  if (turn != laws * chunks - 1) return;  // the whole block leaves or stays
  // The block that came last does the rest.
  if (!t) *a.arrived = 0;
  const int l = t / kChunks, c = t % kChunks;  // a thread a chunk of a law
  float2 one = {kLow, 0.f};
  if (l < laws && c < chunks) one = __ldcg(a.part + l * chunks + c);
  m = one.x;
#pragma unroll
  for (int i = kChunks / 2; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, i));
  s = one.x > kLow ? one.y * expf(one.x - m) : 0.f;
#pragma unroll
  for (int i = kChunks / 2; i; i >>= 1) s += __shfl_xor_sync(~0u, s, i);
  if (!c && l < laws) total[l] = m, at[l] = s;
  __syncthreads();
  const int64_t* const drawn = a.drawn + a.slot * kGuesses * 2;
  uint4 own = make_uint4(0u, 0u, 0u, 0u);
  if (t < laws) {
    const int guess = t < a.rows ? t : t - a.rows;  // row t of p judges guess t
    float here = kLow;
    if (guess < a.rows - 1) {
      const int64_t v = drawn[2 * guess] - a.start;
      if (v >= 0 && v < a.count) here = value(t, int(v));
    }
    own = make_uint4(__float_as_uint(total[t]), __float_as_uint(at[t]), __float_as_uint(here), 0u);
  }
  gather(a.box, a.rank, own, got, laws);
  __syncthreads();
  if (t < laws) {
    float big = kLow, all = 0.f, here = kLow;
#pragma unroll
    for (int k = 0; k < kCards; ++k) big = fmaxf(big, __uint_as_float(got[k][t].x)), here = fmaxf(here, __uint_as_float(got[k][t].z));
#pragma unroll
    for (int k = 0; k < kCards; ++k) {
      const float high_k = __uint_as_float(got[k][t].x);
      if (high_k > kLow) all += __uint_as_float(got[k][t].y) * expf(high_k - big);
    }
    total[t] = big + logf(all), at[t] = here - total[t];
    a.norm[t] = total[t];
  }
  __syncthreads();
  if (!t) {
    int n = 0;
    bool odd = false;
    float carry = 1.f;
    a.norm[kCarry] = carry;
#pragma unroll 1
    while (n < a.rows - 1) {
      const int shown = a.drafts[n + 1];
      if (shown == a.dead) break;  // not worth its experts: nobody computed the row behind it
      const int64_t id = drawn[2 * n], place = a.positions[n] + 1;
      odd = id == a.dead;  // the drafter drew the placeholder itself; the round was shown 0, so no row behind it holds
      if (drawn[2 * n + 1] != place + kFresh || shown != (odd ? 0 : id)) {
        a.state[2] += 1;  // a guess that is not the drafter's draw for this round: its law is not known, so it is not used
        odd = false;
        break;
      }
      const float ratio = expf(at[n] - at[a.rows + n]);
#ifdef BREAK_NO_CARRY
      carry = ratio >= 0.f ? fminf(1.f, ratio) : 0.f;
#else
      carry = carry > 0.f && ratio >= 0.f ? fminf(1.f, carry * ratio) : 0.f;  // no number, or nothing left: 0
#endif
      a.norm[kCarry + ++n] = carry;
      if (odd) break;
    }
    a.state[0] = n, a.state[1] = odd;
  }
}

// Every row's rest max(c p - q, 0) at once: its sum and its largest log(rest) + noise, one noise for all rows because only one row's word is used.
__global__ void __launch_bounds__(kThreads, 2) last_kernel(const __grid_constant__ Check a) {
  __shared__ float sum[kRows][kWarps];
  __shared__ Best part[kRows][kWarps];
  __shared__ uint4 got[kCards][kLaws];
  __shared__ int turn;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, pieces = gridDim.x;
  const int n = a.state[0], odd = a.state[1];
  const float heat = *a.temperature;
  const int64_t start = a.positions[0] + 1;
  const uint32_t seed = round_seed(*a.key ^ kLastKey, start, 0);
  const float* const score = a.score + size_t(a.slot) * kGuesses * a.pitch;
  float norm_p[kRows], norm_q[kGuesses], carry[kRows], rest[kRows];
  Best top[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    rest[r] = 0.f, top[r] = {kLow, kNoId};
    if (r < a.rows) norm_p[r] = a.norm[r], carry[r] = a.norm[kCarry + r];
    if (r < a.rows - 1) norm_q[r] = a.norm[a.rows + r];
  }
#pragma unroll
  for (int i = 0; i < kOwn; ++i) {
    const int v = blockIdx.x * kPiece + i * kThreads + t;
    if (v >= a.count) break;
    const float noise = keyed_noise(seed, uint32_t(a.start + v));
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if (r > n) break;
      const float lp = __half2float(a.logits[size_t(r) * a.stride + v]) / heat - norm_p[r];
      if (r == n) {
        top[r] = better(top[r], {lp + noise, a.start + v});
      } else {
#ifdef BREAK_NO_SUBTRACTION
        const float more = carry[r] * expf(lp);
#else
#ifdef BREAK_OTHER_Q
        const float more = carry[r] * expf(lp) - expf(score[size_t(r) * a.pitch + v] / (heat * a.scale) - norm_q[r] + 0.1f);
#else
        const float more = carry[r] * expf(lp) - expf(score[size_t(r) * a.pitch + v] / (heat * a.scale) - norm_q[r]);
#endif
#endif
        if (more > 0.f) rest[r] += more, top[r] = better(top[r], {logf(more) + noise, a.start + v});
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    top[r] = warp_best(top[r]), rest[r] = warp_sum(rest[r]);
    if (!lane) part[r][warp] = top[r], sum[r][warp] = rest[r];
  }
  __syncthreads();
  if (t < kRows) {
    Best b = part[t][0];
    float s = sum[t][0];
#pragma unroll
    for (int i = 1; i < kWarps; ++i) b = better(b, part[t][i]), s += sum[t][i];
    a.best[blockIdx.x * kRows + t] = make_uint4(__float_as_uint(s), __float_as_uint(b.value), uint32_t(b.id), 0u);
    __threadfence();
  }
  __syncthreads();
  if (!t) turn = atomicAdd(a.arrived, 1);
  __syncthreads();
  if (turn != pieces - 1) return;
  if (!t) *a.arrived = 0;
  Best most{kLow, kNoId};
  float all = 0.f;
#pragma unroll
  for (int i = lane; i < kPieces; i += 32)  // a warp a row
    if (warp < kRows && i < pieces) {
      const uint4 one = __ldcg(a.best + i * kRows + warp);
      all += __uint_as_float(one.x), most = better(most, {__uint_as_float(one.y), int(one.z)});
    }
  most = warp_best(most), all = warp_sum(all);
  if (!lane) part[0][warp] = most, sum[0][warp] = all;
  __syncthreads();
  uint4 own = make_uint4(0u, 0u, 0u, 0u);
  if (t < kRows) own = make_uint4(__float_as_uint(sum[0][t]), __float_as_uint(part[0][t].value), uint32_t(part[0][t].id), 0u);
  gather(a.box, a.rank, own, got, kRows);
  __syncthreads();
  if (!t) {
    int row = n;
#pragma unroll 1
    for (; row > 0; --row) {  // the longest run that its own number lets pass
      float chance = carry[row];
      if (row < n && chance < 1.f) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < kCards; ++k) s += __uint_as_float(got[k][row].x);
        chance = s / (s + (1.f - chance));
      }
#ifdef BREAK_SHARED_NOISE
      const float u = uniform(round_seed(*a.key, start, row - 1), uint32_t(a.drawn[(a.slot * kGuesses + row - 1) * 2]));  // the guess's own
#else
      const float u = uniform(round_seed(*a.key ^ kAcceptKey, start, row), 0u);
#endif
      if (u < chance) break;
#ifdef BREAK_ONE_NUMBER
      row = 1;
#endif
    }
    Best b{kLow, kNoId};
#pragma unroll
    for (int k = 0; k < kCards; ++k) b = better(b, {__uint_as_float(got[k][row].y), int(got[k][row].z)});
    // c = 1 and no rest: p and q are one law to the last bit, and the guess behind this run was drawn from it.
    int id = b.value > kLow ? b.id : int(a.drawn[(a.slot * kGuesses + row) * 2]);
    if (odd && row == n) --row, id = a.dead;  // the placeholder is the text's last word; what follows it was not computed
#pragma unroll 1
    for (int r = 0; r < a.width; ++r) a.tokens[r] = r < row ? a.drafts[r + 1] : r == row ? id : 0;
    *a.kept = row + 1;
#ifndef BREAK_DRAWS_STAY
#pragma unroll
    for (int g = 0; g < kGuesses; ++g) a.drawn[(a.slot * kGuesses + g) * 2 + 1] = -1;
#endif
  }
}
}  // namespace

extern "C" long long five_sizes(int what) { return what == 0 ? sizeof(Mail) : what == 1 ? sizeof(Draw) : sizeof(Check); }
// This card's own mailbox, once, before any card writes into it.
extern "C" int five_open(void* own) {
  auto* box = static_cast<Mail*>(own);
  if (const auto rc = cudaMemset(box->data, 0x7f, sizeof(box->data))) return rc;
  if (const auto rc = cudaMemset(box->epoch, 0, sizeof(box->epoch))) return rc;
  return cudaDeviceSynchronize();
}
extern "C" int five_draw(const Draw* a, cudaStream_t stream) {
  draw_kernel<<<(a->count + kWide - 1) / kWide, kWide, 0, stream>>>(*a);
  return cudaGetLastError();
}
extern "C" int five_check(const Check* a, cudaStream_t stream) {
  if (a->count > kChunks * kSpan) return cudaErrorInvalidValue;
  weigh_kernel<<<(2 * a->rows - 1) * ((a->count + kSpan - 1) / kSpan), kThreads, 0, stream>>>(*a);
  last_kernel<<<(a->count + kPiece - 1) / kPiece, kThreads, 0, stream>>>(*a);
  return cudaGetLastError();
}
