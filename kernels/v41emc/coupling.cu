// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_MAX_COUPLING: a sampled round's five guesses and their check, so that a guess is kept with chance sum min(p, q).
//
// draw    The drafter's five picks. Pick s is argmax over the vocabulary of score(s, v) / T + G(key, place, v), a draw from
//         q = softmax(score / T). score = base logits + scale (q4 . e8) se: the 4-bit copy of the Markov table by itself
//         (tokens.cu, which this is made from, takes the exact product for the rows that may win). q need not be the
//         drafter's exact law, but it must be the law the pick was drawn from, over the whole vocabulary: so the scores
//         that were drawn from are kept, one set a request slot.
// check   For every guess in turn: keep it if u < p(x) / q(x). At the first refusal draw from max(p - q, 0); after the last
//         guess draw from p. law.py proves by enumeration that the text keeps the target's law. Two launches: `weigh` (sums
//         of both laws, the decision) and `last` (the round's last token).
//
// The noise of a place: G(key, place) for the guess, u and G' from two other keys. A guess that was not looked at leaves
// nothing behind, so its place may use the same G again in the next round.
//
// How many guesses are looked at may depend on the ones before only (law.py, `peeks_ahead`): `worth` stops at the first
// guess that does not raise tokens per time. The rate has one peak, so that is also the best of all.
//
// Everything a card decides it decides from the same sixteen bytes a row and card, added in the same order: four cards agree.
#include <cstdint>

#include "card.h"

namespace emc {
constexpr int kCards = 4, kGuesses = 5, kRows = kGuesses + 1, kLaws = kRows + kGuesses, kRank = 256;
constexpr uint32_t kNone = 0x7f7f7f7fu;  // "nothing yet": 3.4e38 as a value and no token id

struct Mail {
  uint32_t epoch[4];
  uint4 data[2][kCards][kLaws];
};

struct Draw {
  Mail* box[kCards];
  int32_t rank, start, count, stride, vocab, dead;
  float scale;     // the draft temperature is T * scale
  int32_t pitch;   // of score
  const half* logits;    // [5, stride], this card's base logits
  const uint4* code;     // [count, 8], 4-bit rows, value + 8
  const float4* row;     // [count], x: the row's scale
  const half* embed;     // [vocab, 256]
  const float4* token;   // [vocab]: se, 1 / se, unused, sum of e8
  const int64_t *anchor, *key, *positions;  // [1], [1], [5]
  const float* temperature;                 // [1], above 0
  const int32_t* slot;                      // [1]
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
  float2* part;                             // [kLaws, chunks]
  int32_t *arrived, *state;                 // zero between launches; [4]: kept, how, rounds with a foreign guess, unused
  float* norm;                              // [2]: log sums of the last row's p and q
  int4* best;                               // [chunks]
  int64_t* tokens;                          // [width]
  int32_t* kept;                            // [1], tokens written this round
};
}  // namespace emc

namespace {
using namespace emc;
constexpr float kLow = -INFINITY;
constexpr int kNoId = 0x7fffffff;
enum How : int32_t { kPlain, kRest, kGiven };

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
      while (w.x == kNone || w.y == kNone || w.z == kNone || w.w == kNone) look(from, own), w = get_packet(from);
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
  const float temperature = *a.temperature * a.scale, scale = live ? a.row[v].x : 0.f;
  const int slot = *a.slot;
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
      best = better(best, {score / temperature + keyed_noise(row_seed(*a.key, a.positions[s]), uint32_t(a.start + v)), a.start + v});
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
        drawn[0] = id, drawn[1] = a.positions[s];
        a.tokens[s] = id == a.dead ? 0 : id;
        for (int i = n; i < kGuesses; ++i) a.tokens[i] = a.dead;
        token = id;
        *a.arrived = 0;
        flag[1] = id;
        __threadfence();
        flag[0] = int(begin + s + 1);
      }
    } else if (s + 1 < kGuesses && !t) {
      while (uint32_t(flag[0]) != begin + s + 1) look();
      __threadfence();
      token = flag[1];
    }
    __syncthreads();
  }
}

constexpr int kSpan = 2048, kThreads = 256, kEach = kSpan / kThreads, kWarps = kThreads / 32;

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
  const int64_t* const drawn = a.drawn + a.slot * kGuesses * 2;
  uint4 own = make_uint4(0u, 0u, 0u, 0u);
  if (t < laws) {
    const float2* const mine = a.part + t * chunks;
    m = kLow, s = 0.f;
#pragma unroll 1
    for (int c = 0; c < chunks; ++c) m = fmaxf(m, __ldcg(mine + c).x);
#pragma unroll 1
    for (int c = 0; c < chunks; ++c) {
      const float2 one = __ldcg(mine + c);
      if (one.x > kLow) s += one.y * expf(one.x - m);
    }
    const int guess = t < a.rows ? t : t - a.rows;  // row t of p judges guess t
    float here = kLow;
    if (guess < a.rows - 1) {
      const int64_t v = drawn[2 * guess] - a.start;
      if (v >= 0 && v < a.count) here = value(t, int(v));
    }
    own = make_uint4(__float_as_uint(m), __float_as_uint(s), __float_as_uint(here), 0u);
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
  }
  __syncthreads();
  if (!t) {
    int kept = 0;
    How how = kPlain;
#pragma unroll 1
    for (; kept < a.rows - 1; ++kept) {
      const int shown = a.drafts[kept + 1];
      if (shown == a.dead) break;  // not worth its experts: nobody computed the row behind it
      const int64_t id = drawn[2 * kept], place = a.positions[kept] + 1;
      const bool odd = id == a.dead;  // the drafter drew the placeholder itself; the round was shown 0
      if (drawn[2 * kept + 1] != place || shown != (odd ? 0 : id)) {
        a.state[2] += 1;  // a guess that is not the drafter's draw: its law is not known, so it is not used
        break;
      }
#ifdef BREAK_SHARED_NOISE
      const float u = uniform(row_seed(*a.key, place), uint32_t(id));
#else
      const float u = uniform(row_seed(*a.key ^ kAcceptKey, place), 0u);
#endif
      if (!(u < expf(at[kept] - at[a.rows + kept]))) {
        how = kRest;
        break;
      }
      if (odd) {
        how = kGiven;
        break;
      }
    }
    a.state[0] = kept, a.state[1] = how;
    a.norm[0] = total[kept], a.norm[1] = how == kRest ? total[a.rows + kept] : 0.f;
  }
}

__global__ void __launch_bounds__(kThreads, 2) last_kernel(const __grid_constant__ Check a) {
  __shared__ Best part[2][kWarps];
  __shared__ uint4 got[kCards][kLaws];
  __shared__ int turn;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, chunks = gridDim.x;
  const int row = a.state[0], how = a.state[1];
  const float heat = *a.temperature, sum_p = a.norm[0], sum_q = a.norm[1];
  const uint32_t seed = row_seed(*a.key ^ kLastKey, a.positions[row] + 1);
  const half* const p = a.logits + size_t(row) * a.stride;
  const float* const q = a.score + (size_t(a.slot) * kGuesses + row) * a.pitch;
  Best rest{kLow, kNoId}, plain{kLow, kNoId};
#pragma unroll
  for (int i = 0; i < kEach; ++i) {
    const int v = blockIdx.x * kSpan + i * kThreads + t;
    if (v >= a.count) break;
    const float lp = __half2float(p[v]) / heat - sum_p, noise = keyed_noise(seed, uint32_t(a.start + v));
    plain = better(plain, {lp + noise, a.start + v});
    if (how == kRest) {
#ifdef BREAK_NO_SUBTRACTION
      const float more = expf(lp);
#else
#ifdef BREAK_OTHER_Q
      const float more = expf(lp) - expf(q[v] / (heat * a.scale) - sum_q + 0.1f);
#else
      const float more = expf(lp) - expf(q[v] / (heat * a.scale) - sum_q);
#endif
#endif
      if (more > 0.f) rest = better(rest, {logf(more) + noise, a.start + v});
    }
  }
  rest = warp_best(rest), plain = warp_best(plain);
  if (!lane) part[0][warp] = rest, part[1][warp] = plain;
  __syncthreads();
  if (!t) {
#pragma unroll
    for (int i = 1; i < kWarps; ++i) rest = better(rest, part[0][i]), plain = better(plain, part[1][i]);
    a.best[blockIdx.x] = {__float_as_int(rest.value), rest.id, __float_as_int(plain.value), plain.id};
    __threadfence();
    turn = atomicAdd(a.arrived, 1);
  }
  __syncthreads();
  if (turn != chunks - 1) return;
  uint4 own = make_uint4(0u, 0u, 0u, 0u);
  if (!t) {
    *a.arrived = 0;
    rest = plain = {kLow, kNoId};
#pragma unroll 1
    for (int c = 0; c < chunks; ++c) {
      const int4 one = __ldcg(a.best + c);
      rest = better(rest, {__int_as_float(one.x), one.y}), plain = better(plain, {__int_as_float(one.z), one.w});
    }
    own = make_uint4(__float_as_uint(rest.value), uint32_t(rest.id), __float_as_uint(plain.value), uint32_t(plain.id));
  }
  gather(a.box, a.rank, own, got, 1);
  __syncthreads();
  if (!t) {
    rest = plain = {kLow, kNoId};
#pragma unroll
    for (int k = 0; k < kCards; ++k) {
      const uint4 w = got[k][0];
      rest = better(rest, {__uint_as_float(w.x), int(w.y)}), plain = better(plain, {__uint_as_float(w.z), int(w.w)});
    }
    // p <= q everywhere to the last bit, yet refused: only rounding can do that, and p is then the law to draw from.
    const int id = how == kGiven ? a.dead : rest.value > kLow ? rest.id : plain.id;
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

extern "C" long long emc_sizes(int what) { return what == 0 ? sizeof(Mail) : what == 1 ? sizeof(Draw) : sizeof(Check); }
// This card's own mailbox, once, before any card writes into it.
extern "C" int emc_open(void* own) {
  auto* box = static_cast<Mail*>(own);
  if (const auto rc = cudaMemset(box->data, 0x7f, sizeof(box->data))) return rc;
  if (const auto rc = cudaMemset(box->epoch, 0, sizeof(box->epoch))) return rc;
  return cudaDeviceSynchronize();
}
extern "C" int emc_draw(const Draw* a, cudaStream_t stream) {
  draw_kernel<<<(a->count + kWide - 1) / kWide, kWide, 0, stream>>>(*a);
  return cudaGetLastError();
}
extern "C" int emc_check(const Check* a, cudaStream_t stream) {
  const int chunks = (a->count + kSpan - 1) / kSpan;
  weigh_kernel<<<(2 * a->rows - 1) * chunks, kThreads, 0, stream>>>(*a);
  last_kernel<<<chunks, kThreads, 0, stream>>>(*a);
  return cudaGetLastError();
}
