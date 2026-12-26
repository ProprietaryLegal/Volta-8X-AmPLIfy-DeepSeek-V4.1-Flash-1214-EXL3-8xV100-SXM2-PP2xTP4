// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_GUESS6: the drafter's last norm, its output head and a round's five guesses in two launches instead of three, without reading the head whole.
//
// look   The last norm, and the normalized rows x [5, 5120] turned into R = 768 numbers each, y = x D (eight bits a weight): the directions in which the
//        head's rows and the drafter's own states lie most (vllm/models/deepseek_v41/guess6.py says how they were found).
// guess  One thread owns one word. First every word's rough base score from y and a table of R four-bit weights a word, 12 MB where the head has 124.
//        Then the five guesses in line, each argmax of score / T + G. A word's score is its base score + the Markov part of the guess before
//        (the 4-bit rows that serve, coupling.cu, tokens.cu). Each block of 752 words takes the rough scores' leaders, one of every 32 words and the best four of
//        those, and gives them the base score of the head's own rows. The other words keep the rough one.
//
// So the law a guess is drawn from, softmax(score / T), is a little different from the drafter's; it is written down whole, word by word, and the check
// (coupling.cu, five.cu) reads it there. The text's law does not depend on it, only how many guesses are kept: on texts the directions have not seen the
// distance between the two laws is 0.40 %, and the greedy guess is another one in 0.26 % of the places that decide.
//
// Words are dealt: word v of a card belongs to block v % blocks, because neighbours in the vocabulary are alike and would meet in one block.
//
// Between two guesses the last block to arrive finds the card's best word, exchanges it with the other three cards and raises the flag that the other
// blocks wait on. So all blocks must be in at once; 43 blocks leave 37 units to anyone else (tokens.cu says why that matters). Each block keeps its words'
// Markov rows in shared memory, 94 KB, and so reads them from the card's memory once a round, not five times. What a round reads once is read evict-first
// (__ldcs), so that it does not push the layers' programs out of the shared cache.
#include <cstdint>

#include "card.h"

namespace g6 {
constexpr int Cards = 4, Rows = 5, Rank = 256, Hidden = 5120, R = 768;
constexpr uint32_t None = 0x7f7f7f7fu;  // "nothing yet": 3.4e38 as a value and no word

struct Mail {
  uint32_t epoch[4];
  uint4 data[2][Cards];
};
struct Look {
  const float *hidden, *norm;  // [5, 5120], [5120]
  const uint4* down;           // [R, 320]: a direction's 5120 signed bytes in line
  const float* unit;           // [R], what one step of a direction's bytes is worth
  const float2* shift_of;      // [5120], norm * (the head's mean row, half the sum of the directions)
  const float* trust_of;       // [5120] or null: the confidence head's first part
  half *x, *y;                 // [5, 5120], [5, R]
  float2* shift;               // [5]: x . mean row, half the sum of y
  float* trust;                // [5]
};
struct Guess {
  Mail* box[Cards];
  int32_t rank, start, count, vocab, dead, pitch;
  float scale, keyed;       // the draft temperature is T * scale; T * keyed for a round that the keyed choice checks
  int64_t fresh;            // 0, or what marks a place whose noise carries the round's start (five.cu)
  const half* y;            // as look left them
  const float2* shift;
  const half* x;
  const uint4* table;       // [blocks, 24 warps, R / 32, 32 lanes]: value + 8 of input k in word k % 32 / 8, bits 4 (k % 8 / 2) + 16 (k % 2)
  const float* size;        // [count]: a word's rough base score = size * sum of (value + 1/2) y + x . mean row
  const uint4* head;        // the head's planes (dense_mv, q5_K): [tiles of 32 words, 160 steps of 32 inputs, 32 lanes], the low four bits
  const uint32_t *high, *step;  // [tiles, 40, 32 lanes, 4 steps]: the fifth bits; a step's scale and least value, FP16 each
  const uint4* code;        // [count, 8], the Markov rows, value + 8
  const float4* row;        // [count], x: the row's scale
  const half* embed;        // [vocab, 256]
  const float4* token;      // [vocab]: se, 1 / se, unused, sum of e8
  const int64_t *anchor, *key, *positions;  // [1], [1], [5]
  const float* temperature;                 // [1]; 0: greedy
  const int32_t* slot;                      // [1]: the request's slot, + Keyed: this round is checked by the keyed choice
  int2* best;                               // [blocks]
  int32_t *arrived, *flag;                  // zero between launches; [2], free running
  int64_t* tokens;                          // [5], what the next round is given
  float* score;                             // [slots, 5, pitch] or null
  int64_t* drawn;                           // [slots, 5, 2] or null: the word drawn and its place
  float* trust;                             // [10] or null: look's part, the whole
  const float *trust_embed, *row_cost;      // [256], [1]
};
}  // namespace g6

namespace {
using namespace g6;
constexpr float Low = -INFINITY;
constexpr int NoId = 0x7fffffff, Keyed = 1 << 16;

struct Best {
  float value;
  int id;
};
// Largest value, lowest id on a tie: torch.argmax's order.
__device__ __forceinline__ bool ahead(Best a, Best b) { return a.value > b.value || (a.value == b.value && a.id < b.id); }
__device__ __forceinline__ Best better(Best a, Best b) { return ahead(b, a) ? b : a; }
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
__device__ __forceinline__ half2 pair(uint32_t v) { return __halves2half2(__ushort_as_half(uint16_t(v)), __ushort_as_half(uint16_t(v >> 16))); }
__device__ __forceinline__ uint32_t bits(half2 h) { return uint32_t(__half_as_ushort(h.x)) | uint32_t(__half_as_ushort(h.y)) << 16; }
__device__ __forceinline__ half2 twice(uint16_t v) { return __halves2half2(__ushort_as_half(v), __ushort_as_half(v)); }

// The engine's keyed draws (vllm/v1/spec_decode/coupled_draw.py) on 32-bit lanes, and five.cu's seed of a round.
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
__device__ __forceinline__ uint32_t round_seed(int64_t key, int64_t start, int s) { return mix32(row_seed(key, start) + 0x9E3779B9u * uint32_t(s + 1)); }
__device__ __forceinline__ float keyed_noise(uint32_t seed, uint32_t token) {
  const uint32_t h = mix32(mix32(seed ^ token) ^ (seed + 0x6A09E667u));
  return -logf(-logf((float(h >> 9) + 0.5f) * (1.0f / 8388608.0f)));
}

constexpr int IdBits = 20, IdMask = (1 << IdBits) - 1;
// How many guesses are worth a row: coupling.cu's rule.
__device__ __forceinline__ int worth(const float* trust, float cost) {
  if (cost < 0.f) return Rows;  // this request's guesses are checked elsewhere
  float chain = 1.f, tokens = 1.f, best = 1.f / (1.f - Rows * cost);
  int n = 0;
  for (; n < Rows; ++n) {
    chain /= 1.f + expf(-trust[n]);
    tokens += chain;
    const float rate = tokens / (1.f - (Rows - 1 - n) * cost);
    if (!(rate > best)) break;
    best = rate;
  }
  return n;
}

// ---- look: blocks 0 to 63 make twelve outputs of all five rows each, five blocks more norm a row each
constexpr int Outs = 12, Turns = R / Outs, Each = 16, Lookers = Hidden / Each, LookWarps = Lookers / 32;

// Two lanes that differ in bit N / 2 share 2 N sums: each adds and keeps one half of them.
template <int N>
__device__ __forceinline__ void fold(float (&sum)[64], int lane) {
  const bool upper = lane & (N / 2);
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const float keep = upper ? sum[i + N] : sum[i], give = upper ? sum[i] : sum[i + N];
    sum[i] = keep + __shfl_xor_sync(~0u, give, N / 2);
  }
}

__global__ void __launch_bounds__(Lookers, 1) look_kernel(const __grid_constant__ Look a) {
  __shared__ float part[LookWarps][64], fifth[LookWarps], total[65];
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, b = blockIdx.x;
  const float eps = 1e-20f;
  float n[Each];
#pragma unroll
  for (int i = 0; i < Each; ++i) n[i] = __ldg(a.norm + t * Each + i);
  if (b >= Turns) {
    const int row = b - Turns;
    float v[Each], sum[4] = {};
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      const float2 to = __ldg(a.shift_of + t * Each + i);
      v[i] = __ldg(a.hidden + row * Hidden + t * Each + i);
      sum[0] = fmaf(v[i], v[i], sum[0]), sum[1] = fmaf(v[i], to.x, sum[1]), sum[2] = fmaf(v[i], to.y, sum[2]);
      if (a.trust_of) sum[3] = fmaf(v[i], __ldg(a.trust_of + t * Each + i), sum[3]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float z = warp_sum(sum[i]);
      if (!lane) part[warp][i] = z;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sum[i] = 0.f;
#pragma unroll
      for (int w = 0; w < LookWarps; ++w) sum[i] += part[w][i];
    }
    const float r = rsqrtf(sum[0] / Hidden + eps);
#pragma unroll
    for (int i = 0; i < Each; ++i) a.x[row * Hidden + t * Each + i] = __float2half_rn(v[i] * r * n[i]);
    if (!t) {
      a.shift[row] = {r * sum[1], r * sum[2]};
      if (a.trust_of) a.trust[row] = sum[3];
    }
    return;
  }
  float v[Rows][Each], sum[64] = {};
  float square = 0.f;
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      v[r][i] = __ldg(a.hidden + r * Hidden + t * Each + i);
      s = fmaf(v[r][i], v[r][i], s);
      v[r][i] *= n[i];
    }
    if (r < 4) sum[60 + r] = s;
    else square = s;
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const uint4 w = __ldcs(a.down + (b * Outs + o) * Lookers + t);
    const uint32_t c[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      // 2^23 + byte + 128, less 2^23 + 128
      const float d = __uint_as_float(0x4b000000u | (((c[i >> 2] >> (i & 3) * 8) & 0xffu) ^ 0x80u)) - 8388736.f;
#pragma unroll
      for (int r = 0; r < Rows; ++r) sum[o * Rows + r] = fmaf(d, v[r][i], sum[o * Rows + r]);
    }
  }
  // Each lane ends with the warp's sums 2 lane and 2 lane + 1.
  fold<32>(sum, lane), fold<16>(sum, lane), fold<8>(sum, lane), fold<4>(sum, lane), fold<2>(sum, lane);
  square = warp_sum(square);
  part[warp][2 * lane] = sum[0], part[warp][2 * lane + 1] = sum[1];
  if (!lane) fifth[warp] = square;
  __syncthreads();
  if (t < 65) {
    float z = 0.f;
#pragma unroll
    for (int w = 0; w < LookWarps; ++w) z += t < 64 ? part[w][t] : fifth[w];
    total[t] = z;
  }
  __syncthreads();
  if (t < Outs * Rows) {
    const int out = b * Outs + t / Rows, r = t % Rows;
    a.y[r * R + out] = __float2half_rn(total[t] * __ldg(a.unit + out) * rsqrtf(total[60 + r] / Hidden + eps));
  }
}

// ---- guess
constexpr int Wide = 768, Warps = Wide / 32, Places = 752, Steps = R / 32;
constexpr int Leaders = 4, Pieces = Hidden / 32, PieceWarps = Pieces / 32;  // a leader's exact score: 160 threads, 32 inputs each

struct Room {
  uint4 code[Rank / 32][Places];
  union { signed char byte[Rank]; int word[Rank / 4]; } e8;
  Best part[Warps];
  float exact[Leaders * PieceWarps], sure[Rank / 32];
  uint4 got[Cards];
  int leader[Leaders];
  int token, turn;
  uint32_t begin, epoch;
};
static_assert(sizeof(Room) <= 96 << 10, "a unit's shared memory");

// The four cards' packets, without a collective (two epochs, one writer a slot, a reserved word for "nothing yet"). Every thread of the block calls.
__device__ __forceinline__ void gather(Mail* const* box, int rank, uint32_t epoch, uint4 own, uint4* got) {
  const bool first = !threadIdx.x;
  __syncthreads();
  if (first) {
#pragma unroll
    for (int k = 0; k < Cards; ++k)
      if (k != rank) put_packet(&box[k]->data[epoch][rank], own);
    got[rank] = own;
#pragma unroll
    for (int k = 0; k < Cards; ++k) {
      if (k == rank) continue;
      uint4* const from = &box[rank]->data[epoch][k];
      uint4 w = get_packet(from);
      for (const long long since = now(); w.x == None || w.y == None || w.z == None || w.w == None; w = get_packet(from)) look(since, from, own);
      put_packet(from, make_uint4(None, None, None, None));
      got[k] = w;
    }
    box[rank]->epoch[0] = epoch ^ 1u;
  }
  __syncthreads();
}

__global__ void __launch_bounds__(Wide, 1) guess_kernel(const __grid_constant__ Guess a) {
  ROOM(Room, m);
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, b = blockIdx.x, blocks = gridDim.x;
  const int v = t * blocks + b;
  const bool live = t < Places && v < a.count;
  volatile int* const flag = a.flag;
  const float given = *a.temperature;
  const bool noisy = given > 0.f, fresh = a.fresh && *a.slot < Keyed;
  const int slot = *a.slot & (Keyed - 1);
  const float temperature = noisy ? given * (a.fresh && !fresh ? a.keyed : a.scale) : 1.f, scale = live ? a.row[v].x : 0.f;
  if (!t) {
    // Both before this block's first arrival, so before anyone can change them.
    m.begin = uint32_t(flag[0]);
    m.epoch = a.box[a.rank]->epoch[0];
    const int64_t first = *a.anchor;
    m.token = int(first < 0 ? 0 : first >= a.vocab ? a.vocab - 1 : first);
  }
  {  // Four words' rows a step, each a line of 128 bytes that eight neighbouring lanes ask for together: a lane with a line of its own took five times as long.
    constexpr int Parts = Rank / 32;
    uint4 code[Parts];
#pragma unroll
    for (int i = 0; i < Parts; ++i) {
      const int word = (warp * 32 + i * (32 / Parts) + lane / Parts) * blocks + b;
      code[i] = word < a.count ? __ldcs(a.code + size_t(word) * Parts + lane % Parts) : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int i = 0; i < Parts; ++i) {
      const int place = warp * 32 + i * (32 / Parts) + lane / Parts;
      if (place < Places) m.code[lane % Parts][place] = code[i];
    }
  }

  // The rough base scores of this warp's 32 words for five rows (of the eight a tensor-core step takes; three are zero).
  float sum[8] = {}, base[Rows], noise[Rows];
  {
    const int own = (lane & 3) + 4 * (lane >> 4);
    const uint4* const from = a.table + (size_t(b * Warps + warp) * Steps) * 32 + lane;
    const uint4* const y = reinterpret_cast<const uint4*>(a.y + own * R);
    const half2 less = twice(0x6408);  // 1024 + nibble, less 1032
    uint4 here = __ldcs(from), next = __ldcs(from + 32);
#pragma unroll 1
    for (int st = 0; st < Steps; ++st) {
      const uint32_t c[4] = {here.x, here.y, here.z, here.w};
      here = next;
      if (st + 2 < Steps) next = __ldcs(from + (st + 2) * 32);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 f = own < Rows ? __ldg(y + st * 4 + i) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = bits(__hsub2(pair(((c[i] >> 4 * j) & 0x000f000fu) | 0x64006400u), less));
        MMA(sum, f.x, f.y, w[0], w[1]);
        MMA(sum, f.z, f.w, w[2], w[3]);
      }
    }
    const float size = live ? a.size[v] : 0.f;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      // Row r of this lane's own word: which lane of the four quads holds it, in which of four registers.
      const int at = (r & 1) | (lane & 14) | (r >> 2) << 4;
      const float z0 = __shfl_sync(~0u, sum[r & 2], at), z1 = __shfl_sync(~0u, sum[(r & 2) | 1], at);
      const float z4 = __shfl_sync(~0u, sum[(r & 2) | 4], at), z5 = __shfl_sync(~0u, sum[(r & 2) | 5], at);
      const float2 shift = a.shift[r];
      base[r] = live ? size * ((lane & 16 ? lane & 1 ? z5 : z4 : lane & 1 ? z1 : z0) + shift.y) + shift.x : Low;
      noise[r] = noisy && live ? keyed_noise(fresh ? round_seed(*a.key, a.positions[0], r) : row_seed(*a.key, a.positions[r]), uint32_t(a.start + v)) : 0.f;
    }
  }

#pragma unroll 1
  for (int s = 0; s < Rows; ++s) {
    __syncthreads();
    if (t < Leaders) m.leader[t] = Wide;  // nobody: with scores that are no numbers fewer than four come forward, and this names no address
    const float4 prev = a.token[m.token];
    float e = 0.f;
    if (t < Rank) {
      e = __half2float(a.embed[int64_t(m.token) * Rank + t]);
      m.e8.byte[t] = static_cast<signed char>(__float2int_rn(e * prev.y));
    }
    __syncthreads();
    float markov = 0.f;
    if (live) {
      int dots = 0;
#pragma unroll
      for (int i = 0; i < Rank / 32; ++i) {
        const uint4 q = m.code[i][t];
        const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          dots = dot4(w[j] & 0x0f0f0f0fu, m.e8.word[8 * i + 2 * j], dots);
          dots = dot4((w[j] >> 4) & 0x0f0f0f0fu, m.e8.word[8 * i + 2 * j + 1], dots);
        }
      }
      markov = scale * prev.x * float(dots - 8 * __float2int_rn(prev.w));  // the nibbles are value + 8
    }
    // The leaders: the best rough score of each warp, and the best four of those.
    const Best top = warp_best(live ? Best{base[s] + markov, t} : Best{Low, NoId});
    if (!lane) m.part[warp] = top;
    __syncthreads();
    if (t < Warps) {
      const Best mine = m.part[t];
      int before = 0;
#pragma unroll
      for (int i = 0; i < Warps; ++i) before += ahead(m.part[i], mine) || (m.part[i].id == mine.id && i < t);
      if (before < Leaders) m.leader[before] = mine.id;
    }
    __syncthreads();
    if (t < Leaders * Pieces) {
      const int place = m.leader[t / Pieces], piece = t % Pieces;
      uint4 q = make_uint4(0u, 0u, 0u, 0u), x[4] = {q, q, q, q};
      uint32_t high = 0u, step = 0u;
      if (place < Places) {
        const int word = place * blocks + b, tile = word >> 5, column = word & 31;
        const int at = (column & 3) | (column >> 3) << 2 | (column & 4) << 2;  // the lane that holds this word in the head's planes
        q = __ldcs(a.head + (size_t(tile) * Pieces + piece) * 32 + at);
        const size_t group = ((size_t(tile) * (Pieces / 4) + (piece >> 2)) * 32 + at) * 4 + (piece & 3);
        high = __ldg(a.high + group), step = __ldg(a.step + group);
        const uint4* const from = reinterpret_cast<const uint4*>(a.x + s * Hidden) + piece * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = __ldg(from + i);
      }
      const uint32_t c[4] = {q.x, q.y, q.z, q.w};
      const half2 worth_ = twice(uint16_t(step)), least = twice(uint16_t(step >> 16)), less = twice(0x6400);
      float dot[8] = {};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t whole = ((c[i] >> 4 * j) & 0x000f000fu) | ((high >> (4 * i + j)) & 0x00010001u) << 4;
          w[j] = bits(__hfma2(__hsub2(pair(whole | 0x64006400u), less), worth_, least));  // the head's weight, as dense_mv makes it
        }
        MMA(dot, x[i].x, x[i].y, w[0], w[1]);
        MMA(dot, x[i].z, x[i].w, w[2], w[3]);
      }
      // Of the eight by eight products a quad makes, a lane wants its own row with its own column, and holds it.
      const float own = lane & 16 ? lane & 2 ? lane & 1 ? dot[7] : dot[6] : lane & 1 ? dot[5] : dot[4] : lane & 2 ? lane & 1 ? dot[3] : dot[2] : lane & 1 ? dot[1] : dot[0];
      const float all = warp_sum(own);
      if (!lane) m.exact[warp] = all;
    }
    __syncthreads();
    Best best{Low, NoId};
    if (live) {
      float score = base[s];
#pragma unroll
      for (int i = 0; i < Leaders; ++i)
        if (m.leader[i] == t) {
          score = m.exact[i * PieceWarps];
#pragma unroll
          for (int w = 1; w < PieceWarps; ++w) score += m.exact[i * PieceWarps + w];
        }
      score += markov;
      if (a.score) a.score[(size_t(slot) * Rows + s) * a.pitch + v] = score;
      best = better(best, {score / temperature + noise[s], a.start + v});
    }
    best = warp_best(best);
    if (!lane) m.part[warp] = best;
    __syncthreads();
    if (!t) {
      best = m.part[0];
#pragma unroll
      for (int i = 1; i < Warps; ++i) best = better(best, m.part[i]);
      a.best[b] = {__float_as_int(best.value), best.id};
      __threadfence();
      m.turn = atomicAdd(a.arrived, 1);
    }
    __syncthreads();
    if (m.turn == blocks - 1) {
      best = {Low, NoId};
#pragma unroll 1
      for (int i = t; i < blocks; i += Wide) {
        const int2 one = __ldcg(a.best + i);
        best = better(best, {__int_as_float(one.x), one.y});
      }
      best = warp_best(best);
      const float sure = warp_sum(a.trust && t < Rank ? e * a.trust_embed[t] : 0.f);
      if (!lane) {
        m.part[warp] = best;
        if (warp < Rank / 32) m.sure[warp] = sure;
      }
      __syncthreads();
      uint4 own = make_uint4(0u, 0u, 0u, 0u);
      if (!t) {
#pragma unroll
        for (int i = 1; i < Warps; ++i) best = better(best, m.part[i]);
        if (a.trust) {
          float chance = m.sure[0];
#pragma unroll
          for (int i = 1; i < Rank / 32; ++i) chance += m.sure[i];
          float* const all = a.trust + Rows;  // the last block is another one each time
          all[s] = chance + a.trust[s];
          // The winner's count goes with its id, so the four cards cannot disagree.
          if (s == Rows - 1) best.id = (best.id & IdMask) | worth(all, *a.row_cost) << IdBits;
        }
        own = make_uint4(__float_as_uint(best.value), uint32_t(best.id), 0u, 0u);
      }
      gather(a.box, a.rank, (m.epoch + s) & 1u, own, m.got);
      if (!t) {
        best = {__uint_as_float(m.got[0].x), int(m.got[0].y)};
#pragma unroll
        for (int k = 1; k < Cards; ++k) best = better(best, {__uint_as_float(m.got[k].x), int(m.got[k].y)});
        int id = best.id, n = Rows;
        if (a.trust) {
          if (s == Rows - 1) n = id >> IdBits;
          id &= IdMask;
        }
        id = min(id, a.vocab - 1);  // no number at all in the scores
        if (a.drawn) {
          int64_t* const drawn = a.drawn + (slot * Rows + s) * 2;
          drawn[0] = id, drawn[1] = a.positions[s] + (fresh ? a.fresh : 0);
        }
        a.tokens[s] = (a.trust || a.drawn) && id == a.dead ? 0 : id;  // the placeholder itself is not shown to the target
        for (int i = n; i < Rows; ++i) a.tokens[i] = a.dead;
        m.token = id;
        *a.arrived = 0;
        flag[1] = id;
        __threadfence();
        flag[0] = int(m.begin + s + 1);
      }
    } else if (s + 1 < Rows && !t) {
      for (const long long since = now(); uint32_t(flag[0]) != m.begin + s + 1;) look(since);
      __threadfence();
      m.token = flag[1];
    }
  }
}
}  // namespace

extern "C" long long guess6_sizes(int what) { return what == 0 ? sizeof(Mail) : what == 1 ? sizeof(Look) : sizeof(Guess); }
// This card's own mailbox, once, before any card writes into it.
extern "C" int guess6_open(void* own) {
  auto* box = static_cast<Mail*>(own);
  if (const auto rc = cudaMemset(box->data, 0x7f, sizeof(box->data))) return rc;
  if (const auto rc = cudaMemset(box->epoch, 0, sizeof(box->epoch))) return rc;
  if (const auto rc = cudaFuncSetAttribute(guess_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Room))) return rc;
  return cudaDeviceSynchronize();
}
extern "C" int guess6_look(const Look* a, cudaStream_t stream) {
  look_kernel<<<Turns + Rows, Lookers, 0, stream>>>(*a);
  return cudaGetLastError();
}
extern "C" int guess6_draw(const Guess* a, cudaStream_t stream) {
  guess_kernel<<<(a->count + Places - 1) / Places, Wide, sizeof(Room), stream>>>(*a);
  return cudaGetLastError();
}
