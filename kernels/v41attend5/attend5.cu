// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_DRAFT_ATTEND5: the attention of a layer of the V4.1 drafter in one launch, from the half's normalized input to wo_b's output. v41dk23 does it in
// seven (dense8, prepare, a comparison, dense8, draft_attend, dense8 twice), and between two launches the card runs empty and fills again.
//
// 64 blocks stay from the first multiply to the last and wait for each other five times. That leaves 16 units to anyone else, so a block of another launch
// that waits for something never keeps one of these out. The four multiplies are the same one: 1,280 warps share a phase's steps of 32 inputs as evenly as
// its tiles allow, eight a warp, where dense8 has eight to thirty.
//
// The rounding points are dense8.cuh's, prepare's and attend.cu's. The order of a sum is not everywhere: an output's 160, 40, 128 or 64 steps are cut into 20, 5, 20 or 6
// parts instead of 16, 8, 16 or 8, and the query's square sum is taken in another order. So the last bit can differ, never the text: the target checks every guess.
//
// Weights: block FP8 as draft_chain.pack_dense8 lays it: [tile of 32 outputs][16 inputs][lane 32] x 16 codes and a scale byte for each 32 x 32 block. A code
// becomes binary16 by moving bits, its value times 2^-8; the block's scale is a power of two and moves the FP32 sum instead (dense8.cuh tells it whole).
#include "card.h"

namespace {
constexpr int Hidden = 5120, Rows = 5, Heads = 16, Dim = 512, Context = 128, Low = 1280, Wide = Heads * Dim, Mid = 2048, Turned = 64;
constexpr int Blocks = 64, Warps = 20, Threads = Warps * 32, Most = 5;  // Most: tiles of a block in a phase, at most
// The attention proper: 40 blocks, each a row, eight heads and a group of 128 of the 512 dimensions, whose keys it holds itself.
constexpr int Group = 128, Groups = Dim / Group, Seekers = Rows * 2 * Groups, Keys = Context + 8, KeyWarps = 5, Slots = KeyWarps * 32, Halves = 2;
constexpr float Eps = 1.0e-20f;
static_assert(Slots >= Keys && Keys >= Context + Rows && Seekers <= Blocks);

struct Dense {
  const uint4* w;
  const uint8_t* scale;
};
struct Args {
  Dense wq_a, wkv, wq_b, wo_a[2], wo_b;
  const half* x;                  // [5, 5120]
  const float *q_norm, *k_norm;   // [1280], [512]
  const int64_t *positions, *slots;  // [5]; a row whose slot is negative has no key and no answer
  const float* rope;              // [length, 64] cosines and sines, then the 32 frequencies
  const half* cache;              // [pages, block, 512], a page every `stride` values
  const int* table;               // the page of each `block` positions, negative: none
  const float* sink;              // [16]
  half *qa, *kv, *keys, *q, *seen, *low, *out;  // [5, 1280 / 512 / 512 / 8192 / 8192 / 2048 / 5120]; all but `out` are work space
  float *turn, *scores;           // work space: [5, 64], a row's cosines and sines; [5, 16 heads, 4 groups, 160 keys], a group's share of the scores
  unsigned* arrived;              // [1], counts the blocks' arrivals, 320 a launch: needs no reset
  int64_t stride, length;
  int block;
};

struct Scores {
  half key[Keys][Group];
  union {
    struct {
      half query[8][Group];
      float part[Halves][8][Slots];
    };
    struct {
      half prob[8][Slots];
      float share[8][KeyWarps], peak[Group / 32][8], turn[Turned];
    };
  };
  bool known[Slots];  // false: no key, or one the drafter may not look at
};
struct Norms {
  float square[Rows + 1][Warps], most[2][4];
};
struct Sums {
  half own[Rows][Low];  // the normalized query latent, each block its own copy, for the second multiply
  float2 part[Warps][Rows][16];
  Norms norms;  // not in the room of `part`: the second multiply writes there while others still read these
};
union Room {  // the scores come after the second multiply and are gone before the third
  Sums sums;
  Scores scores;
};
static_assert(sizeof(Room) <= 48 << 10);

__device__ __forceinline__ float2 halves(uint32_t bits) {
  return make_float2(__half2float(__ushort_as_half(uint16_t(bits))), __half2float(__ushort_as_half(uint16_t(bits >> 16))));
}
__device__ __forceinline__ uint32_t rounded(float2 v) {
  return uint32_t(__half_as_ushort(__float2half_rn(v.x))) | uint32_t(__half_as_ushort(__float2half_rn(v.y))) << 16;
}
__device__ __forceinline__ float2 rotate(float2 v, float c, float s) {
  return make_float2(__fsub_rn(__fmul_rn(v.x, c), __fmul_rn(v.y, s)), __fadd_rn(__fmul_rn(v.x, s), __fmul_rn(v.y, c)));
}
// The E4M3 round trip of attend.cu: adding and taking away a power of two with the step's size rounds to the step, ties to even.
__device__ __forceinline__ int trip_exponent(float most) {
  return ((__float_as_int(__fmul_rn(fmaxf(most, 1.0e-4f), 1.0f / 448.0f)) + 0x7fffff) & 0x7f800000) - (6 << 23);
}
__device__ __forceinline__ float trip(float x, int lowest) {
  const float a = fabsf(x), bias = __int_as_float(max(__float_as_int(a) & 0x7f800000, lowest) + (20 << 23));
  return copysignf(__fsub_rn(__fadd_rn(a, bias), bias), x);
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = __fadd_rn(x, __shfl_xor_sync(~0u, x, i));
  return x;
}
__device__ __forceinline__ float warp_most(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = fmaxf(x, __shfl_xor_sync(~0u, x, i));
  return x;
}

// Every block has come this far, and what each wrote is there for all.
__device__ __forceinline__ void all_here(const Args& a) {
  __threadfence();
  __syncthreads();
  if (!threadIdx.x) {
    const unsigned until = (atomicAdd(a.arrived, 1u) / Blocks + 1u) * Blocks;
    for (const long long since = now(); int(*static_cast<volatile unsigned*>(a.arrived) - until) < 0;) look(since);
    __threadfence();
  }
  __syncthreads();
}

// The phases of the multiply: how many tiles, tiles a block, warps a tile, steps of 32 inputs.
struct Phase {
  int tiles, each, warps, steps;
};
__constant__ const Phase phases[4] = {{(Low + Dim) / 32, 1, 20, Hidden / 32}, {Wide / 32, 4, 5, Low / 32}, {Mid / 32, 1, 20, Wide / 2 / 32}, {Hidden / 32, 3, 6, Mid / 32}};
struct Part {
  Dense m;
  const half* x;
  half* y;
  int x_line, y_line, tile;
};
__device__ __forceinline__ Part part_of(const Args& a, const half* own, int p, int tile) {
  constexpr int Half = Mid / 2 / 32;
  if (p == 0 && tile < Low / 32) return {a.wq_a, a.x, a.qa, Hidden, Low, tile};
  if (p == 0) return {a.wkv, a.x, a.kv, Hidden, Dim, tile - Low / 32};
  if (p == 1) return {a.wq_b, own, a.q, Low, Wide, tile};
  if (p == 2) return {a.wo_a[tile / Half], a.seen + tile / Half * (Wide / 2), a.low + tile / Half * (Mid / 2), Wide, Mid, tile % Half};
  return {a.wo_b, a.low, a.out, Mid, Hidden, tile};
}

// Bytes 0 and 2 hold one pair of neighbouring inputs, bytes 1 and 3 the next one.
__device__ __forceinline__ void pairs(uint32_t w, uint32_t& lo, uint32_t& hi) {
  lo = ((w & 0x007f007fu) << 7) | ((w << 8) & 0x80008000u);
  hi = ((w & 0x7f007f00u) >> 1) | (w & 0x80008000u);
}
struct Step {
  uint4 w[2], x[4];
  int unit;
};

__device__ __forceinline__ void multiply(const Args& a, Sums& room, int p) {
  const int t = own_thread(), lane = t & 31, warp = t >> 5;
  const Phase& f = phases[p];
  const int first = own_block() * f.each;
  {
    const int nth = warp / f.warps, w = warp % f.warps, tile = first + nth, row = (lane & 3) + (lane >> 4) * 4;
    if (nth < f.each && tile < f.tiles) {
      const Part m = part_of(a, room.own[0], p, tile);
      const int from = w * f.steps / f.warps, to = (w + 1) * f.steps / f.warps;
      const uint4* wp = m.m.w + size_t(m.tile) * (f.steps * 2) * 32 + lane;
      const uint8_t* sp = m.m.scale + m.tile * f.steps;
      const uint4* xp = reinterpret_cast<const uint4*>(m.x + row * m.x_line);
      const auto fetch = [&](Step& s, int j) {
        s.unit = __ldg(sp + j);
#pragma unroll
        for (int i = 0; i < 2; ++i) s.w[i] = __ldcs(wp + (j * 2 + i) * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) s.x[i] = row < Rows ? xp[j * 4 + i] : make_uint4(0u, 0u, 0u, 0u);
      };
      float c[8] = {};
      Step here, next;
      fetch(here, from);
      int unit = here.unit;
#pragma unroll 1
      for (int j = from; j < to; ++j) {
        if (j + 1 < to) fetch(next, j + 1);  // is on its way while this step is multiplied
        const float move = __uint_as_float(uint32_t(127 + unit - here.unit) << 23);
        unit = here.unit;
#pragma unroll
        for (int i = 0; i < 8; ++i) c[i] = __fmul_rn(c[i], move);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const uint32_t q[4] = {here.w[i].x, here.w[i].y, here.w[i].z, here.w[i].w};
          const uint4 x0 = here.x[2 * i], x1 = here.x[2 * i + 1];
          const uint32_t x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            uint32_t lo, hi;
            pairs(q[k], lo, hi);
            MMA(c, x[2 * k], x[2 * k + 1], lo, hi);
          }
        }
        here = next;
      }
      const float last = __uint_as_float(uint32_t(unit + 8) << 23);
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int r = (lane & 1) + (i & 2) + (lane >> 4) * 4, pair = (lane & 12) + (lane & 2) / 2 + (i >> 2) * 2;
        if (r < Rows) room.part[warp][r][pair] = make_float2(__fmul_rn(c[i], last), __fmul_rn(c[i + 1], last));
      }
    }
  }
  __syncthreads();
  const int nth = t / (Rows * 16), row = t / 16 % Rows, pair = t % 16, tile = first + nth;
  if (nth < f.each && tile < f.tiles) {
    const Part m = part_of(a, room.own[0], p, tile);
    float2 v = room.part[nth * f.warps][row][pair];
#pragma unroll 1
    for (int w = 1; w < f.warps; ++w) {
      const float2 u = room.part[nth * f.warps + w][row][pair];
      v.x = __fadd_rn(v.x, u.x), v.y = __fadd_rn(v.y, u.y);
    }
    reinterpret_cast<uint32_t*>(m.y + row * m.y_line)[m.tile * 16 + pair] = rounded(v);
  }
}

// The query latent's norm, every block for itself. Blocks 0 to 4 beside it a row's key: norm, rotation, round trip.
__device__ __forceinline__ void prepare(const Args& a, Room& room) {
  const int t = own_thread(), warp = t >> 5, lane = t & 31, b = own_block();
  const bool key = b < Rows && t < Dim / 4;
  Norms& n = room.sums.norms;
  float2 v[Rows], k[2] = {};
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    v[r] = halves(__ldcg(reinterpret_cast<const uint32_t*>(a.qa + r * Low) + t));
    const float s = warp_sum(__fadd_rn(__fmul_rn(v[r].x, v[r].x), __fmul_rn(v[r].y, v[r].y)));
    if (!lane) n.square[r][warp] = s;
  }
  if (key) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      k[i] = halves(__ldcg(reinterpret_cast<const uint32_t*>(a.kv + b * Dim) + t + i * 128));
      s = __fadd_rn(s, __fadd_rn(__fmul_rn(k[i].x, k[i].x), __fmul_rn(k[i].y, k[i].y)));
    }
    s = warp_sum(s);
    if (!lane) n.square[Rows][warp] = s;
  }
  __syncthreads();
  const float2 w = __ldg(reinterpret_cast<const float2*>(a.q_norm) + t);
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    float s = n.square[r][0];
#pragma unroll
    for (int i = 1; i < Warps; ++i) s = __fadd_rn(s, n.square[r][i]);
    const float inv = rsqrt_ftz(__fadd_rn(s / float(Low), Eps));
    reinterpret_cast<uint32_t*>(room.sums.own[r])[t] = rounded(make_float2(__fmul_rn(__fmul_rn(v[r].x, inv), w.x), __fmul_rn(__fmul_rn(v[r].y, inv), w.y)));
  }
  if (key) {
    const float s = __fadd_rn(__fadd_rn(n.square[Rows][0], n.square[Rows][2]), __fadd_rn(n.square[Rows][1], n.square[Rows][3]));
    const float inv = rsqrt_ftz(__fadd_rn(s / float(Dim), Eps));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float2 u = __ldg(reinterpret_cast<const float2*>(a.k_norm) + t + i * 128);
      k[i] = halves(rounded(make_float2(__fmul_rn(__fmul_rn(k[i].x, inv), u.x), __fmul_rn(__fmul_rn(k[i].y, inv), u.y))));
    }
    if (warp == 3) {  // pairs 224 to 255 turn
      const int64_t at = a.positions[b];
      float c, s;
      if (at < a.length) {
        c = __ldg(a.rope + at * 64 + lane), s = __ldg(a.rope + at * 64 + 32 + lane);
      } else {
        const float angle = __fmul_rn(float(at), __ldg(a.rope + a.length * 64 + lane));
        c = cosf(angle), s = sinf(angle);
      }
      a.turn[b * 64 + lane] = c, a.turn[b * 64 + 32 + lane] = s;
      k[1] = halves(rounded(rotate(k[1], c, s)));
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float m = warp_most(fmaxf(fabsf(k[i].x), fabsf(k[i].y)));
      if (!lane) n.most[i][warp] = m;
    }
  }
  __syncthreads();
  if (key)
#pragma unroll
    for (int i = 0; i < 2; ++i) {  // two warps hold one group of 128 values
      const int lowest = trip_exponent(fmaxf(n.most[i][warp & 2], n.most[i][(warp & 2) + 1]));
      reinterpret_cast<uint32_t*>(a.keys + b * Dim)[t + i * 128] = rounded(make_float2(trip(k[i].x, lowest), trip(k[i].y, lowest)));
    }
}

struct Seat {
  int token, head0, group;
};
__device__ __forceinline__ Seat own_seat() {
  const int b = own_block();
  return {b / (2 * Groups), b / Groups % 2 * 8, b % Groups};
}

// attend.cu's launch in two halves. First the share of a block's 128 dimensions in the scores of eight heads against the 128 keys before the round and the rows'
// own. All that a block needs of the card's memory it asks for at once and keeps.
__device__ __forceinline__ void score(const Args& a, Scores& m) {
  const int t = own_thread(), lane = t & 31, warp = t >> 5, r = (lane & 3) + (lane >> 4) * 4;
  const Seat at = own_seat();
  {
    constexpr int Each = (Keys * Group / 8 + Threads - 1) / Threads;
    const int first = int(__ldg(a.positions)) - Context;
    uint4 v[Each];
    bool known[Each];
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      const int n = t + i * Threads, row = n / (Group / 8), place = first + row;
      const half* from = nullptr;
      if (row < Context) {
        const int page = place >= 0 ? __ldg(a.table + place / a.block) : -1;
        if (page >= 0) from = a.cache + page * a.stride + size_t(place % a.block) * Dim;
      } else if (row < Context + Rows && __ldg(a.slots + (row - Context)) >= 0) {
        from = a.keys + (row - Context) * Dim;
      }
      known[i] = from != nullptr;
      v[i] = from ? __ldcg(reinterpret_cast<const uint4*>(from + at.group * Group) + n % (Group / 8)) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (t < 8 * Group / 2) {
      const int head = t / (Group / 2), pair = t % (Group / 2), turned = pair - (Group - Turned) / 2;
      uint32_t q = __ldcg(reinterpret_cast<const uint32_t*>(a.q + (size_t(at.token) * Heads + at.head0 + head) * Dim + at.group * Group) + pair);
      if (at.group == Groups - 1 && turned >= 0) {
        const float* const cs = a.turn + at.token * 64 + turned;
        q = rounded(rotate(halves(q), __ldcg(cs), __ldcg(cs + 32)));
      }
      reinterpret_cast<uint32_t*>(m.query[head])[pair] = q;
    }
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      const int n = t + i * Threads, row = n / (Group / 8), column = n % (Group / 8);
      if (row >= Keys) break;
      reinterpret_cast<uint4*>(m.key[row])[column] = v[i];
      if (!column) m.known[row] = known[i];
    }
  }
  __syncthreads();
  if (warp < Halves * KeyWarps) {
    constexpr int Steps = Group / Halves / 4;
    const int half_ = warp / KeyWarps, keys = warp % KeyWarps * 32, k = keys + ((lane >> 2) & 3) * 8 + r;
    const uint2* const q = reinterpret_cast<const uint2*>(m.query[r]) + half_ * Steps;
    const uint2* const key = reinterpret_cast<const uint2*>(m.key[k < Keys ? k : 0]) + half_ * Steps;
    float c[8] = {};
#pragma unroll 4
    for (int j = 0; j < Steps; ++j) {
      const uint2 x = q[j], y = k < Keys ? key[j] : make_uint2(0u, 0u);
      MMA(c, x.x, x.y, y.x, y.y);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) m.part[half_][(lane & 1) + (i & 2) + (lane >> 4) * 4][keys + ((lane >> 2) & 3) * 8 + (lane & 2) + (i >> 2) * 4 + (i & 1)] = c[i];
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int n = t + p * Threads, q = n / Slots, k = n % Slots;
    a.scores[((size_t(at.token) * Heads + at.head0 + q) * Groups + at.group) * Slots + k] = __fadd_rn(m.part[0][q][k], m.part[1][q][k]);
  }
}

// Then the odds of the eight heads, by each of the four blocks for itself, and the keys' sum under them in the block's own 128 columns, one group of the round trip.
__device__ __forceinline__ void answer(const Args& a, Scores& m) {
  const int t = own_thread(), lane = t & 31, warp = t >> 5, r = (lane & 3) + (lane >> 4) * 4;
  const Seat at = own_seat();
  float e[2], top[2], sink[2];  // forty pieces of (query, 32 keys), two a warp
  {
    const bool answers = __ldg(a.slots + at.token) >= 0;
    float s[2][Groups];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int piece = warp + p * Warps, q = at.head0 + piece / KeyWarps, k = piece % KeyWarps * 32 + lane;
      sink[p] = __ldg(a.sink + q);
#pragma unroll
      for (int g = 0; g < Groups; ++g) s[p][g] = __ldcg(a.scores + ((size_t(at.token) * Heads + q) * Groups + g) * Slots + k);
    }
    if (t < Turned) m.turn[t] = __ldcg(a.turn + at.token * 64 + t);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int piece = warp + p * Warps, k = piece % KeyWarps * 32 + lane;
      const float sum = __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(s[p][0], s[p][1]), s[p][2]), s[p][3]), 0.04419417382415922f);
      e[p] = answers && k < Keys && m.known[k] ? sum : -INFINITY;
      top[p] = warp_most(e[p]);
      if (!lane) m.share[piece / KeyWarps][piece % KeyWarps] = top[p];
    }
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    top[p] = sink[p];
#pragma unroll
    for (int g = 0; g < KeyWarps; ++g) top[p] = fmaxf(top[p], m.share[(warp + p * Warps) / KeyWarps][g]);
    e[p] = expf(__fsub_rn(e[p], top[p]));
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int piece = warp + p * Warps;
    const float s = warp_sum(e[p]);
    if (!lane) m.share[piece / KeyWarps][piece % KeyWarps] = s;
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int piece = warp + p * Warps, q = piece / KeyWarps, g = piece % KeyWarps;
    float sum = m.share[q][0];
#pragma unroll
    for (int i = 1; i < KeyWarps; ++i) sum = __fadd_rn(sum, m.share[q][i]);
    sum = __fadd_rn(sum, expf(__fsub_rn(sink[p], top[p])));
    m.prob[q][g * 32 + lane] = __float2half_rn(e[p] / sum);
  }
  __syncthreads();
  constexpr int SumWarps = Group / 32;
  const bool sums = warp < SumWarps;
  uint32_t w[4];
  if (sums) {  // the weighted sum: 32 columns a warp, keys four at a time in rising order
    const int col = warp * 32 + ((lane >> 2) & 3) * 8 + (lane >> 4) * 4;
    float c[8] = {};
#pragma unroll 2
    for (int k = 0; k < Keys; k += 4) {
      const uint2 p = *reinterpret_cast<const uint2*>(&m.prob[r][k]), y = *reinterpret_cast<const uint2*>(&m.key[k + (lane & 3)][col]);
      MMA_ROWS(c, p.x, p.y, y.x, y.y);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w[i] = rounded(make_float2(c[2 * i], c[2 * i + 1]));
      const int pair = warp * 16 + (((lane >> 2) & 3) * 8 + (lane & 2) + (i >> 1) * 4) / 2, turned = pair - (Group - Turned) / 2;
      if (at.group == Groups - 1 && turned >= 0)
        w[i] = rounded(rotate(halves(w[i]), m.turn[turned], __fsub_rn(0.f, m.turn[turned + 32])));  // 0 - s: at position 0 the sine stays +0
    }
    // The largest value of each query's 128. A lane's rows are (lane & 1) + (0 or 2) + 4 (lane >> 4), so lanes that differ in bits 1 to 3 share.
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float2 u = halves(w[h]), v = halves(w[h + 2]);
      float most = fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(v.x), fabsf(v.y)));
#pragma unroll
      for (int i = 2; i <= 8; i <<= 1) most = fmaxf(most, __shfl_xor_sync(~0u, most, i));
      if (!(lane & 14)) m.peak[warp][(lane & 1) + h * 2 + (lane >> 4) * 4] = most;
    }
  }
  __syncthreads();
  if (sums)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = (lane & 1) + (i & 1) * 2 + (lane >> 4) * 4;
      const int lowest = trip_exponent(fmaxf(fmaxf(m.peak[0][row], m.peak[1][row]), fmaxf(m.peak[2][row], m.peak[3][row])));
      const int col = at.group * Group + warp * 32 + ((lane >> 2) & 3) * 8 + (lane & 2) + (i >> 1) * 4;
      const float2 v = halves(w[i]);
      reinterpret_cast<uint32_t*>(a.seen + (size_t(at.token) * Heads + at.head0 + row) * Dim)[col / 2] = rounded(make_float2(trip(v.x, lowest), trip(v.y, lowest)));
    }
}

// Eight blocks have no tile of the first multiply. They bring what the later steps ask for a few bytes at a time, the cached keys above all, into the shared cache.
__device__ __forceinline__ void foresee(const Args& a) {
  constexpr int Line = 32, Lines = Dim * 2 / Line, Q = Low * 4 / Line, K = Dim * 4 / Line, Turn = 64 * 4 / Line;
  int n = (own_block() - phases[0].tiles) * Threads + own_thread();
  const int64_t* const at = a.positions;
  if (n < Context * Lines) {
    const int place = int(__ldg(at)) - Context + n / Lines, page = place >= 0 ? __ldg(a.table + place / a.block) : -1;
    if (page >= 0) warm(a.cache + page * a.stride + size_t(place % a.block) * Dim + n % Lines * (Line / 2));
  } else if ((n -= Context * Lines) < Q) {
    warm(a.q_norm + n * 8);
  } else if ((n -= Q) < K) {
    warm(a.k_norm + n * 8);
  } else if ((n -= K) < Rows * Turn) {
    warm(a.rope + min(__ldg(at + n / Turn), a.length - 1) * 64 + n % Turn * 8);
  } else if ((n -= Rows * Turn) < Heads / 8) {
    warm(a.sink + n * 8);
  }
}

__global__ void __launch_bounds__(Threads, 1) attend5_kernel(const __grid_constant__ Args a) {
  __shared__ __align__(16) Room room;
#pragma unroll 1
  for (int p = 0; p < 4; ++p) {
    if (p == 0 && blockIdx.x >= phases[0].tiles) foresee(a);
    if (p == 1) prepare(a, room);
    if (p == 2) {
      if (blockIdx.x < Seekers) score(a, room.scores);
      all_here(a);
      if (blockIdx.x < Seekers) answer(a, room.scores);
      all_here(a);
    }
    multiply(a, room.sums, p);
    if (p < 3) all_here(a);
  }
}
}  // namespace

extern "C" long long attend5_size() { return sizeof(Args); }
extern "C" int attend5(const Args* a, cudaStream_t stream) {
  attend5_kernel<<<Blocks, Threads, 0, stream>>>(*a);
  return cudaGetLastError();
}
