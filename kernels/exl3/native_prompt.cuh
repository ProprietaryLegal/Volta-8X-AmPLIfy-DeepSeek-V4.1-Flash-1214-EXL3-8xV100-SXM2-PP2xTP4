// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The kernels of native_prompt.so and of exl3_prompt.so for the routed native MXFP4 experts of a prompt chunk or turn, each card a quarter
// of every expert. The rows are those of exl3_native.cu's launches, byte for byte: the same products, the same partial sums in the
// same order (gate and up: eight of 40 groups of 16 K positions; down: seven of five, then the last), the same roundings and the
// same activation. New is how the work is cut:
//  - a tile is up to 64 rows of one expert, not 32, so its weights are read and decoded once for twice as many rows;
//  - a block makes gate and up of the same columns and the activation itself, through shared memory, with no launch between;
//  - the activations lie row by row as the tiles take them, only those of native routes;
//  - the tiles lie largest first in one list, and a fixed number of blocks takes them from it one after the other: no empty
//    blocks, and no block starts for a small piece of work.
// Weights: fp4.cuh of v41tiles (from dnv2003/v100-skinny, MIT), in the card's fragment order.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "fp4.cuh"

namespace native_prompt {
namespace {
constexpr int E = 384, H = 5120, INTER = 576, TOP = 6, MaxRows = 4096, MaxRoutes = MaxRows * TOP;
constexpr int Tall = 64, MaxTiles = E + MaxRoutes / Tall;
constexpr int Units = 80, OnUnit = 3, Warps = 4;  // blocks: OnUnit on every unit, of Warps warps

struct Tile {
  int expert, first, rows, pad;
};
// `next`: items handed out, of the first multiply and of the second. The plan writes all of it.
struct Work {
  int tiles, next[2], pad;
  Tile tile[MaxTiles];
};

// What a block works on, in its shared memory: a tile's strip of columns; part below 0: nothing is left.
struct Item {
  int expert, first, rows, part;
  uint32_t global;  // the expert's own factor, twice in FP16
};

// The routes of native experts in the order of their experts, and the tiles they make: one block of 1,024 threads. `where`, if
// asked for: -2 minus the place of each native route in that order.
__device__ __forceinline__ void sort_routes(const int* __restrict__ ids, const int* __restrict__ slot, int count, int routes, Work* work, int* __restrict__ perm, int* __restrict__ where) {
  constexpr int Mine = MaxRoutes / 1024;
  __shared__ int size[E], cursor[E], place[E];
  const int t = threadIdx.x;
  int key[Mine];
#pragma unroll
  for (int u = 0; u < Mine; ++u) {
    const int s = u * 1024 + t;
    key[u] = s < routes ? ids[s] : -1;
  }
#pragma unroll
  for (int u = 0; u < Mine; ++u) {
    if (key[u] >= E) asm volatile("trap;");
    key[u] = key[u] >= 0 ? slot[key[u]] : E;
  }
  if (t < E) size[t] = 0;
  __syncthreads();
#pragma unroll
  for (int u = 0; u < Mine; ++u)
    if (key[u] < count) atomicAdd(&size[key[u]], 1);
  __syncthreads();
  // Tiles by their number of groups of eight rows, most first; full ones are cut from the front of an expert's routes.
  if (t < count) {
    auto last = [](int n) { return (n % Tall + 7) / 8; };  // groups in the last tile, 0: none
    auto full = [&](int n) { return n / Tall + (last(n) == Tall / 8); };
    int start = 0, before = 0, larger = 0, same = 0, all = 0;
    const int mine = last(size[t]);
    for (int e = 0; e < count; ++e) {
      const int n = size[e], c = last(n);
      if (e < t) start += n, before += full(n), same += c == mine;
      larger += c > mine && c < Tall / 8;
      all += full(n);
    }
    cursor[t] = start;
    const int n = size[t], whole = n / Tall;
    for (int i = 0; i < whole; ++i) work->tile[before + i] = {t, start + i * Tall, Tall, 0};
    if (mine) work->tile[mine == Tall / 8 ? before + whole : all + larger + same] = {t, start + whole * Tall, n % Tall, 0};
    place[t] = n / Tall + (mine > 0);
  }
  __syncthreads();
  if (!t) {
    int tiles = 0;
    for (int e = 0; e < count; ++e) tiles += place[e];
    work->tiles = tiles, work->next[0] = work->next[1] = 0;
  }
#pragma unroll
  for (int u = 0; u < Mine; ++u)
    if (key[u] < count) {
      const int at = atomicAdd(&cursor[key[u]], 1), route = u * 1024 + t;
      perm[at] = route;
      if (where) where[route] = -2 - at;
    }
}

__device__ __forceinline__ void mma(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Eight positions of K: four pairs of weights, times their scale.
__device__ __forceinline__ void weights(uint32_t code, uint32_t scale, uint32_t (&w)[4]) {
  byte_fp4(code, w);
#pragma unroll
  for (int i = 0; i < 4; ++i) asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(w[i]) : "r"(w[i]), "r"(scale));
}

// The two multiplies. Columns come in tiles of 32, a warp's; K in groups of 16; a scale covers two groups.
struct Up {
  static constexpr int K = H, N = 2 * INTER, Partial = 40;
};
struct Down {
  static constexpr int K = INTER, N = H, Partial = 5;
};

// Shared memory: the inputs of two rounds, `Groups` groups of K each, one pad a row.
template <int Groups>
using Stage = uint4[2][Tall][2 * Groups + 1];
// The complete partial sums of a full tile's last eight rows, a lane's in one place: the loop needs their eight registers.
using Rest = float4[32 * Warps][2];

// The sums of one warp's 32 columns and 8 G rows. `strip`: its columns' number over all experts. `rows`, `row_of`: how many rows there
// are, and which row of x each is. What the loop keeps are numbers, not addresses: at 64 rows the sums take 128 of 168 registers.
template <class M, int G, int Groups, class RowOf>
__device__ __forceinline__ void multiply(const uint2* __restrict__ code, const uint8_t* __restrict__ scale, const volatile uint32_t& global, const uint4* __restrict__ x,
                                         int strip, int rows, RowOf row_of, Stage<Groups>& stage, Rest& rest, float (&sum)[G][8]) {
  constexpr int Lanes = 32 * Warps, Slices = 2 * Groups, Per = (Tall * Slices + Lanes - 1) / Lanes, Rounds = M::K / 16 / Groups;
  static_assert(Groups % 2 == 0 && M::K / 16 % Groups == 0);
  const int t = threadIdx.x, l = t & 31, r = (l & 3) + (l >> 4) * 4;
  uint2 q[Groups];
  uint8_t e[Groups / 2];
  uint4 in[Per];
  int from[Per];  // below 0: a row this tile does not have
  strip *= M::K / 16 / Groups;
#pragma unroll
  for (int i = 0; i < Per; ++i) {
    const int at = t + i * Lanes, row = at / Slices;
    from[i] = row < rows ? row_of(row) * (M::K / 8) + at % Slices : -1;
    in[i] = make_uint4(0, 0, 0, 0);
  }
  // What a round needs is asked for one round before it.
  auto load_codes = [&](int round, int j) { q[j] = __ldg(code + ((strip + round) * Groups + j) * 32 + l); };
  auto load = [&](int round) {
#pragma unroll
    for (int j = 0; j < Groups / 2; ++j) e[j] = __ldg(scale + ((strip + round) * Groups / 2 + j) * 32 + l);
#pragma unroll
    for (int i = 0; i < Per; ++i)
      if (from[i] >= 0) in[i] = __ldg(x + (from[i] + round * Slices));
  };
#pragma unroll
  for (int j = 0; j < Groups; ++j) load_codes(0, j);
  load(0);
  constexpr int Held = G == Tall / 8 ? G - 1 : G;
#pragma unroll
  for (int m = 0; m < Held; ++m)
#pragma unroll
    for (int i = 0; i < 8; ++i) sum[m][i] = 0.f;
  if constexpr (Held < G) rest[t][0] = rest[t][1] = make_float4(0.f, 0.f, 0.f, 0.f);
  float c[G][8] = {};
#pragma unroll 1
  for (int round = 0; round < Rounds; ++round) {
    const int buf = round & 1;
#pragma unroll
    for (int i = 0; i < Per; ++i) {
      const int at = t + i * Lanes;
      if (from[i] >= 0) stage[buf][at / Slices][at % Slices] = in[i];
    }
    __syncthreads();
    uint32_t s[Groups / 2];
#pragma unroll
    for (int j = 0; j < Groups / 2; ++j) {
      const half2 one = e8m0_to_half2(e[j]);
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(s[j]) : "r"(as_uint(one)), "r"(global));
    }
    if (round + 1 < Rounds) load(round + 1);
#pragma unroll
    for (int j = 0; j < Groups; ++j) {
      const uint2 v = q[j];
      if (round + 1 < Rounds) load_codes(round + 1, j);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t w[4];
        weights(h ? v.y : v.x, s[j / 2], w);
#pragma unroll
        for (int m = 0; m < G; ++m) {
          const uint4 a = stage[buf][8 * m + r][2 * j + h];
          mma(c[m], a.x, a.y, w[0], w[1]);
          mma(c[m], a.z, a.w, w[2], w[3]);
        }
      }
      // A partial sum ends after 40 groups (an even number) or five, and with the last group.
      if (M::Partial % Groups && j < Groups - 1 ? (round * Groups + j) % M::Partial == M::Partial - 1
                                                : j == Groups - 1 && ((round * Groups + j) % M::Partial == M::Partial - 1 || round == Rounds - 1)) {
#pragma unroll
        for (int m = 0; m < Held; ++m)
#pragma unroll
          for (int i = 0; i < 8; ++i) sum[m][i] += c[m][i], c[m][i] = 0.f;
        if constexpr (Held < G)
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            float* now = c[G - 1] + 4 * i;
            const float4 so_far = rest[t][i];
            rest[t][i] = make_float4(so_far.x + now[0], so_far.y + now[1], so_far.z + now[2], so_far.w + now[3]);
            now[0] = now[1] = now[2] = now[3] = 0.f;
          }
      }
    }
  }
  if constexpr (Held < G) {
    const float4 a = rest[t][0], b = rest[t][1];
    float* last = sum[G - 1];
    last[0] = a.x, last[1] = a.y, last[2] = a.z, last[3] = a.w, last[4] = b.x, last[5] = b.y, last[6] = b.z, last[7] = b.w;
  }
}

// A lane holds rows 8 m + (l & 1) + {0, 2} + (l >> 4) * 4 and, of eight columns, pairs 0 and 2 or 1 and 3. After the exchange with
// lane l ^ 2 it holds four columns in a row, (l & 14) / 2 the number of the four.
__device__ __forceinline__ uint2 four(uint32_t left, uint32_t right) {
  const int l = threadIdx.x & 31;
  const uint32_t peer = __shfl_xor_sync(0xffffffffu, (l & 2) ? left : right, 2);
  return (l & 2) ? make_uint2(peer, right) : make_uint2(left, peer);
}

// act.cu's activation: clamp, libdevice's expf, one rounding each.
__device__ __forceinline__ uint32_t swiglu(uint32_t gate, uint32_t up) {
  auto apply = [](float a, float b) {
    a = a > 10.f ? 10.f : a;
    b = b > 10.f ? 10.f : b;
    b = b < -10.f ? -10.f : b;
    return __fmul_rn(__fdiv_rn(a, __fadd_rn(1.f, expf(-a))), b);
  };
  const float2 a = __half22float2(*reinterpret_cast<half2*>(&gate)), b = __half22float2(*reinterpret_cast<half2*>(&up));
  return as_uint(__floats2half2_rn(apply(a.x, b.x), apply(a.y, b.y)));
}

template <int G, int Groups>
__device__ __forceinline__ void up_tile(const uint2* code, const uint8_t* scale, const uint4* x, const int* perm, half* inter, const volatile Item& tile,
                                        Stage<Groups>& stage, Rest& rest) {
  const int t = threadIdx.x, l = t & 31, w = t >> 5;
  const bool up = w >= Warps / 2;
  // Of a route's 576 columns, in tiles of 32. Read again after the loop, which needs the register.
  auto column = [&] { return tile.part * (Warps / 2) + w % (Warps / 2); };
  float sum[G][8];
  multiply<Up, G, Groups>(code, scale, tile.global, x, tile.expert * (Up::N / 32) + column() + (up ? INTER / 32 : 0), tile.rows, [&](int row) { return perm[tile.first + row] / TOP; }, stage, rest, sum);
  // The up warps hand their values to the gate warp of the same columns, lane by lane.
  auto* hand = reinterpret_cast<uint4*>(&stage[0][0][0]) + ((w % (Warps / 2)) * 32 + l) * G;
  static_assert(Warps / 2 * 32 * G * sizeof(uint4) <= sizeof(Stage<Groups>));
  __syncthreads();
  uint32_t v[G][4];
#pragma unroll
  for (int m = 0; m < G; ++m)
#pragma unroll
    for (int i = 0; i < 4; ++i) v[m][i] = as_uint(__floats2half2_rn(sum[m][2 * i], sum[m][2 * i + 1]));
  if (up)
#pragma unroll
    for (int m = 0; m < G; ++m) hand[m] = make_uint4(v[m][0], v[m][1], v[m][2], v[m][3]);
  __syncthreads();
  if (up) return;
#pragma unroll 1
  for (int m = 0; m < G; ++m) {  // in the program once: the next eight rows' values move to the front
    const uint4 u = hand[m];
    const uint32_t a[4] = {swiglu(v[0][0], u.x), swiglu(v[0][1], u.y), swiglu(v[0][2], u.z), swiglu(v[0][3], u.w)};
#pragma unroll
    for (int n = 0; n + 1 < G; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) v[n][i] = v[n + 1][i];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int row = 8 * m + (l & 1) + 2 * i + (l >> 4) * 4;
      const uint2 out = four(a[i], a[i + 2]);
      if (row < tile.rows) reinterpret_cast<uint2*>(inter)[(tile.first + row) * (INTER / 4) + column() * 8 + ((l & 14) >> 1)] = out;
    }
  }
}

// `Close`: the rows lie one after the other in the order of the routes; else each at its route's number.
template <bool Close, int G, int Groups>
__device__ __forceinline__ void down_tile(const uint2* code, const uint8_t* scale, const uint4* inter, const int* perm, half* y, const volatile Item& tile,
                                          Stage<Groups>& stage, Rest& rest) {
  const int t = threadIdx.x, l = t & 31;
  auto column = [&] { return tile.part * Warps + (t >> 5); };
  float sum[G][8];
  multiply<Down, G, Groups>(code, scale, tile.global, inter, tile.expert * (Down::N / 32) + column(), tile.rows, [&](int row) { return tile.first + row; }, stage, rest, sum);
#pragma unroll
  for (int m = 0; m < G; ++m) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int row = 8 * m + (l & 1) + 2 * i + (l >> 4) * 4;
      const uint2 out = four(as_uint(__floats2half2_rn(sum[m][2 * i], sum[m][2 * i + 1])), as_uint(__floats2half2_rn(sum[m][2 * i + 4], sum[m][2 * i + 5])));
      if (row < tile.rows) reinterpret_cast<uint2*>(y)[(Close ? tile.first + row : perm[tile.first + row]) * (H / 4) + column() * 8 + ((l & 14) >> 1)] = out;
    }
  }
}

// The blocks take items, a tile's strip of columns each, until none is left.
template <bool Second, int Groups, bool Close = false>
__global__ void __launch_bounds__(32 * Warps, OnUnit)
    strips(const uint2* __restrict__ code, const uint8_t* __restrict__ scale, const float* __restrict__ globals, const void* __restrict__ in, half* __restrict__ out,
           const int* __restrict__ perm, Work* work) {
  constexpr int Parts = Second ? Down::N / 32 / Warps : INTER / 32 / (Warps / 2);
  __shared__ Stage<Groups> stage;
  __shared__ Rest rest;
  __shared__ Item item;
  const volatile Item& now = item;
  for (;;) {
    if (!threadIdx.x) {
      const int number = atomicAdd(&work->next[Second], 1);
      item.part = number < work->tiles * Parts ? number % Parts : -1;
      if (item.part >= 0) {
        const Tile tile = work->tile[number / Parts];
        item.expert = tile.expert, item.first = tile.first, item.rows = tile.rows;
        item.global = as_uint(__float2half2_rn(globals[tile.expert] * 16384.f));
      }
    }
    __syncthreads();
    if (now.part < 0) return;
    const auto* x = static_cast<const uint4*>(in);
    auto run = [&](auto groups) {
      constexpr int G = decltype(groups)::value;
      if constexpr (Second)
        down_tile<Close, G, Groups>(code, scale, x, perm, out, now, stage, rest);
      else
        up_tile<G, Groups>(code, scale, x, perm, out, now, stage, rest);
    };
    switch ((now.rows + 7) / 8) {
      case 1: run(std::integral_constant<int, 1>()); break;
      case 2: run(std::integral_constant<int, 2>()); break;
      case 3: run(std::integral_constant<int, 3>()); break;
      case 4: run(std::integral_constant<int, 4>()); break;
      case 5: run(std::integral_constant<int, 5>()); break;
      case 6: run(std::integral_constant<int, 6>()); break;
      case 7: run(std::integral_constant<int, 7>()); break;
      default: run(std::integral_constant<int, 8>()); break;
    }
    __syncthreads();
  }
}

constexpr size_t aligned(size_t bytes) { return (bytes + 255) / 256 * 256; }
}  // namespace
}  // namespace native_prompt

// exl3_native.cu's
struct NativeSet {
  const void* codes[2];
  const uint8_t* scales[2];
  const float* globals[2];
  const int* slot;
  int count;
};
