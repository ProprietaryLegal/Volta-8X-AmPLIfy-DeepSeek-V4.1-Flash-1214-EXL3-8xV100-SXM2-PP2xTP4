// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// exl3_native_prompt.so (VLLM_V41_EXL3_NATIVE_PROMPT): the rows of a prompt's routed native MXFP4 experts (64 to 4,096 rows of x), each card a
// quarter of every expert, where no joint launch makes them: in a turn, and at any length in a layer whose EXL3 experts lie in parts. The rows
// are those of exl3_native_rows, byte for byte: the same products, the same partial sums in the same order (gate and up: eight of 40 groups of
// 16 K positions; down: seven of five, then the last), the same roundings and activation. Of native_prompt.cuh's kind, but in two shapes, since
// what is not a product of the tensor core is added to its time (measured):
//  - a turn: tiles of up to 32 rows, 16 warps a unit with a strip of 32 columns each, so that few and short tiles find many hands;
//  - a chunk: up to 40 rows, eight warps a unit with two strips each (gate and up of the same columns), which bring the inputs once for both.
// A tile of few rows asks for more of its weights ahead; the inputs of a round are brought by all threads of a block, as many pieces each.
// Weights: fp4.cuh of v41tiles (from dnv2003/v100-skinny, MIT), in the card's fragment order.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "fp4.cuh"

namespace {
constexpr int E = 384, H = 5120, INTER = 576, TOP = 6, MaxRows = 4096, MaxRoutes = MaxRows * TOP;
constexpr int ChunkFrom = 1536;  // rows of x from which on the tiles are the chunk's
constexpr int Units = 80, OnUnit = 4;  // blocks on a unit
template <bool Chunk>
struct Shape {
  static constexpr int Tall = Chunk ? 40 : 32, Strips = Chunk ? 2 : 1, Warps = 4 / Strips, Threads = 32 * Warps;  // rows of a tile, strips a warp
};
constexpr int MaxTiles = E + MaxRoutes / Shape<false>::Tall;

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

// The routes of native experts in the order of their experts, and the tiles they make: one block of 1,024 threads.
template <int Tall>
__global__ void __launch_bounds__(1024) native_plan(const int* __restrict__ ids, const int* __restrict__ slot, int count, int routes, Work* work, int* __restrict__ perm) {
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
      const int at = atomicAdd(&cursor[key[u]], 1);
      perm[at] = u * 1024 + t;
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

// The two multiplies. Columns come in strips of 32; where a warp makes two of them, the other one lies `Other` strips further: gate and up of
// the same columns, or two neighbours of the second multiply. K comes in groups of 16; a scale covers two groups. InLine: the inputs of a
// tile's rows lie one behind the other.
struct Up {
  static constexpr int K = H, N = 2 * INTER, Partial = 40, Other = INTER / 32;
  static constexpr bool InLine = false;
};
struct Down {
  static constexpr int K = INTER, N = H, Partial = 5, Other = 1;
  static constexpr bool InLine = true;
};

// How a tile of 8 G rows is worked on: `Groups` groups of K a round, whose inputs the threads of the block bring together, `Per` pieces
// each. Few rows are soon done: such a tile takes more of K at once, so that its weights are asked for early enough.
template <class S, class M, int G>
struct Round {
  static constexpr int Groups = G == 1 && M::K / 16 % 8 == 0 ? 8 : G <= 4 ? 4 : 2, Slices = 2 * Groups, Next = S::Threads / Slices;  // Next: rows to a thread's next piece
  static constexpr int Per = (8 * G + Next - 1) / Next, Row = Slices + 1, Stage = Per * Next * Row;  // in shared memory: a row with one pad, a round
};
constexpr int most(int a, int b) { return a > b ? a : b; }
template <class S, class M, int G>
constexpr int stage() {
  if constexpr (G == 0) return 0;
  else return most(Round<S, M, G>::Stage, stage<S, M, G - 1>());
}
template <class S, class M>
using Shared = uint4[2 * stage<S, M, S::Tall / 8>()];  // the inputs of two rounds

// The sums of one warp's strips and 8 G rows. `strip`: the first one's number over all experts. `rows`, `row_of`: how many rows there are, and
// which row of x each is.
template <class S, class M, int G, class RowOf>
__device__ __forceinline__ void multiply(const uint2* __restrict__ code, const uint8_t* __restrict__ scale, uint32_t global, const uint4* __restrict__ x, int strip, int rows,
                                         RowOf row_of, Shared<S, M>& shared, float (&sum)[S::Strips][G][8]) {
  using R = Round<S, M, G>;
  constexpr int Groups = R::Groups, Per = R::Per, Rounds = M::K / 16 / Groups, Pointers = M::InLine ? 1 : Per, Strips = S::Strips;
  constexpr int Code = M::Other * (M::K / 16) * 32, Scale = M::Other * (M::K / 32) * 32;  // from a strip to the warp's other one
  static_assert(M::K / 16 % Groups == 0);
  const int t = threadIdx.x, l = t & 31;
  uint2 q[Strips][Groups];
  uint8_t e[Strips][Groups / 2];
  uint4 in[Per];
  const uint4* from[Pointers];
  bool mine[Per];  // no: a row this tile does not have
  code += strip * (M::K / 16) * 32 + l;
  scale += strip * (M::K / 32) * 32 + l;
#pragma unroll
  for (int i = 0; i < Per; ++i) {
    const int row = t / R::Slices + i * R::Next;
    mine[i] = row < rows;
    if (i < Pointers) from[i] = x + (mine[i] ? row_of(row) * (M::K / 8) + t % R::Slices : 0);
    in[i] = make_uint4(0, 0, 0, 0);
  }
  // What a round needs is asked for one round before it.
  auto load = [&] {
#pragma unroll
    for (int k = 0; k < Strips; ++k)
#pragma unroll
      for (int j = 0; j < Groups / 2; ++j) e[k][j] = __ldg(scale + k * Scale + j * 32);
#pragma unroll
    for (int i = 0; i < Per; ++i)
      if (mine[i]) in[i] = __ldg(from[M::InLine ? 0 : i] + (M::InLine ? i * R::Next * (M::K / 8) : 0));
  };
#pragma unroll
  for (int k = 0; k < Strips; ++k)
#pragma unroll
    for (int j = 0; j < Groups; ++j) q[k][j] = __ldg(code + k * Code + j * 32);
  load();
  float c[Strips][G][8] = {};
#pragma unroll
  for (int k = 0; k < Strips; ++k)
#pragma unroll
    for (int m = 0; m < G; ++m)
#pragma unroll
      for (int i = 0; i < 8; ++i) sum[k][m][i] = 0.f;
  auto close = [&] {
#pragma unroll
    for (int k = 0; k < Strips; ++k)
#pragma unroll
      for (int m = 0; m < G; ++m)
#pragma unroll
        for (int i = 0; i < 8; ++i) sum[k][m][i] += c[k][m][i], c[k][m][i] = 0.f;
  };
  int open = M::Partial;  // groups until a partial sum ends
#pragma unroll 1
  for (int left = Rounds - 1; left >= 0; --left) {
    uint4* stage = shared + (left & 1) * R::Stage;
#pragma unroll
    for (int i = 0; i < Per; ++i)
      if (mine[i]) stage[t / R::Slices * R::Row + t % R::Slices + i * (R::Next * R::Row)] = in[i];
    __syncthreads();
    uint32_t s[Strips][Groups / 2];
#pragma unroll
    for (int k = 0; k < Strips; ++k)
#pragma unroll
      for (int j = 0; j < Groups / 2; ++j) {
        const half2 one = e8m0_to_half2(e[k][j]);
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(s[k][j]) : "r"(as_uint(one)), "r"(global));
      }
    if (left) {
      code += Groups * 32, scale += Groups / 2 * 32;
#pragma unroll
      for (int i = 0; i < Pointers; ++i) from[i] += R::Slices;
      load();
    }
#pragma unroll
    for (int j = 0; j < Groups; ++j) {
      uint2 v[Strips];
#pragma unroll
      for (int k = 0; k < Strips; ++k) v[k] = q[k][j];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t w[Strips][4];
#pragma unroll
        for (int k = 0; k < Strips; ++k) {
          weights(h ? v[k].y : v[k].x, s[k][j / 2], w[k]);
          if (h && left) q[k][j] = __ldg(code + k * Code + j * 32);
        }
        const uint4* place = stage + ((l & 3) + (l >> 4) * 4) * R::Row + 2 * j + h;
#pragma unroll
        for (int m = 0; m < G; m += Strips) {  // with two strips two times eight rows at once: a product waits for the one before it in its sum
          uint4 a[Strips];
#pragma unroll
          for (int u = 0; u < Strips; ++u)
            if (m + u < G) a[u] = place[8 * (m + u) * R::Row];
#pragma unroll
          for (int u = 0; u < Strips; ++u)
#pragma unroll
            for (int k = 0; k < Strips; ++k)
              if (m + u < G) mma(c[k][m + u < G ? m + u : 0], a[u].x, a[u].y, w[k][0], w[k][1]);
#pragma unroll
          for (int u = 0; u < Strips; ++u)
#pragma unroll
            for (int k = 0; k < Strips; ++k)
              if (m + u < G) mma(c[k][m + u < G ? m + u : 0], a[u].z, a[u].w, w[k][2], w[k][3]);
        }
      }
      if (M::Partial % Groups || j == Groups - 1) {
        open -= M::Partial % Groups ? 1 : Groups;
        if (!open) close(), open = M::Partial;
      }
    }
  }
  if constexpr (M::K / 16 % M::Partial != 0) close();  // the last one, shorter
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

// Two strips of a route's activations.
template <class S, int G>
__device__ __forceinline__ void up_tile(const uint2* code, const uint8_t* scale, const uint4* x, const int* perm, half* inter, const volatile Item& tile, Shared<S, Up>& shared) {
  constexpr int Lanes = 64;
  const int t = threadIdx.x, l = t & 31;
  const bool up = t >= Lanes;  // a warp with one strip makes gate or up
  auto column = [&] { return tile.part * 2 + t % Lanes / 32; };  // of 18; read again after the loop, which needs the register
  float sum[S::Strips][G][8];
  multiply<S, Up, G>(code, scale, tile.global, x, tile.expert * (Up::N / 32) + column() + (up ? Up::Other : 0), tile.rows, [&](int row) { return perm[tile.first + row] / TOP; }, shared, sum);
  uint32_t v[S::Strips][G][4];
#pragma unroll
  for (int k = 0; k < S::Strips; ++k)
#pragma unroll
    for (int m = 0; m < G; ++m)
#pragma unroll
      for (int i = 0; i < 4; ++i) v[k][m][i] = as_uint(__floats2half2_rn(sum[k][m][2 * i], sum[k][m][2 * i + 1]));
  uint4* hand = shared + t % Lanes;
  if constexpr (S::Strips == 1) {  // the up warps hand their values to the gate warp of the same columns, lane by lane
    static_assert(Lanes * G * sizeof(uint4) <= sizeof(shared));
    __syncthreads();
    if (up)
#pragma unroll
      for (int m = 0; m < G; ++m) hand[m * Lanes] = make_uint4(v[0][m][0], v[0][m][1], v[0][m][2], v[0][m][3]);
    __syncthreads();
    if (up) return;
  }
#pragma unroll 1
  for (int m = 0; m < G; ++m) {  // in the program once: the next eight rows' values move to the front
    uint4 u;
    if constexpr (S::Strips == 1) u = hand[m * Lanes];
    else u = make_uint4(v[1][0][0], v[1][0][1], v[1][0][2], v[1][0][3]);
    const uint32_t a[4] = {swiglu(v[0][0][0], u.x), swiglu(v[0][0][1], u.y), swiglu(v[0][0][2], u.z), swiglu(v[0][0][3], u.w)};
#pragma unroll
    for (int k = 0; k < S::Strips; ++k)
#pragma unroll
      for (int n = 0; n + 1 < G; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) v[k][n][i] = v[k][n + 1][i];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int row = 8 * m + (l & 1) + 2 * i + (l >> 4) * 4;
      const uint2 out = four(a[i], a[i + 2]);
      if (row < tile.rows) reinterpret_cast<uint2*>(inter)[(tile.first + row) * (INTER / 4) + column() * 8 + ((l & 14) >> 1)] = out;
    }
  }
}

// Four strips of a route's outputs, each row at its route's number.
template <class S, int G>
__device__ __forceinline__ void down_tile(const uint2* code, const uint8_t* scale, const uint4* inter, const int* perm, half* y, const volatile Item& tile, int part, Shared<S, Down>& shared) {
  const int t = threadIdx.x, l = t & 31, column = part * 4 + (t >> 5) * S::Strips;
  float sum[S::Strips][G][8];
  multiply<S, Down, G>(code, scale, tile.global, inter, tile.expert * (Down::N / 32) + column, tile.rows, [&](int row) { return tile.first + row; }, shared, sum);
#pragma unroll
  for (int m = 0; m < G; ++m)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int row = 8 * m + (l & 1) + 2 * i + (l >> 4) * 4;
      uint2 out[S::Strips];
#pragma unroll
      for (int k = 0; k < S::Strips; ++k)
        out[k] = four(as_uint(__floats2half2_rn(sum[k][m][2 * i], sum[k][m][2 * i + 1])), as_uint(__floats2half2_rn(sum[k][m][2 * i + 4], sum[k][m][2 * i + 5])));
      if (row < tile.rows) {
        uint2* to = reinterpret_cast<uint2*>(y) + perm[tile.first + row] * (H / 4) + column * 8 + ((l & 14) >> 1);
#pragma unroll
        for (int k = 0; k < S::Strips; ++k) to[k * 8] = out[k];
      }
    }
}

// The blocks take items until none is left: of the first multiply two strips of a tile's columns, gate and up, of the second, whose strips are
// short, four times four.
template <bool Chunk, bool Second>
__global__ void __launch_bounds__(Shape<Chunk>::Threads, OnUnit)
    native_strips(const uint2* __restrict__ code, const uint8_t* __restrict__ scale, const float* __restrict__ globals, const void* __restrict__ in, half* __restrict__ out,
                  const int* __restrict__ perm, Work* work) {
  using S = Shape<Chunk>;
  constexpr int Step = Second ? 4 : 1, Parts = Second ? Down::N / 128 / Step : INTER / 64;
  __shared__ Shared<S, std::conditional_t<Second, Down, Up>> shared;
  __shared__ Item item;
  const volatile Item& now = item;
  for (;;) {
    if (!threadIdx.x) {
      const int number = atomicAdd(&work->next[Second], 1);
      item.part = number < work->tiles * Parts ? number % Parts * Step : -1;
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
      if constexpr (8 * G > S::Tall) {
        asm volatile("trap;");
      } else if constexpr (Second) {
#pragma unroll 1
        for (int s = 0; s < Step; ++s) {
          down_tile<S, G>(code, scale, x, perm, out, now, now.part + s, shared);
          __syncthreads();
        }
      } else {
        up_tile<S, G>(code, scale, x, perm, out, now, shared);
      }
    };
    switch ((now.rows + 7) / 8) {
      case 1: run(std::integral_constant<int, 1>()); break;
      case 2: run(std::integral_constant<int, 2>()); break;
      case 3: run(std::integral_constant<int, 3>()); break;
      case 4: run(std::integral_constant<int, 4>()); break;
      case 5: run(std::integral_constant<int, 5>()); break;
      default: asm volatile("trap;");
    }
    __syncthreads();
  }
}

constexpr size_t aligned(size_t bytes) { return (bytes + 255) / 256 * 256; }
}  // namespace

// exl3_native.cu's
struct NativeSet {
  const void* codes[2];
  const uint8_t* scales[2];
  const float* globals[2];
  const int* slot;
  int count;
};

namespace {
template <bool Chunk>
void native_launches(cudaStream_t stream, const NativeSet* set, const void* x, const int* ids, Work* work, int* perm, half* inter, half* wide, int rows) {
  constexpr int Blocks = Units * OnUnit, Tall = Shape<Chunk>::Tall, Threads = Shape<Chunk>::Threads;
  native_plan<Tall><<<1, 1024, 0, stream>>>(ids, set->slot, set->count, rows * TOP, work, perm);
  native_strips<Chunk, false><<<Blocks, Threads, 0, stream>>>(static_cast<const uint2*>(set->codes[0]), set->scales[0], set->globals[0], x, inter, perm, work);
  native_strips<Chunk, true><<<Blocks, Threads, 0, stream>>>(static_cast<const uint2*>(set->codes[1]), set->scales[1], set->globals[1], inter, wide, perm, work);
}
}  // namespace

extern "C" {
// Bytes beside the rows themselves: the plan, the order of the routes, the activations.
size_t exl3_native_prompt_side(int rows) { return aligned(sizeof(Work)) + aligned(size_t(4) * rows * TOP) + aligned(size_t(2) * rows * TOP * INTER); }

// The rows of the native routes into wide[route], as exl3_native_rows writes them; other routes' places are left as they were.
int exl3_native_prompt_rows(cudaStream_t stream, const NativeSet* set, const void* x, const int* ids, void* side, void* wide, int rows) {
  if (rows < 7 || rows > MaxRows || set->count < 1 || set->count > E) return cudaErrorInvalidValue;
  auto* at = static_cast<char*>(side);
  auto* perm = reinterpret_cast<int*>(at + aligned(sizeof(Work)));
  auto* inter = reinterpret_cast<half*>(at + aligned(sizeof(Work)) + aligned(size_t(4) * rows * TOP));
  (rows < ChunkFrom ? native_launches<false> : native_launches<true>)(stream, set, x, ids, reinterpret_cast<Work*>(at), perm, inter, static_cast<half*>(wide), rows);
  return cudaGetLastError();
}
}
