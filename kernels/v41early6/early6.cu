// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_PP_EARLY6: a round of six rows crosses from the first board to the second in two parts.
//
//   early6_rows  behind the attention of the first stage's last layer, beside its experts: this card's quarter of the
//                residual as it stands, 123 of the 139 KB that cross on a rail. A board writes 6.2 GB/s into host memory.
//   early6_last  behind the experts' sum: this card's quarter of it, FP16, and the layer's 24 weights a row.
//   early6_take  the second board: adds the one to the other in expand_hc's order and has, on every card, the residual that
//                the first stage would have made. Its launch waits, so it stands in front of the stage's first mix.
//
// The first two are nodes of a graph, whose arguments never change: their round's number is counted in card memory, one word a
// block, which no other block touches. The number picks one of eight slots in pinned host memory and is the flag of every tile,
// raised behind the block's barrier and a system fence. A round nobody takes is harmless: its number never comes again. The third
// finds the number it waits for in a word of its own card that the host writes before each round; 0 is a forward no hand-off
// belongs to, and it leaves the residual alone. The cards of the second board pass their quarters on over NVLink into two boxes,
// used in turn: a card enters its launch i + 2 only after it has every tile of i + 1, which a neighbour writes when it has read
// all of i. A wait that runs out writes the number to the status word, and the host raises an error.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int Cards = 4, Rows = 6, Streams = 4, Width = 5120, Own = Width / Cards, Slots = 8;
constexpr int Columns = 256, Parts = Own / Columns, Tiles = Rows * Parts;  // a tile: 256 of a card's 1,280 columns in one row
constexpr int Packs = Columns / 8, Mix = 24, MixPacks = Mix / 4;           // in 16 bytes: a tile of the sum, a row's weights

struct Landing {                // one round's quarter, in pinned host memory
  uint4 rows[Tiles][Columns];   // a column's four streams, FP32
  uint4 out[Tiles][Packs];      // FP16
  uint4 mix[Rows][8];           // pre 4, post 4, comb 16; a row has a line of its own
  // [0]: rows; [1]: out, and with a row's first tile its weights. A flag has a line of its own: thirty blocks that look at one line of
  // host memory queue for it, 1.2 us each, and every other read of the card behind them (V100).
  uint32_t flag[2][Tiles][32];
  uint4 pad[48];
};
struct Box {                    // what the neighbours pass on; [k - 1]: from the card k places on. No line belongs to two tiles
  uint4 rows[Cards - 1][Tiles][Columns];
  uint4 out[Cards - 1][Tiles][Packs];
  uint4 mix[Cards - 1][Tiles][8];
  uint4 flag[Tiles + 2];        // [tile], word k: the card k places on has written its tile
};
static_assert(sizeof(Landing) == 36 * 4096 && sizeof(Box) % 128 == 0);

struct Take {
  const Landing* land;
  const uint32_t* number;       // what the host expects next, 0: nothing
  uint32_t* turns;              // [Tiles]: how many rounds this block has taken
  Box* box[Cards];              // [k]: the two boxes of the card k places on
  float *hidden, *pre;          // [6, 4, 5120], [6, 4]
  uint32_t *taken, *status;     // host memory: [Tiles], [1]
  uint64_t limit;               // ns
  int self;
};

#ifndef EARLY6_CPU
__device__ __forceinline__ uint64_t now() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint32_t fresh(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void raise(uint32_t* p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}
// Plain, so that a warp fetches whole lines of host memory; sixteen volatile bytes at a time go out singly.
__device__ __forceinline__ uint4 get(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void put(uint4* p, const uint4& v) {
  asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" : : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void fence() { asm volatile("membar.sys;" : : : "memory"); }
#endif

__global__ void early6_rows(const float* hidden, Landing* land, uint32_t* count) {
  __shared__ uint32_t number;
  const int tid = threadIdx.x, part = blockIdx.x;
  if (tid == 0) number = count[part] + 1;
  __syncthreads();
  const uint32_t n = number;
  Landing& to = land[n % Slots];
  for (int row = 0; row < Rows; ++row) {
    const int tile = row * Parts + part;
    const float* from = hidden + row * (Streams * Width) + part * Columns + tid;
    put(&to.rows[tile][tid], make_uint4(__float_as_uint(from[0]), __float_as_uint(from[Width]), __float_as_uint(from[2 * Width]),
                                        __float_as_uint(from[3 * Width])));
    __syncthreads();
    if (tid == 0) {
      fence();
      raise(to.flag[0][tile], n);
    }
  }
  if (tid == 0) count[part] = n;
}

__global__ void early6_last(const uint4* out, const uint4* pre, const uint4* post, const uint4* comb, Landing* land, uint32_t* count) {
  __shared__ uint32_t number;
  const int tid = threadIdx.x, tile = blockIdx.x, row = tile / Parts, part = tile % Parts;
  if (tid == 0) number = count[tile] + 1;
  __syncthreads();
  const uint32_t n = number;
  Landing& to = land[n % Slots];
  put(&to.out[tile][tid], get(out + row * (Width / 8) + part * Packs + tid));
  if (part == 0 && tid < MixPacks) put(&to.mix[row][tid], get(tid == 0 ? pre + row : tid == 1 ? post + row : comb + row * Streams + tid - 2));
  __syncthreads();
  if (tid == 0) {
    fence();
    raise(to.flag[1][tile], n);
    count[tile] = n;
  }
}

__global__ void early6_take(const Take a) {
  __shared__ uint32_t number;
  __shared__ uint32_t turn;
  __shared__ int late[3];  // of each wait: written before a barrier, read behind it
  __shared__ uint4 out[Cards][Packs];
  __shared__ uint4 mix[Cards][MixPacks];
  const int tid = threadIdx.x, tile = blockIdx.x, row = tile / Parts, part = tile % Parts;
  const bool sums = tid < Packs, weights = tid >= Packs && tid < Packs + MixPacks;
  const int w = tid - Packs;
  const uint64_t until = now() + a.limit;
  if (tid == 0) {
    number = fresh(a.number), turn = a.turns[tile] + 1, late[0] = 0;
    if (number) {
      while (fresh(a.land[number % Slots].flag[0][tile]) != number)
        if (now() > until) { late[0] = 1; break; }
      fence();
    }
  }
  __syncthreads();
  const uint32_t n = number;
  if (!n) return;
  const Landing& from = a.land[n % Slots];
  const int half_ = turn & 1;
  uint4 old[Cards];
  bool gone = late[0];
  if (!gone) {
    old[0] = get(&from.rows[tile][tid]);
#pragma unroll
    for (int k = 1; k < Cards; ++k) put(&a.box[k][half_].rows[Cards - k - 1][tile][tid], old[0]);
  }
  if (tid == 0) {
    late[1] = gone;
    if (!gone) {
      while (fresh(from.flag[1][tile]) != n || fresh(from.flag[1][row * Parts]) != n)
        if (now() > until) { late[1] = 1; break; }
      fence();
    }
  }
  __syncthreads();
  gone = late[1];
  if (!gone && (sums || weights)) {
    const uint4 v = get(sums ? &from.out[tile][tid] : &from.mix[row][w]);
    (sums ? out[0][tid] : mix[0][w]) = v;
#pragma unroll
    for (int k = 1; k < Cards; ++k) {
      Box& to = a.box[k][half_];
      put(sums ? &to.out[Cards - k - 1][tile][tid] : &to.mix[Cards - k - 1][tile][w], v);
    }
  }
  __syncthreads();
  const Box& mine = a.box[0][half_];
  if (tid == 0) {
    late[2] = gone;
    if (!gone) {
      fence();
#pragma unroll
      for (int k = 1; k < Cards; ++k) raise(reinterpret_cast<uint32_t*>(&a.box[k][half_].flag[tile]) + Cards - k, n);
      const uint32_t* flag = reinterpret_cast<const uint32_t*>(&mine.flag[tile]);
      while (fresh(flag + 1) != n || fresh(flag + 2) != n || fresh(flag + 3) != n)
        if (now() > until) { late[2] = 1; break; }
      fence();
    }
  }
  __syncthreads();
  gone = late[2];
  if (!gone) {
#pragma unroll
    for (int k = 1; k < Cards; ++k) {
      old[k] = get(&mine.rows[k - 1][tile][tid]);
      if (sums) out[k][tid] = get(&mine.out[k - 1][tile][tid]);
      if (weights) mix[k][w] = get(&mine.mix[k - 1][tile][w]);
    }
  }
  __syncthreads();
  if (!gone) {
    // expand_hc: the four streams in line, then the layer's output; every product and every sum rounded by itself.
#pragma unroll
    for (int k = 0; k < Cards; ++k) {
      const float *m = reinterpret_cast<const float*>(mix[k]), *post = m + Streams, *comb = m + 2 * Streams;
      const float x = __half2float(reinterpret_cast<const half*>(out[k])[tid]);
      const float r[Streams] = {__uint_as_float(old[k].x), __uint_as_float(old[k].y), __uint_as_float(old[k].z), __uint_as_float(old[k].w)};
      float* to = a.hidden + row * (Streams * Width) + (a.self + k) % Cards * Own + part * Columns + tid;
#pragma unroll
      for (int s = 0; s < Streams; ++s) {
        float v = __fmul_rn(comb[s], r[0]);
        v = __fadd_rn(v, __fmul_rn(comb[Streams + s], r[1]));
        v = __fadd_rn(v, __fmul_rn(comb[2 * Streams + s], r[2]));
        v = __fadd_rn(v, __fmul_rn(comb[3 * Streams + s], r[3]));
        to[s * Width] = __fadd_rn(v, __fmul_rn(post[s], x));
      }
    }
    // The next layer's weights: card 0's on every card.
    if (part == 0 && tid < Streams) a.pre[row * Streams + tid] = reinterpret_cast<const float*>(mix[(Cards - a.self) % Cards])[tid];
  }
  if (tid == 0) {
    if (!gone) a.turns[tile] = turn;
    raise(gone ? a.status : a.taken + tile, n);
  }
}

bool aligned(const void* p, int n) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; }
}  // namespace

extern "C" {
int64_t v41early6_landing_bytes() { return sizeof(Landing); }
int64_t v41early6_box_bytes() { return 2 * sizeof(Box); }
int v41early6_slots() { return Slots; }
int v41early6_tiles() { return Tiles; }
int v41early6_counts() { return Parts + Tiles; }

// hidden FP32 [6, 4, 5120], whole; land: the eight slots as this card sees them; count: uint32 [35], both launches' own.
int v41early6_rows(int self, const float* hidden, void* land, uint32_t* count, cudaStream_t stream) {
  if (self < 0 || self >= Cards || !aligned(hidden, 16) || !aligned(land, 128) || !aligned(count, 4)) return cudaErrorInvalidValue;
  early6_rows<<<Parts, Columns, 0, stream>>>(hidden + self * Own, static_cast<Landing*>(land), count);
  return cudaGetLastError();
}

// out FP16 [6, 5120]; pre, post FP32 [6, 4]; comb FP32 [6, 4, 4].
int v41early6_last(int self, const void* out, const float* pre, const float* post, const float* comb, void* land, uint32_t* count, cudaStream_t stream) {
  if (self < 0 || self >= Cards || !aligned(out, 16) || !aligned(pre, 16) || !aligned(post, 16) || !aligned(comb, 16) || !aligned(land, 128) ||
      !aligned(count, 4))
    return cudaErrorInvalidValue;
  early6_last<<<Tiles, Packs, 0, stream>>>(static_cast<const uint4*>(out) + self * (Own / 8), reinterpret_cast<const uint4*>(pre),
                                           reinterpret_cast<const uint4*>(post), reinterpret_cast<const uint4*>(comb), static_cast<Landing*>(land), count + Parts);
  return cudaGetLastError();
}

// boxes: the four cards' boxes, by card number; turns: uint32 [30].
int v41early6_take(int self, const void* land, void* const* boxes, const uint32_t* number, uint32_t* turns, float* hidden, float* pre, uint32_t* taken,
                   uint32_t* status, uint64_t limit, cudaStream_t stream) {
  if (self < 0 || self >= Cards || !aligned(land, 128) || !aligned(number, 4) || !aligned(turns, 4) || !aligned(hidden, 16) || !aligned(pre, 16) ||
      !aligned(taken, 4) || !aligned(status, 4) || !limit)
    return cudaErrorInvalidValue;
  Take a{};
  a.land = static_cast<const Landing*>(land), a.number = number, a.turns = turns, a.hidden = hidden, a.pre = pre;
  a.taken = taken, a.status = status, a.limit = limit, a.self = self;
  for (int k = 0; k < Cards; ++k) {
    a.box[k] = static_cast<Box*>(boxes[(self + k) % Cards]);
    if (!aligned(a.box[k], 16)) return cudaErrorInvalidValue;
  }
  early6_take<<<Tiles, Columns, 0, stream>>>(a);
  return cudaGetLastError();
}

// The number the next early6_take of this stream waits for.
int v41early6_expect(uint32_t* word, uint32_t number, cudaStream_t stream) {
  if (!aligned(word, 4)) return cudaErrorInvalidValue;
  return cudaMemcpyAsync(word, &number, sizeof number, cudaMemcpyHostToDevice, stream);  // four pageable bytes are taken at once
}
}
