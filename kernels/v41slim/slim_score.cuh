// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The scores of a round's six rows against every kept place, a card's quarter of the heads: the values of
// slim_index_score.cuh (v41decode's score_push6), one path for every length in place of two.
//
// A place's score for a row: over the row's eight heads in order, fp16(max(0, fp16(q . k)) * w), added in FP32 and
// rounded once. q . k is exact in FP32, whatever the order of adding, for all but a few heads; which ones, the guard says
// (v41idx3.cu has the proof), and those are added one product after another as the served chain does.
//
// Why another: the served one reads both sides of every tensor-core product from shared memory, 256 bytes a side for two
// clocks of arithmetic, and unfolds each key once for each block. Here a warp owns a row and keeps its eight heads in
// registers for the whole search; only the keys, unfolded once for all six warps, are read for a product.
#pragma once
#include <cuda_fp16.h>

#include <cstdint>

#include "slim_index_parts.cuh"

namespace {
constexpr int Dim = 128, Heads = 8, KeyWords = 17;           // a key: 16 words of 4-bit values, 4 bytes of scales
constexpr int Keys = 64, Sets = Keys / 32, KeyRow = 136;     // a block's keys at a time; halves from key to key in shared memory: 16 bytes of 32 keys fall on every bank four times
constexpr int kThreads = 32 * Rows;
constexpr int Limit = 11, ScaleLow = 114, ScaleHigh = 140;   // the guard: bits a sum may span, scales it takes
constexpr int NotTaken = 100, Zero = -128, Bad = 127;

struct ScoreShared {
  half key[Keys * KeyRow];
  unsigned term[Rows][Sets][128];
  int8_t high[Rows * Heads][4], low[Rows * Heads][4];  // of each head and 32 of its values: the largest and smallest bit
};
static_assert(sizeof(ScoreShared) <= 48 * 1024);

__device__ __forceinline__ half2 pairbits(unsigned v) { return __halves2half2(__ushort_as_half(v & 65535), __ushort_as_half(v >> 16)); }
// Four 4-bit values as the upper bytes of four halves.
__device__ __forceinline__ unsigned fp4(unsigned q) { return __byte_perm(0x3e3c3800, 0x46444240, q & 0x7777u) | __byte_perm(0, 0x80808080, (q >> 1) & 0x4444u); }
__device__ __forceinline__ unsigned times(unsigned a, unsigned b) {  // two halves at once
  unsigned r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// Scales the halves cannot hold as one factor; the guard never takes such a key.
__device__ __noinline__ uint4 unfold_far(uint4 h, float scale) {
  unsigned r[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 x = __half22float2(pairbits(r[j]));
    r[j] = __half_as_ushort(__float2half_rn(x.x * scale)) | unsigned(__half_as_ushort(__float2half_rn(x.y * scale))) << 16;
  }
  return make_uint4(r[0], r[1], r[2], r[3]);
}
// Eight values of a key, times 2^(scale - 127), rounded as the served chain does.
__device__ __forceinline__ uint4 unfold(unsigned code, unsigned scale) {
  const unsigned u = fp4(code), v = fp4(code >> 16);
  const uint4 h = make_uint4(__byte_perm(0, u, 0x5040), __byte_perm(0, u, 0x7060), __byte_perm(0, v, 0x5040), __byte_perm(0, v, 0x7060));
  const float f = __uint_as_float(scale << 23);
  if (scale < 103 || scale > 142) return unfold_far(h, f);
  const unsigned both = __half_as_ushort(__float2half_rn(f)) * 65537u;
  return make_uint4(times(h.x, both), times(h.y, both), times(h.z, both), times(h.w, both));
}
__device__ __forceinline__ void mma(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
template <typename Op>
__device__ __forceinline__ int lanes(int v, int from, int to, Op op) {
#pragma unroll
  for (int i = from; i < to; i *= 2) v = op(v, int(__shfl_xor_sync(0xffffffffu, v, i)));
  return v;
}

// The guard's side of a row: of each head and 32 of its values, the largest and the smallest bit in use; and the widest
// span of all eight heads. The values are on their way already: the thread that multiplies them has asked for them.
__device__ __forceinline__ int spans(const half* q, int row, int lane, ScoreShared& s) {
  const auto larger = [](int a, int b) { return max(a, b); };
  const auto smaller = [](int a, int b) { return min(a, b); };
  int widest = 0;
#pragma unroll 1
  for (int h = 0; h < Heads; ++h) {
    const uint2 x = __ldg(reinterpret_cast<const uint2*>(q + (row * Heads + h) * Dim) + lane);
    int high = Zero, low = 127;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const unsigned b = ((k < 2 ? x.x : x.y) >> (16 * (k & 1))) & 32767;
      const int e = int(b >> 10);
      const bool odd = e == 0 || e == 31;
      high = max(high, b == 0 ? Zero : odd ? Bad : e - 15);
      low = min(low, odd ? 127 : e - 25 + __ffs((b & 1023) | 1024) - 1);
    }
    high = lanes(high, 1, 8, larger), low = lanes(low, 1, 8, smaller);
    if (!(lane & 7)) s.high[row * Heads + h][lane / 8] = int8_t(high), s.low[row * Heads + h][lane / 8] = int8_t(low);
    high = lanes(high, 8, 32, larger), low = lanes(low, 8, 32, smaller);
    widest = max(widest, high == Bad ? NotTaken : high - low);
  }
  return widest;
}
// The guard's side of a key: the span of its four scales.
__device__ __forceinline__ int span(unsigned scales) {
  int low = 255, high = 0;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int e = int(scales >> (8 * g) & 255);
    low = min(low, e), high = max(high, e);
  }
  return low >= ScaleLow && high <= ScaleHigh ? high - low : NotTaken;
}
// A place the first look does not pass: head by head, the tensor cores' term if the closer look passes it, else the served
// chain's sum, one product after another. The sum, and how many heads went that way.
struct Careful {
  float total;
  int heads;
};
__device__ __noinline__ Careful careful(const ScoreShared& s, const half* q, const half* w, int row, int k, unsigned scales, uint4 terms) {
  Careful r = {0.f, 0};
#pragma unroll 1
  for (int h = 0; h < Heads; ++h) {
    int top = -1000, low = 1000;
    bool fine = span(scales) != NotTaken;
#pragma unroll 1
    for (int g = 0; g < 4; ++g) {
      const int e = s.high[row * Heads + h][g], by = int(scales >> (8 * g) & 255) - 127;
      if (e == Bad) fine = false;
      if (e == Bad || e == Zero) continue;
      top = max(top, e + by), low = min(low, int(s.low[row * Heads + h][g]) + by);
    }
    if (fine && top - low <= Limit) {
      const int from = (h & 1) | (h >> 1 & 2);
      const unsigned both = from == 0 ? terms.x : from == 1 ? terms.y : from == 2 ? terms.z : terms.w;
      r.total += __half2float(__ushort_as_half(both >> (h & 2 ? 16 : 0) & 65535));
    } else {
      float sum = 0.f;
#pragma unroll 1
      for (int d = 0; d < Dim; ++d) sum = fmaf(__half2float(q[(row * Heads + h) * Dim + d]), __half2float(s.key[k * KeyRow + d]), sum);
      const float x = __half2float(__float2half_rn(sum));
      r.total += __half2float(__float2half_rn((x > 0.f ? x : 0.f) * __half2float(w[row * Heads + h])));
      ++r.heads;
    }
  }
  return r;
}

// q [48, 128], w [48], keys [places, 17 words]. Block b of `blocks` takes places 64 b to 64 b + 63 of every 64 * blocks.
__device__ __forceinline__ void score(const half* q, const half* w, const unsigned* keys, const Parts& to, int end, int blocks, ScoreShared& s, unsigned long long* count) {
  int first = blockIdx.x * Keys;
  if (first >= end) return;
  const int tid = threadIdx.x, row = tid / 32, lane = tid & 31, step = blocks * Keys;
  // A product of the tensor cores: four threads of the same `quad` have rows and columns slot 0 to 7, two each; a thread
  // gets heads (slot & 5) and that + 2, for the four keys (slot & 2) + {0, 1, 4, 5} of its quad's eight.
  const int slot = (lane & 3) + (lane >> 2 & 4), quad = lane >> 2 & 3, column = quad * 8 + slot, head = slot & 5;
  const int carrier = (lane & 1) | (lane >> 3 & 2), at = (slot & 2) * 2 + quad;  // see `term`
  // Twelve keys a turn are unfolded by the block's threads, sixteen a key.
  constexpr int Each = kThreads / 16, Turns = (Keys + Each - 1) / Each;
  const int mine = tid / 16, word = tid % 16;
  uint4* const stage = reinterpret_cast<uint4*>(s.key + mine * KeyRow) + word;
  uint4 a[Dim / 8];
#pragma unroll
  for (int j = 0; j < Dim / 8; ++j) a[j] = __ldg(reinterpret_cast<const uint4*>(q + (row * Heads + slot) * Dim) + j);
  unsigned weight = 0;
  int widest = 0, cells = 0, heads = 0;
  unsigned code[Turns], scale[Turns], own[Sets];
  // The first pass only asks for the first keys; every later one unfolds what has come, asks for the next and multiplies.
  for (first -= step; first < end; first += step) {
    unsigned scales[Sets];
    if (first >= 0) {
#pragma unroll
      for (int j = 0; j < Turns; ++j)
        if (mine + j * Each < Keys) *reinterpret_cast<uint4*>(reinterpret_cast<half*>(stage) + j * Each * KeyRow) = unfold(code[j], scale[j]);
#pragma unroll
      for (int set = 0; set < Sets; ++set) scales[set] = own[set];
    }
    if (first + step < end) {
      const unsigned* key = keys + size_t(first + step + mine) * KeyWords;
      const uint8_t* bytes = reinterpret_cast<const uint8_t*>(key + 16) + word / 4;
#pragma unroll
      for (int j = 0; j < Turns; ++j)
        if (mine + j * Each < Keys && first + step + mine + j * Each < end) code[j] = __ldg(key + j * Each * KeyWords + word), scale[j] = __ldg(bytes + j * Each * KeyWords * 4);
      key = keys + size_t(first + step + column) * KeyWords + 16;
#pragma unroll
      for (int set = 0; set < Sets; ++set)
        if (first + step + column + set * 32 < end) own[set] = __ldg(key + set * 32 * KeyWords);
    }
    if (first < 0) {
      weight = __half_as_ushort(__ldg(w + row * Heads + head)) | unsigned(__half_as_ushort(__ldg(w + row * Heads + head + 2))) << 16;
      widest = spans(q, row, lane, s);
      continue;
    }
    __syncthreads();
    float sum[Sets][8];
#pragma unroll
    for (int e = 0; e < 8 * Sets; ++e) sum[e / 8][e % 8] = 0.f;
    const uint4* const b = reinterpret_cast<const uint4*>(s.key + column * KeyRow);
#pragma unroll
    for (int j = 0; j < Dim / 8; ++j)
#pragma unroll
      for (int set = 0; set < Sets; ++set) {
        const uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(b + j) + set * 32 * KeyRow);
        mma(sum[set], a[j].x, a[j].y, v.x, v.y);
        mma(sum[set], a[j].z, a[j].w, v.z, v.w);
      }
    // A key's eight terms are in four threads, two in each. They meet in shared memory, laid out so that the 32 lanes of
    // a store, and of the load, touch 32 different banks. The product with the weight is exact in FP32 and rounded once,
    // so one multiply of halves gives it.
#pragma unroll
    for (int set = 0; set < Sets; ++set)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int e = (k & 1) | (k & 2) * 2;
        const unsigned two = __half_as_ushort(__float2half_rn(fmaxf(sum[set][e], 0.f))) | unsigned(__half_as_ushort(__float2half_rn(fmaxf(sum[set][e + 2], 0.f)))) << 16;
        s.term[row][set][(k * 8 + at) * 4 + carrier] = times(two, weight);
      }
    __syncwarp();
    // All 64 places are one card's.
    uint16_t* const box = to.box[(first / Stripe) % Cards] + row * to.pitch + (first & ~(Top - 1)) + to.rank * Stripe + first % Stripe + column;
#pragma unroll
    for (int set = 0; set < Sets; ++set) {
      if (first + column + set * 32 >= end) continue;
      const uint4 v = *reinterpret_cast<const uint4*>(s.term[row][set] + (carrier * 8 + at) * 4);
      const float2 t02 = __half22float2(pairbits(v.x)), t13 = __half22float2(pairbits(v.y)), t46 = __half22float2(pairbits(v.z)), t57 = __half22float2(pairbits(v.w));
      float total = 0.f + t02.x + t13.x + t02.y + t13.y + t46.x + t57.x + t46.y + t57.y;
      if (widest + span(scales[set]) > Limit) {
        const Careful c = careful(s, q, w, row, set * 32 + column, scales[set], v);
        total = c.total, ++cells, heads += c.heads;
      }
      Parts::put(box + set * 32, __float2half_rn(total));
    }
    __syncthreads();
  }
  if (cells) atomicAdd(count, (unsigned long long)(cells)), atomicAdd(count + 1, (unsigned long long)(heads));
  if (!blockIdx.x && !tid) atomicAdd(count + 2, 1ull), atomicAdd(count + 3, 6ull * end);
}
}  // namespace
