// SPDX-License-Identifier: Apache-2.0
// A target layer's attention for the six rows of a round, in one launch: from what wq_b and wkv wrote to the
// quantized output that wo_a reads.
//
// It is attend6 with the launch before it taken in: _astra_prepare (astra_rope.py) turned the
// last 64 columns of every query, and normed, turned and rounded the rows' own window keys. Here a block turns the
// queries it has read. The block with a row's last 64 window keys, which are this round's own among them, makes those for
// itself and leaves them for the eight blocks that wait for it anyway. The same bytes: both products run over their inner
// index in steps of four, ascending, in one chain; the softmax adds eight neighbours in a thread, then lanes 16 8 4 2 1
// apart, then the groups of 256 keys as (0 + 2) + 1; the norm adds four neighbours, lanes 16 8 4 2 1 apart, then warps
// (0 + 2) + (1 + 3); every FP16 rounding is where it was.
//
// 60 blocks, ten a row. Each forms the scores of 64 keys, the first eight those of the chosen keys, the last two those
// of the window. The first eight then wait for the other scores of their row and form 128 output columns of eight heads.
// All 60 fit on the 80 units at once, so a block that waits never keeps another out; two workers on a card start their
// blocks in order, so only one row of a launch can be half in. A wait that is not over after WaitNs stops the program.
//
// Little program: a unit keeps 128 KB, a layer's launches have more, and what they push out is fetched from memory again.
// So a key that a row does not see is read like any other, from a row of zeros, and a head's softmax lies in one warp.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#ifdef LATE6  // one more block, for the settle before this launch (kernels/v41late6)
#include "../v41late6/balance.cuh"
#endif

namespace {
constexpr int Heads = 16, Dim = 512, Rows = 6;
constexpr int Near = 128, Far = 512, Keys = Near + Far;  // the window, then the chosen keys
constexpr int Slices = 10, Slice = Keys / Slices;
constexpr int Outs = 8, Out = 128, Half = Heads / 2;  // two halves of the heads, four of 128
#ifdef TWO  // v41turn2.so: each product in two sums, so that every warp multiplies and no chain is longer than half. Other last bits than the server's
constexpr int Parts = 2;
#else
constexpr int Parts = 1;
#endif
constexpr int Threads = 256, Warps = Threads / 32, Work = 4 * Parts;
constexpr int Packed = 288, Stage = 80;  // a key's bytes; its part of 128 values, scales as FP16
constexpr int Team = Dim / 4, Passes = Rows / (Threads / Team), Turn = 64;  // threads that make one own key, four values each
constexpr float Scale = 0.04419417382415922f;  // 512 ** -0.5
constexpr int NearSteps = 2, FarSteps = 2;  // steps of the second product in one turn of its loops
constexpr int FirstFar = 48;                // of its two sums the first has the window and this many steps of the chosen keys, the second the other 80
constexpr float ToLog2 = 1.4426950216293335f;  // 0x3fb8aa3b, as in the server's program
constexpr uint64_t WaitNs = 10'000'000'000;

struct Args {
  const half* q;             // [6, 16, 512], wq_b's output
  const half* low;           // [6, 512], wkv's output
  const float* norm;         // [512], the window keys' norm
  half* ring;                // [256, 512], the window keys of earlier positions
  const int64_t* positions;  // [6], ascending by one from the first
  const bool* valid;         // [6]
  const int* topk;           // [6, 512], chosen compressed positions, -1 for none
  const uint8_t* hot;        // [rows, 288], rows a power of two
  const float *sink, *angles;  // [16]; [>= 6, 64], a row's cos then sin (step_rope.py)
  float* scores;             // [6, 16, 640], between the blocks
  unsigned* arrived;         // [6], zero before the first launch
  half* made;                // [7, 512], the rows' own window keys, between the blocks: every row's last block writes the same; then zeros
  half* out;                 // [6, 16, 512], turned back and rounded to E4M3
  int rows, ratio;
  bool insert;               // put the rows' own keys into the ring
#ifdef STAMPS
  uint64_t* stamps;          // [60, Marks, 2]
#endif
#ifdef LATE6
  late6::Late late;
#endif
};

// One tensor-core step: c[8 x 8] += a[8 x 4] b[4 x 8]. A lane holds row (lane & 3) + 4 * (lane >> 4) of a, four places of
// K; of b the column with that number, or in row order the K lane & 3 with columns 4 * (lane >> 4) + 0..3.
__device__ __forceinline__ void row_col(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}
__device__ __forceinline__ void row_row(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}
__device__ __forceinline__ int frag_row(int lane, int i) { return (lane & 1) + (i & 2) + (lane >> 4) * 4; }
__device__ __forceinline__ int frag_col(int lane, int i) { return ((lane >> 2) & 3) * 8 + (lane & 2) + (i >> 2) * 4 + (i & 1); }
__device__ __forceinline__ half2 as_half2(uint32_t v) { return *reinterpret_cast<const half2*>(&v); }
__device__ __forceinline__ uint32_t as_bits(half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }

// 2 ** x with results under 2 ** -126 as 0. The server's keep them; no sum here that has one of 2 ** -102 feels them, and the
// others are added to 1 or more or rounded to FP16.
__device__ __forceinline__ float expo(float a) {
  float z;
  asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(__fmul_rn(a, ToLog2)));
  return z;
}
// div.full.f32 multiplies by this wherever the divisor is neither subnormal nor over 2 ** 126.
__device__ __forceinline__ float inverse(float a) {
  float z;
  asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(a));
  return z;
}
__device__ __forceinline__ float root_of(float a) {
  float z;
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(a));
  return z;
}
__device__ __forceinline__ void trap() { asm volatile("trap;"); }
__device__ __forceinline__ uint64_t now() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#ifdef STAMPS
constexpr int Marks = 8;
#define STAMP(i) if (!threadIdx.x) { a.stamps[(blockIdx.x * Marks + (i)) * 2] = now(); a.stamps[(blockIdx.x * Marks + (i)) * 2 + 1] = clock64(); }
#else
#define STAMP(i)
#endif
__device__ __forceinline__ float add(float a, float b) { return __fadd_rn(a, b); }

// Four FP4 codes, low nibble first, as the high bytes of four FP16 numbers.
__device__ __forceinline__ unsigned decode4(unsigned q) {
  const unsigned mag = __byte_perm(0x3e3c3800u, 0x46444240u, q & 0x7777u);
  return mag | __byte_perm(0, 0x80808080u, (q >> 1) & 0x4444u);
}
__device__ __forceinline__ uint2 expand4(unsigned q, half2 scale) {
  const unsigned a = decode4(q);
  const unsigned lo = __byte_perm(0, a, 0x5040), hi = __byte_perm(0, a, 0x7060);
  return make_uint2(as_bits(__hmul2(as_half2(lo), scale)), as_bits(__hmul2(as_half2(hi), scale)));
}
__device__ __forceinline__ half e4_scale(unsigned b) {
  const unsigned v = b & 127;
  return v == 127 ? __ushort_as_half(0x7fff) : __hmul(__ushort_as_half(v << 7), __ushort_as_half(0x5c00));
}
// Two scales at once, for the bytes 0 and 1 of b, as FP16.
__device__ __forceinline__ uint32_t e4_scales(unsigned b) {
  const unsigned v = __byte_perm(b, 0, 0x4140) & 0x007f007fu, none = ((v + 0x00010001u) >> 7) & 0x00010001u;
  return as_bits(__hmul2(as_half2(v << 7), as_half2(0x5c005c00u))) | none * 0x7fffu;
}
__device__ __forceinline__ half2 twice(half h) { return __halves2half2(h, h); }

// (even, odd) turned by the angle whose cosine and sine these are, each product rounded.
__device__ __forceinline__ float2 rotate(float2 v, float c, float s) {
  return make_float2(__fsub_rn(__fmul_rn(v.x, c), __fmul_rn(v.y, s)), __fadd_rn(__fmul_rn(v.x, s), __fmul_rn(v.y, c)));
}
__device__ __forceinline__ half2 turned(half2 v, float c, float s) {
  const float2 u = rotate(__half22float2(v), c, s);
  return __floats2half2_rn(u.x, u.y);
}
// E4M3 round trip with an exact power-of-two scale, as astra_rope._qdq_groups.
__device__ __forceinline__ int trip_exponent(float amax) {
  const float t = __fmul_rn(fmaxf(amax, 1.0e-4f), 1.0f / 448.0f);
  return ((__float_as_int(t) + 0x7fffff) & 0x7f800000) - (6 << 23);
}
__device__ __forceinline__ float trip(float x, int lowest) {
  const float a = fabsf(x);
  const int e = max(__float_as_int(a) & 0x7f800000, lowest);
  const float bias = __int_as_float(e + (20 << 23));
  return copysignf(__fsub_rn(__fadd_rn(a, bias), bias), x);
}

// Four of a group's 128 values, which one warp holds.
__device__ __forceinline__ uint2 tripped(half2 x, half2 y) {
  const float2 f = __half22float2(x), g = __half22float2(y);
  float most = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(g.x), fabsf(g.y)));
#pragma unroll
  for (int d = 16; d; d >>= 1) most = fmaxf(most, __shfl_xor_sync(~0u, most, d));
  const int lowest = trip_exponent(most);
  return make_uint2(as_bits(__floats2half2_rn(trip(f.x, lowest), trip(f.y, lowest))), as_bits(__floats2half2_rn(trip(g.x, lowest), trip(g.y, lowest))));
}

// Shared memory of a block, in bytes. Chosen keys (blocks 0..7): queries, this block's 128 values of all 512 keys, the
// 64 keys to score with their scales, where all 512 lie; then, over what the scores have left, probabilities and the
// window's 128 columns. Window (blocks 8, 9): queries, 64 keys as FP16, and room for the own keys.
constexpr int K = 1024;
constexpr int QueryAt = 0, StageAt = 16 * K, CodeAt = 56 * K, ScaleAt = 72 * K, PlaceAt = 76 * K, NearAt = 16 * K;
constexpr int OwnAt = 80 * K, ProbAt = 0, WindowAt = 56 * K, ScoreAt = 88 * K, SharedBytes = 92 * K;
constexpr int LaterAt = 80 * K, MoreAt = 10 * K;  // second sums: of the scores, where the own keys were; of the outputs, behind the probabilities
static_assert(StageAt + Far * Stage == CodeAt && CodeAt + Slice * Dim / 2 == ScaleAt && ScaleAt + Slice * 32 <= PlaceAt && PlaceAt + Far * 8 <= ScoreAt);
static_assert(NearAt + Slice * Dim * 2 == OwnAt && OwnAt + Passes * Threads * 16 == SharedBytes && WindowAt + Near * Out * 2 == ScoreAt);
static_assert(ProbAt + Half * Keys * 2 <= StageAt && ScoreAt + Heads * Slice * 4 == SharedBytes);
static_assert(LaterAt >= PlaceAt + Far * 8 && LaterAt + Heads * Slice * 4 <= ScoreAt && MoreAt >= ProbAt + Half * Keys * 2 && MoreAt + Half * Out * 4 <= StageAt);

template <class T>
__device__ __forceinline__ T* in(uint8_t* shared, int at) { return reinterpret_cast<T*>(shared + at); }

// What a row sees of the window: its key k has position first + k. From `start` on they are this round's own.
struct Window {
  int first, start;
  bool valid;
  __device__ __forceinline__ Window(const Args& a, int row)
      : first(int(a.positions[row]) - (Near - 1)), start(int(a.positions[0])), valid(a.valid[row]) {}
  __device__ __forceinline__ bool sees(int k) const { return valid && first + k >= 0 && first + k - start < Rows; }
  // Where it lies; zeros where the row does not see it.
  __device__ __forceinline__ const half* key(const Args& a, int k) const {
    const int at = first + k;
    const half* lies = at >= start ? a.made + (at - start) * Dim : a.ring + (at & 255) * Dim;
    return sees(k) ? lies : a.made + Rows * Dim;
  }
};

// The queries, [half of the heads][64 pieces][head], so that eight lanes read 128 bytes in a row.
__device__ __forceinline__ void ask(const Args& a, int row, uint4 (&q)[4], float2 (&angle)[2]) {
  const int t = threadIdx.x;
  const uint4* query = reinterpret_cast<const uint4*>(a.q) + (row * Heads + (t & 7)) * 64 + (t >> 3);
#pragma unroll
  for (int i = 0; i < 4; ++i) q[i] = __ldg(query + (i >> 1) * Half * 64 + (i & 1) * 32);
  const float2* from = reinterpret_cast<const float2*>(a.angles + row * Turn) + ((t >> 4) & 7) * 2 + (t & 1);
  angle[0] = __ldg(from), angle[1] = __ldg(from + Turn / 4);
}
// After a barrier: the last eight pieces turned, two pairs a thread. t = [half of the heads][piece][head][half of a piece].
__device__ __forceinline__ void turn(const float2 (&angle)[2], uint8_t* shared) {
  const int t = threadIdx.x;
  uint2* at = in<uint2>(shared, QueryAt) + ((t >> 7) * 512 + (Dim - Turn) / 8 * 8 + ((t >> 1) & 63)) * 2 + (t & 1);
  const uint2 v = *at;
  *at = make_uint2(as_bits(turned(as_half2(v.x), angle[0].x, angle[1].x)), as_bits(turned(as_half2(v.y), angle[0].y, angle[1].y)));
}

// The chosen keys. First where they lie, then after a barrier their codes. `kept`: which of the keys to score the row sees.
__device__ __forceinline__ void find(const Args& a, int row, int slice, uint8_t* shared, bool* kept) {
  const int t = threadIdx.x;
  int r[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) r[i] = __ldg(a.topk + row * Far + i * Threads + t);
  const int seen = a.valid[row] ? (int(a.positions[row]) + 1) >> (a.ratio - 1) : 0;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const bool sees = r[i] >= 0 && r[i] < seen;
    in<const uint8_t*>(shared, PlaceAt)[i * Threads + t] = sees ? a.hot + size_t(r[i] & (a.rows - 1)) * Packed : reinterpret_cast<const uint8_t*>(a.made + Rows * Dim);
    if ((i * Threads + t) / Slice == slice) kept[t % Slice] = sees;
  }
}
__device__ __forceinline__ void bring(int slice, uint8_t* shared) {
  const int t = threadIdx.x, part = slice & 3;
  const uint8_t* const* place = in<const uint8_t*>(shared, PlaceAt);
  const uint8_t* own = place[slice * Slice + (t & 63)] + (t >> 6) * 16;
  uint4 code[8], mine[4], scales;
  uint2 scale[2];
#pragma unroll
  for (int i = 0; i < 8; ++i) code[i] = __ldg(reinterpret_cast<const uint4*>(place[i * 64 + (t >> 2)] + part * 64 + (t & 3) * 16));
#pragma unroll
  for (int i = 0; i < 4; ++i) mine[i] = __ldg(reinterpret_cast<const uint4*>(own + i * 64));
  if (t < 2 * Slice) scales = __ldg(reinterpret_cast<const uint4*>(own + 256));
#pragma unroll
  for (int i = 0; i < 2; ++i) scale[i] = __ldg(reinterpret_cast<const uint2*>(place[i * Threads + t] + 256) + part);
#pragma unroll
  for (int i = 0; i < 8; ++i) reinterpret_cast<uint4*>(shared + StageAt + (i * 64 + (t >> 2)) * Stage)[t & 3] = code[i];
#pragma unroll
  for (int i = 0; i < 4; ++i) in<uint4>(shared, CodeAt)[(i * 4 + (t >> 6)) * Slice + (t & 63)] = mine[i];
  if (t < 2 * Slice) in<uint4>(shared, ScaleAt)[t] = scales;  // [2][key]: sixteen scales
#pragma unroll 1
  for (int i = 0; i < 2; ++i) {
    const uint2 s = i ? scale[1] : scale[0];
    *reinterpret_cast<uint4*>(shared + StageAt + (i * Threads + t) * Stage + 64) = make_uint4(e4_scales(s.x), e4_scales(s.x >> 16), e4_scales(s.y), e4_scales(s.y >> 16));
  }
}
// The window's columns for the second product, [warp][32 steps][4 keys][32 columns]. After the row's last block has left the own keys.
__device__ __forceinline__ void bring_window(const Args& a, int row, int part, uint8_t* shared) {
  const int t = threadIdx.x;
  const Window w(a, row);
  uint4 v[8];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint4* key = reinterpret_cast<const uint4*>(w.key(a, i * 64 + (t >> 2)) + part * Out) + (t & 3);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j * 2 + i] = __ldcg(key + j * 4);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) in<uint4>(shared, WindowAt)[i * Threads + t] = v[i];
}

// The rows' own window keys. Threads 0..127 make those of rows 0 2 4, the others those of 1 3 5; a thread has four
// neighbouring values of each, so a warp has one group of 128 of the rounding.
__device__ __forceinline__ void own_sums(const Args& a, uint8_t* shared, float (*sums)[Warps]) {
  const int t = threadIdx.x, second = t / Team;
  uint2 raw[Passes];
#pragma unroll
  for (int p = 0; p < Passes; ++p) raw[p] = __ldg(reinterpret_cast<const uint2*>(a.low) + (2 * p + second) * Team + t % Team);
#pragma unroll 1
  for (int p = 0; p < Passes; ++p) {
    const uint2 now = p == 0 ? raw[0] : p == 1 ? raw[1] : raw[2];
    const float2 x = __half22float2(as_half2(now.x)), y = __half22float2(as_half2(now.y));
    in<float4>(shared, OwnAt)[p * Threads + t] = make_float4(x.x, x.y, y.x, y.y);
    float sum = add(add(add(__fmul_rn(x.x, x.x), __fmul_rn(x.y, x.y)), __fmul_rn(y.x, y.x)), __fmul_rn(y.y, y.y));
#pragma unroll
    for (int d = 16; d; d >>= 1) sum = add(sum, __shfl_xor_sync(~0u, sum, d));
    if (t % 32 == 0) sums[p][t / 32] = sum;
  }
}
// After a barrier: normed, turned, rounded; to this block's keys, to the row's other blocks, and the row's own to the ring.
__device__ __forceinline__ void own_keys(const Args& a, int row, const float (*sums)[Warps], uint8_t* shared) {
  const int t = threadIdx.x, at = t % Team, second = t / Team, pair = 2 * (at - (Team - Turn / 4));
  const Window w(a, row);
  const float4 by = __ldg(reinterpret_cast<const float4*>(a.norm) + at);
#pragma unroll 1
  for (int p = 0; p < Passes; ++p) {
    const int j = 2 * p + second;
    const float* s = sums[p] + second * 4;
    const float root = root_of(add(__fmul_rn(add(add(s[0], s[2]), add(s[1], s[3])), 1.f / Dim), 1.0e-20f));
    const float4 v = in<float4>(shared, OwnAt)[p * Threads + t];
    half2 x = __floats2half2_rn(__fmul_rn(__fmul_rn(v.x, root), by.x), __fmul_rn(__fmul_rn(v.y, root), by.y));
    half2 y = __floats2half2_rn(__fmul_rn(__fmul_rn(v.z, root), by.z), __fmul_rn(__fmul_rn(v.w, root), by.w));
    if (pair >= 0) {
      const float* angle = a.angles + j * Turn + pair;
      const float2 c = __ldg(reinterpret_cast<const float2*>(angle)), z = __ldg(reinterpret_cast<const float2*>(angle + Turn / 2));
      x = turned(x, c.x, z.x), y = turned(y, c.y, z.y);
    }
    const uint2 made = tripped(x, y);
    const int key = w.start + j - w.first - (Near - Slice);
    reinterpret_cast<uint2*>(a.made)[j * Team + at] = made;
    if (w.valid && key < Slice) in<uint2>(shared, NearAt)[((at >> 1) * Slice + key) * 2 + (at & 1)] = made;
    // The ring's place held position - 256, which no row of this round sees.
    if (j == row && a.insert && w.valid && a.positions[row] >= 0) reinterpret_cast<uint2*>(a.ring + (a.positions[row] & 255) * Dim)[at] = made;
  }
}
// 64 keys of the window but the own ones: a key's number is t % 64, a quarter of its values t / 64.
__device__ __forceinline__ void bring_near(const Args& a, int row, int from, uint8_t* shared, bool* kept) {
  const int t = threadIdx.x, k = from + (t & 63);
  const Window w(a, row);
  if (t < Slice) kept[t] = w.sees(k);
  if (w.valid && w.first + k >= w.start) return;
  const uint4* key = reinterpret_cast<const uint4*>(w.key(a, k)) + (t >> 6) * 16;
  uint4 v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = __ldg(key + i);
#pragma unroll
  for (int i = 0; i < 16; ++i) in<uint4>(shared, NearAt)[((t >> 6) * 16 + i) * Slice + (t & 63)] = v[i];
}

// Scores of one warp: eight heads, 32 keys, one chain over the 512 values, or over half of them.
__device__ __forceinline__ void near_scores(float (&c)[8], const uint4* q, const uint4* key) {
#pragma unroll 2
  for (int i = 0; i < 64 / Parts; ++i) {
    const uint4 x = q[i * 8], k = key[i * Slice];
    row_col(c, x.x, x.y, k.x, k.y);
    row_col(c, x.z, x.w, k.z, k.w);
  }
}
__device__ __forceinline__ void far_scores(float (&c)[8], const uint4* q, const uint4* key, const uint8_t* scales) {
#pragma unroll 1
  for (int m = 0; m < 32 / Parts; ++m) {  // sixteen values, which have one scale
    const uint2 code = reinterpret_cast<const uint2*>(key + (m >> 1) * Slice)[m & 1];
    const half2 scale = twice(e4_scale(scales[(m >> 4) * Slice * 16 + (m & 15)]));
    const uint4 x = q[m * 16], y = q[m * 16 + 8];
    const uint2 a = expand4(code.x, scale), b = expand4(code.x >> 16, scale), d = expand4(code.y, scale), e = expand4(code.y >> 16, scale);
    row_col(c, x.x, x.y, a.x, a.y);
    row_col(c, x.z, x.w, b.x, b.y);
    row_col(c, y.x, y.y, d.x, d.y);
    row_col(c, y.z, y.w, e.x, e.y);
  }
}

// Lanes 16 8 4 2 1 apart.
__device__ __forceinline__ float over(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = add(x, __shfl_xor_sync(~0u, x, i));
  return x;
}

// Probabilities of eight heads, one a warp. A thread has eight neighbouring keys of the first 256, of the second 256 and
// of the last 128. Those are for lanes 0..15; the others add zeros there, so all three sums have one form.
__device__ __forceinline__ void probabilities(const Args& a, int row, int head0, uint2* prob) {
  const int head = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float4* s = reinterpret_cast<const float4*>(a.scores + size_t(row * Heads + head0 + head) * Keys) + lane * 2;
  float e[3][8], third[3];
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    float4 v = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY), w = v;
    if (r < 2 || lane < 16) v = __ldcg(s + r * 64), w = __ldcg(s + r * 64 + 1);
    e[r][0] = v.x, e[r][1] = v.y, e[r][2] = v.z, e[r][3] = v.w, e[r][4] = w.x, e[r][5] = w.y, e[r][6] = w.z, e[r][7] = w.w;
  }
  const float sink = __ldg(a.sink + head0 + head);
  float peak = sink;
#pragma unroll
  for (int i = 0; i < 24; ++i) peak = fmaxf(peak, e[i / 8][i % 8]);
#pragma unroll
  for (int i = 16; i; i >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, i));
#pragma unroll
  for (int r = 0; r < 3; ++r) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      e[r][i] = expo(__fsub_rn(e[r][i], peak));
      third[r] = i ? add(third[r], e[r][i]) : e[r][0];
    }
    third[r] = over(third[r]);
  }
  const float part = inverse(add(add(add(third[0], third[2]), third[1]), expo(__fsub_rn(sink, peak))));
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    if (r == 2 && lane >= 16) break;
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = as_bits(__floats2half2_rn(__fmul_rn(e[r][2 * i], part), __fmul_rn(e[r][2 * i + 1], part)));
    // [160 steps of four keys][head]
#pragma unroll
    for (int i = 0; i < 2; ++i) prob[((r * 32 + lane) * 2 + i) * Half + head] = make_uint2(w[2 * i], w[2 * i + 1]);
  }
}

// Eight heads by 32 columns, one chain over the 640 keys, or over one part of them.
__device__ __forceinline__ void values(const uint2* prob, const uint2* window, const uint8_t* stage, float (&c)[8]) {
  const bool later = Parts == 2 && threadIdx.x >= Threads / 2;
  const int warp = Parts == 2 ? (threadIdx.x >> 5) & 3 : threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int k = lane & 3, col = warp * 32 + ((lane >> 2) & 3) * 8 + (lane >> 4) * 4;
  prob += k + (lane >> 4) * 4;
  window += (warp * 512 + k * 4) * 2 + (col & 31) / 4;
#pragma unroll (NearSteps)
  for (int m = 0; m < (later ? 0 : Near / 4); ++m) {
    const uint2 w = prob[m * Half], b = window[m * 32];
    row_row(c, w.x, w.y, b.x, b.y);
  }
  prob += Near / 4 * Half;
  stage += k * Stage;
  if (later) prob += FirstFar * Half, stage += FirstFar * 4 * Stage;
#pragma unroll (FarSteps)
  for (int m = 0; m < (Parts == 1 ? Far / 4 : later ? Far / 4 - FirstFar : FirstFar); ++m) {
    const uint8_t* at = stage + m * 4 * Stage;
    const uint2 w = prob[m * Half];
    const uint2 b = expand4(*reinterpret_cast<const uint16_t*>(at + col / 2), twice(*reinterpret_cast<const half*>(at + 64 + col / 16 * 2)));
    row_row(c, w.x, w.y, b.x, b.y);
  }
}

__global__ void __launch_bounds__(Threads, 1) turn6_kernel(const __grid_constant__ Args a) {
#ifdef LATE6
  if (blockIdx.x == Rows * Slices) return late6::coefficients(a.late);
#endif
  extern __shared__ __align__(16) uint8_t shared[];
  __shared__ bool kept[Slice];
  __shared__ float sums[Passes][Warps];
  float* score = in<float>(shared, ScoreAt);  // [16, 64]
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int row = blockIdx.x / Slices, slice = blockIdx.x % Slices;
  const int out = slice & 3, head0 = (slice >> 2) * Half;  // of the first eight blocks
  const bool second = slice < Outs, work = warp < Work;
  // Of the row's 640 keys the chosen ones come last.
  const int first = second ? Near + slice * Slice : (slice - Outs) * Slice;

  STAMP(0)
  {
    uint4 q[4];
    float2 angle[2];
    ask(a, row, q, angle);
    if (second) {
      find(a, row, slice, shared, kept);
    } else {
      bring_near(a, row, (slice - Outs) * Slice, shared, kept);
      if (slice == Slices - 1) own_sums(a, shared, sums);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) in<uint4>(shared, QueryAt)[(i >> 1) * 512 + (i & 1) * 256 + t] = q[i];
    __syncthreads();
    turn(angle, shared);
    if (second)
      bring(slice, shared);
    else if (slice == Slices - 1)
      own_keys(a, row, sums, shared);
  }
  __syncthreads();
  STAMP(1)
  if (work) {
    const int part = Parts == 2 ? warp >> 2 : 0, heads = Parts == 2 ? (warp >> 1) & 1 : warp >> 1;
    const int r = (lane & 3) + (lane >> 4) * 4, half0 = heads * Half;
    const int key = (warp & 1) * 32 + ((lane >> 2) & 3) * 8 + r;
    const uint4* q = in<uint4>(shared, QueryAt) + heads * 512 + r + part * 256;  // of 64 pieces of eight values, and so the keys'
    float c[8] = {};
    if (second)
      far_scores(c, q, in<uint4>(shared, CodeAt) + key + part * 8 * Slice, shared + ScaleAt + key * 16 + part * 16 * Slice);
    else
      near_scores(c, q, in<uint4>(shared, NearAt) + key + part * 32 * Slice);
    float* to = part ? in<float>(shared, LaterAt) : score;
#pragma unroll
    for (int i = 0; i < 8; i += 2)
      *reinterpret_cast<float2*>(to + (half0 + frag_row(lane, i)) * Slice + (warp & 1) * 32 + frag_col(lane, i)) = make_float2(c[i], c[i + 1]);
  }
  __syncthreads();
  STAMP(2)
  {
    const int head = t >> 4, k = (t & 15) * 4;
    const float4 v = *reinterpret_cast<const float4*>(score + head * Slice + k);
    float s[4] = {v.x, v.y, v.z, v.w};
    if (Parts == 2) {
      const float4 u = *reinterpret_cast<const float4*>(in<float>(shared, LaterAt) + head * Slice + k);
      s[0] = add(v.x, u.x), s[1] = add(v.y, u.y), s[2] = add(v.z, u.z), s[3] = add(v.w, u.w);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = kept[k + i] ? __fmul_rn(Scale, s[i]) : -INFINITY;
    *reinterpret_cast<float4*>(a.scores + (size_t(row) * Heads + head) * Keys + first + k) = make_float4(s[0], s[1], s[2], s[3]);
  }
  __threadfence();
  __syncthreads();
  // A row's counter: ten arrivals, then one by each of the eight that saw them, and it is
  // zero again for the next launch. None of the eight counts before it has seen ten.
  unsigned* arrived = a.arrived + row;
  if (!t) atomicInc(arrived, Slices + Outs - 1);
  if (!second) {
    STAMP(7)
    return;
  }
  if (!t) {
    const uint64_t until = now() + WaitNs;
    while (*const_cast<const volatile unsigned*>(arrived) < Slices)
      if (now() > until) trap();
    __threadfence();
    atomicInc(arrived, Slices + Outs - 1);
  }
  __syncthreads();
  STAMP(3)
  bring_window(a, row, out, shared);  // the keys that were scored have made room
  probabilities(a, row, head0, in<uint2>(shared, ProbAt));
  __syncthreads();
  STAMP(4)

  half* made = in<half>(shared, ScoreAt);  // [8 heads][128 columns]; of two sums each lies in FP32
  if (work) {
    float c[8] = {};
    values(in<uint2>(shared, ProbAt), in<uint2>(shared, WindowAt), shared + StageAt, c);
    float* to = in<float>(shared, warp >> 2 ? MoreAt : ScoreAt);
#pragma unroll
    for (int i = 0; i < 8; i += 2)
      if (Parts == 2)
        *reinterpret_cast<float2*>(to + frag_row(lane, i) * Out + (warp & 3) * 32 + frag_col(lane, i)) = make_float2(c[i], c[i + 1]);
      else
        *reinterpret_cast<half2*>(made + frag_row(lane, i) * Out + warp * 32 + frag_col(lane, i)) = __floats2half2_rn(c[i], c[i + 1]);
  }
  __syncthreads();
  STAMP(5)
  // A warp a head: turned back, and rounded by the greatest of its 128 columns.
  half2 x, y;
  if (Parts == 2) {
    const float4 v = in<float4>(shared, ScoreAt)[t], u = in<float4>(shared, MoreAt)[t];
    x = __floats2half2_rn(add(v.x, u.x), add(v.y, u.y)), y = __floats2half2_rn(add(v.z, u.z), add(v.w, u.w));
  } else {
    const uint2 v = reinterpret_cast<const uint2*>(made)[t];
    x = as_half2(v.x), y = as_half2(v.y);
  }
  if (out == 3 && lane >= 32 - Turn / 4) {
    const float2* angle = reinterpret_cast<const float2*>(a.angles + row * Turn) + lane - (32 - Turn / 4);
    const float2 c = __ldg(angle), z = __ldg(angle + Turn / 4);
    // 0 - s, as the server writes it: at position 0 the sine stays +0.
    x = turned(x, c.x, __fsub_rn(0.f, z.x)), y = turned(y, c.y, __fsub_rn(0.f, z.y));
  }
  reinterpret_cast<uint2*>(a.out + (size_t(row) * Heads + head0) * Dim + warp * Dim + out * Out)[lane] = tripped(x, y);
  STAMP(7)
}
}  // namespace

#ifdef TWO
extern "C" int turn2() { return Parts; }  // which form this library's turn6 has; it takes a settle's rest
#endif
// at: q, low, norm, ring, positions, valid, topk, hot, sink, angles, scores, arrived, made, out, and in a build with stamps their
// place. Returns the runtime's error.
extern "C" int turn6(void* const* at, int rows, int ratio, int insert, cudaStream_t stream) {
  Args a{};
  a.q = static_cast<const half*>(at[0]), a.low = static_cast<const half*>(at[1]), a.norm = static_cast<const float*>(at[2]);
  a.ring = static_cast<half*>(at[3]), a.positions = static_cast<const int64_t*>(at[4]), a.valid = static_cast<const bool*>(at[5]);
  a.topk = static_cast<const int*>(at[6]), a.hot = static_cast<const uint8_t*>(at[7]);
  a.sink = static_cast<const float*>(at[8]), a.angles = static_cast<const float*>(at[9]);
  a.scores = static_cast<float*>(at[10]), a.arrived = static_cast<unsigned*>(at[11]), a.made = static_cast<half*>(at[12]), a.out = static_cast<half*>(at[13]);
  a.rows = rows, a.ratio = ratio, a.insert = insert;
#ifdef STAMPS
  a.stamps = static_cast<uint64_t*>(at[14]);
#endif
  // Above 48 KB a card refuses the launch unless the kernel has asked for it on that device.
  if (const auto rc = cudaFuncSetAttribute(turn6_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes)) return rc;
  int blocks = Rows * Slices;
#ifdef LATE6  // six places more: the partial sums (null: no settle waits), scales, bases, and where the coefficients go
  auto f = [&](int i) { return static_cast<float*>(at[14 + i]); };
  a.late = {f(0), f(1), f(2), f(3), f(4), f(5)}, blocks += a.late.sums != nullptr;
#endif
  turn6_kernel<<<blocks, Threads, SharedBytes, stream>>>(a);
  return cudaGetLastError();
}
