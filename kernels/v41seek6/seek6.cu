// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_SEEK6: the first launch of a round's index search (v41index.so, VLLM_V41_INDEX_OWN6): a card's part of every
// place's score for the six rows, into the mailbox of the card the place belongs to. The same halves; the search's other
// launches do not change.
//
// A place's score for a row: over the row's eight heads in order, fp16(max(0, fp16(q . k)) * w), added in FP32 and rounded
// once. q and the keys are 4-bit values times a power of two for 32 of them, so q . k is exact in FP32 in any order of
// adding, but for a few; which ones, the guard says (its proof: v41idx3.cu), and those are added one product after another.
//
// Why another: the served one holds the heads as the rows of the tensor cores' multiply and reads them, or both sides, from
// shared memory for every step: 256 bytes a side for two clocks of arithmetic. Here the keys are the rows. A warp is a block
// and has the eight heads of two rows in its registers for the whole search; it takes 32 keys at a time, a key a lane, unfolded
// where it is used. Two rows and not three: a quarter of a unit keeps 12 KB of program, and with three the loop had 15.7.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int Rows = 6, Heads = 8, Dim = 128, Words = Dim / 8, KeyWords = Words + 1;  // a key: 128 values of 4 bits, 4 bytes of scales
constexpr int Cards = 4, Top = 512, Stripe = Top / Cards;                            // place n belongs to card (n >> 7) & 3
constexpr int Each = 2, Keys = 32, Sets = 213, Blocks = Sets * Rows / Each;            // rows a warp, keys at a time, warps of other keys
constexpr int Counts = Rows * 2048 + Rows;                                           // v41index's Work: the last search's counts
constexpr int Limit = 11, ScaleLow = 114, ScaleHigh = 140, NotTaken = 100;           // the guard: bits a sum may span, scales it takes
constexpr unsigned Full = 0xffffffffu, Empty = 0xffffu;                              // Empty: a half no scorer makes, "not there yet"

struct Args {
  uint16_t* box[Cards];  // [6, pitch]
  const half* q;         // [48, 128]
  const unsigned* w;     // [48] halves
  const unsigned* keys;  // [places, 17]
  const int64_t* pos;    // [6]
  const bool* valid;     // [6]
  unsigned long long* count;
  int* work;
  int rank, pitch, places, second;  // second: 1 if only every second token has a place
};

__device__ __forceinline__ half2 halves(unsigned v) { return __halves2half2(__ushort_as_half(v & 65535), __ushort_as_half(v >> 16)); }
__device__ __forceinline__ unsigned bits(half a, half b) { return __half_as_ushort(a) | unsigned(__half_as_ushort(b)) << 16; }
__device__ __forceinline__ unsigned times(unsigned a, unsigned b) {  // two halves at once
  unsigned r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ void mma(float (&c)[8], unsigned ax, unsigned ay, unsigned bx, unsigned by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}

// The upper bytes of the halves 0 .5 1 1.5 | 2 3 4 6, times 2^(scale - 127): the exponent is two bits up in that byte.
struct Table {
  unsigned low, high;
  __device__ __forceinline__ explicit Table(unsigned scale)
      : low(scale * 0x04040400u + (0x3e3c3800u - 127u * 0x04040400u)), high(scale * 0x04040404u + (0x46444240u - 127u * 0x04040404u)) {}
};
__device__ __forceinline__ uint4 unfold(unsigned code, Table t) {
  const unsigned up = code << 4;  // a value's sign: the highest bit of a byte of `up` or of `code`
  unsigned size;
  asm("and.b32 %0, %1, 0x77777777;" : "=r"(size) : "r"(code));  // one instruction; written in C it becomes two
  const unsigned u = __byte_perm(t.low, t.high, size) | (__byte_perm(up, code, 0x5140) & 0x80808080u);
  const unsigned v = __byte_perm(t.low, t.high, size >> 16) | (__byte_perm(up, code, 0x7362) & 0x80808080u);
  return make_uint4(__byte_perm(0, u, 0x5040), __byte_perm(0, u, 0x7060), __byte_perm(0, v, 0x5040), __byte_perm(0, v, 0x7060));
}

// The guard's side of a row: of each head, how many bits lie between the largest and the smallest in use; the most of the
// eight. A lane looks at one head and 32 of its values. A value 2^e or 1.5 * 2^e, by its exponent field: a one at e + 1, and
// one at e for the 1.5. Zero leaves its one at 1; a one at 0 (subnormal, infinite, no number) or at 2 (which could hide
// behind zero's) or a longer fraction: not taken.
__device__ __forceinline__ int spans(const uint4* q) {
  unsigned ones = 0, rest = 0;
#pragma unroll 1
  for (int j = 0; j < 4; ++j) {
    const uint4 x = __ldg(q + j);
    const unsigned v[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const unsigned a = (v[i] >> 9 & 1) | 2, b = (v[i] >> 25 & 1) | 2;
      ones |= __funnelshift_l(a, a, v[i] >> 10) | __funnelshift_l(b, b, v[i] >> 26);
      rest |= v[i];
    }
  }
#pragma unroll
  for (int d = 4; d < 16; d *= 2) ones |= __shfl_xor_sync(Full, ones, d), rest |= __shfl_xor_sync(Full, rest, d);
  const bool fine = !(ones & 5) && !(rest & 0x01ff01ffu);
  ones &= ~2u;
  int most = !fine ? NotTaken : ones ? 32 - __clz(ones) - __ffs(ones) : 0;
#pragma unroll
  for (int d = 1; d < 32; d = d == 2 ? 16 : 2 * d) most = max(most, int(__shfl_xor_sync(Full, most, d)));
  return most;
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

// One score by the served chain: a lane adds the 128 products of the head in its slot, one after another. The key and the
// head are asked for at once, a piece of 32 bytes a lane; the values of a word are unfolded as the loop above does, or one by
// one where a scale is out of its table's reach.
__device__ __forceinline__ half chained(const Args& a, int row, int place, int slot, int quad, unsigned scales, bool usual, unsigned& ahead) {
  const uint4* q = reinterpret_cast<const uint4*>(a.q + (row * Heads + slot) * Dim);
  const unsigned* key = a.keys + size_t(place) * KeyWords;
  ahead &= __ldg(key + 4 * quad) & __ldg(&q[2 * quad].x) & __ldg(&q[2 * quad + 8].x);
  float sum = 0.f;
#pragma unroll 1
  for (int j = 0; j < Words; ++j) {
    const uint4 x = __ldg(q + j);
    const unsigned v[4] = {x.x, x.y, x.z, x.w}, code = __ldg(key + j), power = scales >> (j / 4 * 8) & 255;
    uint4 k;
    if (usual) {
      k = unfold(code, Table(power));
    } else {
      const float scale = __uint_as_float(power << 23);
      unsigned pair[4];
#pragma unroll 1
      for (int i = 0; i < 4; ++i) {
        unsigned two = 0;
#pragma unroll
        for (int o = 0; o < 2; ++o) {
          const unsigned n = code >> (8 * i + 4 * o), size = __byte_perm(0x3e3c3800u, 0x46444240u, n & 7) & 255;
          two |= unsigned(__half_as_ushort(__float2half_rn(__half2float(__ushort_as_half((size | (n & 8) << 4) << 8)) * scale))) << (16 * o);
        }
        (i == 0 ? pair[0] : i == 1 ? pair[1] : i == 2 ? pair[2] : pair[3]) = two;
      }
      k = make_uint4(pair[0], pair[1], pair[2], pair[3]);
    }
    const unsigned u[4] = {k.x, k.y, k.z, k.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(halves(v[i])), g = __half22float2(halves(u[i]));
      sum = fmaf(f.x, g.x, sum), sum = fmaf(f.y, g.y, sum);
    }
  }
  const float s = fmaxf(__half2float(__float2half_rn(sum)), 0.f), w = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(a.w) + row * Heads + slot)));
  const float term = __half2float(__float2half_rn(s * w));
  float total = 0.f;
#pragma unroll
  for (int h = 0; h < Heads; ++h) total += __shfl_sync(Full, term, (h & 3) | (h & 4) << 2);
  return __float2half_rn(total);
}

// A key on its way to this unit, nothing done with it yet: its 68 bytes lie in three pieces of 32, and words 0, 8 and 16 are in one each.
__device__ __forceinline__ unsigned touch(const unsigned* key) { return __ldg(key) & __ldg(key + 8) & __ldg(key + 16); }
// A half as the mailbox takes it.
__device__ __forceinline__ uint16_t sent(half h) {
  const unsigned u = __half_as_ushort(h);
  return uint16_t(u == Empty ? 0x7fffu : u);
}

__global__ void __launch_bounds__(Keys, 8) seek6_score(const __grid_constant__ Args a) {
  // Four lanes of the same `quad` have rows and columns slot 0 to 7, two each. A lane's row is its key; its column is the
  // head `slot`. Of the product it gets keys (slot & 5) and that + 2, for the heads (slot & 2) + {0, 1, 4, 5}.
  const int lane = threadIdx.x, row = blockIdx.x % (Rows / Each) * Each, slot = (lane & 3) | (lane >> 2 & 4), quad = lane >> 2 & 3, mine = quad * 8 + slot;
  const int begin = blockIdx.x / (Rows / Each) * Keys, step = Sets * Keys;
  const bool upper = slot & 2;
  // No card counts again before its next launch.
  static_assert(Blocks * Keys >= Counts);
  if (const int i = blockIdx.x * Keys + lane; i < Counts) a.work[i] = 0;
  unsigned ahead = touch(a.keys + size_t(min(begin + mine, a.places - 1)) * KeyWords);
  int end = 0;
#pragma unroll
  for (int r = 0; r < Rows; ++r) end = max(end, a.valid[r] ? min(int(a.pos[r] + 1) >> a.second, a.places) : 0);
  if (end <= Top || begin >= end) return;
  uint4 q[Each][Words];
  unsigned w[Each][2];
#pragma unroll
  for (int r = 0; r < Each; ++r) {
#pragma unroll
    for (int j = 0; j < Words; ++j) q[r][j] = __ldg(reinterpret_cast<const uint4*>(a.q + ((row + r) * Heads + slot) * Dim) + j);
#pragma unroll
    for (int p = 0; p < 2; ++p) w[r][p] = __ldg(a.w + ((row + r) * Heads + (slot & 2)) / 2 + 2 * p);
  }
  int room[Each];  // what a key's scales may span beside each row
#pragma unroll
  for (int r = 0; r < Each; ++r) room[r] = Limit - spans(reinterpret_cast<const uint4*>(a.q + ((row + r) * Heads + slot) * Dim) + 4 * quad);
  const int least = min(room[0], room[1]);
  static_assert(Each == 2 && 96 * Sets * Keys >= 524288);
  unsigned left[3] = {};  // the steps in which a score of this lane's key waits for the chain, the last step in bit 0
  int last = begin;
  const unsigned* key = a.keys + size_t(min(begin + mine, end - 1)) * KeyWords;
  for (int first = begin, next; ; first = next) {
    next = first + step, last = first;
    const unsigned* const then = a.keys + size_t(min(next + mine, end - 1)) * KeyWords;
    ahead &= touch(then);
    const unsigned scales = __ldg(key + Words);
    float sum[Each][8];
#pragma unroll
    for (int e = 0; e < Each * 8; ++e) sum[e / 8][e % 8] = 0.f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const Table table(scales >> (8 * g) & 255);
#pragma unroll
      for (int j = 4 * g; j < 4 * g + 4; ++j) {
        const uint4 x = unfold(__ldg(key + j), table);
#pragma unroll
        for (int r = 0; r < Each; ++r) mma(sum[r], x.x, x.y, q[r][j].x, q[r][j].y);
#pragma unroll
        for (int r = 0; r < Each; ++r) mma(sum[r], x.z, x.w, q[r][j].z, q[r][j].w);
      }
    }
    // All 32 places are one card's.
    volatile uint16_t* const box = a.box[first / Stripe % Cards] + (first & ~(Top - 1)) + a.rank * Stripe + first % Stripe + mine + row * a.pitch;
    const int wide = span(scales);
#pragma unroll
    for (int r = 0; r < Each; ++r) {
      // A key's eight terms are in two lanes, four each, and each of the two has a key of its own to finish. The product with
      // the weight is exact in FP32 and rounded once, so one multiply of halves gives it.
      unsigned own[2], other[2];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        unsigned two[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) two[k] = times(bits(__float2half_rn(fmaxf(sum[r][4 * p + 2 * k], 0.f)), __float2half_rn(fmaxf(sum[r][4 * p + 2 * k + 1], 0.f))), w[r][p]);
        own[p] = upper ? two[1] : two[0];
        other[p] = __shfl_xor_sync(Full, upper ? two[0] : two[1], 2);
      }
      const float2 h01 = __half22float2(halves(upper ? other[0] : own[0])), h23 = __half22float2(halves(upper ? own[0] : other[0]));
      const float2 h45 = __half22float2(halves(upper ? other[1] : own[1])), h67 = __half22float2(halves(upper ? own[1] : other[1]));
      const half total = __float2half_rn(0.f + h01.x + h01.y + h23.x + h23.y + h45.x + h45.y + h67.x + h67.y);
      if (first + mine < end && wide <= room[r]) box[r * a.pitch] = sent(total);
    }
    left[2] = __funnelshift_l(left[1], left[2], 1), left[1] = __funnelshift_l(left[0], left[1], 1);
    left[0] = left[0] << 1 | (first + mine < end && wide > least);
    if (next >= end) break;
    key = then;
  }
  // The few that are left, one after another, 32 lanes a score; behind the loop, so that the loop stays in one piece.
  for (;;) {
    const int back = left[0] ? __ffs(left[0]) - 1 : left[1] ? __ffs(left[1]) + 31 : left[2] ? __ffs(left[2]) + 63 : -1;
    const unsigned who = __ballot_sync(Full, back >= 0);
    if (!who) break;
    const int from = __ffs(who) - 1, place = last - __shfl_sync(Full, back, from) * step + (from >> 2 & 3) * 8 + ((from & 3) | (from >> 2 & 4));
    const unsigned scales = __ldg(a.keys + size_t(place) * KeyWords + Words);
    const int wide = span(scales);
#pragma unroll 1
    for (int r = 0; r < Each; ++r) {
      if (wide <= (r ? room[1] : room[0])) continue;  // chosen, not indexed: an index would put the two on a stack
      const half exact = chained(a, row + r, place, slot, quad, scales, wide < NotTaken, ahead);
      if (lane) continue;
      static_cast<volatile uint16_t*>(a.box[place / Stripe % Cards])[(row + r) * a.pitch + (place & ~(Top - 1)) + a.rank * Stripe + place % Stripe] = sent(exact);
      atomicAdd(a.count, 1ull), atomicAdd(a.count + 1, (unsigned long long)Heads);
    }
    if (lane == from) (back < 32 ? left[0] : back < 64 ? left[1] : left[2]) &= ~(1u << (back & 31));
  }
  if (ahead == Full) atomicAdd(a.count + 2, 0ull);  // so that the reading ahead is not taken for dead
  if (!blockIdx.x && !lane) atomicAdd(a.count + 2, 1ull), atomicAdd(a.count + 3, 6ull * end);
}
}  // namespace

// box: the four cards' mailboxes. at: q, w, keys, pos, valid, count, and this card's v41index Work. q aligned to 16 bytes, w and keys to 4.
extern "C" int seek6(int rank, void* const* box, void* const* at, int pitch, int places, int ratio, cudaStream_t stream) {
  Args a{};
  for (int c = 0; c < Cards; ++c) a.box[c] = static_cast<uint16_t*>(box[c]);
  a.q = static_cast<const half*>(at[0]), a.w = static_cast<const unsigned*>(at[1]), a.keys = static_cast<const unsigned*>(at[2]);
  a.pos = static_cast<const int64_t*>(at[3]), a.valid = static_cast<const bool*>(at[4]);
  a.count = static_cast<unsigned long long*>(at[5]), a.work = static_cast<int*>(at[6]);
  a.rank = rank, a.pitch = pitch, a.places = places, a.second = ratio - 1;
  seek6_score<<<Blocks, Keys, 0, stream>>>(a);
  return cudaGetLastError();
}
