// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1's limit on the index search, for SM70 (select_candidate_blocks of the model's own inference program): layer 20
// ranks a row's blocks of eight neighbouring places by their largest score; the best 2,048 and always the newest are the row's
// pool, and layers 24, 28, 32 and 36 look for their best 512 places in there only.
//
// A pool is a list of block numbers, ascending. Its places are numbered 0 to 16,383 along the list ("slots"), so what follows a
// search's scores can stay the served launches: they search 16,384 slots in place of the whole conversation. No row leaves a gap:
// the only block that may be partly filled is the newest, and that is the last.
//
//   pick    a prompt's rows at layer 20: finished scores -> pool. Also a step of up to eight rows, when it does not take the next way
//   pick6   the same for a round's six rows, whose finished scores lie in quarters on the four cards (v41index.so): each card posts
//           its blocks' sizes to all four, and each then chooses for itself
//   score6  the later layers of a round: this card's part of every slot's score, into v41index.so's mailboxes
//   push    the later layers of a prompt: the same for up to 1,024 rows, into v41pf23_index.so's boxes
//   place   slots -> places
//   mask    the plain way, for steps that take neither: everything outside the pool to -inf
//
// Order: the larger score first, and among equal ones the lower block. Scores are the served scorers', operation by operation:
// score6's guard and its scalar chain are those of slim_index_score.cuh, push's order of sums is that of v41pf23_index.cu.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

namespace {
constexpr int Cards = 4, Rows = 6, Heads = 8, Dim = 128;
constexpr int Block = 8, Pool = 2048, Slots = Block * Pool;
constexpr int Most = 65536;        // blocks of the longest conversation: 524,288 places
constexpr int KeyWords = 17;       // 16 of codes, one of scales
constexpr int Quads = Block * KeyWords / 4;  // sixteen-byte words of a block's keys
constexpr unsigned Full = 0xffffffffu;
#ifndef V41BLOCKS_PATIENCE
#define V41BLOCKS_PATIENCE 46000000000LL  // clocks a wait for another card may take: 30 s
#endif
constexpr long long Patience = V41BLOCKS_PATIENCE;

// Larger halves first, -0 below +0, as the served searches order them. A score is a number, so this is never 0.
__device__ __forceinline__ unsigned order(unsigned u) { return u & 32768u ? 65535u - u : u | 32768u; }

struct Table {  // a row's list and what else a launch asks of a row
  uint16_t* list;
  int* slots;
  int list_stride, slots_stride;
  __device__ __forceinline__ uint16_t* of(int row) const { return list + int64_t(row) * list_stride; }
  __device__ __forceinline__ int count(int row) const { return slots[int64_t(row) * slots_stride]; }
};
struct Seen {  // how many places a row sees
  const int64_t* newest;
  const bool* valid;
  int places;
  __device__ __forceinline__ int of(int row) const {
    if (!valid[row]) return 0;
    const int64_t n = newest[row] + 1;
    return n < 0 ? 0 : n < places ? int(n) : places;
  }
};

// ---- the choice of blocks -------------------------------------------------------------------------------------------------
constexpr int PickThreads = 512, PickWarps = PickThreads / 32, Each = 4, Step = PickThreads * Each;
constexpr int Shift = 5, Bins = 65536 >> Shift;  // first by the upper eleven bits of a size, then by the lower five
struct Pick {
  int bins[Bins], low[1 << Shift], warps[PickWarps];
  int bin, with;
};

// The sizes of the 32 blocks from `first` on, one a lane; 0 from `last` on, the row's newest block.
struct FromScores {  // a row of finished scores, at any even address
  const uint16_t* row;
  int last;
  __device__ __forceinline__ unsigned operator()(int first) const {
    const int lane = threadIdx.x & 31;
    unsigned mine = 0;
#pragma unroll
    for (int k = 0; k < Block; ++k) {  // 32 neighbouring places a load: four blocks, eight lanes each
      const int i = first * Block + 32 * k + lane;
      unsigned u = i < last * Block ? order(row[i]) : 0u;
#pragma unroll
      for (int j = 1; j < Block; j *= 2) u = max(u, __shfl_xor_sync(Full, u, j));
      if ((lane & 7) == k) mine = u;  // block 4 * k + lane / 8
    }
    return __shfl_sync(Full, mine, (lane & 3) * 8 + (lane >> 2));
  }
};

constexpr int Want = Pool - 1;  // of a pool's blocks: the newest has its place already
// A row of few places gets all it sees.
__device__ __forceinline__ void all_of(uint16_t* list) {
#pragma unroll
  for (int i = threadIdx.x; i < Pool; i += PickThreads) list[i] = uint16_t(i);
}
__device__ __forceinline__ int with_newest(uint16_t* list, int n, int last) {
  if (!threadIdx.x) list[Want] = uint16_t(last);
  return Want * Block + (n - last * Block);
}
__device__ __forceinline__ void clear(Pick& s) {
  const int t = threadIdx.x;
#pragma unroll
  for (int i = t; i < Bins; i += PickThreads) s.bins[i] = 0;
  if (t < 1 << Shift) s.low[t] = 0;
  __syncthreads();
}
// From the largest bin down: the first that brings the count to `Want`, and the count with it.
__device__ __forceinline__ void find_bin(Pick& s) {
  const int t = threadIdx.x, warp = t / 32, lane = t & 31;
  __syncthreads();
  constexpr int Mine = Bins / PickThreads;
  const int top = Bins - 1 - t * Mine;
  int all = 0;
#pragma unroll
  for (int j = 0; j < Mine; ++j) all += s.bins[top - j];
  int upto = all;
#pragma unroll
  for (int i = 1; i < 32; i *= 2) {
    const int v = __shfl_up_sync(Full, upto, i);
    if (lane >= i) upto += v;
  }
  if (lane == 31) s.warps[warp] = upto;
  __syncthreads();
  int above = upto - all;
#pragma unroll
  for (int w = 0; w < PickWarps; ++w)
    if (w < warp) above += s.warps[w];
#pragma unroll
  for (int j = 0; j < Mine; ++j) {
    const int c = s.bins[top - j];
    if (above < Want && above + c >= Want) s.bin = top - j, s.with = above + c;
    above += c;
  }
  __syncthreads();
}
struct Edge {  // every larger size is in the pool, and the first `ties` of this one
  unsigned value;
  int ties;
};
__device__ __forceinline__ Edge find_edge(const Pick& s) {
  __syncthreads();
  Edge e{0, 0};
  for (int j = (1 << Shift) - 1, over = s.with - s.bins[s.bin]; j >= 0; over += s.low[j--])
    if (over < Want && over + s.low[j] >= Want) e.value = unsigned(s.bin << Shift | j), e.ties = Want - over;
  return e;
}

// The pool of a row that sees n places, and how many slots it has.
__device__ __forceinline__ int choose(const FromScores& read, int n, uint16_t* list, Pick& s) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, last = (n + Block - 1) / Block - 1;
  if (last < Pool) return all_of(list), n;
  clear(s);
#pragma unroll 1
  for (int at = warp * 32 * Each; at < last; at += Step)
#pragma unroll
    for (int e = 0; e < Each; ++e)
      if (const unsigned u = read(at + 32 * e)) atomicAdd(s.bins + (u >> Shift), 1);
  find_bin(s);
  const int bin = s.bin;
#pragma unroll 1
  for (int at = warp * 32 * Each; at < last; at += Step)
#pragma unroll
    for (int e = 0; e < Each; ++e) {
      const unsigned u = read(at + 32 * e);
      if (int(u >> Shift) == bin && u) atomicAdd(s.low + (u & ((1 << Shift) - 1)), 1);
    }
  const Edge edge = find_edge(s);
  int larger = 0, same = 0;  // in the order of the blocks
#pragma unroll 1
  for (int turn = 0; turn < last; turn += Step) {
    const int at = turn + warp * 32 * Each;
    unsigned more[Each], even[Each];
    int here = 0;
#pragma unroll
    for (int e = 0; e < Each; ++e) {
      const unsigned u = read(at + 32 * e);
      more[e] = __ballot_sync(Full, u > edge.value), even[e] = __ballot_sync(Full, u == edge.value);
      here += __popc(more[e]) | __popc(even[e]) << 16;
    }
    __syncthreads();
    if (!lane) s.warps[warp] = here;
    __syncthreads();
    int a = larger, b = same;
#pragma unroll
    for (int w = 0; w < PickWarps; ++w) {
      const int v = s.warps[w];
      if (w < warp) a += v & 65535, b += v >> 16;
      larger += v & 65535, same += v >> 16;
    }
    const unsigned below = (1u << lane) - 1;
#pragma unroll
    for (int e = 0; e < Each; ++e) {
      const int equal = b + __popc(even[e] & below);
      if (more[e] >> lane & 1 || (even[e] >> lane & 1 && equal < edge.ties))
        list[a + __popc(more[e] & below) + min(equal, edge.ties)] = uint16_t(at + 32 * e + lane);
      a += __popc(more[e]), b += __popc(even[e]);
    }
  }
  return with_newest(list, n, last);
}

__global__ void __launch_bounds__(PickThreads) pick(const uint16_t* scores, int64_t stride, const Seen seen, const Table to) {
  __shared__ __align__(16) char data[sizeof(Pick)];
  const int row = blockIdx.x, n = seen.of(row);
  const FromScores read{scores + row * stride, (n + Block - 1) / Block - 1};
  const int slots = choose(read, n, to.of(row), *reinterpret_cast<Pick*>(data));
  if (!threadIdx.x) to.slots[int64_t(row) * to.slots_stride] = slots;
}

// ---- a round's six rows -----------------------------------------------------------------------------------------------------
// v41index.so's mailbox (slim_index.cu): six rows of parts, the places that came, this card's own sums, its counts.
constexpr int Stripe = 128, Top = Stripe * Cards;  // place n is card n / 128 % 4's
constexpr int64_t MailBytes = 196712, WorkInts = Rows * Bins + Rows;
constexpr int64_t pitch(int64_t width) { return (width + Top - 1) / Top * Top; }
constexpr int64_t sum_at(int64_t width) { return Rows * pitch(width) * 2 + (MailBytes + 15) / 16 * 16; }
constexpr int64_t work_at(int64_t width) { return sum_at(width) + Rows * pitch(width) / Cards * 2; }

struct Round {
  uint16_t* box[Cards];  // [6, Most]
  const uint4* sum;      // [6, quarter / 8]: eight halves each, this card's places without the others'
  Seen seen;
  Table to;
  int64_t* newest;  // slots - 1: where v41index.so takes a row to end
  int rank, quarter;
};
constexpr int PostBlocks = 13 * Rows;
__device__ __forceinline__ void post(const Round& a) {
  const int row = blockIdx.x % Rows, last = (a.seen.of(row) + Block - 1) / Block - 1;
  if (last < Pool) return;
  constexpr int Run = Stripe / Block;
  for (int k = blockIdx.x / Rows * PickThreads + threadIdx.x;; k += PostBlocks / Rows * PickThreads) {
    const int group = k / Run * Run * Cards, b = group + a.rank * Run + k % Run;
    if (group >= last) return;
    if (b >= last) continue;
    const uint4 v = __ldg(a.sum + int64_t(row) * (a.quarter / Block) + k);
    const unsigned words[4] = {v.x, v.y, v.z, v.w};
    unsigned most = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) most = max(most, max(order(words[i] & 65535u), order(words[i] >> 16)));
#pragma unroll
    for (int c = 0; c < Cards; ++c) *const_cast<volatile uint16_t*>(a.box[c] + row * Most + b) = uint16_t(most);
  }
}
// The same choice from the sizes the four cards post into this card's box, where 0 is one that has not come. A thread takes sixteen
// neighbours at a time: by single sizes each was a wait for the second cache of its own, 1.1 us for 2,048 blocks.
constexpr int Fours = 4, Wide = 4 * Fours, Stride = PickThreads * Wide;
struct Sizes {
  uint64_t of[Fours];
  __device__ __forceinline__ unsigned operator[](int i) const { return unsigned(of[i / 4] >> 16 * (i % 4)) & 65535u; }
};
__device__ __forceinline__ Sizes posted(const uint16_t* row, int at) {
  Sizes s;
#pragma unroll
  for (int j = 0; j < Fours; ++j) s.of[j] = reinterpret_cast<const volatile uint64_t*>(row + at)[j];
  return s;
}
__device__ __forceinline__ bool all_there(const Sizes& s, int live) {
  bool there = true;
#pragma unroll
  for (int i = 0; i < Wide; ++i) there &= i >= live || s[i];
  return there;
}
__device__ __forceinline__ int choose_posted(uint16_t* row, int n, uint16_t* list, Pick& s) {
  const int t = threadIdx.x, warp = t / 32, lane = t & 31, last = (n + Block - 1) / Block - 1;
  if (last < Pool) return all_of(list), n;
  clear(s);
#pragma unroll 1
  for (int at = t * Wide; at < last; at += Stride) {
    Sizes u = posted(row, at);
    if (!all_there(u, last - at))
      for (const long long since = clock64(); !all_there(u = posted(row, at), last - at);)
        if (clock64() - since > Patience) {
          __trap();  // a card is gone: the error ends the server, as in the engine's other launches that wait
          break;
        }
#pragma unroll
    for (int i = 0; i < Wide; ++i)
      if (u[i]) atomicAdd(s.bins + (u[i] >> Shift), 1);
  }
  find_bin(s);
  const unsigned bin = s.bin;
#pragma unroll 1
  for (int at = t * Wide; at < last; at += Stride) {
    const Sizes u = posted(row, at);
#pragma unroll
    for (int i = 0; i < Wide; ++i)
      if (u[i] >> Shift == bin && u[i]) atomicAdd(s.low + (u[i] & ((1 << Shift) - 1)), 1);
  }
  const Edge edge = find_edge(s);
  int larger = 0, same = 0;
#pragma unroll 1
  for (int turn = 0; turn < last; turn += Stride) {
    const int at = turn + t * Wide;
    unsigned more = 0, even = 0;
    if (at < last) {
      const Sizes u = posted(row, at);
#pragma unroll
      for (int i = 0; i < Wide; ++i) more |= unsigned(u[i] > edge.value) << i, even |= unsigned(u[i] == edge.value) << i;
#pragma unroll
      for (int j = 0; j < Fours; ++j) reinterpret_cast<volatile uint64_t*>(row + at)[j] = 0;  // no card posts again before this one has sent it a place of the next search
    }
    const int mine = __popc(more) | __popc(even) << 16;
    int upto = mine;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
      const int v = __shfl_up_sync(Full, upto, i);
      if (lane >= i) upto += v;
    }
    __syncthreads();
    if (lane == 31) s.warps[warp] = upto;
    __syncthreads();
    int a = larger + ((upto - mine) & 65535), b = same + ((upto - mine) >> 16);
#pragma unroll
    for (int w = 0; w < PickWarps; ++w) {
      const int v = s.warps[w];
      if (w < warp) a += v & 65535, b += v >> 16;
      larger += v & 65535, same += v >> 16;
    }
    for (unsigned left = more | even; left; left &= left - 1) {
      const int i = __ffs(left) - 1, equal = b + __popc(even & ((1u << i) - 1));
      if (more >> i & 1 || equal < edge.ties) list[a + __popc(more & ((1u << i) - 1)) + min(equal, edge.ties)] = uint16_t(at + i);
    }
  }
  return with_newest(list, n, last);
}
// The blocks that wait come after those that post.
__global__ void __launch_bounds__(PickThreads, 1) pick6(const __grid_constant__ Round a) {
  __shared__ __align__(16) char data[sizeof(Pick)];
  if (blockIdx.x < PostBlocks) return post(a);
  const int row = blockIdx.x - PostBlocks;
  const int slots = choose_posted(a.box[a.rank] + row * Most, a.seen.of(row), a.to.of(row), *reinterpret_cast<Pick*>(data));
  if (!threadIdx.x) a.to.slots[row] = slots, a.newest[row] = slots - 1;
}

// ---- keys and products ------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void mma(float (&d)[8], const unsigned (&a)[2], const unsigned (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ half2 halves(unsigned v) { return __halves2half2(__ushort_as_half(uint16_t(v)), __ushort_as_half(uint16_t(v >> 16))); }
__device__ __forceinline__ unsigned bits(half2 h) { return __half_as_ushort(h.x) | unsigned(__half_as_ushort(h.y)) << 16; }
// Four 4-bit codes as the upper bytes of four halves.
__device__ __forceinline__ unsigned fp4(unsigned q) { return __byte_perm(0x3e3c3800u, 0x46444240u, q & 0x7777u) | __byte_perm(0u, 0x80808080u, (q >> 1) & 0x4444u); }
__device__ __noinline__ uint4 unfold_far(uint4 h, float scale) {  // scales a half cannot hold as one factor
  unsigned r[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 x = __half22float2(halves(r[j]));
    r[j] = bits(__floats2half2_rn(x.x * scale, x.y * scale));
  }
  return make_uint4(r[0], r[1], r[2], r[3]);
}
// Eight values of a key, times 2^(scale - 127), rounded to halves.
__device__ __forceinline__ uint4 unfold(unsigned code, unsigned scale) {
  const unsigned u = fp4(code), v = fp4(code >> 16);
  const uint4 h = make_uint4(__byte_perm(0u, u, 0x5040), __byte_perm(0u, u, 0x7060), __byte_perm(0u, v, 0x5040), __byte_perm(0u, v, 0x7060));
  const float f = __uint_as_float(scale << 23);
  if (scale < 103 || scale > 142) return unfold_far(h, f);
  const half2 both = __half2half2(__float2half_rn(f));
  return make_uint4(bits(__hmul2(halves(h.x), both)), bits(__hmul2(halves(h.y), both)), bits(__hmul2(halves(h.z), both)), bits(__hmul2(halves(h.w), both)));
}

constexpr int Q = Dim + 4;  // halves between two heads: eight lanes then read eight banks
struct Keys {  // 32 slots' keys, as a warp's lanes bring them
  uint4 part[(4 * Quads + 31) / 32];
};
// The keys of 32 slots from `first` on; zeros from `live` on (slots, counted from `first`).
__device__ __forceinline__ Keys fetch(const uint4* table, const uint16_t* list, int first, int live) {
  Keys k;
  const uint2 four = live > 0 ? *reinterpret_cast<const uint2*>(list + first / Block) : uint2{0u, 0u};
#pragma unroll
  for (int j = 0; j < (4 * Quads + 31) / 32; ++j) {
    const int i = (threadIdx.x & 31) + 32 * j, which = i / Quads, word = i % Quads, rows = live - which * Block;
    const unsigned block = (which < 2 ? four.x : four.y) >> 16 * (which & 1) & 65535u;
    k.part[j] = i < 4 * Quads && 4 * word < KeyWords * min(rows, Block) ? __ldg(table + int64_t(block) * Quads + word) : make_uint4(0u, 0u, 0u, 0u);
  }
  return k;
}
__device__ __forceinline__ void lay(const Keys& k, uint4* raw) {
#pragma unroll
  for (int j = 0; j < (4 * Quads + 31) / 32; ++j)
    if (const int i = (threadIdx.x & 31) + 32 * j; i < 4 * Quads) raw[i] = k.part[j];
}
// A warp's products of one row's eight heads with 32 keys: lane l has head `head` and key `key` of its four's fragments.
struct Lane {
  int head, key;
};
__device__ __forceinline__ Lane lane_of(int l) {
  const int slot = (l & 3) + (l >> 4) * 4;
  return {slot, (l >> 2 & 3) * 8 + slot};
}
__device__ __forceinline__ void products(float (&d)[8], const half* q, const unsigned* key, Lane at) {
  const unsigned scales = key[16];
#pragma unroll 4
  for (int j = 0; j < 16; ++j) {
    const uint4 v = unfold(key[j], scales >> (j / 4 * 8) & 255u);
    const uint2 x = *reinterpret_cast<const uint2*>(q + at.head * Q + 8 * j), y = *reinterpret_cast<const uint2*>(q + at.head * Q + 8 * j + 4);
    const unsigned a0[2] = {x.x, x.y}, a1[2] = {y.x, y.y}, b0[2] = {v.x, v.y}, b1[2] = {v.z, v.w};
    mma(d, a0, b0);
    mma(d, a1, b1);
  }
}
__device__ __forceinline__ float rounded(float x) { return __half2float(__float2half_rn(x)); }
// Each head's score times its weight, into [key][head].
__device__ __forceinline__ void weigh(const float (&d)[8], const float* w, half (*terms)[Heads], Lane at) {
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int head = (at.key & 5) | (e & 2), key = (at.key & 26) | (e & 5);
    terms[key][head] = __float2half_rn(rounded(d[e] > 0.f ? d[e] : 0.f) * w[head]);
  }
}

// ---- the later layers of a round --------------------------------------------------------------------------------------------
// The guard: when all products of a row and a key are whole multiples of one power of two and their sum fits 24 bits above it, no
// order of adding rounds, and the tensor cores' sum is the served chain's. Otherwise the chain itself.
constexpr int Limit = 11, NotTaken = 100, Zero = -128, Bad = 127;
struct Score6 {
  uint16_t* mail[Cards];
  int64_t mail_pitch;
  int* work;
  const uint2* q;  // [6, 8, 32]: four halves each
  const half* w;   // [6, 8]
  const uint4* keys;
  Table from;
  unsigned long long* count;
  int rank;
};
constexpr int ScoreWarps = 8, ScoreThreads = 32 * ScoreWarps, ScoreRun = 32 * ScoreWarps, ScoreBlocks = Slots / ScoreRun * Rows;
struct ScoreShared {
  uint4 raw[ScoreWarps][4 * Quads];
  half q[Heads * Q];
  float w[Heads];
  half terms[ScoreWarps][32][Heads];
  int worst[Heads];
  int8_t high[Heads][4], low[Heads][4];  // of the head's 32 values that share a key's scale: the largest exponent, the lowest bit's
};
__device__ __forceinline__ bool passes(const ScoreShared& s, int head, unsigned scales) {
  int top = INT_MIN, low = INT_MAX;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int high = s.high[head][g], e = int(scales >> (8 * g) & 255u) - 127;
    if (high == Bad) return false;
    if (high == Zero) continue;
    top = max(top, high + e), low = min(low, s.low[head][g] + e);
  }
  return top == INT_MIN || top - low <= Limit;
}
__device__ __forceinline__ int span(unsigned scales) {
  int low = 255, high = 0;
#pragma unroll
  for (int g = 0; g < 4; ++g) low = min(low, int(scales >> (8 * g) & 255u)), high = max(high, int(scales >> (8 * g) & 255u));
  return low >= 114 && high <= 140 ? high - low : NotTaken;
}
__device__ __noinline__ float chain(const half* q, const unsigned* key, float w) {
  float sum = 0.f;
#pragma unroll 1
  for (int j = 0; j < 16; ++j) {
    const uint4 v = unfold(key[j], key[16] >> (j / 4 * 8) & 255u);
    const unsigned words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 k = __half22float2(halves(words[i]));
      sum = fmaf(__half2float(q[8 * j + 2 * i]), k.x, sum);
      sum = fmaf(__half2float(q[8 * j + 2 * i + 1]), k.y, sum);
    }
  }
  sum = rounded(sum);
  return rounded((sum > 0.f ? sum : 0.f) * w);
}

__global__ void __launch_bounds__(ScoreThreads) score6(const __grid_constant__ Score6 a) {
  __shared__ __align__(16) char data[sizeof(ScoreShared)];
  ScoreShared& s = *reinterpret_cast<ScoreShared*>(data);
  const int t = threadIdx.x, warp = t / 32, lane = t & 31, row = blockIdx.x % Rows;
  // The last search's counts go here: no card counts again before the launch after this one.
  for (int i = blockIdx.x * ScoreThreads + t; i < WorkInts; i += ScoreBlocks * ScoreThreads) a.work[i] = 0;
  int end = 0;
#pragma unroll
  for (int r = 0; r < Rows; ++r) end = max(end, a.from.count(r));
  const int part = blockIdx.x / Rows * ScoreRun, first = part + 32 * warp;
  if (end <= Top || part >= end) return;
  {  // A warp has one of the row's heads.
    const uint2 raw = a.q[(row * Heads + warp) * 32 + lane];
    *reinterpret_cast<uint2*>(s.q + warp * Q + 4 * lane) = raw;
    int high = Zero, low = 127;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const unsigned b = (k < 2 ? raw.x : raw.y) >> 16 * (k & 1) & 32767u;
      const int e = int(b >> 10);
      const bool odd = e == 0 || e == 31;
      high = max(high, b == 0 ? Zero : odd ? Bad : e - 15);
      low = min(low, odd ? 127 : e - 26 + __ffs(int((b & 1023u) | 1024u)));
    }
#pragma unroll
    for (int j = 1; j < 8; j *= 2) high = max(high, __shfl_xor_sync(Full, high, j)), low = min(low, __shfl_xor_sync(Full, low, j));
    if (!(lane & 7)) s.high[warp][lane / 8] = int8_t(high), s.low[warp][lane / 8] = int8_t(low);
#pragma unroll
    for (int j = 8; j < 32; j *= 2) high = max(high, __shfl_xor_sync(Full, high, j)), low = min(low, __shfl_xor_sync(Full, low, j));
    if (!lane) s.worst[warp] = high == Bad ? NotTaken : max(high - low, 0), s.w[warp] = __half2float(a.w[row * Heads + warp]);
  }
  const int live = a.from.count(row) - first;
  lay(fetch(a.keys, a.from.of(row), first, live), s.raw[warp]);
  __syncthreads();
  int worst = 0;
#pragma unroll
  for (int h = 0; h < Heads; ++h) worst = max(worst, s.worst[h]);
  const Lane at = lane_of(lane);
  const unsigned* key = reinterpret_cast<const unsigned*>(s.raw[warp]) + KeyWords * at.key;
  float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  products(d, s.q, key, at);
  weigh(d, s.w, s.terms[warp], at);
  __syncwarp();
  const int slot = first + at.key;
  if (slot >= end) return;
  // Every slot up to the longest row's end gets a number: the next launch waits for it.
  float total = 0.f;
  int cells = 0, heads = 0;
  if (at.key < live) {
    const bool guarded = worst + span(key[16]) > Limit;
    cells = guarded;
#pragma unroll 1
    for (int h = 0; h < Heads; ++h) {
      if (guarded && !(span(key[16]) != NotTaken && passes(s, h, key[16])))
        total += chain(s.q + h * Q, key, s.w[h]), ++heads;
      else
        total += __half2float(s.terms[warp][at.key][h]);
    }
  }
  const unsigned u = __half_as_ushort(__float2half_rn(total));
  uint16_t* mail = a.mail[slot / Stripe % Cards] + row * a.mail_pitch + (slot & ~(Top - 1)) + a.rank * Stripe + slot % Stripe;
  *const_cast<volatile uint16_t*>(mail) = uint16_t(u == 65535u ? 32767u : u);  // every bit set: not there yet
  if (cells) atomicAdd(a.count, 1ull);
  if (heads) atomicAdd(a.count + 1, static_cast<unsigned long long>(heads));
  if (!blockIdx.x && !t) atomicAdd(a.count + 2, 1ull), atomicAdd(a.count + 3, static_cast<unsigned long long>(Rows) * end);
}

// ---- the later layers of a prompt -------------------------------------------------------------------------------------------
// v41pf23_index.cu's boxes: every card's part of every owner's rows, and a word a card for each eight rows and 1,024 columns.
constexpr int Columns = 1024, RowsBlock = 8, MostRows = 1024;
struct To {
  char* data[Cards];  // this card's part of each owner's box
  char* flag[Cards];  // this card's word of each owner's first flag
};
struct PushShared {
  uint4 raw[RowsBlock][4 * Quads];
  half q[RowsBlock][Heads * Q];
  float w[RowsBlock][Heads];
  half terms[RowsBlock][32][Heads];
  half line[RowsBlock][64];
  uint16_t list[RowsBlock][Columns / Block];
};
__global__ void __launch_bounds__(32 * RowsBlock)
    push(const __grid_constant__ To to, const uint2* __restrict__ q, const half* __restrict__ w, const uint4* __restrict__ keys, const Table from, int real, int rows, uint32_t call) {
  __shared__ __align__(16) char data[sizeof(PushShared)];
  PushShared& s = *reinterpret_cast<PushShared*>(data);
  const int t = threadIdx.x, warp = t / 32, lane = t & 31, own = rows / Cards;
  const int group = blockIdx.x * RowsBlock, row = group + warp, begin = blockIdx.y * Columns;
  const int live = row < real ? from.count(row) - begin : 0;
  if (live > 0) {  // a warp has a row; `real`: the rows there are, the others fill up the last group of four
#pragma unroll
    for (int h = 0; h < Heads; ++h) *reinterpret_cast<uint2*>(s.q[warp] + h * Q + 4 * lane) = q[(row * Heads + h) * 32 + lane];
    if (lane < Heads) s.w[warp][lane] = __half2float(w[row * Heads + lane]);
    if (lane < Columns / Block / 8) reinterpret_cast<uint4*>(s.list[warp])[lane] = reinterpret_cast<const uint4*>(from.of(row) + begin / Block)[lane];
    __syncwarp();
    const Lane at = lane_of(lane);
    const unsigned* key = reinterpret_cast<const unsigned*>(s.raw[warp]) + KeyWords * at.key;
    const int card = row / own;
    half* out = reinterpret_cast<half*>(to.data[card]) + int64_t(row - card * own) * Slots + begin;
    const int passes = (min(live, Columns) + 31) / 32;
    Keys next = fetch(keys, s.list[warp], 0, live);
#pragma unroll 1
    for (int p = 0; p < passes; ++p) {
      lay(next, s.raw[warp]);
      if (p + 1 < passes) next = fetch(keys, s.list[warp], 32 * (p + 1), live - 32 * (p + 1));
      __syncwarp();
      float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      products(d, s.q[warp], key, at);
      weigh(d, s.w[warp], s.terms[warp], at);
      __syncwarp();
      const half* x = s.terms[warp][at.key];
      float sum[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) sum[i] = (0.f + __half2float(x[i])) + __half2float(x[i + 4]);
      s.line[warp][p % 2 * 32 + at.key] = __float2half_rn(((sum[0] + sum[1]) + sum[2]) + sum[3]);
      __syncwarp();
      if ((p % 2 || p + 1 == passes) && lane < 8)  // a whole line leaves at once
        *reinterpret_cast<uint4*>(out + p / 2 * 64 + 8 * lane) = reinterpret_cast<const uint4*>(s.line[warp])[lane];
      __syncwarp();
    }
  }
  __syncthreads();
  if (!t) {
    __threadfence_system();
    const int at = (blockIdx.x * gridDim.y + blockIdx.y) * 16, last = min(group + RowsBlock, rows) - 1;
    *reinterpret_cast<volatile uint32_t*>(to.flag[group / own] + at) = call;
    if (last / own != group / own) *reinterpret_cast<volatile uint32_t*>(to.flag[last / own] + at) = call;
  }
}

// ---- slots to places; the plain way -----------------------------------------------------------------------------------------
constexpr int PlaceThreads = 128;
__global__ void place(int* top, const Table from, int rows) {
  const int i = blockIdx.x * PlaceThreads + threadIdx.x, slot = top[i];
  if (slot >= 0) top[i] = from.of(i / Top)[slot / Block] * Block + slot % Block;
}

__global__ void __launch_bounds__(PickThreads) mask(uint16_t* scores, int64_t stride, const Seen seen, const Table from) {
  __shared__ unsigned in[Most / 32];
  const int t = threadIdx.x, row = blockIdx.x, last = (seen.of(row) + Block - 1) / Block - 1;
  if (last < Pool) return;
#pragma unroll
  for (int i = t; i < Most / 32; i += PickThreads) in[i] = 0;
  __syncthreads();
#pragma unroll
  for (int i = t; i < Pool; i += PickThreads) {
    const unsigned b = from.of(row)[i];
    atomicOr(in + b / 32, 1u << b % 32);
  }
  __syncthreads();
  for (int b = t; b < last; b += PickThreads)
    if (!(in[b / 32] >> b % 32 & 1))
#pragma unroll
      for (int i = 0; i < Block; ++i) scores[row * stride + int64_t(b) * Block + i] = 0xfc00;
}

bool aligned(const void* p, size_t by) { return p && reinterpret_cast<uintptr_t>(p) % by == 0; }
}  // namespace

// The bytes of v41index.so's mailbox as this file takes them to be, to be compared with the library's own number.
extern "C" int64_t v41blocks_mailbox_bytes(int width) { return work_at(width) + WorkInts * 4; }

struct V41BlocksTable {
  void *list, *slots;
  int list_stride, slots_stride;  // in uint16 and int32
};
struct V41BlocksSeen {
  const void *newest, *valid;
  int places;
};
namespace {
Table table(const V41BlocksTable& t) { return {static_cast<uint16_t*>(t.list), static_cast<int*>(t.slots), t.list_stride, t.slots_stride}; }
Seen sight(const V41BlocksSeen& s) { return {static_cast<const int64_t*>(s.newest), static_cast<const bool*>(s.valid), s.places}; }
}  // namespace

// scores: finished FP16 [rows, stride]. to: the rows' pools.
extern "C" int v41blocks_pick(const void* scores, int64_t stride, const V41BlocksSeen* seen, const V41BlocksTable* to, int rows, cudaStream_t stream) {
  if (!aligned(scores, 2) || rows < 1 || seen->places < 1 || seen->places > int64_t(Most) * Block + 1) return cudaErrorInvalidValue;
  pick<<<rows, PickThreads, 0, stream>>>(static_cast<const uint16_t*>(scores), stride, sight(*seen), table(*to));
  return cudaGetLastError();
}
// boxes: the four cards' [6, 65,536] uint16, zeros before the first call. mailbox: this card's of v41index.so, of `width` places, right after a
// search of the same rows. newest: int64 [6], written.
extern "C" int v41blocks_pick6(void* const* boxes, const void* mailbox, int width, int rank, const V41BlocksSeen* seen, const V41BlocksTable* to, void* newest,
                               cudaStream_t stream) {
  Round a{};
  for (int c = 0; c < Cards; ++c) {
    if (!aligned(boxes[c], 16)) return cudaErrorInvalidValue;
    a.box[c] = static_cast<uint16_t*>(boxes[c]);
  }
  if (!aligned(mailbox, 16) || rank < 0 || rank >= Cards || to->slots_stride != 1) return cudaErrorInvalidValue;
  a.sum = reinterpret_cast<const uint4*>(static_cast<const char*>(mailbox) + sum_at(width));
  a.seen = sight(*seen), a.to = table(*to), a.newest = static_cast<int64_t*>(newest), a.rank = rank, a.quarter = int(pitch(width) / Cards);
  pick6<<<PostBlocks + Rows, PickThreads, 0, stream>>>(a);
  return cudaGetLastError();
}
// at: q FP16 [48, 128], w FP16 [48], keys [places, 68], count int64 [4].
extern "C" int v41blocks_score6(void* const* mailboxes, int width, int rank, void* const* at, const V41BlocksTable* from, cudaStream_t stream) {
  Score6 a{};
  for (int c = 0; c < Cards; ++c) {
    if (!aligned(mailboxes[c], 16)) return cudaErrorInvalidValue;
    a.mail[c] = static_cast<uint16_t*>(mailboxes[c]);
  }
  if (width < Slots || !aligned(at[0], 8) || !aligned(at[2], 16)) return cudaErrorInvalidValue;
  a.mail_pitch = pitch(width), a.work = reinterpret_cast<int*>(static_cast<char*>(mailboxes[rank]) + work_at(width));
  a.q = static_cast<const uint2*>(at[0]), a.w = static_cast<const half*>(at[1]), a.keys = static_cast<const uint4*>(at[2]);
  a.count = static_cast<unsigned long long*>(at[3]), a.from = table(*from), a.rank = rank;
  score6<<<ScoreBlocks, ScoreThreads, 0, stream>>>(a);
  return cudaGetLastError();
}
// boxes, call: v41pf23_push's; v41pf23_take then takes `rows` rows of 16,384 columns. real: the rows there are, rows: with those that fill up.
extern "C" int v41blocks_push(void* const* boxes, int rank, uint32_t call, const void* q, const void* w, const void* keys, const V41BlocksTable* from, int real,
                              int rows, cudaStream_t stream) {
  if (rows < 32 || rows > MostRows || rows % Cards || real < 1 || real > rows || rank < 0 || rank >= Cards || !aligned(q, 8) || !aligned(keys, 16) ||
      !aligned(from->list, 16) || from->list_stride % 8)
    return cudaErrorInvalidValue;
  constexpr size_t Flags = 128 * 128 * 16, Part = size_t{17} << 20;
  To to;
  for (int c = 0; c < Cards; ++c) {
    if (!aligned(boxes[c], 256)) return cudaErrorInvalidValue;
    to.data[c] = static_cast<char*>(boxes[c]) + Flags + rank * Part;
    to.flag[c] = static_cast<char*>(boxes[c]) + 4 * rank;
  }
  push<<<dim3((rows + RowsBlock - 1) / RowsBlock, Slots / Columns), 32 * RowsBlock, 0, stream>>>(
      to, static_cast<const uint2*>(q), static_cast<const half*>(w), static_cast<const uint4*>(keys), table(*from), real, rows, call);
  return cudaGetLastError();
}
// top: int32 [rows, 512], slots to places; -1 stays.
extern "C" int v41blocks_place(void* top, const V41BlocksTable* from, int rows, cudaStream_t stream) {
  if (!aligned(top, 4) || rows < 1) return cudaErrorInvalidValue;
  place<<<rows * (Top / PlaceThreads), PlaceThreads, 0, stream>>>(static_cast<int*>(top), table(*from), rows);
  return cudaGetLastError();
}
extern "C" int v41blocks_mask(void* scores, int64_t stride, const V41BlocksSeen* seen, const V41BlocksTable* from, int rows, cudaStream_t stream) {
  if (!aligned(scores, 2) || rows < 1) return cudaErrorInvalidValue;
  mask<<<rows, PickThreads, 0, stream>>>(static_cast<uint16_t*>(scores), stride, sight(*seen), table(*from));
  return cudaGetLastError();
}
