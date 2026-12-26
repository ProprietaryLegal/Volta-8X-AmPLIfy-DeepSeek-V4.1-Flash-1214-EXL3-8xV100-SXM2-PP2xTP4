// SPDX-License-Identifier: Apache-2.0
// The four cards of one board trade quarters of a prompt chunk over NVLink.
//
//   scatter: every card holds its own partial sum of all rows and needs only its own quarter of the finished sum. Card r pushes
//            quarter q of its partial sum into card q's inbox; q adds the four in FP16, in the order NCCL adds them. The result
//            is byte-equal to those rows of NCCL's all-reduce.
//   gather:  every card holds its own quarter and needs all four. Same wires, no arithmetic.
//
// NCCL's order (NCCL 2.27.5 on four cards with two links a pair, from 820 rows of 5,120 up; proven bit for bit at every row
// count to 4,096): n numbers lie in twelve channels of C = ceil(n / 49152) * 4096, the last one shorter; each
// channel is cut in four equal pieces; each of the 48 pieces has one order ((a + b) + c) + d. The caller passes the 48 orders
// as it learned them from NCCL on this board at start.
//
// Wires: half of the blocks send, half take. A sending block pushes a tile to three inboxes; after the block's barrier thread 0
// fences and raises the tile's flag. Senders wait for nothing of this call and come first in block order, so they always get to
// run and no card waits for a peer that cannot start. A taking block waits for its tile's three flags, adds, and after its
// last tile tells the three senders that their space is free; the next call's sender waits for that word before it writes. No
// wait is endless: a block that has waited `limit` cycles writes the call's number to the host's status word and leaves, and
// the host raises an error.
//
// Everything that depends on the card's number is rotated by the caller: index k means the card k places after this one, so the
// kernel indexes with constants only. Prior art read: 1Cat-vLLM's sm70 push sum (custom_all_reduce.cuh, Apache-2.0) for the
// fence and flag order on Volta, NCCL's device/all_reduce.h (BSD-3) for the order of the sums. No code copied.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#ifndef BREAK  // 1 to 6: builds that must fail the test
#define BREAK 0
#endif

namespace {
constexpr int Cards = 4, Blocks = 160, Threads = 256, Unit = 16, Tile = 16384;
constexpr int Pass = Threads * Unit, Steps = Tile / Pass, Lead = 256;
constexpr int Tiles = 640;  // 1,024 rows of 5,120 FP16
static_assert(Steps * Pass == Tile && Tiles * Tile == 1024 * 10240);

struct Word { uint32_t a, b, c, d; };
struct Box {
  Word full[Tiles];   // full[t], word s: number of the call whose tile t card s has put here
  Word done[Blocks];  // done[b], word r: number of the last call whose tiles card r has taken from block b
  alignas(Lead) char data[Cards - 1][Tiles * Tile];  // [k - 1]: from the card k places after this one
};

struct Args {
  const char* in[Cards];  // [k]: what card k gets from here
  char* put[Cards];       // [k]: this card's space in card k's inbox
  char* flag[Cards];      // [k]: this card's word of card k's full[0]
  char* ack[Cards];       // [k]: this card's word of card k's done[0]
  const char* got[Cards]; // [k]: what card k has put here
  char* out[Cards];
  const Box* box;
  uint64_t order[3];      // 48 pieces x 4 bits: third card, fourth card (rotated)
  int send[Cards], take[Cards];  // bytes
  int tiles, self;
  int64_t first, channel, tail;  // numbers: start of this quarter, a channel's piece, the last channel's piece
  uint32_t call;
  int64_t limit;     // cycles
  uint32_t* status;  // pinned host memory
};

__device__ __forceinline__ Word get(const char* p) {
  Word w;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.a), "=r"(w.b), "=r"(w.c), "=r"(w.d) : "l"(p));
  return w;
}
// Past the L1 cache: another card writes these while the kernel runs.
__device__ __forceinline__ Word fresh(const void* p) {
  Word w;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.a), "=r"(w.b), "=r"(w.c), "=r"(w.d) : "l"(p));
  return w;
}
__device__ __forceinline__ void store(char* p, const Word& w) {
  asm volatile("st.global.v4.u32 [%4], {%0,%1,%2,%3};" ::"r"(w.a), "r"(w.b), "r"(w.c), "r"(w.d), "l"(p) : "memory");
}
__device__ __forceinline__ void raise(char* p, uint32_t call) {
  asm volatile("st.volatile.global.u32 [%1], %0;" ::"r"(call), "l"(p) : "memory");
}
__device__ __forceinline__ void fence() { asm volatile("membar.sys;" ::: "memory"); }
__device__ __forceinline__ uint32_t add(uint32_t x, uint32_t y) {
  half2 a, b;
  *reinterpret_cast<uint32_t*>(&a) = x;
  *reinterpret_cast<uint32_t*>(&b) = y;
  a = __hadd2(a, b);
  return *reinterpret_cast<uint32_t*>(&a);
}
__device__ __forceinline__ Word add(const Word& x, const Word& y) {
  return {add(x.a, y.a), add(x.b, y.b), add(x.c, y.c), add(x.d, y.d)};
}
__device__ __forceinline__ Word pick(bool take, const Word& x, const Word& y) {
  return {take ? x.a : y.a, take ? x.b : y.b, take ? x.c : y.c, take ? x.d : y.d};
}
// A tile's flag must show this very call. An acknowledgement may be ahead: a block without a tile in this call has nothing to
// wait for, so a faster card can be done with it before this one has looked.
template <bool Ahead>
__device__ __forceinline__ bool at(uint32_t word, uint32_t call) {
#if BREAK == 5
  return static_cast<int32_t>(word - call) >= 0;  // that build overtakes itself: a later number must not hang it
#else
  return Ahead ? static_cast<int32_t>(word - call) >= 0 : word == call;
#endif
}
// One thread waits until the other three cards' words show `call`. False: they did not in time.
template <bool Ahead>
__device__ __forceinline__ bool wait(const Word* p, uint32_t call, int self, int64_t until) {
  while (true) {
    const Word w = fresh(p);
    if ((self == 0 || at<Ahead>(w.a, call)) && (self == 1 || at<Ahead>(w.b, call)) && (self == 2 || at<Ahead>(w.c, call)) &&
        (self == 3 || at<Ahead>(w.d, call)))
      return true;
    if (clock64() > until) return false;
  }
}
__device__ __forceinline__ int order_of(const Args& a, int piece) {
  const uint64_t w = piece < 16 ? a.order[0] : piece < 32 ? a.order[1] : a.order[2];
  return static_cast<int>(w >> (4 * (piece & 15))) & 15;
}
// ((p + q) + third) + fourth; p and q are the two cards left over, and p + q = q + p.
__device__ __forceinline__ Word sum(const Word& w0, const Word& w1, const Word& w2, const Word& w3, int code) {
#if BREAK == 1
  code = (code >> 2) | ((code & 3) << 2);
#endif
  const int third = code & 3, fourth = code >> 2;
  const Word c = pick(third < 2, pick(third == 0, w0, w1), pick(third == 2, w2, w3));
  const Word d = pick(fourth < 2, pick(fourth == 0, w0, w1), pick(fourth == 2, w2, w3));
  const bool not0 = third == 0 || fourth == 0, not1 = third == 1 || fourth == 1, not3 = third == 3 || fourth == 3;
  const Word p = pick(!not0, w0, pick(!not1, w1, w2));
  const Word q = pick(!not3, w3, pick(!(third == 2 || fourth == 2), w2, w1));
  return add(add(add(p, q), c), d);
}

// Even blocks send, odd blocks take. A sender never waits for this call's tiles, so the links stay busy while the takers add.
template <bool Sum>
__global__ void exchange(const Args a) {
  const int tid = threadIdx.x, block = blockIdx.x / 2;
  const int64_t until = clock64() + a.limit;
  __shared__ int late;
  if (blockIdx.x % 2 == 0) {
    if (tid == 0) {
      late = BREAK != 5 && !wait<true>(a.box->done + block, a.call - 1, a.self, until);
      if (late) raise(reinterpret_cast<char*>(a.status), a.call);
    }
    __syncthreads();
    if (late) return;
    for (int t = block; t < a.tiles; t += Blocks) {
#pragma unroll
      for (int s = 0; s < Steps; ++s) {
        const int at = t * Tile + s * Pass + tid * Unit;
#pragma unroll
        for (int k = 1; k < Cards; ++k)
          if (at < a.send[k]) store(a.put[k] + at, get(a.in[k] + at));
      }
      __syncthreads();
      if (tid == 0) {
        fence();  // once a block, after its barrier: a fence by every thread costs 0.25 ms a round
#pragma unroll
        for (int k = 1; k < Cards; ++k) raise(a.flag[k] + t * int{sizeof(Word)}, a.call);
      }
    }
    return;
  }
  for (int u = block; u < a.tiles; u += Blocks) {
    __syncthreads();  // everyone has read `late` of the tile before
    if (tid == 0) {
      late = BREAK != 6 && !wait<false>(a.box->full + u, a.call, a.self, until);
      if (late) raise(reinterpret_cast<char*>(a.status), a.call);
      fence();
    }
    __syncthreads();
    if (late) return;
    int here = 0, after = 0, cut = 0;
    if constexpr (Sum) {
      const int64_t n = a.first + int64_t{u} * (Tile / 2), body = 44 * a.channel;
      const bool last = n >= body;
      const int64_t size = last ? a.tail : a.channel, in = last ? n - body : n;
      const int piece = static_cast<int>(in / size);
      cut = static_cast<int>((piece + 1) * size - in < Tile ? (piece + 1) * size - in : Tile);
      here = order_of(a, piece + (last ? 44 : 0));
      after = order_of(a, piece + (last ? 44 : 0) < 47 ? piece + (last ? 45 : 1) : 47);
    }
#pragma unroll
    for (int s = 0; s < Steps; ++s) {
      const int in = s * Pass + tid * Unit, at = u * Tile + in;
      if constexpr (Sum) {
#if BREAK == 2
        if (at < a.take[0] - Tile) {
#else
        if (at < a.take[0]) {
#endif
#if BREAK == 3
          const int code = here;
#else
          const int code = in / 2 < cut ? here : after;
#endif
          store(a.out[0] + at, sum(get(a.in[0] + at), get(a.got[1] + at), get(a.got[2] + at),
#if BREAK == 4
                                   get(a.got[2] + at), code));
#else
                                   get(a.got[3] + at), code));
#endif
        }
      } else {
        if (at < a.take[0] && a.out[0] != a.in[0]) store(a.out[0] + at, get(a.in[0] + at));
#pragma unroll
        for (int k = 1; k < Cards; ++k)
          if (at < a.take[k] - (BREAK == 2 ? Tile : 0)) store(a.out[k] + at, get(a.got[BREAK == 4 ? 1 : k] + at));
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    fence();
#pragma unroll
    for (int k = 1; k < Cards; ++k) raise(a.ack[k] + block * int{sizeof(Word)}, a.call);
  }
}

// rows: the chunk's rows; every card but the last has `width` of them.
int fill(Args& a, void* const* boxes, int self, uint32_t call, int rows, int width, int64_t limit, uint32_t* status) {
  constexpr int Row = 5120 * 2;
  const int short_rows = rows - 3 * width;
  if (self < 0 || self >= Cards || !status || limit <= 0 || width != (rows + 3) / 4 || short_rows < 1 ||
      width * Row > Tiles * Tile)
    return cudaErrorInvalidValue;
  for (int k = 0; k < Cards; ++k) {
    const int card = (self + k) % Cards;
    auto* box = static_cast<Box*>(boxes[card]);
    if (!box || reinterpret_cast<uintptr_t>(box) % Lead) return cudaErrorInvalidValue;
    if (k) a.put[k] = box->data[Cards - k - 1];
    a.flag[k] = reinterpret_cast<char*>(box->full) + 4 * self;
    a.ack[k] = reinterpret_cast<char*>(box->done) + 4 * self;
    a.take[k] = (card == Cards - 1 ? short_rows : width) * Row;
  }
  a.box = static_cast<Box*>(boxes[self]);
  for (int k = 1; k < Cards; ++k) a.got[k] = a.box->data[k - 1];
  a.self = self, a.call = call, a.limit = limit, a.status = status;
  a.tiles = (width * Row + Tile - 1) / Tile;
  return cudaSuccess;
}
bool aligned(const void* p) { return p && reinterpret_cast<uintptr_t>(p) % Unit == 0; }
}  // namespace

extern "C" int64_t v41lk23_box_bytes() { return sizeof(Box); }

// limit: cycles after which a waiting block gives up and writes `call` to *status (pinned host memory, 0 while all is well).
// All boxes start as zeros and the first call is number 1; every later call, of either kind, is one more, on all four cards.
// x: FP16 [rows, 5120], this card's partial sum; afterwards its own quarter holds the finished sum and the rest is unchanged.
// order: for each of the 48 pieces the third card and 4 * the fourth card, as plain card numbers.
extern "C" int v41lk23_scatter(void* const* boxes, int self, uint32_t call, void* x, int rows, int width, const uint8_t* order,
                               int64_t limit, uint32_t* status, cudaStream_t stream) {
  Args a{};
  if (int e = fill(a, boxes, self, call, rows, width, limit, status)) return e;
  const int64_t n = int64_t{rows} * 5120, channel = (n + 49151) / 49152 * 4096, tail = n - 11 * channel;
  if (!aligned(x) || tail / 4 < Tile / 2 || channel < tail) return cudaErrorInvalidValue;
  for (int i = 0; i < 48; ++i) {
    const int third = order[i] & 3, fourth = order[i] >> 2;
    if (fourth > 3 || third == fourth) return cudaErrorInvalidValue;
    a.order[i / 16] |= static_cast<uint64_t>(((third - self) & 3) | ((fourth - self) & 3) << 2) << (4 * (i % 16));
  }
  const int64_t quarter = int64_t{width} * 10240;
  const int mine = a.take[0];
  for (int k = 0; k < Cards; ++k) {
    a.in[k] = static_cast<const char*>(x) + (self + k) % Cards * quarter;
    a.send[k] = a.take[k];
    a.take[k] = mine;
  }
  a.out[0] = static_cast<char*>(x) + self * quarter;
  a.first = self * quarter / 2, a.channel = channel / 4, a.tail = tail / 4;
  exchange<true><<<2 * Blocks, Threads, 0, stream>>>(a);
  return cudaGetLastError();
}

// local: this card's quarter; out: FP16 [rows, 5120] or anything of 10,240 bytes a row. local may lie in place inside out.
extern "C" int v41lk23_gather(void* const* boxes, int self, uint32_t call, const void* local, void* out, int rows, int width,
                              int64_t limit, uint32_t* status, cudaStream_t stream) {
  Args a{};
  if (int e = fill(a, boxes, self, call, rows, width, limit, status)) return e;
  if (!aligned(local) || !aligned(out)) return cudaErrorInvalidValue;
  for (int k = 0; k < Cards; ++k) {
    a.in[k] = static_cast<const char*>(local);
    a.out[k] = static_cast<char*>(out) + (self + k) % Cards * (int64_t{width} * 10240);
    a.send[k] = a.take[0];
  }
  exchange<false><<<2 * Blocks, Threads, 0, stream>>>(a);
  return cudaGetLastError();
}
