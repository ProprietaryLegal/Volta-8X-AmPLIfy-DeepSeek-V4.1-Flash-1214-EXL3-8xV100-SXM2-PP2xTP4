// SPDX-License-Identifier: Apache-2.0
// The hand-offs of a six-row decode round between boards, one launch a side.
//
//   hop_send   a card writes its quarter of the residual (and of the small fields) into the landing slot of its partner on the
//              next board: the partner's own memory where both boards hang under one PCIe switch, pinned host memory elsewhere.
//   hop_take   the partner takes each tile as it lands, keeps it, passes it to its three neighbours over NVLink and takes
//              theirs, so all four cards end with all four quarters. It replaces, per field, an NCCL receive, an NCCL gather
//              and a copy.
//   back_send  the last board's card writes the round's chosen tokens, next drafts and counts into pinned host memory.
//   back_take  cards of the earlier boards wait for them there. One block, so the card can do other work meanwhile.
//
// Nothing is computed: the bytes that arrive are the bytes that were sent, rank by rank, as with NCCL. Every tile carries the
// step's number as its flag, raised by thread 0 after the block's barrier and one system fence. Slots go round; the host lets a sender
// start only when the slot's last content has been taken (`taken`, pinned host memory). A wait that runs out writes the
// step's number to the status word and the host raises an error.
#include <cuda_runtime.h>

#include <cstdint>

#ifndef BREAK  // 1 to 6: builds that must fail the test
#define BREAK 0
#endif

namespace {
constexpr int Cards = 4, Threads = 256, Unit = 16, Tile = Threads * Unit;
constexpr int Wide = 30;  // tiles of the residual's quarter: 6 rows x 4 streams x 5,120 FP32 / 4 = 122,880 bytes
constexpr int More = 2, Packed = 6 * 864 * 4 / 4;  // two tiles behind the small fields: a quarter of six packed Engram rows, 5,184 bytes
constexpr int Blocks = Wide + 1 + More;             // the last two are launched only where such rows travel
constexpr int Rows = 1536, Keys = 384, Mix = 24;  // the last tile: quarters of kv_rows, index_keys and pre, in bytes
static_assert(Wide * Tile == 6 * 4 * 5120 * 4 / 4 && Rows / Unit + Keys / Unit + Mix / 4 <= Threads);
static_assert(Packed % Unit == 0 && Packed <= More * Tile);

struct Word { uint32_t a, b, c, d; };
struct Landing {            // one step's quarter; written by the card on the board before
  char data[Blocks][Tile];
  uint32_t flag[Blocks + 1];
  uint32_t pad[30];
};
struct Relay {              // one step's quarters from the three neighbours; [k - 1]: from the card k places on
  char data[Cards - 1][Blocks][Tile];
  Word flag[Blocks];        // word k: the card k places on has written its tile
  uint32_t pad[4];
};
static_assert(sizeof(Landing) % 128 == 0 && sizeof(Relay) % 16 == 0);

struct Send {
  const char *hidden, *rows, *keys;  // this card's quarter of each; rows and keys may be null together
  const char *mix, *packed;          // packed: null where no Engram rows travel
  Landing* to;
  uint32_t step;
};
struct Take {
  const Landing* from;
  const Relay* mine;
  char* put[Cards];         // [k]: where card k expects this card's tiles
  char* flag[Cards];        // [k]: this card's word of card k's first flag
  char *hidden[Cards], *rows[Cards], *keys[Cards], *mix[Cards], *packed[Cards];  // [k]: the place of card k's quarter in the full tensors
  uint32_t* taken;          // pinned host memory, one word a tile
  uint32_t* status;
  int64_t limit;
  uint32_t step;
};
struct Back {               // one step's result for one request
  uint32_t word[24];        // six chosen tokens and five drafts as 64-bit, then the two counts
  uint32_t flag, pad[7];
};

__device__ __forceinline__ Word get(const void* p) {
  Word w;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.a), "=r"(w.b), "=r"(w.c), "=r"(w.d) : "l"(p));
  return w;
}
__device__ __forceinline__ Word fresh(const void* p) {
  Word w;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.a), "=r"(w.b), "=r"(w.c), "=r"(w.d) : "l"(p));
  return w;
}
__device__ __forceinline__ uint32_t fresh1(const void* p) {
  uint32_t w;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(w) : "l"(p));
  return w;
}
__device__ __forceinline__ void store(void* p, const Word& w) {
  asm volatile("st.global.v4.u32 [%4], {%0,%1,%2,%3};" ::"r"(w.a), "r"(w.b), "r"(w.c), "r"(w.d), "l"(p) : "memory");
}
__device__ __forceinline__ void store1(void* p, uint32_t w) {
  asm volatile("st.volatile.global.u32 [%1], %0;" ::"r"(w), "l"(p) : "memory");
}
__device__ __forceinline__ void fence() { asm volatile("membar.sys;" ::: "memory"); }

// The tile after the residual holds three small fields: 96 threads carry kv_rows, 24 index_keys, 6 one 32-bit word of pre each.
constexpr int KeysAt = Rows / Unit, MixAt = KeysAt + Keys / Unit, End = MixAt + Mix / 4;

__global__ void hop_send(const Send a) {
  const int tid = threadIdx.x, tile = blockIdx.x;
  char* const to = a.to->data[tile] + tid * Unit;
  if (tile < Wide) {
#if BREAK == 1
    if (tile != Wide - 1 || tid != Threads - 1)
#endif
    store(to, get(a.hidden + tile * Tile + tid * Unit));
  } else if (tile > Wide) {
    const int at = (tile - Wide - 1) * Tile + tid * Unit;
    if (at < Packed - (BREAK == 5 ? Unit : 0)) store(to, get(a.packed + at));
  } else if (tid < MixAt) {
    if (a.rows) store(to, get(tid < KeysAt ? a.rows + tid * Unit : a.keys + (tid - KeysAt) * Unit));
  } else if (tid < End) {
    store1(to, fresh1(a.mix + (tid - MixAt) * 4));
  }
  __syncthreads();
  if (tid == 0) {
    fence();
    store1(&a.to->flag[tile], a.step);
  }
}

__global__ void hop_take(const Take a) {
  const int tid = threadIdx.x, tile = blockIdx.x;
  __shared__ int late;
  const int64_t until = clock64() + a.limit;
  if (tid == 0) {
    late = 0;
#if BREAK != 2
    while (fresh1(&a.from->flag[tile]) != a.step)
      if (clock64() > until) { late = 1; break; }
#endif
    fence();
  }
  __syncthreads();
  const int at = tile * Tile + tid * Unit;
  const int deep = at - (Wide + 1) * Tile;  // the place in a quarter of the packed rows
  const bool wide = tile < Wide, small = tile == Wide, more = tile > Wide && deep < Packed;
  const bool unit = small && tid < MixAt && a.rows[0], key = tid >= KeysAt, word = small && tid >= MixAt && tid < End;
  const int in = key ? (tid - KeysAt) * Unit : tid * Unit;
  if (!late) {
    const Word w = get(a.from->data[tile] + tid * Unit);  // plain loads: a warp fetches whole lines, sixteen volatile bytes at a time do not
    if (wide || unit || word || more) {
#pragma unroll
      for (int k = 1; k < Cards; ++k) store(a.put[k] + at, w);
    }
    if (wide) store(a.hidden[0] + at, w);
    else if (unit) store((key ? a.keys[0] : a.rows[0]) + in, w);
    else if (word) store1(a.mix[0] + (tid - MixAt) * 4, w.a);
    else if (more) store(a.packed[0] + deep, w);
  }
  __syncthreads();
  if (tid == 0 && !late) {
    fence();
#pragma unroll
    for (int k = 1; k < Cards; ++k) store1(a.flag[k] + tile * int{sizeof(Word)}, a.step);
    while (true) {
      const Word f = fresh(a.mine->flag + tile);
      if (f.b == a.step && f.c == a.step && f.d == a.step) break;
      if (clock64() > until) { late = 1; break; }
    }
    fence();
  }
  __syncthreads();
  if (!late) {
#pragma unroll
    for (int k = 1; k < Cards; ++k) {
      const Word w = get(a.mine->data[BREAK == 3 ? 0 : k - 1][tile] + tid * Unit);
      if (wide) store(a.hidden[k] + at, w);
      else if (unit) store((key ? a.keys[k] : a.rows[k]) + in, w);
      else if (word && BREAK != 4) store1(a.mix[k] + (tid - MixAt) * 4, w.a);
      else if (more && (BREAK != 6 || tile == Wide + 1)) store(a.packed[k] + deep, w);
    }
  }
  if (tid == 0) store1(late ? a.status : a.taken + tile, a.step);
}

__global__ void back_send(const int64_t* chosen, int width, const int64_t* drafts, const int32_t* sampled, const int32_t* rejected,
                          Back* to, uint32_t step) {
  const int tid = threadIdx.x;
  if (tid < 24) {
    uint32_t w = 0xffffffffu;
    if (tid < 12) {
      if (tid < 2 * width) w = fresh1(reinterpret_cast<const char*>(chosen) + 4 * tid);
    } else if (tid < 22) {
      w = fresh1(reinterpret_cast<const char*>(drafts) + 4 * (tid - 12));
    } else {
      w = fresh1(tid == 22 ? sampled : rejected);
    }
    store1(to->word + tid, w);
  }
  __syncthreads();
  if (tid == 0) {
    fence();
    store1(&to->flag, step);
  }
}

__global__ void back_take(const Back* from, int64_t* packet, int32_t* counts, uint32_t* taken, uint32_t* status, int64_t limit,
                          uint32_t step) {
  const int tid = threadIdx.x;
  __shared__ int late;
  if (tid == 0) {
    const int64_t until = clock64() + limit;
    late = 0;
    while (fresh1(&from->flag) != step)
      if (clock64() > until) { late = 1; break; }
    fence();
  }
  __syncthreads();
  if (!late && tid < 24) {
    const uint32_t w = fresh1(from->word + tid);
    store1(tid < 22 ? reinterpret_cast<char*>(packet) + 4 * tid : reinterpret_cast<char*>(counts) + 4 * (tid - 22), w);
  }
  __syncthreads();
  if (tid == 0) {
    fence();
    store1(late ? status : taken, step);
  }
}

bool aligned(const void* p, int n) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; }
}  // namespace

extern "C" int64_t v41lk23_landing_bytes() { return sizeof(Landing); }
extern "C" int64_t v41lk23_relay_bytes() { return sizeof(Relay); }
extern "C" int v41lk23_hop_tiles(int packed) { return packed ? Blocks : Blocks - More; }

// hidden FP32 [6, 4, 5120], rows FP16 [6, 512], keys FP16 [6, 128], mix FP32 [6, 4], packed INT32 [6, 864]: the full tensors of card `self`.
extern "C" int v41lk23_hop_send(int self, const void* hidden, const void* rows, const void* keys, const void* mix, const void* packed, void* landing,
                                uint32_t step, cudaStream_t stream) {
  if (self < 0 || self >= Cards || !aligned(hidden, Unit) || !aligned(mix, 4) || !aligned(landing, 128) || !rows != !keys ||
      (rows && (!aligned(rows, Unit) || !aligned(keys, Unit))) || (packed && !aligned(packed, Unit)) || !step)
    return cudaErrorInvalidValue;
  Send a{};
  a.hidden = static_cast<const char*>(hidden) + self * (Wide * Tile);
  a.rows = rows ? static_cast<const char*>(rows) + self * Rows : nullptr;
  a.keys = keys ? static_cast<const char*>(keys) + self * Keys : nullptr;
  a.mix = static_cast<const char*>(mix) + self * Mix;
  a.packed = packed ? static_cast<const char*>(packed) + self * Packed : nullptr;
  a.to = static_cast<Landing*>(landing), a.step = step;
  hop_send<<<v41lk23_hop_tiles(packed != nullptr), Threads, 0, stream>>>(a);
  return cudaGetLastError();
}

// relays: the four cards' relay slots for this step, by card number.
extern "C" int v41lk23_hop_take(int self, const void* landing, void* const* relays, void* hidden, void* rows, void* keys, void* mix, void* packed,
                                uint32_t* taken, uint32_t* status, int64_t limit, uint32_t step, cudaStream_t stream) {
  if (self < 0 || self >= Cards || !aligned(landing, 128) || !aligned(hidden, Unit) || !aligned(mix, 4) || !rows != !keys ||
      (rows && (!aligned(rows, Unit) || !aligned(keys, Unit))) || (packed && !aligned(packed, Unit)) || !aligned(taken, 4) || !aligned(status, 4) || limit <= 0 || !step)
    return cudaErrorInvalidValue;
  Take a{};
  for (int k = 0; k < Cards; ++k) {
    const int card = (self + k) % Cards;
    auto* relay = static_cast<Relay*>(relays[card]);
    if (!aligned(relay, Unit)) return cudaErrorInvalidValue;
    if (k) a.put[k] = relay->data[Cards - k - 1][0], a.flag[k] = reinterpret_cast<char*>(relay->flag) + 4 * (Cards - k);
    a.hidden[k] = static_cast<char*>(hidden) + card * (Wide * Tile);
    a.rows[k] = rows ? static_cast<char*>(rows) + card * Rows : nullptr;
    a.keys[k] = keys ? static_cast<char*>(keys) + card * Keys : nullptr;
    a.mix[k] = static_cast<char*>(mix) + card * Mix;
    a.packed[k] = packed ? static_cast<char*>(packed) + card * Packed : nullptr;
  }
  a.from = static_cast<const Landing*>(landing), a.mine = static_cast<const Relay*>(relays[self]);
  a.taken = taken, a.status = status, a.limit = limit, a.step = step;
  hop_take<<<v41lk23_hop_tiles(packed != nullptr), Threads, 0, stream>>>(a);
  return cudaGetLastError();
}

// One request. chosen INT64 [width <= 6], drafts INT64 [5], sampled and rejected INT32 [1]; slot: 128 bytes of pinned host memory.
extern "C" int v41lk23_back_send(const int64_t* chosen, int width, const int64_t* drafts, const int32_t* sampled,
                                 const int32_t* rejected, void* slot, uint32_t step, cudaStream_t stream) {
  if (!aligned(chosen, 8) || width < 1 || width > 6 || !aligned(drafts, 8) || !aligned(sampled, 4) || !aligned(rejected, 4) ||
      !aligned(slot, 128) || !step)
    return cudaErrorInvalidValue;
  back_send<<<1, 32, 0, stream>>>(chosen, width, drafts, sampled, rejected, static_cast<Back*>(slot), step);
  return cudaGetLastError();
}

// packet INT64 [11], counts INT32 [2].
extern "C" int v41lk23_back_take(const void* slot, int64_t* packet, int32_t* counts, uint32_t* taken, uint32_t* status, int64_t limit,
                                 uint32_t step, cudaStream_t stream) {
  if (!aligned(slot, 128) || !aligned(packet, 8) || !aligned(counts, 4) || !aligned(taken, 4) || !aligned(status, 4) || limit <= 0 || !step)
    return cudaErrorInvalidValue;
  back_take<<<1, 32, 0, stream>>>(static_cast<const Back*>(slot), packet, counts, taken, status, limit, step);
  return cudaGetLastError();
}
