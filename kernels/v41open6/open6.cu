// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_OPEN6: the opening of a round of at most six tokens and its two Engram lookups in few
// launches, with the bytes of the launches they stand for.
//
//   start   _hash_request, _hash_rows, _history_candidates; for both tables _can_publish,
//           _copy_request, _publish (deepseek_v41_engram*.py); the three pending words; and the
//           sharded embedding with its four-card sum, spread over the four FP32 streams.
//   door    _wait alone, in one block, for a take beside a layer.
//   take    _wait, the MXFP4 rows to FP16, _consume.
//   gather  the all-gather of the four quarters of the Engram projection.
//
// The request and the rows keep the shared-memory protocol of kernels/v41lk23/engram_reader.h, so a
// prompt's launches and these can follow each other on the same counters.
//
// The embedding: each token's row lies on one card, and the sum over the cards adds three zeros
// to it. Here every card reads the six packed rows from the card that has them. The table never
// changes, so nobody waits for anybody.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "q5_K.h"

namespace {
constexpr int Rows = 6, H = 5120, Streams = 4, Cards = 4, Heads = 24, Tables = 2, Threads = 256;
constexpr int Head = 8;                                    // words before a table's four requests, and before a request's ids
constexpr int Supers = H / 256, SuperWords = 11;           // a q5_K row: 20 blocks of 176 bytes
constexpr int Each = 4;                                    // of them in one block of threads
constexpr int RowBytes = 144, RowsEach = 8;  // an Engram row; how many one block takes
constexpr int Quarter = 5 * H / Cards / 8;                 // a card's part of a projected row, in 16 bytes
constexpr int Packs = Rows * Quarter;
constexpr uint64_t WaitNs = 60'000'000'000;
constexpr unsigned Empty = 0x7f7f7f7fu;

// What the CPU emulation gives in its own way (tests/v41_cut/open6_cpu.h).
#ifndef OPEN6_CPU
__device__ __forceinline__ void trap() { asm volatile("trap;"); }
__device__ __forceinline__ uint64_t now() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ int64_t acquire(const int64_t* p) {
  int64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint4 get(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void send(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1,%2,%3,%4};" : : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
#endif
__device__ __forceinline__ int64_t peek(const int64_t* p) { return *static_cast<const volatile int64_t*>(p); }
__device__ __forceinline__ void poke(int64_t* p, int64_t v) { *static_cast<volatile int64_t*>(p) = v; }
}  // namespace

struct Open6Start {
  const void *ids, *positions, *token_map;  // int32 or int64, as `wide` says: 1 ids, 2 positions, 4 token_map
  const uint8_t *valid, *prefilling;
  const int64_t *primes, *offsets, *multipliers, *pad, *history;  // [2, 24], [2, 24], [2, 4], [1], [4]
  int64_t *candidates, *metadata;                                 // [n + 1, 3], [3]
  int64_t *length, *position;
  uint8_t* prefill;
  int64_t* control;         // the reader's shared words, as this card sees them
  const int64_t* counters;  // [2]: the sequence of each table's next request
  const uint4* table[4];    // each card's rows of the embedding, q5_K
  float *hidden, *pre;      // [n, 4, 5120], [n, 4]
  int64_t channel_words, rank_words, vocab, max_context;
  int tokens, rank, per_card, wide;
};
struct Open6Take {
  const int64_t* channel;  // the table's shared words
  int64_t *request, *counter, *statistics;
  const uint4* rows;  // the shared rows of this table
  uint4* out;         // [count, 256] FP16
  int* done;          // how many blocks have read theirs; 0 between launches
  int count;
};
// A block of threads of one card has a partner in each other card, which writes into the slots
// that this block alone reads and empties. Which half of the slots a call uses is the epoch of
// that block. A card enters call i + 2 only after it has every part of i + 1, and a card sends
// those only after its own launch i has ended, its slots empty again.
struct alignas(16) Open6Box {
  unsigned epoch[64];
  uint4 data[2][Cards][Packs];
};
struct Open6Gather {
  Open6Box* box[4];
  const uint4* part;  // [n, 6400] FP16
  uint4* out;         // [n, 25600] FP16
  int tokens, rank;
};

namespace {
__device__ __forceinline__ int64_t whole(const void* p, int i, bool wide) {
  return wide ? static_cast<const int64_t*>(p)[i] : int64_t(static_cast<const int*>(p)[i]);
}

// One block a table: the hash of every token and head, straight into this card's request.
__device__ __forceinline__ void ask(const Open6Start& a, int table) {
  __shared__ int64_t near[3 + Rows];  // the three compressed tokens before this round, then its own
  const int tid = threadIdx.x, n = a.tokens;
  int64_t* channel = a.control + table * a.channel_words;
  int64_t* request = channel + Head + a.rank * a.rank_words;
  if (tid < 3) {
    near[tid] = whole(a.positions, 0, a.wide & 2) == 0 ? -1 : a.history[tid];
  } else if (tid < 3 + n) {
    const int t = tid - 3;
    const int64_t token = whole(a.ids, t, a.wide & 1);
    if (token < 0 || token >= a.vocab || whole(a.positions, t, a.wide & 2) != whole(a.positions, 0, a.wide & 2) + t) trap();
    near[tid] = a.valid[t] ? whole(a.token_map, int(token), a.wide & 4) : -1;
  } else if (tid == 31 && table == 0) {
    const int64_t start = whole(a.positions, 0, a.wide & 2);
    if (start < 0 || start + n > a.max_context || (start != 0 && (start != a.history[3] || a.metadata[2] != 0))) trap();
  }
  __syncthreads();
  if (tid < n * Heads) {
    const int t = tid / Heads, head = tid % Heads;
    const int64_t* multiplier = a.multipliers + table * 4;
    uint64_t value = 0;
    bool blocked = false;
#pragma unroll
    for (int lag = 0; lag < 4; ++lag) {
      int64_t token = near[3 + t - lag];
      blocked |= token == -1;
      if (blocked) token = *a.pad;
      if (lag < 2 + head / 8) value ^= uint64_t(token) * uint64_t(multiplier[lag]);
    }
    request[Head + tid] = int64_t(value) % a.primes[table * Heads + head] + a.offsets[table * Heads + head];
  } else if (tid == 224) {
    if (peek(request) >= a.counters[table]) trap();  // the last request has not been used
  } else if (tid == 225) {
    if (peek(channel + 1)) trap();  // the reader has failed
  } else if (tid == 226) {
    request[2] = n * Heads;
  } else if (table == 0 && tid >= 160 && tid < 160 + 3 * (n + 1)) {
    const int i = tid - 160;
    a.candidates[i] = near[i / 3 + i % 3];
  } else if (table == 0 && tid == 192) {
    const int64_t start = whole(a.positions, 0, a.wide & 2);
    a.metadata[0] = start, a.metadata[1] = n, a.metadata[2] = 1;
    *a.length = n, *a.position = start;
  } else if (table == 0 && tid == 193) {
    *a.prefill = *a.prefilling;
  }
  __threadfence_system();
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    poke(request, a.counters[table]);
  }
}

// Four of a token's twenty packed blocks.
__device__ __forceinline__ void embed(const Open6Start& a, int block) {
  __shared__ uint4 raw[Each * SuperWords];
  const int tid = threadIdx.x, row = block / (Supers / Each), first = block % (Supers / Each) * Each;
  if (tid < Each * SuperWords) {
    const int64_t token = whole(a.ids, row, a.wide & 1);
    if (token < 0 || token >= a.vocab) trap();
    const int owner = int(token) / a.per_card, local = int(token) % a.per_card;
    raw[tid] = a.table[owner][(int64_t(local) * Supers + first) * SuperWords + tid];
  } else if (first == 0 && tid >= 128 && tid < 128 + Streams) {
    a.pre[row * Streams + tid - 128] = tid == 128 ? 1.f : 0.f;
  }
  __syncthreads();
  const Super& x = reinterpret_cast<const Super*>(raw)[tid / 64];
  const int il = tid % 64 / 16, ir = tid % 16;
  const uint8_t *ql = x.low + 32 * il + 2 * ir, *qh = x.high + 2 * ir;
  float2 pair[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    uint8_t sc, m;
    const int bit = 2 * il + k;
    scale_min(bit, x.scales, sc, m);
    const float scale = __half2float(__low2half(x.dm)) * sc, least = __half2float(__high2half(x.dm)) * m;
    // The three other cards' zeros: they make +0 of -0.
    pair[k] = make_float2(__fadd_rn(__half2float(decoded(scale, least, ql[0], qh[0], k, bit)), 0.f),
                          __fadd_rn(__half2float(decoded(scale, least, ql[1], qh[1], k, bit)), 0.f));
  }
  float* out = a.hidden + row * (Streams * H) + (first + tid / 64) * 256 + 64 * il + 2 * ir;
#pragma unroll
  for (int s = 0; s < Streams; ++s) {
    *reinterpret_cast<float2*>(out + s * H) = pair[0];
    *reinterpret_cast<float2*>(out + s * H + 32) = pair[1];
  }
}

__global__ void open6_start_kernel(const __grid_constant__ Open6Start a) {
  if (blockIdx.x < Tables)
    ask(a, blockIdx.x);
  else
    embed(a, blockIdx.x - Tables);
}

// MXFP4: 0, .5, 1, 1.5, 2, 3, 4 or 6 with a sign, times two to the scale, FP32 and rounded once
//.
__device__ __forceinline__ float e2m1(unsigned code) {
  const unsigned mag = code & 7;
  return __uint_as_float(((code & 8) << 28) | (mag < 2 ? (mag ? 0x3f000000u : 0u) : (252u + mag) << 22));
}
// The reader answers a request in tens of microseconds. If its process is gone nobody raises the failure
// word, so the wait has an end of its own.
template <bool Acquire>
__device__ __forceinline__ void answered(const int64_t* channel, int64_t sequence) {
  const uint64_t begin = now();
  while ((Acquire ? acquire(channel) : peek(channel)) != sequence)
    if (peek(channel + 1) || now() - begin >= WaitNs) trap();
  if (!Acquire) acquire(channel);
  if (peek(channel + 1)) trap();
}
// One block stands until the rows are there, in front of a take on a stream beside the round's own. A layer runs several times
// slower beside the eighteen blocks of a take that wait, and 0.6 % beside this one (V100). It has a compute unit to
// itself, so 256 threads: with one, blocks of the layer's launches come to the same unit, and there they are slower (1.9 %; 1.4 % with acquires).
__global__ void __launch_bounds__(Threads) open6_door_kernel(const int64_t* channel, const int64_t* counter) {
  if (threadIdx.x == 0) answered<false>(channel, *counter);
  __syncthreads();
}

__global__ void open6_take_kernel(const __grid_constant__ Open6Take a) {
  __shared__ uint4 tile[RowsEach * RowBytes / 16];
  const int tid = threadIdx.x;
  const int64_t sequence = *a.counter;
  if (tid == 0) answered<true>(a.channel, sequence);
  __syncthreads();
  if (tid < RowsEach * RowBytes / 16) {
    tile[tid] = get(a.rows + blockIdx.x * (RowsEach * RowBytes / 16) + tid);
  } else if (blockIdx.x == 0 && tid == 96) {
    if (peek(a.channel + 5) != a.count) trap();
  } else if (blockIdx.x == 0 && tid >= 128 && tid < 132) {
    a.statistics[tid - 128] += tid == 128 ? 1 : peek(a.channel + 1 + tid - 128);
  }
  __syncthreads();
  // The block that comes last says that this card has used the rows.
  if (tid == 0 && atomicAdd(a.done, 1) == int(gridDim.x) - 1) {
    *a.done = 0;
    __threadfence_system();
    poke(a.request + 1, sequence);
    *a.counter = sequence + 1;
  }
  const int row = tid >> 5, lane = tid & 31;
  const unsigned* words = reinterpret_cast<const unsigned*>(tile + row * (RowBytes / 16));
  const unsigned packed = words[lane];
  const float scale = __uint_as_float(((words[32 + (lane >> 4)] >> ((lane & 12) * 2)) & 255) << 23);
  unsigned pairs[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const unsigned byte = packed >> (8 * j);
    const half lo = __float2half_rn(__fmul_rn(e2m1(byte), scale)), hi = __float2half_rn(__fmul_rn(e2m1(byte >> 4), scale));
    pairs[j] = __half_as_ushort(lo) | (unsigned(__half_as_ushort(hi)) << 16);
  }
  a.out[blockIdx.x * Threads + tid] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

__device__ __forceinline__ unsigned escape(unsigned word) {  // one NaN is kept for "nothing yet"; numbers and zeros are exact
  return word ^ (__vcmpeq2(word, Empty) & 0x017f017fu);
}
__global__ void open6_gather_kernel(const __grid_constant__ Open6Gather a) {
  const int tid = threadIdx.x, index = blockIdx.x * Threads + tid;
  const unsigned epoch = a.box[a.rank]->epoch[blockIdx.x];
  if (index < a.tokens * Quarter) {
    const uint4 own = a.part[index];
    const uint4 value = make_uint4(escape(own.x), escape(own.y), escape(own.z), escape(own.w));
#pragma unroll
    for (int r = 0; r < Cards; ++r)
      if (r != a.rank) send(&a.box[r]->data[epoch][a.rank][index], value);
    uint4* out = a.out + index / Quarter * (Cards * Quarter) + index % Quarter;
    out[a.rank * Quarter] = own;
    const uint64_t begin = now();
#pragma unroll
    for (int r = 0; r < Cards; ++r) {
      if (r == a.rank) continue;
      uint4* slot = &a.box[a.rank]->data[epoch][r][index];
      uint4 w = get(slot);
      while (__vcmpeq2(w.x, Empty) | __vcmpeq2(w.y, Empty) | __vcmpeq2(w.z, Empty) | __vcmpeq2(w.w, Empty)) {
        if (now() - begin >= WaitNs) trap();
        w = get(slot);
      }
      out[r * Quarter] = w;
      send(slot, make_uint4(Empty, Empty, Empty, Empty));
    }
  }
  __syncthreads();
  if (tid == 0) a.box[a.rank]->epoch[blockIdx.x] = epoch ^ 1;
}
}  // namespace

extern "C" int open6_box_bytes() { return sizeof(Open6Box); }
extern "C" int open6_box_clear(void* box) {
  Open6Box* b = static_cast<Open6Box*>(box);
  int rc = cudaMemset(b->epoch, 0, sizeof(b->epoch));
  return rc ? rc : cudaMemset(b->data, 0x7f, sizeof(b->data));
}
extern "C" int open6_share(void* base, void* handle) { return cudaIpcGetMemHandle(static_cast<cudaIpcMemHandle_t*>(handle), base); }
extern "C" int open6_start(const Open6Start* a, cudaStream_t stream) {
  if (a->tokens < 1 || a->tokens > Rows) return cudaErrorInvalidValue;
  open6_start_kernel<<<Tables + a->tokens * (Supers / Each), Threads, 0, stream>>>(*a);
  return cudaGetLastError();
}
extern "C" int open6_door(const int64_t* channel, const int64_t* counter, cudaStream_t stream) {
  open6_door_kernel<<<1, Threads, 0, stream>>>(channel, counter);
  return cudaGetLastError();
}
extern "C" int open6_take(const Open6Take* a, cudaStream_t stream) {
  if (a->count < Heads || a->count > Rows * Heads || a->count % Heads) return cudaErrorInvalidValue;
  open6_take_kernel<<<a->count / RowsEach, Threads, 0, stream>>>(*a);
  return cudaGetLastError();
}
extern "C" int open6_gather(const Open6Gather* a, cudaStream_t stream) {
  if (a->tokens < 1 || a->tokens > Rows) return cudaErrorInvalidValue;
  open6_gather_kernel<<<(a->tokens * Quarter + Threads - 1) / Threads, Threads, 0, stream>>>(*a);
  return cudaGetLastError();
}
