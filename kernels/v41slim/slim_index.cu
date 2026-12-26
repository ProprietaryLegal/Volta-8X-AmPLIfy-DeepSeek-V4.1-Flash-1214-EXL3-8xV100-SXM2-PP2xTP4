// SPDX-License-Identifier: Apache-2.0
// The index search of a round's six rows over a stage's four cards: each row's best 512 places of the conversation, by
// the sum of the four cards' scores. The bytes of v41decode's score_push6 and v41astra's index_select, which are seven
// launches.
//
// Why: today every card gets every sum and then makes the same choice as the other three. Here a card sums a quarter
// of the places, chooses among them and sends the others only what can still be among the best 512: about 530 places a
// row in place of up to 524,288. And no wait needs a fence, because a value says itself that it has come.
//
//   score   each card's part of every place's score, into the mailbox of the card the place belongs to
//   own     waits for the four parts, adds them, counts the sums by size
//   send    the places of the own quarter at or above the size that leaves 512 or a few more, to all four cards
//   merge   waits for the four cards' places, takes the best 512 in the order of their places
//
// Order: larger score first, and among equal ones the lower place. The best 512 of all places lie among the best 512
// of each quarter, so what `send` leaves out can never be chosen.
//
// One launch of each a search, and no turns: no card passes `merge` before the other three have left `own`, and none
// can fill a mailbox of the next search before this card has scored it. That needs a row that waits in `merge`
// whenever there is anything to wait for in `own`: both ask the same number, the longest row's places (Args::end). And
// it needs that every card waits in `own`: above 512 places each has at least the 128 of the first stretch.
// A block waits only for launches before its own, on any card.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#ifdef NEW_SCORE
#include "slim_score.cuh"
#else
#include "slim_index_score.cuh"
#endif

namespace {
constexpr int Shift = 5, Bins = 65536 >> Shift;  // a size: 32 neighbouring values
constexpr int Room = 1024;                       // places a card can send for a row
constexpr int ScoreBlocks = 160, OwnBlocks = 26 * Rows, SendBlocks = 13 * Rows;
constexpr int OwnThreads = 256, SendThreads = 512, Last = (1 << 20) - 1;
constexpr unsigned Full = 0xffffffffu;

struct Mail {  // for each card that sends, and each row
  unsigned count[Cards][Rows];           // places + 1; 0: not there yet
  uint2 place[Cards][Rows][Room];        // place + 1, and its score's order + 65536; 0: not there yet
  unsigned gave_up[2];                   // only test builds write it
};
struct Work {
  int size[Rows][Bins], sent[Rows];
};
struct Args {
  Parts parts;
  Mail* mail[Cards];
  uint16_t* sum;  // [6, pitch / 4], this card's places without the others'
  Work* work;
  const half *q, *w;     // [48, 128], [48]
  const uint8_t* keys;   // [places, 68]
  const int64_t* pos;    // [6]
  const bool* valid;     // [6]
  unsigned long long* count;
  int* out;  // [6, 512]
  int places, ratio, small;
  __device__ __forceinline__ int n(int row) const { return valid[row] ? max(0, min(int(pos[row] + 1) / ratio, places)) : 0; }
  __device__ __forceinline__ int end() const {
    int most = 0;
#pragma unroll
    for (int r = 0; r < Rows; ++r) most = max(most, n(r));
    return most;
  }
  // How many of the places below n are this card's.
  __device__ __forceinline__ int own(int n) const { return n / Top * Stripe + min(max(n % Top - parts.rank * Stripe, 0), Stripe); }
};

__device__ __forceinline__ uint2 look(const void* p) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void post(void* p, unsigned a, unsigned b) {
  asm volatile("st.volatile.global.v2.b32 [%0], {%1,%2};" : : "l"(p), "r"(a), "r"(b) : "memory");
}
// Larger halves first, -0 below +0: index.cu's order.
__host__ __device__ __forceinline__ unsigned order(unsigned u) { return (u & 32768u) ? 65535u - u : u | 32768u; }
__device__ __forceinline__ int sum(int v) {
#pragma unroll
  for (int i = 16; i; i /= 2) v += __shfl_xor_sync(Full, v, i);
  return v;
}
__device__ __forceinline__ int before(int v) {  // the lanes below this one
  int all = v;
#pragma unroll
  for (int i = 1; i < 32; i *= 2) {
    const int t = __shfl_up_sync(Full, all, i);
    if (int(threadIdx.x & 31) >= i) all += t;
  }
  return all - v;
}

__global__ void __launch_bounds__(kThreads) index_score(const __grid_constant__ Args a) {
  // The last search's counts go here: no card counts again before its `own`.
  for (int i = blockIdx.x * kThreads + threadIdx.x; i < int(sizeof(Work) / 4); i += ScoreBlocks * kThreads)
    reinterpret_cast<int*>(a.work)[i] = 0;
  const int end = a.end();
  if (end <= Top) return;
#ifdef NEW_SCORE
  __shared__ __align__(16) char data[sizeof(ScoreShared)];
  score(a.q, a.w, reinterpret_cast<const unsigned*>(a.keys), a.parts, end, ScoreBlocks, *reinterpret_cast<ScoreShared*>(data), a.count);
#else
  __shared__ __align__(16) unsigned char smem[sizeof(LongStorage)];
  if (end <= a.small)
    short_score(a.q, a.w, a.keys, a.parts, end, smem, a.count);
  else
    long_score(a.q, a.w, reinterpret_cast<const unsigned*>(a.keys), a.parts, end, *reinterpret_cast<LongStorage*>(smem), a.count);
#endif
}

__device__ __forceinline__ unsigned add(unsigned a, unsigned b, unsigned c, unsigned d) {
  const float2 x = __half22float2(pairbits(a)), y = __half22float2(pairbits(b)), z = __half22float2(pairbits(c)), v = __half22float2(pairbits(d));
  const half2 r = __floats2half2_rn(((x.x + y.x) + z.x) + v.x, ((x.y + y.y) + z.y) + v.y);
  return __half_as_ushort(r.x) | (unsigned(__half_as_ushort(r.y)) << 16);
}
__device__ __forceinline__ bool missing(uint2 v, unsigned low, unsigned high) {
  const unsigned x = ~v.x, y = ~v.y;  // a half that is not there is 0 here
  return ((low & 1) && !(x & 65535)) || ((low & 2) && !(x >> 16)) || ((high & 1) && !(y & 65535)) || ((high & 2) && !(y >> 16));
}

// A block has one row and 1,024 of this card's places at a time, a thread four.
__global__ void __launch_bounds__(OwnThreads) index_own(const __grid_constant__ Args a) {
  const int row = blockIdx.x % Rows, t = threadIdx.x, end = a.end(), n = a.n(row), rank = a.parts.rank;
  if (end <= Top) return;
  __shared__ int size[Bins];
#pragma unroll
  for (int i = t; i < Bins; i += OwnThreads) size[i] = 0;
  __syncthreads();
  const bool counted = a.own(n) > Room;
  constexpr int Four = 4, Tile = OwnThreads * Four;
  uint16_t* const mine = a.parts.box[rank] + row * a.parts.pitch;
  for (int i = blockIdx.x / Rows * Tile + t * Four; ; i += OwnBlocks / Rows * Tile) {
    const int group = i / Stripe * Top, k = i % Stripe, first = group + rank * Stripe + k;
    const int live = end - first;
    if (group >= end) break;
    if (live <= 0) continue;
    const unsigned low = live > 1 ? 3 : 1, high = live > 3 ? 3 : live > 2 ? 1 : 0;
    uint2 v[Cards];
    bool wait;
    do {
#pragma unroll
      for (int c = 0; c < Cards; ++c) v[c] = look(mine + group + c * Stripe + k);
      wait = false;
#pragma unroll
      for (int c = 0; c < Cards; ++c) wait |= missing(v[c], low, high);
    } while (wait);
#pragma unroll
    for (int c = 0; c < Cards; ++c) post(mine + group + c * Stripe + k, Full, Full);
    const unsigned two[2] = {add(v[0].x, v[1].x, v[2].x, v[3].x), add(v[0].y, v[1].y, v[2].y, v[3].y)};
    *reinterpret_cast<uint2*>(a.sum + row * (a.parts.pitch / Cards) + i) = make_uint2(two[0], two[1]);
    if (counted)
#pragma unroll
      for (int j = 0; j < Four; ++j)
        if (first + j < n) atomicAdd(size + (order(two[j / 2] >> (16 * (j & 1)) & 65535) >> Shift), 1);
  }
  __syncthreads();
  if (!counted) return;
#pragma unroll
  for (int i = t; i < Bins; i += OwnThreads)
    if (const int c = size[i]) atomicAdd(a.work->size[row] + i, c);
}

// From the largest bin down: the first that brings the count to `want`, and the count with it. `warps` and `found` are
// shared; the caller has a barrier before (the bins) and gets one after (found).
template <int Threads, int Count>
__device__ __forceinline__ void find(const int* bins, int want, int* warps, int2* found) {
  constexpr int Each = Count / Threads;
  const int t = threadIdx.x, top = Count - 1 - t * Each;
  int x[Each], all = 0;
#pragma unroll
  for (int j = 0; j < Each; ++j) all += x[j] = bins[top - j];
  int above = before(all);
  if ((t & 31) == 31) warps[t / 32] = above + all;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < Threads / 32; ++w)
    if (w < t / 32) above += warps[w];
#pragma unroll
  for (int j = 0; j < Each; ++j) {
    if (above < want && above + x[j] >= want) *found = make_int2(top - j, above + x[j]);
    above += x[j];
  }
  __syncthreads();
}

struct SendShared {
  int warps[SendThreads / 32], low[1 << Shift];
  int2 found;
};
__device__ __forceinline__ void tell(const Args& a, int row, int slot, int n, unsigned u) {
#pragma unroll
  for (int c = 0; c < Cards; ++c) post(a.mail[c]->place[a.parts.rank][row] + slot, n + 1, u | 65536u);
}
// The threads of a warp whose bits are set in mask[j] send their place + j; one claim of room for all of them.
template <int Each>
__device__ __forceinline__ void append(const Args& a, int row, const unsigned (&mask)[Each], int place, const unsigned (&u)[Each]) {
  const int lane = threadIdx.x & 31;
  int all = 0;
#pragma unroll
  for (int j = 0; j < Each; ++j) all += __popc(mask[j]);
  if (!all) return;
  int slot = lane ? 0 : atomicAdd(a.work->sent + row, all);
  slot = __shfl_sync(Full, slot, 0);
#pragma unroll
  for (int j = 0; j < Each; ++j) {
    if (mask[j] >> lane & 1) tell(a, row, slot + __popc(mask[j] & ((1u << lane) - 1)), place + j, u[j]);
    slot += __popc(mask[j]);
  }
}

// Where one size holds more places than a card can send: what is above it goes as always, and block 0 of the row sends
// the best of the places of this size, the lower place first among equal ones, until there are 512.
__device__ __noinline__ void crowded(const Args& a, int row, int own, int bin, int want, SendShared& s) {
  const int t = threadIdx.x, warp = t / 32, lane = t & 31;
  const uint16_t* sums = a.sum + row * (a.parts.pitch / Cards);
  if (t < 1 << Shift) s.low[t] = 0;
  __syncthreads();
  for (int i = t; i < own; i += SendThreads) {
    const unsigned u = order(sums[i]);
    if (int(u >> Shift) == bin) atomicAdd(s.low + (u & ((1 << Shift) - 1)), 1);
  }
  __syncthreads();
  int value = 0, ties = 0;
  for (int j = (1 << Shift) - 1, above = 0; j >= 0; above += s.low[j--])
    if (above < want && above + s.low[j] >= want) value = bin << Shift | j, ties = want - above;
  __syncthreads();
  for (int first = 0, seen = 0; first < own; first += SendThreads) {
    const int i = first + t;
    const unsigned u[1] = {i < own ? order(sums[i]) : 0u};
    const bool in = i < own && int(u[0] >> Shift) == bin;
    const unsigned more = __ballot_sync(Full, in && int(u[0]) > value), same = __ballot_sync(Full, in && int(u[0]) == value);
    if (!lane) s.warps[warp] = __popc(same);
    __syncthreads();
    int rank = seen;
#pragma unroll
    for (int w = 0; w < SendThreads / 32; ++w) {
      if (w < warp) rank += s.warps[w];
      seen += s.warps[w];
    }
    __syncthreads();
    rank += __popc(same & ((1u << lane) - 1));
    const bool goes = more >> lane & 1 || (same >> lane & 1 && rank < ties);
    const unsigned mask[1] = {__ballot_sync(Full, goes)};
    append(a, row, mask, i / Stripe * Top + a.parts.rank * Stripe + i % Stripe, u);
  }
}

__device__ __forceinline__ void send(const Args& a, SendShared& s) {
  constexpr int Four = 4, Tile = SendThreads * Four;
  const int row = blockIdx.x % Rows, t = threadIdx.x, n = a.n(row), own = a.own(n);
  if (n <= Top) return;
  const uint16_t* sums = a.sum + row * (a.parts.pitch / Cards);
  int i = blockIdx.x / Rows * Tile + t * Four;
  uint2 v = i < own ? *reinterpret_cast<const uint2*>(sums + i) : make_uint2(0, 0);  // on its way while the size is looked for
  int bin = 0, total = own;
  if (own > Room) {
    find<SendThreads, Bins>(a.work->size[row], Top, s.warps, &s.found);
    bin = s.found.x, total = s.found.y;
  }
  const bool crowd = total > Room;
  if (!t && blockIdx.x < Rows)
#pragma unroll
    for (int c = 0; c < Cards; ++c) *const_cast<volatile unsigned*>(&a.mail[c]->count[a.parts.rank][row]) = (crowd ? Top : total) + 1;
  while (i - t * Four < own) {
    unsigned u[Four], mask[Four];
#pragma unroll
    for (int j = 0; j < Four; ++j) {
      u[j] = order((j < 2 ? v.x : v.y) >> (16 * (j & 1)) & 65535);
      mask[j] = __ballot_sync(Full, i + j < own && int(u[j] >> Shift) >= bin + crowd);
    }
    append(a, row, mask, i / Stripe * Top + a.parts.rank * Stripe + i % Stripe, u);
    i += SendBlocks / Rows * Tile;
    if (i < own) v = *reinterpret_cast<const uint2*>(sums + i);
  }
  if (crowd && blockIdx.x < Rows) {
    int above = 0;  // places in larger sizes than `bin`
#pragma unroll 1
    for (int i = bin + 1 + t; i < Bins; i += SendThreads) above += a.work->size[row][i];
    above = sum(above);
    if (!(t & 31)) s.warps[t / 32] = above;
    __syncthreads();
    above = sum((t & 31) < SendThreads / 32 ? s.warps[t & 31] : 0);
    __syncthreads();
    crowded(a, row, own, bin, Top - above, s);
  }
}

struct MergeShared {
  int count[Cards], warps[SendThreads / 32], bins[Bins], chosen[2][Top], used;
  int2 found;
};
// One row. A thread has up to eight of the places that came. Digit by digit, score first and then the lower place, find
// the 512th; the chosen ones are then sorted by place, one a thread.
__device__ __forceinline__ void merge(const Args& a, int row, MergeShared& s) {
  const int t = threadIdx.x, n = a.n(row);
  int* const out = a.out + row * Top;
  if (n <= Top) {
    out[t] = t < n ? t : -1;
    return;
  }
  Mail& mail = *a.mail[a.parts.rank];
  if (!t) s.used = 0;
  if (t < Cards) {
    volatile unsigned* flag = &mail.count[t][row];
    unsigned c;
    do {
      c = *flag;
    } while (!c);
    *flag = 0;
    s.count[t] = int(c) - 1;
  }
  __syncthreads();
  constexpr int Each = Cards * Room / SendThreads;
  uint2* at[Each];
  uint2 e[Each];
  unsigned open = 0, taken = 0;
#pragma unroll
  for (int j = 0; j < Each; ++j) {
    int i = j * SendThreads + t;
    at[j] = nullptr;
#pragma unroll
    for (int c = 0; c < Cards; ++c) {
      if (i >= 0 && i < s.count[c]) at[j] = mail.place[c][row] + i;
      i -= s.count[c];
    }
    if (at[j]) e[j] = look(at[j]), open |= 1u << j;
  }
#pragma unroll
  for (int j = 0; j < Each; ++j)
    if (at[j]) {
      while (!e[j].x || !e[j].y) e[j] = look(at[j]);
      post(at[j], 0, 0);
    }
  int want = Top;
#pragma unroll 1
  for (int digit = 0; digit < 4; ++digit) {
    // The score's upper 11 bits, its lower 5, the place's upper 11, its lower 9.
    int d[Each];
#pragma unroll
    for (int j = 0; j < Each; ++j) {
      const int u = int(e[j].y & 65535u), low = Last - int(e[j].x - 1);
      d[j] = digit == 0 ? u >> Shift : digit == 1 ? u & ((1 << Shift) - 1) : digit == 2 ? low >> 9 : low & 511;
    }
#pragma unroll
    for (int i = t; i < Bins; i += SendThreads) s.bins[i] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Each; ++j)
      if (open >> j & 1) atomicAdd(s.bins + d[j], 1);
    __syncthreads();
    find<SendThreads, Bins>(s.bins, want, s.warps, &s.found);
    const int bin = s.found.x, with = s.found.y, here = s.bins[bin];
#pragma unroll
    for (int j = 0; j < Each; ++j)
      if (open >> j & 1) {
        if (d[j] > bin || (d[j] == bin && with == want)) taken |= 1u << j;
        if (d[j] != bin) open &= ~(1u << j);
      }
    if (with == want) break;
    want -= with - here;
    __syncthreads();
  }
  __syncthreads();
  const int mine = __popc(taken), lower = before(mine);
  int slot = 0;
  if ((t & 31) == 31) slot = atomicAdd(&s.used, lower + mine);
  slot = __shfl_sync(Full, slot, 31) + lower;
#pragma unroll
  for (int j = 0; j < Each; ++j)
    if (taken >> j & 1) s.chosen[0][slot++] = int(e[j].x) - 1;
  __syncthreads();
  int v = s.chosen[0][t], turn = 1;
#pragma unroll 1
  for (int k = 1; k < Top; k *= 2)
#pragma unroll 1
    for (int j = k; j; j /= 2) {
      int other;
      if (j < 32) {
        other = __shfl_sync(Full, v, (t ^ j) & 31);
      } else {
        s.chosen[turn][t] = v;
        __syncthreads();
        other = s.chosen[turn][t ^ j];
        turn ^= 1;
      }
      v = !(t & j) == !(t & (2 * k)) ? min(v, other) : max(v, other);
    }
  out[t] = v;
}

__global__ void __launch_bounds__(SendThreads) index_send(const __grid_constant__ Args a) {
  __shared__ __align__(16) char data[sizeof(SendShared)];
  send(a, *reinterpret_cast<SendShared*>(data));
}
__global__ void __launch_bounds__(SendThreads) index_merge(const __grid_constant__ Args a) {
  __shared__ __align__(16) char data[sizeof(MergeShared)];
  merge(a, blockIdx.x, *reinterpret_cast<MergeShared*>(data));
}
// Both in one launch: the blocks that wait come after those that send.
__global__ void __launch_bounds__(SendThreads) index_send_merge(const __grid_constant__ Args a) {
  __shared__ __align__(16) char data[sizeof(MergeShared)];
  static_assert(sizeof(SendShared) <= sizeof(MergeShared));
  if (blockIdx.x < SendBlocks)
    send(a, *reinterpret_cast<SendShared*>(data));
  else
    merge(a, blockIdx.x - SendBlocks, *reinterpret_cast<MergeShared*>(data));
}
}  // namespace

// A card's mailbox and work, in one piece: the parts, the places that came, the own sums, the counts.
namespace {
constexpr long long pitch(long long width) { return (width + Top - 1) / Top * Top; }
constexpr long long mail_at(long long width) { return Rows * pitch(width) * 2; }
constexpr long long sum_at(long long width) { return mail_at(width) + (sizeof(Mail) + 15) / 16 * 16; }
constexpr long long work_at(long long width) { return sum_at(width) + Rows * pitch(width) / Cards * 2; }
}  // namespace
extern "C" long long slim_index_bytes(int width) { return work_at(width) + sizeof(Work); }
extern "C" int slim_index_open(void* box, int width) {
  if (const auto rc = cudaMemset(box, 0xff, mail_at(width))) return rc;
  return cudaMemset(static_cast<char*>(box) + mail_at(width), 0, slim_index_bytes(width) - mail_at(width));
}
// width: the mailbox's places, the same for every search; places: this one's keys, no more than that.
// at: q, w, keys, pos, valid, count, out. steps: 1 score, 2 own, 4 send, 8 merge, 16 both of these in one launch.
// small: up to this many places the scorer's tile of 64 places is used.
extern "C" int slim_index(int rank, void* const* box, void* const* at, int width, int places, int ratio, int small, int steps, cudaStream_t stream) {
  Args a{};
  for (int c = 0; c < Cards; ++c) {
    a.parts.box[c] = static_cast<uint16_t*>(box[c]);
    a.mail[c] = reinterpret_cast<Mail*>(static_cast<char*>(box[c]) + mail_at(width));
  }
  a.parts.rank = rank, a.parts.pitch = int(pitch(width)), a.places = places, a.ratio = ratio, a.small = small;
  a.sum = reinterpret_cast<uint16_t*>(static_cast<char*>(box[rank]) + sum_at(width));
  a.work = reinterpret_cast<Work*>(static_cast<char*>(box[rank]) + work_at(width));
  a.q = static_cast<const half*>(at[0]), a.w = static_cast<const half*>(at[1]), a.keys = static_cast<const uint8_t*>(at[2]);
  a.pos = static_cast<const int64_t*>(at[3]), a.valid = static_cast<const bool*>(at[4]);
  a.count = static_cast<unsigned long long*>(at[5]), a.out = static_cast<int*>(at[6]);
  if (steps & 1) index_score<<<ScoreBlocks, kThreads, 0, stream>>>(a);
  if (steps & 2) index_own<<<OwnBlocks, OwnThreads, 0, stream>>>(a);
  if (steps & 4) index_send<<<SendBlocks, SendThreads, 0, stream>>>(a);
  if (steps & 8) index_merge<<<Rows, SendThreads, 0, stream>>>(a);
  if (steps & 16) index_send_merge<<<SendBlocks + Rows, SendThreads, 0, stream>>>(a);
  return cudaGetLastError();
}
