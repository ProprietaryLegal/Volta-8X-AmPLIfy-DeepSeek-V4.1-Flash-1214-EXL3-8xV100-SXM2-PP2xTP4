// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// VLLM_V41_WIDE6: the split query projection of a round's six rows (v41split.so: wq_a and wkv, Q8, a quarter on each of a stage's four
// cards, and the query's norm) with eight chains of forty places a column in place of four of eighty. The same products, planes and
// mailbox; the parts of a sum are added in another order, so an output's last bit may differ from v41split.so's.
//
// Why: a chain's multiplies wait for one another, and a card's 28 multiplying blocks stand on 28 of its 80 units. Twice the warps hold
// twice the chains, each half as long. Ten or twenty chains were no faster: the loads and the wait for the other cards stay.
//
// The mailbox holds one launch and has no turns: between two launches the caller must have a four-card sum on the same stream (every
// layer has two), which no card passes before all have finished this launch. Waiting blocks: six, behind the 28 that never wait.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int Rows = 6, Query = 1280, Wide = 1792, Deep = 5120, Groups = Deep / 128, Chains = 8;
constexpr int Cards = 4, Tiles = Wide / 32, Share = Tiles / Cards, Senders = 2 * Share;
constexpr int Pack = 8, Slots = Wide / Pack, Packs = Rows * Slots;
constexpr int Workers = 64, Threads = 16 * Chains;  // of a block: those that collect a row, and all, two chains a warp
constexpr unsigned Empty = 0x7f7f7f7fu;
constexpr int Pitch = 17, Stripe = Rows * Pitch;  // in places of 16 bytes: a row of a group, and a group's six

struct Plane {  // Q8, tiles of 32 columns: a step of 32 weights is two words of 16 codes, a group four steps with one scale each
  const uint4 *codes, *scale;
  int tile0;
};
struct Args {
  uint4* box[Cards];  // [6, 224] and one word of the test builds
  int rank;
  const uint4* x;     // FP16 [6, 5120]
  Plane s[2];         // wq_a, wkv
  const float* norm;  // [1280]
  half *query, *key;  // [6, 1280], [6, 512]
};

__device__ __forceinline__ void row_col(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}
__device__ __forceinline__ void two(float (&c)[8], const uint4& x, const uint4& w) {
  row_col(c, x.x, x.y, w.x, w.y);
  row_col(c, x.z, x.w, w.z, w.w);
}
__device__ __forceinline__ half2 as_half2(uint32_t v) { return *reinterpret_cast<half2*>(&v); }
__device__ __forceinline__ uint32_t as_bits(half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

__device__ __forceinline__ void send(uint4* dst, uint4 value) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1,%2,%3,%4};"
               : : "l"(dst), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w) : "memory");
}
__device__ __forceinline__ uint4 get(const uint4* src) {
  uint4 value;
  asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w) : "l"(src) : "memory");
  return value;
}
// One NaN pattern means "not there yet". Every finite number, zero and infinity passes unchanged. No half of a packet is that pattern, so a
// word of it, which arrives whole, is there when it is no longer two of them.
__device__ __forceinline__ unsigned escape(unsigned word) { return word ^ (__vcmpeq2(word, Empty) & 0x017f017fu); }
__device__ __forceinline__ bool missing(uint4 w) { return w.x == Empty | w.y == Empty | w.z == Empty | w.w == Empty; }

// 32 weights of a lane, from codes ^ 128 and the step's scale: (code ^ 128) - 128 times the scale, rounded once.
__device__ __forceinline__ uint32_t weight(uint32_t code, int bytes, half2 scale) {
  return as_bits(__hmul2(__hadd2(as_half2(__byte_perm(code, 0x64646464u, bytes)), as_half2(0xe480e480u)), scale));  // 0x64nn is 1024 + nn, 0xe480 -1152
}
struct Group {
  uint4 code[4][2], scale, x[Rows];
};
__device__ __forceinline__ void load(Group& g, const Args& a, const Plane& s, int tile, int group, int from, int column) {
  const unsigned at = (unsigned(tile) * Groups + group) * 32;
  g.scale = __ldcs(s.scale + (at + from));
#pragma unroll
  for (int i = 0; i < 8; ++i) g.code[i / 2][i % 2] = __ldcs(s.codes + (at * 8 + from) + i * 32);
#pragma unroll
  for (int r = 0; r < Rows; ++r) g.x[r] = __ldg(a.x + Deep / 8 * r + group * 16 + column);
}

// Sixteen columns of one tile. Chain c adds groups c, c + 8, ... of 128 places, four at a time; then the chains in line.
__device__ __forceinline__ void project(const Args& a, uint4* data) {
  const int tile = a.rank * Share + blockIdx.x / 2, side = blockIdx.x % 2, lane = threadIdx.x & 31;
  const Plane& s = a.s[tile >= Query / 32];
  const int chain = (threadIdx.x / 32) * 2 + (lane >> 3 & 1), from = (lane & 23) + side * 8, column = (lane & 7) + (lane >> 4) * 8;
  const int row = min((lane & 3) + (lane >> 4) * 4, Rows - 1);
  uint4* rows = data + Stripe * chain;
  Group next, now;
  float acc[8] = {};
  load(next, a, s, tile - s.tile0, chain, from, column);
#pragma unroll 1
  for (int g = chain; g < Groups; g += Chains) {
    now = next;
#pragma unroll
    for (int r = 0; r < Rows; ++r) rows[r * Pitch + column] = now.x[r];
    __syncwarp();
    if (g + Chains < Groups) load(next, a, s, tile - s.tile0, g + Chains, from, column);  // on its way while `now` is multiplied
#pragma unroll 1
    for (int st = 0; st < 4; ++st) {
      uint4 in[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) in[j] = rows[row * Pitch + st * 4 + j];
      const half2 by = as_half2(__byte_perm(now.scale.x, now.scale.x, 0x1010));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t c0 = (&now.code[0][j / 2].x)[j % 2 * 2] ^ 0x80808080u, c1 = (&now.code[0][j / 2].x)[j % 2 * 2 + 1] ^ 0x80808080u;
        two(acc, in[j], make_uint4(weight(c0, 0x4140, by), weight(c0, 0x4342, by), weight(c1, 0x4140, by), weight(c1, 0x4342, by)));
      }
#pragma unroll
      for (int i = 0; i < 3; ++i) now.code[i][0] = now.code[i + 1][0], now.code[i][1] = now.code[i + 1][1];
      now.scale.x = now.scale.y, now.scale.y = now.scale.z, now.scale.z = now.scale.w;
    }
    __syncwarp();
  }
  __syncthreads();
  float2* red = reinterpret_cast<float2*>(data);
#pragma unroll
  for (int j = 0; j < 4; ++j) red[chain * 64 + j * 16 + column] = make_float2(acc[2 * j], acc[2 * j + 1]);
  __syncthreads();
  // Twelve threads: eight columns of a row each, the chains added from the first to the last.
  if (threadIdx.x < 2 * Rows) {
    const int m = threadIdx.x / 2, half_side = threadIdx.x % 2;
    const float2* own = red + 16 * (m >> 1 & 1) + 8 * (m >> 2) + (m & 1) + 4 * half_side;
    unsigned v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 sum{};
#pragma unroll
      for (int z = 0; z < Chains; ++z) {
        const float2 part = own[z * 64 + 32 * (i >> 1) + 2 * (i & 1)];
        sum.x += part.x, sum.y += part.y;
      }
      v[i] = escape(as_bits(__floats2half2_rn(sum.x, sum.y)));
    }
#pragma unroll
    for (int r = 0; r < Cards; ++r) send(a.box[r] + m * Slots + tile * 4 + side * 2 + half_side, make_uint4(v[0], v[1], v[2], v[3]));
  }
}

// One row: 224 packets, up to four a thread, which stands for threads t and t + 64 of norm.py's _short_rms.
struct Row {
  uint4 value[3][Workers], weight[3][2][Workers];
  float sum[2];
};
// A block's shared memory in places of 16 bytes: a group's rows for each chain, then the chains' sums there; or what a row's block keeps.
constexpr int Kept = sizeof(Row) / 16 + 1, Places = Chains * Stripe > Kept ? Chains * Stripe : Kept;
static_assert(Chains * 64 * sizeof(float2) <= Places * 16);
__device__ __forceinline__ void collect(const Args& a, Row& s) {
  const int t = threadIdx.x, row = blockIdx.x - Senders;
  const bool mine = t < Workers;  // the block is as wide as a multiplying one: the others only pass the barrier
  // Its packets in the order of the sum: the thread's eight squares, eight more from 1,024 on (as far as the row
  // goes), then those of thread t + 64, which has only eight. Last the key's, which passes through.
  auto place = [&](int i) { return t + (i == 0 ? 0 : i == 1 ? 2 * Workers : i == 2 ? Workers : Query / Pack); };
  auto there = [&](int i) { return i != 1 || t < Query / Pack - 2 * Workers; };
  auto slot = [&](int i) { return a.box[a.rank] + row * Slots + place(there(i) ? i : 0); };
  float sum = 0.f, first = 0.f;
  if (mine) {
#pragma unroll 1
    for (int i = 0; i < 3; ++i)
      if (there(i)) {
        const uint4* from = reinterpret_cast<const uint4*>(a.norm) + 2 * place(i);
        s.weight[i][0][t] = __ldg(from), s.weight[i][1][t] = __ldg(from + 1);
      }
    // All four are asked for at once, again until none is missing: after the last has come one way to the memory and back is left, not four.
    uint4 got[4];
    do {
#pragma unroll
      for (int i = 0; i < 4; ++i) got[i] = get(slot(i));
    } while (missing(got[0]) | missing(got[1]) | missing(got[2]) | missing(got[3]));
#pragma unroll
    for (int i = 0; i < 4; ++i) send(slot(i), make_uint4(Empty, Empty, Empty, Empty));
#pragma unroll
    for (int i = 0; i < 3; ++i) s.value[i][t] = got[i];
    reinterpret_cast<uint4*>(a.key + row * (Wide - Query))[t] = got[3];
#pragma unroll 1
    for (int i = 0; i < 3; ++i) {
      if (i == 2) first = sum, sum = 0.f;
      if (!there(i)) continue;
      const uint4 w = s.value[i][t];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 v = __half22float2(reinterpret_cast<const half2*>(&w)[j]);
        sum = __fadd_rn(__fadd_rn(sum, __fmul_rn(v.x, v.x)), __fmul_rn(v.y, v.y));
      }
    }
#pragma unroll 1
    for (int step = 16; step; step /= 2) {
      first = __fadd_rn(first, __shfl_xor_sync(0xffffffffu, first, step));
      sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, step));
    }
    if (t % 32 == 0) s.sum[t / 32] = __fadd_rn(first, sum);
  }
  __syncthreads();
  if (!mine) return;
  float mean, r;
  sum = __fadd_rn(s.sum[0], s.sum[1]);
  const float over = Query;
  asm("div.full.f32 %0,%1,%2;" : "=f"(mean) : "f"(sum), "f"(over));
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(__fadd_rn(mean, 1.0e-20f)));
#pragma unroll 1
  for (int i = 0; i < 3; ++i)
    if (there(i)) {
      const uint4 w = s.value[i][t], by[2] = {s.weight[i][0][t], s.weight[i][1][t]};
      half2 out[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 v = __half22float2(reinterpret_cast<const half2*>(&w)[j]), n = reinterpret_cast<const float2*>(by)[j];
        out[j] = __floats2half2_rn(__fmul_rn(__fmul_rn(r, v.x), n.x), __fmul_rn(__fmul_rn(r, v.y), n.y));
      }
      reinterpret_cast<uint4*>(a.query + row * Query)[place(i)] = *reinterpret_cast<const uint4*>(out);
    }
}

__global__ void __launch_bounds__(Threads) wide6(const __grid_constant__ Args a) {
  __shared__ uint4 data[Places];
  if (blockIdx.x < Senders)
    project(a, data);
  else
    collect(a, *reinterpret_cast<Row*>(data));
}
}  // namespace

// The entries of v41split.so. A mailbox's bytes, and a new mailbox: every packet "not there yet".
extern "C" long long slim_split_bytes() { return (Packs + 1) * sizeof(uint4); }
extern "C" int slim_split_open(void* box) {
  if (const auto rc = cudaMemset(box, 0x7f, Packs * sizeof(uint4))) return rc;
  return cudaMemset(static_cast<uint4*>(box) + Packs, 0, sizeof(uint4));
}
// box: the four cards' mailboxes. at: x, codes and scales of wq_a, codes and scales of wkv, the norm's weight, query, key.
extern "C" int slim_split6(int rank, void* const* box, void* const* at, cudaStream_t stream) {
  Args a{};
  for (int i = 0; i < Cards; ++i) a.box[i] = static_cast<uint4*>(box[i]);
  a.rank = rank, a.x = static_cast<const uint4*>(at[0]);
  for (int s = 0; s < 2; ++s) a.s[s] = {static_cast<const uint4*>(at[1 + 2 * s]), static_cast<const uint4*>(at[2 + 2 * s]), s * (Query / 32)};
  a.norm = static_cast<const float*>(at[5]), a.query = static_cast<half*>(at[6]), a.key = static_cast<half*>(at[7]);
  wide6<<<Senders + Rows, Threads, 0, stream>>>(a);
  return cudaGetLastError();
}
