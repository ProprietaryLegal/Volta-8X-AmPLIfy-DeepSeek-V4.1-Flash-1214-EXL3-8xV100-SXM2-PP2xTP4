// SPDX-License-Identifier: Apache-2.0
// The query projection of a round's six rows, a quarter on each of a stage's four cards, and its norm:
// slim.cu's slim8 (wq_a and wkv, Q8, 5120 to 1280 + 512) and norm.py's _short_rms in one launch, the same bytes.
//
// Why: all four cards multiply the same rows by the same 10.3 MB today. Here a card reads 2.6 MB, its 28
// blocks write what they made into a mailbox on every card, and six blocks, one a row, take the row's four
// parts, norm the query and write both outputs.
//
// The mailbox holds one launch and has no turns. A part may be written again only after all four cards have
// taken the last one: between two launches of this kernel the caller must have a four-card sum on the same
// stream (every layer has two), which no card passes before all have finished this launch.
//
// Waiting blocks: six, and they come after the 28 that never wait. Any seven free units keep it moving.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "dmv_load.cuh"

#ifndef AHEAD
#define AHEAD 2  // groups of weights on their way while one is multiplied
#endif

namespace {
constexpr int Rows = 6, Wide = 1792, Query = 1280, Deep = 5120, Groups = Deep / 128, Chains = 4;
constexpr int Cards = 4, Tiles = Wide / 32, Share = Tiles / Cards, Senders = 2 * Share;
constexpr int Pack = 8, Slots = Wide / Pack, Packs = Rows * Slots, Threads = 64;
constexpr unsigned Empty = 0x7f7f7f7fu;

struct Args {
  uint4* box[Cards];  // [6, 224] and one word that only test builds write
  int rank;
  const uint4* x;     // FP16 [6, 5120]
  XSeg s[2];          // wq_a, wkv
  const float* norm;  // [1280]
  half *query, *key;  // [6, 1280], [6, 512]
};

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
// One NaN pattern means "not there yet". Every finite number, zero and infinity passes unchanged.
__device__ __forceinline__ unsigned escape(unsigned word) { return word ^ (__vcmpeq2(word, Empty) & 0x017f017fu); }
__device__ __forceinline__ unsigned missing(uint4 w) {
  return __vcmpeq2(w.x, Empty) | __vcmpeq2(w.y, Empty) | __vcmpeq2(w.z, Empty) | __vcmpeq2(w.w, Empty);
}

struct Group {
  XLd<kXQ8> w;
  uint4 x[Rows];
};
__device__ __forceinline__ void hand_down(XLd<kXQ8>& a) {
#pragma unroll
  for (int st = 0; st < 3; ++st)
#pragma unroll
    for (int j = 0; j < 2; ++j) a.c[st][j] = a.c[st + 1][j];
  a.sc.x = a.sc.y, a.sc.y = a.sc.z, a.sc.z = a.sc.w;
}

// Sixteen columns of one tile: slim8's multiply, chain by chain in its order.
__device__ __forceinline__ void multiply(const Args& a, uint4* data) {
  constexpr int Pitch = 17, Stripe = Rows * Pitch;
  const int tile = a.rank * Share + blockIdx.x / 2, side = blockIdx.x % 2;
  const XSeg& sg = a.s[tile >= Query / 32];
  const int t = tile - sg.tile0, lane = threadIdx.x & 31;
  const int chain = (threadIdx.x / 32) * 2 + ((lane >> 3) & 1), from = (lane & 23) + side * 8;
  const int row = min((lane & 3) + (lane >> 4) * 4, Rows - 1), c = (lane & 7) + (lane >> 4) * 8;
  uint4* local = data + 2 * Stripe * chain;
  Group ahead[AHEAD], now;
  float acc[8] = {};
  int off = 0;
#pragma unroll 1
  for (int g = chain - AHEAD * Chains; g < Groups; g += Chains) {  // the first rounds only load
    if (g >= 0) {
      now = ahead[0];
      off = Stripe - off;
#pragma unroll
      for (int r = 0; r < Rows; ++r) local[off + r * Pitch + c] = now.x[r];
      __syncwarp();
    }
#pragma unroll
    for (int i = 1; i < AHEAD; ++i) ahead[i - 1] = ahead[i];
    if (const int next = g + AHEAD * Chains; next < Groups) {
      x_load<kXQ8>(ahead[AHEAD - 1].w, sg, t, next, Groups, from);
#pragma unroll
      for (int r = 0; r < Rows; ++r) ahead[AHEAD - 1].x[r] = __ldg(a.x + Deep / 8 * r + next * 16 + c);
    }
    if (g < 0) continue;
#pragma unroll 1
    for (int st = 0; st < 4; ++st) {
      uint4 in[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) in[j] = local[off + row * Pitch + st * 4 + j];
      uint32_t b[16];
      x_decode<kXQ8>(now.w, 0, b);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        x_mma(acc, in[j].x, in[j].y, b[4 * j], b[4 * j + 1]);
        x_mma(acc, in[j].z, in[j].w, b[4 * j + 2], b[4 * j + 3]);
      }
      hand_down(now.w);
    }
    __syncwarp();
  }
  __syncthreads();
  float2* red = reinterpret_cast<float2*>(data);
  const int at = (lane & 7) + (lane >> 4) * 8;
#pragma unroll
  for (int j = 0; j < 4; ++j) red[chain * 64 + j * 16 + at] = make_float2(acc[2 * j], acc[2 * j + 1]);
  __syncthreads();
  // Twelve threads: eight columns of a row each, the chains added from the first to the last.
  if (threadIdx.x < 2 * Rows) {
    const int m = threadIdx.x / 2, half_side = threadIdx.x % 2;
    const float2* own = red + 16 * ((m >> 1) & 1) + 8 * (m >> 2) + (m & 1) + 4 * half_side;
    half2 v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 sum{};
#pragma unroll
      for (int z = 0; z < Chains; ++z) {
        const float2 part = own[z * 64 + 32 * (i >> 1) + 2 * (i & 1)];
        sum.x += part.x, sum.y += part.y;
      }
      v[i] = __floats2half2_rn(sum.x, sum.y);
    }
    const uint4 bits = *reinterpret_cast<const uint4*>(v);
    const uint4 value = make_uint4(escape(bits.x), escape(bits.y), escape(bits.z), escape(bits.w));
#pragma unroll
    for (int r = 0; r < Cards; ++r) send(a.box[r] + m * Slots + tile * 4 + side * 2 + half_side, value);
  }
}

// One row: 224 packets, up to four a thread, which stands for threads t and t + 64 of _short_rms.
struct Row {
  uint4 value[3][Threads], weight[3][2][Threads];
  float sum[2];
};
__device__ __forceinline__ void collect(const Args& a, Row& s) {
  const int t = threadIdx.x, row = blockIdx.x - Senders;
  // Its packets in the order of the sum: the thread's eight squares, eight more from 1,024 on (as far as the row
  // goes), then those of thread t + 64, which has only eight. Last the key's, which passes through.
  auto place = [&](int i) { return t + (i == 0 ? 0 : i == 1 ? 2 * Threads : i == 2 ? Threads : Query / Pack); };
  auto there = [&](int i) { return i != 1 || t < Query / Pack - 2 * Threads; };
#pragma unroll 1
  for (int i = 0; i < 3; ++i)
    if (there(i)) {
      const uint4* from = reinterpret_cast<const uint4*>(a.norm) + 2 * place(i);
      s.weight[i][0][t] = __ldg(from), s.weight[i][1][t] = __ldg(from + 1);
    }
  float sum = 0.f, first = 0.f;
#pragma unroll 1
  for (int i = 0; i < 4; ++i) {
    if (i == 2) first = sum, sum = 0.f;
    if (!there(i)) continue;
    uint4 *slot = a.box[a.rank] + row * Slots + place(i), w;
    unsigned pending;
    do {
      w = get(slot);
      pending = missing(w);
    } while (pending);
    send(slot, make_uint4(Empty, Empty, Empty, Empty));
    if (i == 3) {
      reinterpret_cast<uint4*>(a.key + row * (Wide - Query))[t] = w;
      break;
    }
    s.value[i][t] = w;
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
  __syncthreads();
  float mean, scale;
  asm("div.full.f32 %0,%1,%2;" : "=f"(mean) : "f"(__fadd_rn(s.sum[0], s.sum[1])), "f"(float(Query)));
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(scale) : "f"(__fadd_rn(mean, 1.0e-20f)));
#pragma unroll 1
  for (int i = 0; i < 3; ++i)
    if (there(i)) {
      const uint4 w = s.value[i][t], by[2] = {s.weight[i][0][t], s.weight[i][1][t]};
      half2 out[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 v = __half22float2(reinterpret_cast<const half2*>(&w)[j]), n = reinterpret_cast<const float2*>(by)[j];
        out[j] = __floats2half2_rn(__fmul_rn(__fmul_rn(scale, v.x), n.x), __fmul_rn(__fmul_rn(scale, v.y), n.y));
      }
      reinterpret_cast<uint4*>(a.query + row * Query)[place(i)] = *reinterpret_cast<const uint4*>(out);
    }
}

__global__ void __launch_bounds__(Threads) slim_split6_kernel(const __grid_constant__ Args a) {
  __shared__ uint4 data[2 * Chains * Rows * 17];
  static_assert(sizeof(Row) <= sizeof(data));
  if (blockIdx.x < Senders)
    multiply(a, data);
  else
    collect(a, *reinterpret_cast<Row*>(data));
}
}  // namespace

// The bytes a card's mailbox takes, and a new mailbox: every packet "not there yet".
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
  for (int s = 0; s < 2; ++s) {
    a.s[s].codes = static_cast<const uint4*>(at[1 + 2 * s]), a.s[s].scale = static_cast<const uint4*>(at[2 + 2 * s]);
    a.s[s].tile0 = s * (Query / 32);
  }
  a.norm = static_cast<const float*>(at[5]), a.query = static_cast<half*>(at[6]), a.key = static_cast<half*>(at[7]);
  slim_split6_kernel<<<Senders + Rows, Threads, 0, stream>>>(a);
  return cudaGetLastError();
}
