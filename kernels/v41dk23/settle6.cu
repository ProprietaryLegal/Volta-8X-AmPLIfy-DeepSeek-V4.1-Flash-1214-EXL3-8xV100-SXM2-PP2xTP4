// SPDX-License-Identifier: Apache-2.0
// From a target layer's experts to its next half, for the six rows of a round, in one launch:
// the sum of a row's six routes, the four-card sum with the shared expert, the
// hyper-connection mix, its balancing, the new residual and the next half's normalized input.
//
// It stands for _mtp_weighted_reduce, the cast to FP16, v41_push_hc6 and
// v41astra hc6_finish (transition.cu). The sending warps form a row's sum over its routes
// themselves. Every sum keeps its order and every division its instruction, so the bytes are
// the same. hc6_finish reads the old residual, the sum and the collapsed row again to form
// what the first launch still holds in its registers. Here a block publishes its partial
// sums, waits for the other nineteen blocks of its two rows, and writes. The block that comes
// last balances the mix for the next half.
//
// Three things can differ (relay6). The attention half has no routes. The mix may come late: the
// launch before this one left its partial sums (`before`), and every block balances the
// coefficients of its own two rows while its numbers travel to the other cards. And the
// balancing may be left to the next launch in the same way. Nobody reads the coefficients in
// between, and it is the same arithmetic on the same sums.
//
// All 60 blocks fit on the 80 SMs at once, so a block that waits never keeps another out. With
// less of the card free, twenty SMs are enough.
// Mailbox and epochs are those of v41_push_hc6: both kernels share one buffer and can follow
// each other in one graph.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "draft.h"

namespace {
constexpr int H = 5120;
constexpr int Rows = 6;
constexpr int Cols = 256;
constexpr int Chunks = H / Cols;
constexpr int Mix = 24;
constexpr int Pack = 8;
constexpr int Packs = H * Rows / Pack;
constexpr unsigned Empty = 0x7f7f7f7fu;

// One communicator owns this suffix of its existing IPC buffer. An epoch
// has one writer per source slot and one reader, the destination. Before a
// rank can enter i+2 it has received every i+1, hence every rank finished i.
// No launch order between blocks is assumed. A block owns all consumers of
// the same two row segments. The graph runs on one stream per TP.
struct alignas(16) PushBox {
  unsigned epoch[64];
  uint4 data[2][4][Packs];
};
static_assert(sizeof(PushBox) == 256 + 8 * Rows * H * sizeof(half));
struct Peers {
  PushBox* box[4];
};
struct Args {
  Peers peers;
  int rank;
  const half *x, *routes;  // [6, H], the shared expert; [36, H]
  const float* weights;    // [6, 6], a route's part
  float* residual;         // [6, 4, H], old in, new out
  const float *post, *comb, *fn, *collapse, *norm, *scale, *base;
  half* out;
  float *pre, *post_next, *comb_next;
  const float *before, *scale_was, *base_was;  // the partial sums this half's mix is made of
  float* sums;        // [6, 20, 26]: 24 products, two square sums
  unsigned* arrived;  // [3], a pair of rows each
};
struct alignas(16) Packet {
  half2 v[4];
};
static_assert(sizeof(Packet) == sizeof(uint4));

__device__ __forceinline__ void send(uint4* dst, uint4 value) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1,%2,%3,%4};"
               : : "l"(dst), "r"(value.x), "r"(value.y), "r"(value.z),
                   "r"(value.w) : "memory");
}
__device__ __forceinline__ uint4 get(const uint4* src) {
  uint4 value;
  asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "l"(src) : "memory");
  return value;
}
__device__ __forceinline__ unsigned escape(unsigned word) {
  // Reserve one NaN bit pattern. Finite numbers and signed zeros are exact.
  return word ^ (__vcmpeq2(word, Empty) & 0x017f017fu);
}
__device__ __forceinline__ unsigned missing(uint4 w) {
  return __vcmpeq2(w.x, Empty) | __vcmpeq2(w.y, Empty) |
         __vcmpeq2(w.z, Empty) | __vcmpeq2(w.w, Empty);
}
// What a card sends: the shared expert's row plus the weighted sum of the row's six routes,
// FP32 with one rounding a product and addition, as _mtp_weighted_reduce does.
template <bool Routes>
__device__ __forceinline__ uint4 push(const Args& a, int index, unsigned epoch) {
  Packet p = reinterpret_cast<const Packet*>(a.x)[index];
  if constexpr (Routes) {
    const int row = index / (H / Pack), pack = index % (H / Pack);
    float2 sum[4] = {};
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
      const int route = row * Rows + i;
      const Packet q = reinterpret_cast<const Packet*>(a.routes)[route * (H / Pack) + pack];
      const float w = __ldg(a.weights + route);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 v = __half22float2(q.v[j]);
        sum[j] = make_float2(fmaf(v.x, w, sum[j].x), fmaf(v.y, w, sum[j].y));
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) p.v[j] = __hadd2(p.v[j], __floats2half2_rn(sum[j].x, sum[j].y));
  }
  const uint4 bits = *reinterpret_cast<const uint4*>(&p);
  const uint4 value = make_uint4(escape(bits.x), escape(bits.y),
                                 escape(bits.z), escape(bits.w));
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    if (r != a.rank) send(&a.peers.box[r]->data[epoch][a.rank][index], value);
  }
  return value;
}
__device__ __forceinline__ uint4 receive(const Args& a, int index,
                                         unsigned epoch, uint4 self) {
  auto& slots = a.peers.box[a.rank]->data[epoch];
  uint4 w[4];
  unsigned pending;
  do {
    pending = 0;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      w[r] = r == a.rank ? self : get(&slots[r][index]);
      pending |= missing(w[r]);
    }
  } while (pending);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    if (r != a.rank)
      send(&slots[r][index], make_uint4(Empty, Empty, Empty, Empty));
  }
  Packet sum;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 v = __half22float2(reinterpret_cast<Packet*>(&w[0])->v[j]);
#pragma unroll
    for (int r = 1; r < 4; ++r) {
      float2 t = __half22float2(reinterpret_cast<Packet*>(&w[r])->v[j]);
      v.x = __fadd_rn(v.x, t.x);
      v.y = __fadd_rn(v.y, t.y);
    }
    sum.v[j] = __floats2half2_rn(v.x, v.y);
  }
  return *reinterpret_cast<const uint4*>(&sum);
}
__device__ __forceinline__ float mul(float a, float b) {
  return __fmul_rn(a, b);
}
__device__ __forceinline__ float add(float a, float b) {
  return __fadd_rn(a, b);
}
// N sums over a warp, lanes 16 apart first, then 8, 4, 2, 1. While more than one is left, each
// lane goes on with half of them and its partner with the rest: 9 shuffles for eight sums, not
// 40. Lane k * 32 / N ends with sum k.
template <int N>
__device__ __forceinline__ float down(float (&v)[N]) {
  const int lane = threadIdx.x & 31;
  int step = 16;
#pragma unroll
  for (int n = N / 2; n; n /= 2, step /= 2) {
    const bool upper = lane & step;
#pragma unroll
    for (int i = 0; i < n; ++i) {
      const float got = __shfl_xor_sync(0xffffffffu, upper ? v[i] : v[i + n], step);
      v[i] = add(upper ? v[i + n] : v[i], got);
    }
  }
#pragma unroll
  for (int s = 16 / N; s; s /= 2) v[0] = add(v[0], __shfl_xor_sync(0xffffffffu, v[0], s));
  return v[0];
}
__device__ __forceinline__ float dot(const float2 (&n)[4],
                                      const float2 (&w)[4]) {
  float x = mul(n[0].x, w[0].x), y = mul(n[0].y, w[0].y);
#pragma unroll
  for (int i = 1; i < 4; ++i) {
    x = add(x, mul(n[i].x, w[i].x));
    y = add(y, mul(n[i].y, w[i].y));
  }
  return add(x, y);
}
__device__ __forceinline__ float2 linear(const float2 (&n)[4], const float* w) {
  float x = mul(n[0].x, w[0]), y = mul(n[0].y, w[0]);
#pragma unroll
  for (int i = 1; i < 4; ++i) {
    x = add(x, mul(n[i].x, w[i]));
    y = add(y, mul(n[i].y, w[i]));
  }
  return make_float2(x, y);
}


__device__ __forceinline__ float div_full(float a, float b) {
  float z;
  asm("div.full.f32 %0,%1,%2;" : "=f"(z) : "f"(a), "f"(b));
  return z;
}
__device__ __forceinline__ float invrms(float sq, int n) {
  float z;
  const float mean = add(div_full(sq, float(n)), 1.0e-20f);
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(mean));
  return z;
}
__device__ __forceinline__ float expo(float a) {
  float z;
  asm("ex2.approx.f32 %0,%1;" : "=f"(z) : "f"(mul(a, __uint_as_float(0x3fb8aa3b))));
  return z;
}
template <int Off>
__device__ __forceinline__ float sum4(float a) {
  const float b = add(a, __shfl_xor_sync(0xffffu, a, Off * 2));
  return add(b, __shfl_xor_sync(0xffffu, b, Off));
}
__device__ __forceinline__ float balance(float x) {
  constexpr float eps = 1.e-6f;
  float h = fmaxf(x, __shfl_xor_sync(0xffffu, x, 2));
  h = fmaxf(h, __shfl_xor_sync(0xffffu, h, 1));
  const float e = expo(add(x, -h));
  float s = add(div_full(e, sum4<1>(e)), eps);
  s = div_full(s, add(sum4<4>(s), eps));
#pragma unroll 1
  for (int i = 1; i < 20; ++i) {
    s = div_full(s, add(sum4<1>(s), eps));
    s = div_full(s, add(sum4<4>(s), eps));
  }
  return s;
}
// One warp: a half's coefficients of a row, from the row's partial sums. Lanes 0 to 15 hold
// the 4 x 4 grid, the next eight its weights before and after.
__device__ __forceinline__ void coefficients(const float* s, const float* scale, const float* base,
                                             float* comb, float* pre, float* post) {
  const int lane = threadIdx.x & 31, k = lane < 16 ? lane + 8 : lane & 7;
  float ss = 0.f, dd = 0.f;
#pragma unroll
  for (int i = 0; i < Chunks; ++i) {
    ss = add(ss, __ldcg(s + i * (Mix + 2) + Mix));
    dd = add(dd, __ldcg(s + i * (Mix + 2) + k));
  }
  const float c = __ldg(scale + (k < 8 ? k / 4 : 2)), b = __ldg(base + k);
  const float x = add(mul(mul(dd, invrms(ss, 4 * H)), c), b);
  const float sig = div_full(1.f, add(1.f, expo(-x)));
  if (lane < 16)
    comb[lane] = balance(x);
  else if (lane < 20)
    pre[k] = add(sig, 1.e-6f);
  else if (lane < 24)
    post[k - 4] = mul(2.f, sig);
}

// Two warps exchange the two rows. Each group of four compute warps owns four coefficient
// rows. Group 0 also holds the new residual and the collapsed rows until they are written.
constexpr int T = 2, Groups = 6, Threads = 128 * Groups + T * 32, Blocks = Chunks * (Rows / T);
// Late: this half's coefficients come from the sums of the launch before. Leave: the next
// half's are left to the next launch.
template <bool Routes, bool Late, bool Leave>
__global__ void __launch_bounds__(Threads, 1) settle6_kernel(const __grid_constant__ Args a) {
  static_assert(Rows % T == 0 && Mix % Groups == 0 && Blocks == 60 && Threads == 832);
  constexpr int F = Mix / Groups;
  const int tid = threadIdx.x, iwork = tid - 32 * T, lane = tid & 31;
  const int group = iwork / 128, warp = (iwork / 32) % 4, pair = iwork % 128;
  // Blocks start in the order of their numbers, so a pair of rows is twenty in a row: where only part
  // of the card is free (two workers on one card), the pairs finish one after another.
  const int two = blockIdx.x / Chunks, first = two * T, chunk = blockIdx.x % Chunks;
  const int col = chunk * Cols + 2 * pair;
  __shared__ uint4 exchanged[T][32];
  __shared__ float sums[4][T][Mix + 2];
  __shared__ float inverse[T];
  __shared__ unsigned ticket;
  __shared__ float mix[Late ? T : 1][Mix];  // Late: the grid, the weights before and after
  float2 n[T][4], weights[F][4], c[T];
  unsigned epoch = 0;
  auto load = [&] {
#pragma unroll
    for (int f = 0; f < F; ++f) {
      const int k = group * F + f;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        weights[f][i] = __ldg(reinterpret_cast<const float2*>(a.fn + (k * 4 + i) * H + col));
    }
  };
  auto place = [&] { return (first + tid / 32) * (H / Pack) + chunk * 32 + lane; };
  if constexpr (Late) {
    if (iwork < 0) {
      exchanged[tid / 32][lane] =
          push<Routes>(a, place(), a.peers.box[a.rank]->epoch[blockIdx.x]);
    } else if (iwork / 32 < T) {
      float* m = mix[iwork / 32];
      coefficients(a.before + (first + iwork / 32) * Chunks * (Mix + 2), a.scale_was, a.base_was,
                   m, m + 16, m + 20);
    }
    __syncthreads();
  }
  if (iwork < 0) {
    const int index = place();
    epoch = a.peers.box[a.rank]->epoch[blockIdx.x];
    const uint4 self = Late ? exchanged[tid / 32][lane] : push<Routes>(a, index, epoch);
    exchanged[tid / 32][lane] = receive(a, index, epoch, self);
  } else {
    if constexpr (!Late) load();
    // Mix the residual while the three peer writes are in flight.
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const int row = first + t;
      float2 v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        v[i] = *reinterpret_cast<const float2*>(a.residual + (row * 4 + i) * H + col);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float* m = (Late ? mix[Late ? t : 0] : a.comb + row * 16) + j;
        float x = mul(v[0].x, m[0]), y = mul(v[0].y, m[0]);
#pragma unroll
        for (int i = 1; i < 4; ++i) {
          x = add(x, mul(v[i].x, m[i * 4]));
          y = add(y, mul(v[i].y, m[i * 4]));
        }
        n[t][j] = make_float2(x, y);
      }
    }
    if constexpr (Late) load();
  }
  __syncthreads();
  if (tid == 0) a.peers.box[a.rank]->epoch[blockIdx.x] = epoch ^ 1;
  if (iwork >= 0) {
    float square[2 * T], product[T * F];
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const int row = first + t;
      const float2 u = __half22float2(reinterpret_cast<half2*>(exchanged[t])[pair]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float s = Late ? mix[Late ? t : 0][20 + j] : a.post[row * 4 + j];
        n[t][j].x = add(n[t][j].x, mul(s, u.x));
        n[t][j].y = add(n[t][j].y, mul(s, u.y));
      }
      if (group == 0) {
        c[t] = linear(n[t], Late ? mix[Late ? t : 0] + 16 : a.collapse + row * 4);
        square[t * 2] = dot(n[t], n[t]);
        square[t * 2 + 1] = add(mul(c[t].x, c[t].x), mul(c[t].y, c[t].y));
      }
#pragma unroll
      for (int f = 0; f < F; ++f) product[t * F + f] = dot(n[t], weights[f]);
    }
    if (group == 0) {
      const float sum = down(square);
      const int k = lane / (32 / (2 * T));
      if (lane % (32 / (2 * T)) == 0) sums[warp][k / 2][Mix + k % 2] = sum;
    }
    const float sum = down(product);
    const int k = lane / (32 / (T * F));
    if (lane % (32 / (T * F)) == 0) sums[warp][k / F][group * F + k % F] = sum;
  }
  __syncthreads();
  if (tid < T * 32 && lane < Mix + 2) {
    const int t = tid / 32;
    __stcg(a.sums + ((first + t) * Chunks + chunk) * (Mix + 2) + lane,
           add(add(sums[0][t][lane], sums[2][t][lane]), add(sums[1][t][lane], sums[3][t][lane])));
    __threadfence();
  }
  __syncthreads();
  // Group 0 needs the square sums of all twenty blocks. The rest it can write now.
  if (group == 0 && iwork >= 0) {
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        *reinterpret_cast<float2*>(a.residual + ((first + t) * 4 + j) * H + col) = n[t][j];
  }
  // Launches count 0 to 19 and 20 to 39 in turn: a launch is complete when the count has
  // left its half, and the count needs no reset.
  if (tid == 0) ticket = atomicInc(a.arrived + two, 2 * Chunks - 1);
  __syncthreads();
  if (tid < T) {
    const bool low = ticket < Chunks;
    while ((*static_cast<volatile unsigned*>(a.arrived + two) < Chunks) == low) {
    }
    __threadfence();
    const float* s = a.sums + (first + tid) * Chunks * (Mix + 2) + Mix + 1;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < Chunks; ++i) ss = add(ss, __ldcg(s + i * (Mix + 2)));
    inverse[tid] = invrms(ss, H);
  }
  __syncthreads();
  if (iwork < 0) {
    const int row = first + tid / 32;
    if (!Leave && ticket % Chunks == Chunks - 1)
      coefficients(a.sums + row * Chunks * (Mix + 2), a.scale, a.base, a.comb_next + row * 16,
                   a.pre + row * 4, a.post_next + row * 4);
  } else if (group == 0) {
    const float2 w = __ldg(reinterpret_cast<const float2*>(a.norm + col));
#pragma unroll
    for (int t = 0; t < T; ++t)
      *reinterpret_cast<half2*>(a.out + (first + t) * H + col) = __floats2half2_rn(
          mul(mul(c[t].x, inverse[t]), w.x), mul(mul(c[t].y, inverse[t]), w.y));
  }
}
}  // namespace

void dk::settle6(const Settle6Args& s, cudaStream_t stream) {
  Args a{};
  for (int i = 0; i < 4; ++i) a.peers.box[i] = static_cast<PushBox*>(s.box[i]);
  a.rank = s.rank;
  a.x = s.x, a.routes = s.routes, a.weights = s.weights;
  a.residual = s.residual, a.post = s.post, a.comb = s.comb, a.fn = s.fn, a.collapse = s.collapse;
  a.norm = s.norm, a.scale = s.scale, a.base = s.base, a.out = s.out;
  a.pre = s.pre, a.post_next = s.post_next, a.comb_next = s.comb_next;
  a.sums = s.sums, a.arrived = s.arrived;
  a.before = s.before, a.scale_was = s.scale_was, a.base_was = s.base_was;
  auto* kernel = settle6_kernel<true, false, false>;
  if (s.before || !s.routes || !s.comb_next) {
    decltype(kernel) all[2][2][2] = {
        {{settle6_kernel<false, false, false>, settle6_kernel<false, false, true>},
         {settle6_kernel<false, true, false>, settle6_kernel<false, true, true>}},
        {{settle6_kernel<true, false, false>, settle6_kernel<true, false, true>},
         {settle6_kernel<true, true, false>, settle6_kernel<true, true, true>}}};
    kernel = all[s.routes != nullptr][s.before != nullptr][s.comb_next == nullptr];
  }
  kernel<<<Blocks, Threads, 0, stream>>>(a);
}
