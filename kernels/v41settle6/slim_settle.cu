// SPDX-License-Identifier: Apache-2.0
// settle6.cu's launch in little program, for both halves of a target layer: the four-card sum of
// a round's six rows (after the experts with a row's six routes summed first), the
// hyper-connection mix, its balancing, the new residual and the next half's normalized input.
// Every sum keeps settle6.cu's order and every division its instruction: the same bytes.
//
// Why: a compute unit keeps 128 KB of program, and what a layer's launches have beyond that is
// fetched again in every layer from memory the experts have emptied. Served, the half after the
// attention has two programs of its own (v41_push_hc6 24 KB, hc6_finish 28 KB) and the half
// after the experts a third (settle6 28 KB). This is one of 24 KB for both: whether a row has
// routes is asked while it runs, and what lies at a fixed distance is read from one address.
//
// One worker on a card: all 60 blocks fit on the 80 SMs at once, so a block that waits never keeps
// another out. With less of the card free, twenty SMs are enough, while blocks start in order. Mailbox and epochs are those of v41_push_hc6:
// all these kernels share one buffer and can follow each other in one graph.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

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
  const half *x, *routes;  // [6, H], the projection or the shared expert; [36, H], or without weights [6, H], or null
  const float* weights;    // [6, 6], a route's part; null when the experts gave a row's sum themselves (EXL3)
  float* residual;         // [6, 4, H], old in, new out
  const float *post, *comb, *fn, *collapse, *norm, *scale, *base;
  half* out;
  float *pre, *post_next, *comb_next;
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
// Without x the launch before this one has sent this card's part (exl3_send.cu), into this card's own box too.
__device__ __forceinline__ uint4 push(const Args& a, int index, unsigned epoch) {
  if (!a.x) return uint4{};
  Packet p = reinterpret_cast<const Packet*>(a.x)[index];
  if (a.routes && !a.weights) {
    const Packet q = reinterpret_cast<const Packet*>(a.routes)[index];
#pragma unroll
    for (int j = 0; j < 4; ++j) p.v[j] = __hadd2(p.v[j], q.v[j]);  // v41_push_hc6's addition
  } else if (a.routes) {
    const int row = index / (H / Pack);  // its routes are rows row * 6 to row * 6 + 5
    const Packet* route = reinterpret_cast<const Packet*>(a.routes) + index + row * (Rows - 1) * (H / Pack);
    const float* weight = a.weights + row * Rows;
    float2 sum[4] = {};
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
      const Packet q = route[i * (H / Pack)];
      const float w = __ldg(weight + i);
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
  uint4* slot = &a.peers.box[a.rank]->data[epoch][0][index];  // card r's part lies r * Packs further on
  const int own = a.x ? a.rank : -1;
  uint4 w[4];
  unsigned pending;
  do {
    pending = 0;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      w[r] = r == own ? self : get(slot + r * Packs);
      pending |= missing(w[r]);
    }
  } while (pending);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    if (r != own)
      send(slot + r * Packs, make_uint4(Empty, Empty, Empty, Empty));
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
// The partial sums of a pair of rows from all twenty blocks, in shared memory; the sum of one
// kind over the blocks in their order.
constexpr int T = 2;
using Partial = float[Chunks][Mix + 2];
__device__ __forceinline__ void total(const Partial& s, int k, float& kind, float& square, int which) {
  kind = 0.f, square = 0.f;
#pragma unroll 4
  for (int i = 0; i < Chunks; ++i) {
    kind = add(kind, s[i][k]);
    square = add(square, s[i][which]);
  }
}
// One warp: the next half's coefficients of a row. Lanes 0 to 15 hold the 4 x 4 grid, the next
// eight its weights before and after.
__device__ __forceinline__ void coefficients(const Partial& s, const float* scale, const float* base,
                                             float* comb, float* pre, float* post) {
  const int lane = threadIdx.x & 31, k = lane < 16 ? lane + 8 : lane & 7;
  float dd, ss;
  total(s, k, dd, ss, Mix);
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
constexpr int Groups = 6, Threads = 128 * Groups + T * 32, Blocks = Chunks * (Rows / T);
__global__ void __launch_bounds__(Threads, 1) slim_settle6_kernel(const __grid_constant__ Args a) {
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
  __shared__ Partial partial[T];
  __shared__ float inverse[T];
  __shared__ unsigned ticket;
  float2 n[T][4], weights[F][4], c[T];
  float* residual = a.residual + first * (4 * H) + col;
  unsigned epoch = 0;
  if (iwork < 0) {
    const int index = (first + tid / 32) * (H / Pack) + chunk * 32 + lane;
    epoch = a.peers.box[a.rank]->epoch[blockIdx.x];
    exchanged[tid / 32][lane] = receive(a, index, epoch, push(a, index, epoch));
  } else {
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        n[t][i] = *reinterpret_cast<const float2*>(residual + (t * 4 + i) * H);
    // Mix the residual while the three peer writes are in flight.
#pragma unroll
    for (int t = 0; t < T; ++t) {
      float m[16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 four = *reinterpret_cast<const float4*>(a.comb + (first + t) * 16 + i * 4);
        m[i * 4] = four.x, m[i * 4 + 1] = four.y, m[i * 4 + 2] = four.z, m[i * 4 + 3] = four.w;
      }
      float2 now[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float w[4] = {m[j], m[4 + j], m[8 + j], m[12 + j]};
        now[j] = linear(n[t], w);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) n[t][j] = now[j];
    }
    const float* fn = a.fn + group * (F * 4 * H) + col;
#pragma unroll
    for (int f = 0; f < F; ++f)
#pragma unroll
      for (int i = 0; i < 4; ++i)  // one address, the rest are offsets in the instruction
        weights[f][i] = __ldg(reinterpret_cast<const float2*>(fn + (f * 4 + i) * H));
  }
  __syncthreads();
  if (tid == 0) a.peers.box[a.rank]->epoch[blockIdx.x] = epoch ^ 1;
  if (iwork >= 0) {
    float product[T * F];
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const float2 u = __half22float2(reinterpret_cast<half2*>(exchanged[t])[pair]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float s = a.post[(first + t) * 4 + j];
        n[t][j] = make_float2(add(n[t][j].x, mul(s, u.x)), add(n[t][j].y, mul(s, u.y)));
      }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int f = 0; f < F; ++f) product[t * F + f] = dot(n[t], weights[f]);
    const float sum = down(product);
    const int k = lane / (32 / (T * F));
    if (lane % (32 / (T * F)) == 0) sums[warp][k / F][group * F + k % F] = sum;
    if (group == 0) {
      float square[2 * T];
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const float4 w4 = *reinterpret_cast<const float4*>(a.collapse + (first + t) * 4);
        const float w[4] = {w4.x, w4.y, w4.z, w4.w};
        c[t] = linear(n[t], w);
        square[t * 2] = dot(n[t], n[t]);
        square[t * 2 + 1] = add(mul(c[t].x, c[t].x), mul(c[t].y, c[t].y));
      }
      const float sum = down(square);
      const int k = lane / (32 / (2 * T));
      if (lane % (32 / (2 * T)) == 0) sums[warp][k / 2][Mix + k % 2] = sum;
    }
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
        *reinterpret_cast<float2*>(residual + (t * 4 + j) * H) = n[t][j];
  }
  // Launches count 0 to 19 and 20 to 39 in turn: a launch is complete when the count has
  // left its half, and the count needs no reset.
  if (tid == 0) {
    ticket = atomicInc(a.arrived + two, 2 * Chunks - 1);
    const bool low = ticket < Chunks;
    while ((*static_cast<volatile unsigned*>(a.arrived + two) < Chunks) == low) {
    }
    __threadfence();
  }
  __syncthreads();
  if (tid < sizeof(partial) / sizeof(float2))
    reinterpret_cast<float2*>(partial)[tid] = __ldcg(reinterpret_cast<const float2*>(a.sums + first * Chunks * (Mix + 2)) + tid);
  __syncthreads();
  if (tid < T) {
    float ss, same;
    total(partial[tid], Mix + 1, ss, same, Mix + 1);
    inverse[tid] = invrms(ss, H);
  }
  __syncthreads();
  if (iwork < 0) {
    const int row = first + tid / 32;
    if (ticket % Chunks == Chunks - 1)
      coefficients(partial[tid / 32], a.scale, a.base, a.comb_next + row * 16, a.pre + row * 4, a.post_next + row * 4);
  } else if (group == 0) {
    const float2 w = __ldg(reinterpret_cast<const float2*>(a.norm + col));
#pragma unroll
    for (int t = 0; t < T; ++t)
      *reinterpret_cast<half2*>(a.out + (first + t) * H + col) = __floats2half2_rn(
          mul(mul(c[t].x, inverse[t]), w.x), mul(mul(c[t].y, inverse[t]), w.y));
  }
}
}  // namespace

// box: the four mailboxes. at: x, routes, weights (both null after the attention, weights alone with EXL3's sum), residual, post, comb, fn, collapse, norm,
// scale, base, out, pre, post_next, comb_next, sums, arrived. Returns the runtime's error.
extern "C" int slim_settle6(int rank, void* const* box, void* const* at, cudaStream_t stream) {
  Args a{};
  for (int i = 0; i < 4; ++i) a.peers.box[i] = static_cast<PushBox*>(box[i]);
  a.rank = rank;
  auto f = [&](int i) { return static_cast<float*>(at[i]); };
  a.x = static_cast<const half*>(at[0]), a.routes = static_cast<const half*>(at[1]), a.weights = f(2);
  a.residual = f(3), a.post = f(4), a.comb = f(5), a.fn = f(6), a.collapse = f(7), a.norm = f(8), a.scale = f(9), a.base = f(10);
  a.out = static_cast<half*>(at[11]), a.pre = f(12), a.post_next = f(13), a.comb_next = f(14);
  a.sums = f(15), a.arrived = static_cast<unsigned*>(at[16]);
  slim_settle6_kernel<<<Blocks, Threads, 0, stream>>>(a);
  return cudaGetLastError();
}
