// SPDX-License-Identifier: Apache-2.0
// The settle of a half of a target layer for the six rows of a round, without the next half's coefficients: the four-card
// sum of what every card has made, the hyper-connection mix, the new residual and the next half's normalized input. The
// partial sums stay in card memory, and a block of the next launch (balance.cuh, in choose6.cu and turn6.cu) makes the
// coefficients from them, which nothing reads before the next settle.
//
// It is slim_settle.cu with every sum in its order and every division its instruction. There
// the last block balanced the coefficients in forty divisions, one after another, while the card had nothing else.
//
// Little program: a unit keeps 128 KB and a layer's launches have more. So the residual of a column is mixed once and lies in
// shared memory for the six groups that multiply it, the two rows of a block take their turn there, and a lane has one word
// of the exchange.
//
// 60 blocks, a pair of rows times 256 columns each, one on a unit: a block that waits never keeps another out. They start in
// the order of their numbers, so with less of the card free the pairs finish one after another. Mailbox and epochs are those
// of v41_push_hc6; all these kernels share one buffer and can follow each other in one graph, as can slim_settle.cu's.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "balance.cuh"

namespace {
using late6::add;
using late6::invrms;
using late6::mul;
constexpr int H = 5120, Rows = 6, Cols = 256, Chunks = H / Cols, T = 2;  // T: rows a block
constexpr int Words = Cols / 2, Mail = H / 2 * Rows;                     // of two FP16 numbers: a row's in a block, a card's in a mailbox
constexpr int F = 4, Groups = 7, Threads = 128 * Groups;                 // sums a thread; six groups of 128 threads for 24 products, one for the squares
constexpr int Sums = late6::Sums, Blocks = Chunks * (Rows / T);
constexpr unsigned Empty = 0x7f7f7f7fu;
static_assert(late6::Chunks == Chunks && F * Groups >= Sums && Threads == T * Words + T * Cols + 128 && Blocks == 60);

// One communicator owns this suffix of its IPC buffer. An epoch has one writer per source slot and one reader, the
// destination. Before a rank can enter i + 2 it has received every i + 1, hence every rank finished i.
struct alignas(16) PushBox {
  unsigned epoch[64];
  unsigned data[2][4][Mail];
};
static_assert(sizeof(PushBox) == 256 + 8 * Rows * H * sizeof(half));
struct Args {
  PushBox* box[4];
  int rank;
  const half2 *x, *routes;  // [6, H] the projection or the shared expert; [6, H] or null, the routed experts' sum. x null: the launch before has sent
  float* residual;          // [6, 4, H], old in, new out
  const float *post, *comb, *fn, *collapse, *norm;
  half* out;
  float* sums;              // [6, 20, 26]
  unsigned* arrived;        // [3], a pair of rows each
  uint64_t wait;            // ns that a block waits for another card; for a block of its own launch a sixth of it
};

__device__ __forceinline__ void send(unsigned* to, unsigned value) { *const_cast<volatile unsigned*>(to) = value; }
__device__ __forceinline__ unsigned get(const unsigned* from) { return *const_cast<const volatile unsigned*>(from); }
// One NaN's bits mean that nothing has come. Finite numbers and signed zeros are exact.
__device__ __forceinline__ unsigned empty(unsigned word) { return __vcmpeq2(word, Empty); }
__device__ __forceinline__ unsigned escape(unsigned word) { return word ^ (empty(word) & 0x017f017fu); }
__device__ __forceinline__ unsigned bits(half2 v) { return *reinterpret_cast<const unsigned*>(&v); }
__device__ __forceinline__ uint64_t now() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
// The end of a wait. A test build says so in the sums and goes on with what there is.
__device__ __forceinline__ void give_up(const Args& a) {
#ifdef SAYS
  a.sums[0] = INFINITY;
#else
  asm volatile("trap;");
#endif
}

// A word of this card's part to the other three, and the four cards' sum: FP32, card 0 to 3, rounded once.
__device__ __forceinline__ half2 exchange(const Args& a, int at, unsigned epoch) {
  const int own = a.x ? a.rank : -1;  // sent before: it lies in this card's box like the others'
  unsigned mine = 0;
  if (a.x) {
    half2 v = a.x[at];
    if (a.routes) v = __hadd2(v, a.routes[at]);
    mine = escape(bits(v));
#pragma unroll
    for (int r = 0; r < 4; ++r)
      if (r != own) send(&a.box[r]->data[epoch][a.rank][at], mine);
  }
  unsigned* slot = &a.box[a.rank]->data[epoch][0][at];
  unsigned w[4], missing;
  const uint64_t until = now() + a.wait;
  while (true) {
    missing = 0;
#pragma unroll
    for (int r = 0; r < 4; ++r) w[r] = r == own ? mine : get(slot + r * Mail), missing |= empty(w[r]);
    if (!missing) break;
    if (now() > until) {
      give_up(a);
      break;
    }
  }
#pragma unroll
  for (int r = 0; r < 4; ++r)
    if (r != own) send(slot + r * Mail, Empty);
  float2 sum = __half22float2(reinterpret_cast<const half2&>(w[0]));
#pragma unroll
  for (int r = 1; r < 4; ++r) {
    const float2 v = __half22float2(reinterpret_cast<const half2&>(w[r]));
    sum.x = add(sum.x, v.x), sum.y = add(sum.y, v.y);
  }
  return __floats2half2_rn(sum.x, sum.y);
}

// N sums over a warp, lanes 16 apart first, then 8, 4, 2, 1. While more than one is left, each lane goes on with half of
// them and its partner with the rest. Lane k * 32 / N ends with sum k.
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
__device__ __forceinline__ float linear(const float (&n)[4], const float (&w)[4]) {
  float x = mul(n[0], w[0]);
#pragma unroll
  for (int i = 1; i < 4; ++i) x = add(x, mul(n[i], w[i]));
  return x;
}
__device__ __forceinline__ float dot(const float2 (&n)[4], const float2 (&w)[4]) {
  float x = mul(n[0].x, w[0].x), y = mul(n[0].y, w[0].y);
#pragma unroll
  for (int i = 1; i < 4; ++i) x = add(x, mul(n[i].x, w[i].x)), y = add(y, mul(n[i].y, w[i].y));
  return add(x, y);
}

__global__ void __launch_bounds__(Threads, 1) settle6_kernel(const __grid_constant__ Args a) {
  const int tid = threadIdx.x, lane = tid & 31, group = tid / 128, pair = tid % 128, warp = pair / 32;
  const int two = blockIdx.x / Chunks, first = two * T, chunk = blockIdx.x % Chunks;
  __shared__ __align__(8) half2 come[T][Words];
  __shared__ __align__(8) float mixed[T][4][Cols];
  __shared__ __align__(8) float collapsed[T][Cols];
  __shared__ float sums[4][T][F * Groups];
  __shared__ float squares[T][Chunks];
  __shared__ float inverse[T];
  // Threads 0 to 255 have a word of a row's exchange each, the next 512 a column of a row.
  const bool word = tid < T * Words;
  const int one = tid - T * Words, t = word ? tid / Words : one / Cols, col = one % Cols;
  const bool column = one >= 0 && one < T * Cols;
  float2 weights[F][4];
  if (group < Groups - 1) {  // on their way while the residual is mixed and the parts come
    const float* fn = a.fn + group * (F * 4 * H) + chunk * Cols + 2 * pair;
#pragma unroll
    for (int f = 0; f < F; ++f)
#pragma unroll
      for (int i = 0; i < 4; ++i) weights[f][i] = __ldg(reinterpret_cast<const float2*>(fn + (f * 4 + i) * H));
  }
  float n[4], c = 0.f;
  float* residual = a.residual + ((first + t) * 4) * H + chunk * Cols + col;
  unsigned epoch = 0;
  if (word) {
    epoch = a.box[a.rank]->epoch[blockIdx.x];
    come[t][pair] = exchange(a, (first + t) * (H / 2) + chunk * Words + pair, epoch);
  } else if (column) {
    float old[4], m[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      old[i] = residual[i * H];
      const float4 v = *reinterpret_cast<const float4*>(a.comb + (first + t) * 16 + i * 4);
      m[0][i] = v.x, m[1][i] = v.y, m[2][i] = v.z, m[3][i] = v.w;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) n[j] = linear(old, m[j]);
  }
  __syncthreads();
  if (tid == 0) a.box[a.rank]->epoch[blockIdx.x] = epoch ^ 1;
  if (column) {
    const float u = __half2float(reinterpret_cast<const half*>(come[t])[col]);
    const float4 s = *reinterpret_cast<const float4*>(a.post + (first + t) * 4), w = *reinterpret_cast<const float4*>(a.collapse + (first + t) * 4);
    const float by[4] = {s.x, s.y, s.z, s.w}, into[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) mixed[t][j][col] = n[j] = add(n[j], mul(by[j], u));
    collapsed[t][col] = c = linear(n, into);
  }
  __syncthreads();
#pragma unroll 1
  for (int r = 0; r < T; ++r) {
    float2 v[4];
    float product[F] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = reinterpret_cast<const float2*>(mixed[r][i])[pair];
    if (group < Groups - 1) {
#pragma unroll
      for (int f = 0; f < F; ++f) product[f] = dot(v, weights[f]);
    } else {
      const float2 w = reinterpret_cast<const float2*>(collapsed[r])[pair];
      product[0] = dot(v, v), product[1] = add(mul(w.x, w.x), mul(w.y, w.y));
    }
    const float sum = down(product);
    if (lane % (32 / F) == 0) sums[warp][r][group * F + lane / (32 / F)] = sum;
  }
  if (column)  // nobody waits for it
#pragma unroll
    for (int j = 0; j < 4; ++j) residual[j * H] = n[j];
  __syncthreads();
  if (tid < T * 32 && lane < Sums) {
    const int r = tid / 32;
    __stcg(a.sums + ((first + r) * Chunks + chunk) * Sums + lane, add(add(sums[0][r][lane], sums[2][r][lane]), add(sums[1][r][lane], sums[3][r][lane])));
    __threadfence();
  }
  __syncthreads();
  // Every block needs the square sums of the twenty of its rows. Launches count 0 to 19 and 20 to 39 in turn: a launch is
  // complete when the count has left its half, and the count needs no reset.
  if (tid == 0) {
    const bool low = atomicInc(a.arrived + two, 2 * Chunks - 1) < Chunks;
    const uint64_t until = now() + a.wait / 6;
    while ((get(a.arrived + two) < Chunks) == low)
      if (now() > until) {
        give_up(a);
        break;
      }
    __threadfence();
  }
  __syncthreads();
  if (tid < T * Chunks) squares[tid / Chunks][tid % Chunks] = __ldcg(a.sums + (first * Chunks + tid) * Sums + Sums - 1);
  __syncthreads();
  if (tid < T) {
    float all = 0.f;
#pragma unroll 4
    for (int i = 0; i < Chunks; ++i) all = add(all, squares[tid][i]);
    inverse[tid] = invrms(all, H);
  }
  __syncthreads();
  if (column) a.out[(first + t) * H + chunk * Cols + col] = __float2half_rn(mul(mul(c, inverse[t]), __ldg(a.norm + chunk * Cols + col)));
}
}  // namespace

// box: the four mailboxes. at: x, routes (either may be null), residual, post, comb, fn, collapse, norm, out, sums, arrived. Returns the runtime's error.
extern "C" int settle6(int rank, void* const* box, void* const* at, uint64_t wait, cudaStream_t stream) {
  Args a{};
  for (int i = 0; i < 4; ++i) a.box[i] = static_cast<PushBox*>(box[i]);
  auto f = [&](int i) { return static_cast<float*>(at[i]); };
  a.rank = rank, a.wait = wait;
  a.x = static_cast<const half2*>(at[0]), a.routes = static_cast<const half2*>(at[1]);
  a.residual = f(2), a.post = f(3), a.comb = f(4), a.fn = f(5), a.collapse = f(6), a.norm = f(7);
  a.out = static_cast<half*>(at[8]), a.sums = f(9), a.arrived = static_cast<unsigned*>(at[10]);
  settle6_kernel<<<Blocks, Threads, 0, stream>>>(a);
  return cudaGetLastError();
}
