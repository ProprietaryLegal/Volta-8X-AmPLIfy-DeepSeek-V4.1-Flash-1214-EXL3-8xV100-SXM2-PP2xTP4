// SPDX-License-Identifier: Apache-2.0
// SM70 only. The six-row push protocol follows custom_all_reduce.cuh.
// FP32 order follows transition.cu of v41astra_ops. Its finish kernel is kept.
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
struct alignas(16) Mailbox {
  unsigned epoch[64];
  uint4 data[2][4][Packs];
};
static_assert(sizeof(Mailbox) == 256 + 8 * Rows * H * sizeof(half));
struct Peers {
  Mailbox* box[4];
};
struct Args {
  Peers peers;
  int rank;
  const half *x, *other;
  const float *residual, *post, *comb, *fn, *collapse;
  half* y;
  float *cbuf, *dots, *sq, *csq;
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
__device__ __forceinline__ uint4 push(const Args& a, int index, unsigned epoch) {
  Packet p = reinterpret_cast<const Packet*>(a.x)[index];
  if (a.other != nullptr) {
    const Packet q = reinterpret_cast<const Packet*>(a.other)[index];
#pragma unroll
    for (int j = 0; j < 4; ++j) p.v[j] = __hadd2(p.v[j], q.v[j]);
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
__device__ __forceinline__ float down(float x) {
#pragma unroll
  for (int step = 16; step; step >>= 1)
    x = add(x, __shfl_xor_sync(0xffffffffu, x, step));
  return x;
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

// Two warps exchange the two rows. Each group of four compute warps
// owns four coefficients, reusing each load for both rows. All 60
// blocks fit concurrently, even with one block resident per SM.
constexpr int T = 2;
constexpr int Groups = 6;
constexpr int Threads = 128 * Groups + T * 32;
constexpr int Blocks = Chunks * (Rows / T);
__global__ void __launch_bounds__(Threads, 1) reduce_parts(
    const __grid_constant__ Args a) {
  static_assert(Rows % T == 0 && Mix % Groups == 0);
  static_assert(Blocks == 60 && Threads == 832);
  constexpr int F = Mix / Groups;
  const int tid = threadIdx.x;
  const int iwork = tid - 32 * T;
  const int group = iwork / 128, warp = (iwork / 32) % 4;
  const int lane = tid & 31, pair = iwork % 128;
  const int first = (blockIdx.x % (Rows / T)) * T;
  const int chunk = blockIdx.x / (Rows / T);
  const int col = chunk * Cols + 2 * pair;
  __shared__ uint4 exchanged[T][32];
  __shared__ float sums[4][T][Mix + 2];
  float2 n[T][4];
  float2 weights[F][4];
  unsigned epoch = 0;
  const int index = (first + tid / 32) * (H / Pack) + chunk * 32 + lane;
  if (iwork < 0) {
    epoch = a.peers.box[a.rank]->epoch[blockIdx.x];
    const uint4 self = push(a, index, epoch);
    const uint4 value = receive(a, index, epoch, self);
    exchanged[tid / 32][lane] = value;
    reinterpret_cast<uint4*>(a.y)[index] = value;
  } else {
#pragma unroll
    for (int f = 0; f < F; ++f) {
      const int k = group * F + f;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        weights[f][i] = __ldg(reinterpret_cast<const float2*>(
            a.fn + (k * 4 + i) * H + col));
    }
    // Mix the residual while the three peer writes are in flight.
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const int row = first + t;
      float2 v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        v[i] = __ldg(reinterpret_cast<const float2*>(
            a.residual + (row * 4 + i) * H + col));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float* c = a.comb + row * 16 + j;
        float x = mul(v[0].x, c[0]), y = mul(v[0].y, c[0]);
#pragma unroll
        for (int i = 1; i < 4; ++i) {
          x = add(x, mul(v[i].x, c[i * 4]));
          y = add(y, mul(v[i].y, c[i * 4]));
        }
        n[t][j] = make_float2(x, y);
      }
    }
  }
  __syncthreads();
  if (tid == 0) a.peers.box[a.rank]->epoch[blockIdx.x] = epoch ^ 1;
  if (iwork >= 0) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const int row = first + t;
      const float2 u = __half22float2(reinterpret_cast<half2*>(exchanged[t])[pair]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float s = a.post[row * 4 + j];
        n[t][j].x = add(n[t][j].x, mul(s, u.x));
        n[t][j].y = add(n[t][j].y, mul(s, u.y));
      }
      if (group == 0) {
        const float2 c = linear(n[t], a.collapse + row * 4);
        *reinterpret_cast<float2*>(a.cbuf + row * H + col) = c;
        float ss = down(dot(n[t], n[t]));
        float cc = down(add(mul(c.x, c.x), mul(c.y, c.y)));
        if (lane == 0) {
          sums[warp][t][Mix] = ss;
          sums[warp][t][Mix + 1] = cc;
        }
      }
    }
#pragma unroll
    for (int f = 0; f < F; ++f) {
      const int k = group * F + f;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const float sum = down(dot(n[t], weights[f]));
        if (lane == 0) sums[warp][t][k] = sum;
      }
    }
  }
  __syncthreads();
  const int t = tid / 32, k = lane;
  if (t < T && k < Mix + 2) {
    const float value = add(add(sums[0][t][k], sums[2][t][k]),
                            add(sums[1][t][k], sums[3][t][k]));
    const int dst = (first + t) * Chunks + chunk;
    if (k < Mix) a.dots[dst * Mix + k] = value;
    else if (k == Mix) a.sq[dst] = value;
    else a.csq[dst] = value;
  }
}
}  // namespace

extern "C" int v41_hc6_init(void* storage, size_t bytes) {
  if (!storage || bytes != sizeof(Mailbox) || reinterpret_cast<uintptr_t>(storage) % 16)
    return cudaErrorInvalidValue;
  auto* box = static_cast<Mailbox*>(storage);
  cudaError_t status = cudaMemset(box->epoch, 0, sizeof(box->epoch));
  if (status != cudaSuccess) return status;
  status = cudaMemset(box->data, 0x7f, sizeof(box->data));
  if (status != cudaSuccess) return status;
  return cudaDeviceSynchronize();
}

extern "C" int v41_hc6_push(int abi, int rank, void* p0, void* p1,
                             void* p2, void* p3, const half* x,
                             const half* other, const float* residual,
                             const float* post, const float* comb,
                             const float* fn, const float* collapse, half* y,
                             float* cbuf, float* dots, float* sq, float* csq,
                             cudaStream_t stream) {
  if (abi != 1 || rank < 0 || rank >= 4) return cudaErrorInvalidValue;
  const Args a{{{static_cast<Mailbox*>(p0), static_cast<Mailbox*>(p1),
                 static_cast<Mailbox*>(p2), static_cast<Mailbox*>(p3)}},
               rank, x, other, residual, post, comb, fn, collapse, y,
               cbuf, dots, sq, csq};
  reduce_parts<<<Blocks, Threads, 0, stream>>>(a);
  return cudaGetLastError();
}
