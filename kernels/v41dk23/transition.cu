// SPDX-License-Identifier: Apache-2.0
// Between two halves of a V4.1 draft layer on sm_70: the four-card sum of the last
// projection, the hyper-connection mix, and the next half's normalized input.
//
// Launch 1 (step): 80 blocks of 64 columns, all rows at once. Three warps push this card's
// part to the other three and wait for theirs. Meanwhile six warps read four of the 24
// coefficient rows each and mix the residual. Then all form the new residual, its 24 dot
// products, the collapsed row and the two square sums, per 64 columns.
// Launch 2 (finish): adds the 80 partial sums in chunk order, balances the mix for the
// next step and writes the normalized FP16 input.
//
// The mailbox protocol is the one of v41_push_hc6.cu (this repository, after
// custom_all_reduce.cuh): two epochs, one writer a slot, a reserved bit pattern for
// "nothing yet". Here an FP32 payload exists as well, because a draft row's expert sum can
// exceed FP16. Sums run over ranks 0..3 in FP32 on every card, so all cards agree bit for bit.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "draft.h"
#include "mma.cuh"

namespace {
using dk::kHidden;
constexpr int kRows = 5, kCols = 64, kChunks = kHidden / kCols, kMix = 24;
constexpr int kGroups = 6, kFns = kMix / kGroups, kSendWarps = 3;
constexpr int kThreads = (kGroups + kSendWarps) * 32;
constexpr int kPackets = kRows * kHidden / 4;  // FP32 payload, 16 bytes each
constexpr uint32_t kEmpty = 0x7f7f7f7fu;

}  // namespace
struct alignas(16) dk::Mailbox {
  uint32_t epoch[kChunks];
  uint4 data[2][4][kPackets];
};
static_assert(sizeof(dk::Mailbox) == dk::kMailboxBytes);
namespace {
__device__ __forceinline__ void put(uint4* to, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1,%2,%3,%4};"
               : : "l"(to), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 get(const uint4* from) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(from) : "memory");
  return v;
}
// kEmpty is 3.4e38 as FP32 and a NaN pair as FP16. A payload word that equals it is moved
// by its last bit, which is no finite FP16 value and no FP32 value a draft row reaches.
__device__ __forceinline__ uint32_t mark(uint32_t w) { return w == kEmpty ? w ^ 1u : w; }
__device__ __forceinline__ uint4 mark(uint4 v) {
  return make_uint4(mark(v.x), mark(v.y), mark(v.z), mark(v.w));
}
__device__ __forceinline__ bool absent(uint4 v) {
  return v.x == kEmpty || v.y == kEmpty || v.z == kEmpty || v.w == kEmpty;
}
using dk::as_half2;
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = __fadd_rn(x, __shfl_xor_sync(~0u, x, i));
  return x;
}
__device__ __forceinline__ float2 axpy(float2 s, float a, float2 x) {
  return make_float2(__fadd_rn(s.x, __fmul_rn(a, x.x)), __fadd_rn(s.y, __fmul_rn(a, x.y)));
}

template <int Kind, bool Last>
__global__ void __launch_bounds__(kThreads, 1)
    draft_step(const __grid_constant__ dk::StepArgs a) {
  constexpr bool Wide = Kind == dk::kExpertSum;
  constexpr int PerRow = Wide ? kCols / 4 : kCols / 8;  // packets of 16 bytes
  __shared__ float sum[kRows][kCols];
  __shared__ float part[kRows][kMix + 2];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int chunk = blockIdx.x, col = chunk * kCols + lane * 2;
  const bool work = warp < kGroups;
  float2 fn[kFns][4], mix[kRows][4];
  uint32_t epoch = 0;
  if (work) {
    if (!Last) {
#pragma unroll
      for (int f = 0; f < kFns; ++f)
#pragma unroll
        for (int i = 0; i < 4; ++i)
          fn[f][i] = ONCE(__ldg, reinterpret_cast<const float2*>(
              a.fn + ((warp * kFns + f) * 4 + i) * kHidden + col));
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if (r >= a.rows) break;
      if (Kind == dk::kStart) {
        const float2 v = __half22float2(
            reinterpret_cast<const half2*>(a.x)[(r * kHidden + col) / 2]);
#pragma unroll
        for (int j = 0; j < 4; ++j) mix[r][j] = v;
        continue;
      }
      float2 v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        v[i] = *reinterpret_cast<const float2*>(a.residual + (r * 4 + i) * kHidden + col);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float* c = a.comb + r * 16 + j;
        float2 s = make_float2(__fmul_rn(v[0].x, c[0]), __fmul_rn(v[0].y, c[0]));
#pragma unroll
        for (int i = 1; i < 4; ++i) s = axpy(s, c[i * 4], v[i]);
        mix[r][j] = s;
      }
    }
  } else if (Kind != dk::kStart) {
    const int at = t - kGroups * 32;
    epoch = a.box[a.rank]->epoch[chunk];
    if (at < a.rows * PerRow) {
      const int r = at / PerRow, p = at % PerRow;
      uint4 own;
      if (Wide) {
        // Routed partials [3 * row + j] in route order, then the shared expert's.
        const int c = (r * kHidden + chunk * kCols + p * 4) / 4;
        const uint2* y = reinterpret_cast<const uint2*>(a.x);
        float v[4] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint2 h = j < 3 ? y[(size_t(r) * 3 + j) * (kHidden / 4) + c - r * (kHidden / 4)]
                                : reinterpret_cast<const uint2*>(a.shared)[c];
          const float2 lo = __half22float2(as_half2(h.x)), hi = __half22float2(as_half2(h.y));
          if (j == 0) {
            v[0] = lo.x, v[1] = lo.y, v[2] = hi.x, v[3] = hi.y;
          } else {
            v[0] = __fadd_rn(v[0], lo.x), v[1] = __fadd_rn(v[1], lo.y);
            v[2] = __fadd_rn(v[2], hi.x), v[3] = __fadd_rn(v[3], hi.y);
          }
        }
        own = make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]), __float_as_uint(v[2]),
                         __float_as_uint(v[3]));
      } else {
        own = reinterpret_cast<const uint4*>(a.x)[(r * kHidden + chunk * kCols) / 8 + p];
      }
      own = mark(own);
      const int slot = r * (kHidden / 4) + chunk * (kCols / 4) + p;
#pragma unroll
      for (int k = 0; k < 4; ++k)
        if (k != a.rank) put(&a.box[k]->data[epoch][a.rank][slot], own);
      uint4 w[4];
      bool wait;
      do {
        wait = false;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          w[k] = k == a.rank ? own : get(&a.box[a.rank]->data[epoch][k][slot]);
          wait |= absent(w[k]);
        }
      } while (wait);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        if (k != a.rank)
          put(&a.box[a.rank]->data[epoch][k][slot], make_uint4(kEmpty, kEmpty, kEmpty, kEmpty));
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float2 v{};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t bits = q == 0 ? w[k].x : q == 1 ? w[k].y : q == 2 ? w[k].z : w[k].w;
          const float2 u = Wide ? make_float2(__uint_as_float(bits), 0.f)
                                : __half22float2(as_half2(bits));
          v.x = k ? __fadd_rn(v.x, u.x) : u.x;
          v.y = k ? __fadd_rn(v.y, u.y) : u.y;
        }
        if (Wide)
          sum[r][p * 4 + q] = v.x;
        else
          *reinterpret_cast<float2*>(&sum[r][p * 8 + q * 2]) = v;
      }
    }
  }
  __syncthreads();
  if (Kind != dk::kStart && t == kGroups * 32) a.box[a.rank]->epoch[chunk] = epoch ^ 1u;
  if (work) {  // every thread of the block meets at the one barrier below
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if (r >= a.rows) break;
      if (Kind != dk::kStart) {
        const float2 u = *reinterpret_cast<const float2*>(&sum[r][lane * 2]);
#pragma unroll
        for (int j = 0; j < 4; ++j) mix[r][j] = axpy(mix[r][j], a.post[r * 4 + j], u);
      }
      if (warp == r) {
        if (!Last) {
#pragma unroll
          for (int j = 0; j < 4; ++j)
            *reinterpret_cast<float2*>(a.residual + (r * 4 + j) * kHidden + col) = mix[r][j];
        }
        const float* p = a.pre + r * 4;
        float2 c = make_float2(__fmul_rn(mix[r][0].x, p[0]), __fmul_rn(mix[r][0].y, p[0]));
#pragma unroll
        for (int j = 1; j < 4; ++j) c = axpy(c, p[j], mix[r][j]);
        *reinterpret_cast<float2*>(a.collapsed + r * kHidden + col) = c;
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          ss = __fadd_rn(ss, __fadd_rn(__fmul_rn(mix[r][j].x, mix[r][j].x),
                                       __fmul_rn(mix[r][j].y, mix[r][j].y)));
        const float cc = __fadd_rn(__fmul_rn(c.x, c.x), __fmul_rn(c.y, c.y));
        ss = warp_sum(ss);
        const float cs = warp_sum(cc);
        if (!lane) part[r][kMix] = ss, part[r][kMix + 1] = cs;
      }
    }
    if (!Last) {
#pragma unroll
      for (int f = 0; f < kFns; ++f) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          if (r >= a.rows) break;
          float x = __fmul_rn(mix[r][0].x, fn[f][0].x), y = __fmul_rn(mix[r][0].y, fn[f][0].y);
#pragma unroll
          for (int i = 1; i < 4; ++i) {
            x = __fadd_rn(x, __fmul_rn(mix[r][i].x, fn[f][i].x));
            y = __fadd_rn(y, __fmul_rn(mix[r][i].y, fn[f][i].y));
          }
          const float s = warp_sum(__fadd_rn(x, y));
          if (!lane) part[r][warp * kFns + f] = s;
        }
      }
    }
  }
  __syncthreads();
  if (t < a.rows * (kMix + 2)) {
    const int r = t / (kMix + 2), k = t % (kMix + 2);
    if (!Last || k > kMix) a.sums[(r * (kMix + 2) + k) * kChunks + chunk] = part[r][k];
  }
}

// Sum of the 80 partials at s, on every lane of a warp.
__device__ __forceinline__ float total(const float* s, int lane) {
  float v = __fadd_rn(s[lane], s[lane + 32]);
  if (lane < kChunks - 64) v = __fadd_rn(v, s[lane + 64]);
  return warp_sum(v);
}
__device__ __forceinline__ float rsqrt_ftz(float a) {
  float z;
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(a));
  return z;
}
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

constexpr int kPieces = 5;  // blocks a row for the normalization
template <bool Last>
__global__ void __launch_bounds__(256) draft_finish(const __grid_constant__ dk::FinishArgs a) {
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int row = blockIdx.x / (kPieces + !Last), piece = blockIdx.x % (kPieces + !Last);
  const float* sums = a.sums + row * (kMix + 2) * kChunks;
  if (piece < kPieces) {
    const float inv = rsqrt_ftz(
        __fadd_rn(total(sums + (kMix + 1) * kChunks, lane) / float(kHidden), 1.0e-20f));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int at = piece * 512 + i * 256 + t;
      const float2 c = reinterpret_cast<const float2*>(a.collapsed + row * kHidden)[at];
      const float2 w = __ldg(reinterpret_cast<const float2*>(a.norm) + at);
      reinterpret_cast<half2*>(a.out + row * kHidden)[at] = __floats2half2_rn(
          __fmul_rn(__fmul_rn(c.x, inv), w.x), __fmul_rn(__fmul_rn(c.y, inv), w.y));
    }
    return;
  }
  __shared__ float m[kMix + 1];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int k = i * 8 + warp;
    if (k <= kMix) {
      const float v = total(sums + k * kChunks, lane);
      if (!lane) m[k] = v;
    }
  }
  __syncthreads();
  if (warp) return;
  constexpr float Eps = 1.0e-6f;
  const float inv = rsqrt_ftz(__fadd_rn(m[kMix] / float(4 * kHidden), 1.0e-20f));
  auto mixed = [&](int k, int s) {
    return __fadd_rn(__fmul_rn(__fmul_rn(m[k], inv), a.scale[s]), a.base[k]);
  };
  if (lane < 4) {
    a.pre[row * 4 + lane] = __fadd_rn(sigmoid(mixed(lane, 0)), Eps);
    a.post[row * 4 + lane] = 2.f * sigmoid(mixed(4 + lane, 1));
  }
  // Lane = 4 * source + output. Twenty balancing rounds over a 4 x 4 grid of lanes.
  const int id = lane & 15;
  float v = mixed(8 + id, 2);
  float top = fmaxf(v, __shfl_xor_sync(~0u, v, 1));
  top = fmaxf(top, __shfl_xor_sync(~0u, top, 2));
  v = expf(__fsub_rn(v, top));
  auto across = [](float x, int bit) {
    x = __fadd_rn(x, __shfl_xor_sync(~0u, x, bit));
    return __fadd_rn(x, __shfl_xor_sync(~0u, x, bit * 2));
  };
  v = __fadd_rn(v / across(v, 1), Eps);
  v = v / __fadd_rn(across(v, 4), Eps);
#pragma unroll 1
  for (int i = 1; i < 20; ++i) {
    v = v / __fadd_rn(across(v, 1), Eps);
    v = v / __fadd_rn(across(v, 4), Eps);
  }
  if (lane < 16) a.comb[row * 16 + lane] = v;
}
}  // namespace

cudaError_t dk::mailbox_reset(void* own) {
  auto* box = static_cast<Mailbox*>(own);
  cudaError_t rc = cudaMemset(box->epoch, 0, sizeof(box->epoch));
  if (rc == cudaSuccess) rc = cudaMemset(box->data, 0x7f, sizeof(box->data));
  return rc == cudaSuccess ? cudaDeviceSynchronize() : rc;
}

void dk::draft_transition(const StepArgs& s, const FinishArgs& f, int kind, bool last,
                          cudaStream_t stream) {
  const dim3 grid(kChunks);
  if (kind == kStart)
    draft_step<kStart, false><<<grid, kThreads, 0, stream>>>(s);
  else if (kind == kAttention)
    draft_step<kAttention, false><<<grid, kThreads, 0, stream>>>(s);
  else if (!last)
    draft_step<kExpertSum, false><<<grid, kThreads, 0, stream>>>(s);
  else
    draft_step<kExpertSum, true><<<grid, kThreads, 0, stream>>>(s);
  if (last)
    draft_finish<true><<<s.rows * kPieces, 256, 0, stream>>>(f);
  else
    draft_finish<false><<<s.rows * (kPieces + 1), 256, 0, stream>>>(f);
}
