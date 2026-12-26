// SPDX-License-Identifier: Apache-2.0
// The 512 greatest of a row's FP16 scores, as ascending places: v41astra/index.cu's index_sparse and index_warp (this build), here with a stride of its
// own, up to 524,288 keys (32 segments; it stopped at 262,144 and longer chats fell back to a kernel of one block a row) and any number of rows.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace v41pick {
namespace {
constexpr int K = 512;
constexpr unsigned FULL = 0xffffffffu;
struct Args {
  const uint16_t* data;
  const int64_t* positions;
  const bool* valid;
  int* output;
  int* scratch;
  int width, stride, ratio;
  __device__ __forceinline__ int n(int r) const {
    return valid[r] ? min(int(positions[r] + 1) / ratio, width) : 0;
  }
  __device__ __forceinline__ unsigned bits(int r, int col) const {
    unsigned u = __ldg(data + int64_t{r} * stride + col);
    // Order by the transformed half bits, including signed zero.
    return (u & 32768u) ? 65535u - u : u | 32768u;
  }
};
__device__ __forceinline__ int sum(int v) {
#pragma unroll
  for (int i = 16; i > 0; i /= 2) v += __shfl_down_sync(FULL, v, i);
  return v;
}
__device__ __forceinline__ int scan(int v, int lane) {
#pragma unroll
  for (int i = 1; i < 32; i *= 2) {
    int t = __shfl_up_sync(FULL, v, i);
    if (lane >= i) v += t;
  }
  return v;
}
__device__ __forceinline__ void get_bin(const int* bins, int want, int2* dest) {
  // Find the descending inclusive threshold. Return the number of equal elements still required after taking all larger elements.
  const int tid = threadIdx.x;
  int x[8];
#pragma unroll
  for (int j = 0; j < 8; j++) x[j] = bins[(31 - tid) * 8 + 7 - j];
  int total = 0;
#pragma unroll
  for (int j = 0; j < 8; j++) total += x[j];
  int prev = scan(total, tid) - total;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    if (prev < want && prev + x[j] >= want) *dest = make_int2((31 - tid) * 8 + 7 - j, want - prev);
    prev += x[j];
  }
}
// Wide prefill. As for the six-row selector, two exact 8-bit histograms
// locate the threshold. Keep each segment's low histogram as well, so its
// counts can be derived without a fourth pass over the scores.
constexpr int Segment = 16384;
constexpr int Threads = 256;
constexpr int SegmentWords = 132;
constexpr int Q = 8;
constexpr unsigned LowMask = 65535u;
static_assert(Segment < 32768 && Segment % (Threads * Q) == 0);
static_assert(Threads == 256 && Threads / 32 == 8);

__device__ __forceinline__ int* prefill_meta(Args a, int row) {
  // Two global histograms per row come first. Then two int2 threshold
  // records per row and a record for each segment. Counts use 32 bits
  // between segments, even though the per-segment tally fits in 16 bits.
  return a.scratch + gridDim.y * 512 + row * (4 + SegmentWords * gridDim.x);
}

// The histogram needs no column order. On a complete, aligned tile,
// each lane can read two scores per instruction. Odd strides, a slice
// beginning on a halfword, or an incomplete tile use scalar reads.
// -1 sorts below every transformed score and cannot select a bin.
__device__ __forceinline__ void read_tile(Args a, int row, int begin, int n,
                                          int (&values)[Q]) {
  const uint16_t* ptr = a.data + int64_t{row} * a.stride + begin;
  int tid = threadIdx.x;
  if (begin + Threads * Q <= n && reinterpret_cast<uintptr_t>(ptr) % 4 == 0) {
#pragma unroll
    for (int j = 0; j < Q; j += 2) {
      const auto* word = ptr + j * Threads + tid * 2;
      unsigned packed = __ldg(reinterpret_cast<const unsigned*>(word));
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        unsigned u = (packed >> (16 * i)) & 65535u;
        values[j + i] = int((u & 32768u) ? 65535u - u : u | 32768u);
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < Q; j++) {
      int col = begin + j * Threads + tid;
      values[j] = col < n ? int(a.bits(row, col)) : -1;
    }
  }
}

template <bool Sparse>
__device__ __forceinline__ void high_body(Args a) {
  int row = blockIdx.y, n = a.n(row), tid = threadIdx.x;
  if (n <= K) {
    if (!blockIdx.x)
      for (int j = tid; j < K; j += Threads)
        a.output[row * K + j] = j < n ? j : -1;
    return;
  }
  __shared__ int bins[256];
  bins[tid] = 0;
  __syncthreads();
  for (int i = blockIdx.x * Threads * Q; i < n; i += gridDim.x * Threads * Q) {
    int values[Q];
    if constexpr (Sparse) read_tile(a, row, i, n, values);
#pragma unroll
    for (int j = 0; j < Q; j++) {
      int col = i + j * Threads + tid;
      int hi = Sparse ? (values[j] >> 8)
                      : (col < n ? int(a.bits(row, col) >> 8) : -1);
      // Scores often share an exponent. Update each distinct bin only
      // once per warp. All lanes, including masked ones, participate.
      unsigned peers = __match_any_sync(FULL, hi);
      if (hi >= 0 && (tid & 31) == __ffs(peers) - 1)
        atomicAdd(bins + hi, __popc(peers));
    }
  }
  __syncthreads();
  if (bins[tid]) atomicAdd(a.scratch + row * 256 + tid, bins[tid]);
}
__global__ void sparse_high(Args a) { high_body<true>(a); }

template <bool Sparse>
__device__ __forceinline__ void low_body(Args a) {
  int row = blockIdx.y, n = a.n(row), tid = threadIdx.x, seg = blockIdx.x;
  if (seg * Segment >= n || n <= K) return;
  int* meta = prefill_meta(a, row);
  __shared__ int2 best;
  __shared__ int bins[256];
  __shared__ int above;
  if (tid < 32) get_bin(a.scratch + row * 256, K, &best);
  bins[tid] = 0;
  if (!tid) above = 0;
  __syncthreads();
  int hi = best.x, greater = 0;
  if (!tid && !seg) *reinterpret_cast<int2*>(meta) = best;
  if constexpr (Sparse) {
#pragma unroll 1
    for (int i = seg * Segment; i < (seg + 1) * Segment && i < n;
         i += Threads * Q) {
      int values[Q];
      read_tile(a, row, i, n, values);
#pragma unroll
      for (int j = 0; j < Q; j++) {
        int u = values[j];
        if ((u >> 8) == hi) atomicAdd(bins + (u & 255), 1);
        greater += ((u >> 8) > hi);
      }
    }
  } else {
#pragma unroll 8
    for (int i = 0; i < Segment; i += Threads) {
      int c = seg * Segment + i + tid;
      if (c < n) {
        int u = a.bits(row, c);
        if ((u >> 8) == hi) atomicAdd(bins + (u & 255), 1);
        greater += ((u >> 8) > hi);
      }
    }
  }
  greater = sum(greater);
  if (!(tid & 31)) atomicAdd(&above, greater);
  __syncthreads();
  // 128 pairs of low-byte bins, number above the selected high byte,
  // one word of padding and a final int2 for the threshold counts.
  int* local = meta + 4 + seg * SegmentWords;
  if (!tid) local[128] = above;
  if (tid < 128) local[tid] = bins[2 * tid] | (bins[2 * tid + 1] << 16);
  if (bins[tid])
    atomicAdd(a.scratch + 256 * (gridDim.y + row) + tid, bins[tid]);
}
__global__ void sparse_low(Args a) { low_body<true>(a); }

__global__ void prefill_counts(Args a) {
  int row = blockIdx.y, n = a.n(row), tid = threadIdx.x, seg = blockIdx.x;
  if (seg * Segment >= n || n <= K) return;
  int* meta = prefill_meta(a, row);
  int* local = meta + 4 + seg * SegmentWords;
  __shared__ int2 lo;
  __shared__ int subtotal[8];
  if (tid < 32) get_bin(a.scratch + 256 * (gridDim.y + row), meta[1], &lo);
  __syncthreads();
  int count = (unsigned(local[tid >> 1]) >> (16 * (tid & 1))) & LowMask;
  int contribution = tid > lo.x ? count << 16 : tid == lo.x ? count : 0;
  contribution = sum(contribution);
  if (!(tid & 31)) subtotal[tid >> 5] = contribution;
  __syncthreads();
  if (tid < 32) {
    int packed = sum(tid < 8 ? subtotal[tid] : 0);
    if (!tid) {
      if (!seg)
        *reinterpret_cast<int2*>(meta + 2) =
            make_int2((meta[0] << 8) + lo.x, lo.y);
      *reinterpret_cast<int2*>(local + 130) =
          make_int2((packed >> 16) + local[128], packed & LowMask);
    }
  }
}

template <bool Sparse>
__device__ __forceinline__ void write_body(Args a) {
  int row = blockIdx.y, n = a.n(row), tid = threadIdx.x, seg = blockIdx.x;
  if (seg * Segment >= n || n <= K) return;
  int* meta = prefill_meta(a, row);
  int lane = tid & 31, warp = tid >> 5;
  __shared__ int warps[8];
  __shared__ int2 before;
  // At most 32 segments. The first warp adds up the earlier ones in
  // full-width counters. Every index before this segment either exceeds
  // the threshold, ties it, or is never written.
  if (tid < 32) {
    int2 t = {};
    if (tid < seg)
      t = *reinterpret_cast<int2*>(meta + 4 + tid * SegmentWords + 130);
    int g = sum(t.x), e = sum(t.y);
    if (!tid) before = make_int2(g, e);
  }
  int threshold = meta[2], ties = meta[3];
  __syncthreads();
  int above = before.x, tied = before.y;
  int* out = a.output + row * K;
  unsigned mask = (1u << lane) - 1;
#pragma unroll 1
  for (int i = seg * Segment; i < (seg + 1) * Segment && i < n;
       i += Threads * Q) {
    int base = i + warp * Q * 32;
    unsigned gt[Q], eq[Q];
    int total = 0;
#pragma unroll
    for (int j = 0; j < Q; j++) {
      int c = base + j * 32 + lane;
      int u = c < n ? int(a.bits(row, c)) : -1;
      gt[j] = __ballot_sync(FULL, u > threshold);
      eq[j] = __ballot_sync(FULL, u == threshold);
      total += (__popc(gt[j]) << 16) + __popc(eq[j]);
    }
    if (!lane) warps[warp] = total;
    __syncthreads();
    int cnt = lane < 8 ? warps[lane] : 0;
    int prefix = scan(cnt, lane);
    int earlier = __shfl_sync(FULL, prefix - cnt, warp);
    int all = __shfl_sync(FULL, prefix, 7);
    __syncthreads();
    int bg = above + (earlier >> 16), be = tied + (earlier & LowMask);
#pragma unroll
    for (int j = 0; j < Q; j++) {
      // Empty ballots contribute neither candidates nor ties. The
      // whole warp can skip their rank and output calculations.
      if (Sparse && !(gt[j] | eq[j])) continue;
      int g = bg + __popc(gt[j] & mask), e = be + __popc(eq[j] & mask);
      if ((gt[j] & (1u << lane)) || ((eq[j] & (1u << lane)) && e < ties))
        out[g + min(e, ties)] = base + j * 32 + lane;
      bg += __popc(gt[j]);
      be += __popc(eq[j]);
    }
    above += all >> 16;
    tied += all & LowMask;
  }
}
__global__ void sparse_write(Args a) { write_body<true>(a); }

// One warp owns a contiguous segment. For very wide matrices the grid
// already has enough segments to cover SM70. This eliminates both block
// barriers per iteration. The counts tell us exactly when to stop, even
// at a threshold tied across many segments.
__global__ void warp_write(Args a) {
  constexpr int Items = 16;
  static_assert(524288 / Segment <= 32 && Segment % (Items * 32) == 0);
  int row = blockIdx.y, n = a.n(row), seg = blockIdx.x, lane = threadIdx.x;
  if (seg * Segment >= n || n <= K) return;
  int* meta = prefill_meta(a, row);
  int2 count = *reinterpret_cast<int2*>(meta + 4 + seg * SegmentWords + 130);
  if (!(count.x | count.y)) return;
  int2 prev = {};
  if (lane < seg)
    prev = *reinterpret_cast<int2*>(meta + 4 + lane * SegmentWords + 130);
  int threshold = meta[2], ties = meta[3];
  int above = __shfl_sync(FULL, sum(prev.x), 0);
  int tied = __shfl_sync(FULL, sum(prev.y), 0);
  if (!count.x && tied >= ties) return;
  int finish = above + count.x + min(tied + count.y, ties);
  int* out = a.output + row * K;
  unsigned mask = (1u << lane) - 1;
  for (int start = seg * Segment; start < (seg + 1) * Segment && start < n;
       start += 32 * Items) {
    unsigned gt[Items], eq[Items], active = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
      int col = start + j * 32 + lane;
      int u = col < n ? int(a.bits(row, col)) : -1;
      gt[j] = __ballot_sync(FULL, u > threshold);
      eq[j] = __ballot_sync(FULL, u == threshold);
      active |= gt[j] | eq[j];
    }
    if (!active) continue;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
      if (!(gt[j] | eq[j])) continue;
      int g = above + __popc(gt[j] & mask), e = tied + __popc(eq[j] & mask);
      if ((gt[j] & (1u << lane)) || ((eq[j] & (1u << lane)) && e < ties))
        out[g + min(e, ties)] = start + j * 32 + lane;
      above += __popc(gt[j]);
      tied += __popc(eq[j]);
    }
    if (above + min(tied, ties) >= finish) return;
  }
}
}  // namespace
}  // namespace v41pick

#ifndef SIM
extern "C" int v41place_pick_words(int rows, int width) {
  using namespace v41pick;
  return rows * (512 + 4 + SegmentWords * ((width + Segment - 1) / Segment));
}

// out int32 [rows, 512]: the picked places of each row in ascending order, -1 behind them. A row sees the first (position + 1) / ratio keys, none if not valid.
extern "C" int v41place_pick(const void* scores, const int64_t* positions, const bool* valid, int* out, int* work, int rows, int width, int stride, int ratio,
                             cudaStream_t stream) {
  using namespace v41pick;
  if (!scores || !positions || !valid || !out || !work || rows < 1 || rows > 4096 || width < 1 || width > 524288 || stride < width || (ratio != 1 && ratio != 2) ||
      reinterpret_cast<uintptr_t>(scores) % 2)
    return cudaErrorInvalidValue;
  const Args a{static_cast<const uint16_t*>(scores), positions, valid, out, work, width, stride, ratio};
  if (const cudaError_t err = cudaMemsetAsync(work, 0, 2 * rows * 256 * sizeof(int), stream)) return err;
  const int segments = (width + Segment - 1) / Segment;
  const dim3 grid(segments, rows);
  // A block a segment and warp only pays where rows and segments are many.
  const bool warp = rows * segments >= 1408;
  sparse_high<<<dim3(warp ? 24 : 16, rows), Threads, 0, stream>>>(a);
  if (const cudaError_t err = cudaGetLastError()) return err;
  sparse_low<<<grid, Threads, 0, stream>>>(a);
  if (const cudaError_t err = cudaGetLastError()) return err;
  prefill_counts<<<grid, Threads, 0, stream>>>(a);
  if (const cudaError_t err = cudaGetLastError()) return err;
  if (warp) warp_write<<<grid, 32, 0, stream>>>(a);
  else sparse_write<<<grid, Threads, 0, stream>>>(a);
  return cudaGetLastError();
}
#endif
