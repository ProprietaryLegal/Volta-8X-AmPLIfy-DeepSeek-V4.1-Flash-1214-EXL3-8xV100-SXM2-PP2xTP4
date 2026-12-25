// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>

#include <cstdint>

#include "astra.h"

namespace astra1217 {
namespace {
// Six rows, at most ceil(524289/1024) = 513 segments in each.
// Per row allow four threshold words and two counts per segment,
// padded to 1040 words. Both histograms follow all six sets of counts.

constexpr int K = 512, STEP = 1040, BINS = 6 * STEP;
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
  __device__ __forceinline__ int* meta(int r) const {
    return scratch + r * STEP;
  }
  __device__ __forceinline__ unsigned bits(int r, int col) const {
    unsigned u = __ldg(data + r * stride + col);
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
template <bool Wide = false>
__device__ __forceinline__ void get_bin(const int* bins, int want, int2* dest) {
  int tid = threadIdx.x;
  // Find the descending inclusive threshold. Return the number of
  // equal elements still required after taking all larger elements.
  int x[8];
  if constexpr (Wide) {
    const int4* v = reinterpret_cast<const int4*>(bins) + (31 - tid) * 2;
    int4 hi = v[1], lo = v[0];
    x[0] = hi.w;
    x[1] = hi.z;
    x[2] = hi.y;
    x[3] = hi.x;
    x[4] = lo.w;
    x[5] = lo.z;
    x[6] = lo.y;
    x[7] = lo.x;
  } else {
#pragma unroll
    for (int j = 0; j < 8; j++) x[j] = bins[(31 - tid) * 8 + 7 - j];
  }
  int total = 0;
#pragma unroll
  for (int j = 0; j < 8; j++) total += x[j];
  int prev = scan(total, tid) - total;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    if (prev < want && prev + x[j] >= want) {
      int bin = (31 - tid) * 8 + 7 - j;
      *dest = make_int2(bin, want - prev);
    }
    prev += x[j];
  }
}
// The low pass selects the high byte from the first histogram in
// each participating block. Only block zero publishes the result.
template <bool High, int NT, int Q, bool Wide = false>
__global__ void hist(Args a, int* bins) {
  int r = blockIdx.y, n = a.n(r), tid = threadIdx.x;
  int start = blockIdx.x * NT * Q;
  if (n <= K) {
    if (High && !blockIdx.x)
      for (int i = tid; i < K; i += NT) a.output[r * K + i] = i < n ? i : -1;
    return;
  }
  if (start >= n) return;
  __shared__ int2 best;
  if (!High && tid < 32) get_bin<Wide>(bins + r * 256, K, &best);
  if (!High) bins += 256 * gridDim.y;
  __shared__ int h[256];
  for (int i = tid; i < 256; i += NT) h[i] = 0;
  __syncthreads();
  int hi = High ? 0 : best.x;
  if (!High && tid == 0 && blockIdx.x == 0)
    *reinterpret_cast<int2*>(a.meta(r)) = best;
  for (int g = start; g < n; g += gridDim.x * NT * Q) {
#pragma unroll
    for (int j = 0; j < Q; j++) {
      int c = g + j * NT + tid;
      if (c < n) {
        unsigned u = a.bits(r, c);
        if (High || int(u >> 8) == hi)
          atomicAdd(h + (High ? u >> 8 : u & 255), 1);
      }
    }
  }
  __syncthreads();
  for (int i = tid; i < 256; i += NT)
    if (h[i]) atomicAdd(bins + r * 256 + i, h[i]);
}
// Count greater-than and equal-to separately, then repeat with the
// counts of earlier segments. The stable output offset is the number
// strictly above plus the number tied, capped at the tie budget.
// No CTA waits for another CTA. Counts from one 1024-column segment
// fit independently in each half of an int.
template <bool Write, int NT, int Q, bool Wide>
__device__ __forceinline__ void compact_body(Args a) {
  constexpr int W = NT / 32;
  int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  int r = blockIdx.y, n = a.n(r), seg = blockIdx.x;
  if (n <= K || seg * (NT * Q) >= n) return;
  int* meta = a.meta(r);
  int2* cnt = reinterpret_cast<int2*>(meta + 4);
  __shared__ int2 lo;
  if (!Write) {
    if (tid < 32)
      get_bin<Wide>(a.scratch + BINS + 256 * (gridDim.y + r), meta[1], &lo);
    __syncthreads();
  }
  int threshold = Write ? meta[2] : meta[0] * 256 + lo.x;
  int want = Write ? meta[3] : lo.y;
  if (!Write && tid == 0 && !seg)
    *reinterpret_cast<int2*>(meta + 2) = make_int2(threshold, want);
  for (; seg * (NT * Q) < n; seg += gridDim.x) {
    int base = (seg * W + warp) * 32 * Q;
    __shared__ int warps[W];
    __shared__ int2 before;
    unsigned gt[Q], eq[Q];
    int packed = 0;
#pragma unroll
    for (int j = 0; j < Q; j++) {
      int c = base + j * 32 + lane;
      int u = c < n ? int(a.bits(r, c)) : -1;
      if constexpr (!Write && Wide && Q == 8) {
        packed += ((u > threshold) << 16) + (u == threshold);
      } else {
        gt[j] = __ballot_sync(FULL, u > threshold);
        eq[j] = __ballot_sync(FULL, u == threshold);
        packed += (__popc(gt[j]) << 16) + __popc(eq[j]);
      }
    }
    if constexpr (!Write && Wide && Q == 8) packed = sum(packed);
    if (lane == 0) warps[warp] = packed;
    if (Write && warp == 0) {
      int g = 0, e = 0;
      for (int j = lane; j < seg; j += 32) {
        int2 t = cnt[j];
        g += t.x;
        e += t.y;
      }
      g = sum(g);
      e = sum(e);
      if (!lane) before = make_int2(g, e);
    }
    __syncthreads();
    if (!Write) {
      if (warp == 0) {
        int z = sum(lane < W ? warps[lane] : 0);
        if (!lane) cnt[seg] = make_int2(z >> 16, z & 65535);
      }
      if (seg + gridDim.x >= (n + NT * Q - 1) / (NT * Q)) return;
      __syncthreads();
      continue;
    }
    int earlier = sum(lane < warp ? warps[lane] : 0);
    earlier = __shfl_sync(FULL, earlier, 0);
    int bg = before.x + (earlier >> 16), be = before.y + (earlier & 65535);
    unsigned mask = (1u << lane) - 1;
#pragma unroll
    for (int j = 0; j < Q; j++) {
      int g = bg + __popc(gt[j] & mask), e = be + __popc(eq[j] & mask);
      if ((gt[j] & (1u << lane)) || ((eq[j] & (1u << lane)) && e < want))
        a.output[r * K + g + min(e, want)] = base + j * 32 + lane;
      bg += __popc(gt[j]);
      be += __popc(eq[j]);
    }

    if (seg + gridDim.x >= (n + NT * Q - 1) / (NT * Q)) return;
    __syncthreads();
  }
}
template <bool Write, int NT, int Q>
__global__ void compact(Args a) {
  compact_body<Write, NT, Q, false>(a);
}

// The count and write passes decide from the same device-resident length.
// Below 32K, a shorter tile exposes more parallelism. Above it, eight
// elements per thread halve the number of counts read by the write pass.
// No row needs more than the existing 513 pairs of counters.
template <bool Write>
__global__ void compact_wide(Args a) {
  int r = blockIdx.y, n = a.n(r);
  if (n <= 32768)
    compact_body<Write, 256, 4, true>(a);
  else
    compact_body<Write, 256, 8, true>(a);
}

template <int NT, int Q>
cudaError_t launch(Args a, cudaStream_t stream) {
  constexpr int m = 6;
  int* bins = a.scratch + BINS;
  cudaError_t err = cudaMemsetAsync(bins, 0, 2 * m * 256 * sizeof(int), stream);
  if (err != cudaSuccess) return err;
  int nseg = (a.width + NT * Q - 1) / (NT * Q);
  dim3 grid(min(64, nseg), m);
  hist<true, NT, Q><<<grid, NT, 0, stream>>>(a, bins);
  hist<false, NT, Q><<<grid, NT, 0, stream>>>(a, bins);
  compact<false, NT, Q><<<grid, NT, 0, stream>>>(a);
  compact<true, NT, Q><<<grid, NT, 0, stream>>>(a);
  return cudaGetLastError();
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
  const uint16_t* ptr = a.data + row * a.stride + begin;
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
__global__ void prefill_high(Args a) { high_body<false>(a); }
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
__global__ void prefill_low(Args a) { low_body<false>(a); }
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
  // At most 16 segments. The first warp adds up the earlier ones in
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
__global__ void prefill_write(Args a) { write_body<false>(a); }
__global__ void sparse_write(Args a) { write_body<true>(a); }

// One warp owns a contiguous segment. For very wide matrices the grid
// already has enough segments to cover SM70. This eliminates both block
// barriers per iteration. The counts tell us exactly when to stop, even
// at a threshold tied across many segments.
__global__ void warp_write(Args a) {
  constexpr int Items = 16;
  static_assert(262144 / Segment <= 32 && Segment % (Items * 32) == 0);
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

int index_prefill_words(int rows, int width) {
  int segments = (width + Segment - 1) / Segment;
  return rows * (512 + 4 + SegmentWords * segments);
}
template <bool Sparse, bool Warp = false>
cudaError_t launch_prefill(const void* raw, const int64_t* pos,
                           const bool* valid, int* out, int* work, int rows,
                           int width, int ratio, cudaStream_t stream) {
  Args a{static_cast<const uint16_t*>(raw),
         pos,
         valid,
         out,
         work,
         width,
         width,
         ratio};
  cudaError_t err =
      cudaMemsetAsync(work, 0, 2 * rows * 256 * sizeof(int), stream);
  if (err != cudaSuccess) return err;
  dim3 grid((width + Segment - 1) / Segment, rows);
  if constexpr (Sparse)
    sparse_high<<<dim3(Warp ? 24 : 16, rows), Threads, 0, stream>>>(a);
  else
    prefill_high<<<dim3(16, rows), Threads, 0, stream>>>(a);
  if ((err = cudaGetLastError()) != cudaSuccess) return err;
  if constexpr (Sparse)
    sparse_low<<<grid, Threads, 0, stream>>>(a);
  else
    prefill_low<<<grid, Threads, 0, stream>>>(a);
  if ((err = cudaGetLastError()) != cudaSuccess) return err;
  prefill_counts<<<grid, Threads, 0, stream>>>(a);
  if ((err = cudaGetLastError()) != cudaSuccess) return err;
  if constexpr (Warp)
    warp_write<<<grid, 32, 0, stream>>>(a);
  else if constexpr (Sparse)
    sparse_write<<<grid, Threads, 0, stream>>>(a);
  else
    prefill_write<<<grid, Threads, 0, stream>>>(a);
  return cudaGetLastError();
}
cudaError_t index_prefill(const void* raw, const int64_t* pos,
                          const bool* valid, int* out, int* work, int rows,
                          int width, int ratio, cudaStream_t stream) {
  return launch_prefill<false>(raw, pos, valid, out, work, rows, width, ratio,
                               stream);
}
cudaError_t index_sparse(const void* raw, const int64_t* pos, const bool* valid,
                         int* out, int* work, int rows, int width, int ratio,
                         cudaStream_t stream) {
  return launch_prefill<true>(raw, pos, valid, out, work, rows, width, ratio,
                              stream);
}

cudaError_t index_warp(const void* raw, const int64_t* pos, const bool* valid,
                         int* out, int* work, int rows, int width, int ratio,
                         cudaStream_t stream) {
  return launch_prefill<true, true>(raw, pos, valid, out, work, rows, width, ratio,
                              stream);
}

cudaError_t index_select(const void* raw, const int64_t* pos, const bool* valid,
                         int* out, int* work, int width, int stride, int ratio,
                         cudaStream_t stream, bool wide) {
  Args args{static_cast<const uint16_t*>(raw),
            pos,
            valid,
            out,
            work,
            width,
            stride,
            ratio};
  if (!wide) return launch<256, 4>(args, stream);
  int* bins = args.scratch + BINS;
  cudaError_t err = cudaMemsetAsync(bins, 0, 2 * 6 * 256 * sizeof(int), stream);
  if (err != cudaSuccess) return err;
  dim3 grid(min(56, (width + 2047) / 2048), 6);
  dim3 hgrid(min(56, (width + 1023) / 1024), 6);
  hist<true, 256, 4, true><<<hgrid, 256, 0, stream>>>(args, bins);
  if ((err = cudaGetLastError()) != cudaSuccess) return err;
  hist<false, 256, 4, true><<<hgrid, 256, 0, stream>>>(args, bins);
  if ((err = cudaGetLastError()) != cudaSuccess) return err;
  compact_wide<false><<<grid, 256, 0, stream>>>(args);
  if ((err = cudaGetLastError()) != cudaSuccess) return err;
  compact_wide<true><<<grid, 256, 0, stream>>>(args);
  return cudaGetLastError();
}
}  // namespace astra1217
