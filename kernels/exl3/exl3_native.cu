// SPDX-License-Identifier: Apache-2.0
// exl3_native.so (VLLM_V41_EXL3_NATIVE): a layer's native MXFP4 experts beside its EXL3 ones.
//
// A route's expert is in one of the two sets. EXL3's kernels skip the native ones (local map -1) and
// write each card's part of the sum in FP16. Here the native kernels of the twelve-card build make the
// other routes' rows, each card a quarter of every expert, and one launch adds them to that part. The
// four cards' sum that follows is the same as before.
//
// The multiplies are linked in unchanged from the other folders here: v41astra/routing.cu, act.cu,
// tiles.cu and panels.cu of v41tiles, v41pfw2/w2.cu, v41slim/slim_experts.cu. They
// take any number of experts; a group without routes does nothing. New here: the grouping that leaves out
// the routes of EXL3 experts, and the sum.
//
// slot[e]: the place of expert e in the native set, or `count` where e is an EXL3 expert.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "astra.h"
#include "tiles.h"
#include "w2.h"

extern "C" int slim_six(int down, int unroll, const void* const* p, void* y, cudaStream_t stream);
#ifdef NATIVE_ROWS4  // exl3_native_rows4.so: a six-row round's native rows are exl3_native_slim4.cu's
extern "C" int slim_four(int down, const void* codes, const void* scales, const void* globals, const void* x, const int* ids, const int* slot, int count,
                         void* met, void* found, void* y, cudaStream_t stream);
#endif

namespace {
constexpr int E = 384, H = 5120, UP = 1152, INTER = 576, TOP = 6, SIX = 36;

// routing.cu's six-row grouping for the routes of native experts only. The others sort last, get no
// group, and every group after the last begins and ends at the number of native routes.
__global__ void plan_six(const int* __restrict__ ids, const int* __restrict__ slot, int count, int* perm, int* gid, int* off) {
  constexpr unsigned full = ~0u;
  const int t = threadIdx.x, lane = t & 31;
  __shared__ int key[SIX], sorted[SIX];
  if (t < SIX) key[t] = (slot[ids[t]] << 6) + t;
  __syncthreads();
  const int k = key[lane], h = lane < 4 ? key[32 + lane] : 0x7fffffff;
#pragma unroll
  for (int i = 0; i < SIX; i += 18) {
    const int my = i + (t >> 5), v = key[my];
    const int rank = __popc(__ballot_sync(full, k < v)) + __popc(__ballot_sync(full, h < v));
    if (!lane) sorted[rank] = v >> 6, perm[rank] = my;
  }
  __syncthreads();
  if (t >= 32) return;
  const bool in0 = sorted[t] < count, in1 = t < 4 && sorted[32 + t] < count;
  const int live = __popc(__ballot_sync(full, in0)) + __popc(__ballot_sync(full, in1));
  const bool first0 = in0 && (!t || sorted[t - 1] != sorted[t]);
  const bool first1 = in1 && sorted[31 + t] != sorted[32 + t];
  const unsigned a = __ballot_sync(full, first0), b = __ballot_sync(full, first1);
  const int groups = __popc(a) + __popc(b);
  const unsigned below = (1u << t) - 1;
  if (first0) off[__popc(a & below)] = t, gid[__popc(a & below)] = sorted[t];
  if (first1) off[__popc(a) + __popc(b & below)] = 32 + t, gid[__popc(a) + __popc(b & below)] = sorted[32 + t];
  if (t >= groups) off[t] = live, gid[t] = 0;
  if (t < 4 && 32 + t >= groups) off[32 + t] = live, gid[32 + t] = 0;
  if (!t) off[SIX] = live;
}

// After routing.cu's grouping of any number of rows: the routes of EXL3 experts lie in the last group,
// `count`. Close it, and with it every place behind it.
__global__ void close_absent(const int* __restrict__ gid, int* __restrict__ off, int count, int routes) {
  __shared__ int live;
  const int t = threadIdx.x;
  if (!t) live = routes;
  __syncthreads();
  if (t < min(routes, E) && gid[t] == count && off[t] < routes) atomicMin(&live, off[t]);
  __syncthreads();
  for (int i = t; i <= routes; i += blockDim.x) off[i] = min(off[i], live);
}

// One row: the native routes' rows in slot order in FP32, then EXL3's part if there is one, rounded once.
template <bool Part>
__global__ void __launch_bounds__(160)
    add_routes(const uint4* __restrict__ y, const float* __restrict__ w, const int* __restrict__ ids, const int* __restrict__ slot,
               int count, uint4* out) {
  const int row = blockIdx.y, col = blockIdx.x * 160 + threadIdx.x;
  float sum[8] = {};
  auto word = [](const uint4& v, int i) { return reinterpret_cast<const half*>(&v)[i]; };
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    const int route = row * TOP + j;
    if (slot[ids[route]] >= count) continue;
    const uint4 v = y[route * (H / 8) + col];
    const float weight = w[route];
#pragma unroll
    for (int i = 0; i < 8; i++) sum[i] = __fmaf_rn(weight, __half2float(word(v, i)), sum[i]);
  }
  uint4 result = Part ? out[row * (H / 8) + col] : uint4{};
#pragma unroll
  for (int i = 0; i < 8; i++) {
    if (Part) sum[i] = __fadd_rn(sum[i], __half2float(word(result, i)));
    reinterpret_cast<half*>(&result)[i] = __float2half_rn(sum[i]);
  }
  out[row * (H / 8) + col] = result;
}

constexpr size_t aligned(size_t bytes) { return (bytes + 255) / 256 * 256; }

// The buffers of `rows` rows. The first multiply's result and the second's share `wide`: the activation in
// `side` lies between them.
struct Places {
  int *perm, *gid, *off, *totals;
  half *up, *inter, *down;
};
#ifdef NATIVE_ROWS4
constexpr size_t kMeeting = aligned(4 * SIX * (INTER / 2));  // at the end of `side`: where gate and up meet; 0x7F in every byte between launches
#else
constexpr size_t kMeeting = 0;
#endif
size_t side_bytes(int rows) {
  const size_t n = size_t(rows) * TOP;
  return 2 * aligned(4 * n) + aligned(4 * (n + 1)) + aligned(4 * 24 * E) + aligned(2 * n * INTER) + kMeeting;
}
size_t wide_bytes(int rows) { return aligned(size_t(2) * rows * TOP * H); }
Places places(void* side, void* wide, int rows) {
  const size_t n = size_t(rows) * TOP;
  auto* at = static_cast<char*>(side);
  Places p{};
  p.perm = reinterpret_cast<int*>(at), at += aligned(4 * n);
  p.gid = reinterpret_cast<int*>(at), at += aligned(4 * n);
  p.off = reinterpret_cast<int*>(at), at += aligned(4 * (n + 1));
  p.totals = reinterpret_cast<int*>(at), at += aligned(4 * 24 * E);
  p.inter = reinterpret_cast<half*>(at);
  p.up = p.down = static_cast<half*>(wide);
  return p;
}
}  // namespace

// A layer's native set. The codes and scales lie in the card's fragment order (pack_ahead.permute).
struct NativeSet {
  const void* codes[2];      // [count, 1152, 2560] gate over up; [count, 5120, 288] down
  const uint8_t* scales[2];  // [count, 1152, 160]; [count, 5120, 18]
  const float* globals[2];   // [count] each
  const int* slot;           // [384]
  int count;
};

extern "C" {
size_t exl3_native_side(int rows) { return side_bytes(rows); }
size_t exl3_native_wide(int rows) { return wide_bytes(rows); }

// The native routes' rows, into `wide`. Rows of EXL3 routes are left as they were.
int exl3_native_rows(cudaStream_t stream, const NativeSet* set, const void* x, const int* ids, void* side, void* wide, int rows) {
  if (rows < 1 || rows > 4096 || set->count < 1 || set->count > E) return -1;
  const Places p = places(side, wide, rows);
  const int routes = rows * TOP;
#ifdef NATIVE_ROWS4
  if (rows == 6) {
    void* met = static_cast<char*>(side) + side_bytes(rows) - kMeeting;  // and what a route's block found, 36 x 16 bytes, where the plan's three lists stand
    static_assert(3 * aligned(4 * SIX) >= 16 * SIX);
    if (int rc = slim_four(0, set->codes[0], set->scales[0], set->globals[0], x, ids, set->slot, set->count, met, side, p.inter, stream)) return rc;
    return slim_four(1, set->codes[1], set->scales[1], set->globals[1], p.inter, ids, set->slot, set->count, met, side, p.down, stream);
  }
#endif
  if (rows == 6) {
    plan_six<<<1, 576, 0, stream>>>(ids, set->slot, set->count, p.perm, p.gid, p.off);
  } else {
    if (int rc = astra1217::prefill(ids, set->slot, p.perm, p.gid, p.off, p.totals, routes, stream)) return rc;
    if (set->count < E) close_absent<<<1, 1024, 0, stream>>>(p.gid, p.off, set->count, routes);
  }
  if (int rc = cudaGetLastError()) return rc;
  for (int down = 0; down < 2; down++) {
    const void* in = down ? p.inter : x;
    half* out = down ? p.down : p.up;
    if (rows == 6) {
      // Steps in a loop body: v41slimx_bind.UNROLL, the best pair in whole layers.
      const void* at[7] = {set->codes[down], set->scales[down], set->globals[down], in, p.perm, p.gid, p.off};
      if (int rc = slim_six(down, down ? 1 : 4, at, out, stream)) return rc;
    } else {
      auto* launch = rows < 192 ? launch_experts : launch_w13_k64;
      if (down && rows >= 192)
        launch_w2(set->codes[1], set->scales[1], set->globals[1], in, out, p.perm, p.gid, p.off, rows, stream);
      else
        launch(down, set->codes[down], set->scales[down], set->globals[down], in, out, p.perm, p.gid, p.off, rows, stream);
    }
    if (!down) launch_swiglu(p.up, p.inter, routes, stream);
    if (int rc = cudaGetLastError()) return rc;
  }
  return 0;
}

// out[row] = half(sum over native routes of weight * row + part * out[row]).
int exl3_native_add(cudaStream_t stream, const NativeSet* set, const int* ids, const float* weights, const void* wide, void* out,
                    int rows, int part) {
  if (rows < 1 || rows > 4096 || set->count < 1 || set->count > E || (!part && set->count != E)) return -1;
  const auto* y = static_cast<const uint4*>(wide);
  auto* o = static_cast<uint4*>(out);
  if (part)
    add_routes<true><<<dim3(4, rows), 160, 0, stream>>>(y, weights, ids, set->slot, set->count, o);
  else
    add_routes<false><<<dim3(4, rows), 160, 0, stream>>>(y, weights, ids, set->slot, set->count, o);
  return cudaGetLastError();
}
}
