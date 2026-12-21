// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from Rivet Philbot, philbert440/deepseek-v4.1-v100
// ds41-1214-opt 62af69d4247c154f0e2e970c861717e04a28bbd6,
// csrc/sm70_turbomind/ops/exl3_moe_sm70.cu (1Cat #1102 / #1243).
// Adapted from exl3_8r.cu for 1-6 decode rows. Fused route planning,
// packed input pairs, four-state windows and fixed split-K projections.
// These kernels only consume Avifenesh 1214 mul1 strip-major banks.
// See LICENSE (Apache-2.0) and CREDITS.md of this repository.
// Each SM70 mma884 consumes 4 independent 8x8x4 tiles. "sm80" describes
// the publisher's 16x16 trellis permutation, not the instructions issued.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
constexpr int H = 5120, I = 2304, E = 96, TOP = 6, PITCH = H + I;
constexpr int kWarps = 4, kGlueWarps = 4;
constexpr int kTileCols = kWarps * 32;
static_assert(H % kTileCols == 0 && I % kTileCols == 0);
static_assert(E == 96 && kGlueWarps * 32 >= E);
// Trellis tensors reach these ops in strip-major order: [.., n/32, k/16, 2
// tiles, 16K words] (exl3.exl3_strip_major_), so a warp streams its 32-column
// strip sequentially along k.

__device__ __forceinline__ void mma884(float (&d)[8], const uint32_t (&a)[2],
                                       const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
}

// exllamav3's mul1 codebook (exllamav3_ext/quant/codebook.cuh,
// decode_mul1_product_2): byte sum of state * 0x83DCD12D on top of 0x6400
// (1024.0), then one fp16 fma with 1/147.7 and -10.39.
__device__ __forceinline__ half2 mul1_2(uint32_t s0, uint32_t s1) {
  uint32_t x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
  uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
  uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
  half2 h = __halves2half2(__ushort_as_half(static_cast<uint16_t>(sum0)),
                           __ushort_as_half(static_cast<uint16_t>(sum1)));
  return __hfma2(h, __half2half2(__ushort_as_half(0x1eee)),
                 __half2half2(__ushort_as_half(0xc931)));
}

// 128-point Walsh-Hadamard (Sylvester order) in registers: one warp per
// 128-chunk, lane l holds elements 4l .. 4l+3.
__device__ __forceinline__ void fwht128(float (&v)[4]) {
  int lane = threadIdx.x & 31;
  float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
  v[0] = a + c;
  v[1] = b + d;
  v[2] = a - c;
  v[3] = b - d;
#pragma unroll
  for (int dl = 1; dl < 32; dl <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float o = __shfl_xor_sync(0xffffffffu, v[i], dl);
      v[i] = (lane & dl) ? o - v[i] : v[i] + o;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;  // 1 / sqrt(128)
}

__device__ __forceinline__ void load4h(const half* p, float (&v)[4]) {
  uint2 r = *reinterpret_cast<const uint2*>(p);
  float2 f0 = __half22float2(*reinterpret_cast<half2*>(&r.x));
  float2 f1 = __half22float2(*reinterpret_cast<half2*>(&r.y));
  v[0] = f0.x;
  v[1] = f0.y;
  v[2] = f1.x;
  v[3] = f1.y;
}

__device__ __forceinline__ void store4h(half* p, const float (&v)[4]) {
  half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
  uint2 r;
  r.x = *reinterpret_cast<uint32_t*>(&h0);
  r.y = *reinterpret_cast<uint32_t*>(&h1);
  *reinterpret_cast<uint2*>(p) = r;
}

// Store half pairs 0,4,1,5,2,6,3,7 within each 16-value group.
// Each pair of registers is now an MMA A fragment after a vector read.
__device__ __forceinline__ void store_mma(half* p, const float (&v)[4]) {
  half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
  uint2 r;
  r.x = *reinterpret_cast<uint32_t*>(&h0);
  r.y = *reinterpret_cast<uint32_t*>(&h1);
  const int lane = threadIdx.x & 3;
  half* group = p - 4 * lane;
  uint32_t* dest = reinterpret_cast<uint32_t*>(group);
  dest[(lane & 1) * 4 + (lane >> 1)] = r.x;
  dest[(lane & 1) * 4 + (lane >> 1) + 2] = r.y;
}

// Element offset of this lane's 4 values; each warp owns one 128-chunk. Widths
// are multiples of 128, so `offset >= width` is warp-uniform and a warp past
// the end exits whole (no shuffle with missing lanes).
__device__ __forceinline__ int glue_offset() {
  return (blockIdx.x * kGlueWarps + (threadIdx.x >> 5)) * 128 +
         (threadIdx.x & 31) * 4;
}

__host__ __device__ constexpr int glue_blocks(int width) {
  return (width / 128 + kGlueWarps - 1) / kGlueWarps;
}

__global__ void exl3_mid_kernel(
    const float* __restrict__ yg, const float* __restrict__ yu,
    const int* __restrict__ eid, const half* __restrict__ svh_g,
    const half* __restrict__ svh_u, const half* __restrict__ suh_d,
    half* __restrict__ out, int n, float limit, int split_rows) {
  int s = blockIdx.y;
  if (eid[s] < 0) return;
  int o = glue_offset();
  if (o >= n) return;
  int64_t e = static_cast<int64_t>(eid[s]) * PITCH + o;
  float g[4] = {0.f, 0.f, 0.f, 0.f}, u[4] = {0.f, 0.f, 0.f, 0.f}, sg[4], su[4],
        sd[4];
#pragma unroll
  for (int z = 0; z < 4; ++z) {  // split-K partials, fixed order
    const int64_t r = (static_cast<int64_t>(z) * split_rows + s) * n + o;
    float4 a = *reinterpret_cast<const float4*>(yg + r);
    float4 b = *reinterpret_cast<const float4*>(yu + r);
    g[0] += a.x;
    g[1] += a.y;
    g[2] += a.z;
    g[3] += a.w;
    u[0] += b.x;
    u[1] += b.y;
    u[2] += b.z;
    u[3] += b.w;
  }
  fwht128(g);
  fwht128(u);
  load4h(svh_g + e, sg);
  load4h(svh_u + e, su);
  load4h(suh_d + e, sd);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float gg = g[i] * sg[i], uu = u[i] * su[i];
    if (limit >
        0.f) {  // clamped SwiGLU (DeepSeek-V4.1: gate <= limit, |up| <= limit)
      gg = fminf(gg, limit);
      uu = fminf(fmaxf(uu, -limit), limit);
    }
    g[i] = gg / (1.f + __expf(-gg)) * uu * sd[i];
  }
  fwht128(g);
  store_mma(out + static_cast<int64_t>(s) * n + o, g);
}
// Width B, four successive states. Their union is 16+3B <= 31 bits.
// Index in the group of 32 positions, in the publisher's MSB-first order.
// w[0] is the previous word on the 16x16 ring, w[1..B] the group's B words.
template <int B, int U>
__device__ __forceinline__ uint32_t window(const uint32_t (&w)[B + 1],
                                           int high) {
  constexpr int e0 = (8 * U + 4) * B;
  constexpr int e1 = (8 * U + 8) * B;
  constexpr int i = (e0 - 1) / 32, j = (e1 - 1) / 32;
  // Only a window straddling different source words for the two K halves
  // needs a select. Shift the immediate endpoints before that select.
  if constexpr (i != j) {
    const uint32_t first = __funnelshift_lc(w[i + 1], w[i], e0 - 32 * i);
    const uint32_t second = __funnelshift_lc(w[j + 1], w[j], e1 - 32 * j);
    return high ? second : first;
  }
  const unsigned a = high ? w[j] : w[i];
  const unsigned b = high ? w[j + 1] : w[i + 1];
  // The clamped shift preserves an end exactly at bit 32.
  const int shift = high ? e1 - 32 * j : e0 - 32 * i;
  return __funnelshift_lc(b, a, shift);
}

template <int B, int U>
__device__ __forceinline__ void step(const uint32_t (&w)[B + 1], int high,
                                     uint32_t lo, uint32_t hi, float (&d)[8]) {
  const uint32_t v = window<B, U>(w, high);
  uint32_t a[2] = {lo, hi};
  uint32_t b[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t s0 = (v >> ((3 - 2 * i) * B)) & 0xffffu;
    // For four-bit records the second state is the middle two bytes.
    const uint32_t s1 = B == 4 && i == 0
                            ? __byte_perm(v, 0, 0x4421)
                            : (v >> ((2 - 2 * i) * B)) & 0xffffu;
    const half2 val = mul1_2(s0, s1);
    b[i] = *reinterpret_cast<const uint32_t*>(&val);
  }
  mma884(d, a, b);
}

// Two neighboring 16-column tiles occupy exactly 16*B words. Both
// projections use this same ring layout. Widths 2 and 4 allow vector loads.
template <int B>
__device__ __forceinline__ void fetch(const uint32_t* tr, const half* xr, int p,
                                      int prev, int base, uint32_t (&w)[B + 1],
                                      uint4& lo, uint4& hi) {
  const uint32_t* tile = tr + p * 16 * B;
  // Lanes 0..3 and 16..19 cover eight consecutive groups. The same
  // mapping holds independently for the other K half and N tile. Take
  // the previous word from the lane to our left, wrapping at each tile.
  if constexpr (B == 5) w[0] = __ldg(tile + prev);
  if constexpr (B == 2) {
    uint2 v = __ldg(reinterpret_cast<const uint2*>(tile + base));
    w[1] = v.x;
    w[2] = v.y;
  } else if constexpr (B == 4) {
    uint4 v = __ldg(reinterpret_cast<const uint4*>(tile + base));
    w[1] = v.x;
    w[2] = v.y;
    w[3] = v.z;
    w[4] = v.w;
  } else {
#pragma unroll
    for (int j = 0; j < B; ++j) w[j + 1] = __ldg(tile + base + j);
  }
  const uint4* a = reinterpret_cast<const uint4*>(xr + p * 16);
  lo = __ldg(a);
  hi = __ldg(a + 1);
}

// One warp produces 32 columns for the expert's rows. Each of four
// contiguous K splits retains the original tile and MMA ordering.
template <int B, int K, int Unroll>
__device__ __forceinline__ void product(const uint32_t* __restrict__ trellis,
                                        const half* __restrict__ x, int strip,
                                        int split, float (&d)[8]) {
  static_assert((K / 64) % Unroll == 0);
  const int lane = threadIdx.x & 31;
  const int t = (lane >> 3) & 1;
  const int high = (lane >> 2) & 1;
  const int row = (lane >> 4) * 4 + (lane & 3);
  const int base = t * 8 * B + row * B;
  const int prev = t * 8 * B + (((row + 7) & 7) + 1) * B - 1;
  constexpr int span = K / 64;
  const uint32_t* tr = trellis + (strip * 4 + split) * span * 16 * B;
  const half* xr = x + split * span * 16;
  uint32_t w[Unroll][B + 1];
  uint4 lo[Unroll], hi[Unroll];
#pragma unroll
  for (int p = 0; p < Unroll; ++p) {
    fetch<B>(tr, xr, p, prev, base, w[p], lo[p], hi[p]);
  }
#pragma unroll 1
  for (int it = 0; it < span; it += Unroll) {
#pragma unroll
    for (int p = 0; p < Unroll; ++p) {
      if constexpr (B != 5) {
        const int before = ((row + 7) & 7);
        const int source = (lane & 12) | ((before & 4) << 2) | (before & 3);
        w[p][0] = __shfl_sync(0xffffffffu, w[p][B], source);
      }
      step<B, 0>(w[p], high, lo[p].x, lo[p].y, d);
      step<B, 1>(w[p], high, lo[p].z, lo[p].w, d);
      step<B, 2>(w[p], high, hi[p].x, hi[p].y, d);
      step<B, 3>(w[p], high, hi[p].z, hi[p].w, d);
      if (it + Unroll < span) {
        fetch<B>(tr, xr, it + p + Unroll, prev, base, w[p], lo[p], hi[p]);
      }
    }
  }
}

template <int K, int N>
__global__ void __launch_bounds__(kWarps * 32)
    project(const uint32_t* __restrict__ trellis,
            const int64_t* __restrict__ offs, const int* __restrict__ kbits,
            const int4* __restrict__ tiles, const half* __restrict__ x,
            float* __restrict__ y, int slots, const half* __restrict__ x2,
            float* __restrict__ y2, const int* __restrict__ route) {
  int tile = blockIdx.z;
  if constexpr (K == H) {
    if (tile & 1) {
      offs += E;
      x = x2;
      y = y2;
    }
  }
  if constexpr (K == H) tile >>= 1;
  // desc = (expert, first compact row, row count, unused).
  const int4 desc = tiles[tile];
  const int e = desc.x, first = desc.y, rows = desc.z;
  if (e < 0) return;
  const int strip = blockIdx.x * kWarps + (threadIdx.x >> 5);
  const int z = blockIdx.y;
  const uint32_t* tr = trellis + offs[e];
  const int row = ((threadIdx.x >> 4) & 1) * 4 + (threadIdx.x & 3);
  // Unused rows reread a valid input and never store a result.
  const int r = first + min(rows - 1, row);
  const half* xt = x + (K == H ? route[r] : r) * K;
  float d[8] = {};
  switch (kbits[e]) {
    default:
      asm volatile("trap;");
      return;
    case 2:
      product<2, K, 4>(tr, xt, strip, z, d);
      break;
    case 3:
      product<3, K, 4>(tr, xt, strip, z, d);
      break;
    case 4:
      product<4, K, 4>(tr, xt, strip, z, d);
      break;
    case 5:
      product<5, K, 4>(tr, xt, strip, z, d);
      break;
  }
  const int lane = threadIdx.x & 31;
  float* yt = y + (z * slots + first) * N + strip * 32 + ((lane >> 2) & 3) * 8 +
              (lane & 2);
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    const int r = (lane & 1) + (i & 2) + (lane >= 16 ? 4 : 0);
    if (r < rows)
      *reinterpret_cast<float2*>(yt + r * N + (i & 4)) =
          make_float2(d[i], d[i + 1]);
  }
}
// Compact the rank-local routes. Rows of an expert have independent sums.
// The inverse permutation restores *original* top-6 order in the tail.
// Each nonempty expert consumes at most one partial tile plus floor(c/MT).
// At most 36 routes. One warp scans the (slot count, tile count) pairs
// for all 96 local experts. Neither component can carry into its neighbor.
template <int MT>
__device__ __forceinline__ void group(const int* ids, const int* local,
                                      int slots, int* route, int* inverse,
                                      int* expert, int4* tiles) {
  __shared__ int count[E], offset[E];
  int tid = threadIdx.x;
  if (tid < E) count[tid] = 0;
  int e = -1, pos = 0;
  if (tid < slots) {
    int id = ids[tid];
    if (static_cast<unsigned>(id) >= 384) asm volatile("trap;");
    e = local[id];
    tiles[tid] = make_int4(-1, 0, 0, 0);
    expert[tid] = -1;
  }
  __syncthreads();
  if (e >= 0) pos = atomicAdd(count + e, 1);
  __syncthreads();
  if (tid < 32) {
    int cnt[3], delta[3];
    int prefix = 0;
#pragma unroll
    for (int j = 0; j < 3; j++) {
      cnt[j] = count[3 * tid + j];
      delta[j] = cnt[j] + (((cnt[j] + MT - 1) / MT) << 8);
      prefix += delta[j];
    }
    int total = prefix;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      int other = __shfl_up_sync(0xffffffffu, prefix, d);
      if (tid >= d) prefix += other;
    }
    prefix -= total;
#pragma unroll
    for (int j = 0; j < 3; j++) {
      int start = prefix & 255, tile = prefix >> 8;
      offset[3 * tid + j] = start;
      for (int i = 0; i < cnt[j]; i += MT)
        tiles[tile++] =
            make_int4(3 * tid + j, start + i, min(cnt[j] - i, MT), 0);
      prefix += delta[j];
    }
  }
  __syncthreads();
  if (tid < slots) {
    int r = e < 0 ? -1 : offset[e] + pos;
    inverse[tid] = r;
    if (e >= 0) {
      route[r] = tid;
      expert[r] = e;
    }
  }
}

__global__ void exl3_pre_rows_kernel(const half* __restrict__ x,
                                     const int* __restrict__ ids,
                                     const int* __restrict__ local,
                                     const half* __restrict__ suh,
                                     half* __restrict__ out, int k, int topk,
                                     int R, const half* __restrict__ suh2,
                                     half* __restrict__ out2, int* route,
                                     int* inv, int* exp, int4* tiles) {
  // Only the planner writes metadata. Other blocks work independently
  // in the original slot order. The next launch gathers those slots.
  if (blockIdx.y == 0) {
    if (blockIdx.x == 0) group<8>(ids, local, R, route, inv, exp, tiles);
    return;
  }
  int r = blockIdx.y - 1;
  if (r >= R) {
    r -= R;
    suh = suh2;
    out = out2;
  }
  int id = ids[r];
  if (static_cast<unsigned>(id) >= 384) asm volatile("trap;");
  const int e = local[id];
  if (e < 0) return;
  int o = glue_offset();
  if (o >= k) return;
  float v[4], g[4];
  load4h(x + static_cast<int64_t>(r / topk) * k + o, v);
  load4h(suh + static_cast<int64_t>(e) * PITCH + o, g);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= g[i];
  fwht128(v);
  store_mma(out + static_cast<int64_t>(r) * k + o, v);
}

template <int Split>
__global__ void finish(const float* down, const int* inverse, const int* expert,
                       const float* prob, const half* sv, int slots,
                       half* out) {
  int t = blockIdx.y, o = glue_offset();
  if (o >= H) return;
  float acc[4] = {};
  for (int j = 0; j < TOP; ++j) {
    int s = TOP * t + j, r = inverse[s];
    if (r < 0) continue;
    float v[4] = {}, scale[4];
#pragma unroll
    for (int z = 0; z < Split; ++z) {
      float4 part =
          *reinterpret_cast<const float4*>(down + (z * slots + r) * H + o);
      v[0] += part.x;
      v[1] += part.y;
      v[2] += part.z;
      v[3] += part.w;
    }
    fwht128(v);
    load4h(sv + expert[r] * PITCH + o, scale);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += prob[s] * v[i] * scale[i];
  }
  store4h(out + t * H + o, acc);
}

constexpr int kIndexBytes = 1 << 20;
constexpr int kSlotBytes = 4 * H + 10 * I;

void run(cudaStream_t stream, const uint32_t* tr, const half* scales,
         const int64_t* offsets, const int* bits, const int* local,
         const half* x, const int* ids, const float* weights, half* result,
         uint8_t* scratch, int rows) {
  constexpr int Split = 4;
  const int s = TOP * rows;

  int* route = reinterpret_cast<int*>(scratch);
  int* inv = route + s;
  int* exp = inv + s;
  int4* tiles = reinterpret_cast<int4*>(exp + ((s + 3) & ~3));
  // s is even so exp is int4 aligned. Data buffers start on a MiB boundary.

  half* xg = reinterpret_cast<half*>(scratch + kIndexBytes);
  half* xu = xg + s * H;
  float* yg = reinterpret_cast<float*>(xg + Split * 2 * s * H);
  float* yu = yg + Split * s * I;
  half* mid = reinterpret_cast<half*>(yu + Split * s * I);
  float* down =
      reinterpret_cast<float*>(xg);  // gate/up no longer need their inputs
  const half* up = scales + E * PITCH;
  const half* d = up + E * PITCH;
  constexpr int threads = kGlueWarps * 32;
  exl3_pre_rows_kernel<<<dim3(glue_blocks(H), s * 2 + 1), threads, 0, stream>>>(
      x, ids, local, scales, xg, H, TOP, s, up, xu, route, inv, exp, tiles);
  project<H, I><<<dim3(I / kTileCols, 4, s * 2), kWarps * 32, 0, stream>>>(
      tr, offsets, bits, tiles, xg, yg, s, xu, yu, route);
  exl3_mid_kernel<<<dim3(glue_blocks(I), s), threads, 0, stream>>>(
      yg, yu, exp, scales + H, up + H, d, mid, I, 10.f, s);
  project<I, H><<<dim3(H / kTileCols, 4, s), kWarps * 32, 0, stream>>>(
      tr, offsets + 2 * E, bits + E, tiles, mid, down, s, nullptr, nullptr,
      nullptr);
  finish<Split><<<dim3(glue_blocks(H), rows), threads, 0, stream>>>(
      down, inv, exp, weights, d + I, s, result);
}
}  // namespace

extern "C" size_t exl3_scratch(int capacity) {
  if (capacity < 24 || capacity > 1024) return 0;
  return kIndexBytes + capacity * TOP * kSlotBytes;
}

// Statically sized launches and same-stream storage throughout capture and
// replay.
extern "C" int exl3_run(cudaStream_t stream, const uint32_t* tr,
                        const half* scales, const int64_t* off, const int* bits,
                        const int* local, const half* x, const int* ids,
                        const float* weights, half* out, uint8_t* scratch,
                        int capacity, int tokens) {
  if (!exl3_scratch(capacity) || tokens < 1 || tokens > 6)
    return cudaErrorInvalidValue;
  run(stream, tr, scales, off, bits, local, x, ids, weights, out, scratch,
      tokens);
  return cudaGetLastError();
}
