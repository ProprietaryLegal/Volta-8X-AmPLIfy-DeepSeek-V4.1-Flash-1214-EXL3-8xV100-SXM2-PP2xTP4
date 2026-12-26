// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from Rivet Philbot, philbert440/deepseek-v4.1-v100
// ds41-1214-opt 62af69d4247c154f0e2e970c861717e04a28bbd6,
// csrc/sm70_turbomind/ops/exl3_moe_sm70.cu (1Cat #1102 / #1243).
// Adapted from exl3_windows.cu for 1-6 decode rows. Same launches, sums, order and roundings.
// exl3_slim: one projection program for gate, up and down in place of two, so 32 KB of code for 69, because
// the programs of a layer do not fit a unit's instruction cache. Its loop is that of exl3_windows, four groups read ahead:
// the loads of a round share one scoreboard, so each round waits for the memory once, and shorter rounds wait more often.
// At 2 and 4 bits the group's words are shifted once so that every state ends at a byte; a state is then one byte pick or
// one shift, with no mask (Bits, pick).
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
constexpr int Unroll = 4;  // groups of 16 K positions in a loop body, read ahead during the one before
static_assert(H % (4 * 16 * Unroll) == 0 && I % (4 * 16 * Unroll) == 0);
constexpr int kTileCols = kWarps * 32;
static_assert(H % kTileCols == 0 && I % kTileCols == 0);
static_assert(E == 96 && kGlueWarps * 32 >= E);
// The rows of a tile. A multiply is four machine steps: 0 and 2 make its rows 0, 1, 4 and 5, 1 and 3 the others. With 8 a tile has them all;
// with -DEXL3_TILE_ROWS=4 it has the first four of these, an expert with five or six rows has two tiles, and kernels/halve.py
// takes the steps 1 and 3, whose sums nothing reads, out of the machine code. Nearly every expert of a round has four rows or fewer.
#ifndef EXL3_TILE_ROWS
#define EXL3_TILE_ROWS 8
#endif
constexpr int MT = EXL3_TILE_ROWS;
static_assert(MT == 8 || MT == 4);
constexpr int KEPT = 16 / MT;  // a lane's sums lie in pairs, d[i] and d[i + 1] of one row; from one pair that a tile has a row for to the next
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
__device__ __forceinline__ uint32_t mul1_sum(uint32_t state) {
  return __dp4a(state * 0x83DCD12Du, 0x01010101u, 0x6400u);
}

// {sum0 * k + b, sum1 * k + b}, each rounded once: the join of exl3_windows (mul1_2), one byte permute and one fma.
__device__ __forceinline__ uint32_t pair(uint32_t sum0, uint32_t sum1) {
  half2 h = __halves2half2(__ushort_as_half(static_cast<uint16_t>(sum0)), __ushort_as_half(static_cast<uint16_t>(sum1)));
  h = __hfma2(h, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
  return *reinterpret_cast<const uint32_t*>(&h);
}

// The row of its tile whose inputs this lane reads; MT where it has none.
__device__ __forceinline__ int input_row() {
  if constexpr (MT == 4) return (threadIdx.x & 2) ? MT : ((threadIdx.x >> 4) & 1) * 2 + (threadIdx.x & 1);
  return ((threadIdx.x >> 4) & 1) * 4 + (threadIdx.x & 3);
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

// Four successive states of a lane end at bit (8U + 4 high + k + 1) * B of its group, k = 0..3, counted from the start of
// word 1, most significant bit first. Shifted right by turn(k) bits, and by 4B more in the lanes of the first K half,
// each ends at a byte, at the same byte in every lane. The shifted words serve all four steps of the group.
template <int B>
struct Bits {
  __host__ __device__ static constexpr int turn(int k) { return (8 - (k + 5) * B % 8) % 8; }
  __host__ __device__ static constexpr int end(int k, int u) { return B * u + ((k + 5) * B + turn(k)) / 8; }
};

// The 16 bits in bytes e-2 and e-1 of w, most significant byte first. At 2 and 4 bits no state crosses two words.
template <int e>
__device__ __forceinline__ uint32_t pick(const uint32_t* w) {
  constexpr int i = (e - 2) / 4, b = (e - 2) % 4;
  static_assert(b != 3);
  if constexpr (b == 0) return w[i] >> 16;
  if constexpr (b == 1) return __byte_perm(w[i], 0, 0x4421);
  return w[i] & 0xffffu;
}

// One group of 16 K positions: four MMA steps in K order.
template <int B>
__device__ __forceinline__ void group16(const uint32_t (&w)[B + 1], int high, const uint4& lo, const uint4& hi,
                                        float (&d)[8]) {
  uint32_t b[4][2];
  if constexpr (B == 2 || B == 4) {
    constexpr int Turns = B == 2 ? 4 : 2;  // at 4 bits k and k + 2 share their words
    uint32_t s[Turns][B];
    const int half = high ? 0 : 4 * B;
#pragma unroll
    for (int k = 0; k < Turns; ++k) {
#pragma unroll
      for (int j = 0; j < B; ++j) s[k][j] = __funnelshift_rc(w[j + 1], w[j], half + Bits<B>::turn(k));
    }
#define STEP(U)                                                                                       \
  b[U][0] = pair(mul1_sum(pick<Bits<B>::end(0, U)>(s[0])), mul1_sum(pick<Bits<B>::end(1, U)>(s[1]))); \
  b[U][1] = pair(mul1_sum(pick<Bits<B>::end(2, U)>(s[2 % Turns])), mul1_sum(pick<Bits<B>::end(3, U)>(s[3 % Turns])));
    STEP(0) STEP(1) STEP(2) STEP(3)
#undef STEP
  } else {
    const uint32_t v[4] = {window<B, 0>(w, high), window<B, 1>(w, high), window<B, 2>(w, high), window<B, 3>(w, high)};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
        b[u][i] = pair(mul1_sum((v[u] >> ((3 - 2 * i) * B)) & 0xffffu), mul1_sum((v[u] >> ((2 - 2 * i) * B)) & 0xffffu));
    }
  }
  const uint32_t a[4][2] = {{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
#pragma unroll
  for (int u = 0; u < 4; ++u) mma884(d, a[u], b[u]);
}

// Two neighboring 16-column tiles occupy exactly 16*B words. All three
// projections use this same ring layout. Widths 2 and 4 allow vector loads.
// `code` points at this lane's B words of group 0, `back` words further is the word before them on the tile's ring.
template <int B>
__device__ __forceinline__ void fetch(const uint32_t* code, const uint4* act, int p, int back, uint32_t (&w)[B + 1],
                                      uint4& lo, uint4& hi) {
  const uint32_t* c = code + p * 16 * B;
  // Lanes 0..3 and 16..19 cover eight consecutive groups. The same
  // mapping holds independently for the other K half and N tile. Take
  // the previous word from the lane to our left, wrapping at each tile.
  if constexpr (B == 5) w[0] = __ldg(c + back);
  if constexpr (B == 2) {
    uint2 v = __ldg(reinterpret_cast<const uint2*>(c));
    w[1] = v.x;
    w[2] = v.y;
  } else if constexpr (B == 4) {
    uint4 v = __ldg(reinterpret_cast<const uint4*>(c));
    w[1] = v.x;
    w[2] = v.y;
    w[3] = v.z;
    w[4] = v.w;
  } else {
#pragma unroll
    for (int j = 0; j < B; ++j) w[j + 1] = __ldg(c + j);
  }
  lo = __ldg(act + 2 * p);
  hi = __ldg(act + 2 * p + 1);
}

// One warp produces 32 columns for the expert's rows. Each of four
// contiguous K splits retains the original tile and MMA ordering.
template <int B>
__device__ __forceinline__ void product(const uint32_t* __restrict__ trellis, const half* __restrict__ x, int strip,
                                        int split, int span, float (&d)[8]) {
  const int lane = threadIdx.x & 31;
  const int t = (lane >> 3) & 1;
  const int high = (lane >> 2) & 1;
  const int row = (lane >> 4) * 4 + (lane & 3);
  const int base = t * 8 * B + row * B;
  const int back = t * 8 * B + (((row + 7) & 7) + 1) * B - 1 - base;
  const int before = (row + 7) & 7;
  const int source = (lane & 12) | ((before & 4) << 2) | (before & 3);
  const uint32_t* code = trellis + (strip * 4 + split) * span * 16 * B + base;
  const uint4* act = reinterpret_cast<const uint4*>(x + split * span * 16);
  uint32_t w[Unroll][B + 1];
  uint4 lo[Unroll], hi[Unroll];
#pragma unroll
  for (int p = 0; p < Unroll; ++p) fetch<B>(code, act, p, back, w[p], lo[p], hi[p]);
#pragma unroll 1
  for (int left = span - Unroll; left >= 0; left -= Unroll) {
    code += Unroll * 16 * B;
    act += Unroll * 2;
#pragma unroll
    for (int p = 0; p < Unroll; ++p) {
      if constexpr (B != 5) w[p][0] = __shfl_sync(0xffffffffu, w[p][B], source);
      group16<B>(w[p], high, lo[p], hi[p], d);
      if (left > 0) fetch<B>(code, act, p, back, w[p], lo[p], hi[p]);
    }
  }
}

// gate, up (k = H, n = I: tiles 2t and 2t + 1) and down (k = I, n = H) run this one program.
__global__ void __launch_bounds__(kWarps * 32)
    project(const uint32_t* __restrict__ trellis, const int64_t* __restrict__ offs, const int* __restrict__ kbits,
            const int4* __restrict__ tiles, const half* __restrict__ x, float* __restrict__ y, int slots,
            const half* __restrict__ x2, float* __restrict__ y2, const int* __restrict__ route, int k, int n) {
  int tile = blockIdx.z;
  if (k == H) {
    if (tile & 1) {
      offs += E;
      x = x2;
      y = y2;
    }
    tile >>= 1;
  }
  // desc = (expert, first compact row, row count, unused).
  const int4 desc = tiles[tile];
  const int e = desc.x, first = desc.y, rows = desc.z;
  if (e < 0) return;
  const int strip = blockIdx.x * kWarps + (threadIdx.x >> 5);
  const int z = blockIdx.y;
  const uint32_t* tr = trellis + offs[e];
  const int row = input_row();
  // Unused rows reread a valid input and never store a result.
  const int r = first + min(rows - 1, row);
  const half* xt = x + (k == H ? route[r] : r) * k;
  float d[8] = {};
  switch (kbits[e]) {
    case 2: product<2>(tr, xt, strip, z, k / 64, d); break;
    case 3: product<3>(tr, xt, strip, z, k / 64, d); break;
    case 4: product<4>(tr, xt, strip, z, k / 64, d); break;
    case 5: product<5>(tr, xt, strip, z, k / 64, d); break;
    default: asm volatile("trap;"); return;
  }
  const int lane = threadIdx.x & 31;
  float* yt = y + (z * slots + first) * n + strip * 32 + ((lane >> 2) & 3) * 8 + (lane & 2);
#pragma unroll
  for (int i = 0; i < 8; i += KEPT) {
    const int r = (lane & 1) + (i & 2) + (lane >= 16 ? MT / 2 : 0);
    if (r < rows) *reinterpret_cast<float2*>(yt + r * n + (i & 4)) = make_float2(d[i], d[i + 1]);
  }
}
// Compact the rank-local routes. Rows of an expert have independent sums.
// The inverse permutation restores *original* top-6 order in the tail.
// Each nonempty expert consumes at most one partial tile plus floor(c/MT).
// At most 36 routes. One warp scans the (slot count, tile count) pairs
// for all 96 local experts. Neither component can carry into its neighbor.
template <int Rows>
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
      delta[j] = cnt[j] + (((cnt[j] + Rows - 1) / Rows) << 8);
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
      for (int i = 0; i < cnt[j]; i += Rows)
        tiles[tile++] =
            make_int4(3 * tid + j, start + i, min(cnt[j] - i, Rows), 0);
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
    if (blockIdx.x == 0) group<MT>(ids, local, R, route, inv, exp, tiles);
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

// The scratch of `rows` rows. s is even so expert is int4 aligned. Data buffers start on a MiB boundary.
struct Places {
  int *route, *inverse, *expert;
  int4* tiles;
  half *xg, *xu;
  float *yg, *yu;
  half* mid;
  float* down;  // gate/up no longer need their inputs
};
Places places(uint8_t* scratch, int rows) {
  constexpr int Split = 4;
  const int s = TOP * rows;
  Places p;
  p.route = reinterpret_cast<int*>(scratch);
  p.inverse = p.route + s;
  p.expert = p.inverse + s;
  p.tiles = reinterpret_cast<int4*>(p.expert + ((s + 3) & ~3));
  p.xg = reinterpret_cast<half*>(scratch + kIndexBytes);
  p.xu = p.xg + s * H;
  p.yg = reinterpret_cast<float*>(p.xg + Split * 2 * s * H);
  p.yu = p.yg + Split * s * I;
  p.mid = reinterpret_cast<half*>(p.yu + Split * s * I);
  p.down = reinterpret_cast<float*>(p.xg);
  return p;
}

// Everything before the sum of a row's routes: four partial sums of each route's down lie in places(scratch, rows).down.
void products(cudaStream_t stream, const uint32_t* tr, const half* scales, const int64_t* offsets, const int* bits,
              const int* local, const half* x, const int* ids, uint8_t* scratch, int rows, int held) {
  const int s = TOP * rows;
  const Places p = places(scratch, rows);
  const half* up = scales + held * PITCH;
  const half* d = up + held * PITCH;
  constexpr int threads = kGlueWarps * 32;
  exl3_pre_rows_kernel<<<dim3(glue_blocks(H), s * 2 + 1), threads, 0, stream>>>(
      x, ids, local, scales, p.xg, H, TOP, s, up, p.xu, p.route, p.inverse, p.expert, p.tiles);
  project<<<dim3(I / kTileCols, 4, s * 2), kWarps * 32, 0, stream>>>(
      tr, offsets, bits, p.tiles, p.xg, p.yg, s, p.xu, p.yu, p.route, H, I);
  exl3_mid_kernel<<<dim3(glue_blocks(I), s), threads, 0, stream>>>(
      p.yg, p.yu, p.expert, scales + H, up + H, d, p.mid, I, 10.f, s);
  project<<<dim3(H / kTileCols, 4, s), kWarps * 32, 0, stream>>>(
      tr, offsets + 2 * E, bits + E, p.tiles, p.mid, p.down, s, nullptr, nullptr, nullptr, I, H);
}

void run(cudaStream_t stream, const uint32_t* tr, const half* scales,
         const int64_t* offsets, const int* bits, const int* local,
         const half* x, const int* ids, const float* weights, half* result,
         uint8_t* scratch, int rows, int held) {
  products(stream, tr, scales, offsets, bits, local, x, ids, scratch, rows, held);
  const Places p = places(scratch, rows);
  finish<4><<<dim3(glue_blocks(H), rows), kGlueWarps * 32, 0, stream>>>(
      p.down, p.inverse, p.expert, weights, scales + 2 * held * PITCH + I, TOP * rows, result);
}
}  // namespace

extern "C" size_t exl3_scratch(int capacity) {
  if (capacity < 24 || capacity > 1024) return 0;
  return kIndexBytes + capacity * TOP * kSlotBytes;
}

// Statically sized launches and same-stream storage throughout capture and
// replay.
// ``held``: the places of a matrix's scales, all of E or only as many as the card has experts (VLLM_V41_EXL3_HELD).
extern "C" int exl3_run_held(cudaStream_t stream, const uint32_t* tr,
                             const half* scales, const int64_t* off, const int* bits,
                             const int* local, const half* x, const int* ids,
                             const float* weights, half* out, uint8_t* scratch,
                             int capacity, int tokens, int held) {
  if (!exl3_scratch(capacity) || tokens < 1 || tokens > 6 || held < 1 || held > E)
    return cudaErrorInvalidValue;
  run(stream, tr, scales, off, bits, local, x, ids, weights, out, scratch,
      tokens, held);
  return cudaGetLastError();
}

extern "C" int exl3_run(cudaStream_t stream, const uint32_t* tr,
                        const half* scales, const int64_t* off, const int* bits,
                        const int* local, const half* x, const int* ids,
                        const float* weights, half* out, uint8_t* scratch,
                        int capacity, int tokens) {
  return exl3_run_held(stream, tr, scales, off, bits, local, x, ids, weights, out, scratch, capacity, tokens, E);
}
