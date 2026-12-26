// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from Rivet Philbot, philbert440/deepseek-v4.1-v100
// ds41-1214-opt 62af69d4247c154f0e2e970c861717e04a28bbd6,
// csrc/sm70_turbomind/ops/exl3_moe_sm70.cu (1Cat #1102 / #1243).
// Modified for Avifenesh 1214 mixed gate/down widths, TP-local row groups,
// fused weighted reduction, caller-owned scratch and stream, CUDA C ABI.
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
// Trellis tensors reach these ops in strip-major order: [.., n/32, k/16, 2 tiles, 16K words]
// (exl3.exl3_strip_major_), so a warp streams its 32-column strip sequentially along k.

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

__device__ __forceinline__ half2 mcg2(uint32_t s0, uint32_t s1) {
  uint32_t x0 = s0 * 0xCBAC1FEDu, x1 = s1 * 0xCBAC1FEDu;
  asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
  asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
  half2 h0 = *reinterpret_cast<half2*>(&x0);
  half2 h1 = *reinterpret_cast<half2*>(&x1);
  return __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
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

constexpr int kCodebookMul1 = 1;

template <int CB>
__device__ __forceinline__ half2 decode2(uint32_t s0, uint32_t s1) {
  if constexpr (CB == kCodebookMul1) {
    return mul1_2(s0, s1);
  } else {
    return mcg2(s0, s1);
  }
}

// N consecutive positions from the window starting at bit o of (wa, wb).
template <int K, int N, int CB>
__device__ __forceinline__ void decode_run(uint32_t wa, uint32_t wb, int o,
                                           uint32_t (&b)[N / 2]) {
  uint64_t v = (static_cast<uint64_t>(wa) << 32) | wb;
  uint32_t st[N];
#pragma unroll
  for (int i = 0; i < N; ++i) {
    st[i] = static_cast<uint32_t>(v >> (48 - o - i * K)) & 0xffffu;
  }
#pragma unroll
  for (int j = 0; j < N / 2; ++j) {
    half2 r = decode2<CB>(st[2 * j], st[2 * j + 1]);
    b[j] = *reinterpret_cast<uint32_t*>(&r);
  }
}

// Lane-constant window geometry for tile t (0/1 within the strip), column c.
// colmajor: runs h = 0, 1 at positions 16c + 8h. sm80: run 0 only (the base);
// runs 1-3 follow at +8K bits each.
template <int K, bool kColMajor>
struct Window {
  static constexpr int kRuns = kColMajor ? 2 : 1;
  int ja[kRuns], jb[kRuns], o[kRuns];
  __device__ __forceinline__ Window(int t, int c) {
    constexpr int kTW = 8 * K, kLB = 256 * K;
#pragma unroll
    for (int r = 0; r < kRuns; ++r) {
      int pos0 = kColMajor ? 16 * c + 8 * r : 32 * (c & 7) + 4 * (c >> 3);
      int s = (((pos0 + 1) * K - 16) % kLB + kLB) % kLB;
      ja[r] = t * kTW + (s >> 5);
      jb[r] = t * kTW + ((s >> 5) + 1) % kTW;
      o[r] = s & 31;
    }
  }
};

// The words of the two-tile block this lane's windows need, loaded directly
// (every lane's words sit in the same 128 B line, so DRAM traffic equals one
// coalesced block read, but each lane can decode as soon as its own loads
// land instead of waiting for a broadcast and shuffles).
template <int K, bool kColMajor>
struct LaneWords {
  static constexpr int kTW = 8 * K;
  static constexpr int kCount = kColMajor ? 4 : ((24 * K) >> 5) + 3;
  uint32_t w[kCount];
  __device__ __forceinline__ void load(const uint32_t* __restrict__ blk,
                                       const Window<K, kColMajor>& win) {
    if constexpr (kColMajor) {
      w[0] = __ldg(blk + win.ja[0]);
      w[1] = __ldg(blk + win.jb[0]);
      w[2] = __ldg(blk + win.ja[1]);
      w[3] = __ldg(blk + win.jb[1]);
    } else {
      const int base = win.ja[0] % kTW, t0 = win.ja[0] - base;
#pragma unroll
      for (int m = 0; m < kCount; ++m) w[m] = __ldg(blk + t0 + (base + m) % kTW);
    }
  }
  __device__ __forceinline__ void zero() {
#pragma unroll
    for (int m = 0; m < kCount; ++m) w[m] = 0;
  }
};

// Strip-major trellis address of k-tile tk for the strip starting at column
// n0: tile pairs of one strip are contiguous along k.
__device__ __forceinline__ const uint32_t* strip_block(
    const uint32_t* __restrict__ tr, int n0, int tk, int ktiles, int kTW) {
  return tr + (static_cast<int64_t>(n0 >> 5) * ktiles + tk) * (2 * kTW);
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

// Element offset of this lane's 4 values; each warp owns one 128-chunk. Widths
// are multiples of 128, so `offset >= width` is warp-uniform and a warp past the
// end exits whole (no shuffle with missing lanes).
__device__ __forceinline__ int glue_offset() {
  return (blockIdx.x * kGlueWarps + (threadIdx.x >> 5)) * 128 +
         (threadIdx.x & 31) * 4;
}

__host__ __device__ constexpr int glue_blocks(int width) {
  return (width / 128 + kGlueWarps - 1) / kGlueWarps;
}

__global__ void exl3_mid_kernel(const float* __restrict__ yg,
                                const float* __restrict__ yu,
                                const int* __restrict__ eid,
                                const half* __restrict__ svh_g,
                                const half* __restrict__ svh_u,
                                const half* __restrict__ suh_d,
                                half* __restrict__ out, int n, float limit,
                                int ksplit, int split_rows) {
  int s = blockIdx.y;
  if (eid[s] < 0) return;
  int o = glue_offset();
  if (o >= n) return;
  int64_t e = static_cast<int64_t>(eid[s]) * PITCH + o;
  float g[4] = {0.f, 0.f, 0.f, 0.f}, u[4] = {0.f, 0.f, 0.f, 0.f}, sg[4], su[4], sd[4];
  for (int z = 0; z < ksplit; ++z) {  // split-K partials, fixed order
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
    if (limit > 0.f) {  // clamped SwiGLU (DeepSeek-V4.1: gate <= limit, |up| <= limit)
      gg = fminf(gg, limit);
      uu = fminf(fmaxf(uu, -limit), limit);
    }
    g[i] = gg / (1.f + __expf(-gg)) * uu * sd[i];
  }
  fwht128(g);
  store4h(out + static_cast<int64_t>(s) * n + o, g);
}
// The four runs of one sm80 k-tile of this lane's column as m8n8k4 B
// fragments: run u = k rows (2u, 2u+1) in b[u][0] and (2u+8, 2u+9) in b[u][1].
template <int K, int CB>
__device__ __forceinline__ void decode_tile_sm80(
    const LaneWords<K, false>& lw, const Window<K, false>& win,
    uint32_t (&b)[4][2]) {
  const int o0 = win.o[0] & 31;
  const uint32_t* w = lw.w;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    constexpr int kStep = 8 * K;
    const int ml = (kStep * u) >> 5, ol = (kStep * u) & 31;
    const int ou = o0 + ol;
    const bool carry = ou >= 32;
    decode_run<K, 4, CB>(carry ? w[ml + 1] : w[ml],
                         carry ? w[ml + 2] : w[ml + 1], ou & 31, b[u]);
  }
}

// One warp's share of one row tile: y[0 .. rows) x [n0, n0 + 32) of x @ T
// over k-tiles [tk0, tk1) (split-K: the caller offsets y to its partial),
// x / y pointing at the tile's first row. P = k-tiles whose words are in flight.
template <int K, int MT, int CB, int P>
__device__ __forceinline__ void tiled_accum(const uint32_t* __restrict__ tr,
                                            const half* __restrict__ x,
                                            int rows, int k, int n0, int tk0,
                                            int tk1, float (&d)[MT / 8][8]) {
  constexpr int NG = MT / 8;
  constexpr int kTW = 8 * K;
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3;
  const int nw = 8 * q + (lane >> 4) * 4 + lane % 4;
  const int t = nw >> 4, c = nw & 15;
  const int row = (lane >> 4) * 4 + lane % 4;  // A row of this lane in a group
  const int ng = (rows + 7) >> 3;
  const int ktiles = k / 16;
  Window<K, false> win(t, c);
  // Rows past the tile re-read the last row; their outputs are never stored.
  int xo[NG];
#pragma unroll
  for (int g = 0; g < NG; ++g) xo[g] = min(8 * g + row, rows - 1) * k;
#pragma unroll
  for (int g = 0; g < NG; ++g) {
#pragma unroll
    for (int i = 0; i < 8; ++i) d[g][i] = 0.f;
  }
  // Ring of P k-tiles in flight: a slot is refilled with tile tk + P as soon
  // as tile tk is decoded, so the loads overlap this tile's MMA work.
  LaneWords<K, false> lw[P];
#pragma unroll
  for (int p = 0; p < P; ++p) {
    if (tk0 + p < tk1) {
      lw[p].load(strip_block(tr, n0, tk0 + p, ktiles, kTW), win);
    } else {
      lw[p].zero();
    }
  }
  for (int it0 = tk0; it0 < tk1; it0 += P) {
#pragma unroll
    for (int p = 0; p < P; ++p) {
      const int tk = it0 + p;
      if (tk >= tk1) break;
      uint32_t b[4][2];
      decode_tile_sm80<K, CB>(lw[p], win, b);
      if (tk + P < tk1) lw[p].load(strip_block(tr, n0, tk + P, ktiles, kTW), win);
      const half* xk = x + tk * 16;
#pragma unroll
      for (int g = 0; g < NG; ++g) {
        if (g < ng) {  // warp-uniform
          const uint4 lo = *reinterpret_cast<const uint4*>(xk + xo[g]);
          const uint4 hi = *reinterpret_cast<const uint4*>(xk + xo[g] + 8);
          const uint32_t xw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            uint32_t a[2] = {xw[u], xw[u + 4]};
            mma884(d[g], a, b[u]);
          }
        }
      }
    }
  }
}

template <int K, int MT, int CB, int P>
__device__ __forceinline__ void tiled_body(const uint32_t* __restrict__ tr,
                                           const half* __restrict__ x,
                                           float* __restrict__ y, int rows,
                                           int k, int n, int n0, int tk0,
                                           int tk1) {
  constexpr int NG = MT / 8;
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3;
  const int ng = (rows + 7) >> 3;
  float d[NG][8];
  tiled_accum<K, MT, CB, P>(tr, x, rows, k, n0, tk0, tk1, d);
  // D fragment: lane L, reg i -> row (L&1) + ((i>>1)&1)*2 + (L>=16 ? 4 : 0),
  // col ((i>>2)&1)*4 + (L&2) + (i&1) of quad pair q's 8 columns.
#pragma unroll
  for (int g = 0; g < NG; ++g) {
    if (g >= ng) break;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const int r = 8 * g + (lane & 1) + ((i >> 1) & 1) * 2 + (lane >= 16 ? 4 : 0);
      if (r < rows) {
        const int col = n0 + 8 * q + ((i >> 2) & 1) * 4 + (lane & 2);
        *reinterpret_cast<float2*>(y + static_cast<int64_t>(r) * n + col) =
            make_float2(d[g][i], d[g][i + 1]);
      }
    }
  }
}

#define EXL3_K_SWITCH_SM80(KB, CALL) \
  switch (KB) {                      \
    case 2: CALL(2); break;          \
    case 3: CALL(3); break;          \
    case 4: CALL(4); break;          \
    case 5: CALL(5); break;          \
    default: break;                  \
  }

// grid (ceil(n / kTileCols), NT or 2NT, ksplit). tiles[NT][4] = (expert, row0,
// rows, -): rows [row0, row0 + rows) of x / y (compacted, sorted by expert)
// multiply expert `expert`. rows <= MT; rows = 0 or expert < 0 is an empty
// tile. Split z covers k-tiles [z, z + 1) * k/16 / ksplit and writes partial z
// at y + z * split_stride (mid / post add the partials in fixed order).
template <int MT, int CB, int P, int MINB>
__global__ void __launch_bounds__(kWarps * 32, MINB) exl3_tiled_mixed_kernel(
    const uint32_t* __restrict__ trellis, const int64_t* __restrict__ offs,
    const int* __restrict__ kbits, const int* __restrict__ tiles,
    const half* __restrict__ x, float* __restrict__ y, int k, int n, int NT,
    const half* __restrict__ x2,
    float* __restrict__ y2, int64_t split_stride) {
  int tile = blockIdx.y;
  if (tile >= NT) {  // second projection of a fused gate + up launch
    tile -= NT;
    offs += E;
    x = x2;
    y = y2;
  }
  const int e = tiles[4 * tile], row0 = tiles[4 * tile + 1];
  const int rows = min(tiles[4 * tile + 2], MT);
  if (e < 0 || rows <= 0) return;
  const int n0 = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * 32;
  if (n0 >= n) return;  // whole warp; there is no block barrier
  const uint32_t* tr = trellis + offs[e];
  const half* xt = x + static_cast<int64_t>(row0) * k;
  float* yt = y + blockIdx.z * split_stride + static_cast<int64_t>(row0) * n;
  const int span = k / 16 / gridDim.z;
  const int tk0 = blockIdx.z * span;
#define EXL3_TILED(KK) \
  tiled_body<KK, MT, CB, P>(tr, xt, yt, rows, k, n, n0, tk0, tk0 + span)
  EXL3_K_SWITCH_SM80(kbits[e], EXL3_TILED)
#undef EXL3_TILED
}
__global__ void exl3_pre_rows_kernel(const half* __restrict__ x,
                                     const int* __restrict__ row_slot,
                                     const int* __restrict__ row_exp,
                                     const half* __restrict__ suh,
                                     half* __restrict__ out, int k, int topk,
                                     int R, const half* __restrict__ suh2,
                                     half* __restrict__ out2) {
  int r = blockIdx.y;
  if (r >= R) {
    r -= R;
    suh = suh2;
    out = out2;
  }
  const int e = row_exp[r];
  if (e < 0) return;
  int o = glue_offset();
  if (o >= k) return;
  float v[4], g[4];
  load4h(x + static_cast<int64_t>(row_slot[r] / topk) * k + o, v);
  load4h(suh + static_cast<int64_t>(e) * PITCH + o, g);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= g[i];
  fwht128(v);
  store4h(out + static_cast<int64_t>(r) * k + o, v);
}

// Compact the rank-local routes. Rows of an expert have independent sums.
// The inverse permutation restores *original* top-6 order in the tail.
// Each nonempty expert consumes at most one partial tile plus floor(c/MT).
template<int MT>
__global__ void group(const int* ids, const int* local, int slots, int nt,
                      int* route, int* inverse, int* expert, int4* tiles) {
  __shared__ int count[E], offset[E], next[E];
  int tid = threadIdx.x;
  if (tid < E) count[tid] = next[tid] = 0;
  for (int i = tid; i < nt; i += blockDim.x) tiles[i] = make_int4(-1,0,0,0);
  __syncthreads();
  for (int s = tid; s < slots; s += blockDim.x) {
    int id = ids[s];
    if (static_cast<unsigned>(id) >= 384) asm volatile("trap;");
    int e = local[id];
    inverse[s] = -1;
    expert[s] = -1;
    if (e >= 0) atomicAdd(&count[e], 1);
  }
  __syncthreads();
  if (tid < E) {
    int start = 0, tile = 0;
    #pragma unroll 4
    for (int e = 0; e < tid; e++) {
      start += count[e];
      tile += (count[e] + MT - 1) / MT;
    }
    offset[tid] = start;
    for (int i = 0; i < count[tid]; i += MT)
      tiles[tile++] = make_int4(tid, start+i, min(count[tid]-i, MT), 0);
  }
  __syncthreads();
  for (int s = tid; s < slots; s += blockDim.x) {
    int e = local[ids[s]];
    if (e >= 0) {
      int r = offset[e] + atomicAdd(&next[e], 1);
      inverse[s] = r;
      route[r] = s;
      expert[r] = e;
    }
  }
}

template<int Split>
__global__ void finish(const float* down, const int* inverse, const int* expert,
                       const float* prob, const half* sv, int slots, half* out) {
  int t = blockIdx.y, o = glue_offset();
  if (o >= H) return;
  float acc[4] = {};
  for (int j = 0; j < TOP; ++j) {
    int s = TOP*t + j, r = inverse[s];
    if (r < 0) continue;
    float v[4] = {}, scale[4];
    #pragma unroll
    for (int z = 0; z < Split; ++z) {
      float4 part = *reinterpret_cast<const float4*>(down + (z*slots+r)*H + o);
      v[0] += part.x; v[1] += part.y; v[2] += part.z; v[3] += part.w;
    }
    fwht128(v);
    load4h(sv + expert[r]*PITCH + o, scale);
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += prob[s] * v[i] * scale[i];
  }
  store4h(out + t*H + o, acc);
}

constexpr int kIndexBytes = 1 << 20;
constexpr int kSlotBytes = 4 * H + 10 * I;

template<int MT, int Split>
void run(cudaStream_t stream, const uint32_t* tr, const half* scales,
         const int64_t* offsets, const int* bits, const int* local,
         const half* x, const int* ids, const float* weights, half* result,
         uint8_t* scratch, int rows, int held) {
  const int s = TOP * rows;
  const int nt = min(s, E + (s - 1) / MT);
  int* route = reinterpret_cast<int*>(scratch);
  int* inv = route + s;
  int* exp = inv + s;
  int* tiles = exp + ((s + 3) & ~3);
  // s is even so exp is int4 aligned. Data buffers start on a MiB boundary.
  group<MT><<<1,256,0,stream>>>(ids, local, s, nt, route, inv, exp,
                               reinterpret_cast<int4*>(tiles));
  half* xg = reinterpret_cast<half*>(scratch + kIndexBytes);
  half* xu = xg + s*H;
  float* yg = reinterpret_cast<float*>(xg + Split*2*s*H);
  float* yu = yg + Split*s*I;
  half* mid = reinterpret_cast<half*>(yu + Split*s*I);
  float* down = reinterpret_cast<float*>(xg); // gate/up no longer need their inputs
  const half* up = scales + held*PITCH;
  const half* d = up + held*PITCH;
  constexpr int threads = kGlueWarps*32;
  exl3_pre_rows_kernel<<<dim3(glue_blocks(H),s*2),threads,0,stream>>>(
      x, route, exp, scales, xg, H, TOP, s, up, xu);
  exl3_tiled_mixed_kernel<MT,kCodebookMul1,2,3>
      <<<dim3(I/kTileCols,nt*2,Split),kWarps*32,0,stream>>>(
          tr, offsets, bits, tiles, xg, yg, H, I, nt, xu, yu, s*I);
  exl3_mid_kernel<<<dim3(glue_blocks(I),s),threads,0,stream>>>(
      yg, yu, exp, scales+H, up+H, d, mid, I, 10.f, Split, s);
  exl3_tiled_mixed_kernel<MT,kCodebookMul1,2,3>
      <<<dim3(H/kTileCols,nt,Split),kWarps*32,0,stream>>>(
          tr, offsets+2*E, bits+E, tiles, mid, down, I, H, nt, nullptr, nullptr, s*H);
  finish<Split><<<dim3(glue_blocks(H),rows),threads,0,stream>>>(
      down, inv, exp, weights, d+I, s, result);
}
} // namespace

extern "C" size_t exl3_scratch(int capacity) {
  if (capacity < 24 || capacity > 1024) return 0;
  return kIndexBytes + capacity * TOP * kSlotBytes;
}

// Statically sized launches and same-stream storage throughout capture and replay.
// ``held``: the places of a matrix's scales, all of E or only as many as the card has experts (VLLM_V41_EXL3_HELD).
extern "C" int exl3_run_held(cudaStream_t stream, const uint32_t* tr, const half* scales,
                             const int64_t* off, const int* bits, const int* local,
                             const half* x, const int* ids, const float* weights,
                             half* out, uint8_t* scratch, int capacity, int tokens, int held) {
  if (!exl3_scratch(capacity) || tokens < 1 || tokens > 4096 || held < 1 || held > E)
    return cudaErrorInvalidValue;
  for (int t = 0; t < tokens; t += capacity) {
    int rows = min(capacity, tokens - t);
    // A short prompt tail must use the same summation as the other pieces.
    // Only decode invocations split K across four blocks.
    if (tokens <= 6)
      run<8,4>(stream,tr,scales,off,bits,local,x+t*H,ids+t*TOP,weights+t*TOP,
               out+t*H,scratch,rows,held);
    else
      run<32,1>(stream,tr,scales,off,bits,local,x+t*H,ids+t*TOP,weights+t*TOP,
                out+t*H,scratch,rows,held);
    if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  }
  return cudaSuccess;
}

extern "C" int exl3_run(cudaStream_t stream, const uint32_t* tr, const half* scales,
                        const int64_t* off, const int* bits, const int* local,
                        const half* x, const int* ids, const float* weights,
                        half* out, uint8_t* scratch, int capacity, int tokens) {
  return exl3_run_held(stream, tr, scales, off, bits, local, x, ids, weights, out, scratch, capacity, tokens, E);
}
