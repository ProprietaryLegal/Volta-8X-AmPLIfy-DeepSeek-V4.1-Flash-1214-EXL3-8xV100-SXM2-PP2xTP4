// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from Rivet Philbot, philbert440/deepseek-v4.1-v100
// ds41-1214-opt 62af69d4247c154f0e2e970c861717e04a28bbd6,
// csrc/sm70_turbomind/ops/exl3_moe_sm70.cu (1Cat #1102 / #1243).
// Prompt-only compact groups and register-resident 64-row panels.
// exl3_panel: the same launches, sums, order and roundings with fewer integer instructions, by which the
// loop is bound: the two transforms store their output in the order the tensor core takes it (store_mma, from
// exl3_windows.cu), so a panel needs no register moves; states of 2 and 4 bits are byte picks without a mask; the FP16
// unit joins two table values; the word before a lane's words comes from its neighbor. After 1CatRT #2144 (idea only, no
// code taken): the sums of two groups of rows take turns, and a block spans 256 columns, so an input tile is staged half
// as often (PANEL_WARPS=4 gives the 128 columns of before).
// See CREDITS.md of this repository. The transforms,
// codebook and MMA order are identical to exl3_8r.cu. No split-K on prompts.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
constexpr int H = 5120, I = 2304, E = 96, TOP = 6, PITCH = H + I;
constexpr int kGlueWarps = 4;
constexpr int MaxRows = 4096, Bucket = 32, Slots = 9216;
constexpr int Span = Slots - Bucket * TOP;
constexpr int Pieces = (MaxRows * TOP + Span - 1) / Span;
constexpr int Tile = 64;
#ifndef PANEL_WARPS
#define PANEL_WARPS 8
#endif
constexpr int Warps = PANEL_WARPS;       // 32 columns each
constexpr int Staged = Tile * 4 / (32 * Warps);  // rows a lane brings in
static_assert(Warps == 4 || Warps == 8);
constexpr int IndexBytes = 1 << 20;
constexpr int SlotBytes = 4 * H + 10 * I;  // shared workspace ABI
static_assert(Slots * (2 * H + 8 * I) <= 1024 * TOP * SlotBytes);
static_assert(2 * I + 4 * H <= 2 * H + 8 * I);

struct Piece {
  int hits, ntiles;
  int route[Slots], expert[Slots];
  int4 tiles[E + Slots / Tile];
};

struct Plan {
  int first[Pieces + 1];
  int inverse[MaxRows * TOP];
  Piece part[Pieces];
};
static_assert(sizeof(Plan) <= IndexBytes);
static_assert(Pieces == 3);

// Keep each token's hits together. The first bucket in piece p starts at
// >= p * Span hits. The last starts below (p+1)*Span and adds <= 192.
// Thus at most Slots-1 hits, even if all six per row are local. Empty
// buckets still own output rows. No CPU readback or per-layer allocation.
__global__ void group_rows(const int* ids, const int* local, int tokens,
                           int stride, int pieces, int space, Plan* plan) {
  constexpr int Buckets = MaxRows / Bucket;
  __shared__ int sizes[Buckets], wave[Buckets];
  __shared__ int counts[Pieces * E], cursor[Pieces * E];
  const int t = threadIdx.x, slots = TOP * tokens;
  const int buckets = (tokens + Bucket - 1) / Bucket;
  if (t < buckets) sizes[t] = 0;
  for (int j = t; j < pieces * E; j += blockDim.x) counts[j] = 0;
  for (int j = t; j < pieces*space; j += blockDim.x)
    plan->part[j/space].expert[j%space] = -1;
  if (t <= pieces) plan->first[t] = t == 0 ? 0 : tokens;
  __syncthreads();
  for (int s = t; s < slots; s += blockDim.x) {
    int id = ids[s];
    if (static_cast<unsigned>(id) >= 384) asm volatile("trap;");
    if (local[id] >= 0) atomicAdd(&sizes[s / (Bucket * TOP)], 1);
    plan->inverse[s] = -1;
  }
  __syncthreads();
  if (t < buckets) {
    int prefix = 0;
    for (int b = 0; b < t; ++b) prefix += sizes[b];
    wave[t] = prefix / stride;
  }
  __syncthreads();
  if (t > 0 && t < buckets && wave[t] != wave[t-1])
    plan->first[wave[t]] = t * Bucket;
  for (int s = t; s < slots; s += blockDim.x) {
    int e = local[ids[s]];
    if (e >= 0) atomicAdd(&counts[E * wave[s / (Bucket * TOP)] + e], 1);
  }
  __syncthreads();
  for (int j = t; j < pieces * E; j += blockDim.x) {
    int p = j / E, e = j % E, start = 0, tile = 0;
    for (int i = p * E; i < j; ++i) {
      start += counts[i];
      tile += (counts[i] + Tile - 1) / Tile;
    }
    cursor[j] = start;
    Piece& part = plan->part[p];
#ifdef EXL3_WIDE
    // The longest tiles start first, so that no long one runs alone at a launch's end (after 1CatRT #2180, idea only): the full
    // ones of all experts, then the last ones by length. Where a tile's rows lie does not change.
    const int rest = counts[j] % Tile;
    int full = 0, last = 0;
    for (int i = p * E; i < (p + 1) * E; ++i) {
      const int other = counts[i] % Tile;
      if (i < j) full += counts[i] / Tile;
      last += counts[i] / Tile + (other > rest || (other == rest && i < j));
    }
    for (int off = 0; off + Tile <= counts[j]; off += Tile) part.tiles[full++] = make_int4(e, start + off, Tile, 0);
    if (rest) part.tiles[last] = make_int4(e, start + counts[j] - rest, rest, 0);
    if (e == E-1) {
      part.ntiles = tile + (counts[j] + Tile - 1) / Tile;
      part.hits = start + counts[j];
    }
#else
    for (int off = 0; off < counts[j]; off += Tile)
      part.tiles[tile++] = make_int4(e, start+off, min(Tile, counts[j]-off), 0);
    if (e == E-1) {
      part.ntiles = tile;
      part.hits = start + counts[j];
    }
#endif
  }
  __syncthreads();
  for (int s = t; s < slots; s += blockDim.x) {
    int e = local[ids[s]];
    if (e < 0) continue;
    int p = wave[s / (Bucket * TOP)];
    int r = atomicAdd(&cursor[p * E + e], 1);
    plan->inverse[s] = r;
    plan->part[p].route[r] = s;
    plan->part[p].expert[r] = e;
  }
}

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

__device__ __forceinline__ half2 halves(uint32_t bits) {
  half2 h;
  *reinterpret_cast<uint32_t*>(&h) = bits;
  return h;
}

// {sum0 * k + b, sum1 * k + b}, each rounded once, as mul1_2 gives it. The first fma leaves b itself in the upper half
// (sum0 * 0 + b), the second leaves the finished lower half (sum1 * 0 + value). Exact for all 1,021 byte sums: every
// sum is finite and no value is a negative zero (check_tricks.py).
__device__ __forceinline__ uint32_t pair(uint32_t sum0, uint32_t sum1) {
  const half h0 = __ushort_as_half(static_cast<uint16_t>(sum0)), h1 = __ushort_as_half(static_cast<uint16_t>(sum1));
  const half2 low = __hfma2(__half2half2(h0), halves(0x00001eeeu), halves(0xc931c931u));
  const half2 both = __hfma2(__half2half2(h1), halves(0x1eee0000u), low);
  return *reinterpret_cast<const uint32_t*>(&both);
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
// are multiples of 128, so `offset >= width` is warp-uniform and a warp past the
// end exits whole (no shuffle with missing lanes).
__device__ __forceinline__ int glue_offset() {
  return (blockIdx.x * kGlueWarps + (threadIdx.x >> 5)) * 128 +
         (threadIdx.x & 31) * 4;
}

__host__ __device__ constexpr int glue_blocks(int width) {
  return (width / 128 + kGlueWarps - 1) / kGlueWarps;
}

__global__ void transform(const Piece* part, const half* x, const half* scale,
                          half* result) {
  int o = glue_offset();
  for (int r = blockIdx.y; r < part->hits; r += gridDim.y) {
    float v[4], g[4];
    load4h(x + (part->route[r]/TOP) * H + o, v);
    load4h(scale + part->expert[r] * PITCH + o, g);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= g[i];
    fwht128(v);
    store_mma(result + r * H + o, v);
  }
}

// Retain the base kernel, including the runtime limit and split argument.
// Specializing its final FWHT changed compiler contraction on SM70.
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
  store_mma(out + static_cast<int64_t>(s) * n + o, g);
}

__global__ void finish(const Plan* plan, int p, const float* down,
                       const float* prob, const half* sv, half* result) {
  int o = glue_offset();
  for (int t = plan->first[p] + blockIdx.y; t < plan->first[p+1]; t += gridDim.y) {
    float acc[4] = {};
    for (int j = 0; j < TOP; ++j) {
      int s = t * TOP + j, r = plan->inverse[s];
      if (r < 0) continue;
      float4 a = *reinterpret_cast<const float4*>(down + r*H + o);
      float v[4] = {0.f+a.x, 0.f+a.y, 0.f+a.z, 0.f+a.w}, scale[4];
      fwht128(v);
      load4h(sv + plan->part[p].expert[r]*PITCH + o, scale);
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] += prob[s] * v[i] * scale[i];
    }
    store4h(result + t*H + o, acc);
  }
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

// The weights of one group of 16 K positions, four MMA steps.
template <int B>
__device__ __forceinline__ void unpack(const uint32_t (&w)[B + 1], int high, uint32_t (&b)[4][2]) {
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
}

// Four steps of `Sums` groups of eight rows from group g on. The sums take turns, so that a product does not wait for the
// one before it; the order within each sum stays. Rows past the tile's last one read what lies in the panel; their sums
// are never stored.
template <int g, int Sums>
__device__ __forceinline__ void steps(const uint4 (*a)[5], int row, int u, const uint32_t (&b)[4][2],
                                      float (&sum)[Tile / 8][8]) {
  uint4 part[Sums][2];
#pragma unroll
  for (int s = 0; s < Sums; ++s) part[s][0] = a[8 * (g + s) + row][2 * u], part[s][1] = a[8 * (g + s) + row][2 * u + 1];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int s = 0; s < Sums; ++s) {
      const uint4 v = part[s][j / 2];
      const uint32_t av[2] = {j % 2 ? v.z : v.x, j % 2 ? v.w : v.y};
      mma884(sum[g + s], av, b[j]);
    }
  }
}

template <int g>
__device__ __forceinline__ void multiply(const uint4 (*a)[5], int row, int rows, int u, const uint32_t (&b)[4][2],
                                         float (&sum)[Tile / 8][8]) {
  if constexpr (g < Tile / 8) {
    if (rows > 8 * g + 8) {
      steps<g, 2>(a, row, u, b, sum);
      multiply<g + 2>(a, row, rows, u, b, sum);
    } else if (rows > 8 * g) {
      steps<g, 1>(a, row, u, b, sum);
    }
  }
}

// Double-buffer K=32. All warps use one input panel and own disjoint
// columns. A lane decodes its column once for up to eight groups of eight.
// No barrier depends on the length of the final panel.
template <int B>
__device__ __forceinline__ void panel(const uint32_t* tr, const half* x, float* out, int rows, int k, int n,
                                      uint4 (&a)[2][Tile][5]) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int row = (lane & 3) + (lane >> 4) * 4;
  const int column = blockIdx.x * 32 * Warps + (tid >> 5) * 32;
  const int t = (lane >> 3) & 1, high = (lane >> 2) & 1;
  const int before = (row + 7) & 7, source = (lane & 12) | ((before & 4) << 2) | (before & 3);
  constexpr int Groups = Tile / 8;
  float sum[Groups][8] = {};
  uint32_t code[2][B + 1];
  uint4 act[Staged];
  const uint32_t* c = tr + (column / 32) * k * B + (t * 8 + row) * B;
  const uint4* in = reinterpret_cast<const uint4*>(x) + (tid >> 2) * (k / 8) + (tid & 3);
  const int mine = tid >> 2, next = 8 * Warps * (k / 8);
  auto fetch = [&]() {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint32_t* p = c + u * 16 * B;
      if constexpr (B == 4) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
        code[u][1] = v.x, code[u][2] = v.y, code[u][3] = v.z, code[u][4] = v.w;
      } else if constexpr (B == 2) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
        code[u][1] = v.x, code[u][2] = v.y;
      } else {
#pragma unroll
        for (int i = 0; i < B; ++i) code[u][i + 1] = __ldg(p + i);
      }
    }
#pragma unroll
    for (int i = 0; i < Staged; ++i)
      if (mine + i * 8 * Warps < rows) act[i] = __ldg(in + i * next);
    c += 32 * B;
    in += 4;
  };
#pragma unroll
  for (int i = 0; i < Staged; ++i) act[i] = make_uint4(0, 0, 0, 0);
  fetch();
  int buf = 0;
#pragma unroll 1
  for (int left = k / 32 - 1; left >= 0; --left) {
#pragma unroll
    for (int i = 0; i < Staged; ++i)
      if (mine + i * 8 * Warps < rows) a[buf][mine + i * 8 * Warps][tid & 3] = act[i];
    __syncthreads();
    uint32_t w[2][B + 1];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
#pragma unroll
      for (int j = 1; j <= B; ++j) w[u][j] = code[u][j];
      w[u][0] = __shfl_sync(0xffffffffu, w[u][B], source);
    }
    if (left) fetch();
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      uint32_t b[4][2];
      unpack<B>(w[u], high, b);
      multiply<0>(a[buf], row, rows, u, b, sum);
    }
    buf ^= 1;
  }
#pragma unroll
  for (int g = 0; g < Groups; ++g) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      int r = 8 * g + (lane & 1) + (i & 2) + (lane >> 4) * 4;
      int c = column + 8 * ((lane >> 2) & 3) + (i & 4) + (lane & 2);
      if (r < rows) *reinterpret_cast<float2*>(out + r * n + c) = make_float2(sum[g][i], sum[g][i + 1]);
    }
  }
}

__global__ void __launch_bounds__(32 * Warps, 16 / Warps) project(
    const Piece* part, const uint32_t* tr, const int64_t* offsets, const int* bits,
    const half* x, float* y, int k, int n) {
  if (blockIdx.y >= part->ntiles) return;
  int4 tile = part->tiles[blockIdx.y];
  __shared__ uint4 a[2][Tile][5];
  tr += offsets[tile.x];
  x += tile.y * k;
  y += tile.y * n;
  switch (bits[tile.x]) {
    case 2: panel<2>(tr,x,y,tile.z,k,n,a); break;
    case 3: panel<3>(tr,x,y,tile.z,k,n,a); break;
    case 4: panel<4>(tr,x,y,tile.z,k,n,a); break;
    case 5: panel<5>(tr,x,y,tile.z,k,n,a); break;
    default: asm volatile("trap;");
  }
}

#ifdef EXL3_WIDE  // exl3_wide.so
// wide: one warp owns 64 columns for 32, so every product input read from shared memory serves two products. Shared
// memory was the wall of a full chunk: at 32 columns a warp it has to deliver 128 bytes a cycle, all it has, while the tensor
// core is busy. A lane then holds 128 sums, eight warps fill a unit's registers, and four of them share a panel of 256 columns.
constexpr int Wide = 4;

// One uint4 (8 K positions, two steps) of `Sums` groups from group g on, for both halves of the columns. All sums take turns.
template <int g, int Sums, int half>
__device__ __forceinline__ void wide_steps(const uint4 (*a)[5], int row, const uint32_t (&b)[2][4][2], float (&sum)[2][Tile / 8][8]) {
  uint4 part[Sums];
#pragma unroll
  for (int s = 0; s < Sums; ++s) part[s] = a[8 * (g + s) + row][half];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int z = 0; z < 2; ++z) {
#pragma unroll
      for (int s = 0; s < Sums; ++s) {
        const uint32_t av[2] = {j ? part[s].z : part[s].x, j ? part[s].w : part[s].y};
        mma884(sum[z][g + s], av, b[z][2 * half + j]);
      }
    }
  }
}

template <int g, int Sums>
__device__ __forceinline__ void wide_group(const uint4 (*a)[5], int row, const uint32_t (&b)[2][4][2], float (&sum)[2][Tile / 8][8]) {
  wide_steps<g, Sums, 0>(a, row, b, sum);
  wide_steps<g, Sums, 1>(a, row, b, sum);
}

template <int g>
__device__ __forceinline__ void wide_multiply(const uint4 (*a)[5], int row, int rows, const uint32_t (&b)[2][4][2],
                                              float (&sum)[2][Tile / 8][8]) {
  if constexpr (g < Tile / 8) {
    if (rows > 8 * g + 24) {
      wide_group<g, 4>(a, row, b, sum);
      wide_multiply<g + 4>(a, row, rows, b, sum);
    } else if (rows > 8 * g + 16) {
      wide_group<g, 3>(a, row, b, sum);
    } else if (rows > 8 * g + 8) {
      wide_group<g, 2>(a, row, b, sum);
    } else if (8 * g < rows) {
      wide_group<g, 1>(a, row, b, sum);
    }
  }
}

template <int B>
__device__ __forceinline__ void load_code(const uint32_t* p, uint32_t (&w)[B + 1]) {
  if constexpr (B == 4) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
    w[1] = v.x, w[2] = v.y, w[3] = v.z, w[4] = v.w;
  } else if constexpr (B == 2) {
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
    w[1] = v.x, w[2] = v.y;
  } else {
#pragma unroll
    for (int i = 0; i < B; ++i) w[i + 1] = __ldg(p + i);
  }
}

template <int B>
__device__ __forceinline__ void wide_panel(const uint32_t* tr, const half* x, float* out, int rows, int k, int n,
                                           uint4 (&a)[2][Tile][5]) {
  constexpr int Lead = 8 * Wide, In = Tile / Lead;  // rows apart of the two input pieces a lane brings
  const int tid = threadIdx.x, lane = tid & 31;
  const int row = (lane & 3) + (lane >> 4) * 4;
  const int column = blockIdx.x * 64 * Wide + (tid >> 5) * 64;
  const int t = (lane >> 3) & 1, high = (lane >> 2) & 1;
  const int before = (row + 7) & 7, neighbour = (before & 3) | (lane & 12) | ((before & 4) << 2);
  float sum[2][Tile / 8][8] = {};
  uint32_t code[2][2][B + 1];  // half of the columns, group of 16 K positions
  uint4 got[In];
  const uint32_t* c = tr + (column / 32) * k * B + (t * 8 + row) * B;
  const uint4* in = reinterpret_cast<const uint4*>(x) + (tid >> 2) * (k / 8) + (tid & 3);
  const int mine = tid >> 2, next = Lead * (k / 8);
  auto bring = [&]() {
#pragma unroll
    for (int z = 0; z < 2; ++z) {
#pragma unroll
      for (int u = 0; u < 2; ++u) load_code<B>(c + z * k * B + u * 16 * B, code[z][u]);
    }
#pragma unroll
    for (int i = 0; i < In; ++i)
      if (mine + i * Lead < rows) got[i] = __ldg(in + i * next);
    c += 32 * B;
    in += 4;
  };
#pragma unroll
  for (int i = 0; i < In; ++i) got[i] = make_uint4(0, 0, 0, 0);
  bring();
  int buf = 0;
#pragma unroll 1
  for (int left = k / 32 - 1; left >= 0; --left) {
#pragma unroll
    for (int i = 0; i < In; ++i)
      if (mine + i * Lead < rows) a[buf][mine + i * Lead][tid & 3] = got[i];
    __syncthreads();
    uint32_t w[2][2][B + 1];
#pragma unroll
    for (int z = 0; z < 2; ++z)
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int j = 1; j <= B; ++j) w[z][u][j] = code[z][u][j];
    if (left) bring();
    const uint4(*from)[5] = a[buf];
#pragma unroll 1
    for (int u = 0; u < 2; ++u) {
      uint32_t b[2][4][2];
#pragma unroll
      for (int z = 0; z < 2; ++z) {
        w[z][0][0] = __shfl_sync(0xffffffffu, w[z][0][B], neighbour);
        unpack<B>(w[z][0], high, b[z]);
#pragma unroll
        for (int j = 1; j <= B; ++j) w[z][0][j] = w[z][1][j];
      }
      wide_multiply<0>(from, row, rows, b, sum);
      from = reinterpret_cast<const uint4(*)[5]>(&from[0][2]);
    }
    buf ^= 1;
  }
#pragma unroll
  for (int z = 0; z < 2; ++z) {
#pragma unroll
    for (int g = 0; g < Tile / 8; ++g) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int r = 8 * g + (lane & 1) + (i & 2) + (lane >> 4) * 4;
        const int col = column + 32 * z + 8 * ((lane >> 2) & 3) + (i & 4) + (lane & 2);
        if (rows > r) *reinterpret_cast<float2*>(out + r * n + col) = make_float2(sum[z][g][i], sum[z][g][i + 1]);
      }
    }
  }
}

__global__ void __launch_bounds__(32 * Wide, 8 / Wide) project_wide(
    const Piece* part, const uint32_t* tr, const int64_t* offsets, const int* bits,
    const half* x, float* y, int k, int n) {
  if (blockIdx.y >= part->ntiles) return;
  int4 tile = part->tiles[blockIdx.y];
  __shared__ uint4 a[2][Tile][5];
  tr += offsets[tile.x];
  x += tile.y * k;
  y += tile.y * n;
  switch (bits[tile.x]) {
    case 2: wide_panel<2>(tr,x,y,tile.z,k,n,a); break;
    case 3: wide_panel<3>(tr,x,y,tile.z,k,n,a); break;
    case 4: wide_panel<4>(tr,x,y,tile.z,k,n,a); break;
    case 5: wide_panel<5>(tr,x,y,tile.z,k,n,a); break;
    default: asm volatile("trap;");
  }
}

#endif

}  // namespace

#ifdef EXL3_WIDE
#ifndef EXL3_WIDE_ROWS
#define EXL3_WIDE_ROWS 1024
#endif
extern "C" int exl3_wide_rows;
int exl3_wide_rows = EXL3_WIDE_ROWS;  // from this many rows on; a timing sets it
#endif

// ``held``: the places of a matrix's scales, all of E or only as many as the card has experts (VLLM_V41_EXL3_HELD).
extern "C" int exl3_run_held(cudaStream_t stream, const uint32_t* tr, const half* scales,
                             const int64_t* off, const int* bits, const int* local,
                             const half* x, const int* ids, const float* weights,
                             half* out, uint8_t* scratch, int capacity, int tokens, int held) {
  if (tokens < 7 || tokens > MaxRows || capacity < 24 || capacity > 1024 || held < 1 || held > E)
    return cudaErrorInvalidValue;
  auto* plan = reinterpret_cast<Plan*>(scratch);
  // Reduced-capacity probes can use smaller batches with the same plan.
  int limit = capacity >= 192 ? 4 * capacity : capacity;
  for (int start = 0; start < tokens; start += limit) {
    int n = min(limit,tokens-start);
    int space = min(n*TOP,9*capacity);
    int stride = n*TOP <= space ? n*TOP : space - Bucket*TOP;
    int pieces = (n*TOP + stride - 1) / stride;
    if (pieces > Pieces) return cudaErrorInvalidValue;
    int tiles = min(space,E + (space-1)/Tile);
    group_rows<<<1,256,0,stream>>>(ids+start*TOP,local,n,stride,pieces,space,plan);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
    half* input = reinterpret_cast<half*>(scratch + IndexBytes);
    float* gate = reinterpret_cast<float*>(input + space*H);
    float* up = gate + space*I;
    half* mid = input;
    float* down = reinterpret_cast<float*>(mid + space*I);
    for (int p=0; p<pieces; ++p) {
      Piece* piece = &plan->part[p];
      for (int j=0; j<2; ++j) {
        transform<<<dim3(glue_blocks(H),min(space,512)),128,0,stream>>>(
            piece,x+start*H,scales+j*held*PITCH,input);
#ifdef EXL3_WIDE
        if (tokens >= exl3_wide_rows)
          project_wide<<<dim3(I/(64*Wide),tiles),32*Wide,0,stream>>>(
              piece,tr,off+j*E,bits,input,j?up:gate,H,I);
        else
#endif
        project<<<dim3(I/(32*Warps),tiles),32*Warps,0,stream>>>(
            piece,tr,off+j*E,bits,input,j?up:gate,H,I);
      }
      exl3_mid_kernel<<<dim3(glue_blocks(I),space),128,0,stream>>>(
          gate,up,piece->expert,scales+H,scales+held*PITCH+H,scales+2*held*PITCH,
          mid,I,10.f,1,space);
#ifdef EXL3_WIDE
      if (tokens >= exl3_wide_rows)
        project_wide<<<dim3(H/(64*Wide),tiles),32*Wide,0,stream>>>(
            piece,tr,off+2*E,bits+E,mid,down,I,H);
      else
#endif
      project<<<dim3(H/(32*Warps),tiles),32*Warps,0,stream>>>(
          piece,tr,off+2*E,bits+E,mid,down,I,H);
      finish<<<dim3(glue_blocks(H),min(n,512)),128,0,stream>>>(
          plan,p,down,weights+start*TOP,scales+2*held*PITCH+I,out+start*H);
      if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
    }
  }
  return cudaSuccess;
}

extern "C" int exl3_run(cudaStream_t stream, const uint32_t* tr, const half* scales,
                        const int64_t* off, const int* bits, const int* local,
                        const half* x, const int* ids, const float* weights,
                        half* out, uint8_t* scratch, int capacity, int tokens) {
  return exl3_run_held(stream, tr, scales, off, bits, local, x, ids, weights, out, scratch, capacity, tokens, E);
}
