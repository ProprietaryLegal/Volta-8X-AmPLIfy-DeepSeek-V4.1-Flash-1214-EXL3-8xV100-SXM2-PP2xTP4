// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// exl3_prompt.cu with its second shape, tiles of up to 128 rows, for exl3_split_prompt.cu only: that
// form of exl3_prompt.cu may be dropped. When it is in the head, include exl3_prompt.cu in place of this file, and check the machine code.
//
// Derived from Rivet Philbot, philbert440/deepseek-v4.1-v100 ds41-1214-opt 62af69d4247c154f0e2e970c861717e04a28bbd6,
// csrc/sm70_turbomind/ops/exl3_moe_sm70.cu (1Cat #1102 / #1243), by way of exl3_panel.cu.
//
// exl3_prompt.so (VLLM_V41_EXL3_PROMPT): the routed experts of a prompt chunk or turn, EXL3 and native, in seven launches. The words
// are those of exl3_panel.so, exl3_native_rows and exl3_native_add: the same products, sums, order and roundings, the fused ones
// written out as the machine code of exl3_panel has them. New is how the work is cut:
//  - one plan for both kinds, by 1,024 threads; no launch walks over places that hold no hit;
//  - gate's and up's input from one read of the rows;
//  - a block makes gate and up of 256 columns, half of its warps each, then their transforms and the activation through its shared
//    memory: 36,864 bytes a hit are neither written nor read again;
//  - a program for every number of groups of eight rows, in which the weights of the next 16 K positions are made between the
//    products of these; a byte sum is a VABSDIFF4, which does not hold up the tensor core as IDP.4A does;
//  - 80 blocks, one a unit, take the tiles from a list, the largest first;
//  - the hits of a token and its native rows are added in one launch, from native rows that lie close together.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "native_prompt.cuh"

namespace {
constexpr int H = 5120, I = 2304, E = 96, TOP = 6, PITCH = H + I;
constexpr int MaxRows = 4096, MaxRoutes = MaxRows * TOP, Bucket = 32, Pieces = 3;
constexpr int TallFrom = 1536;  // tokens from which on tiles have up to 128 rows
constexpr int IndexBytes = 1 << 20;
constexpr int64_t SlotBytes = 4 * H + 10 * I;  // the workspace holds capacity * TOP of these behind the index
constexpr int64_t HitBytes = 4 * H + 2 * I;    // gate's and up's input, in their place the down sums; and the activation
constexpr int64_t RowBytes = 2 * H;            // a native route's row
constexpr int MaxSlots = 1024 * TOP * SlotBytes / HitBytes;
// Of 24 C routes of C = capacity (N native, h hits of this card), 24 C - h >= N. What the native rows leave holds
// S >= (24 C (SlotBytes / 4 - RowBytes) + h RowBytes) / HitBytes hits; a piece takes S less one bucket. Three pieces hold all h while
// 3 (S - 192) >= h; `cut` traps if not. Hits that fit at once are one piece, which the host knows beforehand where every route would fit.
static_assert(3 * RowBytes > HitBytes && SlotBytes / 4 > RowBytes);

struct Cut {
  int expert, first, rows, pad;  // first: a hit's number in its piece
};
struct Plan {
  int64_t area;           // bytes from the workspace's start to the hits' buffers
  int slots, native;      // hits a piece has room for; native routes
  int token[Pieces + 1];  // a piece's first token
  int hit[Pieces + 1];    // and its first hit
  int tiles[Pieces], next[Pieces][2];
  Cut cut[Pieces][E + MaxSlots / 64];
  int route[MaxRoutes], expert[MaxRoutes];  // of a hit
  int where[MaxRoutes];                     // of a route: its hit's number in its piece; -1 elsewhere; -2 - n: native row n
  int order[MaxRoutes];                     // of the native rows
  native_prompt::Work work;
};
static_assert(sizeof(Plan) <= IndexBytes);

// Two shapes of the EXL3 products; a unit's registers hold either. A chunk has experts with many rows: up to 128 of them share one
// decoding of the weights, 128 sums a lane, eight warps. A turn's few rows need more warps, or a unit waits for its loads.
template <bool Tall>
struct Shape {
  static constexpr int Tile = Tall ? 128 : 64, Warps = Tall ? 8 : 16, Threads = 32 * Warps;
};
template <int Tile>
using Panel = uint4[2][Tile][5];  // a tile's rows of 32 K positions, twice; one pad a row

// The hits by piece and expert, the tiles they make. A token's hits stay together, in buckets of 32 tokens: a piece ends with the bucket
// that begins before (p + 1) * (slots - 192) hits.
template <int Tile>
__device__ __forceinline__ void cut(const int* __restrict__ ids, const int* __restrict__ local, const int* __restrict__ slot, int count, int tokens, int64_t room, Plan* plan) {
  constexpr int Mine = MaxRoutes / 1024, Buckets = MaxRows / Bucket, Kinds = Pieces * E;
  __shared__ int size[Buckets], wave[Buckets], many[Kinds], cursor[Kinds], native;
  const int t = threadIdx.x, routes = tokens * TOP, buckets = (tokens + Bucket - 1) / Bucket;
  int key[Mine];
  int others = 0;
#pragma unroll
  for (int u = 0; u < Mine; ++u) {
    const int s = u * 1024 + t;
    key[u] = s < routes ? ids[s] : -1;
  }
#pragma unroll
  for (int u = 0; u < Mine; ++u) {
    const int id = key[u], s = u * 1024 + t;
    if (id >= 384) asm volatile("trap;");
    if (id < 0) continue;
    key[u] = local[id];
    if (key[u] >= 0) continue;
    if (count && slot[id] < count)
      ++others;
    else
      plan->where[s] = -1;
  }
  if (t < Buckets) size[t] = 0;
  if (t < Kinds) many[t] = 0;
  if (!t) native = 0;
  __syncthreads();
  if (others) atomicAdd(&native, others);
#pragma unroll
  for (int u = 0; u < Mine; ++u)
    if (key[u] >= 0) atomicAdd(&size[(u * 1024 + t) / (Bucket * TOP)], 1);
  __syncthreads();
  const int64_t rows = (native * RowBytes + 255) / 256 * 256;
  const int slots = min((room - rows) / HitBytes, static_cast<int64_t>(MaxSlots));
  if (t < buckets) {
    int before = 0, all = 0;
    for (int b = 0; b < buckets; ++b) {
      if (b < t) before += size[b];
      all += size[b];
    }
    wave[t] = 0;
    if (all > slots) {
      if (slots <= Bucket * TOP) asm volatile("trap;");
      wave[t] = before / (slots - Bucket * TOP);
      if (wave[t] >= Pieces) asm volatile("trap;");
    }
  }
  if (t <= Pieces) plan->token[t] = t ? tokens : 0;
  __syncthreads();
  if (t && t < buckets && wave[t] != wave[t - 1])
    for (int p = wave[t - 1] + 1; p <= wave[t]; ++p) plan->token[p] = t * Bucket;
#pragma unroll
  for (int u = 0; u < Mine; ++u)
    if (key[u] >= 0) atomicAdd(&many[wave[(u * 1024 + t) / (Bucket * TOP)] * E + key[u]], 1);
  __syncthreads();
  // Tiles by their number of groups of eight rows, most first; full ones are cut from the front of an expert's hits.
  if (t < Kinds) {
    auto last = [](int n) { return (n % Tile + 7) / 8; };  // groups in the last tile, 0: none
    auto full = [&](int n) { return n / Tile + (last(n) == Tile / 8); };
    const int p = t / E, n = many[t], mine = last(n), whole = n / Tile;
    int start = 0, before = 0, larger = 0, same = 0, all = 0, tiles = 0;
    for (int k = p * E; k < p * E + E; ++k) {
      const int c = last(many[k]);
      if (k < t) start += many[k], before += full(many[k]), same += c == mine;
      larger += c > mine && c < Tile / 8;
      all += full(many[k]);
      tiles += many[k] / Tile + (c > 0);
    }
    for (int i = 0; i < whole; ++i) plan->cut[p][before + i] = {t % E, start + i * Tile, Tile, 0};
    if (mine) plan->cut[p][mine == Tile / 8 ? before + whole : all + larger + same] = {t % E, start + whole * Tile, n % Tile, 0};
    cursor[t] = start;
    if (t % E == 0) plan->tiles[p] = tiles, plan->next[p][0] = plan->next[p][1] = 0;
  }
  if (t <= Pieces) {
    int hits = 0;
    for (int k = 0; k < t * E; ++k) hits += many[k];
    plan->hit[t] = hits;
  }
  if (!t) plan->area = IndexBytes + rows, plan->slots = slots, plan->native = native;
  __syncthreads();
  int piece[Mine];
#pragma unroll
  for (int u = 0; u < Mine; ++u) {
    const int s = u * 1024 + t;
    piece[u] = key[u] >= 0 ? wave[s / (Bucket * TOP)] : 0;
    if (key[u] < 0) continue;
    const int r = atomicAdd(&cursor[piece[u] * E + key[u]], 1), at = plan->hit[piece[u]] + r;
    plan->where[s] = r;
    plan->route[at] = s;
    plan->expert[at] = key[u];
  }
}

// Block 0 plans the hits, block 1 the native routes.
template <bool Tall>
__global__ void __launch_bounds__(1024) plans(const int* __restrict__ ids, const int* __restrict__ local, const int* __restrict__ slot, int count, int tokens, int64_t room, Plan* plan) {
  if (blockIdx.x)
    native_prompt::sort_routes(ids, slot, count, tokens * TOP, &plan->work, plan->order, plan->where);
  else
    cut<Shape<Tall>::Tile>(ids, local, slot, count, tokens, room, plan);
}

__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1, const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b[0]), "r"(b[1]));
}

// exllamav3's mul1 codebook (exllamav3_ext/quant/codebook.cuh, decode_mul1_product_2): the four bytes of state * 0x83DCD12D added to
// 0x6400 (1024.0), then one FP16 fma with 1/147.7 and -10.39.
__device__ __forceinline__ uint32_t mul1_sum(uint32_t state) {
  uint32_t sum;
  asm("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(sum) : "r"(state * 0x83DCD12Du), "r"(0), "r"(0x6400));
  return sum;
}

__device__ __forceinline__ half2 halves(uint32_t bits) {
  half2 h;
  *reinterpret_cast<uint32_t*>(&h) = bits;
  return h;
}

// {sum0 * k + b, sum1 * k + b}, each rounded once.
__device__ __forceinline__ uint32_t pair(uint32_t sum0, uint32_t sum1) {
  const half2 v = __hfma2(halves(sum1 * 65536u + sum0), halves(0x1eee1eeeu), halves(0xc931c931u));
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void load4h(const half* p, float (&v)[4]) {
  const uint2 r = *reinterpret_cast<const uint2*>(p);
  const float2 f0 = __half22float2(halves(r.x)), f1 = __half22float2(halves(r.y));
  v[0] = f0.x, v[1] = f0.y, v[2] = f1.x, v[3] = f1.y;
}

__device__ __forceinline__ uint2 rounded(const float (&v)[4]) {
  const half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
  return {*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)};
}

// Half pairs 0,4,1,5,2,6,3,7 of each 16 values: after a vector read each pair of registers is an A fragment.
__device__ __forceinline__ void store_mma(half* p, const float (&v)[4]) {
  const uint2 r = rounded(v);
  const int lane = threadIdx.x & 3;
  uint32_t* dest = reinterpret_cast<uint32_t*>(p - 4 * lane);
  dest[(lane & 1) * 4 + (lane >> 1)] = r.x;
  dest[(lane & 1) * 4 + (lane >> 1) + 2] = r.y;
}

// The rest of the transform after its first sums.
__device__ __forceinline__ void butterflies(float (&v)[4]) {
  const int lane = threadIdx.x & 31;
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = __fadd_rn(a, c);
  v[1] = __fadd_rn(b, d);
  v[2] = __fsub_rn(a, c);
  v[3] = __fsub_rn(b, d);
#pragma unroll
  for (int dl = 1; dl < 32; dl <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = __shfl_xor_sync(0xffffffffu, v[i], dl);
      v[i] = __fadd_rn(o, (lane & dl) ? -v[i] : v[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(v[i], 0.08838834764831845f);  // 1 / sqrt(128)
}

// 128-point Walsh-Hadamard (Sylvester order) in registers, lane l holds elements 4 l .. 4 l + 3.
__device__ __forceinline__ void fwht128(float (&v)[4]) {
  const float a = __fadd_rn(v[0], v[1]), b = __fsub_rn(v[0], v[1]), c = __fadd_rn(v[2], v[3]), d = __fsub_rn(v[2], v[3]);
  v[0] = a, v[1] = b, v[2] = c, v[3] = d;
  butterflies(v);
}

// Of v[i] * by[i], the first sums fused as the serving kernels' machine code has them: v0 * by0 exact, v1 * by1 rounded.
__device__ __forceinline__ void fwht128(float (&v)[4], const float (&by)[4]) {
  const float p = __fmul_rn(v[1], by[1]), q = __fmul_rn(v[3], by[3]);
  const float a = __fmaf_rn(v[0], by[0], p), b = __fmaf_rn(v[0], by[0], -p), c = __fmaf_rn(v[2], by[2], q), d = __fmaf_rn(v[2], by[2], -q);
  v[0] = a, v[1] = b, v[2] = c, v[3] = d;
  butterflies(v);
}

// The hits' rows, scaled and transformed, for gate and for up. A warp takes 128 values, a block 512, the blocks take turns.
__global__ void __launch_bounds__(128, 8) inputs(const Plan* __restrict__ plan, int p, const half* __restrict__ x, const half* __restrict__ scales, char* __restrict__ work) {
  constexpr int Parts = H / 512;
  const int o = threadIdx.x * 4, begin = plan->hit[p], items = (plan->hit[p + 1] - begin) * Parts;
  half* out = reinterpret_cast<half*>(work + plan->area);
  const int64_t up = static_cast<int64_t>(plan->slots) * H;
  for (int i = blockIdx.x; i < items; i += gridDim.x) {
    const int r = i / Parts, at = i % Parts * 512 + o;
    const half* scale = scales + plan->expert[begin + r] * PITCH + at;
    float row[4], v[4], by[4];
    load4h(x + static_cast<int64_t>(plan->route[begin + r] / TOP) * H + at, row);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      load4h(scale + j * E * PITCH, by);
#pragma unroll
      for (int k = 0; k < 4; ++k) v[k] = row[k];
      fwht128(v, by);
      store_mma(out + j * up + static_cast<int64_t>(r) * H + at, v);
    }
  }
}

// Width B, four successive states. Their union is 16+3B <= 31 bits.
// Index in the group of 32 positions, in the publisher's MSB-first order.
// w[0] is the previous word on the 16x16 ring, w[1..B] the group's B words.
template <int B, int U>
__device__ __forceinline__ uint32_t window(const uint32_t (&w)[B + 1], int high) {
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

// The weights of one group of 16 K positions, a step (four K positions) at a time. Whole: from words turned once for all four steps.
template <int B, bool Whole = B == 2 || B == 4>
struct Weights {
  static constexpr int Turns = B == 2 ? 4 : 2;  // at 4 bits k and k + 2 share their words
  uint32_t s[Whole ? Turns : 1][B + 1];
  int high;
  __device__ __forceinline__ Weights(const uint32_t (&w)[B + 1], int high) : high(high) {
    if constexpr (Whole) {
      const int half = high ? 0 : 4 * B;
#pragma unroll
      for (int k = 0; k < Turns; ++k) {
#pragma unroll
        for (int j = 0; j < B; ++j) s[k][j] = __funnelshift_rc(w[j + 1], w[j], half + Bits<B>::turn(k));
      }
    } else {
#pragma unroll
      for (int j = 0; j <= B; ++j) s[0][j] = w[j];
    }
  }
  template <int U>
  __device__ __forceinline__ void step(uint32_t (&b)[2]) const {
    if constexpr (Whole) {
      b[0] = pair(mul1_sum(pick<Bits<B>::end(0, U)>(s[0])), mul1_sum(pick<Bits<B>::end(1, U)>(s[1])));
      b[1] = pair(mul1_sum(pick<Bits<B>::end(2, U)>(s[2 % Turns])), mul1_sum(pick<Bits<B>::end(3, U)>(s[3 % Turns])));
    } else {
      const uint32_t v = window<B, U>(s[0], high);
#pragma unroll
      for (int i = 0; i < 2; ++i)
        b[i] = pair(mul1_sum((v >> ((3 - 2 * i) * B)) & 0xffffu), mul1_sum((v >> ((2 - 2 * i) * B)) & 0xffffu));
    }
  }
};

// Read afresh by each piece of work: were it threadIdx.x, the compiler would work out all that hangs on it once, before the loop over
// the items, and the products would lack the registers it then keeps.
__device__ __forceinline__ int thread() {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}

// The sums of a warp's 32 columns and 8 G rows. A lane decodes its column once for all rows. While the products of one group of 16 K
// positions run, the weights of the next are made: the loop has no branch, so that the compiler puts integer instructions between the
// steps of the tensor core. `t`: the thread's number among the `Sharing` that share the panel; four of them bring a row's 32 K
// positions, the first ones where there are more than that, each several rows where there are fewer.
template <int B, int G, int Sharing, int Tile>
__device__ __forceinline__ void multiply(const uint32_t* __restrict__ c, const uint4* __restrict__ in, int rows, int k, int t, Panel<Tile>& a, float (&sum)[G][8]) {
  constexpr int Lead = Sharing / 4, In = Lead < Tile ? Tile / Lead : 1;  // rows apart of the In pieces a lane brings
  const int lane = t & 31, row = (lane & 3) + (lane >> 4) * 4, high = (lane >> 2) & 1;
  const int before = (row + 7) & 7, source = (lane & 12) | ((before & 4) << 2) | (before & 3);
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < 8; ++i) sum[g][i] = 0.f;
  c += (((lane >> 3) & 1) * 8 + row) * B;
  const int mine = t >> 2;
  in += mine * (k / 8) + (t & 3);
  uint32_t code[2][B + 1];  // of group 2 r and 2 r + 1; loaded one or two groups before their use
  uint4 act[In];
  bool brings[In];
#pragma unroll
  for (int i = 0; i < In; ++i) act[i] = make_uint4(0, 0, 0, 0), brings[i] = mine + i * Lead < rows;
  auto bring = [&] {
#pragma unroll
    for (int i = 0; i < In; ++i)
      if (brings[i]) act[i] = __ldg(in + i * (Lead * (k / 8)));
  };
  auto load = [&](uint32_t (&w)[B + 1], const uint32_t* p) {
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
  };
  // The products of 16 K positions with weights b, and beside them the weights of the next 16 from their code.
  auto phase = [&](const uint4* p, const uint32_t (&b)[4][2], const Weights<B>& next, uint32_t (&made)[4][2]) {
    int m = 0;
#pragma unroll
    for (int g = 0; g < G; g += 2) {
      const int two = g + 1 < G ? 2 : 1;
#pragma unroll
      for (int j = 0; j < 4; j += 2) {
        uint4 v[2];
#pragma unroll
        for (int s = 0; s < two; ++s) v[s] = p[5 * 8 * (g + s) + j / 2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
          for (int s = 0; s < two; ++s) {
            if (m == 0) next.template step<0>(made[0]);
            if (m == G) next.template step<1>(made[1]);
            if (m == 2 * G) next.template step<2>(made[2]);
            if (m == 3 * G) next.template step<3>(made[3]);
            ++m;
            mma884(sum[g + s], i ? v[s].z : v[s].x, i ? v[s].w : v[s].y, b[j + i]);
          }
        }
      }
    }
  };
  auto before_of = [&](uint32_t (&w)[B + 1]) { w[0] = __shfl_sync(0xffffffffu, w[B], source); };
  load(code[0], c);
  load(code[1], c + 16 * B);
  uint32_t b[2][4][2];
  {
    before_of(code[0]);
    const Weights<B, false> first(code[0], high);  // here the registers are short
    first.template step<0>(b[0][0]);
    first.template step<1>(b[0][1]);
    first.template step<2>(b[0][2]);
    first.template step<3>(b[0][3]);
  }
  bring();
  c += 32 * B;
  load(code[0], c);
  constexpr bool Long = Tile == 64 && G > 6;  // then one group's products cover the time a load takes, and the registers are needed
#pragma unroll 1
  for (int left = k / 32 - 1; left >= 0; --left) {
#pragma unroll
    for (int i = 0; i < In; ++i)
      if (brings[i]) a[left & 1][mine + i * Lead][t & 3] = act[i];
    __syncthreads();
    in += left ? 4 : 0;
    bring();
    const uint4* p = &a[left & 1][row][0];
    before_of(code[1]);
    const Weights<B> odd(code[1], high);
    // Past the end the last groups are read again; what is made of them is never used.
    if (!Long) load(code[1], c + (left ? 16 * B : 0));
    phase(p, b[0], odd, b[1]);
    if (Long) load(code[1], c + (left ? 16 * B : 0));
    before_of(code[0]);
    const Weights<B> even(code[0], high);
    c += left > 1 ? 32 * B : 0;
    if (!Long) load(code[0], c);
    phase(p + 2, b[1], even, b[0]);
    if (Long) load(code[0], c);
  }
}

// What a block works on: a tile's strip of columns; part below 0: nothing is left.
struct Item {
  int expert, first, rows, part;
  int slots;  // hits the buffers have room for
};

// Gate and up of the same columns, half of the warps each, then the activation: eight rows at a time go through shared memory, a warp
// takes 128 columns of one row. libdevice's expf without its last step, as the serving kernel's.
template <class S, int B, int G>
__device__ __forceinline__ void wide_tile(const uint32_t* tr, const int64_t* offsets, const half* scales, half* input, const volatile Item& tile, Panel<S::Tile> (&stage)[2]) {
  constexpr int Half = S::Warps / 2, Columns = 32 * Half, Chunks = Columns / 128;
  const int t = thread(), lane = t & 31, j = unsigned(t) / Columns, w = unsigned(t) / 32 % Half;
  float sum[G][8];
  multiply<B, G, Columns, S::Tile>(tr + offsets[j * E + tile.expert] + static_cast<int64_t>(tile.part * Half + w) * H * B,
                 reinterpret_cast<const uint4*>(input + static_cast<int64_t>(j * tile.slots + tile.first) * H), tile.rows, H, t & (Columns - 1), stage[j], sum);
  __syncthreads();
  float* hand = reinterpret_cast<float*>(&stage[0][0][0][0]);  // [gate, up][8 rows][Columns]
  static_assert(sizeof(stage) >= 2 * 8 * Columns * sizeof(float) && S::Warps == 8 * Chunks);
  const int row = unsigned(t) / (32 * Chunks), chunk = unsigned(t) / 32 % Chunks, expert = tile.expert, rows = tile.rows, at = tile.part * Columns + chunk * 128 + lane * 4;
  half* out = input + static_cast<int64_t>(tile.slots) * 2 * H + static_cast<int64_t>(tile.first) * I + at;
  constexpr int At = G > 8 ? 2 : 1;  // groups in the program, one after the other
#pragma unroll 1
  for (int first = 0; first < G; first += At)
#pragma unroll
    for (int n = 0; n < At; ++n) {
      const int g = first + n;
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int r = (lane & 1) + (i & 2) + (lane >> 4) * 4, c = w * 32 + 8 * ((lane >> 2) & 3) + (i & 4) + (lane & 2);
        *reinterpret_cast<float2*>(hand + (j * 8 + r) * Columns + c) = make_float2(sum[n][i], sum[n][i + 1]);
      }
      // The next groups' sums move to the front: the loop is in the program once.
      if (n == At - 1)
#pragma unroll
        for (int m = 0; m + At < G; ++m)
#pragma unroll
          for (int i = 0; i < 8; ++i) sum[m][i] = sum[m + At][i];
      __syncthreads();
      float gate[4], v[4], by[4];
      {
        const float4 a = *reinterpret_cast<const float4*>(hand + row * Columns + chunk * 128 + lane * 4);
        const float4 b = *reinterpret_cast<const float4*>(hand + (8 + row) * Columns + chunk * 128 + lane * 4);
        gate[0] = a.x, gate[1] = a.y, gate[2] = a.z, gate[3] = a.w;
        v[0] = b.x, v[1] = b.y, v[2] = b.z, v[3] = b.w;
      }
      __syncthreads();
      if (8 * g + row < rows) {
        const half* scale = scales + expert * PITCH;
        fwht128(gate);
        load4h(scale + H + at, by);
#pragma unroll
        for (int i = 0; i < 4; ++i) gate[i] = __fmul_rn(gate[i], by[i]);
        fwht128(v);
        load4h(scale + E * PITCH + H + at, by);
#pragma unroll
        for (int i = 0; i < 4; ++i) {  // the clamped SwiGLU of DeepSeek-V4.1: gate <= 10, |up| <= 10
          const float a = fminf(gate[i], 10.f), b = fminf(fmaxf(__fmul_rn(v[i], by[i]), -10.f), 10.f);
          v[i] = __fmul_rn(a / __fadd_rn(1.f, __expf(-a)), b);
        }
        load4h(scale + 2 * E * PITCH + at, by);
        fwht128(v, by);
        store_mma(out + static_cast<int64_t>(8 * g + row) * I, v);
      }
    }
}

// Down: every warp its 32 columns.
template <class S, int B, int G>
__device__ __forceinline__ void down_tile(const uint32_t* tr, const int64_t* offsets, half* input, const volatile Item& tile, Panel<S::Tile> (&stage)[1]) {
  const int t = thread(), lane = t & 31;
  float sum[G][8];
  multiply<B, G, S::Threads, S::Tile>(tr + offsets[2 * E + tile.expert] + static_cast<int64_t>(tile.part * S::Warps + (t >> 5)) * I * B,
                 reinterpret_cast<const uint4*>(input + static_cast<int64_t>(tile.slots) * 2 * H + static_cast<int64_t>(tile.first) * I), tile.rows, I, t, stage[0], sum);
  float* out = reinterpret_cast<float*>(input) + static_cast<int64_t>(tile.first) * H + tile.part * S::Threads + (t >> 5) * 32 + 8 * ((lane >> 2) & 3) + 2 * (lane & 2);
  const int rows = tile.rows;
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
      // A lane has columns 0 1 4 5 or 2 3 6 7 of eight; after the exchange with its neighbor 0 to 3 or 4 to 7.
      const int r = 8 * g + (lane & 1) + i + (lane >> 4) * 4;
      const float x = __shfl_xor_sync(0xffffffffu, (lane & 2) ? sum[g][i] : sum[g][i + 4], 2);
      const float y = __shfl_xor_sync(0xffffffffu, (lane & 2) ? sum[g][i + 1] : sum[g][i + 5], 2);
      const float4 v = (lane & 2) ? make_float4(x, y, sum[g][i + 4], sum[g][i + 5]) : make_float4(sum[g][i], sum[g][i + 1], x, y);
      if (r < rows) *reinterpret_cast<float4*>(out + static_cast<int64_t>(r) * H) = v;
    }
}

template <class S, bool Down, int B, int G>
__device__ __forceinline__ void tile(const uint32_t* tr, const int64_t* offsets, const half* scales, half* input, const volatile Item& item, Panel<S::Tile> (&stage)[Down ? 1 : 2]) {
  if constexpr (Down)
    down_tile<S, B, G>(tr, offsets, input, item, stage);
  else
    wide_tile<S, B, G>(tr, offsets, scales, input, item, stage);
}

// A program for every number of groups of eight rows up to eight, then for every other one.
template <class S, bool Down, int B>
__device__ __forceinline__ void tile_of(const uint32_t* tr, const int64_t* offsets, const half* scales, half* input, const volatile Item& item, Panel<S::Tile> (&stage)[Down ? 1 : 2]) {
  const int groups = (item.rows + 7) / 8;
  if constexpr (S::Tile == 128)
    switch ((groups + 1) / 2) {
      case 5: return tile<S, Down, B, 10>(tr, offsets, scales, input, item, stage);
      case 6: return tile<S, Down, B, 12>(tr, offsets, scales, input, item, stage);
      case 7: return tile<S, Down, B, 14>(tr, offsets, scales, input, item, stage);
      case 8: return tile<S, Down, B, 16>(tr, offsets, scales, input, item, stage);
      default: break;
    }
  switch (groups) {
    case 1: return tile<S, Down, B, 1>(tr, offsets, scales, input, item, stage);
    case 2: return tile<S, Down, B, 2>(tr, offsets, scales, input, item, stage);
    case 3: return tile<S, Down, B, 3>(tr, offsets, scales, input, item, stage);
    case 4: return tile<S, Down, B, 4>(tr, offsets, scales, input, item, stage);
    case 5: return tile<S, Down, B, 5>(tr, offsets, scales, input, item, stage);
    case 6: return tile<S, Down, B, 6>(tr, offsets, scales, input, item, stage);
    case 7: return tile<S, Down, B, 7>(tr, offsets, scales, input, item, stage);
    case 8: return tile<S, Down, B, 8>(tr, offsets, scales, input, item, stage);
    default: asm volatile("trap;");
  }
}

// One block a unit takes items, a tile's strip of columns each, until none is left.
template <bool Tall, bool Down>
__global__ void __launch_bounds__(Shape<Tall>::Threads, 1) strips(Plan* plan, int p, const uint32_t* __restrict__ tr, const int64_t* __restrict__ offsets, const int* __restrict__ bits,
                                                   const half* __restrict__ scales, char* __restrict__ work) {
  using S = Shape<Tall>;
  constexpr int Parts = Down ? H / S::Threads : 2 * I / S::Threads;
  __shared__ Panel<S::Tile> stage[Down ? 1 : 2];
  __shared__ Item item;
  const volatile Item& now = item;
  half* input = reinterpret_cast<half*>(work + plan->area);
  for (;;) {
    if (!threadIdx.x) {
      const int number = plan->tiles[p] ? atomicAdd(&plan->next[p][Down], 1) : 0;
      item.part = number < plan->tiles[p] * Parts ? number % Parts : -1;
      if (item.part >= 0) {
        const Cut c = plan->cut[p][number / Parts];
        item.expert = c.expert, item.first = c.first, item.rows = c.rows, item.slots = plan->slots;
      }
    }
    __syncthreads();
    if (now.part < 0) return;
    switch (bits[(Down ? E : 0) + now.expert]) {
      case 2: tile_of<S, Down, 2>(tr, offsets, scales, input, now, stage); break;
      case 3: tile_of<S, Down, 3>(tr, offsets, scales, input, now, stage); break;
      case 4: tile_of<S, Down, 4>(tr, offsets, scales, input, now, stage); break;
      case 5: tile_of<S, Down, 5>(tr, offsets, scales, input, now, stage); break;
      default: asm volatile("trap;");
    }
    __syncthreads();
  }
}

// A token's hits, in the order of its routes, from zero; with native experts that sum, rounded, added to the sum of the native rows, in
// the order of the routes, and rounded once more.
template <bool Native>
__global__ void __launch_bounds__(128, 8) join(const Plan* __restrict__ plan, int p, const float* __restrict__ weights, const half* __restrict__ scales, const char* __restrict__ work, half* __restrict__ out) {
  constexpr int Parts = H / 512;
  const int o = threadIdx.x * 4, begin = plan->token[p], items = (plan->token[p + 1] - begin) * Parts;
  const float* down = reinterpret_cast<const float*>(work + plan->area);
  const half* rows = reinterpret_cast<const half*>(work + IndexBytes);
  const int* expert = plan->expert + plan->hit[p];
  for (int i = blockIdx.x; i < items; i += gridDim.x) {
    const int token = begin + i / Parts, at = i % Parts * 512 + o;
    float sum[4] = {}, all[4] = {};
#pragma unroll 1
    for (int s = token * TOP; s < token * TOP + TOP; ++s) {
      const int r = plan->where[s];
      const float weight = weights[s];
      float v[4];
      if (r >= 0) {
        float by[4];
        const float4 a = *reinterpret_cast<const float4*>(down + static_cast<int64_t>(r) * H + at);
        load4h(scales + (2 * E + expert[r]) * PITCH + I + at, by);
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
        fwht128(v);
#pragma unroll
        for (int k = 0; k < 4; ++k) sum[k] = __fmaf_rn(__fmul_rn(weight, v[k]), by[k], sum[k]);
      } else if (Native && r < -1) {
        load4h(rows + static_cast<int64_t>(-2 - r) * H + at, v);
#pragma unroll
        for (int k = 0; k < 4; ++k) all[k] = __fmaf_rn(weight, v[k], all[k]);
      }
    }
    if (Native) {
      const uint2 part = rounded(sum);
      load4h(reinterpret_cast<const half*>(&part), sum);
#pragma unroll
      for (int k = 0; k < 4; ++k) sum[k] = __fadd_rn(all[k], sum[k]);
    }
    *reinterpret_cast<uint2*>(out + static_cast<int64_t>(token) * H + at) = rounded(sum);
  }
}

// One piece is enough where every route could be a hit; else the card finds out, and what is left over ends at once.
constexpr int pieces_of(int tokens, int64_t room) { return tokens * TOP * HitBytes <= room ? 1 : Pieces; }

int launch(cudaStream_t stream, const uint32_t* tr, const half* scales, const int64_t* off, const int* bits, const int* local, const half* x, const int* ids, const float* weights,
           half* out, char* work, int capacity, int tokens, const NativeSet* set, half* inter) {
  if (tokens < 7 || capacity < 512 || capacity > 1024 || tokens > 4 * capacity || (set && (set->count < 1 || set->count > native_prompt::E))) return cudaErrorInvalidValue;
  auto* plan = reinterpret_cast<Plan*>(work);
  const int64_t room = capacity * TOP * SlotBytes;
  const bool tall = tokens >= TallFrom;
  const int lanes = tall ? Shape<true>::Threads : Shape<false>::Threads;
  auto* plan_all = tall ? plans<true> : plans<false>;
  auto* wide = tall ? strips<true, false> : strips<false, false>;
  auto* down = tall ? strips<true, true> : strips<false, true>;
  auto* sums = set ? join<true> : join<false>;
  plan_all<<<set ? 2 : 1, 1024, 0, stream>>>(ids, local, set ? set->slot : nullptr, set ? set->count : 0, tokens, room, plan);
  if (set) {
    using namespace native_prompt;
    const dim3 grid(Units * OnUnit), block(32 * Warps);
    native_prompt::strips<false, 2><<<grid, block, 0, stream>>>(static_cast<const uint2*>(set->codes[0]), set->scales[0], set->globals[0], x, inter, plan->order, &plan->work);
    native_prompt::strips<true, 2, true><<<grid, block, 0, stream>>>(static_cast<const uint2*>(set->codes[1]), set->scales[1], set->globals[1], inter,
                                                                     reinterpret_cast<half*>(work + IndexBytes), plan->order, &plan->work);
  }
  const int pieces = pieces_of(tokens, room);
  constexpr int Units = native_prompt::Units;
  for (int p = 0; p < pieces; ++p) {
    inputs<<<Units * 8, 128, 0, stream>>>(plan, p, x, scales, work);
    wide<<<Units, lanes, 0, stream>>>(plan, p, tr, off, bits, scales, work);
    down<<<Units, lanes, 0, stream>>>(plan, p, tr, off, bits, scales, work);
    sums<<<Units * 8, 128, 0, stream>>>(plan, p, weights, scales, work, out);
  }
  return cudaGetLastError();
}
}  // namespace

extern "C" {
// Bytes beside the workspace for a layer with native experts: their activations.
size_t exl3_prompt_side(int rows) { return size_t(2) * rows * TOP * native_prompt::INTER; }

int exl3_prompt_run(cudaStream_t stream, const uint32_t* tr, const half* scales, const int64_t* off, const int* bits, const int* local, const half* x, const int* ids,
                    const float* weights, half* out, uint8_t* scratch, int capacity, int tokens, const NativeSet* set, void* side) {
  if (!set || !side) return cudaErrorInvalidValue;
  return launch(stream, tr, scales, off, bits, local, x, ids, weights, out, reinterpret_cast<char*>(scratch), capacity, tokens, set, static_cast<half*>(side));
}

// A layer without native experts, as exl3_panel.so's.
int exl3_run(cudaStream_t stream, const uint32_t* tr, const half* scales, const int64_t* off, const int* bits, const int* local, const half* x, const int* ids, const float* weights,
             half* out, uint8_t* scratch, int capacity, int tokens) {
  return launch(stream, tr, scales, off, bits, local, x, ids, weights, out, reinterpret_cast<char*>(scratch), capacity, tokens, nullptr, nullptr);
}
}
