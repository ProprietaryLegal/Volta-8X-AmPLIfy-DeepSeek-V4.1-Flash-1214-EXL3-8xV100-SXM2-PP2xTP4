// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_DRAFT_SLIM5: a drafter layer's matrices, its router and its window attention for the five rows of a round in small programs. Codes, scales,
// products, sums and their order are those of v41dk23_ops.so (dense8.cu, layer.cu, attend.cu): the same bytes in every output.
//
// Why: a drafter layer runs ten programs of 170 KB behind a target layer's 200 KB, and a unit keeps 128 KB. Alone and warm its launches are far
// shorter than in a round (measured). dense8 is five programs of 5.6 to 9.3 KB, draft5 is one of 7.7 for all of them.
//
// A code (E4M3) becomes a half by moving its bits: its value times 2^-8, exact. The scale of a 32 x 32 block is a power of two: the FP32 sum is
// moved from one block's unit to the next one's by an exact multiply, and to the true unit once at the end. Each warp adds its own stretch of the
// inputs in ascending order; the warps' sums are added in their order and rounded once.
//
// Measured and left out (three drafter layers, us): prepare joined to wq_a and wkv +13, the experts' four launches in two +-0.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int MostWarps = 16, Rows = 5, Experts = 128, Top = 3, Routes = Rows * Top, Outs = 3, GateBlocks = (Experts + Outs - 1) / Outs, Steps = 5;
constexpr uint32_t Low7 = 0x007f007fu, Sign = 0x80008000u;
}  // namespace

struct Draft5Plane {
  const uint4* codes;    // [columns / 32, width / 16, 32 lanes], 16 codes a lane in the order of the product
  const uint8_t* scale;  // [columns / 32, width / 32]
  const half* x;
  half* y;
  int x_ld, y_ld, tile0;
};
struct Draft5 {
  Draft5Plane s[2];
  int warps, blocks;  // a warp's stretch: so many blocks of 32 inputs
};
struct Draft5Attend {
  const half *q, *own, *cache;  // [5, 8192], [5, 512], pages of [block, 512] places, `stride` apart
  const float *turn, *sink;
  const int64_t* positions;
  const int* table;
  const bool* valid;
  half* out;
  int64_t stride;
  int block;
};
struct Draft5Route {
  const half* x;              // [5, 5120]
  const float *gate, *bias;   // [128, 5120], [128]
  float *logits, *probs;      // [5, 128], [5, 3]
  int *perm, *groups, *off;   // routes sorted by expert, distinct experts, their starts
  int* count;                 // zero between launches
};

namespace {
struct Block {
  uint4 w[2], x[4];
  int unit;
};

__device__ __forceinline__ void row_col(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}
__device__ __forceinline__ void row_row(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}
__device__ __forceinline__ float two_to(int e) { return __uint_as_float(uint32_t(127 + e) << 23); }

// One tile of 32 columns: each warp its stretch of `blocks` blocks of 32 inputs. The codes are large and read once: out of the second cache first, for
// what this layer reads again.
__device__ __forceinline__ void dense(const Draft5Plane& p, int tile, int warps, int blocks) {
  __shared__ float2 part[MostWarps][8][16];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wide = warps * blocks, first = warp * blocks;
  const uint4* x = reinterpret_cast<const uint4*>(p.x + size_t(min((lane & 3) + (lane >> 4) * 4, Rows - 1)) * p.x_ld) + first * 4;
  const uint4* codes = p.codes + (size_t(tile) * wide + first) * 64 + lane;
  const uint8_t* scale = p.scale + tile * wide + first;
  auto fetch = [&](Block& b, int j) {
    b.unit = __ldg(scale + j);
#pragma unroll
    for (int i = 0; i < 2; ++i) b.w[i] = __ldcs(codes + (j * 2 + i) * 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) b.x[i] = __ldg(x + j * 4 + i);
  };
  float c[8] = {};
  Block ring[2];
  fetch(ring[0], 0), fetch(ring[1], 1);
  int unit = ring[0].unit;
#pragma unroll 1
  for (int j = 0; j < blocks; j += 2) {
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      if (d && j + 1 >= blocks) break;
      const Block b = ring[d];
      if (j + d + 2 < blocks) fetch(ring[d], j + d + 2);
      const float move = two_to(unit - b.unit);
      unit = b.unit;
#pragma unroll
      for (int i = 0; i < 8; ++i) c[i] = __fmul_rn(c[i], move);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t q[4] = {b.w[i].x, b.w[i].y, b.w[i].z, b.w[i].w};
        const uint32_t v[8] = {b.x[2 * i].x, b.x[2 * i].y, b.x[2 * i].z, b.x[2 * i].w, b.x[2 * i + 1].x, b.x[2 * i + 1].y, b.x[2 * i + 1].z, b.x[2 * i + 1].w};
#pragma unroll
        for (int k = 0; k < 4; ++k)  // bytes 0 and 2 are one pair of inputs' codes, bytes 1 and 3 the next
          row_col(c, v[2 * k], v[2 * k + 1], ((q[k] & Low7) << 7) | ((q[k] << 8) & Sign), ((q[k] >> 1) & (Low7 << 7)) | (q[k] & Sign));
      }
    }
  }
  const float last = two_to(unit - 127 + 8);
#pragma unroll
  for (int i = 0; i < 8; i += 2)
    part[warp][(lane & 1) + (i & 2) + (lane >> 4) * 4][(lane & 12) + (lane & 2) / 2 + (i >> 2) * 2] = make_float2(__fmul_rn(c[i], last), __fmul_rn(c[i + 1], last));
  __syncthreads();
  const int r = threadIdx.x >> 4, pair = threadIdx.x & 15;
  if (r < Rows) {  // the stretches' sums in line, rounded once
    float2 v = part[0][r][pair];
#pragma unroll 1
    for (int w = 1; w < warps; ++w) {
      const float2 one = part[w][r][pair];
      v.x = __fadd_rn(v.x, one.x), v.y = __fadd_rn(v.y, one.y);
    }
    *reinterpret_cast<half2*>(p.y + size_t(r) * p.y_ld + tile * 32 + pair * 2) = __floats2half2_rn(v.x, v.y);
  }
}

__global__ __launch_bounds__(512, 1) void draft5(const __grid_constant__ Draft5 a) {
  const Draft5Plane& p = a.s[blockIdx.x >= a.s[1].tile0];
  dense(p, blockIdx.x - p.tile0, a.warps, a.blocks);
}

// The router: 128 FP32 rows by 43 blocks of three. An output's sum: each thread its five pairs of inputs in ascending order, first and second of a pair
// apart, then the two, then halves of the block's threads against each other. The block that ends last picks the routes and groups them.
__device__ __forceinline__ void route(const Draft5Route& a) {
  __shared__ float score[Rows][Experts];
  __shared__ int id[Routes];
  __shared__ int sorted[Routes];
  const int t = threadIdx.x, row = t >> 5, lane = t & 31;
#pragma unroll 1
  for (int at = t; at < Rows * Experts; at += 512) {
    const float g = __ldcg(a.logits + at);
    score[at / Experts][at % Experts] = sqrtf(g > 20.f ? g : logf(1.f + expf(fminf(g, 20.f))));
  }
  __syncthreads();
  if (row < Rows) {
    int64_t key[4];  // the largest score with its bias first, the lowest number on a tie
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int bits = __float_as_int(score[row][i * 32 + lane] + __ldg(a.bias + i * 32 + lane));
      key[i] = (int64_t(bits >= 0 ? bits : bits ^ 0x7fffffff) << 32) | int64_t(Experts - 1 - (i * 32 + lane));
    }
    float mine = 0.f, total = 0.f;
#pragma unroll 1
    for (int j = 0; j < Top; ++j) {
      long long best = max(max(key[0], key[1]), max(key[2], key[3]));
#pragma unroll 1
      for (int s = 16; s; s >>= 1) best = max(best, __shfl_xor_sync(~0u, best, s));
      const int e = Experts - 1 - int(best & 0xffffffffll);
      const float v = score[row][e];
      total = __fadd_rn(total, v);
      if (lane == j) mine = v, id[row * Top + j] = e;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (i * 32 + lane == e) key[i] = INT64_MIN;
    }
    if (lane < Top) a.probs[row * Top + lane] = mine / (total + 1e-20f) * 1.5f;
  }
  __syncthreads();
  if (t < Routes) {
    const int mine = id[t] * 16 + t;
    int rank = 0;
#pragma unroll 5
    for (int i = 0; i < Routes; ++i) rank += id[i] * 16 + i < mine;
    a.perm[rank] = t;
    sorted[rank] = id[t];
  }
  __syncthreads();
  if (t < 2 * Routes + 1) {  // the first fifteen threads name the groups, the others close those past the last one: both of their bounds are 15
    const int upto = min(t, Routes - 1);
    int group = 0;
#pragma unroll 7
    for (int i = 1; i < Routes; ++i) group += i <= upto && sorted[i] != sorted[i - 1];
    if (t < Routes) {
      if (!t || sorted[t] != sorted[t - 1]) a.groups[group] = sorted[t], a.off[group] = t;
    } else if (t - Routes > group) {
      a.off[t - Routes] = Routes;
      if (t - Routes < Routes) a.groups[t - Routes] = 0;
    }
  }
}

__device__ __forceinline__ void gate(const Draft5Route& a, int block) {
  __shared__ float part[16][Rows * Outs];
  __shared__ int done;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, first = block * Outs;
  float2 w[Steps][Outs], x[Steps][Rows];
#pragma unroll
  for (int i = 0; i < Steps; ++i) {
#pragma unroll
    for (int o = 0; o < Outs; ++o)  // the last block's third row is another block's, and its sum is not stored
      w[i][o] = __ldcs(reinterpret_cast<const float2*>(a.gate + min(first + o, Experts - 1) * 5120) + i * 512 + t);
#pragma unroll
    for (int r = 0; r < Rows; ++r) x[i][r] = __half22float2(__ldg(reinterpret_cast<const half2*>(a.x + r * 5120) + i * 512 + t));
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      float u = __fmul_rn(x[0][r].x, w[0][o].x), v = __fmul_rn(x[0][r].y, w[0][o].y);
#pragma unroll
      for (int i = 1; i < Steps; ++i) u = fmaf(x[i][r].x, w[i][o].x, u), v = fmaf(x[i][r].y, w[i][o].y, v);
      u = __fadd_rn(u, v);
#pragma unroll
      for (int s = 16; s; s >>= 1) u = __fadd_rn(u, __shfl_xor_sync(~0u, u, s));
      if (!lane) part[warp][r * Outs + o] = u;
    }
  }
#pragma unroll 1
  for (int s = 8; s; s >>= 1) {
    __syncthreads();
    if (lane < Rows * Outs && warp < s) part[warp][lane] = __fadd_rn(part[warp][lane], part[warp + s][lane]);
  }
  if (t < Rows * Outs && first + t % Outs < Experts) a.logits[t / Outs * Experts + first + t % Outs] = part[0][t];
  __threadfence();
  __syncthreads();
  if (!t) {
    done = atomicAdd(a.count, 1);
    if (done == GateBlocks - 1) *a.count = 0;
  }
  __syncthreads();
  if (done == GateBlocks - 1) route(a);
}

__global__ __launch_bounds__(512, 1) void draft5_open(const __grid_constant__ Draft5Plane p0, const __grid_constant__ Draft5Plane p1, const __grid_constant__ Draft5Route a) {
  const int block = blockIdx.x;
  if (block < GateBlocks) return gate(a, block);
  const Draft5Plane& p = block - GateBlocks >= p1.tile0 ? p1 : p0;
  dense(p, block - GateBlocks - p.tile0, 16, 10);
}

__device__ __forceinline__ float warps_most(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = fmaxf(x, __shfl_xor_sync(~0u, x, i));
  return x;
}
__device__ __forceinline__ float warps_sum(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = __fadd_rn(x, __shfl_xor_sync(~0u, x, i));
  return x;
}
__device__ __forceinline__ float2 turned(float2 v, float c, float s) {
  return make_float2(__fsub_rn(__fmul_rn(v.x, c), __fmul_rn(v.y, s)), __fadd_rn(__fmul_rn(v.x, s), __fmul_rn(v.y, c)));
}
// attend.cu's E4M3 round trip: the group's largest value fixes a power of two, and adding and taking away a power of two rounds to the step, ties to even.
__device__ __forceinline__ int lowest_step(float most) {
  return ((__float_as_int(__fmul_rn(fmaxf(most, 1.0e-4f), 1.0f / 448.0f)) + 0x7fffff) & 0x7f800000) - (6 << 23);
}
__device__ __forceinline__ float stepped(float x, int lowest) {
  const float a = fabsf(x), bias = __int_as_float(max(__float_as_int(a) & 0x7f800000, lowest) + (20 << 23));
  return copysignf(__fsub_rn(__fadd_rn(a, bias), bias), x);
}

// attend.cu's window attention, five rows of sixteen heads over 128 accepted keys and the rows' own five; a block has eight (row, head) queries. A key
// that may not be seen has the rows' own first key in its place, with no weight. The query's last 64 places are turned once, ahead of the products.
constexpr int Context = 128, Keys = 160, Heads = 16, Dim = 512, Segments = 4, Groups = Keys / 32, Attenders = Segments * Groups * 32;
using Place = const half*;

__global__ __launch_bounds__(Attenders, 1) void draft5_attend(const __grid_constant__ Draft5Attend a) {
  __shared__ float score[Segments][8][Keys];
  __shared__ __align__(16) half odds[8][Keys];
  __shared__ __align__(16) half2 end[8][32];
  __shared__ float share[8][Groups];
  __shared__ float peak[16][8];
  __shared__ Place key[Keys];
  __shared__ bool seen[Keys];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, token = blockIdx.x >> 1, head = (blockIdx.x & 1) * 8, r = (lane & 3) + (lane >> 4) * 4;
  const half* q = a.q + (size_t(token) * Heads + head) * Dim;
  const float* turn = a.turn + token * 64;
  if (t < Keys) {
    Place row = a.own;
    bool sees = false;
    if (t < Context) {
      const int at = int(a.positions[0]) - Context + t, page = at >= 0 ? __ldg(a.table + at / a.block) : -1;
      if (page >= 0) sees = true, row = a.cache + page * a.stride + size_t(at % a.block) * Dim;
    } else if (t < Context + Rows && a.valid[t - Context]) {
      sees = true, row = a.own + (t - Context) * Dim;
    }
    key[t] = row, seen[t] = sees && a.valid[token];
  } else if (t < Keys + 256) {
    const int row = (t - Keys) >> 5, pair = t & 31;
    const float2 v = turned(__half22float2(__ldg(reinterpret_cast<const half2*>(q + row * Dim + 448) + pair)), __ldg(turn + pair), __ldg(turn + 32 + pair));
    end[row][pair] = __floats2half2_rn(v.x, v.y);
  }
  __syncthreads();
  {
    constexpr int Ahead = 4, Steps = Dim / Segments / 8;
    const int part = warp & 3, group = warp >> 2;
    const uint4* k = reinterpret_cast<const uint4*>(key[group * 32 + r + (lane >> 2 & 3) * 8]) + part * Steps;
    const uint4* mine = reinterpret_cast<const uint4*>(q + r * Dim) + part * Steps;
    uint4 kn[Ahead], qn[Ahead];
    auto fetch = [&](int i, int step) {
      kn[i] = __ldg(k + step);
      qn[i] = *(part == Segments - 1 && step >= Steps / 2 ? reinterpret_cast<const uint4*>(end[r]) + (step - Steps / 2) : mine + step);
    };
#pragma unroll
    for (int i = 0; i < Ahead; ++i) fetch(i, i);
    float c[8] = {};
#pragma unroll 1
    for (int base = 0; base < Steps; base += Ahead) {
      uint4 kw[Ahead], qw[Ahead];
#pragma unroll
      for (int i = 0; i < Ahead; ++i) kw[i] = kn[i], qw[i] = qn[i];
      if (base + Ahead < Steps) {
#pragma unroll
        for (int i = 0; i < Ahead; ++i) fetch(i, base + Ahead + i);
      }
#pragma unroll
      for (int i = 0; i < Ahead; ++i) {
        row_col(c, qw[i].x, qw[i].y, kw[i].x, kw[i].y);
        row_col(c, qw[i].z, qw[i].w, kw[i].z, kw[i].w);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) score[part][(lane & 1) + (i & 2) + (lane >> 4) * 4][group * 32 + (lane >> 2 & 3) * 8 + (lane & 2) + (i >> 2) * 4 + (i & 1)] = c[i];
  }
  __syncthreads();
  const int g = warp % Groups, first = g * 32 + lane;
#pragma unroll 1
  for (int row = warp / Groups; row < 8; row += 4) {  // a warp has 32 keys of a query, then of another
    const float sink = __ldg(a.sink + head + row);
    const float s = __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(score[0][row][first], score[1][row][first]), score[2][row][first]), score[3][row][first]), 0.04419417382415922f);
    float e = seen[first] ? s : -INFINITY, most = warps_most(e);
    if (!lane) share[row][g] = most;
    __syncthreads();
    most = sink;
#pragma unroll
    for (int i = 0; i < Groups; ++i) most = fmaxf(most, share[row][i]);
    e = expf(__fsub_rn(e, most));
    float sum = warps_sum(e);
    __syncthreads();
    if (!lane) share[row][g] = sum;
    __syncthreads();
    sum = share[row][0];
#pragma unroll
    for (int i = 1; i < Groups; ++i) sum = __fadd_rn(sum, share[row][i]);
    sum = __fadd_rn(sum, expf(__fsub_rn(sink, most)));
    odds[row][first] = __float2half_rn(e / sum);
  }
  __syncthreads();
  const bool sums = warp < Dim / 32;
  float2 v[4];
  if (sums) {  // 32 places a warp, keys four at a time in ascending order; past the last key nothing is added
    constexpr int Ahead = 8, Quads = Keys / 4;
    const int place = warp * 32 + (lane >> 2 & 3) * 8 + (lane >> 4) * 4;
    uint2 kn[Ahead];
    auto fetch = [&](int i, int quad) { kn[i] = __ldg(reinterpret_cast<const uint2*>(key[quad * 4 + (lane & 3)] + place)); };
#pragma unroll
    for (int i = 0; i < Ahead; ++i) fetch(i, i);
    float c[8] = {};
#pragma unroll 1
    for (int base = 0; base < Quads; base += Ahead) {
      uint2 kw[Ahead];
#pragma unroll
      for (int i = 0; i < Ahead; ++i) kw[i] = kn[i];
      if (base + Ahead < Quads) {
#pragma unroll
        for (int i = 0; i < Ahead; ++i) fetch(i, base + Ahead + i);
      }
#pragma unroll
      for (int i = 0; i < Ahead; ++i) {
        const uint2 p = *reinterpret_cast<const uint2*>(&odds[r][(base + i) * 4]);
        row_row(c, p.x, p.y, kw[i].x, kw[i].y);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __half22float2(__floats2half2_rn(c[2 * i], c[2 * i + 1]));
    if (warp >= Dim / 32 - 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {  // 0 - s, as the server writes it: at position 0 the sine stays +0
        const float* cs = turn + (warp & 1) * 16 + ((lane >> 2 & 3) * 8 + (lane & 2) + (i >> 1) * 4) / 2;
        const float2 u = turned(v[i], __ldg(cs), __fsub_rn(0.f, __ldg(cs + 32)));
        v[i] = __half22float2(__floats2half2_rn(u.x, u.y));
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {  // lanes that differ in bits 1 to 3 have the same two rows
      float most = fmaxf(fmaxf(fabsf(v[h].x), fabsf(v[h].y)), fmaxf(fabsf(v[h + 2].x), fabsf(v[h + 2].y)));
#pragma unroll
      for (int i = 2; i <= 8; i <<= 1) most = fmaxf(most, __shfl_xor_sync(~0u, most, i));
      if (!(lane & 14)) peak[warp][(lane & 1) + h * 2 + (lane >> 4) * 4] = most;
    }
  }
  __syncthreads();
  if (!sums) return;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = (lane & 1) + (2 * i & 2) + (lane >> 4) * 4, four = warp & ~3;
    const int lowest = lowest_step(fmaxf(fmaxf(peak[four][row], peak[four + 1][row]), fmaxf(peak[four + 2][row], peak[four + 3][row])));
    *reinterpret_cast<half2*>(a.out + (size_t(token) * Heads + head + row) * Dim + warp * 32 + (lane >> 2 & 3) * 8 + (lane & 2) + (i >> 1) * 4) =
        __floats2half2_rn(stepped(v[i].x, lowest), stepped(v[i].y, lowest));
  }
}
}  // namespace

// width: 5120, 4096, 2048, 1280 or 576 inputs. blocks: tiles of 32 columns of both planes. Returns the runtime's error, -1 for another width.
extern "C" int draft5_dense(Draft5* a, int width, int blocks, cudaStream_t stream) {
  switch (width) {  // dense8's stretches: they are the order of the sums
    case 5120: a->warps = 16, a->blocks = 10; break;
    case 4096: a->warps = 16, a->blocks = 8; break;
    case 2048: a->warps = 8, a->blocks = 8; break;
    case 1280: a->warps = 8, a->blocks = 5; break;
    case 576: a->warps = 9, a->blocks = 2; break;
    default: return -1;
  }
  draft5<<<blocks, 32 * a->warps, 0, stream>>>(*a);
  return cudaGetLastError();
}

// The router beside the shared expert's gate and up (two planes of 5120 inputs, `blocks` tiles in all).
extern "C" int draft5_open(const Draft5Plane* p, int blocks, const Draft5Route* a, cudaStream_t stream) {
  draft5_open<<<GateBlocks + blocks, 512, 0, stream>>>(p[0], p[1], *a);
  return cudaGetLastError();
}
extern "C" int draft5_attend(const Draft5Attend* a, cudaStream_t stream) {
  draft5_attend<<<2 * Rows, Attenders, 0, stream>>>(*a);
  return cudaGetLastError();
}
