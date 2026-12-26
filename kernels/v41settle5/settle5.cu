// SPDX-License-Identifier: Apache-2.0
// Between two halves of a layer of the V4.1 drafter in one launch: the four-card sum of its five rows, the hyper-connection mix, its balancing, the new
// residual and the next half's normalized input. transition.cu does it in two (draft_step, draft_finish); kernels/v41settle6 does it so for the target's rows.
// The sums keep transition.cu's order; a product and its addition round once instead of twice, and the balancing divides as kernels/v41settle6 does. So the last
// bit can differ, never the text: the target checks every guess. One program for the first step, both halves and the last: what is not there is asked while
// it runs.
//
// 40 blocks of 128 columns, all five rows each. Five warps send this card's part to the other three and wait for theirs, twelve mix the residual meanwhile:
// two for each four of the 24 coefficient rows, 64 columns a warp, as many as a partial sum of transition.cu has. The blocks wait for each other once, for the
// square sums; the one that came last balances the next mix. 40 of 80 SMs, so a block that waits never keeps another of the launch out.
#include "card.h"

#include <cstdint>

namespace {
constexpr int H = 5120, Rows = 5, Cols = 128, Half = 64, Blocks = H / Cols, Chunks = H / Half, Mix = 24;
constexpr int Senders = Rows, Groups = 6, F = Mix / Groups, Warps = Senders + 2 * Groups, Threads = Warps * 32;
constexpr int Square = Rows * Mix, Input = 128, Kinds = 136;  // a chunk's sums: the products, the residual's squares, the next input's squares
constexpr int Packets = Rows * H / 4;                         // FP32 payload, 16 bytes each
constexpr uint32_t None = 0x7f7f7f7fu;                        // 3.4e38 as FP32, a NaN pair as FP16
static_assert(Input >= Square + Rows && Kinds <= Warps * 8 && Kinds % 8 == 0);

struct alignas(16) Mailbox {  // transition.cu's: two epochs, one writer a slot
  uint32_t epoch[80];
  uint4 data[2][4][Packets];
};
static_assert(sizeof(Mailbox) == 80 * 4 + 2 * 4 * Rows * H * 4);

struct Args {
  Mailbox* box[4];       // null: the first step, nothing to add up
  const half* x;         // the token embeddings [5, H], the attention's part [5, H], or the routed experts' [15, H]
  const half* shared;    // the shared expert's part [5, H]; null: x is no expert's
  float* residual;       // [5, 4, H], old in, new out
  const float *post, *comb, *pre;  // [5, 4], [5, 4, 4], [5, 4] of the half that ends
  const float *fn, *scale, *base, *norm;  // of the next one; fn null: the drafter's last step
  float* hidden;         // [5, H], the last step's collapsed rows
  half* out;             // [5, H], every other step's
  float *pre_next, *post_next, *comb_next;
  float* sums;           // [80, 136]
  unsigned* arrived;     // [1], counts launches of 40 blocks in turn: needs no reset
  int rank;
};

__device__ __forceinline__ float add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float2 axpy(float2 s, float a, float2 x) { return make_float2(fmaf(a, x.x, s.x), fmaf(a, x.y, s.y)); }
__device__ __forceinline__ float2 halves(uint32_t bits) {
  return make_float2(__half2float(__ushort_as_half(uint16_t(bits))), __half2float(__ushort_as_half(uint16_t(bits >> 16))));
}
__device__ __forceinline__ uint32_t mark(uint32_t w) { return w == None ? w ^ 1u : w; }  // no finite FP16 value, no FP32 value a draft row reaches
__device__ __forceinline__ bool absent(uint4 v) { return v.x == None || v.y == None || v.z == None || v.w == None; }
// N sums over a warp, lanes 16 apart first, then 8, 4, 2, 1, each lane keeping half of them while more than one is left. Lane k * 32 / N ends with sum k.
template <int N>
__device__ __forceinline__ float fold(const float (&v)[N], int step = 16) {
  const int lane = threadIdx.x & 31;
  if constexpr (N == 1) {
    float s = v[0];
#pragma unroll
    for (int i = step; i; i >>= 1) s = add(s, __shfl_xor_sync(~0u, s, i));
    return s;
  } else {
    const bool upper = lane & step;
    float half_of[N / 2];
#pragma unroll
    for (int i = 0; i < N / 2; ++i) half_of[i] = add(upper ? v[i + N / 2] : v[i], __shfl_xor_sync(~0u, upper ? v[i] : v[i + N / 2], step));
    return fold<N / 2>(half_of, step >> 1);
  }
}
__device__ __forceinline__ float sigmoid(float x) { return div_full(1.f, add(1.f, exponential(-x))); }

// This card's packet of an experts' sum: a row's three routes in their order, then the shared expert.
__device__ __forceinline__ uint4 experts(const Args& a, int r, int packet) {
  const uint2* route = reinterpret_cast<const uint2*>(a.x) + size_t(r) * 3 * (H / 4) + packet;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint2 h = j < 3 ? route[j * (H / 4)] : reinterpret_cast<const uint2*>(a.shared)[r * (H / 4) + packet];
    const float2 lo = halves(h.x), hi = halves(h.y);
    v[0] = j ? add(v[0], lo.x) : lo.x, v[1] = j ? add(v[1], lo.y) : lo.y, v[2] = j ? add(v[2], hi.x) : hi.x, v[3] = j ? add(v[3], hi.y) : hi.y;
  }
  return make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]), __float_as_uint(v[2]), __float_as_uint(v[3]));
}

__global__ void __launch_bounds__(Threads, 1) settle5_kernel(const __grid_constant__ Args a) {
  __shared__ float sum[Rows][Cols];
  __shared__ __align__(16) float part[2][Kinds];
  __shared__ float whole[Kinds];
  __shared__ unsigned ticket;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, work = warp - Senders;
  const int group = work >> 1, side = work & 1;  // of a warp that mixes: its four coefficient rows, and also the row it writes; its 64 columns
  const int first = blockIdx.x * Cols, chunk = blockIdx.x * 2 + side, col = first + side * Half + lane * 2;
  const bool summed = a.box[0], wide = a.shared, last = !a.fn;
  float2 mix[Rows][4], fn[F][4], c = {};
  uint32_t epoch = 0;
  if (work >= 0) {
    if (!last) {
      const float* at = a.fn + group * (F * 4 * H) + col;
#pragma unroll
      for (int f = 0; f < F; ++f)
#pragma unroll
        for (int i = 0; i < 4; ++i) fn[f][i] = __ldcs(reinterpret_cast<const float2*>(at + (f * 4 + i) * H));
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      if (!summed) {
        const float2 v = halves(reinterpret_cast<const uint32_t*>(a.x)[(r * H + col) / 2]);
#pragma unroll
        for (int j = 0; j < 4; ++j) mix[r][j] = v;
        continue;
      }
      const float* at = a.residual + r * 4 * H + col;
      float2 v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = *reinterpret_cast<const float2*>(at + i * H);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float* w = a.comb + r * 16 + j;
        float2 s = make_float2(mul(v[0].x, w[0]), mul(v[0].y, w[0]));
#pragma unroll
        for (int i = 1; i < 4; ++i) s = axpy(s, w[i * 4], v[i]);
        mix[r][j] = s;
      }
    }
  } else if (summed) {
    const int each = wide ? Cols / 4 : Cols / 8, r = t / each, p = t % each;
    epoch = a.box[a.rank]->epoch[blockIdx.x];
    if (r < Rows) {
      const uint4 own = [&] {
        const uint4 v = wide ? experts(a, r, first / 4 + p) : reinterpret_cast<const uint4*>(a.x)[(r * H + first) / 8 + p];
        return make_uint4(mark(v.x), mark(v.y), mark(v.z), mark(v.w));
      }();
      const int slot = r * (H / 4) + first / 4 + p;
#pragma unroll 1
      for (int k = 0; k < 4; ++k)
        if (k != a.rank) put_packet(&a.box[k]->data[epoch][a.rank][slot], own);
      uint4* mail = &a.box[a.rank]->data[epoch][0][slot];
      float v[8] = {};
#pragma unroll 1
      for (int k = 0; k < 4; ++k) {
        uint4 w = own;
        if (k != a.rank) {
          uint4* from = mail + k * Packets;
          w = get_packet(from);
          for (const long long since = now(); absent(w); w = get_packet(from)) look(since, from, own);
          put_packet(from, make_uint4(None, None, None, None));
        }
        const uint32_t bits[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 u = wide ? make_float2(__uint_as_float(bits[q]), 0.f) : halves(bits[q]);
          v[q * 2] = k ? add(v[q * 2], u.x) : u.x, v[q * 2 + 1] = k ? add(v[q * 2 + 1], u.y) : u.y;
        }
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if (wide)
          sum[r][p * 4 + q] = v[q * 2];
        else
          *reinterpret_cast<float2*>(&sum[r][p * 8 + q * 2]) = make_float2(v[q * 2], v[q * 2 + 1]);
      }
    }
  }
  __syncthreads();
  if (!t && summed) a.box[a.rank]->epoch[blockIdx.x] = epoch ^ 1u;
  if (work >= 0) {
    float squares[2] = {}, product[Rows * F] = {};
    float2 mine[4] = {};
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      if (summed) {
        const float2 u = *reinterpret_cast<const float2*>(&sum[r][side * Half + lane * 2]);
#pragma unroll
        for (int j = 0; j < 4; ++j) mix[r][j] = axpy(mix[r][j], a.post[r * 4 + j], u);
      }
      if (group == r)
#pragma unroll
        for (int j = 0; j < 4; ++j) mine[j] = mix[r][j];
      if (last) continue;
#pragma unroll
      for (int f = 0; f < F; ++f) {
        float x = mul(mix[r][0].x, fn[f][0].x), y = mul(mix[r][0].y, fn[f][0].y);
#pragma unroll
        for (int i = 1; i < 4; ++i) x = fmaf(mix[r][i].x, fn[f][i].x, x), y = fmaf(mix[r][i].y, fn[f][i].y, y);
        product[r * F + f] = add(x, y);
      }
    }
    if (group < Rows) {
      const float* p = a.pre + group * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        c = axpy(c, p[j], mine[j]);
        squares[0] = fmaf(mine[j].x, mine[j].x, fmaf(mine[j].y, mine[j].y, squares[0]));
        if (!last) *reinterpret_cast<float2*>(a.residual + (group * 4 + j) * H + col) = mine[j];
      }
      squares[1] = fmaf(c.x, c.x, mul(c.y, c.y));
      if (last) *reinterpret_cast<float2*>(a.hidden + group * H + col) = c;
    }
    if (last) return;
    static_assert(Rows * F == 20 && F == 4);
    const float four = fold<16>(reinterpret_cast<const float(&)[16]>(product)), fifth = fold<4>(reinterpret_cast<const float(&)[4]>(product[16]));
    const float square = fold<2>(squares);
    if (lane % 2 == 0) part[side][lane / 8 * Mix + group * F + lane / 2 % 4] = four;
    if (lane % 8 == 0) part[side][4 * Mix + group * F + lane / 8] = fifth;
    if (group < Rows && lane % 16 == 0) part[side][(lane ? Input : Square) + group] = square;
  }
  if (last) return;
  __syncthreads();
  if (t < 2 * Kinds / 4) {
    const int s = t / (Kinds / 4), k = t % (Kinds / 4);
    __stcg(reinterpret_cast<float4*>(a.sums) + (blockIdx.x * 2 + s) * (Kinds / 4) + k, reinterpret_cast<const float4*>(part[s])[k]);
  }
  __threadfence();
  __syncthreads();
  if (!t) {
    ticket = atomicInc(a.arrived, 2 * Blocks - 1);
    const bool low = ticket < Blocks;
    for (const long long since = now(); (*static_cast<volatile unsigned*>(a.arrived) < Blocks) == low;) look(since);
    __threadfence();
  }
  __syncthreads();
  const bool closes = ticket % Blocks == Blocks - 1;
  if (closes || warp == Input / 8) {  // the 80 partial sums of eight kinds, in transition.cu's order: lanes 32 and 64 further first, then the warp's
    float v[8] = {};
#pragma unroll
    for (int i = 0; i < 3; ++i)
      if (lane + i * 32 < Chunks) {
        const float4* at = reinterpret_cast<const float4*>(a.sums + (lane + i * 32) * Kinds + warp * 8);
        const float4 x = __ldcg(at), y = __ldcg(at + 1);
        const float now_[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = i ? add(v[k], now_[k]) : now_[k];
      }
    const float s = fold<8>(v);
    if (lane % 4 == 0) whole[warp * 8 + lane / 4] = s;
  }
  __syncthreads();
  if (work >= 0 && group < Rows) {
    const float inv = rsqrt_ftz(add(div_full(whole[Input + group], float(H)), 1.0e-20f));
    const float2 w = __ldg(reinterpret_cast<const float2*>(a.norm + col));
    *reinterpret_cast<half2*>(a.out + group * H + col) = __floats2half2_rn(mul(mul(c.x, inv), w.x), mul(mul(c.y, inv), w.y));
  }
  if (!closes || warp >= Rows) return;
  // One warp a row: the next half's weights. Lane = 4 * source + output; twenty balancing rounds over a 4 x 4 grid of lanes.
  constexpr float Eps = 1.0e-6f;
  const float* m = whole + warp * Mix;
  const float inv = rsqrt_ftz(add(div_full(whole[Square + warp], float(4 * H)), 1.0e-20f));
  auto mixed = [&](int k, int s) { return add(mul(mul(m[k], inv), a.scale[s]), a.base[k]); };
  if (lane < 4) a.pre_next[warp * 4 + lane] = add(sigmoid(mixed(lane, 0)), Eps), a.post_next[warp * 4 + lane] = 2.f * sigmoid(mixed(4 + lane, 1));
  const int id = lane & 15;
  float v = mixed(8 + id, 2);
  float top = fmaxf(v, __shfl_xor_sync(~0u, v, 1));
  top = fmaxf(top, __shfl_xor_sync(~0u, top, 2));
  v = exponential(__fsub_rn(v, top));
  auto across = [](float x, int bit) {
    x = add(x, __shfl_xor_sync(~0u, x, bit));
    return add(x, __shfl_xor_sync(~0u, x, bit * 2));
  };
  v = add(div_full(v, across(v, 1)), Eps);
  v = div_full(v, add(across(v, 4), Eps));
#pragma unroll 1
  for (int i = 1; i < 20; ++i) {
    v = div_full(v, add(across(v, 1), Eps));
    v = div_full(v, add(across(v, 4), Eps));
  }
  if (lane < 16) a.comb_next[warp * 16 + lane] = v;
}
}  // namespace

extern "C" long long settle5_size(int which) { return which ? sizeof(Args) : sizeof(Mailbox); }
extern "C" int settle5(const Args* a, cudaStream_t stream) {
  settle5_kernel<<<Blocks, Threads, 0, stream>>>(*a);
  return cudaGetLastError();
}
