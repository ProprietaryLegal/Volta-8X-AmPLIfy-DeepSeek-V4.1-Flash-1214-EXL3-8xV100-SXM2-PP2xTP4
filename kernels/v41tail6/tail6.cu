// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_TAIL6: two steps of the drafter at the end of a round of at most six tokens, one launch each. Only guesses
// depend on them, and the target checks every guess.
//
//   context  the keys a round leaves in the drafter's three caches. The model takes the residual after three layers side
//            by side, [n, 15360], and computes main_proj, main_norm; then for each draft layer wkv, kv_norm, the rotation
//            and the FP8 round trip. What main_norm divides a row by is one number, and kv_norm divides it out again. So
//                key = trip(rotate(kv_norm(M x))),   M = wkv diag(main_norm) main_proj,
//            three matrices of [512, 15360], merged once at load (tail6.py), eight bits a weight and one unit an output
//            and tap. Every card computes every key; nothing passes between the cards.
//   books    VLLM_V41_BOOKS6: `context` right behind the choice of the round's tokens, finding the rows' slots itself, and in one
//            block more the books of that round: what the runner's three small launches (input_batch.py, speculator.py)
//            write into the request's state, the drafter's inputs and their slots.
//   embed    the tokens' packed embedding rows, read from the cards that hold them.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "../v41open6/q5_K.h"

namespace {
constexpr int H = 5120, D = 512, Rows = 6, Layers = 3, Taps = 3, Cards = 4;
constexpr int Tiles = D / 32, Parts = Taps * Tiles;  // blocks of threads a layer; one computes 32 outputs from one tap
constexpr int Warps = 16, Steps = H / Warps / 32;    // a warp takes Steps * 32 of the tap's inputs
constexpr int Turning = D - 64;                      // the last 32 pairs of a key are rotated
constexpr int Supers = H / 256, SuperWords = 11, Each = 4, Threads = 256;  // a q5_K row, as in v41open6/open6.cu
constexpr int MostTokens = 64, Guesses = 5;
}  // namespace

struct Tail6Context {
  const half* tap[Taps];         // [rows, 5120]
  const uint4* code;             // [Layers, Taps, Tiles, 320, 32]: 16 weights a lane, value + 128, in the order of mma.m8n8k4
  const float* unit;             // [Layers, Taps, 512]
  const float* norm[Layers];     // [512]
  const void* positions;         // [rows], int32 or int64 as `wide` says
  const int64_t* slot[Layers];   // [rows]; negative: this row leaves no key
  const float* rope;             // [length, 64] cosines and sines, then the 32 frequencies
  half* cache[Layers];           // [pages, block, 512], a page every `stride` values
  float* sums;                   // [Layers, Taps, Rows, 512]
  int* arrived;                  // [Layers]; 0 between launches
  int64_t stride[Layers], length;
  int block[Layers];
  int rows, wide;
};
// One request's round, `rows` positions checked. `kept`: how many tokens it wrote, 1 to rows.
struct Tail6Books {
  const int64_t* tokens;         // [rows or more], the first `kept` are written
  const int* kept;               // [1]
  const int* table[Layers];      // the request's row of each draft layer's block table, `length` long; 0: no block
  int64_t* map[Layers];          // [Guesses], the slots of the draft rows by layer; several may be one
  int* rejected;                 // [1], rows - kept
  int64_t* last;                 // [1], the last token written
  int* total;                    // [1], the request's tokens so far
  int* all;                      // the request's row of all its tokens
  int* bins;                     // the request's count of each token written
  int* computed;                 // [1], its positions that stand
  int* ids;                      // [Guesses], the drafter's inputs: the last token, then `noise`
  int64_t* at;                   // [Guesses], their positions, below `most`
  int64_t* predicted;            // [Guesses], the positions of the tokens they predict
  int* ends;                     // [1], positions the draft rows end at, at most `most`
  int length[Layers];
  int noise, most;
};
struct Tail6Embed {
  const void* ids;        // [tokens], int32 or int64 as `wide` says
  const uint4* table[Cards];
  half* out;              // [tokens, 5120]
  int64_t vocab;
  int tokens, per_card, wide;
};

namespace {
__device__ __forceinline__ half2 as_half2(uint32_t v) { return *reinterpret_cast<const half2*>(&v); }
__device__ __forceinline__ uint32_t bits(half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }
__device__ __forceinline__ int64_t whole(const void* p, int i, bool wide) {
  return wide ? static_cast<const int64_t*>(p)[i] : int64_t(static_cast<const int*>(p)[i]);
}
__device__ __forceinline__ void product(float (&d)[8], const uint32_t (&a)[2], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
}
// 0x6400 | u is the FP16 number 1024 + u, so the difference is the weight, exactly.
__device__ __forceinline__ uint32_t weights(uint32_t two) {
  return bits(__hsub2(as_half2((two & 0x00ff00ffu) | 0x64006400u), as_half2(0x64806480u)));
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(~0u, x, i);
  return x;
}
__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = fmaxf(x, __shfl_xor_sync(~0u, x, i));
  return x;
}
// The E4M3 round trip with a power of two for its scale, as attend.cu of v41dk23 does it: adding and taking away a power
// of two with the step's size rounds to the step, ties to even. The largest value fixes the scale, so nothing clips.
__device__ __forceinline__ int trip_exponent(float most) {
  const float t = __fmul_rn(fmaxf(most, 1.0e-4f), 1.0f / 448.0f);
  return ((__float_as_int(t) + 0x7fffff) & 0x7f800000) - (6 << 23);
}
__device__ __forceinline__ float trip(float x, int lowest) {
  const float a = fabsf(x), bias = __int_as_float(max(__float_as_int(a) & 0x7f800000, lowest) + (20 << 23));
  return copysignf(__fsub_rn(__fadd_rn(a, bias), bias), x);
}

// Block 0 is no block: a position there has left the window.
__device__ __forceinline__ int64_t slot_of(const int* table, int length, int block, int64_t position) {
  const int id = table[min(position / block, int64_t(length - 1))];
  return id ? int64_t(id) * block + position % block : -1;
}

__device__ void keep_books(const Tail6Context& a, const Tail6Books& b) {
  if (threadIdx.x) return;
  const int kept = *b.kept, total = *b.total;
  const int64_t last = b.tokens[kept - 1], base = whole(a.positions, kept - 1, a.wide) + 1;
  *b.rejected = a.rows - kept;
  *b.last = last;
  *b.total = total + kept;
  *b.computed += kept;
  for (int i = 0; i < kept; ++i) {
    b.all[total + i] = int(b.tokens[i]);
    ++b.bins[b.tokens[i]];
  }
  for (int i = 0; i < Guesses; ++i) {
    b.ids[i] = i ? b.noise : int(last);
    b.at[i] = min(base + i, int64_t(b.most - 1));
    b.predicted[i] = base + i + 1;
    for (int l = 0; l < Layers; ++l) b.map[l][i] = slot_of(b.table[l], b.length[l], a.block[l], base + i);
  }
  *b.ends = int(min(base + Guesses, int64_t(b.most)));
}

struct Codes {  // a lane's weights of 32 inputs
  uint4 w[2];
};

// WithBooks: one block more, for the books, and the slots by the block tables; else by a.slot.
template <bool WithBooks>
__global__ void __launch_bounds__(Warps * 32, 2) tail6_context_kernel(const __grid_constant__ Tail6Context a, const __grid_constant__ Tail6Books b) {
  if (WithBooks && blockIdx.x == Layers * Parts) {
    keep_books(a, b);
    return;
  }
  __shared__ float2 part[Warps][Rows][16];
  __shared__ float every[Rows][Warps];
  __shared__ int turn;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, n = a.rows;
  const int layer = blockIdx.x / Parts, tap = blockIdx.x % Parts / Tiles, tile = blockIdx.x % Tiles;
  {
    const int row = (lane & 3) + (lane >> 4) * 4;
    const bool live = row < n;
    const uint4* wp = a.code + (size_t(blockIdx.x) * (H / 16) + warp * Steps * 2) * 32 + lane;
    const uint4* xp = reinterpret_cast<const uint4*>(a.tap[tap] + row * H + warp * Steps * 32);
    const auto fetch = [&](int j) { return Codes{{__ldcg(wp + 2 * j * 32), __ldcg(wp + (2 * j + 1) * 32)}}; };
    const uint4 none = make_uint4(0, 0, 0, 0);
    float d[8] = {};
    Codes next = fetch(0);
#pragma unroll 1
    for (int j = 0; j < Steps; ++j) {
      const Codes s = next;
      if (j + 1 < Steps) next = fetch(j + 1);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t w[4] = {s.w[i].x, s.w[i].y, s.w[i].z, s.w[i].w};
        const uint4 x0 = live ? __ldg(xp + 4 * j + 2 * i) : none, x1 = live ? __ldg(xp + 4 * j + 2 * i + 1) : none;
        const uint32_t x[4][2] = {{x0.x, x0.y}, {x0.z, x0.w}, {x1.x, x1.y}, {x1.z, x1.w}};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t b[2] = {weights(w[k]), weights(w[k] >> 8)};
          product(d, x[k], b);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const int r = (lane & 1) + (i & 2) + (lane >> 4) * 4, pair = (lane & 12) + (lane & 2) / 2 + (i >> 2) * 2;
      if (r < n) part[warp][r][pair] = make_float2(d[i], d[i + 1]);
    }
  }
  __syncthreads();
  if (t < n * 16) {
    const int r = t / 16, pair = t % 16, first = tile * 32 + pair * 2;
    float2 v = part[0][r][pair];
#pragma unroll
    for (int w = 1; w < Warps; ++w) v.x += part[w][r][pair].x, v.y += part[w][r][pair].y;
    const float2 unit = __ldg(reinterpret_cast<const float2*>(a.unit + (layer * Taps + tap) * D + first));
    *reinterpret_cast<float2*>(a.sums + ((layer * Taps + tap) * Rows + r) * D + first) = make_float2(v.x * unit.x, v.y * unit.y);
  }
  __threadfence();
  __syncthreads();
  if (!t) turn = atomicAdd(a.arrived + layer, 1);
  __syncthreads();
  if (turn != Parts - 1) return;

  // The layer's last block: thread t takes output t of every row.
  __threadfence();
  if (!t) a.arrived[layer] = 0;
  float v[Rows];
  const float* const sums = a.sums + layer * Taps * Rows * D + t;
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    if (r >= n) break;
    v[r] = 0.f;
#pragma unroll
    for (int p = 0; p < Taps; ++p) v[r] += __ldcg(sums + (p * Rows + r) * D);
    const float sum = warp_sum(v[r] * v[r]);
    if (!lane) every[r][warp] = sum;
  }
  __syncthreads();
  const float weight = __ldg(a.norm[layer] + t);
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    if (r >= n) break;
    float sum = every[r][0];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum += every[r][w];
    v[r] = __half2float(__float2half_rn(v[r] * rsqrtf(sum / D + 1.0e-20f) * weight));
    if (warp >= Turning / 32) {
      const int64_t position = whole(a.positions, r, a.wide);
      const int i = (t - Turning) >> 1;
      float c, s;
      if (position < a.length) {
        c = a.rope[position * 64 + i], s = a.rope[position * 64 + 32 + i];
      } else {
        const float angle = float(position) * a.rope[a.length * 64 + i];
        c = cosf(angle), s = sinf(angle);
      }
      const float other = __shfl_xor_sync(~0u, v[r], 1);
      v[r] = __half2float(__float2half_rn(t & 1 ? other * s + v[r] * c : v[r] * c - other * s));
    }
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    if (r >= n) break;
    const float most = warp_max(fabsf(v[r]));
    if (!lane) every[r][warp] = most;
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    if (r >= n) break;
    const float* const group = every[r] + (warp & ~3);  // 128 values share a scale
    const int64_t slot = !WithBooks ? a.slot[layer][r] : r < *b.kept ? slot_of(b.table[layer], b.length[layer], a.block[layer], whole(a.positions, r, a.wide)) : -1;
    if (slot >= 0)
      a.cache[layer][slot / a.block[layer] * a.stride[layer] + slot % a.block[layer] * D + t] =
          __float2half_rn(trip(v[r], trip_exponent(fmaxf(fmaxf(group[0], group[1]), fmaxf(group[2], group[3])))));
  }
}

// Four of a token's twenty packed blocks.
__global__ void tail6_embed_kernel(const __grid_constant__ Tail6Embed a) {
  __shared__ uint4 raw[Each * SuperWords];
  const int tid = threadIdx.x, row = blockIdx.x / (Supers / Each), first = blockIdx.x % (Supers / Each) * Each;
  if (tid < Each * SuperWords) {
    // The anchor of a step that writes nothing may be no token at all; its guesses are thrown away.
    const int64_t id = whole(a.ids, row, a.wide), token = id < 0 ? 0 : id >= a.vocab ? a.vocab - 1 : id;
    raw[tid] = a.table[token / a.per_card][(token % a.per_card * Supers + first) * SuperWords + tid];
  }
  __syncthreads();
  const Super& x = reinterpret_cast<const Super*>(raw)[tid / 64];
  const int il = tid % 64 / 16, ir = tid % 16;
  const uint8_t *ql = x.low + 32 * il + 2 * ir, *qh = x.high + 2 * ir;
  half2* out = reinterpret_cast<half2*>(a.out + size_t(row) * H + (first + tid / 64) * 256 + 64 * il + 2 * ir);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    uint8_t sc, m;
    const int bit = 2 * il + k;
    scale_min(bit, x.scales, sc, m);
    const float scale = __half2float(__low2half(x.dm)) * sc, least = __half2float(__high2half(x.dm)) * m;
    out[16 * k] = __halves2half2(decoded(scale, least, ql[0], qh[0], k, bit), decoded(scale, least, ql[1], qh[1], k, bit));
  }
}
}  // namespace

extern "C" int tail6_share(void* base, void* handle) { return cudaIpcGetMemHandle(static_cast<cudaIpcMemHandle_t*>(handle), base); }
extern "C" int tail6_context(const Tail6Context* a, cudaStream_t stream) {
  if (a->rows < 1 || a->rows > Rows) return cudaErrorInvalidValue;
  tail6_context_kernel<false><<<Layers * Parts, Warps * 32, 0, stream>>>(*a, Tail6Books{});
  return cudaGetLastError();
}
extern "C" int tail6_books(const Tail6Context* a, const Tail6Books* b, cudaStream_t stream) {
  if (a->rows < 1 || a->rows > Rows) return cudaErrorInvalidValue;
  tail6_context_kernel<true><<<Layers * Parts + 1, Warps * 32, 0, stream>>>(*a, *b);
  return cudaGetLastError();
}
extern "C" int tail6_embed(const Tail6Embed* a, cudaStream_t stream) {
  if (a->tokens < 1 || a->tokens > MostTokens) return cudaErrorInvalidValue;
  tail6_embed_kernel<<<a->tokens * (Supers / Each), Threads, 0, stream>>>(*a);
  return cudaGetLastError();
}
