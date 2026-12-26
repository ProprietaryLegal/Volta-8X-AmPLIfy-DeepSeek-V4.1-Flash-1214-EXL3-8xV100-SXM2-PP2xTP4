// SPDX-License-Identifier: Apache-2.0
// The drafter's five picks in one launch. Pick s is the argmax over the vocabulary of
//   (logits[s][v] + w[v] . e(previous token)) / T + G(key, position, v)        (T = 0: no / T, no G)
// lowest id on a tie: the tokens of markov_shard.py and markov_coupled.py. They need the
// previous pick, so the engine runs block scan, shard maximum, four-card sum and pick five
// times over, 20 launches, and reads the whole 16.5 MB table each time.
//
// Here one thread owns one vocabulary row and the blocks stay on the card for all five picks.
// A 4-bit copy of the table (4.1 MB) ranks the rows, and only those that may still win get the
// exact product from their BF16 row:
//   w . e = scale (q . e8) se + error,  |error| <= |w - scale q| |e| + |scale q| |e - se e8|.
// The two errors are rounding noise over 256 terms, so they stay near a sixteenth of that
// limit: 5.3 sixteenths was the largest of 19 million rows of the real table. kSure takes 6.4.
// A row left out wrongly would be a different guess for the target to check, not a different
// text; test_tokens.py counts none. `floor` holds the card's best lower bound, for all blocks.
// Between two picks: the last block to arrive reduces the card's maxima, exchanges them with
// the other three cards (pick.cuh), and raises the flag the other blocks wait on.
//
// So every block of a card must be in before a pick can end, on all four cards at once, and a
// second worker on the same cards may be waiting there the same way (settle6, slim_settle and
// v41_push_hc6: 60 blocks that each fill a unit, for their twins on the other cards). Hence 43
// blocks that each fill a unit too, not 127 small ones that leave no unit empty: where these are
// in, 37 units stay empty, and settle6, which needs 20 at once, goes on and ends.
// THAT IS NOT ENOUGH beside a launch with much shared memory. Units come in pairs with one split
// of their memory; these blocks have little, so only 4 units are open to attend6, whose rows need
// ten. A server of ours stood still that way. Two workers on a card need the context to
// prefer shared memory (cuCtxSetCacheConfig), or 72 KB asked for here.
//
// Live rows (a.trust set): the confidence head gives each draft's chance p of being confirmed
// if the ones before it are. A round that checks n drafts keeps 1 + p1 + p1 p2 + ... tokens and
// takes 1 - row_cost (5 - n) of a full round; the n with the best ratio stays, later drafts
// become `dead`, whose rows the target's router gives no experts of their own.
#include <cuda_fp16.h>

#include <climits>

#include "pick.cuh"

namespace {
constexpr int kThreads = 256, kWarps = kThreads / 32, kRank = dk::kMarkovRank;
constexpr int kWide = 3 * kThreads, kWideWarps = kWide / 32;  // of tokens_kernel
constexpr float kLow = -INFINITY, kSure = 0.4f;

// Floats as integers in the same order, for atomicMax.
__device__ __forceinline__ int ordered(float v) {
  const int i = __float_as_int(v);
  return i < 0 ? i ^ 0x7fffffff : i;
}
__device__ __forceinline__ float unordered(int i) {
  return __int_as_float(i < 0 ? i ^ 0x7fffffff : i);
}
__device__ __forceinline__ float bf16(uint32_t bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ int dot4(uint32_t nibbles, int e, int sum) {  // bytes 0..15 are the same signed
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(sum) : "r"(nibbles), "r"(e), "r"(sum));
  return sum;
}

constexpr int kIdBits = 20, kIdMask = (1 << kIdBits) - 1;
// How many drafts to check: most tokens per time.
__device__ __forceinline__ int worth(const float* trust, float cost) {
  if (cost < 0.f) return dk::kDraftRows;  // this request's drafts are checked elsewhere
  float chain = 1.f, tokens = 1.f, best = 1.f / (1.f - dk::kDraftRows * cost);
  int n = 0;
#pragma unroll
  for (int i = 0; i < dk::kDraftRows; ++i) {
    chain /= 1.f + expf(-trust[i]);
    tokens += chain;
    const float rate = tokens / (1.f - (dk::kDraftRows - 1 - i) * cost);
    if (rate > best) best = rate, n = i + 1;
  }
  return n;
}

__global__ void __launch_bounds__(kWide, 1)
    tokens_kernel(const __grid_constant__ dk::TokensArgs a) {
  __shared__ float e[kRank];
  __shared__ union { signed char byte[kRank]; int word[kRank / 4]; } e8;
  __shared__ Best part[kWideWarps];
  __shared__ int token, turn, lift[kWideWarps];
  __shared__ float bar;  // no row below this can win
  __shared__ uint32_t begin;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, blocks = gridDim.x;
  const int v = blockIdx.x * kWide + t;
  const bool live = v < a.count;
  volatile int* const flag = a.flag;

  float x[dk::kDraftRows];
#pragma unroll
  for (int s = 0; s < dk::kDraftRows; ++s) x[s] = live ? __half2float(a.logits[s * a.stride + v]) : kLow;
  const float4 row = live ? a.row[v] : make_float4(0.f, 0.f, 0.f, 0.f);  // scale, |w - scale q|, max(|w|, |scale q|)
  const float given = *a.temperature;
  const bool noisy = given > 0.f;
  const float temperature = noisy ? given * a.temperature_scale : 1.f;
  if (!t) {
    begin = uint32_t(flag[0]);  // before this block's first arrival, so before anyone can raise it
    const int64_t first = *a.anchor;
    token = int(first < 0 ? 0 : first >= a.vocab ? a.vocab - 1 : first);
  }
  __syncthreads();

#pragma unroll 1
  for (int s = 0; s < dk::kDraftRows; ++s) {
    const float4 prev = a.token[token];  // se, 1 / se, |e|, sum of e8
    if (t < kRank) {
      const float value = __half2float(a.embed[int64_t(token) * kRank + t]);
      e[t] = value;
      e8.byte[t] = static_cast<signed char>(__float2int_rn(value * prev.y));
    }
    const float noise = noisy && live ? keyed_noise(row_seed(*a.key, a.positions[s]), uint32_t(a.start + v)) : 0.f;
    const auto score = [&](float logit) { return logit / temperature + noise; };
    float high = kLow, low = kLow;
    __syncthreads();
    if (live) {
      const uint4* code = a.code + size_t(v) * (kRank / 32);
      int sum = 0;
#pragma unroll
      for (int i = 0; i < kRank / 32; ++i) {
        const uint4 q = __ldg(code + i);
        const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sum = dot4(w[j] & 0x0f0f0f0fu, e8.word[8 * i + 2 * j], sum);
          sum = dot4((w[j] >> 4) & 0x0f0f0f0fu, e8.word[8 * i + 2 * j + 1], sum);
        }
      }
      // The nibbles are q + 8. The last term: the exact sum is FP32 as well.
      const float near = x[s] + row.x * prev.x * float(sum - 8 * __float2int_rn(prev.w));
      const float bound = kSure * (row.y * prev.z + row.z * a.token_error[token]) + row.z * prev.z * 3e-5f;
      high = score(near + bound), low = score(near - bound);
    }
#pragma unroll
    for (int i = 16; i; i >>= 1) low = fmaxf(low, __shfl_xor_sync(~0u, low, i));
    if (!lane) lift[warp] = ordered(low);
    __syncthreads();
    if (!t) {
      int m = lift[0];
#pragma unroll
      for (int i = 1; i < kWideWarps; ++i) m = max(m, lift[i]);
      bar = unordered(max(m, atomicMax(a.floor + s, m)));
    }
    __syncthreads();
    // Exact products, one row a warp at a time, most promising first.
    Best best{kLow, 0x7fffffff};
    bool again;
    do {
      __syncthreads();
      const float limit = bar;
      const Best top = warp_best({high >= limit ? high : kLow, lane});
      if (top.value > kLow) {
        const int at = blockIdx.x * kWide + warp * 32 + top.id;
        const uint4 w = *reinterpret_cast<const uint4*>(a.weight + size_t(at) * kRank + lane * 8);
        const uint32_t h[4] = {w.x, w.y, w.z, w.w};
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sum = fmaf(bf16(h[j] & 0xffffu), e[lane * 8 + 2 * j], sum);
          sum = fmaf(bf16(h[j] >> 16), e[lane * 8 + 2 * j + 1], sum);
        }
#pragma unroll
        for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(~0u, sum, i);
        const float exact = __shfl_sync(~0u, score(x[s] + sum), top.id);
        best = better(best, {exact, a.start + at});
        if (lane == top.id) high = kLow;
      }
      if (!lane) part[warp] = best;
      __syncthreads();
      float m = limit;
#pragma unroll
      for (int i = 0; i < kWideWarps; ++i) m = fmaxf(m, part[i].value);
      again = __syncthreads_or(high > kLow && high >= m);
      if (!t) bar = fmaxf(m, unordered(static_cast<volatile int*>(a.floor)[s]));
    } while (again);
    if (!t) {
      best = part[0];
#pragma unroll
      for (int i = 1; i < kWideWarps; ++i) best = better(best, part[i]);
      a.best[blockIdx.x] = {__float_as_int(best.value), best.id};
      __threadfence();
      turn = atomicAdd(a.arrived, 1);
    }
    __syncthreads();
    if (turn == blocks - 1) {
      best = {kLow, 0x7fffffff};
#pragma unroll 1
      for (int b = t; b < blocks; b += kWide) {
        const int2 one = __ldcg(a.best + b);
        best = better(best, {__int_as_float(one.x), one.y});
      }
      best = warp_best(best);
      float sure = a.trust && t < kRank ? e[t] * a.trust_embed[t] : 0.f;
#pragma unroll
      for (int i = 16; i; i >>= 1) sure += __shfl_xor_sync(~0u, sure, i);
      if (!lane) part[warp] = best, lift[warp] = __float_as_int(sure);
      __syncthreads();
      if (!t) {
#pragma unroll
        for (int i = 1; i < kWideWarps; ++i) best = better(best, part[i]), sure += __int_as_float(lift[i]);
        if (a.trust) {
          float* const sum = a.trust + dk::kDraftRows;  // the last block is another one each time
          sum[s] = sure + a.trust[s];
          // The winner's count goes with its id, so the four cards cannot disagree.
          if (s == dk::kDraftRows - 1) best.id = (best.id & kIdMask) | worth(sum, *a.row_cost) << kIdBits;
        }
        part[0] = best;
      }
      __syncthreads();
      exchange(a.box, a.rank, part, 1);
      __syncthreads();
      if (!t) {
        int id = part[0].id;
        if (a.trust) {
          const int live_rows = s == dk::kDraftRows - 1 ? id >> kIdBits : dk::kDraftRows;
          id &= kIdMask;
          a.tokens[s] = id == a.dead ? 0 : id;
          for (int i = live_rows; i < dk::kDraftRows; ++i) a.tokens[i] = a.dead;
        } else {
          a.tokens[s] = id;
        }
        token = min(id, a.vocab - 1);  // no number at all in the logits: the engine's reserved id
        *a.arrived = 0;
        if (s == dk::kDraftRows - 1)
          for (int i = 0; i < dk::kDraftRows; ++i) a.floor[i] = INT_MIN;
        flag[1] = token;
        __threadfence();
        flag[0] = int(begin + s + 1);
      }
    } else if (s + 1 < dk::kDraftRows && !t) {
      while (uint32_t(flag[0]) != begin + s + 1) {}
      __threadfence();
      token = flag[1];
    }
    __syncthreads();
  }
}

// x * rsqrt(mean(x * x) + 1e-20) * w, FP32 in, FP16 out: the drafter's last norm, one block a row.
__global__ void __launch_bounds__(kThreads, 2)
    head_input_kernel(const float* __restrict__ x, const float* __restrict__ w, half* __restrict__ y,
                      const float* __restrict__ trust_w, float* __restrict__ trust) {
  constexpr int kEach = dk::kHidden / kThreads;
  __shared__ float part[kWarps];
  const int t = threadIdx.x, lane = t & 31;
  x += blockIdx.x * dk::kHidden, y += blockIdx.x * dk::kHidden;
  float v[kEach], sum = 0.f;
#pragma unroll
  for (int i = 0; i < kEach; ++i) v[i] = __ldg(x + i * kThreads + t), sum = fmaf(v[i], v[i], sum);
#pragma unroll
  for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(~0u, sum, i);
  if (!lane) part[t >> 5] = sum;
  __syncthreads();
  sum = part[0];
#pragma unroll
  for (int i = 1; i < kWarps; ++i) sum += part[i];
  const float r = rsqrtf(sum / dk::kHidden + 1e-20f);
  if (trust) {
    float sure = 0.f;
    float* const to = trust + blockIdx.x;
#pragma unroll
    for (int i = 0; i < kEach; ++i) sure = fmaf(v[i], __ldg(trust_w + i * kThreads + t), sure);
#pragma unroll
    for (int i = 16; i; i >>= 1) sure += __shfl_xor_sync(~0u, sure, i);
    __syncthreads();
    if (!lane) part[t >> 5] = sure;
    __syncthreads();
    if (!t) {
#pragma unroll
      for (int i = 1; i < kWarps; ++i) sure += part[i];
      *to = sure;
    }
  }
#pragma unroll
  for (int i = 0; i < kEach; ++i) y[i * kThreads + t] = __float2half_rn(v[i] * r * __ldg(w + i * kThreads + t));
}
}  // namespace

void dk::head_input(const float* x, const float* w, half* y, const float* trust_w, float* trust, int rows,
                    cudaStream_t stream) {
  static_assert(kHidden % kThreads == 0, "whole threads");
  head_input_kernel<<<rows, kThreads, 0, stream>>>(x, w, y, trust_w, trust);
}
void dk::draft_tokens(const TokensArgs& a, cudaStream_t stream) {
  tokens_kernel<<<(a.count + kWide - 1) / kWide, kWide, 0, stream>>>(a);
}
