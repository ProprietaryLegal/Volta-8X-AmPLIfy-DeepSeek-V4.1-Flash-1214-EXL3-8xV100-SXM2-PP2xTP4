// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_CHOOSE6: a target layer's router for the six rows of a round in one launch: the 384 scores of a row, and its six
// experts with their weights.
//
// It stands for two: v41retry's gate (folded<1, 4>) and the router's _live_pick6 or _astra_pick6. The same bytes: every sum
// in their order, and slim_route.cu's instructions for the exponential, the root and the division.
//
// A block makes the scores of Per experts for all six rows, turns them into what the choice needs and writes them down. The
// block that writes last chooses, one warp a row. So no block waits for another.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
#ifdef LATE6  // one more block, for the settle before this launch (kernels/v41late6)
#include "../v41late6/balance.cuh"
#endif

#ifndef PER
#define PER 2
#endif

namespace {
constexpr int Rows = 6, Hidden = 5120, Experts = 384, Top = 6, Per = PER, Blocks = Experts / Per;
constexpr int Groups = 20, Wide = 8, Parts = 4, Chain = 8;  // a group: 256 places in 32 chains of 8; a thread has four of them
constexpr int Threads = 32 * Rows, Own = Experts / 32;      // the choice: a warp a row, twelve experts a lane
static_assert(Experts % Per == 0 && Groups * Wide * Parts * Chain == Hidden && Groups * Wide <= Threads && Per * Rows <= Threads);

// Between the blocks of one launch. The count is 0 before every launch.
struct alignas(16) Work {
  float2 scored[Rows][Experts];  // the score, and the score with the expert's bias
  int count;                     // of the blocks that have written theirs
};
struct Args {
  const half* x;           // [6, 5120]
  const uint16_t* gate;    // [384, 5120] BF16
  const float* bias;       // [384]
  const int *tokens, *drafts;  // [6], [1]; both null: every row counts
  int dead;                // a draft with this token takes row 0's experts (live_rows.py)
  Work* work;
  float* weights;          // [6, 6]
  int* experts;            // [6, 6]
#ifdef LATE6
  late6::Late late;
#endif
};

__device__ __forceinline__ float bf16(const uint4& v, int i) {
  return __uint_as_float(unsigned(reinterpret_cast<const uint16_t*>(&v)[i]) << 16);
}

// sqrt(softplus(g)) as the router's program makes it.
__device__ __forceinline__ float score_of(float g) {
  float s = g;
  if (!(g > 20.f)) {
    float ex;
    asm("ex2.approx.f32 %0,%1;" : "=f"(ex) : "f"(__fmul_rn(fminf(g, 20.f), __uint_as_float(0x3fb8aa3bu))));
    s = logf(__fadd_rn(1.f, ex));
  }
  asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(s) : "f"(s));
  return s;
}

// One of twelve, and the largest of them in place 0; on a tie the lowest expert stays.
struct Best {
  int order[Own], at[Own];
  float score[Own];
};

__device__ __forceinline__ void choose(const Args& a, int row, int lane, bool dead) {
  const float4* from = reinterpret_cast<const float4*>(a.work->scored[dead ? 0 : row]) + lane * (Own / 2);
  int order[Own];
  float score[Own];
#pragma unroll
  for (int i = 0; i < Own / 2; ++i) {
    const float4 v = __ldcg(from + i);
    score[2 * i] = v.x, score[2 * i + 1] = v.z;
    const int o0 = __float_as_int(v.y), o1 = __float_as_int(v.w);
    order[2 * i] = o0 >= 0 ? o0 : o0 ^ INT_MAX, order[2 * i + 1] = o1 >= 0 ? o1 : o1 ^ INT_MAX;
  }
  float chosen[Top];
  int expert[Top];
#pragma unroll 1
  for (int j = 0; j < Top; ++j) {
    Best b;
#pragma unroll
    for (int i = 0; i < Own; ++i) b.order[i] = order[i], b.at[i] = i, b.score[i] = score[i];
#pragma unroll
    for (int d = 1; d < Own; d *= 2)
#pragma unroll
      for (int i = 0; i + d < Own; i += 2 * d)
        if (b.order[i + d] > b.order[i]) b.order[i] = b.order[i + d], b.at[i] = b.at[i + d], b.score[i] = b.score[i + d];
    int most = b.order[0];
#pragma unroll
    for (int d = 16; d; d /= 2) most = max(most, __shfl_xor_sync(~0u, most, d));
    const int who = __ffs(__ballot_sync(~0u, b.order[0] == most)) - 1;  // a lane's experts lie together: the lowest lane has the lowest
    const float s = __shfl_sync(~0u, b.score[0], who);
    const int id = __shfl_sync(~0u, lane * Own + b.at[0], who);
#pragma unroll
    for (int k = 0; k < Top; ++k)
      if (k == j) chosen[k] = s, expert[k] = id;
#pragma unroll
    for (int i = 0; i < Own; ++i)
      if (lane == who && i == b.at[0]) order[i] = INT_MIN;
  }
  const float total = __fadd_rn(__fadd_rn(__fadd_rn(chosen[0], chosen[4]), chosen[2]), __fadd_rn(__fadd_rn(chosen[1], chosen[5]), chosen[3]));
  const float below = __fadd_rn(total, 1e-20f);
  if (lane >= Top) return;
  float mine = chosen[0], part;
  int id = expert[0];
#pragma unroll
  for (int k = 1; k < Top; ++k)
    if (k == lane) mine = chosen[k], id = expert[k];
  asm("div.full.f32 %0,%1,%2;" : "=f"(part) : "f"(mine), "f"(below));
  a.weights[row * Top + lane] = __fmul_rn(part, 1.5f);
  a.experts[row * Top + lane] = id;
}

__global__ void __launch_bounds__(Threads) choose6_kernel(const __grid_constant__ Args a) {
#ifdef LATE6
  if (blockIdx.x == Blocks) return late6::coefficients(a.late);
#endif
  __shared__ __align__(16) float sums[Per][Rows][Groups];
  __shared__ int last;
  const int tid = threadIdx.x, row = tid >> 5, first = blockIdx.x * Per;
  const bool dead = a.tokens && row && a.tokens[row] == a.dead && *a.drafts;  // read now, needed only by the block that chooses
  if (tid < Groups * Wide) {
    const int group = tid / Wide, lane = tid % Wide, start = (group * 32 + lane) * Chain;
    const uint4* w = reinterpret_cast<const uint4*>(a.gate + first * Hidden + start);
    const uint4* from = reinterpret_cast<const uint4*>(a.x + start);
    uint4 b[Per][Parts], v[Parts];
#pragma unroll
    for (int e = 0; e < Per; ++e)
#pragma unroll
      for (int p = 0; p < Parts; ++p) b[e][p] = __ldcs(w + e * (Hidden / 8) + p * Wide);
#pragma unroll
    for (int p = 0; p < Parts; ++p) v[p] = __ldg(from + p * Wide);
#pragma unroll 1
    for (int r = 0; r < Rows; ++r) {
      uint4 next[Parts];
      from += Hidden / 8;
      if (r < Rows - 1)  // the next row comes while this one is multiplied
#pragma unroll
        for (int p = 0; p < Parts; ++p) next[p] = __ldg(from + p * Wide);
      float dot[Per][Parts] = {};
#pragma unroll
      for (int i = 0; i < Chain; ++i)
#pragma unroll
        for (int p = 0; p < Parts; ++p) {
          const float value = __half2float(reinterpret_cast<const half*>(&v[p])[i]);
#pragma unroll
          for (int e = 0; e < Per; ++e) dot[e][p] = fmaf(value, bf16(b[e][p], i), dot[e][p]);
        }
#pragma unroll
      for (int e = 0; e < Per; ++e) {
        float sum = __fadd_rn(__fadd_rn(dot[e][0], dot[e][2]), __fadd_rn(dot[e][1], dot[e][3]));
#pragma unroll
        for (int d = Wide / 2; d; d /= 2) sum = __fadd_rn(sum, __shfl_xor_sync(~0u, sum, d, Wide));
        if (!lane) sums[e][r][group] = sum;
      }
#pragma unroll
      for (int p = 0; p < Parts; ++p) v[p] = next[p];
    }
  }
  __syncthreads();
  if (tid < Per * Rows) {
    const int e = tid / Rows, r = tid % Rows;
    float total = 0.f;
#pragma unroll 1
    for (int g = 0; g < Groups / 4; ++g) {
      const float4 v = reinterpret_cast<const float4*>(sums[e][r])[g];
      total = __fadd_rn(total, __fadd_rn(__fadd_rn(v.x, v.z), __fadd_rn(v.y, v.w)));
    }
    const float s = score_of(total);
    a.work->scored[r][first + e] = make_float2(s, __fadd_rn(s, __ldg(a.bias + first + e)));
    __threadfence();  // this thread's words are there before its block is counted
  }
  __syncthreads();
  if (!tid) last = atomicAdd(&a.work->count, 1) == Blocks - 1;
  __syncthreads();
  if (!last) return;
  if (!tid) a.work->count = 0;
  __threadfence();
  choose(a, row, tid & 31, dead);
}
}  // namespace

extern "C" int choose6_work() { return sizeof(Work); }
// Every tensor contiguous; the input, the gate and the work space aligned to 16 bytes. With LATE6 six places more: a settle's partial sums
// (null: none waits), its scales and bases, and where the coefficients go. Returns the runtime's error.
extern "C" int choose6(void* const* at, int dead, cudaStream_t stream) {
  Args a{static_cast<const half*>(at[0]), static_cast<const uint16_t*>(at[1]), static_cast<const float*>(at[2]), static_cast<const int*>(at[3]),
               static_cast<const int*>(at[4]), dead, static_cast<Work*>(at[5]), static_cast<float*>(at[6]), static_cast<int*>(at[7])};
  int blocks = Blocks;
#ifdef LATE6
  auto f = [&](int i) { return static_cast<float*>(at[8 + i]); };
  a.late = {f(0), f(1), f(2), f(3), f(4), f(5)}, blocks += a.late.sums != nullptr;
#endif
  choose6_kernel<<<blocks, Threads, 0, stream>>>(a);
  return cudaGetLastError();
}
