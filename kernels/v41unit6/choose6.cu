// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_UNIT6: v41choose6's launch (the 384 scores of a round's six rows, a row's six experts and their weights) with one
// block a unit. The same bytes: every sum in the same order, and the same instructions for the exponential, the root and the
// division.
//
// 75 blocks have a fifth of the 5,120 places for 25 experts each, so that a unit reads a fifth of the rows and not all of them;
// two blocks have the nine experts that are left, over all places. A warp has a group of 256 places, a lane one chain of eight;
// it keeps them of all six rows in FP32. It asks for the weights of the expert after the next one only when it begins with one:
// with all of them asked for at once the program's own next lines would wait behind 4 MB of weights. Two blocks more, three
// rows each, wait for the fifths, add them, make the scores and choose. With the settle's block that is one for each of the 80
// units, so that who waits keeps nobody out.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
#ifdef LATE6  // one more block, for the settle before this launch (kernels/v41late6)
#include "../v41late6/balance.cuh"
#endif
#ifdef STAMPS
#include "stamps.cuh"
#define CLOCK(k, after) clocks[k] = stamps::now(after)
#else
#define STAMP(k, after)
#define STAMPS_BEGIN
#define STAMPS_END(last_warp)
#define STAMPS_NEXT
#define CLOCK(k, after)
#define stamps_t 0
#endif

namespace {
constexpr int Rows = 6, Hidden = 5120, Experts = 384, Top = 6;
constexpr int Fifths = 5, Each = 15, Per = 5, Sets = 5, Slots = Per * Sets;  // Each: a fifth's blocks; Per: a thread's experts; Slots: a block's sums
constexpr int Even = Fifths * Each, Rest = Experts - Each * Slots, Scoring = Even + 2, Choosers = 2, Blocks = Scoring + Choosers;  // Rest: the last two blocks' experts, five and four
constexpr int Groups = 4, Chain = 8, Line = Hidden / Chain;  // a fifth's groups of 256 places; a row's or an expert's numbers, in 16 bytes
constexpr int Places = 32 * Groups, Threads = Sets * Places;
#ifndef AHEAD
#define AHEAD 2
#endif
constexpr int Ahead = AHEAD;  // how many experts' weights a thread has asked for and not used
constexpr int Parts = 3, Own = Experts / Parts / 32, Mine = Rows / Choosers;  // the choice: a row's warps, a lane's experts, a block's rows
constexpr uint64_t Patience = 10'000'000'000;          // ns; no launch comes near it
static_assert(Fifths * Places * Chain == Hidden && Threads >= 32 * Parts * Mine && Threads >= 32 * Rows && Own == 4 && Rest == 2 * Per - 1 && Sets == Fifths);

// A fifth of a score's sum, as it goes from the blocks that multiply to the one that chooses: never 0, for no instruction makes a
// number with the bits of Unseen. All 0 before every launch.
constexpr unsigned Unseen = 0xffa5a5a5u;
struct alignas(16) Work {
  unsigned part[Fifths][Rows][Experts];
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

// Six rows of a warp's chains, joined 16 8 4 2 1 apart. Two rows at a time a lane keeps the one that its number names, so
// that eight shuffles do for thirty. Lane 4 (row / 4) + 8 (row / 2 % 2) + 16 (row % 2) has the sum of `row`.
__device__ __forceinline__ float joined(const float (&d)[Rows], int lane) {
  float s[Rows / 2];
#pragma unroll
  for (int k = 0; k < Rows / 2; ++k) {
    const float keep = lane & 16 ? d[2 * k + 1] : d[2 * k], give = lane & 16 ? d[2 * k] : d[2 * k + 1];
    s[k] = __fadd_rn(keep, __shfl_xor_sync(~0u, give, 16));
  }
  const float keep = lane & 8 ? s[1] : s[0], give = lane & 8 ? s[0] : s[1];
  const float low = __fadd_rn(keep, __shfl_xor_sync(~0u, give, 8)), high = __fadd_rn(s[2], __shfl_xor_sync(~0u, s[2], 8));
  float t = __fadd_rn(lane & 4 ? high : low, __shfl_xor_sync(~0u, lane & 4 ? low : high, 4));
  t = __fadd_rn(t, __shfl_xor_sync(~0u, t, 2));
  return __fadd_rn(t, __shfl_xor_sync(~0u, t, 1));
}

struct GroupSums {
  float of[Slots][Rows][Groups];
};
struct Found {
  int order, expert;
};
struct Choosing {
  float score[Mine][Experts];
  Found list[Mine][Parts][Top];  // a warp's best six, the best first
  float best[Mine][Top];         // a row's
  int expert[Mine][Top];
};
union Shared {
  GroupSums sums;
  Choosing choosing;
};

__device__ __forceinline__ uint64_t now() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Read again at every call: the compiler takes __ldcv for one that it may read once, before the loop that waits.
__device__ __forceinline__ uint4 fresh(const uint4* src) {
  uint4 value;
  asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w) : "l"(src) : "memory");
  return value;
}

__device__ __forceinline__ bool dead(const Args& a, int row) { return row && a.tokens && a.tokens[row] == a.dead && *a.drafts; }

// The six best of 384 of this block's rows, `from` and the two after it; on a tie the lowest expert. The first of two turns is over nothing: it brings the program, while
// the scores are being made.
template <class T>
__device__ __forceinline__ void choose(const Args& a, Choosing& in, int from, T&& clocks) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, row = warp / Parts, third = warp % Parts;
  const int first = third * (Experts / Parts) + lane * Own;
  float bias[Own];
#pragma unroll
  for (int i = 0; i < Own; ++i) bias[i] = __ldg(a.bias + first + i);
#pragma unroll 1
  for (int turn = 0; turn < 2; ++turn) {
    unsigned v[Fifths][Own];
    const uint64_t until = now() + Patience;
    bool missing;
    unsigned looks = 0;
    do {
      missing = false;
#pragma unroll
      for (int f = 0; f < Fifths; ++f) {
        const uint4 w = fresh(reinterpret_cast<const uint4*>(a.work->part[f][from + row] + first));
        v[f][0] = w.x, v[f][1] = w.y, v[f][2] = w.z, v[f][3] = w.w;
        missing |= !w.x || !w.y || !w.z || !w.w;
      }
      if (!(++looks & 63) && now() > until) {
#ifdef SAYS  // a test build goes on with what there is, so that the numbers are wrong
        break;
#endif
        asm volatile("trap;");
      }
    } while (turn && __any_sync(~0u, missing));
    CLOCK(9, 0);
    if (turn)
#pragma unroll
      for (int f = 0; f < Fifths; ++f) *reinterpret_cast<uint4*>(a.work->part[f][from + row] + first) = make_uint4(0, 0, 0, 0);
    int order[Own], at[Own];
#pragma unroll
    for (int i = 0; i < Own; ++i) {
      float total = 0.f;
#pragma unroll
      for (int f = 0; f < Fifths; ++f) total = __fadd_rn(total, __uint_as_float(v[f][i] ^ Unseen));
      const float s = score_of(total);
      const int o = __float_as_int(__fadd_rn(s, bias[i]));
      order[i] = o >= 0 ? o : o ^ INT_MAX, at[i] = first + i;
      in.score[row][first + i] = s;
    }
    // A lane's four in line; only neighbours change places, and only for a larger one, so that of two alike the lower stays first.
#pragma unroll
    for (int step = 0; step < Own; ++step)
#pragma unroll
      for (int i = step & 1; i + 1 < Own; i += 2) {
        const bool up = order[i + 1] > order[i];
        const int o = order[i], p = at[i];
        order[i] = up ? order[i + 1] : o, at[i] = up ? at[i + 1] : p;
        order[i + 1] = up ? o : order[i + 1], at[i + 1] = up ? p : at[i + 1];
      }
#pragma unroll 1
    for (int j = 0; j < Top; ++j) {
      int most = order[0];
#pragma unroll
      for (int d = 16; d; d /= 2) most = max(most, __shfl_xor_sync(~0u, most, d));
      const int who = __ffs(__ballot_sync(~0u, order[0] == most)) - 1;  // the lowest lane has the lowest experts
      const int expert = __shfl_sync(~0u, at[0], who);
      if (!lane) in.list[row][third][j] = {most, expert};
      const bool mine = lane == who;
#pragma unroll
      for (int i = 0; i + 1 < Own; ++i) order[i] = mine ? order[i + 1] : order[i], at[i] = mine ? at[i + 1] : at[i];
      order[Own - 1] = mine ? INT_MIN : order[Own - 1];
    }
    CLOCK(10, 0);
    __syncthreads();
    // A lane has one of its warp's six; its place in the row is its own place and those in the row's other two lists before it.
    if (lane < Top) {
      const Found own = in.list[row][third][lane];
      int place = lane;
#pragma unroll
      for (int other = 1; other < Parts; ++other) {
        const int p = (third + other) % Parts, tie = p < third;
#pragma unroll
        for (int j = 0; j < Top; ++j) {
          const int o = in.list[row][p][j].order;
          place += o > own.order || (tie && o == own.order);
        }
      }
      if (place < Top) in.best[row][place] = in.score[row][own.expert], in.expert[row][place] = own.expert;
    }
    __syncthreads();
    if (!third && lane < Top) {
      const float* c = in.best[row];
      const float total = __fadd_rn(__fadd_rn(__fadd_rn(c[0], c[4]), c[2]), __fadd_rn(__fadd_rn(c[1], c[5]), c[3]));
      const float mine = c[lane], below = __fadd_rn(total, 1e-20f);
      float part;
      asm("div.full.f32 %0,%1,%2;" : "=f"(part) : "f"(mine), "f"(below));
      const float weight = __fmul_rn(part, 1.5f);
      const int expert = in.expert[row][lane];
      auto put = [&](int to) { a.weights[to * Top + lane] = weight, a.experts[to * Top + lane] = expert; };
      if (turn && !dead(a, from + row)) put(from + row);
      if (turn && !(from + row))  // the rows that do not count take row 0's
#pragma unroll 1
        for (int r = 1; r < Rows; ++r)
          if (dead(a, r)) put(r);
    }
    __syncthreads();
  }
}

#ifdef LATE6
// late6::coefficients, whose sixteen lanes of the grid run apart from the eight of the weights: every shuffle there is a call.
// Here the whole warp does everything, the grid twice.
template <int Off>
__device__ __forceinline__ float four(float v) {
  const float b = __fadd_rn(v, __shfl_xor_sync(~0u, v, Off * 2));
  return __fadd_rn(b, __shfl_xor_sync(~0u, b, Off));
}
template <class T>
__device__ __forceinline__ void mixed(const late6::Late& a, T&& clocks) {
  using namespace late6;
  constexpr float Eps = 1.e-6f;
  const int row = threadIdx.x >> 5, lane = threadIdx.x & 31, grid = lane & 15, side = lane & 7;
  const float* from = a.sums + row * (Chunks * Sums);
  float kind = 0.f, edge = 0.f, square = 0.f;
  float parts[3][Chunks];  // all of them asked for before the first is needed
#pragma unroll
  for (int i = 0; i < Chunks; ++i) parts[0][i] = __ldg(from + i * Sums + 8 + grid), parts[1][i] = __ldg(from + i * Sums + side), parts[2][i] = __ldg(from + i * Sums + 24);
#pragma unroll
  for (int i = 0; i < Chunks; ++i) kind = add(kind, parts[0][i]), edge = add(edge, parts[1][i]), square = add(square, parts[2][i]);
  CLOCK(1, square);
  const float root = invrms(square, 4 * late6::Hidden);
  const float y = add(mul(mul(edge, root), __ldg(a.scale + side / 4)), __ldg(a.base + side));
  const float sig = div_full(1.f, add(1.f, expo(-y)));
  const float x = add(mul(mul(kind, root), __ldg(a.scale + 2)), __ldg(a.base + 8 + grid));
  float h = fmaxf(x, __shfl_xor_sync(~0u, x, 2));
  h = fmaxf(h, __shfl_xor_sync(~0u, h, 1));
  float s = expo(add(x, -h));
  CLOCK(2, s);
  s = add(div_full(s, four<1>(s)), Eps);
  s = div_full(s, add(four<4>(s), Eps));
#pragma unroll 1
  for (int i = 1; i < 20; ++i) {
    s = div_full(s, add(four<1>(s), Eps));
    s = div_full(s, add(four<4>(s), Eps));
  }
  if (lane < 16) a.comb[row * 16 + grid] = s;
  if (lane < 8) (side < 4 ? a.pre : a.post - 4)[row * 4 + side] = side < 4 ? add(sig, Eps) : mul(2.f, sig);
}
#endif

__global__ void __launch_bounds__(Threads, 1) choose6_kernel(const __grid_constant__ Args a) {
  __shared__ __align__(16) char room[sizeof(Shared)];
  Shared& in = *reinterpret_cast<Shared*>(room);
  STAMPS_BEGIN
  STAMP(0, 0);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#ifdef LATE6
  if (blockIdx.x == Blocks) {
    if (warp < Rows) mixed(a.late, stamps_t);
    STAMP(3, 0);
    STAMPS_END(5);
    return;
  }
#endif
  if (blockIdx.x >= Scoring) {
    if (warp >= Parts * Mine) return;
    choose(a, in.choosing, (blockIdx.x - Scoring) * Mine, stamps_t);
    STAMP(11, 0);
    STAMPS_END(Parts * Mine - 1);
    if (blockIdx.x == Scoring) STAMPS_NEXT;
    return;
  }
  const bool even = blockIdx.x < Even;
  const int set = tid / Places, place = tid % Places, fifth = even ? blockIdx.x / Each : set;
  const int first = even ? blockIdx.x % Each * Slots : Each * Slots + (blockIdx.x - Even) * Per;
  const uint4* from = reinterpret_cast<const uint4*>(a.x) + fifth * Places + place;
  const uint4* w = reinterpret_cast<const uint4*>(a.gate) + (even ? first + set : first) * Line + fifth * Places + place;
  const int has = blockIdx.x == Scoring - 1 ? Per - 1 : Per;  // the very last block has four experts and takes its fourth twice
  uint4 v[Rows], b[Ahead];
#pragma unroll
  for (int r = 0; r < Rows; ++r) v[r] = from[r * Line];
  auto weights = [&](int e) { return __ldcs(w + (even ? e * Sets : min(e, has - 1)) * Line); };  // nobody else reads the gate in this round
#pragma unroll
  for (int e = 0; e < Ahead; ++e) b[e] = weights(e);
  float value[Rows][Chain];
#pragma unroll
  for (int r = 0; r < Rows; ++r)
#pragma unroll
    for (int i = 0; i < Chain; ++i) value[r][i] = __half2float(reinterpret_cast<const half*>(&v[r])[i]);
  STAMP(1, value[5][7]);
  const int row = lane >> 4 | (lane >> 3 & 1) << 1 | (lane >> 2 & 1) << 2;  // the row whose sum this lane ends with; 6 and 7 are 4 and 5 again
  const bool keeps = !(lane & 3) && row < Rows;
#pragma unroll 1
  for (int e = 0; e < Per; ++e) {
    const uint4 weight4 = b[0];
#pragma unroll
    for (int i = 0; i + 1 < Ahead; ++i) b[i] = b[i + 1];
    if (e + Ahead < Per) b[Ahead - 1] = weights(e + Ahead);
    float dot[Rows] = {};
#pragma unroll
    for (int i = 0; i < Chain; ++i) {
      const unsigned two = reinterpret_cast<const unsigned*>(&weight4)[i / 2];
      const float weight = __uint_as_float(i & 1 ? two & 0xffff0000u : two << 16);
#pragma unroll
      for (int r = 0; r < Rows; ++r) dot[r] = fmaf(value[r][i], weight, dot[r]);
    }
    const float sum = joined(dot, lane);
    if (keeps) in.sums.of[set + e * Sets][row][place >> 5] = sum;
#ifdef STAMPS
    if (!e) STAMP(2, sum);
    if (e == 1) STAMP(3, sum);
    if (e == Per - 1) STAMP(6, sum);
#endif
  }
  __syncthreads();
  const int slot = tid / Rows, r = tid % Rows;
  if (slot < has * Sets) {
    const float4 q = *reinterpret_cast<const float4*>(in.sums.of[slot][r]);
    const int f = even ? fifth : slot % Sets, e = first + (even ? slot : slot / Sets);
    a.work->part[f][r][e] = __float_as_uint(__fadd_rn(__fadd_rn(q.x, q.z), __fadd_rn(q.y, q.w))) ^ Unseen;
  }
  STAMP(8, 0);
  STAMPS_END(Threads / 32 - 1);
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
