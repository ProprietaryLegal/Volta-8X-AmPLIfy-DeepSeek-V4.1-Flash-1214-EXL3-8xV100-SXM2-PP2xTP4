// SPDX-License-Identifier: Apache-2.0
// The attention of a layer that picks no keys (layers 0 and 1) for the six rows of a round, in one launch: from what wq_b and
// wkv wrote to the quantized output that wo_a reads. A row sees the 128 keys of its window, the last its own.
//
// Seven launches before it: _astra_prepare, the insert into the pages (layer 0), the gather of 6 x 128 keys, cuBLAS, _sink_softmax,
// cuBLAS, _astra_inverse_qdq. The same bytes:
//   scores: the tensor cores' one chain over the 512 numbers, four a step;
//   softmax: a key a thread, lanes 16 8 4 2 1 apart, then warps (0 + 2) + (1 + 3);
//   values: four chains of 32 neighbouring keys, a key at a time, then ((0 + 1) + 2) + 3. cuBLAS makes them in the ordinary units, and
//     so does this: a tensor core with three of its four products zero ends 84 sums of 100 in another bit (measured).
//   norm, turns and roundings: as in kernels/v41turn6/turn6.cu, whose instructions these are.
//
// A block has a row, eight of its heads and a quarter of the columns, and makes everything it needs: the queries turned, the round's
// own keys, the scores of its heads over all 512 numbers. That is done four times over in place of a wait: nothing here can hang, and
// nothing goes through card memory between the blocks. Little program: what is not in a unit's 128 KB is fetched, 0.2 us a KB.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int Rows = 6, Heads = 16, Dim = 512, Keys = 128, Turn = 64;  // the last Turn numbers turn with the position
constexpr int Halves = 2, Half = Heads / Halves, Parts = 4, Out = Dim / Parts, Blocks = Rows * Halves * Parts;
constexpr int Threads = 256, Warps = Threads / 32, Work = 4, Team = Dim / 4, Passes = Rows / (Threads / Team);
constexpr int Chains = 4, Steps = Keys / Chains, Heads4 = 4, Cols4 = 4;  // of the second product; a thread's heads and columns there
constexpr int Ahead = 8;  // pieces of a key on their way while others are multiplied: 16 steps of 27 cycles, a read from the card's memory is there
constexpr int Pieces = Dim / 8;
constexpr float Scale = 0.04419417382415922f;  // 512 ** -0.5
constexpr float ToLog2 = 1.4426950216293335f;  // 0x3fb8aa3b, as in the server's program

struct Args {
  const half* q;             // [6, 16, 512], wq_b's output
  const half* low;           // [6, 512], wkv's output
  const float* norm;         // [512], the window keys' norm
  half* before;              // window keys of earlier positions: a ring [256, 512], or with a table the pages [n, apart, 512]
  const int64_t* positions;  // [6], ascending by one from the first
  const bool* valid;         // [6]
  const float *sink, *angles;  // [16]; [6, 64], a row's cos then sin (step_rope.py)
  half* out;                 // [6, 16, 512], turned back and rounded to E4M3
  const int* table;          // the page of each run of positions, -1: none; null: a ring
  int log, apart;            // positions of a page or of the ring, as a power of two; rows from page to page
#ifdef STAMPS
  uint64_t* stamps;          // [48, Marks, 2]
#endif
};

// One tensor-core step: c[8 x 8] += a[8 x 4] b[4 x 8]. A lane holds row (lane & 3) + 4 * (lane >> 4) of a, four places of
// K; of b the column with that number.
__device__ __forceinline__ void row_col(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}
__device__ __forceinline__ int frag_row(int lane, int i) { return (lane & 1) + (i & 2) + (lane >> 4) * 4; }
__device__ __forceinline__ int frag_col(int lane, int i) { return ((lane >> 2) & 3) * 8 + (lane & 2) + (i >> 2) * 4 + (i & 1); }
__device__ __forceinline__ half2 as_half2(uint32_t v) { return *reinterpret_cast<const half2*>(&v); }
__device__ __forceinline__ uint32_t as_bits(half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }

// 2 ** x with results under 2 ** -126 as 0. The server's keep them; no sum here that has one of 2 ** -102 feels them, and the
// others are added to 1 or more or rounded to FP16.
__device__ __forceinline__ float expo(float a) {
  float z;
  asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(__fmul_rn(a, ToLog2)));
  return z;
}
// div.full.f32 multiplies by this wherever the divisor is neither subnormal nor over 2 ** 126.
__device__ __forceinline__ float inverse(float a) {
  float z;
  asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(a));
  return z;
}
__device__ __forceinline__ float root_of(float a) {
  float z;
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(a));
  return z;
}
#ifdef STAMPS
__device__ __forceinline__ uint64_t now() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
constexpr int Marks = 8;
#define STAMP(i) if (!threadIdx.x) { a.stamps[(blockIdx.x * Marks + (i)) * 2] = now(); a.stamps[(blockIdx.x * Marks + (i)) * 2 + 1] = clock64(); }
#else
#define STAMP(i)
#endif
__device__ __forceinline__ float add(float a, float b) { return __fadd_rn(a, b); }

__device__ __forceinline__ float trip(float x, int lowest) {
  const float a = fabsf(x);
  const int e = max(__float_as_int(a) & 0x7f800000, lowest);
  const float bias = __int_as_float(e + (20 << 23));
  return copysignf(__fsub_rn(__fadd_rn(a, bias), bias), x);
}
// Two pairs of numbers. Turns: (even, odd) by the angle whose cosine and sine lie there, 32 numbers apart; every product and sum
// rounded, then FP16. Back: by the angle's opposite. Rounds: E4M3 there and back with an exact power of two as scale, from the
// greatest of the 128 numbers that the warp holds, as astra_rope._qdq_groups. Three places need it; the program has it once.
enum { Turns = 1, Back = 2, Rounds = 4 };
__device__ __attribute__((noinline)) uint2 finish(uint2 v, const float2* angle, int how) {
  if (how & Turns) {
    const float2 c = __ldg(angle), f = __half22float2(as_half2(v.x)), g = __half22float2(as_half2(v.y));
    float2 s = __ldg(angle + Turn / 4);
    if (how & Back) s = make_float2(__fsub_rn(0.f, s.x), __fsub_rn(0.f, s.y));  // as the server writes it: at position 0 it stays +0
    v.x = as_bits(__floats2half2_rn(__fsub_rn(__fmul_rn(f.x, c.x), __fmul_rn(f.y, s.x)), __fadd_rn(__fmul_rn(f.x, s.x), __fmul_rn(f.y, c.x))));
    v.y = as_bits(__floats2half2_rn(__fsub_rn(__fmul_rn(g.x, c.y), __fmul_rn(g.y, s.y)), __fadd_rn(__fmul_rn(g.x, s.y), __fmul_rn(g.y, c.y))));
  }
  if (!(how & Rounds)) return v;
  const float2 f = __half22float2(as_half2(v.x)), g = __half22float2(as_half2(v.y));
  float most = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(g.x), fabsf(g.y)));
#pragma unroll
  for (int d = 16; d; d >>= 1) most = fmaxf(most, __shfl_xor_sync(~0u, most, d));
  const int lowest = ((__float_as_int(__fmul_rn(fmaxf(most, 1.0e-4f), 1.0f / 448.0f)) + 0x7fffff) & 0x7f800000) - (6 << 23);
  return make_uint2(as_bits(__floats2half2_rn(trip(f.x, lowest), trip(f.y, lowest))), as_bits(__floats2half2_rn(trip(g.x, lowest), trip(g.y, lowest))));
}
// Lanes 16 8 4 2 1 apart.
__device__ __forceinline__ float over(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = add(x, __shfl_xor_sync(~0u, x, i));
  return x;
}

// Shared memory of a block, in bytes. The room: the queries, [64 pieces][8 heads]; when they are done with, the scores, and
// behind them the probabilities, [128 keys][8 heads]. The round's six own keys and a row of zeros.
// The block's columns of the row's 128 keys, [pieces of eight][129]: with one place left free behind each 128, four neighbouring pieces
// of a key lie in four different parts of the 32 banks. In its place at last the second product's four partial sums.
constexpr int K = 1024, RoomAt = 0, ProbAt = 4 * K, MadeAt = 8 * K, WindowAt = 15 * K, Line = Keys + 1, SharedBytes = WindowAt + Line * Out * 2;
static_assert(Half * Dim * 2 == MadeAt && Half * Keys * 4 == ProbAt && ProbAt + Half * Keys * 2 <= MadeAt && Chains * Half * Out * 4 <= Line * Out * 2);
static_assert(MadeAt + (Rows + 1) * Dim * 2 == WindowAt && SharedBytes + 256 <= 48 * K);  // more, and a card must be asked

template <class T>
__device__ __forceinline__ T* in(uint8_t* shared, int at) { return reinterpret_cast<T*>(shared + at); }

__global__ void __launch_bounds__(Threads, 1) near6_kernel(const __grid_constant__ Args a) {
  extern __shared__ __align__(16) uint8_t shared[];
  __shared__ bool kept[Keys];
  __shared__ float sums[Passes][Warps];
  uint4* const room = in<uint4>(shared, RoomAt);
  uint2* const made = in<uint2>(shared, MadeAt);      // [6][128], then zeros
  uint4* const window = in<uint4>(shared, WindowAt);  // [Out / 8][Line]
  float* const score = in<float>(shared, RoomAt);     // [8 heads][128 keys]
  half* const prob = in<half>(shared, ProbAt);        // [128 keys][8 heads]
  float4* const partial = in<float4>(shared, WindowAt);  // [4 chains][8 heads][Out / 4], when the window is done with
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int row = blockIdx.x / (Halves * Parts), head0 = blockIdx.x / Parts % Halves * Half, part = blockIdx.x % Parts;
  const int at = t % Team, second = t / Team;                 // of the own keys: threads 0..127 make rows 0 2 4, the others 1 3 5
  const int r = (lane & 3) + (lane >> 4) * 4, group = (lane >> 2) & 3;  // a lane's row or column in a step of the tensor cores
  const int mine = warp * 32 + group * 8 + r;                 // the key whose scores a lane of the first four warps makes
  const bool work = warp < Work;
  const float2* const angles = reinterpret_cast<const float2*>(a.angles);  // [6][16 cosines, 16 sines], two each
  STAMP(0)
  // Where a position's key lies among the earlier ones, null: its page is not there. The position: this lane's of the row's 128, or in the other warps the row's own.
  const int here = int(a.positions[row]), pos = work ? here - (Keys - 1) + mine : here, own = pos - int(a.positions[0]);
  half* lies = nullptr;
  bool fresh = false;  // the round's own
  if (a.valid[row] && pos >= 0) {
    const int page = a.table ? __ldg(a.table + (pos >> a.log)) : 0;
    if (page >= 0) lies = a.before + (int64_t(page) * a.apart + (pos & ((1 << a.log) - 1))) * Dim;
    fresh = own >= 0 && own < Rows && (!a.table || a.valid[own]);  // a row that does not count is not written into the pages
  }
  const uint4* const far = work && !fresh ? reinterpret_cast<const uint4*>(lies) : nullptr;  // a key of an earlier round
  uint4 key[Ahead];
  if (far)
#pragma unroll
    for (int i = 0; i < Ahead; ++i) key[i] = __ldg(far + i);
  {
    // The queries, so that eight lanes read 128 bytes in a row; and wkv's rows.
    const uint4* query = reinterpret_cast<const uint4*>(a.q) + (row * Heads + head0 + (t & 7)) * Pieces + (t >> 3);
    const uint2* low = reinterpret_cast<const uint2*>(a.low) + second * Team + at;
    const uint4 q0 = __ldg(query), q1 = __ldg(query + 32);
    const uint2 raw[Passes] = {__ldg(low), __ldg(low + 2 * Team), __ldg(low + 4 * Team)};
    room[t] = q0, room[Threads + t] = q1;
#pragma unroll
    for (int p = 0; p < Passes; ++p) made[(2 * p + second) * Team + at] = raw[p];
  }
  // The round's own keys: normed, turned, rounded. A warp has one group of 128 of the rounding.
  const float4 by = __ldg(reinterpret_cast<const float4*>(a.norm) + at);
#pragma unroll 1
  for (int p = 0; p < Passes; ++p) {
    const int j = 2 * p + second;
    uint2* const to = made + j * Team + at;
    const float2 f = __half22float2(as_half2(to->x)), g = __half22float2(as_half2(to->y));
    const float sum = over(add(add(add(__fmul_rn(f.x, f.x), __fmul_rn(f.y, f.y)), __fmul_rn(g.x, g.x)), __fmul_rn(g.y, g.y)));
    if (!lane) sums[p][warp] = sum;
    __syncthreads();
    const float* s = sums[p] + second * 4;
    const float root = root_of(add(__fmul_rn(add(add(s[0], s[2]), add(s[1], s[3])), 1.f / Dim), 1.0e-20f));
    const uint2 normed = make_uint2(as_bits(__floats2half2_rn(__fmul_rn(__fmul_rn(f.x, root), by.x), __fmul_rn(__fmul_rn(f.y, root), by.y))),
                                    as_bits(__floats2half2_rn(__fmul_rn(__fmul_rn(g.x, root), by.z), __fmul_rn(__fmul_rn(g.y, root), by.w))));
    const int pair = at - (Team - Turn / 4);
    *to = finish(normed, angles + j * (Turn / 2) + pair, pair >= 0 ? Turns | Rounds : Rounds);
  }
  // The queries' last eight pieces turned, two pairs a thread: [piece][head][half of a piece]. All is stored since the last barrier.
  if (t < Half * Turn / 4) {
    uint2* q = reinterpret_cast<uint2*>(room + (Pieces - Turn / 8 + (t >> 4)) * Half + ((t >> 1) & 7)) + (t & 1);
    *q = finish(*q, angles + row * (Turn / 2) + (t >> 4) * 2 + (t & 1), Turns);
    made[Rows * Team + t] = make_uint2(0, 0);
  }
  __syncthreads();
  STAMP(1)

  float c[8] = {};
  if (work) {
    // Scores of a warp: eight heads, 32 keys. A key the row does not see is a row of zeros. On the way the block's own columns are kept
    // for the second product.
    kept[mine] = lies;
    const uint4* const from = far ? far : reinterpret_cast<const uint4*>(made + (lies ? own : Rows) * Team);
    if (!far)
#pragma unroll
      for (int i = 0; i < Ahead; ++i) key[i] = from[i];
    uint4* column = window + mine - part * (Out / 8) * Line;
#pragma unroll 1
    for (int s = 0; s < Pieces; s += Ahead, column += Ahead * Line) {
      const bool keeps = s / (Out / 8) == part;
#pragma unroll
      for (int i = 0; i < Ahead; ++i) {
        const uint4 x = room[(s + i) * Half + r], k = key[i];
        row_col(c, x.x, x.y, k.x, k.y);
        row_col(c, x.z, x.w, k.z, k.w);
        if (keeps) column[i * Line] = k;
        if (s + Ahead < Pieces) key[i] = from[s + Ahead + i];
      }
    }
  } else if (blockIdx.x % (Halves * Parts) == 0 && t < Threads / 2 + Pieces && lies) {
    // The row's own key to the earlier ones. In a ring its place held position - 256, which no row of this round sees.
    reinterpret_cast<uint4*>(lies)[at] = reinterpret_cast<const uint4*>(made + row * Team)[at];
  }
  __syncthreads();  // the room changes hands
  if (work) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) *reinterpret_cast<float2*>(score + frag_row(lane, i) * Keys + warp * 32 + frag_col(lane, i)) = make_float2(c[i], c[i + 1]);
  }
  __syncthreads();
  STAMP(2)
  // Probabilities of the block's eight heads, one a warp; a thread has a key of each quarter of the window.
  {
    const float sink = __ldg(a.sink + head0 + warp);
    float e[4], sum[4], peak = sink;
    const int own_key = lane;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int k = p * 32 + own_key;
      e[p] = kept[k] ? __fmul_rn(Scale, score[warp * Keys + k]) : -INFINITY;
      peak = fmaxf(peak, e[p]);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
#pragma unroll
    for (int p = 0; p < 4; ++p) e[p] = expo(__fsub_rn(e[p], peak)), sum[p] = over(e[p]);
    const float share = inverse(add(add(add(sum[0], sum[2]), add(sum[1], sum[3])), expo(__fsub_rn(sink, peak))));
#pragma unroll
    for (int p = 0; p < 4; ++p) prob[(p * 32 + own_key) * Half + warp] = __float2half_rn(__fmul_rn(e[p], share));
  }
  __syncthreads();
  STAMP(3)
  // A chain of keys and four heads a warp, four of the block's columns a lane.
  const int chain = warp >> 1, four = warp & 1;
  float sum4[Heads4][Cols4] = {};
  {
    const uint2* w = reinterpret_cast<const uint2*>(prob) + chain * Steps * 2 + four;
    const uint2* column = reinterpret_cast<const uint2*>(window + (lane >> 1) * Line + chain * Steps) + (lane & 1);
#pragma unroll 2
    for (int k = 0; k < Steps; ++k, w += 2, column += 2) {
      const uint2 x = *w, v = *column;
      const float2 p0 = __half22float2(as_half2(x.x)), p1 = __half22float2(as_half2(x.y)), v0 = __half22float2(as_half2(v.x)), v1 = __half22float2(as_half2(v.y));
      const float p[Heads4] = {p0.x, p0.y, p1.x, p1.y}, y[Cols4] = {v0.x, v0.y, v1.x, v1.y};
#pragma unroll
      for (int h = 0; h < Heads4; ++h)
#pragma unroll
        for (int i = 0; i < Cols4; ++i) sum4[h][i] = fmaf(p[h], y[i], sum4[h][i]);
    }
  }
  __syncthreads();  // the window has been read
#pragma unroll
  for (int h = 0; h < Heads4; ++h) partial[((chain * 2 + four) * Heads4 + h) * (Out / 4) + lane] = make_float4(sum4[h][0], sum4[h][1], sum4[h][2], sum4[h][3]);
  __syncthreads();
  STAMP(4)
  // A warp a head: the chains' sum, turned back, and rounded by the greatest of its 128 columns.
  float4 whole = partial[warp * (Out / 4) + lane];
#pragma unroll
  for (int b = 1; b < Chains; ++b) {
    const float4 v = partial[(b * Half + warp) * (Out / 4) + lane];
    whole = make_float4(add(whole.x, v.x), add(whole.y, v.y), add(whole.z, v.z), add(whole.w, v.w));
  }
  const int pair = part * Out / 4 + lane - (Team - Turn / 4);
  reinterpret_cast<uint2*>(a.out + (size_t(row) * Heads + head0 + warp) * Dim + part * Out)[lane] =
      finish(make_uint2(as_bits(__floats2half2_rn(whole.x, whole.y)), as_bits(__floats2half2_rn(whole.z, whole.w))), angles + row * (Turn / 2) + pair,
             pair >= 0 ? Turns | Back | Rounds : Rounds);
  STAMP(7)
}
}  // namespace

// at: q, low, norm, before, positions, valid, sink, angles, out, table (null: a ring), and in a build with stamps their place. Returns
// the runtime's error.
extern "C" int near6(void* const* at, int log, int apart, cudaStream_t stream) {
  Args a{};
  a.q = static_cast<const half*>(at[0]), a.low = static_cast<const half*>(at[1]), a.norm = static_cast<const float*>(at[2]);
  a.before = static_cast<half*>(at[3]), a.positions = static_cast<const int64_t*>(at[4]), a.valid = static_cast<const bool*>(at[5]);
  a.sink = static_cast<const float*>(at[6]), a.angles = static_cast<const float*>(at[7]), a.out = static_cast<half*>(at[8]);
  a.table = static_cast<const int*>(at[9]), a.log = log, a.apart = apart;
#ifdef STAMPS
  a.stamps = static_cast<uint64_t*>(at[10]);
#endif
  near6_kernel<<<Blocks, Threads, SharedBytes, stream>>>(a);
  return cudaGetLastError();
}
