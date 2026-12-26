// SPDX-License-Identifier: Apache-2.0
// The prompt index on four SM70 cards: every card scores all rows with its own eight heads and puts each row's partial scores into
// the inbox of the card that will pick that row's keys; that card adds the four partials of its rows.
//
//   push: the scorer (scores.cu: same dot products, relu, product, head sum and roundings as the earlier build's paired_scores), 8 rows by
//         1,024 keys a block. The scores of a warp are turned in shared memory so that they leave in whole 128-byte lines.
//   take: 8 of this card's rows by 1,024 keys a block; waits for the three other cards' blocks, adds, rounds once.
//
// Order of the sum: that of vLLM's cross_device_reduce_2stage on the caller's tiles. A tile of T rows is T * width / 8 packs of
// eight numbers; pack k starts at card p = min(k / (packs / 4), 3) and adds p, p + 1, p + 2, p + 3 (mod 4) in FP32. A tile under
// 512 KiB is added 0, 1, 2, 3.
//
// Wires: thread 0 of a pushing block fences after the block's barrier and raises the block's flag at the card (or the two cards)
// that own its rows. An inbox has room for one block of rows; the caller gathers the picked keys between two calls, which no
// card can finish before all four have taken theirs, so nobody writes over what is still to be read. No wait is endless: after
// `limit` cycles the call's number goes to the host's status word and the block leaves.
// Read for the flag and fence order: ../v41lk23/v41lk23_exchange.cu and custom_all_reduce.cuh (Apache-2.0).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#ifndef BREAK  // 1 to 5: builds that must fail the test
#define BREAK 0
#endif

namespace {
constexpr int Cards = 4, Keys = 1024;                 // keys a block
constexpr int MaxGroups = 128, MaxColumns = 128;      // 1,024 rows, 131,072 keys
constexpr size_t Part = size_t{17} << 20;             // one card's partials of one owner's rows: 16 MiB and the padding of its lines

struct Word { uint32_t a, b, c, d; };
struct Box {
  Word full[MaxGroups * MaxColumns];  // [row group of the whole block * columns + column], word s: the call card s has put here
  char data[Cards][Part];
};

struct To {
  char* data[Cards];  // this card's part of every owner's inbox
  char* flag[Cards];  // this card's word of every owner's full[0]
};

__device__ __forceinline__ void mma(float (&v)[8], unsigned a, unsigned b, unsigned c, unsigned d) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
      : "r"(a), "r"(b), "r"(c), "r"(d));
}
__device__ __forceinline__ float ilp4(const float (&p)[8]) {
  float s[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) s[i] = __fadd_rn(__fadd_rn(0.f, p[i]), p[i + 4]);
  return __fadd_rn(__fadd_rn(__fadd_rn(s[0], s[1]), s[2]), s[3]);
}
__device__ __forceinline__ void fence() { asm volatile("membar.sys;" ::: "memory"); }
__device__ __forceinline__ void raise(void* p, uint32_t call) { asm volatile("st.volatile.global.u32 [%1], %0;" ::"r"(call), "l"(p) : "memory"); }
__device__ __forceinline__ Word fresh(const void* p) {  // past the L1 cache: another card writes these while the kernel runs
  Word w;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.a), "=r"(w.b), "=r"(w.c), "=r"(w.d) : "l"(p));
  return w;
}
__device__ __forceinline__ bool wait(const Word* p, uint32_t call, int self, int64_t until) {
  while (true) {
    const Word w = fresh(p);
    if ((self == 0 || w.a == call) && (self == 1 || w.b == call) && (self == 2 || w.c == call) && (self == 3 || w.d == call)) return true;
    if (clock64() > until) return false;
  }
}

// NT blocks of 32 keys a warp and pass, HB heads between two uses of an accumulator.
template <int NT, int HB, int R>
__global__ void __launch_bounds__(128, R)
    push(const To to, const uint4* __restrict__ q, const half* __restrict__ weights, const uint4* __restrict__ keys, int rows, int width, int live,
         int stride, uint32_t call) {
  constexpr int Passes = Keys / (4 * 32 * NT);
  static_assert(NT % 2 == 0 && Passes * 4 * 32 * NT == Keys);
  const int row = 8 * blockIdx.x, tid = threadIdx.x, l = tid & 31, warp = tid >> 5, own = rows / Cards;
  __shared__ uint4 sq[8][16][8];              // head, 8-value step, query; eight neighbouring lanes store to all banks once
  __shared__ unsigned turn[4][8][16 * NT];    // warp, row, pair of keys
#pragma unroll
  for (int i = tid; i < 1024; i += 128) {
    const int h = (i >> 4) & 7, j = i & 15, t = i >> 7;
    sq[h][j][(t ^ j) & 7] = row + t < rows ? q[128 * row + i] : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();
  const int a = (l & 3) + ((l >> 4) * 4);     // the lane's query row of the panel
  const int b = (l & 12) * 2 + a;             // and its key column
  const int cr = (l & 1) + ((l >> 4) * 4);    // its accumulators: rows cr, cr + 2
  const int cc = (l & 12) * 2 + (l & 2);      // columns cc, cc + 1, cc + 4, cc + 5
  half2 w[2][8];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int t = row + cr + 2 * i;
    const uint4 raw = t < rows ? reinterpret_cast<const uint4*>(weights)[t] : make_uint4(0, 0, 0, 0);
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int h = 0; h < 8; h++) w[i][h] = __half2half2(__ushort_as_half(words[h / 2] >> ((h & 1) * 16)));
  }
  // where the lane's two lines of each pass go: rows line, line + 4 of the group
  char* put[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int t = row + (l >> 3) + 4 * i, card = t / own;
    put[i] = t < rows ? to.data[card] + (size_t(t - card * own) * stride + (l & 7) * 8) * sizeof(half) : nullptr;
  }
#pragma unroll 1
  for (int pass = 0; pass < Passes; ++pass) {
    const int first = blockIdx.y * Keys + (pass * 4 + warp) * 32 * NT;
    if (first >= width) break;
    float acc[NT][8][8] = {};
    uint4 next[NT];
    auto fetch = [&](int j) {
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const int key = first + 32 * n + b;
        next[n] = key < live + (BREAK == 5) && j < 16 ? __ldg(keys + key * 16 + j) : make_uint4(0, 0, 0, 0);
      }
    };
    fetch(0);
#pragma unroll 2
    for (int j = 0; j < 16; ++j) {
      uint4 kv[NT];
#pragma unroll
      for (int n = 0; n < NT; n++) kv[n] = next[n];
      fetch(j + 1);
#pragma unroll
      for (int h = 0; h < 8; h += HB) {
        uint4 u[HB];
#pragma unroll
        for (int i = 0; i < HB; i++) u[i] = sq[h + i][j][(a ^ j) & 7];
#pragma unroll
        for (int n = 0; n < NT; n++)
#pragma unroll
          for (int i = 0; i < HB; i++) mma(acc[n][h + i], u[i].x, u[i].y, kv[n].x, kv[n].y);
#pragma unroll
        for (int n = 0; n < NT; n++)
#pragma unroll
          for (int i = 0; i < HB; i++) mma(acc[n][h + i], u[i].z, u[i].w, kv[n].z, kv[n].w);
      }
    }
#pragma unroll
    for (int n = 0; n < NT; n++) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int in = 32 * n + cc + (i & 4), col = first + in;
        float p[8], r[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) {
          // relu commutes with rounding on finite sums; a product of two halves is exact in FP32 before it is rounded to half
          const auto sum = __floats2half2_rn(fmaxf(acc[n][h][i], 0.f), fmaxf(acc[n][h][i + 1], 0.f));
          const auto product = __half22float2(__hmul2(sum, w[(i & 2) >> 1][h]));
          p[h] = product.x;
          r[h] = product.y;
        }
        const auto lr = __floats2half2_rn(ilp4(p), ilp4(r));
        const unsigned mask = (col < live + (BREAK == 5) ? 65535u : 0u) | (col + 1 < live + (BREAK == 5) ? 0xffff0000u : 0u);
        const unsigned bits = __half_as_ushort(__low2half(lr)) | (unsigned(__half_as_ushort(__high2half(lr))) << 16);
        turn[warp][cr + (i & 2)][in >> 1] = bits & mask;
      }
    }
    __syncwarp();  // orders the lanes' shared memory within the warp
#pragma unroll
    for (int i = 0; i < 2; ++i)
      if (put[i])
#pragma unroll
        for (int n = 0; n < NT; n += 2) {
          const unsigned* s = turn[warp][(l >> 3) + 4 * i] + 16 * n + (l & 7) * 4;
          *reinterpret_cast<uint4*>(put[i] + (first + 32 * n) * sizeof(half)) = make_uint4(s[0], s[1], s[2], s[3]);
        }
    __syncwarp();  // the next pass writes `turn` again
  }
  __syncthreads();
  if (tid == 0) {
    fence();
    const int at = (blockIdx.x * gridDim.y + blockIdx.y) * int{sizeof(Word)}, last = row + 7 < rows ? row + 7 : rows - 1;
    raise(to.flag[row / own] + at, call);
    if (BREAK != 4 && last / own != row / own) raise(to.flag[last / own] + at, call);
  }
}

__global__ void take(half* __restrict__ out, const Box* box, int self, int rows, int width, int stride, int tile, uint32_t call, int64_t limit,
                     uint32_t* status) {
  const int tid = threadIdx.x, own = rows / Cards, row = 8 * blockIdx.x;
  __shared__ int late;
  if (tid == 0) {
    const int64_t until = clock64() + limit;
    const int end = row + 7 < own ? row + 7 : own - 1, first = (self * own + row) / 8, last = (self * own + end) / 8;
    const Word* at = box->full + blockIdx.y;
    late = BREAK != 3 && !(wait(at + first * gridDim.y, call, self, until) && (last == first || wait(at + last * gridDim.y, call, self, until)));
    if (late) raise(status, call);
    fence();
  }
  __syncthreads();
  if (late) return;
  // a warp works along one row, 64 keys an instruction
  const int l = tid & 31, warp = tid >> 5, y = row + warp;
  if (y >= own) return;
  const int x = self * own + y, t0 = x / tile * tile, high = rows - t0 < tile ? rows - t0 : tile;
  const int64_t numbers = int64_t{high} * width, part = numbers / 8 / Cards, start = int64_t{x - t0} * width;
  int p = 0;
  int64_t cut = int64_t{1} << 40;  // from this key on the row's numbers start one card later
  if (numbers * 2 >= 512 * 1024) {
    const int64_t k = start / 8 / part;
    p = k < 3 ? static_cast<int>(k) : 3;
    if (p < 3) cut = (p + 1) * part * 8 - start;
  }
#if BREAK == 1
  p = 0, cut = int64_t{1} << 40;
#elif BREAK == 2
  cut = int64_t{1} << 40;
#endif
  const char* in = box->data[0] + size_t(y) * stride * sizeof(half);
  for (int col = blockIdx.y * Keys + 2 * l; col < blockIdx.y * Keys + Keys && col < width; col += 64) {
    const int s = col < cut ? p : p + 1;
    float2 sum = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < Cards; ++k) {
      const float2 v = __half22float2(*reinterpret_cast<const half2*>(in + size_t((s + k) & 3) * Part + col * sizeof(half)));
      sum = k ? make_float2(__fadd_rn(sum.x, v.x), __fadd_rn(sum.y, v.y)) : v;
    }
    *reinterpret_cast<half2*>(out + size_t(y) * width + col) = __floats2half2_rn(sum.x, sum.y);
  }
}

bool shape(int rows, int width, int live) {
  return rows >= 32 && rows <= 8 * MaxGroups && rows % 4 == 0 && width >= 64 && width % 2 == 0 && width < MaxColumns * Keys && live >= 0 && live <= width &&
         size_t(rows / 4) * ((width + 63) / 64 * 64) * 2 <= Part;
}
bool aligned(const void* p, int by) { return p && reinterpret_cast<uintptr_t>(p) % by == 0; }
}  // namespace

extern "C" int64_t v41pf23_box_bytes() { return sizeof(Box); }

#ifndef ONLY_TWO  // index_two.cu brings its own push and serves every width with the long take
// boxes: the four cards' boxes (zeros before the first call) in card order; call: 1, 2, 3 ... the same on all four cards, one for a push and its take.
// q FP16 [rows, 8, 128], weights FP16 [rows, 8], keys FP16 [width, 128]; keys from `live` on count as zeros.
extern "C" int v41pf23_push(void* const* boxes, int self, uint32_t call, const void* q, const void* weights, const void* keys, int rows, int width, int live,
                            int variant, cudaStream_t stream) {
  if (!shape(rows, width, live) || self < 0 || self >= Cards || !aligned(q, 16) || !aligned(weights, 16) || !aligned(keys, 16)) return cudaErrorInvalidValue;
  To to;
  for (int c = 0; c < Cards; ++c) {
    auto* box = static_cast<Box*>(boxes[c]);
    if (!aligned(box, 256)) return cudaErrorInvalidValue;
    to.data[c] = box->data[self];
    to.flag[c] = reinterpret_cast<char*>(box->full) + 4 * self;
  }
  const dim3 grid((rows + 7) / 8, (width + Keys - 1) / Keys);
#define GO(NT, HB, R)                                                                                                                   \
  push<NT, HB, R><<<grid, 128, 0, stream>>>(to, static_cast<const uint4*>(q), static_cast<const half*>(weights), static_cast<const uint4*>(keys), rows, \
                                            width, live, (width + 63) / 64 * 64, call)
  switch (variant) {
    case 0: GO(2, 1, 2); break;
    case 1: GO(2, 2, 2); break;
    case 2: GO(2, 2, 3); break;
    default: return cudaErrorInvalidValue;
  }
#undef GO
  return cudaGetLastError();
}

// out: FP16 [rows / 4, width], the finished scores of this card's rows. limit: cycles; status: pinned host memory, 0 while all is well.
extern "C" int v41pf23_take(void* box, int self, uint32_t call, void* out, int rows, int width, int tile, int64_t limit, uint32_t* status, cudaStream_t stream) {
  if (!shape(rows, width, 0) || self < 0 || self >= Cards || !aligned(box, 256) || !aligned(out, 16) || tile < 4 || tile % 4 || limit <= 0 || !status)
    return cudaErrorInvalidValue;
  take<<<dim3((rows / 4 + 7) / 8, (width + Keys - 1) / Keys), 256, 0, stream>>>(static_cast<half*>(out), static_cast<const Box*>(box), self, rows, width,
                                                                              (width + 63) / 64 * 64, tile, call, limit, status);
  return cudaGetLastError();
}
#endif
