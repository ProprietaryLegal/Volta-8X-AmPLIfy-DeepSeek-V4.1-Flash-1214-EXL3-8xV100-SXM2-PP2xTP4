// SPDX-License-Identifier: Apache-2.0
// v41pf23_index.cu's push with the keys as the store keeps them, 68 bytes a key: 128 codes of e2m1 (low nibble first), then four exponents of powers of two,
// one for 32 numbers. Today every push reads a copy unpacked to FP16, 256 bytes a key, once for eight rows. Here a lane unpacks its key in registers.
//
// A number is one of 0, 1/2, 1, 3/2, 2, 3, 4, 6 times 2^e, with a sign. For e >= -14 all of its FP16 is in the high byte, and that byte is even: a table of
// eight bytes a scale, picked by nibbles, makes it without a product. The packer (kv_pack.pack_i_group) works on FP16 numbers, so e lies in -26 .. 14, or the
// group is all zeros and e less. For -26 <= e < -14 the numbers may need the low byte: a warp that meets one goes the slow way, by FP32 as _unpack_index_keys does.
#include "index_two.cu"
#ifndef PBREAK  // 1 to 6: builds that must fail the test
#define PBREAK 0
#endif

namespace {
constexpr int KeyBytes = 68, SlowFrom = 127 - 26, SlowTo = 127 - 14;  // biased exponents [SlowFrom, SlowTo)

struct HighBytes { unsigned w[256][2]; };
constexpr HighBytes high_bytes() {
  constexpr int Power[8] = {0, -1, 0, 0, 1, 1, 2, 2};
  HighBytes t{};
  for (int e = SlowTo; e < 256; ++e)
    for (int m = 1; m < 8; ++m) {
      const int at = Power[m] + e - 127 + 15;  // FP16's biased exponent; at 0 the number is 2^-15, half of the least normal one
      const unsigned byte = at >= 31 ? 0x7Cu : at >= 1 ? unsigned(at) << 2 | (m == 3 || m == 5 || m == 7 ? 2u : 0u) : 2u;
      t.w[e][m >> 2] |= byte << (8 * (m & 3));
    }
  return t;
}
__constant__ HighBytes Table = high_bytes();

__device__ __forceinline__ unsigned bytes_of(unsigned a, unsigned b, unsigned s) {
  unsigned r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}

struct Group {  // what a key's 32 numbers of one scale share
  unsigned lo, hi, minus_lo, minus_hi;
  float scale;
};
template <bool Slow>
__device__ __forceinline__ Group group_of(unsigned scales, int g) {
  Group r{};
  const unsigned e = (scales >> (8 * (PBREAK == 2 ? g ^ 1 : g))) & 255u;
  if (Slow) {
    r.scale = __int_as_float(int(e << 23));
  } else {
    r.lo = Table.w[e][0], r.hi = Table.w[e][1];
    r.minus_lo = (r.lo >> 1) | 0x40404040u, r.minus_hi = (r.hi >> 1) | 0x40404040u;  // (0x80 | byte) >> 1; the bytes are even
  }
  return r;
}
// Four codes to four high bytes. prmt picks by three bits of a nibble and, where the fourth is set, gives the byte's top bit eight times: 0 in both tables.
__device__ __forceinline__ unsigned four_of(const Group& t, unsigned codes, unsigned turned) {
  return bytes_of(t.lo, t.hi, codes) + (bytes_of(t.minus_lo, t.minus_hi, turned) << 1);
}
__device__ __forceinline__ unsigned slow_two(unsigned codes, float scale) {
  auto one = [&](unsigned c) {
    const unsigned m = c & 7;
    const float v = m < 4 ? 0.5f * float(m) : m == 4 ? 2.f : m == 5 ? 3.f : m == 6 ? 4.f : 6.f;
    return v * scale;
  };
  const half2 h = __floats2half2_rn(one(codes), one(codes >> 4));
  return *reinterpret_cast<const unsigned*>(&h) | (codes & 8u) << 12 | (codes & 128u) << 24;
}
template <bool Slow>
__device__ __forceinline__ uint4 eight_of(const Group& t, unsigned codes) {
  if (Slow) return make_uint4(slow_two(codes, t.scale), slow_two(codes >> 8, t.scale), slow_two(codes >> 16, t.scale), slow_two(codes >> 24, t.scale));
  const unsigned turned = PBREAK == 1 ? 0x88888888u : codes ^ 0x88888888u;
  const unsigned lo = four_of(t, codes, turned), hi = PBREAK == 6 ? lo : four_of(t, codes >> 16, turned >> 16);
  return make_uint4(bytes_of(lo, 0, 0x1404u), bytes_of(lo, 0, 0x3424u), bytes_of(hi, 0, 0x1404u), bytes_of(hi, 0, 0x3424u));  // high bytes 0 and 1, 2 and 3
}

constexpr int Two = 2;  // blocks of 32 keys a warp and pass, and heads between two uses of an accumulator, as in the push that serves

// The dot products of a pass: eight rows, eight heads, 64 keys a warp.
template <bool Slow>
__device__ __forceinline__ void products(float (&acc)[Two][8][8], const uint4 (&sq)[8][16][8], const unsigned* const (&from)[Two], const bool (&alive)[Two], const unsigned (&scales)[Two], int a) {
  unsigned next[Two];
  auto fetch = [&](int j) {
#pragma unroll
    for (int n = 0; n < Two; n++) next[n] = alive[n] && j < 16 ? __ldg(from[n] + j) : 0u;
  };
  fetch(0);
#pragma unroll 1
  for (int g = 0; g < 4; ++g) {
    Group t[Two];
#pragma unroll
    for (int n = 0; n < Two; n++) t[n] = group_of<Slow>(scales[n], g);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = 4 * g + i;
      unsigned codes[Two];
#pragma unroll
      for (int n = 0; n < Two; n++) codes[n] = next[n];
      fetch(j + 1);
      uint4 kv[Two];
#pragma unroll
      for (int n = 0; n < Two; n++) kv[n] = eight_of<Slow>(t[n], codes[n]);
#pragma unroll
      for (int h = 0; h < 8; h += Two) {
        uint4 u[Two];
#pragma unroll
        for (int k = 0; k < Two; k++) u[k] = sq[h + k][j][(a ^ j) & 7];
#pragma unroll
        for (int n = 0; n < Two; n++)
#pragma unroll
          for (int k = 0; k < Two; k++) mma(acc[n][h + k], u[k].x, u[k].y, kv[n].x, kv[n].y);
#pragma unroll
        for (int n = 0; n < Two; n++)
#pragma unroll
          for (int k = 0; k < Two; k++) mma(acc[n][h + k], u[k].z, u[k].w, kv[n].z, kv[n].w);
      }
    }
  }
}

// Alone: no other card. to.data[0] takes all rows, nobody waits for a flag.
template <int R, bool Alone>
__global__ void __launch_bounds__(128, R)
    push_packed(const To to, const uint4* __restrict__ q, const half* __restrict__ weights, const uint8_t* __restrict__ keys, int rows, int width, int live,
                int stride, uint32_t call) {
  constexpr int Passes = Keys / (4 * 32 * Two);
  const int row = 8 * blockIdx.x, tid = threadIdx.x, l = tid & 31, warp = tid >> 5, own = Alone ? rows : rows / Cards;
  __shared__ uint4 sq[8][16][8];              // head, 8-value step, query; eight neighbouring lanes store to all banks once
  __shared__ unsigned turn[4][8][16 * Two];   // warp, row, pair of keys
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
    for (int h = 0; h < 8; h++) w[i][h] = __half2half2(__ushort_as_half(static_cast<unsigned short>(words[h / 2] >> ((h & 1) * 16))));
  }
  char* put[2];  // where the lane's two lines of each pass go: rows line, line + 4 of the group
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int t = row + (l >> 3) + 4 * i, card = t / own;
    put[i] = t < rows ? to.data[card] + (size_t(t - card * own) * stride + (l & 7) * 8) * sizeof(half) : nullptr;
  }
#pragma unroll 1
  for (int pass = 0; pass < Passes; ++pass) {
    const int first = blockIdx.y * Keys + (pass * 4 + warp) * 32 * Two;
    if (first >= width) break;
    float acc[Two][8][8] = {};
    const unsigned* from[Two];
    bool alive[Two], slow = false;
    unsigned scales[Two];
#pragma unroll
    for (int n = 0; n < Two; n++) {
      const int key = first + 32 * n + b;
      alive[n] = key < live - (PBREAK == 4);
      from[n] = reinterpret_cast<const unsigned*>(keys + size_t(key) * KeyBytes);
      scales[n] = alive[n] ? __ldg(from[n] + 16) : 0x7f7f7f7fu;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const unsigned e = (scales[n] >> (8 * g)) & 255u;
        slow |= PBREAK != 3 && e - unsigned(SlowFrom) < unsigned(SlowTo - SlowFrom);
      }
    }
    if (__any_sync(0xffffffffu, slow)) products<true>(acc, sq, from, alive, scales, a);
    else products<false>(acc, sq, from, alive, scales, a);
#pragma unroll
    for (int n = 0; n < Two; n++) {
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
        const unsigned mask = (col < live ? 65535u : 0u) | (col + 1 < live ? 0xffff0000u : 0u);
        const unsigned bits = __half_as_ushort(__low2half(lr)) | (unsigned(__half_as_ushort(__high2half(lr))) << 16);
        turn[warp][cr + (i & 2)][in >> 1] = bits & mask;
      }
    }
    __syncwarp();  // orders the lanes' shared memory within the warp
#pragma unroll
    for (int i = 0; i < 2; ++i)
      if (put[i])
#pragma unroll
        for (int n = 0; n < Two; n += 2) {
          const unsigned* s = turn[warp][(l >> 3) + 4 * i] + 16 * n + (l & 7) * 4;
          *reinterpret_cast<uint4*>(put[i] + (first + 32 * n) * sizeof(half)) = make_uint4(s[0], s[1], s[2], s[3]);
        }
    __syncwarp();  // the next pass writes `turn` again
  }
  if (Alone) return;
  __syncthreads();
  if (tid == 0) {
    fence();
    const int at = (blockIdx.x * gridDim.y + blockIdx.y) * int{sizeof(Word)}, last = row + 7 < rows ? row + 7 : rows - 1;
    raise(to.flag[row / own] + at, call);
    if (PBREAK != 5 && last / own != row / own) raise(to.flag[last / own] + at, call);
  }
}
}  // namespace

// As v41pf23_push, any width up to 524,288; keys: uint8 [live or more, 68], as the store keeps them.
extern "C" int v41pf25_packed_push(void* const* boxes, int self, uint32_t call, const void* q, const void* weights, const void* keys, int rows, int width, int live,
                                   cudaStream_t stream) {
  if (!long_shape(rows, width, live) || self < 0 || self >= Cards || !aligned(q, 16) || !aligned(weights, 16) || !aligned(keys, 4)) return cudaErrorInvalidValue;
  To to;
  for (int c = 0; c < Cards; ++c) {
    auto* box = static_cast<Box*>(boxes[c]);
    if (!aligned(box, 256)) return cudaErrorInvalidValue;
    to.data[c] = box->data[self];
    to.flag[c] = reinterpret_cast<char*>(box->full) + 4 * self;
  }
  push_packed<2, false><<<dim3((rows + 7) / 8, (width + Keys - 1) / Keys), 128, 0, stream>>>(to, static_cast<const uint4*>(q), static_cast<const half*>(weights),
                                                                                     static_cast<const uint8_t*>(keys), rows, width, live, (width + 63) / 64 * 64, call);
  return cudaGetLastError();
}

// The same sums of this card's heads for a step or a tile that no four quarters make: out FP16 [rows, stride], stride the width in whole lines of 64.
extern "C" int v41pf25_packed_partial(void* out, int stride, const void* q, const void* weights, const void* keys, int rows, int width, int live, cudaStream_t stream) {
  if (rows < 1 || rows > 4096 || width < 1 || width > Most || live < 0 || live > width || stride != (width + 63) / 64 * 64 || !aligned(out, 16) || !aligned(q, 16) ||
      !aligned(weights, 16) || !aligned(keys, 4))
    return cudaErrorInvalidValue;
  To to{};
  to.data[0] = static_cast<char*>(out);
  push_packed<2, true><<<dim3((rows + 7) / 8, (width + Keys - 1) / Keys), 128, 0, stream>>>(to, static_cast<const uint4*>(q), static_cast<const half*>(weights),
                                                                                           static_cast<const uint8_t*>(keys), rows, width, live, stride, 0);
  return cudaGetLastError();
}
