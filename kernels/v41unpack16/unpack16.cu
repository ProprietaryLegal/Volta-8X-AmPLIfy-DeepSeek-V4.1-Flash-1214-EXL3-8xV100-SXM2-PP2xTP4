// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_UNPACK16: a resident packed matrix (Q5_K or 8 bits) to row-major FP16 in one pass, or two side by side.
//
// The planes lie as gguf_dense_segments_sm70.cuh reads them: tiles of 32 columns, in a tile groups of 128 rows, in a
// group four steps of 32 rows; a column has a lane of 16 bytes: a step's codes (8 bits: two such), the group's four
// high-bit words and its four scale words. The values are those of segment_native_restore and
// gguf_affine_dequant_kernel, which did this through card memory: (1024 + q) - 1024, times scale plus minimum, FP16.
//
// A thread makes two neighbouring columns of a group, so a warp writes whole lines of 128 bytes.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#ifndef READ  // the CPU test watches every address (tests/v41_cut/unpack16_cpu.h)
#define READ(p) __ldcs(p)
#define WRITE(p, v) (*(p) = (v))
#endif

struct Bank {
  const uint4 *codes, *high, *scale;
  int64_t n;  // columns
};
struct Args {
  half* out;
  int64_t ld;  // FP16 words from one row of out to the next
  Bank bank[2];
  int64_t k, bits;
};

namespace {
constexpr uint32_t Low = 0x5410, High = 0x7632;  // the low, the high halves of two words, side by side
constexpr uint32_t Magic = 0x64006400;           // 1024 twice in FP16: its mantissa takes a code as it is

__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ half2 both(uint32_t v) { return __halves2half2(__ushort_as_half(uint16_t(v)), __ushort_as_half(uint16_t(v >> 16))); }

struct Column2 {  // where two neighbouring columns stand and how their next row is written
  half* at;
  int64_t ld;
  half2 scale, minimum;
  __device__ __forceinline__ void put(uint32_t codes) {
    WRITE(reinterpret_cast<half2*>(at), __hfma2(__hsub2(both(codes | Magic), both(Magic)), scale, minimum));
    at += ld;
  }
};

template <int Bits>
__global__ void unpack16(Args a) {
  const int first = a.bank[0].n / 32, tiles = first + a.bank[1].n / 32, pairs = (tiles + 1) / 2, groups = a.k / 128;
  const int unit = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (unit >= pairs * groups) return;
  const int g = unit / pairs, column = unit % pairs * 32 + threadIdx.x % 32, tile = column / 16, c = column % 16 * 2;
  if (tile >= tiles) return;
  const bool second = tile >= first;
  const Bank b = {second ? a.bank[1].codes : a.bank[0].codes, second ? a.bank[1].high : a.bank[0].high,
                  second ? a.bank[1].scale : a.bank[0].scale, 0};  // an index would put the arguments on the stack
  const int64_t group = int64_t(second ? tile - first : tile) * groups + g;
  const int lane = (c & 3) | c >> 3 << 2 | (c & 4) << 2;  // its neighbour's is the next one
  const uint4 sa = READ(b.scale + group * 32 + lane), sb = READ(b.scale + group * 32 + lane + 1);
  uint4 ha = {}, hb = {};
  if (Bits == 5) ha = READ(b.high + group * 32 + lane), hb = READ(b.high + group * 32 + lane + 1);
  Column2 to = {a.out + int64_t(g) * 128 * a.ld + tile * 32 + c, a.ld};
  constexpr int Parts = Bits == 8 ? 2 : 1;
  for (int step = 0; step < 4; ++step) {
    to.scale = both(__byte_perm(word(sa, step), word(sb, step), Low));
    to.minimum = Bits == 5 ? both(__byte_perm(word(sa, step), word(sb, step), High))
                           : __hmul2(to.scale, both(0xd800d800));  // -128 twice
    const uint32_t even = __byte_perm(word(ha, step), word(hb, step), Low), odd = __byte_perm(word(ha, step), word(hb, step), High);
#pragma unroll
    for (int part = 0; part < Parts; ++part) {
      const uint4* from = b.codes + ((group * 4 + step) * Parts + part) * 32 + lane;
      const uint4 ca = READ(from), cb = READ(from + 1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t x = word(ca, i) ^ (Bits == 8 ? 0x80808080 : 0), y = word(cb, i) ^ (Bits == 8 ? 0x80808080 : 0);
        const uint32_t low = __byte_perm(x, y, Low), high = __byte_perm(x, y, High);
        if (Bits == 8) {  // rows in the order of the bytes
          to.put(low & 0x00ff00ff), to.put(low >> 8 & 0x00ff00ff), to.put(high & 0x00ff00ff), to.put(high >> 8 & 0x00ff00ff);
        } else {  // the low half of a word has the codes of four even rows, the high half those of the odd ones between
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int bit = i * 4 + j;
            to.put((low >> 4 * j & 0x000f000f) | (bit < 4 ? even << (4 - bit) : even >> (bit - 4)) & 0x00100010);
            to.put((high >> 4 * j & 0x000f000f) | (bit < 4 ? odd << (4 - bit) : odd >> (bit - 4)) & 0x00100010);
          }
        }
      }
    }
  }
}
}  // namespace

// Bank 1 may be empty (n = 0). warps: in a block.
extern "C" int unpack16_launch(const Args* args, int warps, void* stream) {
  const Args& a = *args;
  const int64_t n = a.bank[0].n + a.bank[1].n;
  bool good = (a.bits == 5 || a.bits == 8) && a.k > 0 && a.k % 128 == 0 && a.k <= 1 << 16 && a.bank[0].n > 0 && a.bank[1].n >= 0 && n <= 1 << 16 &&
              a.ld >= n && a.ld % 2 == 0 && a.out && reinterpret_cast<uintptr_t>(a.out) % 4 == 0 && warps > 0 && warps <= 16;
  for (const Bank& b : a.bank) {
    good = good && b.n % 32 == 0;
    if (b.n) good = good && b.codes && b.scale && !b.high == (a.bits == 8) && (uintptr_t(b.codes) | uintptr_t(b.high) | uintptr_t(b.scale)) % 16 == 0;
  }
  if (!good) return cudaErrorInvalidValue;
  const int units = (n / 32 + 1) / 2 * (a.k / 128), blocks = (units + warps - 1) / warps;
  if (a.bits == 5) unpack16<5><<<blocks, warps * 32, 0, static_cast<cudaStream_t>(stream)>>>(a);
  else unpack16<8><<<blocks, warps * 32, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return cudaGetLastError();
}
