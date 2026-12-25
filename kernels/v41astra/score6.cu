// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Six-token specialization of the v41idx3 guarded tensor-core scorer.
// See lib/v41idx3/v41idx3.cu for the guard proof, fragment layout and counters.
#include "astra.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int KB = 64;   // keys per block
constexpr int HEADS = 8; // A's rows: the token's heads
constexpr int QS =
    132; // q row stride in halves (264 B: 8 rows fall on 16 different banks)
constexpr int KS = 132; // key row stride in halves
constexpr int KEY_BYTES = 68;
constexpr int MAX_TOKENS = 8;
constexpr int GUARD_LIMIT = 11;
constexpr int BYTE_LO = 114, BYTE_HI = 140;
constexpr int NOT_TAKEN =
    100; // A of a token or B of a key the guard does not take
constexpr int8_t GROUP_ZERO = -128, GROUP_BAD = 127;

__host__ __device__ constexpr int smem_bytes(int tokens) {
  return tokens * HEADS * QS * 2 // q, fp16
         + tokens * HEADS * 4    // w, fp32
         + KB * KS * 2           // the block's keys, fp16
         + tokens * KB * HEADS *
               2 // per token [key][head]: fp16( relu(fp16(dot)) * w )
         + tokens * HEADS * 4 * 2 // per row and group: Eq, lq
         + MAX_TOKENS * 4         // A per token
         + KB                     // B per key
         + KB * 4;                // the keys' scale bytes
}

struct Smem {
  __half *qs;
  float *ws;
  __half *ks;
  __half *hs;
  int8_t *ge;
  int8_t *gl;
  int *at;
  uint8_t *kb;
  uint8_t *ksc;
};
__device__ __forceinline__ Smem carve(unsigned char *base, int tokens) {
  const int rows = tokens * HEADS;
  Smem s;
  s.qs = reinterpret_cast<__half *>(base);
  s.ws = reinterpret_cast<float *>(base + rows * QS * 2);
  s.ks = reinterpret_cast<__half *>(s.ws + rows);
  s.hs = s.ks + KB * KS;
  s.ge = reinterpret_cast<int8_t *>(s.hs + tokens * KB * HEADS);
  s.gl = s.ge + rows * 4;
  s.at = reinterpret_cast<int *>(s.gl + rows * 4);
  s.kb = reinterpret_cast<uint8_t *>(s.at + MAX_TOKENS);
  s.ksc = s.kb + KB;
  return s;
}

__device__ __forceinline__ unsigned fp4(unsigned q) {
  return __byte_perm(0x3e3c3800, 0x46444240, q & 0x7777u) |
         __byte_perm(0, 0x80808080, (q >> 1) & 0x4444u);
}
__device__ __forceinline__ half2 pairbits(unsigned v) {
  return __halves2half2(__ushort_as_half(v & 65535), __ushort_as_half(v >> 16));
}
__device__ __forceinline__ void unfold(unsigned q, unsigned b, half *dst) {
  unsigned u = fp4(q), v = fp4(q >> 16);
  unsigned words[4] = {__byte_perm(0, u, 0x5040), __byte_perm(0, u, 0x7060),
                       __byte_perm(0, v, 0x5040), __byte_perm(0, v, 0x7060)};
  float scale = __uint_as_float(b << 23);
  if (b >= 103 && b <= 142) {
    unsigned sc = unsigned(__half_as_ushort(__float2half_rn(scale))) * 65537u;
#pragma unroll
    for (int j = 0; j < 4; j++)
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(words[j]) : "r"(words[j]), "r"(sc));
  } else {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      half2 h = pairbits(words[j]);
      half a = __float2half_rn(__low2float(h) * scale),
           c = __float2half_rn(__high2float(h) * scale);
      words[j] =
          unsigned(__half_as_ushort(a)) | (unsigned(__half_as_ushort(c)) << 16);
    }
  }
  auto p = reinterpret_cast<uint2 *>(dst);
  p[0] = make_uint2(words[0], words[1]);
  p[1] = make_uint2(words[2], words[3]);
}
// There are 192 threads, 16 packed words per key and 64 keys.
// In a partial tile the padding lanes may copy the last live key.
// cells_out never inspects or writes those out-of-range columns.
// GUARD, key side: B of the block's keys from their scale bytes, and the bytes
// themselves for the second look (a key past end is staged as zeros: B = 0, and
// it is never written).
__device__ __forceinline__ void stage_kb(int tid, int nt, const uint8_t *keys,
                                         int64_t n0, int64_t end, uint8_t *kb,
                                         uint8_t *ksc) {
  for (int k = tid; k < KB; k += nt) {
    const int64_t n = n0 + k;
    int b = 0;
    if (n < end) {
      const uint8_t *sc = keys + n * KEY_BYTES + 64;
#pragma unroll
      for (int g = 0; g < 4; ++g)
        ksc[k * 4 + g] = sc[g];
      int lo = sc[0], hi = sc[0];
#pragma unroll
      for (int g = 1; g < 4; ++g) {
        lo = sc[g] < lo ? sc[g] : lo;
        hi = sc[g] > hi ? sc[g] : hi;
      }
      b = (lo >= BYTE_LO && hi <= BYTE_HI) ? hi - lo : NOT_TAKEN;
    }
    kb[k] = uint8_t(b);
  }
}

// One thread's operand registers of one mma: four consecutive halves, k in
// register order.
struct Frag {
  uint32_t x, y;
};
__device__ __forceinline__ Frag load_frag(const __half *p) {
  Frag f;
  const uint2 raw = *reinterpret_cast<const uint2 *>(p);
  f.x = raw.x;
  f.y = raw.y;
  return f;
}
__device__ __forceinline__ int slot_of(int lane) {
  return (lane & 3) + ((lane & 16) ? 4 : 0);
}
__device__ __forceinline__ int quad_of(int lane) { return (lane >> 2) & 3; }
// A: head `slot` of token t, dimensions d..d+3.
__device__ __forceinline__ Frag frag_a(const __half *qs, int t, int lane,
                                       int d) {
  return load_frag(qs + (t * HEADS + slot_of(lane)) * QS + d);
}
// B: key (set * 4 + quad) * 8 + slot of the block, dimensions d..d+3.
__device__ __forceinline__ Frag frag_b(const __half *ks, int set, int lane,
                                       int d) {
  return load_frag(ks + ((set * 4 + quad_of(lane)) * 8 + slot_of(lane)) * KS +
                   d);
}

// The thread's 16 accumulators -> the token's [key][head] table: the serving
// epilogue's per-head operations.
__device__ __forceinline__ void
heads_out(int t, int lane, const float acc[2][8], const float *ws, __half *hs) {
  const int s = slot_of(lane), qd = quad_of(lane);
#pragma unroll
  for (int set = 0; set < 2; ++set)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = (s & 1) | (e & 2) | (s & 4); // head
      const int n =
          (e & 1) | (s & 2) | (e & 4); // key within the quad pair's eight
      const int kk = (set * 4 + qd) * 8 + n;
      float sv = __half2float(__float2half_rn(acc[set][e]));
      sv = sv > 0.f ? sv : 0.f;
      hs[(t * KB + kk) * HEADS + m] = __float2half_rn(sv * ws[t * HEADS + m]);
    }
}

// The fallback: one head's term of one (token, key) cell by the serving chain
// on the staged values (v41idx.cu's tile for one head and key): fp16( relu(
// fp16( q . k ) ) * w ) as fp32.
__device__ __forceinline__ float serving_head(int row, int kk, const __half *qs,
                                              const __half *ks,
                                              const float *ws) {
  const __half *qp = qs + row * QS;
  const __half *kp = ks + kk * KS;
  float acc = 0.f;
  for (int d = 0; d < 128; ++d)
    acc = fmaf(__half2float(qp[d]), __half2float(kp[d]), acc);
  float s = __half2float(__float2half_rn(acc));
  s = s > 0.f ? s : 0.f;
  return __half2float(__float2half_rn(s * ws[row]));
}

// GUARD, the second look, for one row and one key of a cell the first look did
// not pass: the same rule without the two coarsenings (the token's worst row; a
// key's bytes whatever the row's zero groups).
__device__ __forceinline__ bool pair_passes(const Smem &s, int row, int kk) {
  if (s.kb[kk] == NOT_TAKEN)
    return false; // a scale byte out of range
  int top = INT_MIN, low = INT_MAX;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int e = s.ge[row * 4 + g];
    if (e == GROUP_BAD)
      return false;
    if (e == GROUP_ZERO)
      continue;
    const int ek = int(s.ksc[kk * 4 + g]) - 127;
    const int l = int(s.gl[row * 4 + g]) + ek;
    top = e + ek > top ? e + ek : top;
    low = l < low ? l : low;
  }
  return top == INT_MIN || top - low <= GUARD_LIMIT;
}

struct Fell {
  int cells; // cells the first look did not pass
  int heads; // heads of those cells recomputed by the serving chain
};

// One thread writes two keys of its token: the head sum in h order (the serving
// epilogue's). In a cell the first look does not pass, a head the second look
// does not pass either is the serving chain's; the others stay.
__device__ __forceinline__ Fell cells_out(int t, int lane, const Smem &s,
                                          int64_t n0, int64_t end, __half *out,
                                          int64_t n_out) {
  Fell fell = {0, 0};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int kk = lane + 32 * j;
    const int64_t n = n0 + kk;
    if (n >= end)
      continue;
    const __half *hp = s.hs + (t * KB + kk) * HEADS;
    float total = 0.f;
    if (s.at[t] + int(s.kb[kk]) > GUARD_LIMIT) {
      ++fell.cells;
      for (int h = 0; h < HEADS; ++h) {
        if (pair_passes(s, t * HEADS + h, kk)) {
          total += __half2float(hp[h]);
        } else {
          total += serving_head(t * HEADS + h, kk, s.qs, s.ks, s.ws);
          ++fell.heads;
        }
      }
    } else {
#pragma unroll
      for (int h = 0; h < HEADS; ++h)
        total += __half2float(hp[h]);
    }
    out[int64_t(t) * n_out + n] = __float2half_rn(total);
  }
  return fell;
}

__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1,
                                    uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
               "{%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
                 "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

template <int NT, int KB>
__device__ __forceinline__ void fetch(const uint8_t *keys, int base, int end,
                                      unsigned *bits, unsigned *exps) {
#pragma unroll
  for (int r = 0; r < (KB * 16 + NT - 1) / NT; r++) {
    int i = threadIdx.x + r * NT;
    if (i < KB * 16) {
      const uint8_t *key = keys + min(base + (i >> 4), end - 1) * 68;
      bits[r] = __ldg(reinterpret_cast<const unsigned *>(key) + (i & 15));
      exps[r] = __ldg(key + 64 + ((i >> 2) & 3));
    }
  }
}

// Each warp owns a token. Each group of eight lanes stages and checks
// 32 adjacent halves, then the warp reduces the head extrema.
__device__ __forceinline__ void scan_tile(int t, int lane, const half *q,
                                          const half *w, Smem s) {
  int a = 0;
#pragma unroll 2
  for (int h = 0; h < 8; h++) {
    int r = t * 8 + h;
    uint2 raw = __ldg(reinterpret_cast<const uint2 *>(q) + r * 32 + lane);
    *reinterpret_cast<uint2 *>(s.qs + r * QS + lane * 4) = raw;
    int hi = GROUP_ZERO, lo = 127;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      unsigned b = ((k < 2 ? raw.x : raw.y) >> (16 * (k & 1))) & 32767;
      int e = int(b >> 10);
      int E =
          (b == 0 ? GROUP_ZERO : ((e == 0 || e == 31) ? GROUP_BAD : e - 15));
      int L = (e == 0 || e == 31) ? 127 : e - 25 + __ffs((b & 1023) | 1024) - 1;
      hi = max(hi, E);
      lo = min(lo, L);
    }
#pragma unroll
    for (int step = 1; step < 8; step *= 2) {
      hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, step));
      lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, step));
    }
    if (!(lane & 7)) {
      s.ge[r * 4 + lane / 8] = int8_t(hi);
      s.gl[r * 4 + lane / 8] = int8_t(lo);
    }
#pragma unroll
    for (int step = 8; step <= 16; step *= 2) {
      hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, step));
      lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, step));
    }
    a = max(a, hi == GROUP_BAD ? NOT_TAKEN : hi - lo);
  }
  if (lane == 0)
    s.at[t] = a;
  if (lane < 8)
    s.ws[t * 8 + lane] = __half2float(w[t * 8 + lane]);
}

__global__ void __launch_bounds__(192)
    astra_tc6(const __half *__restrict__ q, const __half *__restrict__ w,
              const uint8_t *__restrict__ keys,
              const int64_t *__restrict__ positions, __half *__restrict__ out,
              int64_t n_out, int ratio,
              unsigned long long *__restrict__ fell_total) {
  constexpr int tokens = 6;
  __shared__ __align__(16) unsigned char smem[smem_bytes(tokens)];
  const int64_t end = (positions[tokens - 1] + 1) / ratio;
  int64_t n0 = int64_t(blockIdx.x) * KB;
  if (n0 >= end)
    return;
  const Smem s = carve(smem, tokens);
  const int tid = threadIdx.x, nt = 192; // nt = 32 * tokens = 4 * rows
  const int t = tid >> 5, lane = tid & 31;
  unsigned codes[6], exps[6];
  const int step = int(gridDim.x) * KB;
  fetch<192, 64>(keys, int(n0), int(end), codes, exps);
  scan_tile(t, lane, q, w, s);
  Fell fell = {0, 0};
  for (; n0 < end; n0 += int64_t(gridDim.x) * KB) {
    {
#pragma unroll
      for (int j = 0; j < 6; j++) {
        int i = tid + j * 192;
        if (i < 1024)
          unfold(codes[j], exps[j], s.ks + (i >> 4) * KS + 8 * (i & 15));
      }
      if (n0 + step < end)
        fetch<192, 64>(keys, int(n0) + step, int(end), codes, exps);
    }
    stage_kb(tid, nt, keys, n0, end, s.kb, s.ksc);
    __syncthreads();
    float acc[2][8];
#pragma unroll
    for (int e = 0; e < 8; ++e)
      acc[0][e] = acc[1][e] = 0.f;
    {
#pragma unroll 2
      for (int d = 0; d < 128; d += 4) {
        const Frag a = frag_a(s.qs, t, lane, d);
        const Frag b0 = frag_b(s.ks, 0, lane, d);
        const Frag b1 = frag_b(s.ks, 1, lane, d);
        mma(acc[0], a.x, a.y, b0.x, b0.y);
        mma(acc[1], a.x, a.y, b1.x, b1.y);
      }
      heads_out(t, lane, acc, s.ws, s.hs);
      __syncwarp();
    }
    const Fell f = cells_out(t, lane, s, n0, end, out, n_out);
    fell.cells += f.cells;
    fell.heads += f.heads;
    __syncthreads();
  }
  if (fell.cells) {
    atomicAdd(fell_total, static_cast<unsigned long long>(fell.cells));
    atomicAdd(fell_total + 1, static_cast<unsigned long long>(fell.heads));
  }
  if (blockIdx.x == 0 && tid == 0) { // once a call that has a live key (CTA 0
                                     // has one whenever end > 0)
    atomicAdd(fell_total + 2, 1ull);
    atomicAdd(fell_total + 3, static_cast<unsigned long long>(tokens) *
                                  static_cast<unsigned long long>(
                                      (positions[tokens - 1] + 1) / ratio));
  }
}

} // namespace

namespace astra1217 {
cudaError_t score6(void *out, const void *q, const void *w, const uint8_t *keys,
                   const int64_t *pos, int width, int ratio, int64_t *counters,
                   cudaStream_t stream) {
  // Two resident blocks per SM. Six warps per block.
  astra_tc6<<<160, 192, 0, stream>>>(
      static_cast<const half *>(q), static_cast<const half *>(w), keys, pos,
      static_cast<half *>(out), width, ratio,
      reinterpret_cast<unsigned long long *>(counters));
  return cudaGetLastError();
}
} // namespace astra1217
