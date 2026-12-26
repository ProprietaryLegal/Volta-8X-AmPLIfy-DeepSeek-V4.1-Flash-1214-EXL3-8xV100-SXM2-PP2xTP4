// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_KEYS6: what a layer that owns keys stores of a round's six rows, in two launches: its compressed rows and
// its index keys, packed, and for a layer of one key for two tokens the unfinished pair.
//
// It stands for eighteen: x to FP32 twice, wkv and wgate (cuBLAS, each with its sum of splits), _begin, _pool_c2, wk,
// _short_rms, two turns by the group's position, _insert_packed and _insert_c. The same bytes: every sum keeps its
// order, found from the library's answers:
//
//   wkv, wgate   FP32: K 5120 in 20 splits of 256; a split has four chains, chain c the places 8c .. 8c + 7 of every
//                32, one FMA after the other; (c0 + c1) + (c2 + c3); the splits in line
//   wkv alone    a layer of one key a token, FP16: 20 splits of 256, each a chain of tensor-core steps of 4; the splits
//                in line in FP32 (under the server's setting; without it each is rounded to FP16 first)
//   wk           K 512, FP32: lane c has the places c + 16 i; i 0..15 and i 16..31 a chain each, then their sum; the
//                sixteen lanes in line
//   the norms    Triton's sum of 512 or 128 squares over four warps
//
// keys6_multiply: wkv and wgate hold BF16 values, so they are read as such, 10.5 MB in place of 21.
// keys6_store: eight blocks a row. Each makes the row's 512 compressed values and sixteen of its key's 128; one of them
// keeps the unfinished pair, one packs the compressed row, and the one that finishes last norms, turns and packs the key.
// No block waits for another.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "chain.cuh"

namespace {
constexpr int Rows = 6, Deep = 5120, Wide = 512, Key = 128, Turn = 64;
constexpr int Splits = 20, Part = Deep / Splits, Chains = 4, Run = 8, Rounds = Part / (Chains * Run);
constexpr int Halves = 2, Half = Splits / Halves, Outputs = 16, Lanes = 8, Each = Outputs / Lanes;  // a block of keys6_multiply
constexpr int PairThreads = Half * Chains * Lanes, Ahead = 6;
constexpr int Room = Rows * Half * Part + Splits * Outputs * Rows;  // FP32 values of its shared memory
constexpr int Columns = 8, OneThreads = Splits * 8;  // a block of keys6_multiply_one
constexpr int Blocks = 8, Threads = 128, Mine = Key / Blocks;  // of keys6_store, a row's
constexpr int CompressedRow = 288, IndexRow = 68;

struct alignas(16) Work {
  float made[Rows][2 * Wide];  // wkv's rows, then wgate's
  half key[Rows][Key];         // wk's, before the norm
  int count[Rows];             // blocks of a row that have written theirs; 0 between launches
};
struct Multiply {
  const half* x;     // [6, 5120]
  const uint4* pack; // v41keys6_bind.pack_pair
  const half* one;   // [512, 5120], a layer of one key a token
  Work* work;
};
struct Store {
  Work* work;
  const int64_t* positions;    // [6]
  const uint8_t* valid;        // [6]
  const float *angles;         // [7, 64], the turn at each of the step's positions, then at the one before the first
  const float *norm, *key_norm;  // [512], [128]
  const float4* wk;            // v41keys6_bind.pack_key
  float *partial, *candidates;  // [2, 512], [7, 2, 512]; null for a layer of one key a token
  int64_t *metadata;           // [3]
  const int64_t* position;     // [1]
  uint8_t *index, *hot, *host; // [places, 68], [ring, 288], [places, 288]; host only on the card that writes it
  half *compact, *turned;      // [6, 512], [6, 128]
  int ring, ratio;
};

__device__ __forceinline__ void trap() { asm volatile("trap;"); }

__global__ void __launch_bounds__(PairThreads) keys6_multiply(const __grid_constant__ Multiply a) {
  extern __shared__ __align__(16) float room[];
  float* const x = room;                                // [6][2560], a half of K at a time
  float* const sums = room + Rows * Half * Part;        // [20][8 lanes][2][6]
  const int tid = threadIdx.x, lane = tid & 31, split = tid >> 5, c = lane >> 3, o = lane & 7;
  const uint4* from = a.pack + blockIdx.x * (Halves * Rounds * Each * PairThreads) + tid;
  uint4 w[Ahead][Each];
#pragma unroll
  for (int i = 0; i < Ahead; ++i)
#pragma unroll
    for (int j = 0; j < Each; ++j) w[i][j] = __ldg(from + (i * Each + j) * PairThreads);
  float acc[Each][Rows];
#pragma unroll 1
  for (int step = 0; step < Halves * Rounds; ++step) {
    const int t = step % Rounds, half_of = step / Rounds;
    if (t == 0) {
      __syncthreads();
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(a.x + r * Deep + half_of * Half * Part) + tid);
        const half2* h = reinterpret_cast<const half2*>(&v);
        float4* to = reinterpret_cast<float4*>(x + r * Half * Part) + 2 * tid;
        const float2 p = __half22float2(h[0]), q = __half22float2(h[1]), s = __half22float2(h[2]), u = __half22float2(h[3]);
        to[0] = make_float4(p.x, p.y, q.x, q.y), to[1] = make_float4(s.x, s.y, u.x, u.y);
      }
      __syncthreads();
#pragma unroll
      for (int j = 0; j < Each; ++j)
#pragma unroll
        for (int r = 0; r < Rows; ++r) acc[j][r] = 0.f;
    }
    const float4* here = reinterpret_cast<const float4*>(x + split * Part + t * Chains * Run + c * Run);
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      float4 v[Rows];
#pragma unroll
      for (int r = 0; r < Rows; ++r) v[r] = here[r * (Half * Part / 4) + part];
#pragma unroll
      for (int j = 0; j < Each; ++j) {
        const unsigned lo = part ? w[0][j].z : w[0][j].x, hi = part ? w[0][j].w : w[0][j].y;  // two BF16 a word
        const float b[4] = {__uint_as_float(lo << 16), __uint_as_float(lo & 0xffff0000u), __uint_as_float(hi << 16), __uint_as_float(hi & 0xffff0000u)};
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          acc[j][r] = __fmaf_rn(v[r].x, b[0], acc[j][r]);
          acc[j][r] = __fmaf_rn(v[r].y, b[1], acc[j][r]);
          acc[j][r] = __fmaf_rn(v[r].z, b[2], acc[j][r]);
          acc[j][r] = __fmaf_rn(v[r].w, b[3], acc[j][r]);
        }
      }
    }
#pragma unroll
    for (int i = 1; i < Ahead; ++i)
#pragma unroll
      for (int j = 0; j < Each; ++j) w[i - 1][j] = w[i][j];
    if (const int next = step + Ahead; next < Halves * Rounds)
#pragma unroll
      for (int j = 0; j < Each; ++j) w[Ahead - 1][j] = __ldg(from + (next * Each + j) * PairThreads);
    if (t == Rounds - 1)
#pragma unroll
      for (int j = 0; j < Each; ++j)
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          float v = acc[j][r];
          v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
          v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
          if (c == 0) sums[(((half_of * Half + split) * Lanes + o) * Each + j) * Rows + r] = v;
        }
  }
  __syncthreads();
  if (tid < Outputs * Rows) {
    float v = sums[tid];
#pragma unroll 1
    for (int s = 1; s < Splits; ++s) v = __fadd_rn(v, sums[s * Outputs * Rows + tid]);
    a.work->made[tid % Rows][blockIdx.x * Outputs + tid / Rows] = v;
  }
}

// Eight columns a block, a split for each eight threads.
__global__ void __launch_bounds__(OneThreads) keys6_multiply_one(const __grid_constant__ Multiply a) {
  __shared__ float part[Splits][Rows][Columns];
  const int lane = threadIdx.x & 31, split = (threadIdx.x >> 5) * 4 + ((lane >> 2) & 3);
  const int row = min((lane & 3) + 4 * (lane >> 4), Rows - 1), col = blockIdx.x * Columns + (lane & 3) + 4 * (lane >> 4);
  float c[8] = {};
  chain<Part>(c, a.x + row * Deep + split * Part, a.one + col * Deep + split * Part);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    if (const int m = pair_row(lane, j); m < Rows) {
      float* to = &part[split][m][pair_col(lane, j)];
      to[0] = c[2 * j], to[1] = c[2 * j + 1];
    }
  __syncthreads();
  if (threadIdx.x < Rows * Columns) {
    const int m = threadIdx.x / Columns, n = threadIdx.x % Columns;
    float v = part[0][m][n];
#pragma unroll 1
    for (int s = 1; s < Splits; ++s) v = __fadd_rn(v, part[s][m][n]);
    a.work->made[m][blockIdx.x * Columns + n] = rounded(v);
  }
}

// Triton's sum over four warps (norm.py, deepseek_v41_compression.py): lanes in pairs 16 8 4 2 1 apart, then warps 0 + 2 and 1 + 3.
__device__ __forceinline__ float sum_all(float v, float* room) {
#pragma unroll
  for (int d = 16; d; d /= 2) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));
  __syncthreads();
  if (threadIdx.x % 32 == 0) room[threadIdx.x / 32] = v;
  __syncthreads();
  v = __fadd_rn(__fadd_rn(room[0], room[2]), __fadd_rn(room[1], room[3]));
  __syncthreads();
  return v;
}
__device__ __forceinline__ float inverse_root(float sum, float over) {
  float mean, r;
  asm("div.full.f32 %0,%1,%2;" : "=f"(mean) : "f"(sum), "f"(over));
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(__fadd_rn(mean, 1.0e-20f)));
  return r;
}
__device__ __forceinline__ unsigned code(float x) {  // kv_pack._fp4_code
  const float a = fabsf(x);
  unsigned m = a > 0.25f ? 1 : 0;
  m = a >= 0.75f ? 2 : m;
  m = a > 1.25f ? 3 : m;
  m = a >= 1.75f ? 4 : m;
  m = a > 2.5f ? 5 : m;
  m = a >= 3.5f ? 6 : m;
  m = a > 5.f ? 7 : m;
  return ((__float_as_uint(x) >> 31) << 3) | m;
}
// The nearest E4M3 step of 0 < x <= 448, ties to even (fp8_software.fp32_to_fp8_e4m3fn_bits), and its value.
__device__ __forceinline__ unsigned e4m3(float x) {
  x = fminf(x, 448.f);
  if (x < 0x1p-6f) {
    int m;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(m) : "f"(x * 512.f));
    return m;
  }
  const unsigned u = __float_as_uint(x), kept = u >> 20, rest = u & 0xfffffu;
  return kept + (rest > 0x80000u || (rest == 0x80000u && (kept & 1))) - (120u << 3);
}
__device__ __forceinline__ float e4m3_value(unsigned b) {
  return b < 8 ? float(b) * 0x1p-9f : __uint_as_float((b + (120u << 3)) << 20);
}
// Pair i of the last 64 columns, turned by the angle row.
__device__ __forceinline__ float2 turned(float2 v, const float* angle, int i) {
  const float cs = angle[i], sn = angle[Turn / 2 + i];
  return make_float2(rounded(__fsub_rn(__fmul_rn(v.x, cs), __fmul_rn(v.y, sn))), rounded(__fadd_rn(__fmul_rn(v.x, sn), __fmul_rn(v.y, cs))));
}

struct Row {
  float value[Wide];  // the compressed row, FP16 values
  union {
    float lane[Mine][16];
    struct {
      float sum[4];
      uint4 packed[CompressedRow / 16];
    };
    float key[Key];
  };
};

__global__ void __launch_bounds__(Threads) keys6_store(const __grid_constant__ Store a) {
  __shared__ __align__(16) Row s;
  __shared__ int last;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t = blockIdx.x / Blocks, part = blockIdx.x % Blocks;
  const int64_t start = a.positions[0], position = a.positions[t];
  const bool two = a.ratio == 2, done = !two || (start + t + 1) % 2 == 0;
  // One block of a row looks and one writes: the check of the round before must not meet this round's words.
  if (two && part == 2 && tid == 0 && (position != start + t || (t == 0 && (start < 0 || start + Rows > 1048576 || (start != 0 && (start != *a.position || a.metadata[2] != 0)))))) trap();

  // The row's 512 values, four a thread as Triton deals them out.
  const float4 now = reinterpret_cast<const float4*>(a.work->made[t])[tid];
  float v[4] = {now.x, now.y, now.z, now.w};
  if (two) {
    const float4 score = reinterpret_cast<const float4*>(a.work->made[t] + Wide)[tid];
    const float4 old = reinterpret_cast<const float4*>(t ? a.work->made[t - 1] : a.partial)[tid];
    const float4 old_score = reinterpret_cast<const float4*>(t ? a.work->made[t - 1] + Wide : a.partial + Wide)[tid];
    if (part == 0) {  // the pair that this row would leave unfinished, and before the first row the one from last time
      float4* to = reinterpret_cast<float4*>(a.candidates) + (t + 1) * (2 * Wide / 4) + tid;
      const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
      to[0] = done ? zero : now, to[Wide / 4] = done ? zero : score;
      if (t == 0) {
        to = reinterpret_cast<float4*>(a.candidates) + tid;
        to[0] = start == 0 ? zero : old, to[Wide / 4] = start == 0 ? zero : old_score;
      }
    }
    const float before[4] = {old.x, old.y, old.z, old.w}, sb[4] = {old_score.x, old_score.y, old_score.z, old_score.w}, sn[4] = {score.x, score.y, score.z, score.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float most = fmaxf(sb[i], sn[i]), p = expf(__fsub_rn(sb[i], most)), q = expf(__fsub_rn(sn[i], most)), all = __fadd_rn(p, q);
      v[i] = done ? rounded(__fadd_rn(__fmul_rn(__fdiv_rn(p, all), before[i]), __fmul_rn(__fdiv_rn(q, all), v[i]))) : 0.f;
    }
  }
  float squares = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) squares = __fadd_rn(squares, __fmul_rn(v[i], v[i]));
  const float root = inverse_root(sum_all(squares, s.sum), float(Wide));
  const float4 by = reinterpret_cast<const float4*>(a.norm)[tid];
  const float n[4] = {by.x, by.y, by.z, by.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = rounded(__fmul_rn(__fmul_rn(v[i], root), n[i]));
  reinterpret_cast<float4*>(s.value)[tid] = make_float4(v[0], v[1], v[2], v[3]);
  const float* angle = a.angles + (two ? (t ? t - 1 : Rows) : t) * Turn;
  const bool keep = a.valid[t] && position >= 0 && (position + 1) % a.ratio == 0;

  if (part == 1) {  // the compressed row, turned and packed
    if (tid >= (Wide - Turn) / 4) {
      const int i = 2 * (tid - (Wide - Turn) / 4);
      const float2 p = turned(make_float2(v[0], v[1]), angle, i), q = turned(make_float2(v[2], v[3]), angle, i + 1);
      v[0] = p.x, v[1] = p.y, v[2] = q.x, v[3] = q.y;
    }
    reinterpret_cast<uint2*>(a.compact + t * Wide)[tid] = make_uint2(
        __half_as_ushort(__float2half_rn(v[0])) | unsigned(__half_as_ushort(__float2half_rn(v[1]))) << 16,
        __half_as_ushort(__float2half_rn(v[2])) | unsigned(__half_as_ushort(__float2half_rn(v[3]))) << 16);
    float most = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 1));
    most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 2));
    const unsigned step = e4m3(__fdiv_rn(fmaxf(most, 6.f * 0x1p-9f), 6.f));
    const float scale = e4m3_value(step);
    uint8_t* bytes = reinterpret_cast<uint8_t*>(s.packed);
    reinterpret_cast<uint16_t*>(bytes)[tid] = uint16_t(code(__fdiv_rn(v[0], scale)) | code(__fdiv_rn(v[1], scale)) << 4 | code(__fdiv_rn(v[2], scale)) << 8 | code(__fdiv_rn(v[3], scale)) << 12);
    if (tid % 4 == 0) bytes[Wide / 2 + tid / 4] = uint8_t(step);
    __syncthreads();
    if (keep && tid < CompressedRow / 16) {
      const int64_t place = position / a.ratio;
      reinterpret_cast<uint4*>(a.hot + place % a.ring * CompressedRow)[tid] = s.packed[tid];
      if (a.host) reinterpret_cast<uint4*>(a.host + place * CompressedRow)[tid] = s.packed[tid];
    }
  }
  if (two && t == 0 && part == 2 && tid < 3) a.metadata[tid] = tid == 0 ? start : tid == 1 ? Rows : 1;
  __syncthreads();

  // Sixteen of the key's 128: four a warp, a lane one chain of each.
  float acc[4] = {};
  const float4* weight = a.wk + (part * 4 + warp) * 512 + lane;
#pragma unroll 4
  for (int i = 0; i < 16; ++i) {
    const float x = s.value[(lane & 15) + 16 * i + 256 * (lane >> 4)];
    const float4 w = __ldg(weight + i * 32);
    acc[0] = __fmaf_rn(x, w.x, acc[0]), acc[1] = __fmaf_rn(x, w.y, acc[1]), acc[2] = __fmaf_rn(x, w.z, acc[2]), acc[3] = __fmaf_rn(x, w.w, acc[3]);
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float both = __fadd_rn(acc[j], __shfl_xor_sync(0xffffffffu, acc[j], 16));
    if (lane < 16) s.lane[warp * 4 + j][lane] = both;
  }
  __syncthreads();
  if (tid < Mine) {
    float all = s.lane[tid][0];
#pragma unroll 1
    for (int c = 1; c < 16; ++c) all = __fadd_rn(all, s.lane[tid][c]);
    a.work->key[t][part * Mine + tid] = __float2half_rn(all);
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    last = atomicAdd(&a.work->count[t], 1) == Blocks - 1;
    __threadfence();
  }
  __syncthreads();
  if (!last) return;

  // Whoever comes last finishes the row's key.
  if (tid == 0) a.work->count[t] = 0;
  float k = __half2float(__ushort_as_half(static_cast<const volatile uint16_t*>(reinterpret_cast<const uint16_t*>(a.work->key[t]))[tid]));
  const float key_root = inverse_root(sum_all(__fmul_rn(k, k), s.sum), float(Key));
  k = rounded(__fmul_rn(__fmul_rn(key_root, k), a.key_norm[tid]));
  if (tid >= Key - Turn) {
    const float other = __shfl_xor_sync(0xffffffffu, k, 1);
    const float2 p = turned(tid & 1 ? make_float2(other, k) : make_float2(k, other), angle, (tid - (Key - Turn)) / 2);
    k = tid & 1 ? p.y : p.x;
  }
  a.turned[t * Key + tid] = __float2half_rn(k);
  if (!keep) return;
  float most = fabsf(k);
#pragma unroll
  for (int d = 16; d; d /= 2) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, d));
  const unsigned bits = __float_as_uint(__fmul_rn(fmaxf(most, 0x1.8p-124f), float(1.0 / 6.0)));  // kv_pack._ceil_power_two_bits
  const unsigned exponent = (bits >> 23) + ((bits & 0x7fffffu) != 0);
  unsigned word = code(__fdiv_rn(k, __uint_as_float(exponent << 23))) << (4 * (tid & 7));
#pragma unroll
  for (int d = 4; d; d /= 2) word |= __shfl_xor_sync(0xffffffffu, word, d);
  unsigned* to = reinterpret_cast<unsigned*>(a.index + position / a.ratio * IndexRow);
  if ((tid & 7) == 0) to[tid >> 3] = word;
  if (lane == 0) reinterpret_cast<uint8_t*>(to + Key / 8)[warp] = uint8_t(exponent);
}
}  // namespace

extern "C" int keys6_work_bytes() { return sizeof(Work); }
extern "C" int keys6_work_clear(void* work) { return cudaMemset(work, 0, sizeof(Work)); }
extern "C" int keys6(const Multiply* m, const Store* s, cudaStream_t stream) {
  if (s->ratio == 2) {
    constexpr int bytes = Room * sizeof(float);
    // Above 48 KB a card refuses the launch, inside a graph too, unless the kernel has asked for it on that device.
    if (const auto rc = cudaFuncSetAttribute(keys6_multiply, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)) return rc;
    keys6_multiply<<<2 * Wide / Outputs, PairThreads, bytes, stream>>>(*m);
  } else {
    keys6_multiply_one<<<Wide / Columns, OneThreads, 0, stream>>>(*m);
  }
  if (const auto rc = cudaGetLastError()) return rc;
  keys6_store<<<Rows * Blocks, Threads, 0, stream>>>(*s);
  return cudaGetLastError();
}
