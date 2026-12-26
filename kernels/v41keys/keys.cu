// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_PROMPT_KEYS: the drafter's keys of a prompt's last rows, from the matrix that VLLM_V41_TAIL6 merged for a round's.
//
//   keys_unpack  the merged matrix, eight bits a weight, to FP16 for cuBLAS: [3 taps, 1536 outputs, 5120 inputs], the
//                whole numbers -128 to 127. An output's unit stays outside, so every product is exact.
//   keys_finish  what follows the three products: the taps' sums times their units, the keys' norm, the rotation, the
//                FP8 round trip, and the row in its place in the cache. A block a row and draft layer. The arithmetic is
//                that of tail6_context_kernel's last block (kernels/v41tail6/tail6.cu); only the order of the sums differs.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#ifndef READ  // the CPU test watches every address (tests/v41_cut/keys_cpu.h)
#define READ(p) __ldcs(p)
#define WRITE(p, v) (*(p) = (v))
#endif

namespace {
constexpr int H = 5120, D = 512, Layers = 3, Taps = 3, Out = Layers * D;
constexpr int Groups = H / 16, Tiles = Layers * Taps * (D / 32);  // a tile: 32 outputs, one tap, 320 groups of 16 inputs
constexpr int Each = 16, Share = Groups / Each;                   // a block, one warp, takes 16 groups of a tile
constexpr int Warps = D / 32, Turning = D - 64;                   // the last 32 pairs of a key are rotated
}  // namespace

struct KeysUnpack {
  const uint4* code;  // [Layers, Taps, 16, 320, 32]: 16 weights a lane, value + 128, in the order of mma.m8n8k4 (draft_pack.py)
  half* out;          // [Taps, 1536, 5120]
};
struct KeysFinish {
  const float* sums[Taps];  // [rows, 1536]
  const float* unit;        // [Layers, Taps, 512]
  const float* norm[Layers];
  const void* positions;    // [rows], int32 or int64 as `wide` says
  const int64_t* slot[Layers];  // [rows]; negative: this row leaves no key; none at all: a trial run
  const float* rope;        // [length, 64] cosines and sines, then the 32 frequencies
  half* cache[Layers];      // [pages, block, 512], a page every `stride` values
  int64_t stride[Layers], length;
  int block[Layers];
  int rows, wide;
};

namespace {
// 0x6400 | u is the FP16 number 1024 + u, so the difference is the weight, exactly. Bytes 0 and 2: two neighbouring inputs.
__device__ __forceinline__ uint32_t weights(uint32_t two) {
  const uint32_t up = (two & 0x00ff00ffu) | 0x64006400u, middle = 0x64806480u;
  const half2 v = __hsub2(*reinterpret_cast<const half2*>(&up), *reinterpret_cast<const half2*>(&middle));
  return *reinterpret_cast<const uint32_t*>(&v);
}

// A lane holds 16 inputs of one output, but a row of the matrix is one output's 5,120. Stored as they come, the warps
// kept 40 MB of rows half written, more than the second cache holds: 1.07 ms on a V100. Turned round in shared memory
// first, every store is a whole stretch of 512 bytes.
__global__ void keys_unpack_kernel(const __grid_constant__ KeysUnpack a) {
  __shared__ uint4 cell[Each * 33];  // a group's 32 lanes and one free place, so that a store's lanes meet few banks twice
  const int lane = threadIdx.x, tile = blockIdx.x / Share, first = blockIdx.x % Share * Each;
  const int layer = tile / (Tiles / Layers), tap = tile / (D / 32) % Taps;
#pragma unroll
  for (int i = 0; i < Each; ++i) cell[i * 33 + lane] = READ(a.code + size_t(tile * Groups + first + i) * 32 + lane);
  __syncthreads();
  half* const to = a.out + size_t(tap * Out + layer * D + tile % (D / 32) * 32) * H + first * 16 + lane * 8;
#pragma unroll
  for (int o = 0; o < 32; ++o) {
    const int from = (o & 3) + 4 * (o >> 3) + 16 * (o >> 2 & 1);  // the lane that holds output o of the tile
    const uint2 c = reinterpret_cast<const uint2*>(cell + (lane >> 1) * 33 + from)[lane & 1];
    WRITE(reinterpret_cast<uint4*>(to + o * H), make_uint4(weights(c.x), weights(c.x >> 8), weights(c.y), weights(c.y >> 8)));
  }
}

// The E4M3 round trip with a power of two for its scale: adding and taking away a power of two with the step's size
// rounds to the step, ties to even. The largest value fixes the scale, so nothing clips.
__device__ __forceinline__ int trip_exponent(float most) {
  const float t = __fmul_rn(fmaxf(most, 1.0e-4f), 1.0f / 448.0f);
  return ((__float_as_int(t) + 0x7fffff) & 0x7f800000) - (6 << 23);
}
__device__ __forceinline__ float trip(float x, int lowest) {
  const float a = fabsf(x), bias = __int_as_float(max(__float_as_int(a) & 0x7f800000, lowest) + (20 << 23));
  return copysignf(__fsub_rn(__fadd_rn(a, bias), bias), x);
}

__global__ void __launch_bounds__(D) keys_finish_kernel(const __grid_constant__ KeysFinish a) {
  __shared__ float every[Warps];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, layer = blockIdx.x % Layers, row = blockIdx.x / Layers;
  float v = 0.f;
#pragma unroll
  for (int p = 0; p < Taps; ++p) v += READ(a.sums[p] + size_t(row) * Out + layer * D + t) * READ(a.unit + (layer * Taps + p) * D + t);
  float sum = v * v;
#pragma unroll
  for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(~0u, sum, i);
  if (!lane) every[warp] = sum;
  __syncthreads();
  sum = every[0];
#pragma unroll
  for (int w = 1; w < Warps; ++w) sum += every[w];
  v = __half2float(__float2half_rn(v * rsqrtf(sum / D + 1.0e-20f) * READ(a.norm[layer] + t)));
  if (warp >= Turning / 32) {
    const int64_t position = a.wide ? static_cast<const int64_t*>(a.positions)[row] : int64_t(static_cast<const int*>(a.positions)[row]);
    const int i = (t - Turning) >> 1;
    float c, s;
    if (position < a.length) {
      c = READ(a.rope + position * 64 + i), s = READ(a.rope + position * 64 + 32 + i);
    } else {
      const float angle = float(position) * READ(a.rope + a.length * 64 + i);
      c = cosf(angle), s = sinf(angle);
    }
    const float other = __shfl_xor_sync(~0u, v, 1);
    v = __half2float(__float2half_rn(t & 1 ? other * s + v * c : v * c - other * s));
  }
  float most = fabsf(v);
#pragma unroll
  for (int i = 16; i; i >>= 1) most = fmaxf(most, __shfl_xor_sync(~0u, most, i));
  __syncthreads();
  if (!lane) every[warp] = most;
  __syncthreads();
  const float* const group = every + (warp & ~3);  // 128 values share a scale
  const int64_t slot = a.slot[layer] ? a.slot[layer][row] : -1;
  if (slot >= 0)
    WRITE(a.cache[layer] + slot / a.block[layer] * a.stride[layer] + slot % a.block[layer] * D + t,
          __float2half_rn(trip(v, trip_exponent(fmaxf(fmaxf(group[0], group[1]), fmaxf(group[2], group[3]))))));
}
}  // namespace

extern "C" int keys_unpack(const KeysUnpack* a, cudaStream_t stream) {
  if ((uintptr_t(a->code) | uintptr_t(a->out)) % 16) return cudaErrorInvalidValue;
  keys_unpack_kernel<<<Tiles * Share, 32, 0, stream>>>(*a);
  return cudaGetLastError();
}
extern "C" int keys_finish(const KeysFinish* a, cudaStream_t stream) {
  if (a->rows < 1) return cudaErrorInvalidValue;
  keys_finish_kernel<<<a->rows * Layers, D, 0, stream>>>(*a);
  return cudaGetLastError();
}
