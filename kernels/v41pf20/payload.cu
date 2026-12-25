// SPDX-License-Identifier: Apache-2.0
// SM70 prompt payloads. All ordering and host ownership remain with SharedEngramRank.
#include <cuda_fp16.h>

#include "payload.h"

namespace v41pf20 {
namespace {
// Twelve 16-byte words per channel per token. Each output plane is one
// contiguous source for a D2H copy on the stream that publishes the request.
__global__ void split_pairs(const uint4* __restrict__ hashes,
                            uint4* __restrict__ planes, int words) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= words) return;
  const int src = i + (i / 12) * 12;
  const uint4 first = hashes[src];
  const uint4 second = hashes[src + 12];
  planes[i] = first;
  planes[i + words] = second;
}

// MXFP4 magnitude = 0, .5, 1, 1.5, 2, 3, 4 or 6. For codes 2..7 the
// low bit is the top fraction bit. Preserve both signs of zero. Like the
// reference, form the scale from exponent bits, multiply in binary32,
// then round once to half. No fast math, FTZ or half intermediate.
__device__ __forceinline__ float e2m1(unsigned code) {
  const unsigned mag = code & 7;
  const unsigned normal = (252u + mag) << 22;
  const unsigned tiny = mag ? 0x3f000000u : 0u;
  return __uint_as_float(((code & 8) << 28) | (mag < 2 ? tiny : normal));
}

// Eight 144-byte rows occupy exactly nine 128-byte transactions. Stage the
// codes and scales together, once. One warp expands one row. A lane owns
// four code bytes inside a single 32-value scale group.
__global__ void unpack_mxfp4(const uint4* __restrict__ raw,
                             uint4* __restrict__ output) {
  __shared__ uint4 tile[8 * 9];
  const int tid = threadIdx.x;
  if (tid < 72) tile[tid] = raw[blockIdx.x * 72 + tid];
  __syncthreads();
  const int row = tid >> 5;
  const int lane = tid & 31;
  const auto* words = reinterpret_cast<const unsigned*>(tile + row * 9);
  const unsigned packed = words[lane];
  const unsigned exponent = (words[32 + (lane >> 4)] >> ((lane & 12) * 2)) & 255;
  const float scale = __uint_as_float(exponent << 23);
  unsigned pairs[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const unsigned byte = packed >> (8 * j);
    const half lo = __float2half_rn(__fmul_rn(e2m1(byte), scale));
    const half hi = __float2half_rn(__fmul_rn(e2m1(byte >> 4), scale));
    pairs[j] = __half_as_ushort(lo) | (unsigned(__half_as_ushort(hi)) << 16);
  }
  output[blockIdx.x * 256 + tid] =
      make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}
}  // namespace

void split_channels(const void* hashes, void* planes, int tokens,
                    cudaStream_t stream) {
  split_pairs<<<(tokens + 15) / 16, 192, 0, stream>>>(
      static_cast<const uint4*>(hashes), static_cast<uint4*>(planes), tokens * 12);
}

void read_rows(const void* bytes, void* output, int rows, cudaStream_t stream) {
  // The binding requires a whole multiple of 24 rows, including the last CTA.
  unpack_mxfp4<<<rows / 8, 256, 0, stream>>>(
      static_cast<const uint4*>(bytes), static_cast<uint4*>(output));
}
}  // namespace v41pf20
