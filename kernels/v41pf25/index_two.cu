// SPDX-License-Identifier: Apache-2.0
// The prompt index's scores, sixteen rows a block. As v41pf23_index.cu's push, into the same boxes and with the same flags and bits, but a warp
// holds 32 keys and multiplies them with two panels of eight rows before it lets them go: half the reads of the keys. The take is
// v41pf23_long.cu's, which adds a tile as the engine or as NCCL does by its size; here also under 131,072 keys.
#define LBREAK 0
#define ONLY_TWO
#ifndef TBREAK  // 1 to 5: builds that must fail the test
#define TBREAK 0
#endif
#include "v41pf23_long.cu"

namespace {
__global__ void __launch_bounds__(128, 2)
    push_two(const To to, const uint4* __restrict__ q, const uint4* __restrict__ weights, const uint4* __restrict__ keys, int rows, int width, int live,
             int stride, uint32_t call) {
  constexpr int Panels = 2, Line = 64, Passes = Keys / (4 * Line);
  const int row = 8 * Panels * blockIdx.x, tid = threadIdx.x, l = tid & 31, warp = tid >> 5, own = rows / Cards;
  __shared__ uint4 sq[Panels][8][16][8];                 // panel, head, 8-value step, query; eight neighbouring lanes store to all banks once
  __shared__ uint4 weight[8 * Panels];                   // eight halves a row
  __shared__ unsigned turn[4][8 * Panels][Line / 2];     // warp, row, pair of keys
#pragma unroll
  for (int i = tid; i < 1024 * Panels; i += 128) {
    const int h = (i >> 4) & 7, j = i & 15, t = (i >> 7) & 7, p = i >> 10, r = row + 8 * p + t;
    sq[p][h][j][(t ^ j) & 7] = r < rows ? q[128 * (row + (TBREAK == 5 ? 0 : 8 * p)) + (i & 1023)] : make_uint4(0, 0, 0, 0);
  }
  if (tid < 8 * Panels) weight[tid] = row + tid < rows ? weights[row + tid] : make_uint4(0, 0, 0, 0);
  __syncthreads();
  const int a = (l & 3) + ((l >> 4) * 4);   // the lane's query row of a panel
  const int b = (l & 12) * 2 + a;           // and its key column
  const int cr = (l & 1) + ((l >> 4) * 4);  // its accumulators: rows cr, cr + 2
  const int cc = (l & 12) * 2 + (l & 2);    // columns cc, cc + 1, cc + 4, cc + 5
#pragma unroll 1
  for (int pass = 0; pass < Passes; ++pass) {
    const int line = blockIdx.y * Keys + (pass * 4 + warp) * Line;
    if (line >= width) break;
#pragma unroll 1
    for (int half_line = 0; half_line < 2; ++half_line) {
      const int first = line + 32 * half_line;
      const uint4* from = keys + size_t(first + b) * 16;
      const bool alive = first + b < live - (TBREAK == 3);
      float acc[Panels][8][8] = {};
      auto fetch = [&](int j) { return alive && j < 16 ? __ldg(from + j) : make_uint4(0, 0, 0, 0); };
      uint4 next = fetch(0);
#pragma unroll 2
      for (int j = 0; j < 16; ++j) {
        const uint4 kv = next;
        next = fetch(TBREAK == 2 && j == 14 ? 14 : j + 1);
#pragma unroll
        for (int h = 0; h < 8; h += 2) {
          uint4 u[Panels][2];
#pragma unroll
          for (int p = 0; p < Panels; p++)
#pragma unroll
            for (int i = 0; i < 2; i++) u[p][i] = sq[p][h + i][j][(a ^ j) & 7];
#pragma unroll
          for (int p = 0; p < Panels; p++)
#pragma unroll
            for (int i = 0; i < 2; i++) mma(acc[p][h + i], u[p][i].x, u[p][i].y, kv.x, kv.y);
#pragma unroll
          for (int p = 0; p < Panels; p++)
#pragma unroll
            for (int i = 0; i < 2; i++) mma(acc[p][h + i], u[p][i].z, u[p][i].w, kv.z, kv.w);
        }
      }
#pragma unroll
      for (int n = 0; n < Panels; n++)
#pragma unroll
        for (int r2 = 0; r2 < 4; r2 += 2) {
          const uint4 raw = weight[8 * n + cr + r2];
          const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
          for (int c = 0; c < 8; c += 4) {
            const int in = cc + c, col = first + in;
            float x[8], y[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) {
              // as in push: relu commutes with rounding on finite sums; a product of two halves is exact in FP32 before it is rounded to half
              const unsigned one = (h ^ (TBREAK == 1 && h == 7)) & 1 ? words[h / 2] >> 16 : words[h / 2] & 65535u;
              const auto w = __half2half2(__ushort_as_half(static_cast<unsigned short>(one)));
              const auto sum = __floats2half2_rn(fmaxf(acc[n][h][r2 + c], 0.f), fmaxf(acc[n][h][r2 + c + 1], 0.f));
              const auto product = __half22float2(__hmul2(sum, w));
              x[h] = product.x;
              y[h] = product.y;
            }
            const auto xy = __floats2half2_rn(ilp4(x), ilp4(y));
            const unsigned mask = (col < live ? 65535u : 0u) | (col + 1 < live ? 0xffff0000u : 0u);
            turn[warp][8 * n + cr + r2][16 * half_line + (in >> 1)] = (__half_as_ushort(__low2half(xy)) | (unsigned(__half_as_ushort(__high2half(xy))) << 16)) & mask;
          }
        }
    }
    __syncwarp();  // orders the lanes' shared memory within the warp
#pragma unroll
    for (int i = 0; i < 2 * Panels; ++i) {
      const int t = row + (l >> 3) + 4 * i;
      if (t < rows) {
        const unsigned* s = turn[warp][(l >> 3) + 4 * i] + (l & 7) * 4;
        const int card = t / own;
        *reinterpret_cast<uint4*>(to.data[card] + (size_t(t - card * own) * stride + line + (l & 7) * 8) * sizeof(half)) = make_uint4(s[0], s[1], s[2], s[3]);
      }
    }
    __syncwarp();  // the next pass writes `turn` again
  }
  __syncthreads();
  if (tid == 0) {
    fence();
#pragma unroll 1
    for (int p = 0; p < Panels; p++) {  // the flags stay one for eight rows
      const int r = row + 8 * p;
      if (r >= rows || (TBREAK == 4 && p)) break;
      const int at = ((r >> 3) * gridDim.y + blockIdx.y) * int{sizeof(Word)}, last = r + 7 < rows ? r + 7 : rows - 1;
      raise(to.flag[r / own] + at, call);
      if (last / own != r / own) raise(to.flag[last / own] + at, call);
    }
  }
}
}  // namespace

// As v41pf23_push, any width up to 524,288.
extern "C" int v41pf25_push(void* const* boxes, int self, uint32_t call, const void* q, const void* weights, const void* keys, int rows, int width, int live,
                           cudaStream_t stream) {
  if (!long_shape(rows, width, live) || self < 0 || self >= Cards || !aligned(q, 16) || !aligned(weights, 16) || !aligned(keys, 16)) return cudaErrorInvalidValue;
  To to;
  for (int c = 0; c < Cards; ++c) {
    auto* box = static_cast<Box*>(boxes[c]);
    if (!aligned(box, 256)) return cudaErrorInvalidValue;
    to.data[c] = box->data[self];
    to.flag[c] = reinterpret_cast<char*>(box->full) + 4 * self;
  }
  push_two<<<dim3((rows + 15) / 16, (width + Keys - 1) / Keys), 128, 0, stream>>>(to, static_cast<const uint4*>(q), static_cast<const uint4*>(weights),
                                                                                 static_cast<const uint4*>(keys), rows, width, live, (width + 63) / 64 * 64, call);
  return cudaGetLastError();
}
