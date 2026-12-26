// SPDX-License-Identifier: Apache-2.0
// A dense multiply for few rows on SM70 (VLLM_V41_FEW_ROWS): out[rows, n] = x[rows, k] w[k, n], all FP16, FP32 sums, k a multiple of 64.
//
// cuBLAS cuts a product into tiles of 128 x 128 outputs. A turn has 65 to about 1,000 rows, so its matrices of 1,024 to 1,792 columns make fewer tiles than the
// card has units, and the others stand still. Here a block makes a smaller tile, four warps, one on each quarter of a unit; what it needs of x and w for 64 numbers
// of k lies ready in shared memory while the loads of the next 64 are under way. Every sum is one chain in the order of k, four products a step, as in the cuBLAS
// programs that give the packed multiply's bytes (fixed_blas.EXACT): the same bits in every form and at every row count.
//
// Measured: such a tile waits for its loads and stores in shared memory, not for its products (without the products the
// same time). Two warps of twice the size are slower (one warp a quarter waits for itself), and so is reading x and w through the first cache without the staging.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#ifndef XBREAK  // 1 to 6: builds that must fail the test
#define XBREAK 0
#endif

namespace v41few {
struct Few {
  const half* x;  // [rows, k], ldx halves apart, 16-byte aligned
  const half* w;  // [k, n], ldw halves apart, 16-byte aligned
  half* out;      // [rows, n], ldo halves apart
  int64_t ldx, ldw, ldo;
  int rows, k, n;
  int groups;     // so many products side by side: x lies k, w and out lie n halves behind the one before
};

#ifdef SIM
inline void mma(float (&v)[8], uint2 a, uint2 b) { sim_mma<false>(v, a.x, a.y, b.x, b.y); }
#else
__device__ __forceinline__ void mma(float (&v)[8], uint2 a, uint2 b) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
      : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}
#endif
__device__ __forceinline__ int least(int a, int b) { return a < b ? a : b; }

// A warp's tile is 16 A rows by 16 B columns, a block's High by Wide of them; Stage numbers of k lie in shared memory at a time, twice.
template <int A, int B, int High, int Wide, int Stage>
__global__ void __launch_bounds__(32 * High * Wide) multiply(const Few s) {
  constexpr int Threads = 32 * High * Wide, Rows = 16 * A * High, Columns = 16 * B * Wide, Steps = Stage / 4;
  constexpr int LoadsX = Rows * (Stage / 8) / Threads, LoadsW = Stage * (Columns / 8) / Threads;
  static_assert(LoadsX * Threads == Rows * (Stage / 8) && LoadsW * Threads == Stage * (Columns / 8));
  // [step][16 rows][row, turned on by the step so that a line of x goes to all banks]: four numbers of a row
  __shared__ uint2 sx[2][Steps][Rows / 16][16];
  // [step][16 columns][k in the step][half]: eight numbers of a line of w
  __shared__ uint4 sw[2][Steps][Columns / 16][4][2];
  const int tid = threadIdx.x, l = tid & 31, warp = tid >> 5;
  const half *x = s.x + int64_t(blockIdx.z) * s.k, *w = s.w + int64_t(blockIdx.z) * s.n;
  const int row0 = blockIdx.x * Rows, col0 = blockIdx.y * Columns;

  // Rows and columns behind the last are the last once more; nobody writes them.
  int fx[LoadsX], fw[LoadsW];
#pragma unroll
  for (int i = 0; i < LoadsX; ++i) {
    const int at = tid + i * Threads;
    fx[i] = least(row0 + at / (Stage / 8), s.rows - (XBREAK != 1)) * int(s.ldx) + at % (Stage / 8) * 8;
  }
#pragma unroll
  for (int i = 0; i < LoadsW; ++i) {
    const int at = tid + i * Threads;
    fw[i] = at / (Columns / 8) * int(s.ldw) + least(col0 + at % (Columns / 8) * 8, s.n - 8);
  }
  uint4 cx[LoadsX], cw[LoadsW];
  auto fetch = [&](int stage) {
    const half *nx = x + stage * Stage, *nw = w + stage * Stage * s.ldw;
#pragma unroll
    for (int i = 0; i < LoadsX; ++i) cx[i] = __ldg(reinterpret_cast<const uint4*>(nx + fx[i]));
#pragma unroll
    for (int i = 0; i < LoadsW; ++i) cw[i] = __ldg(reinterpret_cast<const uint4*>(nw + fw[i]));
  };
  auto keep = [&](int side) {
#pragma unroll
    for (int i = 0; i < LoadsX; ++i) {
      const int at = tid + i * Threads, row = at / (Stage / 8), eight = at % (Stage / 8);
      sx[side][2 * eight][row / 16][(row + 2 * eight) & 15] = make_uint2(cx[i].x, cx[i].y);
      sx[side][2 * eight + 1][row / 16][(row + 2 * eight) & 15] = make_uint2(cx[i].z, cx[i].w);
    }
#pragma unroll
    for (int i = 0; i < LoadsW; ++i) {
      const int at = tid + i * Threads, line = at / (Columns / 8), eight = at % (Columns / 8);
      sw[side][line / 4][eight / 2][line & 3][eight & 1] = cw[i];
    }
  };

  const int down = (l >> 2 & 1) * 8, right = l >> 3 & 1;  // the lane's panel among the warp's 2 x 2
  const int lane = down + (l & 3) + (l >> 4) * 4;         // its row of x in the 16
  const int high = warp % High * A, wide = warp / High * B;
  float acc[A][B][8] = {};
  const int stages = s.k / Stage - (XBREAK == 2);
  fetch(0);
  keep(0);
#pragma unroll 1
  for (int stage = 0; stage < stages; ++stage) {
    const int side = stage & 1;
    __syncthreads();
    if (stage + 1 < stages) fetch(stage + 1);
    uint2 a[A], b[B];
    auto take = [&](int step) {
#pragma unroll
      for (int i = 0; i < A; ++i) a[i] = sx[side][step][high + i][(lane + (step & ~1)) & 15];
#pragma unroll
      for (int j = 0; j < B; ++j) b[j] = reinterpret_cast<const uint2*>(sw[side][step][wide + j][l & 3])[right * 2 + (l >> 4)];
    };
    take(0);
#pragma unroll 4
    for (int step = 0; step < Steps; ++step) {
      uint2 p[A], q[B];
#pragma unroll
      for (int i = 0; i < A; ++i) p[i] = a[i];
#pragma unroll
      for (int j = 0; j < B; ++j) q[j] = b[j];
      if (step + 1 < Steps) take(step + 1 - (XBREAK == 3 && step == 7));
#pragma unroll
      for (int i = 0; i < A; ++i)
#pragma unroll
        for (int j = 0; j < B; ++j) mma(acc[i][j], p[i], q[j]);
    }
    if (XBREAK == 6) __syncthreads();  // harmless: the build that shows that the test does not refuse everything
    if (stage + 1 < stages) keep(side ^ 1);
  }
  half* out = s.out + int64_t(blockIdx.z) * s.n;
#pragma unroll
  for (int i = 0; i < A; ++i)
#pragma unroll
    for (int j = 0; j < B; ++j)
#pragma unroll
      for (int v = 0; v < 8; v += 2) {
        const int row = row0 + 16 * (high + i) + down + (l & 1) + (v & 2) + (l >> 4) * 4, col = col0 + 16 * (wide + j) + 8 * right + (v & 4) + (l & 2);
        if (row < s.rows && col < s.n - (XBREAK == 4 ? 2 : 0))
          *reinterpret_cast<half2*>(out + row * (XBREAK == 5 ? int64_t(s.n) * s.groups : s.ldo) + col) = __floats2half2_rn(acc[i][j][v], acc[i][j][v + 1]);
      }
}


#ifndef SIM
template <int A, int B, int High, int Wide, int Stage>
cudaError_t launch(const Few& s, cudaStream_t stream) {
  const dim3 grid((s.rows + 16 * A * High - 1) / (16 * A * High), (s.n + 16 * B * Wide - 1) / (16 * B * Wide), s.groups);
  multiply<A, B, High, Wide, Stage><<<grid, 32 * High * Wide, 0, stream>>>(s);
  return cudaGetLastError();
}
#endif
}  // namespace v41few

#define FEW_FORMS(run)           \
  switch (form) {                \
    case 0: run(2, 2, 2, 2, 64); \
    case 1: run(2, 3, 2, 2, 64); \
    case 2: run(4, 2, 2, 2, 64); \
  }
#ifndef SIM
extern "C" __attribute__((visibility("default"))) int few_multiply(const v41few::Few* s, int form, cudaStream_t stream) {
#define RUN(a, b, high, wide, stage) return v41few::launch<a, b, high, wide, stage>(*s, stream)
  FEW_FORMS(RUN)
  return -1;
}
#endif
