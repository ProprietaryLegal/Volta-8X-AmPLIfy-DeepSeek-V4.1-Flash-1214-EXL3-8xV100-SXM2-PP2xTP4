// SPDX-License-Identifier: Apache-2.0
#include "dense8.cuh"

namespace {
template <int W, int B, int Depth, int PerSM>
__global__ void __launch_bounds__(W * 32, PerSM)
    draft_dense8(const __grid_constant__ dk::DenseArgs a) {
  dense8_tile<W, B, Depth>(a, blockIdx.x);
}
}  // namespace

namespace dk {
bool dense8(const DenseArgs& a, int k, int tiles, cudaStream_t stream) {
  const dim3 grid(tiles);
  switch (k) {
    case 15360: draft_dense8<16, 30, 2, 1><<<grid, 512, 0, stream>>>(a); return true;
    case 5120: draft_dense8<16, 10, 2, 1><<<grid, 512, 0, stream>>>(a); return true;
    case 4096: draft_dense8<16, 8, 2, 1><<<grid, 512, 0, stream>>>(a); return true;
    case 2048: draft_dense8<8, 8, 2, 2><<<grid, 256, 0, stream>>>(a); return true;
    case 1280: draft_dense8<8, 5, 2, 2><<<grid, 256, 0, stream>>>(a); return true;
    case 576: draft_dense8<9, 2, 2, 2><<<grid, 288, 0, stream>>>(a); return true;
    default: return false;
  }
}
}  // namespace dk
