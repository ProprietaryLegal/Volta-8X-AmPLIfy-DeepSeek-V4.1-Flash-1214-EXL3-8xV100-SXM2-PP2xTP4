// SPDX-License-Identifier: Apache-2.0
// NVIDIA CUTLASS GEMM (BSD-3-Clause), Volta FP32 accumulators, one K slice.
// The shape follows the native SM70 type choices in qwen38_prefill_cutlass.cu.
#include <cuda_runtime.h>
#include <cutlass/gemm/device/gemm.h>

namespace {
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Shared = cutlass::gemm::device::Gemm<
    Half, Row, Half, Row, Half, Row, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm70,
    cutlass::gemm::GemmShape<128, 64, 32>,
    cutlass::gemm::GemmShape<64, 32, 32>,
    cutlass::gemm::GemmShape<8, 8, 4>,
    cutlass::epilogue::thread::LinearCombination<Half, 8, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>, 2, 8, 8,
    false>;
}  // namespace

extern "C" int v41_shared4k(const Half* input, const Half* expanded, Half* output,
                            int rows, cudaStream_t stream) {
  constexpr int k = 5120, n = 576;
  if (!input || !expanded || !output || (rows != 4092 && rows != 4096) ||
      ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(expanded) |
        reinterpret_cast<uintptr_t>(output)) & 15)) {
    return -1;
  }
  Shared::Arguments args({rows, n, k}, {input, k}, {expanded, n}, {output, n},
                         {output, n}, {1.0f, 0.0f}, 1);
  const auto legal = Shared::can_implement(args);
  if (legal != cutlass::Status::kSuccess) return static_cast<int>(legal);
  if (Shared::get_workspace_size(args)) return -2;
  Shared gemm;
  return static_cast<int>(gemm(args, nullptr, stream));
}
