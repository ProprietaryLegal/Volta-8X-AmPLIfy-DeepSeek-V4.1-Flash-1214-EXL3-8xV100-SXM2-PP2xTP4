// SPDX-License-Identifier: Apache-2.0
// cuBLAS policy matches csrc/sm70_turbomind/ops/gguf_dequant_sm70.cu:136.
// This host-only extension introduces no new arithmetic kernels.
#include <torch/library.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/ScopeExit.h>

namespace {
at::Tensor project(at::Tensor input, at::Tensor weight, int64_t mode,
                   int64_t algorithm_id) {
  TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kHalf &&
                  input.dim() == 3 && input.is_contiguous(),
              "S4 input must be contiguous CUDA FP16 [M,G,K]");
  const int64_t m = input.size(0), groups = input.size(1), k = input.size(2);
  const int64_t width = 1024, n = groups * width;
  TORCH_CHECK(groups == 2 && k == 4096 && m > 64 && m <= 8192,
              "S4 admits the TP4-rank geometry only");
  TORCH_CHECK(weight.device() == input.device() &&
                  weight.scalar_type() == at::kHalf && weight.is_contiguous() &&
                  weight.sizes() == at::IntArrayRef({k, n}),
              "S4 restored weight must be contiguous CUDA FP16 [K,G*1024]");
  TORCH_CHECK(mode >= 0 && mode <= 2 && algorithm_id >= -1 && algorithm_id <= 15,
              "S4 mode/algorithm is invalid");
  const c10::cuda::CUDAGuard guard(input.device());
  auto handle = at::cuda::getCurrentCUDABlasHandle();
  cublasMath_t saved_math;
  TORCH_CUDABLAS_CHECK(cublasGetMathMode(handle, &saved_math));
  TORCH_CUDABLAS_CHECK(cublasSetMathMode(
      handle, static_cast<cublasMath_t>(
                  CUBLAS_TENSOR_OP_MATH |
                  CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)));
  // Tensor allocation/packing may throw before the explicit status checks.
  // Restore the borrowed shared handle on every exit, including real OOM.
  auto restore_math = c10::make_scope_exit([&] {
    TORCH_CUDABLAS_CHECK(cublasSetMathMode(handle, saved_math));
  });
  const float alpha = 1.f, beta = 0.f;
  const auto algorithm = algorithm_id == -1
      ? CUBLAS_GEMM_DEFAULT_TENSOR_OP
      : static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_ALGO0_TENSOR_OP + algorithm_id);
  at::Tensor result;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (mode == 2) {
    // Row-major [M,G,K] input and [K,G*1024] weights are consumed in place.
    // Each batch is a different group with a common padded leading dimension.
    // Keep each output matrix in a disjoint packed range, as cuBLAS requires.
    // The final permutation/copy is deliberately included in measured cost.
    const auto packed_output = at::empty({groups, m, width}, input.options());
    status = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, width, m, k, &alpha,
        weight.data_ptr(), CUDA_R_16F, n, width,
        input.data_ptr(), CUDA_R_16F, groups * k, k, &beta,
        packed_output.data_ptr(), CUDA_R_16F, width, m * width, groups,
        CUBLAS_COMPUTE_32F, algorithm);
    if (status == CUBLAS_STATUS_SUCCESS)
      result = packed_output.transpose(0, 1).reshape({m, n});
  } else {
    std::vector<at::Tensor> pieces;
    for (int64_t group = 0; group < groups; ++group) {
      const auto rows = input.select(1, group).contiguous();
      const auto output = at::empty({m, mode == 0 ? n : width}, input.options());
      const auto* w = static_cast<const at::Half*>(weight.data_ptr()) +
                      (mode == 0 ? 0 : group * width);
      status = cublasGemmEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, output.size(1), m, k, &alpha,
          w, CUDA_R_16F, n, rows.data_ptr(), CUDA_R_16F, k, &beta,
          output.data_ptr(), CUDA_R_16F, output.size(1), CUBLAS_COMPUTE_32F,
          algorithm);
      if (status != CUBLAS_STATUS_SUCCESS) break;
      pieces.push_back(mode == 0 ? output.narrow(1, group * width, width) : output);
    }
    if (status == CUBLAS_STATUS_SUCCESS) result = at::cat(pieces, -1);
  }
  TORCH_CUDABLAS_CHECK(status);
  return result;
}
}  // namespace

TORCH_LIBRARY(k3s4, module) {
  module.def("project(Tensor input, Tensor weight, int mode, int algorithm) -> Tensor");
}
TORCH_LIBRARY_IMPL(k3s4, CUDA, module) {
  module.impl("project", project);
}
