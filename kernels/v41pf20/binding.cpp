// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include "payload.h"

namespace v41pf20 {
namespace {
using at::Tensor;

void check(const Tensor& in, const Tensor& out, int64_t tokens) {
  TORCH_CHECK(tokens >= 256 && tokens <= 4096,
              "v41pf20 requires 256..4096 prompt tokens");
  TORCH_CHECK(in.is_cuda() && out.device() == in.device() &&
                  in.is_contiguous() && out.is_contiguous(),
              "v41pf20 requires contiguous tensors on one CUDA device");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(in.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
              "v41pf20 needs 16-byte alignment");
  at::assert_no_overlap(in, out);
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(prop->major == 7 && prop->minor == 0, "v41pf20 requires SM70");
}

void split(const Tensor& hashes, Tensor planes) {
  TORCH_CHECK(hashes.is_cuda() && hashes.dim() == 3 &&
                  hashes.scalar_type() == at::kLong && hashes.size(1) == 2 &&
                  hashes.size(2) == 24,
              "expected [tokens,2,24] int64 CUDA hashes");
  const c10::cuda::CUDAGuard guard(hashes.device());
  const auto n = hashes.size(0);
  check(hashes, planes, n);
  TORCH_CHECK(planes.scalar_type() == at::kLong &&
                  planes.sizes() == at::IntArrayRef({2, n * 24}),
              "expected [2,tokens*24] int64 output");
  split_channels(hashes.data_ptr(), planes.data_ptr(), static_cast<int>(n),
                 at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void unpack(const Tensor& raw, Tensor output) {
  TORCH_CHECK(raw.is_cuda() && raw.dim() == 2 && raw.size(1) == 144 &&
                  raw.scalar_type() == at::kByte && raw.size(0) % 24 == 0,
              "expected [tokens*24,144] uint8 CUDA rows");
  const c10::cuda::CUDAGuard guard(raw.device());
  const auto rows = raw.size(0);
  check(raw, output, rows / 24);
  TORCH_CHECK(output.scalar_type() == at::kHalf &&
                  output.sizes() == at::IntArrayRef({rows, 256}),
              "expected [tokens*24,256] half output");
  read_rows(raw.data_ptr(), output.data_ptr(), static_cast<int>(rows),
            at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

TORCH_LIBRARY(v41pf20, m) {
  m.def("split(Tensor hashes, Tensor(a!) planes) -> ()");
  m.def("unpack(Tensor raw, Tensor(a!) output) -> ()");
}

TORCH_LIBRARY_IMPL(v41pf20, CUDA, m) {
  m.impl("split", &split);
  m.impl("unpack", &unpack);
}
}  // namespace v41pf20
