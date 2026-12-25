// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include "tiles.h"

namespace {
using at::Tensor;
enum class Mode { Tiles, Panels, Six, W13K64 };
template <bool W2, Mode M = Mode::Tiles>
void project(const Tensor& x, const Tensor& code, const Tensor& scale,
             const Tensor& global, const Tensor& perm, const Tensor& ids,
             const Tensor& off, Tensor y) {
  TORCH_CHECK(x.is_cuda(), "v41tiles requires CUDA");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(prop->major == 7 && prop->minor == 0, "v41tiles requires SM70");
  constexpr int n = W2 ? 5120 : 1152, k = W2 ? 576 : 5120;
  TORCH_CHECK(
      y.dim() == 2 && y.size(0) > 0 && y.size(0) % 6 == 0 && y.size(0) <= 65535,
      "v41tiles needs 1..10922 tokens with six routes each");
  const int slots = y.size(0), m = slots / 6;
  auto check = [&](const Tensor& t, at::ScalarType type,
                   at::IntArrayRef shape) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == type &&
                    t.is_contiguous() && t.sizes() == shape,
                "v41tiles requires colocated contiguous ", type, " ", shape);
  };
  check(x, at::kHalf, {W2 ? slots : m, k});
  check(y, at::kHalf, {slots, n});
  check(code, at::kByte, {384, n, k / 2});
  check(scale, at::kByte, {384, n, k / 32});
  check(global, at::kFloat, {384});
  check(perm, at::kInt, {slots});
  check(ids, at::kInt, {slots});
  check(off, at::kInt, {slots + 1});
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(code.data_ptr()) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(y.data_ptr()) % 4 == 0,
              "unaligned v41tiles input or output");
  static_assert(!W2 || M != Mode::W13K64);
  if constexpr (M == Mode::Panels || M == Mode::W13K64) {
    TORCH_CHECK(m >= 192 && m <= 4096, "expert panels require 192..4096 rows");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(y.data_ptr()) % 8 == 0,
                "expert panel output requires 8-byte alignment");
  }
  if constexpr (M == Mode::Six) {
    TORCH_CHECK(m == 6, "six-row expert projection requires 36 slots");
  }
  constexpr auto launch = M == Mode::Six      ? launch_six
                          : M == Mode::W13K64 ? launch_w13_k64
                          : M == Mode::Panels ? launch_panels
                                              : launch_experts;
  launch(W2, code.data_ptr(), scale.data_ptr<uint8_t>(),
         global.data_ptr<float>(), x.data_ptr(), y.data_ptr(),
         perm.data_ptr<int>(), ids.data_ptr<int>(), off.data_ptr<int>(), m,
         at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void woa6(const Tensor& x, at::TensorList codes, at::TensorList high,
          at::TensorList scale, Tensor y) {
  TORCH_CHECK(x.is_cuda(), "woa6 requires CUDA");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(prop->major == 7 && prop->minor == 0, "woa6 requires SM70");
  auto check = [&](const Tensor& t, at::ScalarType type,
                   at::IntArrayRef shape) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == type &&
                    t.is_contiguous() && t.sizes() == shape &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "woa6 requires colocated aligned contiguous ", type, " ",
                shape);
  };
  check(x, at::kHalf, {6, 8192});
  check(y, at::kHalf, {6, 2048});
  TORCH_CHECK(codes.size() == 2 && high.size() == 2 && scale.size() == 2,
              "woa6 needs exactly two Q5_K segments");
  DensePlanes planes{};
  for (int i = 0; i < 2; i++) {
    check(codes[i], at::kByte, {32 * 32 * 2048});
    check(high[i], at::kByte, {32 * 32 * 512});
    check(scale[i], at::kByte, {32 * 32 * 512});
    planes.codes[i] = codes[i].data_ptr();
    planes.high[i] = high[i].data_ptr();
    planes.scale[i] = scale[i].data_ptr();
  }
  launch_woa6(planes, x.data_ptr(), y.data_ptr(),
              at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool BankXor>
void dense6(const Tensor& x, at::TensorList codes, at::TensorList high,
            at::TensorList scale, at::TensorList y) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "dense6 requires a CUDA matrix");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(prop->major == 7 && prop->minor == 0, "dense6 requires SM70");
  auto check = [&](const Tensor& t, at::ScalarType type,
                   at::IntArrayRef shape) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == type &&
                    t.is_contiguous() && t.sizes() == shape &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "dense6 requires colocated aligned contiguous ", type, " ",
                shape);
  };
  TORCH_CHECK(x.size(1) == 5120 || x.size(1) == 1280 || x.size(1) == 2048,
              "unsupported dense6 width");
  int width = x.size(1);
  check(x, at::kHalf, {6, width});
  const bool qkv = width == 5120;
  TORCH_CHECK(!BankXor || !qkv, "dense6_xor requires Q5_K");
  const size_t count = qkv ? 2 : 1;
  TORCH_CHECK(codes.size() == count && high.size() == count &&
                  scale.size() == count && y.size() == count,
              "wrong dense6 segment count");
  DensePlanes planes{};
  for (size_t i = 0; i < count; i++) {
    const int n = qkv ? (i ? 512 : 1280) : (width == 1280 ? 8192 : 5120);
    const int blocks = (n / 32) * (width / 128);
    check(y[i], at::kHalf, {6, n});
    check(codes[i], at::kByte, {blocks * (qkv ? 4096 : 2048)});
    check(high[i], at::kByte, {qkv ? 0 : blocks * 512});
    check(scale[i], at::kByte, {blocks * 512});
    planes.codes[i] = codes[i].data_ptr();
    planes.high[i] = qkv ? nullptr : high[i].data_ptr();
    planes.scale[i] = scale[i].data_ptr();
  }
  launch_dense6(static_cast<DenseInput>(width), BankXor, planes, x.data_ptr(),
                y[0].data_ptr(), qkv ? y[1].data_ptr() : nullptr,
                at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void shared6(const Tensor& x, at::TensorList codes, at::TensorList high,
             at::TensorList scale, at::TensorList y, const Tensor& workspace,
             const Tensor& counters) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "shared6 requires a CUDA matrix");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(prop->major == 7 && prop->minor == 0, "shared6 requires SM70");
  auto check = [&](const Tensor& t, at::ScalarType type,
                   at::IntArrayRef shape) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == type &&
                    t.is_contiguous() && t.sizes() == shape &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "shared6 requires colocated aligned contiguous ", type, " ",
                shape);
  };
  constexpr int width = 5120, n = 576, blocks = 18 * 40;
  constexpr size_t count = 2;
  check(x, at::kHalf, {6, width});
  TORCH_CHECK(workspace.dim() == 1 && workspace.numel() >= 36 * 2 * 256 &&
                  counters.dim() == 1 && counters.numel() >= 36,
              "undersized shared6 scratch");
  check(workspace, at::kFloat, {workspace.numel()});
  check(counters, at::kInt, {counters.numel()});
  TORCH_CHECK(codes.size() == count && high.size() == count &&
                  scale.size() == count && y.size() == count,
              "wrong shared6 segment count");
  DensePlanes planes{};
  for (size_t i = 0; i < count; i++) {
    check(y[i], at::kHalf, {6, n});
    check(codes[i], at::kByte, {blocks * 2048});
    check(high[i], at::kByte, {blocks * 512});
    check(scale[i], at::kByte, {blocks * 512});
    planes.codes[i] = codes[i].data_ptr();
    planes.high[i] = high[i].data_ptr();
    planes.scale[i] = scale[i].data_ptr();
  }
  launch_shared6(planes, x.data_ptr(), y[0].data_ptr(), y[1].data_ptr(),
                 workspace.data_ptr(), counters.data_ptr<int>(),
                 at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void reduce_prefill(const Tensor& down, const Tensor& weights, Tensor out) {
  TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.size(0) >= 192 &&
                  out.size(0) <= 4096,
              "prefill reduction requires 192..4096 rows");
  const int rows = out.size(0);
  auto check = [&](const Tensor& t, at::ScalarType type, at::IntArrayRef shape,
                   uintptr_t align) {
    TORCH_CHECK(t.device() == out.device() && t.scalar_type() == type &&
                    t.is_contiguous() && t.sizes() == shape &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0,
                "prefill reduction requires aligned colocated contiguous ",
                type, " ", shape);
  };
  check(out, at::kFloat, {rows, 5120}, 16);
  check(down, at::kHalf, {6 * rows, 5120}, 8);
  check(weights, at::kFloat, {rows, 6}, 4);
  const c10::cuda::CUDAGuard guard(out.device());
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(prop->major == 7 && prop->minor == 0,
              "prefill reduction requires SM70");
  launch_reduce_prefill(down.data_ptr(), weights.data_ptr<float>(),
                        out.data_ptr<float>(), rows,
                        at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void swiglu(const Tensor& up, Tensor out) {
  TORCH_CHECK(
      up.is_cuda() && up.dim() == 2 && up.size(1) == 1152 && up.size(0) >= 36 &&
          up.size(0) <= 36 * 6 && up.size(0) % 6 == 0 &&
          up.scalar_type() == at::kHalf && up.is_contiguous() &&
          reinterpret_cast<uintptr_t>(up.data_ptr()) % 16 == 0 &&
          out.device() == up.device() && out.scalar_type() == at::kHalf &&
          out.dim() == 2 && out.size(0) == up.size(0) && out.size(1) == 576 &&
          out.is_contiguous() &&
          reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
      "swiglu needs aligned, colocated FP16 [6M,1152] and [6M,576], 6 <= M <= "
      "36");
  const c10::cuda::CUDAGuard guard(up.device());
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(prop->major == 7 && prop->minor == 0, "swiglu requires SM70");
  launch_swiglu(up.data_ptr(), out.data_ptr(), up.size(0),
                at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace
TORCH_LIBRARY(v41tiles, m) {
  m.def("reduce_prefill(Tensor down, Tensor weights, Tensor(a!) out) -> ()");
  m.def("swiglu(Tensor up, Tensor(a!) out) -> ()");
  m.def(
      "dense6_xor(Tensor x, Tensor[] codes, Tensor[] high, Tensor[] scale, "
      "Tensor(a!)[] y) -> ()");
  m.def(
      "shared6(Tensor x, Tensor[] codes, Tensor[] high, Tensor[] scale, "
      "Tensor(a!)[] y, Tensor(b!) workspace, Tensor(c!) counters) -> ()");
  m.def(
      "w13(Tensor x, Tensor codes, Tensor scales, Tensor global_scales, Tensor "
      "perm, Tensor ids, Tensor offsets, Tensor(a!) y) -> ()");
  m.def(
      "w2(Tensor x, Tensor codes, Tensor scales, Tensor global_scales, Tensor "
      "perm, Tensor ids, Tensor offsets, Tensor(a!) y) -> ()");
  m.def(
      "w13_k64(Tensor x, Tensor codes, Tensor scales, Tensor global_scales, "
      "Tensor perm, Tensor ids, Tensor offsets, Tensor(a!) y) -> ()");
  m.def(
      "w13_panels(Tensor x, Tensor codes, Tensor scales, Tensor global_scales, "
      "Tensor "
      "perm, Tensor ids, Tensor offsets, Tensor(a!) y) -> ()");
  m.def(
      "w2_panels(Tensor x, Tensor codes, Tensor scales, Tensor global_scales, "
      "Tensor "
      "perm, Tensor ids, Tensor offsets, Tensor(a!) y) -> ()");
  m.def(
      "w13_six(Tensor x, Tensor codes, Tensor scales, Tensor global_scales, "
      "Tensor "
      "perm, Tensor ids, Tensor offsets, Tensor(a!) y) -> ()");
  m.def(
      "w2_six(Tensor x, Tensor codes, Tensor scales, Tensor global_scales, "
      "Tensor "
      "perm, Tensor ids, Tensor offsets, Tensor(a!) y) -> ()");
  m.def(
      "dense6(Tensor x, Tensor[] codes, Tensor[] high, Tensor[] scale, "
      "Tensor(a!)[] y) -> ()");
  m.def(
      "woa6(Tensor x, Tensor[] codes, Tensor[] high, Tensor[] scale, "
      "Tensor(a!) y) -> ()");
}
TORCH_LIBRARY_IMPL(v41tiles, CUDA, m) {
  m.impl("reduce_prefill", &reduce_prefill);
  m.impl("swiglu", &swiglu);
  m.impl("w13", &project<false>);
  m.impl("w2", &project<true>);
  m.impl("w13_k64", &project<false, Mode::W13K64>);
  m.impl("w13_panels", &project<false, Mode::Panels>);
  m.impl("w2_panels", &project<true, Mode::Panels>);
  m.impl("w13_six", &project<false, Mode::Six>);
  m.impl("w2_six", &project<true, Mode::Six>);
  m.impl("shared6", &shared6);
  m.impl("dense6", &dense6<false>);
  m.impl("dense6_xor", &dense6<true>);
  m.impl("woa6", &woa6);
}
