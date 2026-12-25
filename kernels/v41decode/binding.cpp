// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include "decode.h"
namespace {
using at::Tensor;
void sm70() {
  const auto* p = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(p->major == 7 && p->minor == 0, "v41decode requires sm_70");
}
void check(const Tensor& t, const Tensor& x, at::ScalarType dtype,
           at::IntArrayRef sizes, uintptr_t align = 1) {
  TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                  t.scalar_type() == dtype && t.sizes() == sizes &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0,
              "v41decode needs contiguous ", dtype, " ", sizes, " on ",
              x.device(), " aligned to ", align, " bytes");
}
void tile_keys(const Tensor& ring, const Tensor& values, const Tensor& pos,
               const Tensor& valid, const Tensor& idx, const Tensor& hot,
               Tensor keys, Tensor mask, int64_t ratio, int64_t width) {
  TORCH_CHECK(width == 128 || width == 640,
              "Tiled gather writes the full set or window");
  TORCH_CHECK(hot.dim() == 2 && (ratio == 1 || ratio == 2),
              "v41decode requires a 2D hot ring and ratio one or two");
  const auto rows = hot.size(0);
  TORCH_CHECK(rows > 0 && rows <= (1 << 24) && (rows & (rows - 1)) == 0,
              "Invalid hot ring length");
  check(pos, pos, at::kLong, {6});
  check(valid, pos, at::kBool, {6});
  check(idx, pos, at::kInt, {6, 512});
  check(ring, pos, at::kHalf, {256, 512}, 16);
  check(values, pos, at::kHalf, {6, 512}, 16);
  check(hot, pos, at::kByte, {rows, 288}, 4);
  check(keys, pos, at::kHalf, {6, 40, 32, 16, 16}, 16);
  check(mask, pos, at::kBool, {6, 640});
  const c10::cuda::CUDAGuard guard(pos.device());
  sm70();
  C10_CUDA_CHECK(decode1220::gather6(
      ring.data_ptr(), values.data_ptr(), pos.data_ptr<int64_t>(),
      valid.data_ptr<bool>(), idx.data_ptr<int>(), hot.data_ptr<uint8_t>(),
      keys.data_ptr(), mask.data_ptr<bool>(), ratio, rows, width,
      at::cuda::getCurrentCUDAStream()));
}
void qk6(const Tensor& q, const Tensor& keys, Tensor scores) {
  check(q, q, at::kHalf, {6, 16, 512}, 16);
  check(keys, q, at::kHalf, {6, 40, 32, 16, 16}, 16);
  check(scores, q, at::kFloat, {6, 16, 640}, 32);
  const c10::cuda::CUDAGuard guard(q.device());
  sm70();
  C10_CUDA_CHECK(decode1220::qk6(q.data_ptr(), keys.data_ptr(),
                                 scores.data_ptr<float>(),
                                 at::cuda::getCurrentCUDAStream()));
}
void pv6(const Tensor& p, const Tensor& keys, Tensor out) {
  check(p, p, at::kHalf, {6, 16, 640}, 16);
  check(keys, p, at::kHalf, {6, 40, 32, 16, 16}, 16);
  check(out, p, at::kHalf, {6, 16, 512}, 4);
  const c10::cuda::CUDAGuard guard(p.device());
  sm70();
  C10_CUDA_CHECK(decode1220::pv6(p.data_ptr(), keys.data_ptr(), out.data_ptr(),
                                 at::cuda::getCurrentCUDAStream()));
}
// Bank and epoch tensor are mutable. The bank owns the result view.
// Peer pointers are created together via CustomAllreduce.create_shared_buffer.
void score_push6(Tensor bank, int64_t p0, int64_t p1, int64_t p2, int64_t p3,
                 int64_t rank, Tensor epochs, int64_t width, const Tensor& q,
                 const Tensor& w, const Tensor& keys, const Tensor& pos,
                 int64_t ratio, Tensor counts) {
  TORCH_CHECK(width >= 2048 && width <= 524296 && width % 8 == 0 && rank >= 0 &&
                  rank < 4 && (ratio == 1 || ratio == 2) && keys.dim() == 2 &&
                  keys.size(0) > 0 && keys.size(0) <= 524289 &&
                  keys.size(0) <= width,
              "v41decode: invalid index capacity, bank width, rank or ratio");
  check(bank, bank, at::kByte, {1024 + 14 * width * 2}, 16);
  check(epochs, bank, at::kInt, {64}, 4);
  check(q, bank, at::kHalf, {48, 128}, 8);
  check(w, bank, at::kHalf, {48}, 2);
  check(keys, bank, at::kByte, {keys.size(0), 68}, 4);
  check(pos, bank, at::kLong, {6}, 8);
  check(counts, bank, at::kLong, {4}, 8);
  const int64_t ptrs[4] = {p0, p1, p2, p3};
  TORCH_CHECK(ptrs[rank] == reinterpret_cast<int64_t>(bank.data_ptr()),
              "v41decode: wrong local index bank");
  for (int r = 0; r < 4; r++) {
    TORCH_CHECK(ptrs[r] > 0 && ptrs[r] % 16 == 0,
                "v41decode: null or unaligned IPC address");
    for (int j = 0; j < r; j++)
      TORCH_CHECK(ptrs[r] != ptrs[j], "v41decode: repeated IPC address");
  }
  const c10::cuda::CUDAGuard guard(bank.device());
  sm70();
  C10_CUDA_CHECK(decode1220::score_push6(
      q.data_ptr(), w.data_ptr(), keys.data_ptr<uint8_t>(),
      pos.data_ptr<int64_t>(), counts.data_ptr<int64_t>(),
      epochs.data_ptr<int>(), ptrs, rank, width, keys.size(0), ratio,
      at::cuda::getCurrentCUDAStream()));
}
}  // namespace
TORCH_LIBRARY(v41decode, m) {
  m.def(
      "score_push6(Tensor(a!) bank, int p0, int p1, int p2, int p3, "
      "int rank, Tensor(b!) epochs, int width, Tensor q, Tensor w, "
      "Tensor keys, Tensor pos, int ratio, Tensor(c!) counts) -> ()");
  m.def(
      "tile_keys(Tensor ring, Tensor values, Tensor pos, Tensor valid, Tensor "
      "idx, Tensor hot, Tensor(a!) keys, Tensor(b!) mask, int ratio, int "
      "width) -> ()");
  m.def("qk6(Tensor q, Tensor keys, Tensor(a!) scores) -> ()");
  m.def("pv6(Tensor p, Tensor keys, Tensor(a!) out) -> ()");
}
TORCH_LIBRARY_IMPL(v41decode, CUDA, m) {
  m.impl("score_push6", &score_push6);
  m.impl("tile_keys", &tile_keys);
  m.impl("qk6", &qk6);
  m.impl("pv6", &pv6);
}
