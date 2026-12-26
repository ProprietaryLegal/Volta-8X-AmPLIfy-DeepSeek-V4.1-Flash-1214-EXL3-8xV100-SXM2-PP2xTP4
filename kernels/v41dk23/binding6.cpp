// SPDX-License-Identifier: Apache-2.0
// The target's six-row launches (settle6.cu, attend6.cu) as torch operators of v41dk23.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>
#include <torch/library.h>

#include <optional>
#include <tuple>

#include "draft.h"

namespace {
using at::Tensor;
using c10::IntArrayRef;

cudaStream_t stream() { return at::cuda::getCurrentCUDAStream().stream(); }
void launched(const char* name) {
  const cudaError_t rc = cudaGetLastError();
  TORCH_CHECK(rc == cudaSuccess, name, ": ", cudaGetErrorString(rc));
}
void need(const Tensor& t, IntArrayRef shape, at::ScalarType type, const Tensor& like,
          const char* name) {
  TORCH_CHECK(t.sizes() == shape && t.scalar_type() == type && t.is_contiguous() &&
                  t.is_cuda() && t.device() == like.device() &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              "v41dk23: ", name, " must be aligned contiguous ", type, " ", shape, ", got ",
              t.scalar_type(), " ", t.sizes());
}
void sm70(const Tensor& x) {
  const auto* prop = at::cuda::getDeviceProperties(x.device().index());
  TORCH_CHECK(prop->major == 7 && prop->minor == 0, "v41dk23: these kernels are for sm_70");
}

// From a layer's experts to the next half's input in one launch.
void settle6(IntArrayRef boxes, int64_t rank, const Tensor& x, const Tensor& routes,
             const Tensor& weights, const Tensor& residual, const Tensor& post,
             const Tensor& comb, const Tensor& fn, const Tensor& collapse, const Tensor& norm,
             const Tensor& scale, const Tensor& base, const Tensor& out, const Tensor& pre,
             const Tensor& post_next, const Tensor& comb_next, const Tensor& sums,
             const Tensor& arrived) {
  c10::cuda::CUDAGuard guard(x.device());
  sm70(x);
  constexpr int64_t n = dk::kSixRows, k = dk::kTargetTop, h = dk::kHidden;
  TORCH_CHECK(boxes.size() == 4 && rank >= 0 && rank < 4, "v41dk23 settle6: four mailboxes");
  dk::Settle6Args a{};
  for (int i = 0; i < 4; ++i) {
    TORCH_CHECK(boxes[i] && boxes[i] % 16 == 0, "v41dk23 settle6: mailbox ", i);
    a.box[i] = reinterpret_cast<void*>(boxes[i]);
  }
  need(routes, {n * k, h}, at::kHalf, x, "routes");
  need(weights, {n, k}, at::kFloat, x, "weights");
  need(x, {n, h}, at::kHalf, x, "x");
  need(residual, {n, 4, h}, at::kFloat, x, "residual");
  need(post, {n, 4}, at::kFloat, x, "post");
  need(comb, {n, 4, 4}, at::kFloat, x, "comb");
  need(fn, {24, 4 * h}, at::kFloat, x, "fn");
  need(collapse, {n, 4}, at::kFloat, x, "collapse");
  need(norm, {h}, at::kFloat, x, "norm");
  need(scale, {3}, at::kFloat, x, "scale");
  need(base, {24}, at::kFloat, x, "base");
  need(out, {n, h}, at::kHalf, x, "out");
  need(pre, {n, 4}, at::kFloat, x, "pre");
  need(post_next, {n, 4}, at::kFloat, x, "post_next");
  need(comb_next, {n, 4, 4}, at::kFloat, x, "comb_next");
  need(sums, {n, 20, 26}, at::kFloat, x, "sums");
  need(arrived, {3}, at::kInt, x, "arrived");
  a.rank = int(rank);
  a.x = static_cast<const half*>(x.data_ptr());
  a.routes = static_cast<const half*>(routes.data_ptr()), a.weights = weights.data_ptr<float>();
  a.residual = residual.data_ptr<float>(), a.post = post.data_ptr<float>();
  a.comb = comb.data_ptr<float>(), a.fn = fn.data_ptr<float>();
  a.collapse = collapse.data_ptr<float>(), a.norm = norm.data_ptr<float>();
  a.scale = scale.data_ptr<float>(), a.base = base.data_ptr<float>();
  a.out = static_cast<half*>(out.data_ptr()), a.pre = pre.data_ptr<float>();
  a.post_next = post_next.data_ptr<float>(), a.comb_next = comb_next.data_ptr<float>();
  a.sums = sums.data_ptr<float>();
  a.arrived = reinterpret_cast<unsigned*>(arrived.data_ptr<int>());
  dk::settle6(a, stream());
  launched("settle6");
}

// settle6 for both halves of a layer. mix: {post, comb, collapse}, or late {the sums of the
// launch before, its scale, its base}. next: {pre, post, comb}, or nothing: left to the next.
void relay6(IntArrayRef boxes, int64_t rank, const Tensor& x, const std::optional<Tensor>& routes,
            const std::optional<Tensor>& weights, const Tensor& residual, at::TensorList mix,
            bool late, const Tensor& fn, const Tensor& norm, const Tensor& scale,
            const Tensor& base, const Tensor& out, at::TensorList next, const Tensor& sums,
            const Tensor& arrived) {
  c10::cuda::CUDAGuard guard(x.device());
  sm70(x);
  constexpr int64_t n = dk::kSixRows, k = dk::kTargetTop, h = dk::kHidden;
  TORCH_CHECK(boxes.size() == 4 && rank >= 0 && rank < 4, "v41dk23 relay6: four mailboxes");
  TORCH_CHECK(routes.has_value() == weights.has_value() && mix.size() == 3 &&
                  (next.empty() || next.size() == 3),
              "v41dk23 relay6: routes with weights, three of the mix, three or none of the next");
  dk::Settle6Args a{};
  for (int i = 0; i < 4; ++i) {
    TORCH_CHECK(boxes[i] && boxes[i] % 16 == 0, "v41dk23 relay6: mailbox ", i);
    a.box[i] = reinterpret_cast<void*>(boxes[i]);
  }
  a.rank = int(rank);
  if (routes) {
    need(*routes, {n * k, h}, at::kHalf, x, "routes");
    need(*weights, {n, k}, at::kFloat, x, "weights");
    a.routes = static_cast<const half*>(routes->data_ptr()), a.weights = weights->data_ptr<float>();
  }
  need(x, {n, h}, at::kHalf, x, "x");
  need(residual, {n, 4, h}, at::kFloat, x, "residual");
  need(fn, {24, 4 * h}, at::kFloat, x, "fn");
  need(norm, {h}, at::kFloat, x, "norm");
  need(scale, {3}, at::kFloat, x, "scale");
  need(base, {24}, at::kFloat, x, "base");
  need(out, {n, h}, at::kHalf, x, "out");
  need(sums, {n, 20, 26}, at::kFloat, x, "sums");
  need(arrived, {3}, at::kInt, x, "arrived");
  if (late) {
    need(mix[0], {n, 20, 26}, at::kFloat, x, "the sums before");
    need(mix[1], {3}, at::kFloat, x, "the scale before");
    need(mix[2], {24}, at::kFloat, x, "the base before");
    TORCH_CHECK(mix[0].data_ptr() != sums.data_ptr(), "v41dk23 relay6: two sets of sums");
    a.before = mix[0].data_ptr<float>(), a.scale_was = mix[1].data_ptr<float>();
    a.base_was = mix[2].data_ptr<float>();
  } else {
    need(mix[0], {n, 4}, at::kFloat, x, "post");
    need(mix[1], {n, 4, 4}, at::kFloat, x, "comb");
    need(mix[2], {n, 4}, at::kFloat, x, "collapse");
    a.post = mix[0].data_ptr<float>(), a.comb = mix[1].data_ptr<float>();
    a.collapse = mix[2].data_ptr<float>();
  }
  if (!next.empty()) {
    need(next[0], {n, 4}, at::kFloat, x, "pre");
    need(next[1], {n, 4}, at::kFloat, x, "post_next");
    need(next[2], {n, 4, 4}, at::kFloat, x, "comb_next");
    a.pre = next[0].data_ptr<float>(), a.post_next = next[1].data_ptr<float>();
    a.comb_next = next[2].data_ptr<float>();
  }
  a.x = static_cast<const half*>(x.data_ptr());
  a.residual = residual.data_ptr<float>(), a.fn = fn.data_ptr<float>();
  a.norm = norm.data_ptr<float>(), a.scale = scale.data_ptr<float>();
  a.base = base.data_ptr<float>(), a.out = static_cast<half*>(out.data_ptr());
  a.sums = sums.data_ptr<float>();
  a.arrived = reinterpret_cast<unsigned*>(arrived.data_ptr<int>());
  dk::settle6(a, stream());
  launched("relay6");
}

// A target layer's attention in one launch.
void attend6(const Tensor& q, const Tensor& ring, const Tensor& values, const Tensor& positions,
             const Tensor& valid, const Tensor& topk, const Tensor& hot, const Tensor& sink,
             const Tensor& angles, int64_t ratio, bool insert, const Tensor& scores,
             const Tensor& arrived, const Tensor& out) {
  c10::cuda::CUDAGuard guard(q.device());
  sm70(q);
  constexpr int64_t n = dk::kSixRows;
  need(q, {n, 16, 512}, at::kHalf, q, "q");
  need(ring, {256, 512}, at::kHalf, q, "ring");
  need(values, {n, 512}, at::kHalf, q, "values");
  need(topk, {n, 512}, at::kInt, q, "topk");
  need(sink, {16}, at::kFloat, q, "sink");
  need(scores, {n, 16, 640}, at::kFloat, q, "scores");
  need(arrived, {n}, at::kInt, q, "arrived");
  need(out, {n, 16, 512}, at::kHalf, q, "out");
  const int64_t rows = hot.dim() == 2 ? hot.size(0) : 0;
  need(hot, {rows, 288}, at::kByte, q, "hot");
  TORCH_CHECK(rows >= 512 && rows <= (1 << 30) && (rows & (rows - 1)) == 0,
              "v41dk23 attend6: hot rows must be a power of two, got ", rows);
  for (const auto& [t, type, name] : {std::tuple{&positions, at::kLong, "positions"},
                                       std::tuple{&valid, at::kBool, "valid"}})  // may start anywhere
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == type && t->is_contiguous() && t->dim() == 1 &&
                    t->size(0) == n && t->device() == q.device(),
                "v41dk23 attend6: ", name, " has six values of ", type);
  TORCH_CHECK(angles.is_cuda() && angles.scalar_type() == at::kFloat && angles.is_contiguous() &&
                  angles.dim() == 2 && angles.size(0) >= n && angles.size(1) == 64 &&
                  angles.device() == q.device(),
              "v41dk23 attend6: angles is a row of 64 for each of the six");
  TORCH_CHECK(ratio == 1 || ratio == 2, "v41dk23 attend6: ratio ", ratio);
  dk::Attend6Args a{};
  a.q = static_cast<const half*>(q.data_ptr()), a.ring = static_cast<half*>(ring.data_ptr());
  a.values = static_cast<const half*>(values.data_ptr());
  a.positions = positions.data_ptr<int64_t>(), a.valid = valid.data_ptr<bool>();
  a.topk = topk.data_ptr<int>(), a.hot = hot.data_ptr<uint8_t>();
  a.sink = sink.data_ptr<float>(), a.angles = angles.data_ptr<float>();
  a.rows = int(rows), a.ratio = int(ratio), a.insert = insert;
  a.scores = scores.data_ptr<float>();
  a.arrived = reinterpret_cast<unsigned*>(arrived.data_ptr<int>());
  a.out = static_cast<half*>(out.data_ptr());
  dk::attend6(a, stream());
  launched("attend6");
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(v41dk23, m) {
  m.def(
      "settle6(int[] boxes, int rank, Tensor x, Tensor routes, Tensor weights, Tensor(a!) residual, "
      "Tensor post, Tensor comb, Tensor fn, Tensor collapse, Tensor norm, Tensor scale, Tensor base, "
      "Tensor(b!) out, Tensor(c!) pre, Tensor(d!) post_next, Tensor(e!) comb_next, Tensor(f!) sums, "
      "Tensor(g!) arrived) -> ()");
  m.def(
      "relay6(int[] boxes, int rank, Tensor x, Tensor? routes, Tensor? weights, Tensor(a!) residual, "
      "Tensor[] mix, bool late, Tensor fn, Tensor norm, Tensor scale, Tensor base, Tensor(b!) out, "
      "Tensor(c!)[] next, Tensor(d!) sums, Tensor(e!) arrived) -> ()");
  m.def(
      "attend6(Tensor q, Tensor(a!) ring, Tensor values, Tensor positions, Tensor valid, Tensor topk, "
      "Tensor hot, Tensor sink, Tensor angles, int ratio, bool insert, Tensor(b!) scores, "
      "Tensor(c!) arrived, Tensor(d!) out) -> ()");
}
TORCH_LIBRARY_IMPL(v41dk23, CUDA, m) {
  m.impl("settle6", &settle6);
  m.impl("relay6", &relay6);
  m.impl("attend6", &attend6);
}
