// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include "astra.h"
namespace {
using at::Tensor;
void sm70() {
  const auto *p = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(p->major == 7 && p->minor == 0, "Astra requires a V100");
}
void check(const Tensor &t, const Tensor &x, at::ScalarType dtype,
           at::IntArrayRef sizes, uintptr_t align = 1) {
  TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                  t.scalar_type() == dtype && t.sizes() == sizes &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0,
              "Astra needs colocated contiguous ", dtype, " ", sizes,
              " with alignment ", align);
}
void qk6(const Tensor &q, const Tensor &keys, Tensor out) {
  check(q, q, at::kHalf, {6, 16, 512}, 32);
  check(keys, q, at::kHalf, {6, 640, 512}, 32);
  check(out, q, at::kFloat, {6, 16, 640}, 32);
  const c10::cuda::CUDAGuard guard(q.device());
  sm70();
  astra1217::qk6(q.data_ptr(), keys.data_ptr(), out.data_ptr<float>(),
                 at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void pv_decode(const Tensor &p, const Tensor &keys, Tensor out) {
  const auto n = p.size(0);
  TORCH_CHECK(n >= 2 && n <= 6, "Astra decode PV requires 2..6 rows");
  check(p, p, at::kHalf, {n, 16, 640}, 16);
  check(keys, p, at::kHalf, {n, 640, 512}, 16);
  check(out, p, at::kHalf, {n, 16, 512}, 4);
  const c10::cuda::CUDAGuard guard(p.device());
  sm70();
  astra1217::pv_decode(p.data_ptr(), keys.data_ptr(), out.data_ptr(), n,
                       at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void gate6(const Tensor &x, const Tensor &w, Tensor out) {
  check(x, x, at::kHalf, {6, 5120}, 16);
  check(w, x, at::kBFloat16, {384, 5120}, 16);
  check(out, x, at::kFloat, {6, 384});
  const c10::cuda::CUDAGuard guard(x.device());
  sm70();
  astra1217::project(x.data_ptr(), w.data_ptr(), out.data_ptr<float>(),
                     at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <bool Decode>
void plan(const Tensor &ids, const Tensor &slots, Tensor perm, Tensor groups,
          Tensor offsets) {
  const auto rows = ids.size(0);
  TORCH_CHECK(Decode ? rows == 6 : rows > 0 && rows <= 4096,
              "Astra route count out of range");
  const int n = 6 * rows;
  check(ids, ids, at::kInt, {rows, 6});
  check(slots, ids, at::kInt, {384});
  check(perm, ids, at::kInt, {n});
  check(groups, ids, at::kInt, {n});
  check(offsets, ids, at::kInt, {n + 1});
  const c10::cuda::CUDAGuard guard(ids.device());
  sm70();
  auto s = at::cuda::getCurrentCUDAStream();
  if constexpr (Decode) {
    astra1217::groups(ids.data_ptr<int>(), slots.data_ptr<int>(),
                      perm.data_ptr<int>(), groups.data_ptr<int>(),
                      offsets.data_ptr<int>(), s);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    // Only the multi-tile path needs counts in device memory.
    Tensor totals;
    if (n > 1024)
      totals = at::empty({(n + 1023) / 1024, 384}, ids.options());
    int rc = astra1217::prefill(
        ids.data_ptr<int>(), slots.data_ptr<int>(), perm.data_ptr<int>(),
        groups.data_ptr<int>(), offsets.data_ptr<int>(),
        n > 1024 ? totals.data_ptr<int>() : nullptr, n, s);
    C10_CUDA_CHECK(static_cast<cudaError_t>(rc));
  }
}
template <bool PV, bool Banks = false>
void launch_attention(const Tensor &x, const Tensor &rows, const Tensor &win,
                      const Tensor &hot, const Tensor &packed, Tensor out,
                      bool warp_pass) {
  auto m = x.size(0);
  check(x, x, at::kHalf, {m, 16, PV ? 640 : 512}, 32);
  check(rows, x, at::kHalf, {rows.size(0), 512}, 16);
  check(win, x, at::kLong, {m, 128});
  check(hot, x, at::kByte, {hot.size(0), 288}, 8);
  if (warp_pass)
    TORCH_CHECK(hot.size(0) <= (1 << 24),
                "Astra warp pass requires 24-bit row numbers");
  check(packed, x, at::kLong, {m, 512});
  check(out, x, PV ? at::kHalf : at::kFloat, {m, 16, PV ? 512 : 640}, 32);
  const c10::cuda::CUDAGuard guard(x.device());
  sm70();
  astra1217::attend(PV, x.data_ptr(), rows.data_ptr(), win.data_ptr<int64_t>(),
                    hot.data_ptr<uint8_t>(), packed.data_ptr<int64_t>(),
                    out.data_ptr(), m, at::cuda::getCurrentCUDAStream(),
                    warp_pass, Banks);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool PV>
void attention(const Tensor &x, const Tensor &rows, const Tensor &win,
               const Tensor &hot, const Tensor &packed, Tensor out) {
  const auto m = x.size(0);
  TORCH_CHECK(m > 0 && m <= 1024 && m % 64 == 0,
              "Astra requires complete passes of 64");
  launch_attention<PV>(x, rows, win, hot, packed, out, false);
}

template <bool PV>
void attention_pass(const Tensor &x, const Tensor &rows, const Tensor &win,
                    const Tensor &hot, const Tensor &packed, Tensor out,
                    bool warp_pass) {
  const auto m = x.size(0);
  TORCH_CHECK(m == 1020 || (warp_pass && (m == 960 || m == 1024)),
              "Astra needs a 1020-row final pass or a 960/1024-row warp pass");
  launch_attention<PV>(x, rows, win, hot, packed, out, warp_pass);
}

template <bool PV>
void attention_banks(const Tensor &x, const Tensor &rows, const Tensor &win,
                     const Tensor &hot, const Tensor &packed, Tensor out) {
  const auto m = x.size(0);
  TORCH_CHECK(m == 960 || m == 1020 || m == 1024,
              "Astra attention banks requires 960, 1020 or 1024 rows");
  launch_attention<PV, true>(x, rows, win, hot, packed, out, true);
}

int check_rows(const Tensor &pos, const Tensor &valid, const Tensor &idx,
               int64_t rows, int64_t ratio) {
  const auto tokens = pos.size(0);
  TORCH_CHECK(tokens > 0 && tokens <= 65535 && (ratio == 1 || ratio == 2) &&
                  rows > 0 && rows <= (1 << 24) && (rows & (rows - 1)) == 0,
              "Astra requires ratio 1 or 2 and a power-of-two hot ring");
  check(pos, pos, at::kLong, {tokens});
  check(valid, pos, at::kBool, {tokens});
  check(idx, pos, at::kInt, {tokens, 512});
  return tokens;
}
void gather(const Tensor &ring, const Tensor &values, const Tensor &pos,
            const Tensor &valid, const Tensor &idx, const Tensor &hot,
            Tensor keys, Tensor mask, int64_t ratio, int64_t first,
            int64_t width) {
  TORCH_CHECK(width == 128 || width == 640,
              "Astra requires a window or the full key set");
  const auto rows = hot.size(0);
  const int tokens = check_rows(pos, valid, idx, rows, ratio);
  const auto n = keys.size(0);
  TORCH_CHECK(n > 0 && n <= 64 && first >= 0 && first <= tokens - n,
              "Invalid attention pass");
  check(ring, pos, at::kHalf, {256, 512}, 16);
  check(values, pos, at::kHalf, {tokens, 512}, 16);
  check(hot, pos, at::kByte, {rows, 288}, 4);
  check(keys, pos, at::kHalf, {n, 640, 512}, 16);
  check(mask, pos, at::kBool, {n, 640});
  const c10::cuda::CUDAGuard guard(pos.device());
  sm70();
  astra1217::gather(ring.data_ptr(), values.data_ptr(), pos.data_ptr<int64_t>(),
                    valid.data_ptr<bool>(), idx.data_ptr<int>(),
                    hot.data_ptr<uint8_t>(), keys.data_ptr(),
                    mask.data_ptr<bool>(), n, rows, ratio, first, tokens, width,
                    at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void prepare(const Tensor &pos, const Tensor &valid, const Tensor &idx,
             Tensor w, Tensor c, Tensor mask, int64_t rows, int64_t ratio) {
  const int tokens = check_rows(pos, valid, idx, rows, ratio);
  check(w, pos, at::kLong, {tokens, 128});
  check(c, pos, at::kLong, {tokens, 512});
  check(mask, pos, at::kBool, {tokens, 640});
  const c10::cuda::CUDAGuard guard(pos.device());
  sm70();
  astra1217::prepare(pos.data_ptr<int64_t>(), valid.data_ptr<bool>(),
                     idx.data_ptr<int>(), w.data_ptr<int64_t>(),
                     c.data_ptr<int64_t>(), mask.data_ptr<bool>(), tokens, rows,
                     ratio, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void residual_inputs(const Tensor &v, const Tensor &y, const Tensor &post,
                     const Tensor &comb) {
  check(v, v, at::kFloat, {6, 4, 5120}, 8);
  check(y, v, at::kHalf, {6, 5120}, 4);
  check(post, v, at::kFloat, {6, 4});
  check(comb, v, at::kFloat, {6, 4, 4});
}
void hc6_parts(const Tensor &v, const Tensor &y, const Tensor &post,
               const Tensor &comb, const Tensor &fn, const Tensor &collapse,
               Tensor buf, Tensor dots, Tensor sq, Tensor csq) {
  residual_inputs(v, y, post, comb);
  check(fn, v, at::kFloat, {24, 20480}, 8);
  check(collapse, v, at::kFloat, {6, 4});
  check(buf, v, at::kFloat, {6, 5120}, 8);
  check(dots, v, at::kFloat, {6, 20, 24});
  check(sq, v, at::kFloat, {6, 20});
  check(csq, v, at::kFloat, {6, 20});
  const c10::cuda::CUDAGuard guard(v.device());
  sm70();
  astra1217::hc6_parts(
      v.data_ptr<float>(), y.data_ptr(), post.data_ptr<float>(),
      comb.data_ptr<float>(), fn.data_ptr<float>(), collapse.data_ptr<float>(),
      buf.data_ptr<float>(), dots.data_ptr<float>(), sq.data_ptr<float>(),
      csq.data_ptr<float>(), at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void mix_inputs(const Tensor &x, const Tensor &dots, const Tensor &sq,
                const Tensor &scale, const Tensor &base, const Tensor &pre,
                const Tensor &post, const Tensor &comb, int64_t n) {
  check(dots, x, at::kFloat, {n, 20, 24});
  check(sq, x, at::kFloat, {n, 20});
  check(scale, x, at::kFloat, {3});
  check(base, x, at::kFloat, {24});
  check(pre, x, at::kFloat, {n, 4});
  check(post, x, at::kFloat, {n, 4});
  check(comb, x, at::kFloat, {n, 4, 4});
}
void hc6_finish(Tensor v, const Tensor &y, const Tensor &pin, const Tensor &cin,
                const Tensor &dots, const Tensor &sq, const Tensor &csq,
                const Tensor &buf, const Tensor &norm, Tensor out,
                const Tensor &scale, const Tensor &base, Tensor pre,
                Tensor post, Tensor comb) {
  residual_inputs(v, y, pin, cin);
  mix_inputs(v, dots, sq, scale, base, pre, post, comb, 6);
  check(csq, v, at::kFloat, {6, 20});
  check(buf, v, at::kFloat, {6, 5120}, 8);
  check(norm, v, at::kFloat, {5120}, 8);
  check(out, v, at::kHalf, {6, 5120}, 4);
  const c10::cuda::CUDAGuard guard(v.device());
  sm70();
  astra1217::hc6_finish(
      v.data_ptr<float>(), y.data_ptr(), pin.data_ptr<float>(),
      cin.data_ptr<float>(), dots.data_ptr<float>(), sq.data_ptr<float>(),
      csq.data_ptr<float>(), buf.data_ptr<float>(), norm.data_ptr<float>(),
      out.data_ptr(), scale.data_ptr<float>(), base.data_ptr<float>(),
      pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
      at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void hc_project(const Tensor &v, const Tensor &fn, Tensor dots, Tensor sq) {
  const auto n = v.size(0);
  TORCH_CHECK(n >= 30 && n <= 4096,
              "Astra HC projection requires 30 to 4096 rows");
  check(v, v, at::kFloat, {n, 4, 5120}, 8);
  check(fn, v, at::kFloat, {24, 20480}, 8);
  check(dots, v, at::kFloat, {n, 20, 24});
  check(sq, v, at::kFloat, {n, 20});
  const c10::cuda::CUDAGuard guard(v.device());
  sm70();
  astra1217::hc_project(v.data_ptr<float>(), fn.data_ptr<float>(),
                        dots.data_ptr<float>(), sq.data_ptr<float>(), n,
                        at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hc_mix(const Tensor &dots, const Tensor &sq, const Tensor &scale,
            const Tensor &base, Tensor pre, Tensor post, Tensor comb) {
  const int64_t n = dots.size(0);
  TORCH_CHECK(n >= 30 && n <= 4096, "Astra wide HC requires 30 to 4096 rows");
  mix_inputs(dots, dots, sq, scale, base, pre, post, comb, n);
  const c10::cuda::CUDAGuard guard(dots.device());
  sm70();
  astra1217::hc_mix(
      dots.data_ptr<float>(), sq.data_ptr<float>(), scale.data_ptr<float>(),
      base.data_ptr<float>(), pre.data_ptr<float>(), post.data_ptr<float>(),
      comb.data_ptr<float>(), n, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool Pairs>
void score_prefill(Tensor out, const Tensor &q, const Tensor &weights,
                   const Tensor &keys, int64_t live) {
  TORCH_CHECK(
      out.is_cuda() && out.dim() == 2 && out.size(0) >= 64 &&
          out.size(0) <= 1024 && out.size(0) % 8 == 0 && out.size(1) >= 32768 &&
          out.size(1) <= 262144 && out.numel() <= (32 << 20) && live >= 0 &&
          live <= out.size(1),
      "Astra prefill scorer requires 64..1024 rows divisible by eight, "
      "32768..262144 keys, valid live count and at most 64 MiB of output");
  int rows = out.size(0), width = out.size(1);
  if constexpr (Pairs) {
    TORCH_CHECK(
        width >= 65536 && width % 2 == 0,
        "Astra prefill scorer requires even width >= 65536 for pair stores");
  }
  check(out, out, at::kHalf, {rows, width}, 4);
  check(q, out, at::kHalf, {rows, 8, 128}, 16);
  check(weights, out, at::kHalf, {rows, 8}, 16);
  check(keys, out, at::kHalf, {width, 128}, 16);
  const c10::cuda::CUDAGuard guard(out.device());
  sm70();
  constexpr auto launch =
      Pairs ? astra1217::score_pairs : astra1217::score_prefill;
  launch(out.data_ptr(), q.data_ptr(), weights.data_ptr(), keys.data_ptr(),
         rows, width, static_cast<int>(live), at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool Sparse, bool Warp = false>
void index_prefill(const Tensor &scores, const Tensor &pos, const Tensor &valid,
                   Tensor out, int64_t ratio) {
  TORCH_CHECK(scores.is_cuda() && scores.dim() == 2 && scores.size(0) >= 64 &&
                  scores.size(0) <= 1024 && scores.size(1) >= 32768 &&
                  scores.size(1) <= 262144 && scores.numel() <= (32 << 20) &&
                  (ratio == 1 || ratio == 2),
              "Astra prefill selection requires 64..1024 rows, 32768..262144 "
              "keys, a 64 MiB score tile or smaller and ratio 1 or 2");
  int rows = scores.size(0), width = scores.size(1);
  check(scores, scores, at::kHalf, {rows, width});
  check(pos, scores, at::kLong, {rows});
  check(valid, scores, at::kBool, {rows});
  check(out, scores, at::kInt, {rows, 512});
  const c10::cuda::CUDAGuard guard(scores.device());
  sm70();
  // Allocate on the caller's stream, including the overlapping index stream.
  auto work =
      at::empty({astra1217::index_prefill_words(rows, width)}, out.options());
  constexpr auto launch =
      Warp ? astra1217::index_warp
           : Sparse ? astra1217::index_sparse : astra1217::index_prefill;
  C10_CUDA_CHECK(launch(scores.data_ptr(), pos.data_ptr<int64_t>(),
                        valid.data_ptr<bool>(), out.data_ptr<int>(),
                        work.data_ptr<int>(), rows, width, ratio,
                        at::cuda::getCurrentCUDAStream()));
}
void score6(Tensor out, const Tensor &q, const Tensor &w, const Tensor &keys,
            const Tensor &pos, int64_t ratio, Tensor counts) {
  TORCH_CHECK(out.is_cuda() && out.dim() == 2 && keys.dim() == 2 &&
                  keys.size(0) > 0 && keys.size(0) <= 524289 &&
                  out.size(1) >= keys.size(0) && out.size(1) <= 524296 &&
                  (ratio == 1 || ratio == 2),
              "Astra six-token scorer requires valid key capacity, output "
              "width and ratio");
  check(out, out, at::kHalf, {6, out.size(1)});
  check(q, out, at::kHalf, {48, 128}, 8);
  check(w, out, at::kHalf, {48});
  check(keys, out, at::kByte, {keys.size(0), 68}, 4);
  check(pos, out, at::kLong, {6});
  check(counts, out, at::kLong, {4}, 8);
  const c10::cuda::CUDAGuard guard(out.device());
  sm70();
  C10_CUDA_CHECK(astra1217::score6(
      out.data_ptr(), q.data_ptr(), w.data_ptr(), keys.data_ptr<uint8_t>(),
      pos.data_ptr<int64_t>(), out.size(1), ratio, counts.data_ptr<int64_t>(),
      at::cuda::getCurrentCUDAStream()));
}
template <bool Wide>
void index_select(const Tensor &scores, const Tensor &pos, const Tensor &valid,
                  Tensor out, Tensor work, int64_t ratio) {
  TORCH_CHECK(scores.is_cuda() && scores.dim() == 2 &&
                  scores.scalar_type() == at::kHalf && scores.size(0) == 6 &&
                  scores.size(1) > 0 && scores.size(1) <= 524289 &&
                  scores.stride(1) == 1 && scores.stride(0) >= scores.size(1) &&
                  scores.stride(0) <= 524296 && (ratio == 1 || ratio == 2),
              "Astra top 512 requires six unit-stride FP16 score rows and "
              "ratio 1 or 2");
  check(pos, scores, at::kLong, {6});
  check(valid, scores, at::kBool, {6});
  check(out, scores, at::kInt, {6, 512});
  check(work, scores, at::kInt, {6, 1552}, Wide ? 16 : 8);
  const c10::cuda::CUDAGuard guard(scores.device());
  sm70();
  C10_CUDA_CHECK(astra1217::index_select(
      scores.data_ptr(), pos.data_ptr<int64_t>(), valid.data_ptr<bool>(),
      out.data_ptr<int>(), work.data_ptr<int>(), scores.size(1),
      scores.stride(0), ratio, at::cuda::getCurrentCUDAStream(), Wide));
}
} // namespace
TORCH_LIBRARY(v41astra, m) {
  m.def("score6(Tensor(a!) out, Tensor q, Tensor weights, Tensor keys, Tensor "
        "pos, "
        "int ratio, Tensor(b!) counts) -> ()");
  m.def("score_prefill(Tensor(a!) out, Tensor q, Tensor weights, Tensor keys, "
        "int live) -> ()");
  m.def("score_pairs(Tensor(a!) out, Tensor q, Tensor weights, Tensor keys, "
        "int live) -> ()");
  m.def(
      "index_prefill(Tensor scores, Tensor pos, Tensor valid, Tensor(a!) out, "
      "int ratio) -> ()");
  m.def("index_sparse(Tensor scores, Tensor pos, Tensor valid, Tensor(a!) out, "
        "int ratio) -> ()");
  m.def("index_warp(Tensor scores, Tensor pos, Tensor valid, Tensor(a!) out, "
        "int ratio) -> ()");
  m.def("index_select(Tensor scores, Tensor pos, Tensor valid, Tensor(a!) out, "
        "Tensor(b!) work, int ratio) -> ()");
  m.def("index_select_wide(Tensor scores, Tensor pos, Tensor valid, Tensor(a!) "
        "out, "
        "Tensor(b!) work, int ratio) -> ()");
  m.def(
      "hc6_parts(Tensor v, Tensor y, Tensor post, Tensor comb, Tensor fn, "
      "Tensor collapse, "
      "Tensor(a!) buf, Tensor(b!) dots, Tensor(c!) sq, Tensor(d!) csq) -> ()");
  m.def(
      "hc6_finish(Tensor(a!) v, Tensor y, Tensor pin, Tensor cin, Tensor dots, "
      "Tensor sq, "
      "Tensor csq, Tensor buf, Tensor norm, Tensor(b!) out, Tensor scale, "
      "Tensor base, "
      "Tensor(c!) pre, Tensor(d!) post, Tensor(e!) comb) -> ()");
  m.def(
      "hc_project(Tensor v, Tensor fn, Tensor(a!) dots, Tensor(b!) sq) -> ()");
  m.def("hc_mix(Tensor dots, Tensor sq, Tensor scale, Tensor base, Tensor(a!) "
        "pre, "
        "Tensor(b!) post, Tensor(c!) comb) -> ()");
  m.def(
      "gather_hot(Tensor ring, Tensor values, Tensor pos, Tensor valid, Tensor "
      "idx, Tensor hot, "
      "Tensor(a!) keys, Tensor(b!) mask, int ratio, int first, int width) -> "
      "()");
  m.def("setup_indices(Tensor pos, Tensor valid, Tensor idx, Tensor(a!) win, "
        "Tensor(b!) packed, "
        "Tensor(c!) mask, int rows, int ratio) -> ()");
  m.def("qk6(Tensor q, Tensor keys, Tensor(a!) out) -> ()");
  m.def("pv_decode(Tensor p, Tensor keys, Tensor(a!) out) -> ()");
  m.def("gate6(Tensor x, Tensor weight, Tensor(a!) out) -> ()");
  m.def("group6(Tensor ids, Tensor map, Tensor(a!) perm, Tensor(b!) groups, "
        "Tensor(c!) offsets) -> ()");
  m.def("group_prefill(Tensor ids, Tensor map, Tensor(a!) perm, Tensor(b!) "
        "groups, Tensor(c!) offsets) -> ()");
  m.def("fwd_qk(Tensor q, Tensor rows, Tensor win, Tensor hot, Tensor packed, "
        "Tensor(a!) out) -> ()");
  m.def("fwd_pv(Tensor p, Tensor rows, Tensor win, Tensor hot, Tensor packed, "
        "Tensor(a!) out) -> ()");
  m.def("fwd_qk_banks(Tensor q, Tensor rows, Tensor win, Tensor hot, Tensor "
        "packed, Tensor(a!) out) -> ()");
  m.def("fwd_pv_banks(Tensor p, Tensor rows, Tensor win, Tensor hot, Tensor "
        "packed, Tensor(a!) out) -> ()");
  m.def("fwd_qk_pass(Tensor q, Tensor rows, Tensor win, Tensor hot, Tensor "
        "packed, "
        "Tensor(a!) out, bool warp_pass) -> ()");
  m.def("fwd_pv_pass(Tensor p, Tensor rows, Tensor win, Tensor hot, Tensor "
        "packed, "
        "Tensor(a!) out, bool warp_pass) -> ()");
}
TORCH_LIBRARY_IMPL(v41astra, CUDA, m) {
  m.impl("score6", &score6);
  m.impl("score_prefill", &score_prefill<false>);
  m.impl("score_pairs", &score_prefill<true>);
  m.impl("index_prefill", &index_prefill<false>);
  m.impl("index_sparse", &index_prefill<true>);
  m.impl("index_warp", &index_prefill<true, true>);
  m.impl("hc6_parts", &hc6_parts);
  m.impl("hc6_finish", &hc6_finish);
  m.impl("hc_project", &hc_project);
  m.impl("hc_mix", &hc_mix);
  m.impl("index_select", &index_select<false>);
  m.impl("index_select_wide", &index_select<true>);
  m.impl("gather_hot", &gather);
  m.impl("setup_indices", &prepare);
  m.impl("qk6", &qk6);
  m.impl("pv_decode", &pv_decode);
  m.impl("gate6", &gate6);
  m.impl("group6", &plan<true>);
  m.impl("group_prefill", &plan<false>);
  m.impl("fwd_qk", &attention<false>);
  m.impl("fwd_pv", &attention<true>);
  m.impl("fwd_qk_banks", &attention_banks<false>);
  m.impl("fwd_pv_banks", &attention_banks<true>);
  m.impl("fwd_qk_pass", &attention_pass<false>);
  m.impl("fwd_pv_pass", &attention_pass<true>);
}
