// SPDX-License-Identifier: Apache-2.0
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>
#include <torch/library.h>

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
// Rows of one [rows, width] view inside a wider buffer. Alignment is 16 bytes a row.
void view(const Tensor& t, int64_t rows, int64_t width, const Tensor& like,
          const char* name) {
  TORCH_CHECK(t.dim() == 2 && t.size(0) == rows && t.size(1) == width && t.stride(1) == 1 &&
                  t.scalar_type() == at::kHalf && t.is_cuda() &&
                  t.device() == like.device() && t.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              "v41dk23: ", name, " must be an aligned FP16 view [", rows, ", ", width, "]");
}

// Checks one to three weights that share a launch and lays their tiles end to end.
dk::DenseArgs dense_args(const std::vector<Tensor>& out, const std::vector<Tensor>& x,
                         const std::vector<Tensor>& code, const std::vector<Tensor>& scale,
                         int& tiles) {
  const size_t n = code.size();
  TORCH_CHECK(n >= 1 && n <= size_t(dk::kSegs) && out.size() == n && x.size() == n &&
                  scale.size() == n,
              "v41dk23 dense8: one to three weights with one output, input and scale each");
  const Tensor& like = code[0];
  const int64_t rows = x[0].size(0), k = x[0].size(1);
  TORCH_CHECK(rows >= 1 && rows <= dk::kMaxRows, "v41dk23 dense8: 1 to 6 rows, got ", rows);
  dk::DenseArgs a{};
  a.nseg = int(n);
  a.rows = int(rows);
  tiles = 0;
  for (size_t i = 0; i < n; ++i) {
    const int64_t t = code[i].size(0);
    need(code[i], {t, k / 16, 32, 16}, at::kByte, like, "code");
    TORCH_CHECK(scale[i].sizes() == IntArrayRef({t, k / 32}) &&
                    scale[i].scalar_type() == at::kByte && scale[i].is_contiguous() &&
                    scale[i].device() == like.device(),
                "v41dk23 dense8: scale must be uint8 [tiles, K / 32]");
    view(x[i], rows, k, like, "x");
    view(out[i], rows, t * 32, like, "out");
    a.s[i] = {static_cast<const uint4*>(code[i].data_ptr()),
              static_cast<const uint8_t*>(scale[i].data_ptr()),
              static_cast<const half*>(x[i].data_ptr()),
              static_cast<half*>(out[i].data_ptr()),
              int(x[i].stride(0)),
              int(out[i].stride(0)),
              tiles};
    tiles += int(t);
  }
  return a;
}

void dense8(const std::vector<Tensor>& out, const std::vector<Tensor>& x,
            const std::vector<Tensor>& code, const std::vector<Tensor>& scale) {
  TORCH_CHECK(!code.empty(), "v41dk23 dense8: no weight");
  c10::cuda::CUDAGuard guard(code[0].device());
  int tiles = 0;
  const dk::DenseArgs a = dense_args(out, x, code, scale, tiles);
  const int64_t k = x[0].size(1);
  TORCH_CHECK(dk::dense8(a, int(k), tiles, stream()), "v41dk23 dense8: no kernel for K = ", k);
  launched("dense8");
}

void prepare(const Tensor& q, const Tensor& kv, const Tensor& qnorm, const Tensor& knorm,
             const Tensor& positions, const Tensor& table, const Tensor& qout,
             const Tensor& kout, const Tensor& cs) {
  c10::cuda::CUDAGuard guard(q.device());
  const int64_t n = q.size(0);
  TORCH_CHECK(n >= 1 && n <= dk::kMaxRows, "v41dk23 prepare: 1 to 6 rows");
  need(q, {n, 1280}, at::kHalf, q, "q");
  need(qout, {n, 1280}, at::kHalf, q, "qout");
  need(kv, {n, 512}, at::kHalf, q, "kv");
  need(kout, {n, 512}, at::kHalf, q, "kout");
  need(qnorm, {1280}, at::kFloat, q, "qnorm");
  need(knorm, {512}, at::kFloat, q, "knorm");
  need(table, {table.size(0), 64}, at::kFloat, q, "table");
  need(cs, {n, 64}, at::kFloat, q, "cs");
  TORCH_CHECK(positions.sizes() == IntArrayRef({n}) && positions.scalar_type() == at::kLong &&
                  positions.is_contiguous() && positions.device() == q.device(),
              "v41dk23 prepare: positions must be int64 [rows]");
  dk::draft_prepare({static_cast<const half*>(q.data_ptr()),
                     static_cast<const half*>(kv.data_ptr()), qnorm.data_ptr<float>(),
                     knorm.data_ptr<float>(), positions.data_ptr<int64_t>(),
                     table.data_ptr<float>(), static_cast<half*>(qout.data_ptr()),
                     static_cast<half*>(kout.data_ptr()), cs.data_ptr<float>(), int(n),
                     table.size(0) - 1},
                    stream());
  launched("prepare");
}

void attend(const Tensor& q, const Tensor& kv, const Tensor& cs, const Tensor& positions,
            const Tensor& valid, const Tensor& cache, const Tensor& table, const Tensor& sink,
            int64_t block, const Tensor& out) {
  c10::cuda::CUDAGuard guard(q.device());
  const int64_t n = q.size(0);
  TORCH_CHECK(n >= 1 && n <= 5, "v41dk23 attend: 1 to 5 rows");
  need(q, {n, dk::kHeads * dk::kDim}, at::kHalf, q, "q");
  need(out, {n, dk::kHeads * dk::kDim}, at::kHalf, q, "out");
  need(kv, {n, dk::kDim}, at::kHalf, q, "kv");
  need(cs, {n, 64}, at::kFloat, q, "cs");
  need(sink, {dk::kHeads}, at::kFloat, q, "sink");
  TORCH_CHECK(positions.sizes() == IntArrayRef({n}) && positions.scalar_type() == at::kLong &&
                  valid.sizes() == IntArrayRef({n}) && valid.scalar_type() == at::kBool &&
                  positions.is_contiguous() && valid.is_contiguous(),
              "v41dk23 attend: int64 positions and bool valid of [rows]");
  TORCH_CHECK(cache.scalar_type() == at::kHalf && cache.dim() >= 2 && cache.stride(0) % 8 == 0 &&
                  cache.stride(0) >= block * dk::kDim && block >= 1 &&
                  reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16 == 0,
              "v41dk23 attend: paged FP16 cache with [block, 512] pages");
  TORCH_CHECK(table.scalar_type() == at::kInt && table.is_contiguous(),
              "v41dk23 attend: int32 block table");
  dk::draft_attend({static_cast<const half*>(q.data_ptr()), static_cast<const half*>(kv.data_ptr()),
                    static_cast<const half*>(cache.data_ptr()), cs.data_ptr<float>(),
                    sink.data_ptr<float>(), positions.data_ptr<int64_t>(), table.data_ptr<int>(),
                    valid.data_ptr<bool>(), static_cast<half*>(out.data_ptr()), int(n), int(block),
                    cache.stride(0)},
                   stream());
  launched("attend");
}

// Router with routes and groups, and the shared expert's gate and up beside it.
// perm, groups [3 rows], off [3 rows + 1], probs [rows, 3] in route order, count [1] zero.
void open(const Tensor& x, const Tensor& gate, const Tensor& bias,
          const std::vector<Tensor>& shared, const std::vector<Tensor>& code,
          const std::vector<Tensor>& scale, const Tensor& logits, const Tensor& probs,
          const Tensor& perm, const Tensor& groups, const Tensor& off, const Tensor& count) {
  c10::cuda::CUDAGuard guard(x.device());
  const int64_t n = x.size(0), r = n * dk::kTop;
  TORCH_CHECK(n >= 1 && r <= dk::kMaxRoutes, "v41dk23 open: 1 to 5 rows");
  need(x, {n, dk::kHidden}, at::kHalf, x, "x");
  need(gate, {dk::kExperts, dk::kHidden}, at::kFloat, x, "gate");
  need(bias, {dk::kExperts}, at::kFloat, x, "bias");
  need(logits, {n, dk::kExperts}, at::kFloat, x, "logits");
  need(probs, {n, dk::kTop}, at::kFloat, x, "probs");
  need(perm, {r}, at::kInt, x, "perm");
  need(groups, {r}, at::kInt, x, "groups");
  need(off, {r + 1}, at::kInt, x, "off");
  need(count, {1}, at::kInt, x, "count");
  int tiles = 0;
  const std::vector<Tensor> xs(code.size(), x);
  const dk::DenseArgs d = dense_args(shared, xs, code, scale, tiles);
  dk::draft_open(d, tiles,
                 {static_cast<const half*>(x.data_ptr()), gate.data_ptr<float>(),
                  bias.data_ptr<float>(), logits.data_ptr<float>(), probs.data_ptr<float>(),
                  perm.data_ptr<int>(), groups.data_ptr<int>(), off.data_ptr<int>(),
                  count.data_ptr<int>(), int(n)},
                 stream());
  launched("open");
}

void expert(bool down, const Tensor& x, const Tensor& code, const Tensor& scale,
            const Tensor& global, const Tensor& perm, const Tensor& groups, const Tensor& off,
            const Tensor& out) {
  c10::cuda::CUDAGuard guard(x.device());
  const int64_t r = perm.size(0), k = down ? dk::kInner : dk::kHidden,
                n = down ? dk::kHidden : 2 * dk::kInner;
  TORCH_CHECK(r >= dk::kTop && r <= dk::kMaxRoutes && r % dk::kTop == 0, "v41dk23 expert: routes");
  need(x, {down ? r : r / dk::kTop, k}, at::kHalf, x, "x");
  need(out, {r, n}, at::kHalf, x, "out");
  need(code, {dk::kExperts * n * k / 2}, at::kByte, x, "code");
  need(scale, {dk::kExperts * n * k / 32}, at::kByte, x, "scale");
  need(global, {dk::kExperts}, at::kFloat, x, "global");
  need(groups, {r}, at::kInt, x, "groups");
  need(off, {r + 1}, at::kInt, x, "off");
  const dk::ExpertArgs a{static_cast<const uint2*>(code.data_ptr()),
                         static_cast<const uint8_t*>(scale.data_ptr()), global.data_ptr<float>(),
                         static_cast<const half*>(x.data_ptr()), static_cast<half*>(out.data_ptr()),
                         perm.data_ptr<int>(), groups.data_ptr<int>(), off.data_ptr<int>()};
  if (down)
    dk::draft_down(a, int(r), stream());
  else
    dk::draft_up(a, int(r), stream());
  launched("expert");
}

// The first p.numel() rows are weighted by p, the rest (the shared expert's) by one.
void swiglu(const Tensor& gate_up, const Tensor& p, const Tensor& out) {
  c10::cuda::CUDAGuard guard(gate_up.device());
  const int64_t n = gate_up.size(0);
  need(gate_up, {n, 2 * dk::kInner}, at::kHalf, gate_up, "gate_up");
  need(out, {n, dk::kInner}, at::kHalf, gate_up, "out");
  need(p, p.sizes(), at::kFloat, gate_up, "p");
  TORCH_CHECK(p.numel() <= n, "v41dk23 swiglu: more weights than rows");
  dk::draft_swiglu(static_cast<const half*>(gate_up.data_ptr()), p.data_ptr<float>(),
                   static_cast<half*>(out.data_ptr()), int(n), int(p.numel()), stream());
  launched("swiglu");
}

void mailbox_reset(int64_t own, int64_t bytes) {
  TORCH_CHECK(own && own % 16 == 0 && size_t(bytes) == dk::kMailboxBytes,
              "v41dk23 mailbox: 16-byte aligned, ", dk::kMailboxBytes, " bytes");
  const cudaError_t rc = dk::mailbox_reset(reinterpret_cast<void*>(own));
  TORCH_CHECK(rc == cudaSuccess, "v41dk23 mailbox: ", cudaGetErrorString(rc));
}

// kind 0: x is the embedding. 1: x is wo_b's output. 2: x holds 3 routed rows a draft row
// and shared the shared expert's. fn, scale and base null: the drafter's last step, which
// leaves the collapsed row in `collapsed` and its normalized form in `out`.
void transition(int64_t kind, IntArrayRef boxes, int64_t rank, const Tensor& x,
                const std::optional<Tensor>& shared, const Tensor& residual,
                const Tensor& post, const Tensor& comb, const Tensor& pre,
                const std::optional<Tensor>& fn, const std::optional<Tensor>& scale,
                const std::optional<Tensor>& base, const Tensor& norm, const Tensor& collapsed,
                const Tensor& sums, const Tensor& out, const std::optional<Tensor>& pre_next,
                const std::optional<Tensor>& post_next, const std::optional<Tensor>& comb_next) {
  c10::cuda::CUDAGuard guard(x.device());
  const int64_t n = residual.size(0), h = dk::kHidden;
  const bool last = !fn;
  TORCH_CHECK(kind >= 0 && kind <= 2 && n >= 1 && n <= 5 && (!last || kind == dk::kExpertSum) &&
                  bool(shared) == (kind == dk::kExpertSum) && last == !scale && last == !base &&
                  last == !pre_next && last == !post_next && last == !comb_next,
              "v41dk23 transition: arguments do not fit kind ", kind);
  need(x, {kind == dk::kExpertSum ? 3 * n : n, h}, at::kHalf, x, "x");
  if (shared) need(*shared, {n, h}, at::kHalf, x, "shared");
  need(residual, {n, 4, h}, at::kFloat, x, "residual");
  need(post, {n, 4}, at::kFloat, x, "post");
  need(comb, {n, 4, 4}, at::kFloat, x, "comb");
  need(pre, {n, 4}, at::kFloat, x, "pre");
  need(norm, {h}, at::kFloat, x, "norm");
  need(collapsed, {n, h}, at::kFloat, x, "collapsed");
  need(sums, {n, 26, 80}, at::kFloat, x, "sums");
  need(out, {n, h}, at::kHalf, x, "out");
  dk::StepArgs s{};
  if (kind != dk::kStart) {
    TORCH_CHECK(boxes.size() == 4 && rank >= 0 && rank < 4, "v41dk23 transition: four mailboxes");
    for (int i = 0; i < 4; ++i) {
      TORCH_CHECK(boxes[i] && boxes[i] % 16 == 0, "v41dk23 transition: mailbox ", i);
      s.box[i] = reinterpret_cast<dk::Mailbox*>(boxes[i]);
    }
  }
  s.rank = int(rank);
  s.rows = int(n);
  s.x = static_cast<const half*>(x.data_ptr());
  s.shared = shared ? static_cast<const half*>(shared->data_ptr()) : nullptr;
  s.residual = residual.data_ptr<float>();
  s.post = post.data_ptr<float>();
  s.comb = comb.data_ptr<float>();
  s.pre = pre.data_ptr<float>();
  s.collapsed = collapsed.data_ptr<float>();
  s.sums = sums.data_ptr<float>();
  dk::FinishArgs f{};
  f.collapsed = s.collapsed;
  f.sums = s.sums;
  f.norm = norm.data_ptr<float>();
  f.out = static_cast<half*>(out.data_ptr());
  if (!last) {
    need(*fn, {24, 4 * h}, at::kFloat, x, "fn");
    TORCH_CHECK(scale->sizes() == IntArrayRef({3}) && scale->scalar_type() == at::kFloat &&
                    base->sizes() == IntArrayRef({24}) && base->scalar_type() == at::kFloat &&
                    scale->is_contiguous() && base->is_contiguous() && scale->is_cuda() &&
                    base->is_cuda(),
                "v41dk23 transition: FP32 scale [3] and base [24]");
    need(*pre_next, {n, 4}, at::kFloat, x, "pre_next");
    need(*post_next, {n, 4}, at::kFloat, x, "post_next");
    need(*comb_next, {n, 4, 4}, at::kFloat, x, "comb_next");
    s.fn = fn->data_ptr<float>();
    f.scale = scale->data_ptr<float>();
    f.base = base->data_ptr<float>();
    f.pre = pre_next->data_ptr<float>();
    f.post = post_next->data_ptr<float>();
    f.comb = comb_next->data_ptr<float>();
  }
  dk::draft_transition(s, f, int(kind), last, stream());
  launched("transition");
}

void pick_reset(int64_t own, int64_t bytes) {
  TORCH_CHECK(own && own % 16 == 0 && size_t(bytes) == dk::kPickBoxBytes,
              "v41dk23 pick box: 16-byte aligned, ", dk::kPickBoxBytes, " bytes");
  const cudaError_t rc = dk::pick_reset(reinterpret_cast<void*>(own));
  TORCH_CHECK(rc == cudaSuccess, "v41dk23 pick box: ", cudaGetErrorString(rc));
}

// tokens [1, >= rows] and kept [1] receive what greedy_verify writes for one request.
void accept(IntArrayRef boxes, int64_t rank, const Tensor& logits, int64_t start,
            const Tensor& temperature, const Tensor& key, const Tensor& positions,
            const Tensor& drafts, const Tensor& scratch, const Tensor& arrived,
            const Tensor& tokens, const Tensor& kept, int64_t dead) {
  c10::cuda::CUDAGuard guard(logits.device());
  const int64_t n = logits.size(0), v = logits.size(1), chunks = (v + 2047) / 2048;
  TORCH_CHECK(logits.dim() == 2 && n >= 1 && n <= dk::kPickRows && v >= 2 && start >= 0 &&
                  v % 2 == 0 && logits.stride(0) % 2 == 0 &&  // read two at a time
                  start + v < (int64_t(1) << 24),
              "v41dk23 accept: 1 to ", dk::kPickRows, " rows of an even vocabulary shard");
  view(logits, n, v, logits, "logits");
  auto flat = [&](const Tensor& t, int64_t size, at::ScalarType type, const char* name) {
    TORCH_CHECK(t.numel() == size && t.scalar_type() == type && t.is_contiguous() &&
                    t.is_cuda() && t.device() == logits.device(),
                "v41dk23 accept: ", name, " must hold ", size, " ", type);
  };
  flat(temperature, 1, at::kFloat, "temperature");
  flat(key, 1, at::kLong, "key");
  flat(positions, n, at::kLong, "positions");
  flat(drafts, n, at::kInt, "drafts");
  flat(scratch, dk::kPickRows * chunks * 2, at::kInt, "scratch");
  flat(arrived, 1, at::kInt, "arrived");
  flat(kept, 1, at::kInt, "kept");
  TORCH_CHECK(tokens.dim() == 2 && tokens.size(0) == 1, "v41dk23 accept: one request");
  TORCH_CHECK(tokens.size(1) >= n, "v41dk23 accept: tokens is too short");
  flat(tokens, tokens.numel(), at::kLong, "tokens");
  TORCH_CHECK(boxes.size() == 4 && rank >= 0 && rank < 4, "v41dk23 accept: four pick boxes");
  dk::AcceptArgs a{};
  for (int i = 0; i < 4; ++i) {
    TORCH_CHECK(boxes[i] && boxes[i] % 16 == 0, "v41dk23 accept: pick box ", i);
    a.box[i] = reinterpret_cast<dk::PickBox*>(boxes[i]);
  }
  a.rank = int(rank), a.rows = int(n), a.start = int(start), a.count = int(v);
  a.stride = int(logits.stride(0));
  a.logits = static_cast<const half*>(logits.data_ptr());
  a.temperature = temperature.data_ptr<float>();
  a.key = key.data_ptr<int64_t>();
  a.positions = positions.data_ptr<int64_t>();
  a.drafts = drafts.data_ptr<int>();
  a.scratch = reinterpret_cast<int2*>(scratch.data_ptr<int>());
  a.arrived = arrived.data_ptr<int>();
  a.tokens = tokens.data_ptr<int64_t>();
  a.width = int(tokens.size(1));
  a.kept = kept.data_ptr<int>();
  a.dead = int(dead);
  dk::accept(a, stream());
  launched("accept");
}

// trust [n] receives the confidence head's part on x, trust_w [5120]; both or neither.
void head_input(const Tensor& x, const Tensor& w, const Tensor& y, const c10::optional<Tensor>& trust_w,
                const c10::optional<Tensor>& trust) {
  c10::cuda::CUDAGuard guard(x.device());
  const int64_t n = x.size(0);
  TORCH_CHECK(x.dim() == 2 && n >= 1 && x.size(1) == dk::kHidden && w.numel() == dk::kHidden &&
                  y.sizes() == x.sizes() && x.scalar_type() == at::kFloat &&
                  w.scalar_type() == at::kFloat && y.scalar_type() == at::kHalf,
              "v41dk23 head_input: [n, 5120] FP32, [5120] FP32, [n, 5120] FP16");
  for (const Tensor* t : {&x, &w, &y})
    TORCH_CHECK(t->is_contiguous() && t->is_cuda() && t->device() == x.device(), "v41dk23 head_input: layout");
  TORCH_CHECK(trust_w.has_value() == trust.has_value(), "v41dk23 head_input: trust_w and trust");
  if (trust)
    for (const auto& [t, size] : {std::pair<const Tensor&, int64_t>{*trust_w, dk::kHidden}, {*trust, n}})
      TORCH_CHECK(t.numel() == size && t.scalar_type() == at::kFloat && t.is_contiguous() && t.is_cuda() &&
                      t.device() == x.device(), "v41dk23 head_input: trust, ", size, " FP32");
  dk::head_input(x.data_ptr<float>(), w.data_ptr<float>(), static_cast<half*>(y.data_ptr()),
                 trust ? trust_w->data_ptr<float>() : nullptr, trust ? trust->data_ptr<float>() : nullptr,
                 int(n), stream());
  launched("head_input");
}

void tokens(IntArrayRef boxes, int64_t rank, const Tensor& logits, int64_t start, const Tensor& code,
            const Tensor& row, const Tensor& weight, const Tensor& embed, const Tensor& table,
            const Tensor& error, const Tensor& anchor, const Tensor& temperature,
            double temperature_scale, const Tensor& key, const Tensor& positions,
            const Tensor& floor, const Tensor& best, const Tensor& state, const Tensor& tokens,
            const c10::optional<Tensor>& trust, const c10::optional<Tensor>& trust_embed,
            const c10::optional<Tensor>& row_cost, int64_t dead) {
  c10::cuda::CUDAGuard guard(logits.device());
  const int64_t v = logits.size(1), vocab = embed.size(0);
  TORCH_CHECK(logits.dim() == 2 && logits.size(0) == dk::kDraftRows && v >= 1 && start >= 0 &&
                  start + v <= vocab && vocab < (int64_t(1) << 24),
              "v41dk23 tokens: five rows of a vocabulary shard");
  view(logits, dk::kDraftRows, v, logits, "logits");
  auto flat = [&](const Tensor& t, int64_t size, at::ScalarType type, const char* name) {
    TORCH_CHECK(t.numel() == size && t.scalar_type() == type && t.is_contiguous() &&
                    t.is_cuda() && t.device() == logits.device(),
                "v41dk23 tokens: ", name, " must hold ", size, " ", type);
  };
  const int64_t blocks = (v + 255) / 256;
  flat(code, v * 32, at::kInt, "code");
  flat(row, v * 4, at::kFloat, "row");
  flat(weight, v * dk::kMarkovRank, at::kShort, "weight");
  flat(embed, vocab * dk::kMarkovRank, at::kHalf, "embed");
  flat(table, vocab * 4, at::kFloat, "table");
  flat(error, vocab, at::kFloat, "error");
  flat(anchor, 1, at::kLong, "anchor");
  flat(temperature, 1, at::kFloat, "temperature");
  flat(key, 1, at::kLong, "key");
  flat(positions, dk::kDraftRows, at::kLong, "positions");
  flat(floor, dk::kDraftRows, at::kInt, "floor");
  flat(best, blocks * 2, at::kInt, "best");
  flat(state, 3, at::kInt, "state");
  flat(tokens, dk::kDraftRows, at::kLong, "tokens");
  for (const Tensor* t : {&code, &row, &weight, &table})
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0, "v41dk23 tokens: alignment");
  TORCH_CHECK(temperature_scale > 0, "v41dk23 tokens: temperature scale");
  TORCH_CHECK(boxes.size() == 4 && rank >= 0 && rank < 4, "v41dk23 tokens: four pick boxes");
  dk::TokensArgs a{};
  for (int i = 0; i < 4; ++i) {
    TORCH_CHECK(boxes[i] && boxes[i] % 16 == 0, "v41dk23 tokens: pick box ", i);
    a.box[i] = reinterpret_cast<dk::PickBox*>(boxes[i]);
  }
  a.rank = int(rank), a.start = int(start), a.count = int(v), a.vocab = int(vocab);
  a.stride = int(logits.stride(0));
  a.logits = static_cast<const half*>(logits.data_ptr());
  a.code = reinterpret_cast<const uint4*>(code.data_ptr<int>());
  a.row = reinterpret_cast<const float4*>(row.data_ptr<float>());
  a.weight = reinterpret_cast<const uint16_t*>(weight.data_ptr<int16_t>());
  a.embed = static_cast<const half*>(embed.data_ptr());
  a.token = reinterpret_cast<const float4*>(table.data_ptr<float>());
  a.token_error = error.data_ptr<float>();
  a.anchor = anchor.data_ptr<int64_t>();
  a.temperature = temperature.data_ptr<float>();
  a.temperature_scale = float(temperature_scale);
  a.key = key.data_ptr<int64_t>();
  a.positions = positions.data_ptr<int64_t>();
  a.floor = floor.data_ptr<int>();
  a.best = reinterpret_cast<int2*>(best.data_ptr<int>());
  a.flag = state.data_ptr<int>();
  a.arrived = a.flag + 2;
  a.tokens = tokens.data_ptr<int64_t>();
  TORCH_CHECK(trust.has_value() == trust_embed.has_value() && trust.has_value() == row_cost.has_value(),
              "v41dk23 tokens: live rows need trust, trust_embed and row_cost");
  if (trust) {
    flat(*trust, 2 * dk::kDraftRows, at::kFloat, "trust");
    flat(*trust_embed, dk::kMarkovRank, at::kFloat, "trust_embed");
    flat(*row_cost, 1, at::kFloat, "row_cost");
    TORCH_CHECK(dead > 0 && dead < vocab && vocab <= (1 << 20), "v41dk23 tokens: the dead id");
    a.trust = trust->data_ptr<float>(), a.trust_embed = trust_embed->data_ptr<float>();
    a.row_cost = row_cost->data_ptr<float>(), a.dead = int(dead);
  }
  dk::draft_tokens(a, stream());
  launched("tokens");
}
}  // namespace

TORCH_LIBRARY(v41dk23, m) {
  m.def("head_input(Tensor x, Tensor w, Tensor y, Tensor? trust_w=None, Tensor? trust=None) -> ()", &head_input);
  m.def("tokens(int[] boxes, int rank, Tensor logits, int start, Tensor code, Tensor row, "
        "Tensor weight, Tensor embed, Tensor table, Tensor error, Tensor anchor, "
        "Tensor temperature, float temperature_scale, Tensor key, Tensor positions, "
        "Tensor floor, Tensor best, Tensor state, Tensor tokens, Tensor? trust=None, "
        "Tensor? trust_embed=None, Tensor? row_cost=None, int dead=0) -> ()", &tokens);
  m.def("pick_reset(int own, int bytes) -> ()", &pick_reset);
  m.def("accept(int[] boxes, int rank, Tensor logits, int start, Tensor temperature, Tensor key, "
        "Tensor positions, Tensor drafts, Tensor scratch, Tensor arrived, Tensor tokens, "
        "Tensor kept, int dead=-1) -> ()", &accept);
  m.def("mailbox_reset(int own, int bytes) -> ()", &mailbox_reset);
  m.def("transition(int kind, int[] boxes, int rank, Tensor x, Tensor? shared, Tensor residual, "
        "Tensor post, Tensor comb, Tensor pre, Tensor? fn, Tensor? scale, Tensor? base, "
        "Tensor norm, Tensor collapsed, Tensor sums, Tensor out, Tensor? pre_next, "
        "Tensor? post_next, Tensor? comb_next) -> ()", &transition);
  m.def("dense8(Tensor[] out, Tensor[] x, Tensor[] code, Tensor[] scale) -> ()", &dense8);
  m.def("prepare(Tensor q, Tensor kv, Tensor qnorm, Tensor knorm, Tensor positions, Tensor table, "
        "Tensor qout, Tensor kout, Tensor cs) -> ()", &prepare);
  m.def("attend(Tensor q, Tensor kv, Tensor cs, Tensor positions, Tensor valid, Tensor cache, "
        "Tensor table, Tensor sink, int block, Tensor out) -> ()", &attend);
  m.def("open(Tensor x, Tensor gate, Tensor bias, Tensor[] shared, Tensor[] code, "
        "Tensor[] scale, Tensor logits, Tensor probs, Tensor perm, Tensor groups, Tensor off, "
        "Tensor count) -> ()", &open);
  m.def("expert(bool down, Tensor x, Tensor code, Tensor scale, Tensor glob, Tensor perm, "
        "Tensor groups, Tensor off, Tensor out) -> ()", &expert);
  m.def("swiglu(Tensor gate_up, Tensor p, Tensor out) -> ()", &swiglu);
}
