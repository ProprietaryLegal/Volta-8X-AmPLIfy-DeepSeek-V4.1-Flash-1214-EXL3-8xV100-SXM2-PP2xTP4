// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
// the deployed decode index scorer
// (VLLM_V41_INDEX_TILED, v41idx::index_scores_tiled) for several requests in
// ONE launch, each request's scores bit-identical to its own call.
//
// index_scores_tiled runs a persistent grid (<= 2 CTAs per SM) over one
// request's live 64-key blocks; per block it stages the request's q/w (FP32
// rows), decodes the block's keys into shared fp16 and runs tile<H>: per
// (token, key) one fmaf chain over d = 0..127 and the reference epilogue.
// Nothing in that arithmetic depends on which CTA takes a block or on the
// grid. The varlen kernel keeps stage_q / stage_keys / tile verbatim (the
// deployed v41idx.cu is included in host-test mode, which compiles exactly
// those __host__ __device__ bodies) and runs one persistent grid over the
// concatenation of every request's live blocks; a CTA restages q/w when its
// next block belongs to another request (at most requests - 1 times).

#define V41IDX_HOST_TEST
#include "../v41idx/v41idx.cu"
#undef V41IDX_HOST_TEST

namespace v41k_idxv {

constexpr int kMaxReq = 8;

struct Req {
  const __half* q;
  const __half* w;
  const uint8_t* keys;
  const int64_t* positions;
  __half* out;
  int64_t n_out;
  int tokens;
};

struct Reqs {
  Req r[kMaxReq];
  int n;
};

template <int H>
__global__ void __launch_bounds__(v41idx::MAX_THREADS)
    index_scores_varlen(Reqs reqs, int ratio) {
  extern __shared__ __align__(16) unsigned char smem[];
  // Live blocks per request (the same end as index_scores_tiled computes).
  int64_t first[kMaxReq + 1];
  int64_t ends[kMaxReq];
  first[0] = 0;
#pragma unroll
  for (int i = 0; i < kMaxReq; ++i) {
    if (i < reqs.n) {
      const Req& q = reqs.r[i];
      ends[i] = (q.positions[q.tokens - 1] + 1) / ratio;
      first[i + 1] = first[i] + (ends[i] + v41idx::KB - 1) / v41idx::KB;
    } else {
      ends[i] = 0;
      first[i + 1] = first[i];
    }
  }
  const int64_t total = first[reqs.n];
  const int tid = threadIdx.x, nt = blockDim.x;
  const int t = tid / v41idx::KL, kl = tid % v41idx::KL;
  int cur = -1;
  v41idx::Smem s{};
  for (int64_t item = blockIdx.x; item < total; item += gridDim.x) {
    int ri = 0;
#pragma unroll
    for (int i = 1; i < kMaxReq; ++i)
      if (i < reqs.n && item >= first[i]) ri = i;
    const Req& q = reqs.r[ri];
    if (ri != cur) {
      __syncthreads();  // the previous request's q/w rows are no longer read
      s = v41idx::carve(smem, q.tokens * H);
      v41idx::stage_q(tid, nt, q.q, q.w, q.tokens * H, s.qs, s.ws);
      cur = ri;
    }
    const int64_t n0 = (item - first[ri]) * v41idx::KB;
    v41idx::stage_keys(tid, nt, q.keys, n0, ends[ri], s.ks);
    __syncthreads();
    if (t < q.tokens)
      v41idx::tile<H>(t, kl, s.qs, s.ks, s.ws, n0, ends[ri], q.out, q.n_out);
    __syncthreads();
  }
}

}  // namespace v41k_idxv
