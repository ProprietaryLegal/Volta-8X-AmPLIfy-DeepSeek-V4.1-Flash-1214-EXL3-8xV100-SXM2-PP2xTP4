// SPDX-License-Identifier: Apache-2.0
// Batched routed experts for decode, several requests
// in one launch set, batch-invariant (each request's output bytes equal the
// production M = 1..6 path run on that request alone).
//
// New ops beside the old ones (old kernels untouched): q8_plan_batch,
// gate_up_batch, down_rows_batch. Rows: 1..kBatchRows (24) in total, split
// into requests of 1..6 rows by `bounds` (cumulative row counts).
//
// Why the result is invariant. In the EXPERT_FAST path every route's numbers
// are computed by one fixed chain that depends only on that route's row and
// expert:
//   gate_up_fast: per member c the gate / up partial is the serial chain over
//   K steps i = 0..9 per lane, the xor 8,4,2,1 butterfly, the epilogue (half
//   rounding, clamp, silu, x up x prob, half, q8_warp_aligned) -> hq / hd of
//   that route. Which other routes share the CTA (the expert's other members)
//   changes nothing.
//   down_rows_fast: per (route, output row) the serial chain over K blocks
//   j = 0..8, the xor 1,2,4 butterfly, half rounding -> s_v[route][row].
// The only batch-dependent step is the per-token sum of its 6 route values:
// production adds them in the order of key = (q % classes) << 16 | q << 3 | c
// (q = first-occurrence index of the route's expert among ALL routes of the
// launch, c = its member index), class partials in ascending class order.
// Stacking requests changes q, so today's kernels are not invariant.
// Here the plan
// kernel computes q and c per REQUEST (exactly plan_warp's values for that
// request's routes alone) and the down kernel sums with those keys, while the
// weight reads are grouped over the whole batch: an expert chosen by rows of
// several requests is decoded once per item of at most 6 member routes.
//
// Batch plan (int32, kBatchPlanInts):
//   [0]                        n_items
//   [kBpExpert + w]            expert of item w
//   [kBpCount + w]             members of item w (1..6)
//   [kBpMember + 6 w + c]      member route c of item w (ascending route)
//   [kBpKey + route]           per-request reduction key of route, -1 dropped
// Items of one expert hold its routes in ascending route order, 6 per item.
//
// gate_up_batch is v41k_fast::gate_up_fast with the plan accessors replaced
// (GuUnit and the epilogue's member lookup); down_rows_batch is
// v41k_fast::down_rows_fast<Type, M> with the rank stride a runtime value,
// unit members read from the plan and the token keys from kBpKey. All
// arithmetic statements are copied unchanged (see v41k_fast.cuh,
// v41k_fast_gu.cuh).
#pragma once
#include "v41k_fast.cuh"
#include "v41k_fast_gu.cuh"

namespace v41k_batch {

constexpr int kBatchRows = 24, kTopK = 6;
constexpr int kBatchRoutes = kBatchRows * kTopK;  // 144
constexpr int kItemsMax = kBatchRoutes;           // every route its own item
constexpr int kBpExpert = 1, kBpCount = kBpExpert + kItemsMax,
              kBpMember = kBpCount + kItemsMax,
              kBpKey = kBpMember + kTopK * kItemsMax,
              kBatchPlanInts = kBpKey + kBatchRoutes;  // 1297

#if defined(__CUDACC__)

// One CTA of 256 threads (>= kBatchRoutes). bounds[0..requests] cumulative
// rows (bounds[0] = 0, bounds[requests] = rows), each request 1..6 rows.
__device__ void plan_batch_cta(int* __restrict__ plan,
                               const int* __restrict__ ids,
                               const int* __restrict__ bounds, int requests,
                               int routes, int classes) {
  __shared__ int s_ids[kBatchRoutes], s_chunks[kBatchRoutes],
      s_base[kBatchRoutes], s_first[kBatchRoutes];
  const int t = threadIdx.x;
  if (t < routes) s_ids[t] = ids[t];
  __syncthreads();
  int e = -1, q0 = t, cg = 0, total = 0, r0 = 0, c = 0, qf = t;
  if (t < routes) {
    e = s_ids[t];
    if (e >= 0) {
      // global: first occurrence, earlier members, all members
      for (int s = 0; s < routes; ++s) {
        if (s_ids[s] != e) continue;
        ++total;
        if (s < t) {
          ++cg;
          q0 = min(q0, s);
        }
      }
      // request of this route; plan_warp over that request's routes alone:
      // c = earlier routes of this expert, qf = its first route
      const int row = t / kTopK;
      int j = 0;
      while (j + 1 < requests && bounds[j + 1] <= row) ++j;
      r0 = bounds[j] * kTopK;
      for (int s = r0; s < t; ++s)
        if (s_ids[s] == e) {
          ++c;
          qf = min(qf, s);
        }
    }
  }
  // first route of its expert within its request (live routes only)
  if (t < kBatchRoutes) s_first[t] = (t < routes && e >= 0 && c == 0) ? 1 : 0;
  // items: first routes own ceil(total / 6) consecutive item slots
  if (t < kBatchRoutes)
    s_chunks[t] = (t < routes && e >= 0 && cg == 0) ? (total + 5) / 6 : 0;
  __syncthreads();
  if (t == 0) {
    int acc = 0;
    for (int s = 0; s < routes; ++s) {
      s_base[s] = acc;
      acc += s_chunks[s];
    }
    plan[0] = acc;
  }
  __syncthreads();
  if (t < routes) {
    int key = -1;
    if (e >= 0) {
      // q = own index of the request's first route of this expert among the
      // request's first routes (plan_warp's u)
      int q = 0;
      for (int s = r0; s < qf; ++s) q += s_first[s];
      key = (q % classes) << 16 | q << 3 | c;
      const int item = s_base[q0] + cg / 6, m = cg % 6;
      plan[kBpMember + 6 * item + m] = t;
      if (m == 0) {
        plan[kBpExpert + item] = e;
        plan[kBpCount + item] = min(6, total - (cg / 6) * 6);
      }
    }
    plan[kBpKey + t] = key;
  }
}

// q8_aligned rows 0..M-1 (grid y 1..M) plus the batch plan (grid y 0).
__global__ void __launch_bounds__(256)
    q8_plan_batch_kernel(int8_t* __restrict__ qs, float* __restrict__ ds,
                         const half* __restrict__ x, int K,
                         int* __restrict__ plan, const int* __restrict__ ids,
                         const int* __restrict__ bounds, int requests,
                         int routes, int classes) {
  if (blockIdx.y == 0) {
    if (blockIdx.x == 0)
      plan_batch_cta(plan, ids, bounds, requests, routes, classes);
    return;
  }
  v41k::q8_aligned_row(qs, ds, x, K, blockIdx.y - 1);
}

using v41k_fast::FastBook;
using v41k_fast::GuRaw;
using v41k_fast::fast_dot;
using v41k_fast::fill_book;

struct GuUnitB {
  int u, e, cnt, tok[6];  // tok[c] = (route / 6) * 160
};
__device__ __forceinline__ GuUnitB gu_unit_b(const int* __restrict__ plan,
                                             int unit) {
  GuUnitB g;
  g.u = unit / 18;
  g.e = __ldg(plan + kBpExpert + g.u);
  g.cnt = __ldg(plan + kBpCount + g.u);
#pragma unroll
  for (int c = 0; c < 6; ++c)
    g.tok[c] =
        c < g.cnt ? __ldg(plan + kBpMember + 6 * g.u + c) / 6 * 160 : 0;
  return g;
}

// v41k_fast::gate_up_fast<Type> over batch-plan items (see top).
template <int Type>
__global__ void __launch_bounds__(512, 1)
    gate_up_batch(int8_t* __restrict__ hq, float* __restrict__ hd,
                  const int8_t* __restrict__ xq, const float* __restrict__ xd,
                  const float* __restrict__ prob,
                  const uint8_t* __restrict__ gate,
                  const uint8_t* __restrict__ up, int row_stride,
                  const uint32_t* __restrict__ fbook,
                  const int* __restrict__ plan) {
  using FB = FastBook<Type>;
  using Raw = GuRaw<Type>;
  using Ptr = typename Raw::Ptr;
  constexpr int STEPS = 10, SLABS = 18;
  __shared__ __align__(16) uint32_t book[FB::kSmemWords];
  __shared__ float red[2][6][2][32];
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int units = SLABS * __ldg(plan);
  int unit = blockIdx.x;
  if (unit >= units) return;
  const int l = lane & 15, sub = l & 7;
  const int lrow = warp * 2 + lane / 16;
  const int boff = (l >> 3) * FB::kBlock;
  auto rows = [&](int un, int e) {
    return (int64_t(e) * 576 + (un % SLABS) * 32 + lrow) * row_stride + boff;
  };
  GuUnitB cur = gu_unit_b(plan, unit);
  Ptr pg(gate + rows(unit, cur.e), sub), pu(up + rows(unit, cur.e), sub);
  pg.pin();
  pu.pin();
  Raw ga, ua, gb, ub;  // steps 2k / 2k + 1
  if constexpr (Type == 29) ga.sub = ua.sub = gb.sub = ub.sub = sub;
  ga.load(pg, 0);
  ua.load(pu, 0);
  gb.load(pg, 1);
  ub.load(pu, 1);
  uint32_t lg = uint32_t(lane) * 4, ls = uint32_t(lane & 15) * 4;
  uint32_t sh = l < 8 ? 16 : 0;
#if defined(__CUDA_ARCH__)
  asm volatile("" : "+r"(lg), "+r"(ls), "+r"(sh));
#endif
  fill_book<Type>(book, fbook, t, 512);
  __syncthreads();
  int buf = 0;
  while (true) {
    const int nunit = unit + int(gridDim.x);
    const bool more = nunit < units;
    const GuUnitB nxt = more ? gu_unit_b(plan, nunit) : cur;
    float gs[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float us[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    auto step = [&](Raw& rg, Raw& ru, int i, int ahead) {
      uint32_t wg[8], wu[8];
      float dg, du;
      int mg0, mg1, mu0, mu1;
      rg.decode(book, lg, ls, sh, wg, dg, mg0, mg1);
      ru.decode(book, lg, ls, sh, wu, du, mu0, mu1);
      rg.load(pg, ahead);
      ru.load(pu, ahead);
      const int group = l + 16 * i;
      {
        int q[8];
        float d;
        v41k::load_q8(xq, xd, cur.tok[0] + group, q, d);
        gs[0] = fast_dot(wg, q, dg, d, mg0, mg1, gs[0]);
        us[0] = fast_dot(wu, q, du, d, mu0, mu1, us[0]);
      }
#pragma unroll
      for (int c = 1; c < 6; ++c) {
        if (c >= cur.cnt) break;  // block-uniform
        int q[8];
        float d;
        v41k::load_q8(xq, xd, cur.tok[c] + group, q, d);
        gs[c] = fast_dot(wg, q, dg, d, mg0, mg1, gs[c]);
        us[c] = fast_dot(wu, q, du, d, mu0, mu1, us[c]);
      }
    };
#pragma unroll 1
    for (int k = 0; k < STEPS / 2; ++k) {
      int ahead = 2 * k + 2;
      if (k == STEPS / 2 - 1) {
        ahead = 0;
        if (more) {
          pg = Ptr(gate + rows(nunit, nxt.e), sub);
          pu = Ptr(up + rows(nunit, nxt.e), sub);
          pg.pin();
          pu.pin();
        }
      }
      step(ga, ua, 2 * k, ahead);
      step(gb, ub, 2 * k + 1, ahead + 1);
    }
#pragma unroll
    for (int c = 0; c < 6; ++c) {
      if (c >= cur.cnt) break;
#pragma unroll
      for (int o = 8; o; o >>= 1) {
        gs[c] += __shfl_xor_sync(0xffffffffU, gs[c], o);
        us[c] += __shfl_xor_sync(0xffffffffU, us[c], o);
      }
      if (lane % 16 == 0) {
        red[buf][c][0][lrow] = gs[c];
        red[buf][c][1][lrow] = us[c];
      }
    }
    __syncthreads();
    if (warp < cur.cnt) {
      const int route = __ldg(plan + kBpMember + 6 * cur.u + warp);
      float g16 = __half2float(__float2half_rn(red[buf][warp][0][lane]));
      float u16 = __half2float(__float2half_rn(red[buf][warp][1][lane]));
      g16 = g16 > 10.f ? 10.f : g16;
      u16 = u16 > 10.f ? 10.f : (u16 < -10.f ? -10.f : u16);
      const float act = __fdiv_rn(g16, __fadd_rn(1.f, expf(-g16)));
      const float value = __half2float(
          __float2half_rn(__fmul_rn(__fmul_rn(act, u16), prob[route])));
      v41k::q8_warp_aligned(hq, hd, int64_t(route) * 18 + unit % SLABS,
                            value);
    }
    if (!more) break;
    unit = nunit;
    cur = nxt;
    buf ^= 1;
  }
}

using v41k_fast::DnRaw;
using v41k_fast::kDnRows;
using v41k_fast::kDnWarps;
using v41k_fast::load_act;

// v41k_fast::down_rows_fast<Type, M> over batch-plan items (see top).
template <int Type>
__global__ void __launch_bounds__(32 * kDnWarps, 1)
    down_rows_batch(half* __restrict__ out,
                    const uint8_t* __restrict__ gathered,
                    const uint8_t* __restrict__ down, int row_stride,
                    int rows_local, int row_base,
                    const uint32_t* __restrict__ fbook,
                    const int* __restrict__ plan, int tokens, int RS) {
  using FB = FastBook<Type>;
  constexpr int LG = 18, N = 5120, TOP_K = 6;
  const int ROUTES = tokens * TOP_K, QB = ROUTES * 576;
  __shared__ __align__(16) uint32_t book[FB::kSmemWords];
  __shared__ int s_next;
  __shared__ half s_v[kBatchRoutes][kDnRows];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int r4 = lane >> 3, sub = lane & 7;
  const int row0 = blockIdx.x * kDnRows;
  if (t == 40) s_next = kDnWarps;
  const int units = 4 * __ldg(plan);
  int u = warp;
  DnRaw<Type> raw;
  using Ptr = typename DnRaw<Type>::Ptr;
  if (u < units) {
    const Ptr p0(down + (int64_t(__ldg(plan + kBpExpert + (u >> 2))) *
                             rows_local +
                         row0 + (u & 3) * 4 + r4) *
                            row_stride,
                 sub);
    raw.set(p0);
#pragma unroll
    for (int j = 0; j < 9; ++j) raw.load(j, p0);
  }
  uint32_t lg = uint32_t(lane) * 4, ls = uint32_t(lane & 15) * 4;
#if defined(__CUDA_ARCH__)
  asm volatile("" : "+r"(lg), "+r"(ls));
#endif
  fill_book<Type>(book, fbook, t, 32 * kDnWarps);
  __syncthreads();
  const uint8_t* const gq = gathered + 32 * sub;
  const float* const gd = reinterpret_cast<const float*>(gathered + QB) + sub;
  while (u < units) {
    int nxt = 0;
    if (lane == 0) nxt = atomicAdd(&s_next, 1);
    nxt = __shfl_sync(0xffffffffU, nxt, 0);
    const bool more = nxt < units;
    Ptr np(down + (more ? (int64_t(__ldg(plan + kBpExpert + (nxt >> 2))) *
                               rows_local +
                           row0 + (nxt & 3) * 4 + r4) *
                              row_stride
                        : 0),
           sub);
    np.pin();
    const int q = u >> 2, slab = u & 3, cnt = __ldg(plan + kBpCount + q);
    int rt[6];
#pragma unroll
    for (int c = 0; c < 6; ++c)
      rt[c] = c < cnt ? __ldg(plan + kBpMember + 6 * q + c) : 0;
    const uint8_t* const pq0 = gq + rt[0] * (LG * 32);
    const float* const pd0 = gd + rt[0] * LG;
    float p[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 9; ++j) {
      uint32_t w[8];
      float d;
      int m0, m1;
      raw.decode(j, book, lg, ls, sub, w, d, m0, m1);
      if (more) raw.load(j, np);
      const int rank = v41k_fast::act_rank(j, sub);  // (sub + 8 j) / 18
      const int qo = 256 * j + rank * (RS - LG * 32);
      const int dof = 8 * j + rank * ((RS - LG * 4) / 4);
      {
        int qv[8];
        float xd;
        load_act(pq0 + qo, pd0 + dof, qv, xd);
        p[0] = fast_dot(w, qv, d, xd, m0, m1, p[0]);
      }
#pragma unroll
      for (int c = 1; c < 6; ++c) {
        if (c >= cnt) break;
        int qv[8];
        float xd;
        load_act(gq + rt[c] * (LG * 32) + qo, gd + rt[c] * LG + dof, qv, xd);
        p[c] = fast_dot(w, qv, d, xd, m0, m1, p[c]);
      }
    }
#pragma unroll
    for (int c = 0; c < 6; ++c) {
      if (c >= cnt) break;
      p[c] += __shfl_xor_sync(0xffffffffU, p[c], 1);
      p[c] += __shfl_xor_sync(0xffffffffU, p[c], 2);
      p[c] += __shfl_xor_sync(0xffffffffU, p[c], 4);
      if (sub == 0) s_v[rt[c]][slab * 4 + r4] = __float2half_rn(p[c]);
    }
    if (more) raw.set(np);
    u = nxt;
  }
  __syncthreads();
  for (int tt = t; tt < kDnRows * tokens; tt += 32 * kDnWarps) {
    const int k = tt / kDnRows, rl = tt % kDnRows;
    int key[TOP_K];
#pragma unroll
    for (int i = 0; i < TOP_K; ++i) key[i] = __ldg(plan + kBpKey + k * TOP_K + i);
    float total = 0.f, acc = 0.f;
    int last = -1, cls = -1;
#pragma unroll
    for (int n = 0; n < TOP_K; ++n) {
      int best = 0x7fffffff, bi = 0;
#pragma unroll
      for (int i = 0; i < TOP_K; ++i)
        if (key[i] > last && key[i] < best) {
          best = key[i];
          bi = i;
        }
      if (best != 0x7fffffff) {
        last = best;
        if ((best >> 16) != cls) {
          if (cls >= 0) total += acc;
          acc = 0.f;
          cls = best >> 16;
        }
        acc += __half2float(s_v[k * TOP_K + bi][rl]);
      }
    }
    if (cls >= 0) total += acc;
    out[k * N + row_base + row0 + rl] = __float2half_rn(total);
#pragma unroll
    for (int o = 0; o < 4; ++o)
      if (o * rows_local != row_base)
        out[k * N + o * rows_local + row0 + rl] = __float2half_rn(0.f);
  }
}

#endif  // __CUDACC__
}  // namespace v41k_batch
