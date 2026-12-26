// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// exl3_split.so: a round's EXL3 experts (1 to 6 rows) when each of them lies in four parts, one on each card (exl3_8r/split.py), so that no card
// waits for the one that holds most of the experts met. A card has 4 or 5 of an expert's 18 blocks of 128 hidden columns: that part of gate and up,
// from the whole input, and that stretch of down's inputs, to the whole output. The four-card sum adds the parts.
//
// The five launches of exl3_slim with its loop over the words. Not its bytes: the four cards' stretches of down are rounded to FP16 before they
// are added, where exl3_slim adds four stretches in FP32. Every card meets every route, so the planner takes up to 384 experts, not 96.
#include "exl3_slim.cu"

namespace {
constexpr int BLOCK = 128, MOST = 5, WIDE = MOST * BLOCK;  // the most hidden columns of an expert on one card
constexpr int SCALES = H + WIDE;                           // gate, up: H inputs, WIDE outputs; down: WIDE inputs, H outputs
constexpr int SLOTS = 6 * TOP, STEP = H / 64;              // a quarter of gate's and up's inputs, in groups of 16
static_assert(BLOCK == kTileCols && BLOCK / 16 % Unroll == 0);

// The rank's experts of a layer. held: how many; off, scales [3, held]; bits [2, held]: gate and up, then down.
struct Parts {
  const uint32_t* tr;
  const half* scales;
  const int64_t* off;
  const int *bits, *blocks, *local;
  int held;
};

// The scratch of `s` routes; exl3_slim's index part.
struct Room {
  int *route, *inverse, *expert;
  int4* tiles;
  half *xg, *xu;
  float *yg, *yu;
  half* mid;
  float* down;  // over xg and xu, which gate and up have read by then
};
constexpr int kRouteBytes = 4 * H + 2 * 16 * WIDE + 2 * WIDE;
static_assert(kRouteBytes <= kSlotBytes);
Room room(uint8_t* scratch, int s) {
  const Places p = places(scratch, s / TOP);
  Room r{p.route, p.inverse, p.expert, p.tiles, p.xg, p.xu};
  r.yg = reinterpret_cast<float*>(p.xg + 2 * s * H);
  r.yu = r.yg + 4 * s * WIDE;
  r.mid = reinterpret_cast<half*>(r.yu + 4 * s * WIDE);
  r.down = reinterpret_cast<float*>(p.xg);
  return r;
}

// Routes sorted by expert, those of one expert in their old order. A tile stands at the place of its first route; a row has an expert at most
// once, so an expert has one tile of eight rows, or one or two of four.
__device__ __forceinline__ void sort_routes(const int* ids, const int* local, int s, const Room& a) {
  __shared__ int all[SLOTS];
  const int me = threadIdx.x;
  if (me < s) {
    const int id = ids[me];
    if (static_cast<unsigned>(id) >= 384) asm volatile("trap;");
    all[me] = local[id];
    a.tiles[me] = make_int4(-1, 0, 0, 0);
    a.expert[me] = -1;
  }
  __syncthreads();
  if (me >= s) return;
  const int e = all[me];
  if (e < 0) {
    a.inverse[me] = -1;
    return;
  }
  int less = 0, before = 0, same = 0;
#pragma unroll 1
  for (int j = 0; j < s; ++j) {
    const int other = all[j];
    less += other >= 0 && other < e;
    same += other == e;
    before += other == e && j < me;
  }
  if (same > 8) asm volatile("trap;");
  a.inverse[me] = less + before;
  a.route[less + before] = me;
  a.expert[less + before] = e;
  if constexpr (MT == 8) {
    if (!before) a.tiles[less] = make_int4(e, less, same, 0);
  } else if (before % MT == 0) {
    a.tiles[less + before] = make_int4(e, less + before, min(same - before, MT), 0);
  }
}

// Block row 0 sorts the routes; the others turn one route's input for gate or up each.
__global__ void split_pre(const Parts p, const Room a, const half* __restrict__ x, const int* __restrict__ ids, int s) {
  if (blockIdx.y == 0) {
    if (blockIdx.x == 0) sort_routes(ids, p.local, s, a);
    return;
  }
  const int r = (blockIdx.y - 1) >> 1, up = (blockIdx.y - 1) & 1, o = glue_offset();
  const int e = p.local[ids[r]];
  if (e < 0) return;
  float v[4], g[4];
  load4h(x + r / TOP * H + o, v);
  load4h(p.scales + static_cast<int64_t>(up * p.held + e) * SCALES + o, g);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= g[i];
  fwht128(v);
  store_mma((up ? a.xu : a.xg) + r * H + o, v);
}

// gate, up: a block of 128 hidden columns from a quarter of the inputs. down: 128 output columns from the card's whole stretch of hidden ones.
__global__ void __launch_bounds__(kWarps * 32) split_product(const Parts p, const Room a, int s, int down) {
  const int up = down ? 0 : blockIdx.z & 1, z = blockIdx.y;
  const int4 tile = a.tiles[down ? blockIdx.z : blockIdx.z >> 1];
  const int e = tile.x, first = tile.y, rows = tile.z;
  if (e < 0) return;
  const int parts = p.blocks[e];
  if (!down && blockIdx.x >= parts) return;
  const int strip = blockIdx.x * kWarps + (threadIdx.x >> 5), span = down ? parts * (BLOCK / 16) : STEP;
  const int groups = strip * (down ? span : 4 * STEP) + z * STEP;
  const uint32_t* tr = p.tr + p.off[(down ? 2 : up) * p.held + e];
  // Unused rows reread a valid input and never store a result.
  const int r = first + min(rows - 1, MT == 4 ? input_row() : ((threadIdx.x >> 4) & 1) * 4 + (threadIdx.x & 3));
  const half* x = down ? a.mid + r * WIDE : (up ? a.xu : a.xg) + a.route[r] * H + z * STEP * 16;
  float d[8] = {};
  switch (p.bits[down * p.held + e]) {
    case 2: product<2>(tr + groups * 32, x, 0, 0, span, d); break;
    case 3: product<3>(tr + groups * 48, x, 0, 0, span, d); break;
    case 4: product<4>(tr + groups * 64, x, 0, 0, span, d); break;
    case 5: product<5>(tr + groups * 80, x, 0, 0, span, d); break;
    default: asm volatile("trap;"); return;
  }
  const int lane = threadIdx.x & 31, n = down ? H : WIDE;
  float* y = (down ? a.down : up ? a.yu : a.yg) + (z * s + first) * n + strip * 32 + ((lane >> 2) & 3) * 8 + (lane & 2);
#pragma unroll
  for (int i = 0; i < 8; i += KEPT) {
    const int row = (lane & 1) + (i & 2) + (lane >= 16 ? MT / 2 : 0);
    if (row < rows) *reinterpret_cast<float2*>(y + row * n + (i & 4)) = make_float2(d[i], d[i + 1]);
  }
}

__global__ void split_mid(const Parts p, const Room a, int s, float limit) {
  const int r = blockIdx.y, e = a.expert[r], o = glue_offset();
  if (e < 0 || o >= p.blocks[e] * BLOCK) return;
  float g[4] = {}, u[4] = {}, sg[4], su[4], sd[4];
#pragma unroll
  for (int z = 0; z < 4; ++z) {
    const float4 v = *reinterpret_cast<const float4*>(a.yg + (z * s + r) * WIDE + o);
    const float4 w = *reinterpret_cast<const float4*>(a.yu + (z * s + r) * WIDE + o);
    g[0] += v.x, g[1] += v.y, g[2] += v.z, g[3] += v.w;
    u[0] += w.x, u[1] += w.y, u[2] += w.z, u[3] += w.w;
  }
  fwht128(g);
  fwht128(u);
  load4h(p.scales + static_cast<int64_t>(e) * SCALES + H + o, sg);
  load4h(p.scales + static_cast<int64_t>(p.held + e) * SCALES + H + o, su);
  load4h(p.scales + static_cast<int64_t>(2 * p.held + e) * SCALES + o, sd);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float gate = fminf(g[i] * sg[i], limit), wide = fminf(fmaxf(u[i] * su[i], -limit), limit);
    g[i] = gate / (1.f + __expf(-gate)) * wide * sd[i];
  }
  fwht128(g);
  store_mma(a.mid + r * WIDE + o, g);
}

// A row's routes, in their order. The next one is asked for before this one is turned.
__global__ void split_finish(const Parts p, const Room a, const float* __restrict__ weights, half* __restrict__ out) {
  const int t = blockIdx.y, o = glue_offset();
  float v[4], scale[4], next[4], next_scale[4], sum[4] = {};
  auto ask = [&](int r) {
    if (r < 0) return;
    const float4 y = *reinterpret_cast<const float4*>(a.down + r * H + o);
    next[0] = y.x, next[1] = y.y, next[2] = y.z, next[3] = y.w;
    load4h(p.scales + static_cast<int64_t>(2 * p.held + a.expert[r]) * SCALES + WIDE + o, next_scale);
  };
  int following = a.inverse[TOP * t];
  ask(following);
#pragma unroll 1
  for (int j = 0; j < TOP; ++j) {
    const int r = following;
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = next[i], scale[i] = next_scale[i];
    following = j < TOP - 1 ? a.inverse[TOP * t + j + 1] : -1;
    ask(following);
    if (r < 0) continue;
    fwht128(v);
    const float weight = weights[TOP * t + j];
#pragma unroll
    for (int i = 0; i < 4; ++i) sum[i] += weight * v[i] * scale[i];
  }
  store4h(out + t * H + o, sum);
}

// Every launch but the last: a route's output, not yet turned and scaled, lies in a.down.
void split_products(cudaStream_t stream, const Parts& p, const Room& a, const half* x, const int* ids, int s) {
  constexpr int threads = kGlueWarps * 32;
  split_pre<<<dim3(H / BLOCK / kGlueWarps, 2 * s + 1), threads, 0, stream>>>(p, a, x, ids, s);
  split_product<<<dim3(MOST, 4, 2 * s), kWarps * 32, 0, stream>>>(p, a, s, 0);
  split_mid<<<dim3(glue_blocks(WIDE), s), threads, 0, stream>>>(p, a, s, 10.f);
  split_product<<<dim3(H / BLOCK, 1, s), kWarps * 32, 0, stream>>>(p, a, s, 1);
}
}  // namespace

// The scratch is exl3_scratch's. off, scales, bits: as split.py's layout has them, for `held` experts.
extern "C" int exl3_split_run(cudaStream_t stream, const uint32_t* tr, const half* scales, const int64_t* off, const int* bits, const int* blocks,
                              const int* local, int held, const half* x, const int* ids, const float* weights, half* out, uint8_t* scratch, int rows) {
  if (rows < 1 || rows > 6 || held < 1 || held > 384) return cudaErrorInvalidValue;
  const Parts p{tr, scales, off, bits, blocks, local, held};
  const Room a = room(scratch, TOP * rows);
  split_products(stream, p, a, x, ids, TOP * rows);
  split_finish<<<dim3(H / BLOCK / kGlueWarps, rows), kGlueWarps * 32, 0, stream>>>(p, a, weights, out);
  return cudaGetLastError();
}
