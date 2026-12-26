// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// exl3_split_prompt.so: a prompt's EXL3 experts (7 to 4,096 rows) when each of them lies in four parts, one on each card (exl3_8r/split.py);
// exl3_split.so has the rounds of one to six rows. The products, transforms and plan of exl3_prompt.cu. New:
//  - every card meets every route, so there are up to 384 experts and four times the hits, each a fourth or so as wide;
//  - a block makes 128 hidden columns of gate and of up, one of the card's four or five blocks; down reads that stretch of hidden values;
//  - the activation's rows are as wide as the expert's part, so that down's products run through them without a gap.
// Native experts are not in here: exl3_native_rows and exl3_native_add run behind it, over the same scratch, as they do behind exl3_wide.so.
#include "exl3_prompt_tall.cuh"

namespace {
constexpr int BLOCK = 128, MOST = 5, WIDE = MOST * BLOCK;  // the most hidden columns of an expert on one card
constexpr int SCALES = H + WIDE;                           // gate, up: H inputs, WIDE outputs; down: WIDE inputs, H outputs
constexpr int HELD = 384;
constexpr int WARPS = 8, THREADS = 32 * WARPS;             // a block
static_assert(THREADS == 2 * BLOCK);
// Tiles of up to 64 rows and two blocks a unit, or it waits for its loads. A chunk's tiles once had up to 128 rows, which share one decoding of
// the weights but leave room for one block: 3 to 4 % slower at 4,092 rows and no less energy (measured).
constexpr int TILE = 64, ON_UNIT = 2;
constexpr int64_t PartBytes = 4 * H + 2 * WIDE;  // of a hit: gate's and up's input, in their place the down sums; and the activation
// What the scratch holds of them, for the largest capacity. A piece takes that less one bucket of tokens; three pieces hold every route
// of the 4 * capacity rows a capacity stands for.
constexpr int PartSlots = 1024 * TOP * SlotBytes / PartBytes;
constexpr int slots_of(int capacity) { return capacity * TOP * SlotBytes / PartBytes; }
static_assert(int64_t(Pieces) * (slots_of(512) - Bucket * TOP) >= 4 * 512 * TOP && int64_t(Pieces) * (slots_of(1024) - Bucket * TOP) >= 4 * 1024 * TOP);

// The rank's experts of a layer. held: how many; off, scales [3, held]; bits [2, held]: gate and up, then down.
struct Parts {
  const uint32_t* tr;
  const half* scales;
  const int64_t* off;
  const int *bits, *blocks, *local;
  int held;
};

struct SplitPlan {
  int slots;              // hits a piece has room for
  int token[Pieces + 1];  // a piece's first token
  int hit[Pieces + 1];    // and its first hit
  int tiles[Pieces], next[Pieces][2];
  Cut cut[Pieces][HELD + PartSlots / TILE];
  int route[MaxRoutes], expert[MaxRoutes];  // of a hit
  int where[MaxRoutes];                     // of a route: its hit's number in its piece; -1 elsewhere
};
static_assert(sizeof(SplitPlan) <= IndexBytes);

// The hits by piece and expert, and the tiles they make, those with the most groups of eight rows first. exl3_prompt.cu's cut, but that the
// tiles find their places by counting: with 384 experts it would be too much to compare each with all.
template <int Tile>
__global__ void __launch_bounds__(1024) split_plan(const int* __restrict__ ids, const int* __restrict__ local, int tokens, int slots, SplitPlan* plan) {
  constexpr int Mine = MaxRoutes / 1024, Buckets = MaxRows / Bucket, Kinds = Pieces * HELD, Classes = Tile / 8, Turns = (Kinds + 1023) / 1024;
  __shared__ int size[Buckets], wave[Buckets], many[Kinds], cursor[Kinds], sort[Pieces * (Classes + 1)];
  const int t = threadIdx.x, routes = tokens * TOP, buckets = (tokens + Bucket - 1) / Bucket;
  int key[Mine], start[Turns];  // a route's piece is read from wave each time: kept here it costs 24 registers more than a lane has
#pragma unroll
  for (int u = 0; u < Mine; ++u) {
    const int s = u * 1024 + t;
    key[u] = -1;
    if (s >= routes) continue;
    const int id = ids[s];
    if (static_cast<unsigned>(id) >= HELD) asm volatile("trap;");
    key[u] = local[id];
    if (key[u] < 0) plan->where[s] = -1;
  }
  if (t < Buckets) size[t] = 0;
  if (t < Pieces * (Classes + 1)) sort[t] = 0;
#pragma unroll
  for (int u = 0; u < Turns; ++u)
    if (u * 1024 + t < Kinds) many[u * 1024 + t] = 0;
  __syncthreads();
#pragma unroll
  for (int u = 0; u < Mine; ++u)
    if (key[u] >= 0) atomicAdd(&size[(u * 1024 + t) / (Bucket * TOP)], 1);
  __syncthreads();
  if (t < buckets) {
    int before = 0, all = 0;
    for (int b = 0; b < buckets; ++b) {
      if (b < t) before += size[b];
      all += size[b];
    }
    wave[t] = all > slots ? before / (slots - Bucket * TOP) : 0;
    if (wave[t] >= Pieces) asm volatile("trap;");
  }
  if (t <= Pieces) plan->token[t] = t ? tokens : 0;
  __syncthreads();
  if (t && t < buckets && wave[t] != wave[t - 1])
    for (int p = wave[t - 1] + 1; p <= wave[t]; ++p) plan->token[p] = t * Bucket;
#pragma unroll
  for (int u = 0; u < Mine; ++u) {
    if (key[u] >= 0) atomicAdd(&many[wave[(u * 1024 + t) / (Bucket * TOP)] * HELD + key[u]], 1);
  }
  __syncthreads();
#pragma unroll
  for (int u = 0; u < Turns; ++u) {
    const int i = u * 1024 + t;
    start[u] = 0;
    if (i >= Kinds) continue;
    const int p = i / HELD, n = many[i], last = (n % Tile + 7) / 8;
    for (int k = p * HELD; k < i; ++k) start[u] += many[k];
    cursor[i] = start[u];
    if (n >= Tile) atomicAdd(&sort[p * (Classes + 1) + Classes], n / Tile);
    if (last) atomicAdd(&sort[p * (Classes + 1) + last], 1);
  }
  if (t <= Pieces) {
    int hits = 0;
    for (int k = 0; k < t * HELD; ++k) hits += many[k];
    plan->hit[t] = hits;
  }
  __syncthreads();
  if (t < Pieces) {  // from the number of tiles of c groups to the place of the first of them
    int at = 0;
    for (int c = Classes; c > 0; --c) {
      const int n = sort[t * (Classes + 1) + c];
      sort[t * (Classes + 1) + c] = at;
      at += n;
    }
    plan->tiles[t] = at, plan->next[t][0] = plan->next[t][1] = 0;
  }
  if (!t) plan->slots = slots;
  __syncthreads();
#pragma unroll
  for (int u = 0; u < Turns; ++u) {
    const int i = u * 1024 + t;
    if (i >= Kinds) continue;
    const int p = i / HELD, n = many[i], whole = n / Tile, last = (n % Tile + 7) / 8;
    if (whole) {
      const int at = atomicAdd(&sort[p * (Classes + 1) + Classes], whole);
      for (int k = 0; k < whole; ++k) plan->cut[p][at + k] = {i % HELD, start[u] + k * Tile, Tile, 0};
    }
    if (last) plan->cut[p][atomicAdd(&sort[p * (Classes + 1) + last], 1)] = {i % HELD, start[u] + whole * Tile, n % Tile, 0};
  }
#pragma unroll
  for (int u = 0; u < Mine; ++u) {
    const int s = u * 1024 + t;
    if (key[u] < 0) continue;
    const int p = wave[s / (Bucket * TOP)], r = atomicAdd(&cursor[p * HELD + key[u]], 1), at = plan->hit[p] + r;
    plan->where[s] = r;
    plan->route[at] = s;
    plan->expert[at] = key[u];
  }
}

// The hits' rows, scaled and transformed, for gate and for up. A warp takes 128 values, a block 512, the blocks take turns.
__global__ void __launch_bounds__(128, 8) split_inputs(const Parts bank, const SplitPlan* __restrict__ plan, int p, const half* __restrict__ x, char* __restrict__ work) {
  constexpr int Each = H / 512;
  const int o = threadIdx.x * 4, begin = plan->hit[p], items = (plan->hit[p + 1] - begin) * Each;
  half* out = reinterpret_cast<half*>(work + IndexBytes);
  const int64_t up = static_cast<int64_t>(plan->slots) * H;
  for (int i = blockIdx.x; i < items; i += gridDim.x) {
    const int r = i / Each, at = i % Each * 512 + o;
    const half* scale = bank.scales + static_cast<int64_t>(plan->expert[begin + r]) * SCALES + at;
    float row[4], v[4], by[4];
    load4h(x + static_cast<int64_t>(plan->route[begin + r] / TOP) * H + at, row);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      load4h(scale + static_cast<int64_t>(j) * bank.held * SCALES, by);
#pragma unroll
      for (int k = 0; k < 4; ++k) v[k] = row[k];
      fwht128(v, by);
      store_mma(out + j * up + static_cast<int64_t>(r) * H + at, v);
    }
  }
}

// What a block works on: a tile's strip of columns; part below 0: nothing is left. `width`: the expert's hidden columns on this card.
struct Piece {
  int expert, first, rows, part;
  int width, slots;
};

// Gate and up of one block of hidden columns, four warps each, then the activation: eight rows at a time go through shared memory, a warp takes
// one of them.
template <int Tile, int B, int G>
__device__ __forceinline__ void split_wide(const Parts& bank, half* input, const volatile Piece& tile, Panel<Tile>* stage) {
  constexpr int Half = WARPS / 2;
  const int t = thread(), lane = t & 31, j = unsigned(t) / BLOCK, w = unsigned(t) / 32 % Half;
  float sum[G][8];
  multiply<B, G, BLOCK, Tile>(bank.tr + bank.off[j * bank.held + tile.expert] + static_cast<int64_t>(tile.part * Half + w) * H * B,
                                 reinterpret_cast<const uint4*>(input + static_cast<int64_t>(j * tile.slots + tile.first) * H), tile.rows, H, t & (BLOCK - 1), stage[j], sum);
  __syncthreads();
  float* hand = reinterpret_cast<float*>(&stage[0][0][0][0]);  // [gate, up][8 rows][BLOCK]
  static_assert(2 * sizeof(Panel<Tile>) >= 2 * 8 * BLOCK * sizeof(float));
  const int row = unsigned(t) / 32, expert = tile.expert, rows = tile.rows, width = tile.width, at = tile.part * BLOCK + lane * 4;
  half* out = input + static_cast<int64_t>(tile.slots) * 2 * H + static_cast<int64_t>(tile.first) * WIDE + at;
  constexpr int At = G > 8 ? 2 : 1;  // groups in the program, one after the other
#pragma unroll 1
  for (int first = 0; first < G; first += At)
#pragma unroll
    for (int n = 0; n < At; ++n) {
      const int g = first + n;
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int r = (lane & 1) + (i & 2) + (lane >> 4) * 4, c = w * 32 + 8 * ((lane >> 2) & 3) + (i & 4) + (lane & 2);
        *reinterpret_cast<float2*>(hand + (j * 8 + r) * BLOCK + c) = make_float2(sum[n][i], sum[n][i + 1]);
      }
      // The next groups' sums move to the front: the loop is in the program once.
      if (n == At - 1)
#pragma unroll
        for (int m = 0; m + At < G; ++m)
#pragma unroll
          for (int i = 0; i < 8; ++i) sum[m][i] = sum[m + At][i];
      __syncthreads();
      float gate[4], v[4], by[4];
      {
        const float4 a = *reinterpret_cast<const float4*>(hand + row * BLOCK + lane * 4);
        const float4 b = *reinterpret_cast<const float4*>(hand + (8 + row) * BLOCK + lane * 4);
        gate[0] = a.x, gate[1] = a.y, gate[2] = a.z, gate[3] = a.w;
        v[0] = b.x, v[1] = b.y, v[2] = b.z, v[3] = b.w;
      }
      __syncthreads();
      if (8 * g + row < rows) {
        const half* scale = bank.scales + static_cast<int64_t>(expert) * SCALES;
        const int64_t matrix = static_cast<int64_t>(bank.held) * SCALES;
        fwht128(gate);
        load4h(scale + H + at, by);
#pragma unroll
        for (int i = 0; i < 4; ++i) gate[i] = __fmul_rn(gate[i], by[i]);
        fwht128(v);
        load4h(scale + matrix + H + at, by);
#pragma unroll
        for (int i = 0; i < 4; ++i) {  // the clamped SwiGLU of DeepSeek-V4.1: gate <= 10, |up| <= 10
          const float a = fminf(gate[i], 10.f), b = fminf(fmaxf(__fmul_rn(v[i], by[i]), -10.f), 10.f);
          v[i] = __fmul_rn(a / __fadd_rn(1.f, __expf(-a)), b);
        }
        load4h(scale + 2 * matrix + at, by);
        fwht128(v, by);
        store_mma(out + static_cast<int64_t>(8 * g + row) * width, v);
      }
    }
}

// Down: every warp 32 columns, from the card's stretch of the hidden ones.
template <int Tile, int B, int G>
__device__ __forceinline__ void split_down(const Parts& bank, half* input, const volatile Piece& tile, Panel<Tile>* stage) {
  const int t = thread(), lane = t & 31, width = tile.width;
  float sum[G][8];
  multiply<B, G, THREADS, Tile>(bank.tr + bank.off[2 * bank.held + tile.expert] + static_cast<int64_t>(tile.part * WARPS + (t >> 5)) * width * B,
                                      reinterpret_cast<const uint4*>(input + static_cast<int64_t>(tile.slots) * 2 * H + static_cast<int64_t>(tile.first) * WIDE), tile.rows, width, t, stage[0], sum);
  float* out = reinterpret_cast<float*>(input) + static_cast<int64_t>(tile.first) * H + tile.part * THREADS + (t >> 5) * 32 + 8 * ((lane >> 2) & 3) + 2 * (lane & 2);
  const int rows = tile.rows;
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
      // A lane has columns 0 1 4 5 or 2 3 6 7 of eight; after the exchange with its neighbor 0 to 3 or 4 to 7.
      const int r = 8 * g + (lane & 1) + i + (lane >> 4) * 4;
      const float x = __shfl_xor_sync(0xffffffffu, (lane & 2) ? sum[g][i] : sum[g][i + 4], 2);
      const float y = __shfl_xor_sync(0xffffffffu, (lane & 2) ? sum[g][i + 1] : sum[g][i + 5], 2);
      const float4 v = (lane & 2) ? make_float4(x, y, sum[g][i + 4], sum[g][i + 5]) : make_float4(sum[g][i], sum[g][i + 1], x, y);
      if (r < rows) *reinterpret_cast<float4*>(out + static_cast<int64_t>(r) * H) = v;
    }
}

template <int Tile, bool Down, int B, int G>
__device__ __forceinline__ void split_tile(const Parts& bank, half* input, const volatile Piece& item, Panel<Tile>* stage) {
  if constexpr (8 * G > Tile)
    asm volatile("trap;");
  else if constexpr (Down)
    split_down<Tile, B, G>(bank, input, item, stage);
  else
    split_wide<Tile, B, G>(bank, input, item, stage);
}

// A program for every number of groups of eight rows up to eight, then for every other one.
template <int Tile, bool Down, int B>
__device__ __forceinline__ void split_tile_of(const Parts& bank, half* input, const volatile Piece& item, Panel<Tile>* stage) {
  const int groups = (item.rows + 7) / 8;
  switch (groups > 8 ? groups + (groups & 1) : groups) {
    case 1: return split_tile<Tile, Down, B, 1>(bank, input, item, stage);
    case 2: return split_tile<Tile, Down, B, 2>(bank, input, item, stage);
    case 3: return split_tile<Tile, Down, B, 3>(bank, input, item, stage);
    case 4: return split_tile<Tile, Down, B, 4>(bank, input, item, stage);
    case 5: return split_tile<Tile, Down, B, 5>(bank, input, item, stage);
    case 6: return split_tile<Tile, Down, B, 6>(bank, input, item, stage);
    case 7: return split_tile<Tile, Down, B, 7>(bank, input, item, stage);
    case 8: return split_tile<Tile, Down, B, 8>(bank, input, item, stage);
    case 10: return split_tile<Tile, Down, B, 10>(bank, input, item, stage);
    case 12: return split_tile<Tile, Down, B, 12>(bank, input, item, stage);
    case 14: return split_tile<Tile, Down, B, 14>(bank, input, item, stage);
    case 16: return split_tile<Tile, Down, B, 16>(bank, input, item, stage);
    default: asm volatile("trap;");
  }
}

// The blocks take items, a tile's strip of columns each, until none is left. An expert with four blocks here has no fifth strip of gate and up.
template <bool Down>
__global__ void __launch_bounds__(THREADS, ON_UNIT) split_strips(const Parts bank, SplitPlan* plan, int p, char* __restrict__ work) {
  constexpr int Each = Down ? H / THREADS : MOST;
  __shared__ Panel<TILE> stage[Down ? 1 : 2];
  __shared__ Piece item;
  const volatile Piece& now = item;
  half* input = reinterpret_cast<half*>(work + IndexBytes);
  for (;;) {
    if (!threadIdx.x) {
      item.part = -1;
      for (;;) {
        const int number = plan->tiles[p] ? atomicAdd(&plan->next[p][Down], 1) : 0;
        if (number >= plan->tiles[p] * Each) break;
        const Cut c = plan->cut[p][number / Each];
        const int blocks = bank.blocks[c.expert];
        if (!Down && number % Each >= blocks) continue;
        item.expert = c.expert, item.first = c.first, item.rows = c.rows, item.width = blocks * BLOCK, item.slots = plan->slots;
        item.part = number % Each;
        break;
      }
    }
    __syncthreads();
    if (now.part < 0) return;
    switch (bank.bits[(Down ? bank.held : 0) + now.expert]) {
      case 2: split_tile_of<TILE, Down, 2>(bank, input, now, stage); break;
      case 3: split_tile_of<TILE, Down, 3>(bank, input, now, stage); break;
      case 4: split_tile_of<TILE, Down, 4>(bank, input, now, stage); break;
      case 5: split_tile_of<TILE, Down, 5>(bank, input, now, stage); break;
      default: asm volatile("trap;");
    }
    __syncthreads();
  }
}

// A token's hits, in the order of its routes, from zero, rounded once.
__global__ void __launch_bounds__(128, 8) split_join(const Parts bank, const SplitPlan* __restrict__ plan, int p, const float* __restrict__ weights, const char* __restrict__ work, half* __restrict__ out) {
  constexpr int Each = H / 512;
  const int o = threadIdx.x * 4, begin = plan->token[p], items = (plan->token[p + 1] - begin) * Each;
  const float* down = reinterpret_cast<const float*>(work + IndexBytes);
  const int* expert = plan->expert + plan->hit[p];
  for (int i = blockIdx.x; i < items; i += gridDim.x) {
    const int token = begin + i / Each, at = i % Each * 512 + o;
    float sum[4] = {};
#pragma unroll 1
    for (int s = token * TOP; s < token * TOP + TOP; ++s) {
      const int r = plan->where[s];
      if (r < 0) continue;
      const float weight = weights[s];
      float v[4], by[4];
      const float4 a = *reinterpret_cast<const float4*>(down + static_cast<int64_t>(r) * H + at);
      load4h(bank.scales + static_cast<int64_t>(2 * bank.held + expert[r]) * SCALES + WIDE + at, by);
      v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
      fwht128(v);
#pragma unroll
      for (int k = 0; k < 4; ++k) sum[k] = __fmaf_rn(__fmul_rn(weight, v[k]), by[k], sum[k]);
    }
    *reinterpret_cast<uint2*>(out + static_cast<int64_t>(token) * H + at) = rounded(sum);
  }
}

void split_launches(cudaStream_t stream, const Parts& bank, const half* x, const int* ids, const float* weights, half* out, char* work, int slots, int tokens) {
  constexpr int Units = native_prompt::Units, Blocks = Units * ON_UNIT;
  auto* plan = reinterpret_cast<SplitPlan*>(work);
  const int pieces = tokens * TOP <= slots ? 1 : Pieces;  // where every route could be a hit; else the card finds out
  split_plan<TILE><<<1, 1024, 0, stream>>>(ids, bank.local, tokens, slots, plan);
  for (int p = 0; p < pieces; ++p) {
    split_inputs<<<Units * 8, 128, 0, stream>>>(bank, plan, p, x, work);
    split_strips<false><<<Blocks, THREADS, 0, stream>>>(bank, plan, p, work);
    split_strips<true><<<Blocks, THREADS, 0, stream>>>(bank, plan, p, work);
    split_join<<<Units * 8, 128, 0, stream>>>(bank, plan, p, weights, work, out);
  }
}
}  // namespace

// The scratch is exl3_scratch(capacity)'s. off, scales, bits: as split.py's layout has them, for `held` experts.
extern "C" int exl3_split_prompt_run(cudaStream_t stream, const uint32_t* tr, const half* scales, const int64_t* off, const int* bits, const int* blocks, const int* local, int held,
                                     const half* x, const int* ids, const float* weights, half* out, uint8_t* scratch, int capacity, int tokens) {
  if (tokens < 7 || capacity < 512 || capacity > 1024 || tokens > 4 * capacity || held < 1 || held > HELD) return cudaErrorInvalidValue;
  const Parts bank{tr, scales, off, bits, blocks, local, held};
  const int slots = slots_of(capacity);
  split_launches(stream, bank, x, ids, weights, out, reinterpret_cast<char*>(scratch), slots, tokens);
  return cudaGetLastError();
}
