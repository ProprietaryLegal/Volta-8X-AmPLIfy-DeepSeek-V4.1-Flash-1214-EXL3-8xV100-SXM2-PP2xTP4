// SPDX-License-Identifier: Apache-2.0
// The prompt index on four SM70 cards past 131,072 keys: v41pf23_index.cu's push into the same boxes, and a take that adds as today's sum does there.
//
// Order of the sum. A tile of T rows is T * width numbers. From `largest` bytes on the engine leaves its sum to NCCL, which adds in FP16,
// ((first + second) + third) + fourth with a rounding each time, in an order that depends on the place: 12 channels of whole 4,096 numbers, the last one
// shorter, each in four equal pieces, 48 in all. Their orders are learned from NCCL at start (v41_rows_exchange.py). A tile below `largest`, the
// last one of a chunk, is added in FP32 as in v41pf23_index.cu.
#include "v41pf23_index.cu"
#ifndef LBREAK  // 1 to 6: builds that must fail the test
#define LBREAK 0
#endif

namespace {
#ifndef LEAST
#define LEAST (128 * Keys)
#endif
constexpr int Pieces = 48, Least = LEAST, Most = 512 * Keys;
constexpr int64_t Cell = 4096, Channels = 12;

struct Wire { uint8_t code[Pieces]; };  // the four cards in the order they are added, two bits each

__device__ __forceinline__ int chain(int p) { return p | ((p + 1) & 3) << 2 | ((p + 2) & 3) << 4 | ((p + 3) & 3) << 6; }

__device__ __forceinline__ half2 added(const char* in, int code, bool wire) {
  half2 v[Cards];
#pragma unroll
  for (int k = 0; k < Cards; ++k) v[k] = *reinterpret_cast<const half2*>(in + size_t((code >> (2 * k)) & 3) * Part);
  if (wire) return __hadd2(__hadd2(__hadd2(v[0], v[1]), v[2]), v[3]);
  float2 sum = __half22float2(v[0]);
#pragma unroll
  for (int k = 1; k < Cards; ++k) {
    const float2 w = __half22float2(v[k]);
    sum = make_float2(__fadd_rn(sum.x, w.x), __fadd_rn(sum.y, w.y));
  }
  return __floats2half2_rn(sum.x, sum.y);
}

// out: [own rows, out_stride]; out_stride is even, so an odd width has one more column, which holds zeros.
__global__ void take_long(half* __restrict__ out, const Box* box, const Wire wires, int self, int rows, int width, int stride, int out_stride, int tile,
                          int64_t largest, uint32_t call, int64_t limit, uint32_t* status) {
  const int tid = threadIdx.x, own = rows / Cards, row = 8 * blockIdx.x;
  __shared__ int late;
  if (tid == 0) {
    const int64_t until = clock64() + limit;
    const int end = row + 7 < own ? row + 7 : own - 1, first = (self * own + row) / 8, last = (self * own + end) / 8;
    const Word* at = box->full + blockIdx.y;
    late = LBREAK != 6 && !(wait(at + first * gridDim.y, call, self, until) && (last == first || wait(at + last * gridDim.y, call, self, until)));
    if (late) raise(status, call);
    fence();
  }
  __syncthreads();
  if (late) return;
  const int l = tid & 31, y = row + (tid >> 5), from = blockIdx.y * Keys;
  if (y >= own) return;
  const int x = self * own + y, t0 = x / tile * tile, high = rows - t0 < tile ? rows - t0 : tile;
  const int64_t numbers = int64_t{high} * width, at = int64_t{x - t0} * width + from;
#if LBREAK == 5
  const bool wire = true;
#else
  const bool wire = numbers * 2 >= largest;
#endif
  // Of this block's 1,024 keys the first `cut` belong to one piece, the others to the next: no piece is that short.
  int here = chain(0), after = here;
  int64_t cut = Keys;
  if (wire) {
    const int64_t channel = (numbers + Channels * Cell - 1) / (Channels * Cell) * Cell, body = (Channels - 1) * channel;
    const bool last = LBREAK != 4 && at >= body;
    const int64_t count = last ? numbers - body : channel, size = (count + 31) / 32 * 8, in = last ? at - body : at % channel, k = in / size;
    const int piece = static_cast<int>((last ? Pieces - 4 : at / channel * 4) + k);
    here = wires.code[piece], after = wires.code[piece < Pieces - 1 ? piece + 1 : piece];
    cut = ((k + 1) * size < count ? (k + 1) * size : count) - in;
#if LBREAK == 1
    here = (here & 15) | (here & 48) << 2 | (here & 192) >> 2, after = (after & 15) | (after & 48) << 2 | (after & 192) >> 2;
#elif LBREAK == 2
    cut = Keys;
#elif LBREAK == 3
    here = after = chain(0);
#endif
  } else if (numbers * 2 >= 512 * 1024) {
    const int64_t part = numbers / 8 / Cards, k = at / 8 / part;
    const int p = k < 3 ? static_cast<int>(k) : 3;
    here = chain(p), after = chain(p < 3 ? p + 1 : 3);
    if (p < 3) cut = (p + 1) * part * 8 - at;
  }
  const char* in = box->data[0] + (size_t(y) * stride + from) * sizeof(half);
  for (int c = 2 * l; c < Keys && from + c < width; c += 64) {
    half2 sum = added(in + c * sizeof(half), c < cut ? here : after, wire);
    if (c + 1 == cut) sum = __halves2half2(__low2half(sum), __high2half(added(in + c * sizeof(half), after, wire)));  // an odd width: the cut lies in the pair
    *reinterpret_cast<half2*>(out + size_t(y) * out_stride + from + c) = sum;
  }
}

bool long_shape(int rows, int width, int live) {
  return rows >= 32 && rows <= 8 * MaxGroups && rows % 4 == 0 && width >= Least && width <= Most && live >= 0 && live <= width &&
         size_t((rows + 7) / 8) * ((width + Keys - 1) / Keys) <= size_t{MaxGroups} * MaxColumns && size_t(rows / 4) * ((width + 63) / 64 * 64) * 2 <= Part;
}
}  // namespace

#ifndef ONLY_TWO
// As v41pf23_push and v41pf23_take, on the same boxes and in the same count of calls.
extern "C" int v41pf23_long_push(void* const* boxes, int self, uint32_t call, const void* q, const void* weights, const void* keys, int rows, int width,
                                 int live, cudaStream_t stream) {
  if (!long_shape(rows, width, live) || self < 0 || self >= Cards || !aligned(q, 16) || !aligned(weights, 16) || !aligned(keys, 16)) return cudaErrorInvalidValue;
  To to;
  for (int c = 0; c < Cards; ++c) {
    auto* box = static_cast<Box*>(boxes[c]);
    if (!aligned(box, 256)) return cudaErrorInvalidValue;
    to.data[c] = box->data[self];
    to.flag[c] = reinterpret_cast<char*>(box->full) + 4 * self;
  }
  push<2, 2, 2><<<dim3((rows + 7) / 8, (width + Keys - 1) / Keys), 128, 0, stream>>>(to, static_cast<const uint4*>(q), static_cast<const half*>(weights),
                                                                                    static_cast<const uint4*>(keys), rows, width, live, (width + 63) / 64 * 64, call);
  return cudaGetLastError();
}
#endif

// out: FP16 [rows / 4, width, one more if that is odd]. orders: for each of NCCL's 48 pieces the third card and 4 * the fourth. largest: bytes from which NCCL adds.
extern "C" int v41pf23_long_take(void* box, int self, uint32_t call, void* out, int rows, int width, int tile, const uint8_t* orders, int64_t largest,
                                 int64_t limit, uint32_t* status, cudaStream_t stream) {
  // Below 8 MiB a sum of NCCL's has not been read for its order, and pieces could be shorter than a block's keys.
  if (!long_shape(rows, width, 0) || self < 0 || self >= Cards || !aligned(box, 256) || !aligned(out, 16) || tile < 4 || tile % 4 || !orders ||
      largest < int64_t{8} << 20 || limit <= 0 || !status)
    return cudaErrorInvalidValue;
  // A short tile of an odd width can be no whole number of 16 bytes: the engine's own sum refuses it. None comes here. A whole tile of an odd width is
  // served at every size: from 8 rows on it is whole units of 16 bytes, and under 8 MiB each of a 32-row tile's quarters is exactly eight rows.
  if (width % 2 && rows % tile) return cudaErrorInvalidValue;
  Wire w;
  for (int i = 0; i < Pieces; ++i) {
    const int third = orders[i] & 3, fourth = orders[i] >> 2;
    if (fourth > 3 || third == fourth) return cudaErrorInvalidValue;
    int first = 0;
    while (first == third || first == fourth) ++first;
    w.code[i] = static_cast<uint8_t>(first | (6 - first - third - fourth) << 2 | third << 4 | fourth << 6);
  }
  take_long<<<dim3((rows / 4 + 7) / 8, (width + Keys - 1) / Keys), 256, 0, stream>>>(static_cast<half*>(out), static_cast<const Box*>(box), w, self, rows, width,
                                                                                   (width + 63) / 64 * 64, width + width % 2, tile, largest, call, limit, status);
  return cudaGetLastError();
}
