// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

// ONCE(load, address): a read of weights that nothing reads again in the round. VLLM_V41_EVICT6's build (V41_EVICT) marks it, so that its line is the first to leave
// the second cache (ld.global.cs) and the programs of the next draft layer stay there. No value changes; without V41_EVICT the machine code is what it was.
#ifdef V41_EVICT
#define ONCE(load, address) __ldcs(address)
#else
#define ONCE(load, address) load(address)
#endif

namespace dk {
constexpr int kSegs = 3;
constexpr int kMaxRows = 6;

struct DenseSeg {
  const uint4* w;
  const uint8_t* scale;
  const half* x;
  half* y;
  int xld, yld, tile0;
};
struct DenseArgs {
  DenseSeg s[kSegs];
  int nseg, rows;
};
// False when no kernel exists for this K. The caller raises; there is no other path.
bool dense8(const DenseArgs& a, int k, int tiles, cudaStream_t stream);

// Norms of the query latent (1,280) and of the key latent (512). The key row also gets
// its rotation and the FP8 round trip. cs receives cos (0..31) and sin (32..63) a row.
struct PrepareArgs {
  const half *q, *kv;
  const float *qnorm, *knorm;
  const int64_t* positions;
  const float* table;
  half *qout, *kout;
  float* cs;
  int rows;
  int64_t length;
};
void draft_prepare(const PrepareArgs& a, cudaStream_t stream);

// The whole window attention of a draft layer, from wq_b's output to wo_a's input:
// rotation, 128 context keys plus the draft rows' own keys, sink softmax, weighted sum,
// inverse rotation and the FP8 round trip.
constexpr int kHeads = 16, kDim = 512, kContext = 128;
struct AttendArgs {
  const half *q, *kv, *cache;
  const float *cs, *sink;
  const int64_t* positions;
  const int* table;
  const bool* valid;
  half* out;
  int rows, block;
  int64_t stride;
};
void draft_attend(const AttendArgs& a, cudaStream_t stream);

// Router and routed experts of a draft layer: 128 experts, three routes a row.
constexpr int kExperts = 128, kTop = 3, kHidden = 5120, kInner = 576;
constexpr int kMaxRoutes = 5 * kTop;
struct RouteArgs {
  const half* x;              // [rows, 5120]
  const float *gate, *bias;   // [128, 5120], [128]
  float *logits, *probs;      // [rows, 128], [rows, 3] in route order
  int *perm, *groups, *off;   // routes sorted by expert, distinct experts, starts
  int* count;                 // zero between launches
  int rows;
};
// The router, with the shared expert's gate and up (d) in the same launch.
void draft_open(const DenseArgs& d, int tiles, const RouteArgs& a, cudaStream_t stream);
struct ExpertArgs {
  const uint2* code;
  const uint8_t* scale;
  const float* global;
  const half* x;
  half* y;
  const int *perm, *groups, *off;
};
void draft_up(const ExpertArgs& a, int routes, cudaStream_t stream);
void draft_down(const ExpertArgs& a, int routes, cudaStream_t stream);
// silu(min(gate, 10)) * clamp(up, -10, 10) * p, where p is 1 from row `weighted` on.
// [n, 1152] to [n, 576].
void draft_swiglu(const half* gate_up, const float* p, half* out, int n, int weighted,
                  cudaStream_t stream);
// Four-card sum, hyper-connection mix and the next normalized input (transition.cu).
// kStart: x is the token embedding [rows, 5120], no sum. kAttention: x is this card's
// wo_b output. kExpertSum: x holds 3 * rows routed outputs, shared the shared expert's.
enum StepKind : int { kStart = 0, kAttention = 1, kExpertSum = 2 };
constexpr size_t kMailboxBytes = 80 * 4 + 2 * 4 * size_t(5) * kHidden * 4;
struct Mailbox;
struct StepArgs {
  Mailbox* box[4];
  int rank, rows;
  const half *x, *shared;
  float* residual;                      // [rows, 4, 5120], updated in place
  const float *post, *comb, *fn, *pre;  // of the half that ends; fn of the next one
  float *collapsed, *sums;              // [rows, 5120], [rows, 26, 80]
};
struct FinishArgs {
  const float *collapsed, *sums, *norm, *scale, *base;
  half* out;
  float *pre, *post, *comb;
};
cudaError_t mailbox_reset(void* own);
void draft_transition(const StepArgs& s, const FinishArgs& f, int kind, bool last,
                      cudaStream_t stream);

// The target's tokens for a round's rows from the vocabulary shards, and how many of the
// drafts they confirm (accept.cu). Rows 0..rows-1 predict the token after positions[row].
constexpr int kPickRows = 8;
constexpr size_t kPickBoxBytes = 16 + 2 * 4 * (kPickRows / 2) * 16;
struct PickBox;
struct AcceptArgs {
  PickBox* box[4];
  int rank, rows, start, count, stride;  // this card's ids are start..start + count - 1
  const half* logits;                    // [rows, >= count]
  const float* temperature;              // [1], 0: greedy
  const int64_t *key, *positions;        // [1], [rows]
  const int* drafts;                     // drafts[r + 1] was guessed for row r
  int2* scratch;                         // [rows, chunks]
  int* arrived;                          // zero between launches
  int64_t* tokens;                       // [width], zero past the rows
  int width;
  int dead;                              // a draft that is never confirmed (live rows), or -1
  int* kept;                             // drafts confirmed, plus one
};
cudaError_t pick_reset(void* own);
void accept(const AcceptArgs& a, cudaStream_t stream);

// The drafter's five picks from this card's vocabulary shard (tokens.cu).
constexpr int kDraftRows = 5, kMarkovRank = 256;
struct TokensArgs {
  PickBox* box[4];  // its own, not accept's
  int rank, start, count, stride, vocab;
  const half* logits;       // [5, >= count]
  const uint4* code;        // [count, 8]: 4-bit rows, value + 8
  const float4* row;        // [count]: scale, |w - scale q|, max(|w|, |scale q|), unused
  const uint16_t* weight;   // [count, 256], BF16
  const half* embed;        // [vocab, 256]
  const float4* token;      // [vocab]: se, 1 / se, |e|, sum of e8
  const float* token_error;  // [vocab]: |e - se e8|
  const int64_t* anchor;    // [1]
  const float* temperature;  // [1], 0: greedy
  float temperature_scale;
  const int64_t *key, *positions;  // [1], [5]: the position each pick is for
  int* floor;                      // [5], INT_MIN between launches
  int2* best;                      // [blocks]
  int *arrived, *flag;             // zero between launches; [2], free running
  int64_t* tokens;                 // [5]
  // Live rows: drafts not worth their row in the next round become `dead`. Null: keep all.
  float* trust;              // [10]: the confidence head on each draft row; the same with the token before it
  const float* trust_embed;  // [256], the head's part on that token's embedding
  const float* row_cost;             // [1], the part of a full round that one row takes; < 0: keep all
  int dead;                          // a token id no pick returns
};
void draft_tokens(const TokensArgs& a, cudaStream_t stream);
// The drafter's last norm: [rows, 5120] FP32 to the output head's FP16 input.
// trust_w [5120], trust [rows]: the confidence head's part on x (both null: not wanted).
void head_input(const float* x, const float* w, half* y, const float* trust_w, float* trust,
                int rows, cudaStream_t stream);
// From a target layer's experts to the next half, for the six rows of a round (settle6.cu).
constexpr int kSixRows = 6, kTargetTop = 6;
struct Settle6Args {
  void* box[4];  // PUSH_HC6's buffers
  int rank;
  const half *x, *routes;  // [6, 5120], the shared expert; [36, 5120], six routes a row
  const float* weights;    // [6, 6]
  float* residual;       // [6, 4, 5120], in and out
  const float *post, *comb, *fn, *collapse, *norm, *scale, *base;
  half* out;                             // [6, 5120]
  float *pre, *post_next, *comb_next;    // [6, 4], [6, 4], [6, 4, 4]
  float* sums;                           // [6, 20, 26], work space, or what the next launch reads
  unsigned* arrived;                     // [3], below 40, zero before the first launch
  // relay6. No routes: the attention half. before: the sums, and the scale and base, that this
  // half's post, comb and collapse are made of (those three are then not read). No comb_next:
  // the next launch makes them of `sums`.
  const float *before, *scale_was, *base_was;
};
void settle6(const Settle6Args& s, cudaStream_t stream);
// A target layer's attention for the six rows of a round (attend6.cu).
struct Attend6Args {
  const half* q;             // [6, 16, 512], rotated queries
  half* ring;                // [256, 512], the window keys of earlier positions
  const half* values;        // [6, 512], the rows' own window keys
  const int64_t* positions;  // [6], ascending by one from the first
  const bool* valid;         // [6]
  const int* topk;           // [6, 512], chosen compressed positions, -1 for none
  const uint8_t* hot;        // [rows, 288], rows a power of two
  const float *sink, *angles;  // [16]; [>= 6, 64], a row's cos then sin (step_rope.py)
  int rows, ratio;
  bool insert;        // put the rows' own keys into the ring
  float* scores;      // [6, 16, 640], between the blocks
  unsigned* arrived;  // [6], zero before the first launch
  half* out;          // [6, 16, 512], turned back and rounded to E4M3
};
void attend6(const Attend6Args& a, cudaStream_t stream);
}  // namespace dk
