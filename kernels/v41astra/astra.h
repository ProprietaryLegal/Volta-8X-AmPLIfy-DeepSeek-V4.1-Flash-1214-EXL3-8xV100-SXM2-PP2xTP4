// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime_api.h>

#include <cstdint>
namespace astra1217 {
void qk6(const void *q, const void *keys, float *out, cudaStream_t stream);
void pv_decode(const void *p, const void *keys, void *out, int n,
               cudaStream_t stream);
void project(const void *x, const void *weight, float *out, cudaStream_t s);
void groups(const int *ids, const int *slots, int *perm, int *gids, int *off,
            cudaStream_t s);
int prefill(const int *ids, const int *slots, int *perm, int *gids, int *off,
            int *totals, int n, cudaStream_t s);
void attend(bool pv, const void *x, const void *rows, const int64_t *widx,
            const uint8_t *hot, const int64_t *cidx, void *out, int m,
            cudaStream_t s, bool warp_pass, bool banks);

void gather(const void *ring, const void *values, const int64_t *pos,
            const bool *valid, const int *idx, const uint8_t *hot, void *keys,
            bool *mask, int n, int rows, int ratio, int first, int tokens,
            int width, cudaStream_t stream);
void prepare(const int64_t *pos, const bool *valid, const int *idx, int64_t *w,
             int64_t *c, bool *mask, int tokens, int rows, int ratio,
             cudaStream_t stream);
void hc6_parts(const float *v, const void *y, const float *post,
               const float *comb, const float *fn, const float *collapse,
               float *cbuf, float *dots, float *sq, float *csq,
               cudaStream_t stream);
void hc6_finish(float *v, const void *y, const float *pin, const float *cin,
                const float *dots, const float *sq, const float *csq,
                const float *buf, const float *w, void *out, const float *scale,
                const float *base, float *pre, float *post, float *comb,
                cudaStream_t stream);
void hc_project(const float *v, const float *fn, float *dots, float *sq, int n,
                cudaStream_t stream);
void hc_mix(const float *dots, const float *sq, const float *scale,
            const float *base, float *pre, float *post, float *comb, int n,
            cudaStream_t stream);
void score_prefill(void *out, const void *q, const void *weights,
                   const void *keys, int rows, int width, int live,
                   cudaStream_t stream);
void score_pairs(void *out, const void *q, const void *weights,
                 const void *keys, int rows, int width, int live,
                 cudaStream_t stream);
cudaError_t score6(void *out, const void *q, const void *w, const uint8_t *keys,
                   const int64_t *pos, int width, int ratio, int64_t *counters,
                   cudaStream_t stream);
int index_prefill_words(int rows, int width);
cudaError_t index_prefill(const void *raw, const int64_t *pos,
                          const bool *valid, int *out, int *work, int rows,
                          int width, int ratio, cudaStream_t stream);
cudaError_t index_sparse(const void *raw, const int64_t *pos, const bool *valid,
                         int *out, int *work, int rows, int width, int ratio,
                         cudaStream_t stream);
cudaError_t index_warp(const void *raw, const int64_t *pos, const bool *valid,
                         int *out, int *work, int rows, int width, int ratio,
                         cudaStream_t stream);
cudaError_t index_select(const void *raw, const int64_t *pos, const bool *valid,
                         int *out, int *work, int width, int stride, int ratio,
                         cudaStream_t stream, bool wide);
} // namespace astra1217
