// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime_api.h>

#include <cstdint>

void launch_experts(bool w2, const void* q, const uint8_t* scale,
                    const float* gs, const void* x, void* y, const int* perm,
                    const int* ids, const int* off, int m, cudaStream_t stream);

void launch_panels(bool w2, const void* q, const uint8_t* scale,
                   const float* gs, const void* x, void* y, const int* perm,
                   const int* ids, const int* off, int m, cudaStream_t stream);

void launch_w13_k64(bool, const void* q, const uint8_t* scale, const float* gs,
                    const void* x, void* y, const int* perm, const int* ids,
                    const int* off, int m, cudaStream_t stream);

void launch_six(bool w2, const void* q, const uint8_t* scale, const float* gs,
                const void* x, void* y, const int* perm, const int* ids,
                const int* off, int m, cudaStream_t stream);

struct DensePlanes {
  const void *codes[2], *high[2], *scale[2];
};

void launch_woa6(DensePlanes planes, const void* x, void* y,
                 cudaStream_t stream);

enum class DenseInput { Qkv = 5120, Query = 1280, Output = 2048 };
void launch_dense6(DenseInput width, bool bank_xor, DensePlanes planes,
                   const void* x, void* y0, void* y1, cudaStream_t stream);

void launch_shared6(DensePlanes planes, const void* input, void* y0, void* y1,
                    void* ws, int* counters, cudaStream_t stream);

void launch_swiglu(const void* in, void* out, int rows, cudaStream_t stream);

void launch_reduce_prefill(const void* down, const float* weights, float* out,
                           int rows, cudaStream_t stream);
