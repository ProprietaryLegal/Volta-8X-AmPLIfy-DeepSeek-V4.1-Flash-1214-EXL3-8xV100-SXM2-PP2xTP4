// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime_api.h>

#include <cstdint>

void launch_w2(const void* q, const uint8_t* scale, const float* gs,
                    const void* x, void* y, const int* perm, const int* ids,
                    const int* off, int m, cudaStream_t stream);
