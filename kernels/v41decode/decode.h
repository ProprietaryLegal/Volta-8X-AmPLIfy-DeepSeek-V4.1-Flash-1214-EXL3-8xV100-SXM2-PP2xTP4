// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime_api.h>

#include <cstdint>
namespace decode1220 {
cudaError_t gather6(const void* ring, const void* values, const int64_t* pos,
                    const bool* valid, const int* selected, const uint8_t* hot,
                    void* keys, bool* mask, int ratio, int rows, int width,
                    cudaStream_t stream);
cudaError_t qk6(const void* q, const void* keys, float* scores,
                cudaStream_t stream);
cudaError_t pv6(const void* p, const void* keys, void* out,
                cudaStream_t stream);
cudaError_t score_push6(const void* q, const void* w, const uint8_t* keys,
                        const int64_t* pos, int64_t* counts, int* epochs,
                        const int64_t* ptrs, int rank, int width, int capacity,
                        int ratio, cudaStream_t stream);
}  // namespace decode1220
