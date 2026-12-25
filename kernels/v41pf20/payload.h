// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

namespace v41pf20 {
void split_channels(const void* hashes, void* planes, int tokens,
                    cudaStream_t stream);
void read_rows(const void* bytes, void* output, int rows, cudaStream_t stream);
}  // namespace v41pf20
