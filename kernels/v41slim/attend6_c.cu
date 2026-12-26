// SPDX-License-Identifier: Apache-2.0
// attend6.cu as a library of its own, called without torch (v41slima_bind.py).
#include "attend6.cu"

// at: q, ring, values, positions, valid, topk, hot, sink, angles, scores, arrived, out. Returns the runtime's error.
extern "C" int slim_attend6(void* const* at, int rows, int ratio, int insert, cudaStream_t stream) {
  dk::Attend6Args a{};
  a.q = static_cast<const half*>(at[0]), a.ring = static_cast<half*>(at[1]), a.values = static_cast<const half*>(at[2]);
  a.positions = static_cast<const int64_t*>(at[3]), a.valid = static_cast<const bool*>(at[4]);
  a.topk = static_cast<const int*>(at[5]), a.hot = static_cast<const uint8_t*>(at[6]);
  a.sink = static_cast<const float*>(at[7]), a.angles = static_cast<const float*>(at[8]);
  a.scores = static_cast<float*>(at[9]), a.arrived = static_cast<unsigned*>(at[10]), a.out = static_cast<half*>(at[11]);
  a.rows = rows, a.ratio = ratio, a.insert = insert;
  // Above 48 KB a card refuses the launch unless the kernel has asked for it on that device.
  if (const auto rc = cudaFuncSetAttribute(attend6_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes)) return rc;
  attend6_kernel<<<Rows * Slices, Threads, SharedBytes, stream>>>(a);
  return cudaGetLastError();
}
