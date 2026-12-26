// SPDX-License-Identifier: Apache-2.0
// What the kernels need of SM70 beyond CUDA C++: 16-byte packets that arrive whole, and the byte product.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__device__ __forceinline__ void put_packet(uint4* to, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1,%2,%3,%4};" : : "l"(to), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 get_packet(const uint4* from) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(from) : "memory");
  return v;
}
__device__ __forceinline__ int dot4(uint32_t nibbles, int e, int sum) {  // bytes 0..15 are the same signed
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(sum) : "r"(nibbles), "r"(e), "r"(sum));
  return sum;
}
// Called while waiting for another card or block. No wait is endless: after half a minute the launch ends in a fault, which ends the server, as in the
// engine's other launches that wait. With ONE_CARD the other three ranks do not run, and the waiting thread sends their packet itself.
constexpr long long kPatience = 46000000000ll;  // cycles: 30 s
__device__ __forceinline__ long long now() { return clock64(); }
__device__ __forceinline__ void look(long long since) {
  if (clock64() - since > kPatience) __trap();
}
__device__ __forceinline__ void look(long long since, uint4* from, uint4 own) {
#ifdef ONE_CARD
  put_packet(from, own);
#endif
  look(since);
}
