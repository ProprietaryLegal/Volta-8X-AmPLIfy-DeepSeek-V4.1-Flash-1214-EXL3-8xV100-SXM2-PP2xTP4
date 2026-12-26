// SPDX-License-Identifier: Apache-2.0
// What guess6.cu needs of SM70 beyond CUDA C++, after kernels/v41five/card.h: 16-byte packets that arrive whole, the byte product, a tensor-core step
// (its lanes' shares as kernels/v41ask6/chain.cuh tells them), and shared memory of a size given at the launch.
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
// Brings the 32 bytes of an address into the unit's own cache; nobody waits for them here.
__device__ __forceinline__ void warm(const void* at) {
  unsigned v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(at));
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

// C[8 x 8] += A[8 x 4] B[4 x 8] in each group of eight lanes (lane & 12): the lane brings row and column (lane & 3) + 4 (lane >> 4), four inputs each.
// Register i of C is row (lane & 1) + (i & 2) + 4 (lane >> 4), column (lane & 2) + 4 (i >> 2) + (i & 1).
#define MMA(C, A0, A1, B0, B1)                                                                                                             \
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};" \
               : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                           \
               : "r"(A0), "r"(A1), "r"(B0), "r"(B1))
extern __shared__ __align__(16) unsigned char room_bytes[];
#define ROOM(T, name) T& name = *reinterpret_cast<T*>(room_bytes)
