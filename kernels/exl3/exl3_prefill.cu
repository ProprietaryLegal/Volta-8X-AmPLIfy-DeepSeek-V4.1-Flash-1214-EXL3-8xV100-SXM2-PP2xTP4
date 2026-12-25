// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from Rivet Philbot, philbert440/deepseek-v4.1-v100
// ds41-1214-opt 62af69d4247c154f0e2e970c861717e04a28bbd6,
// csrc/sm70_turbomind/ops/exl3_moe_sm70.cu (1Cat #1102 / #1243).
// Prompt-only compact groups and register-resident 64-row panels.
// See CREDITS.md of this repository. The transforms,
// codebook and MMA order are identical to exl3_8r.cu. No split-K on prompts.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
constexpr int H = 5120, I = 2304, E = 96, TOP = 6, PITCH = H + I;
constexpr int kGlueWarps = 4;
constexpr int MaxRows = 4096, Bucket = 32, Slots = 9216;
constexpr int Span = Slots - Bucket * TOP;
constexpr int Pieces = (MaxRows * TOP + Span - 1) / Span;
constexpr int Tile = 64;
constexpr int IndexBytes = 1 << 20;
constexpr int SlotBytes = 4 * H + 10 * I;  // shared workspace ABI
static_assert(Slots * (2 * H + 8 * I) <= 1024 * TOP * SlotBytes);
static_assert(2 * I + 4 * H <= 2 * H + 8 * I);

struct Piece {
  int hits, ntiles;
  int route[Slots], expert[Slots];
  int4 tiles[E + Slots / Tile];
};

struct Plan {
  int first[Pieces + 1];
  int inverse[MaxRows * TOP];
  Piece part[Pieces];
};
static_assert(sizeof(Plan) <= IndexBytes);
static_assert(Pieces == 3);

// Keep each token's hits together. The first bucket in piece p starts at
// >= p * Span hits. The last starts below (p+1)*Span and adds <= 192.
// Thus at most Slots-1 hits, even if all six per row are local. Empty
// buckets still own output rows. No CPU readback or per-layer allocation.
__global__ void group_rows(const int* ids, const int* local, int tokens,
                           int stride, int pieces, int space, Plan* plan) {
  constexpr int Buckets = MaxRows / Bucket;
  __shared__ int sizes[Buckets], wave[Buckets];
  __shared__ int counts[Pieces * E], cursor[Pieces * E];
  const int t = threadIdx.x, slots = TOP * tokens;
  const int buckets = (tokens + Bucket - 1) / Bucket;
  if (t < buckets) sizes[t] = 0;
  for (int j = t; j < pieces * E; j += blockDim.x) counts[j] = 0;
  for (int j = t; j < pieces*space; j += blockDim.x)
    plan->part[j/space].expert[j%space] = -1;
  if (t <= pieces) plan->first[t] = t == 0 ? 0 : tokens;
  __syncthreads();
  for (int s = t; s < slots; s += blockDim.x) {
    int id = ids[s];
    if (static_cast<unsigned>(id) >= 384) asm volatile("trap;");
    if (local[id] >= 0) atomicAdd(&sizes[s / (Bucket * TOP)], 1);
    plan->inverse[s] = -1;
  }
  __syncthreads();
  if (t < buckets) {
    int prefix = 0;
    for (int b = 0; b < t; ++b) prefix += sizes[b];
    wave[t] = prefix / stride;
  }
  __syncthreads();
  if (t > 0 && t < buckets && wave[t] != wave[t-1])
    plan->first[wave[t]] = t * Bucket;
  for (int s = t; s < slots; s += blockDim.x) {
    int e = local[ids[s]];
    if (e >= 0) atomicAdd(&counts[E * wave[s / (Bucket * TOP)] + e], 1);
  }
  __syncthreads();
  for (int j = t; j < pieces * E; j += blockDim.x) {
    int p = j / E, e = j % E, start = 0, tile = 0;
    for (int i = p * E; i < j; ++i) {
      start += counts[i];
      tile += (counts[i] + Tile - 1) / Tile;
    }
    cursor[j] = start;
    Piece& part = plan->part[p];
    for (int off = 0; off < counts[j]; off += Tile)
      part.tiles[tile++] = make_int4(e, start+off, min(Tile, counts[j]-off), 0);
    if (e == E-1) {
      part.ntiles = tile;
      part.hits = start + counts[j];
    }
  }
  __syncthreads();
  for (int s = t; s < slots; s += blockDim.x) {
    int e = local[ids[s]];
    if (e < 0) continue;
    int p = wave[s / (Bucket * TOP)];
    int r = atomicAdd(&cursor[p * E + e], 1);
    plan->inverse[s] = r;
    plan->part[p].route[r] = s;
    plan->part[p].expert[r] = e;
  }
}

__device__ __forceinline__ void mma884(float (&d)[8], const uint32_t (&a)[2],
                                       const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
}
// exllamav3's mul1 codebook (exllamav3_ext/quant/codebook.cuh,
// decode_mul1_product_2): byte sum of state * 0x83DCD12D on top of 0x6400
// (1024.0), then one fp16 fma with 1/147.7 and -10.39.
__device__ __forceinline__ half2 mul1_2(uint32_t s0, uint32_t s1) {
  uint32_t x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
  uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
  uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
  half2 h = __halves2half2(__ushort_as_half(static_cast<uint16_t>(sum0)),
                           __ushort_as_half(static_cast<uint16_t>(sum1)));
  return __hfma2(h, __half2half2(__ushort_as_half(0x1eee)),
                 __half2half2(__ushort_as_half(0xc931)));
}
// 128-point Walsh-Hadamard (Sylvester order) in registers: one warp per
// 128-chunk, lane l holds elements 4l .. 4l+3.
__device__ __forceinline__ void fwht128(float (&v)[4]) {
  int lane = threadIdx.x & 31;
  float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
  v[0] = a + c;
  v[1] = b + d;
  v[2] = a - c;
  v[3] = b - d;
#pragma unroll
  for (int dl = 1; dl < 32; dl <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float o = __shfl_xor_sync(0xffffffffu, v[i], dl);
      v[i] = (lane & dl) ? o - v[i] : v[i] + o;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;  // 1 / sqrt(128)
}

__device__ __forceinline__ void load4h(const half* p, float (&v)[4]) {
  uint2 r = *reinterpret_cast<const uint2*>(p);
  float2 f0 = __half22float2(*reinterpret_cast<half2*>(&r.x));
  float2 f1 = __half22float2(*reinterpret_cast<half2*>(&r.y));
  v[0] = f0.x;
  v[1] = f0.y;
  v[2] = f1.x;
  v[3] = f1.y;
}

__device__ __forceinline__ void store4h(half* p, const float (&v)[4]) {
  half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
  uint2 r;
  r.x = *reinterpret_cast<uint32_t*>(&h0);
  r.y = *reinterpret_cast<uint32_t*>(&h1);
  *reinterpret_cast<uint2*>(p) = r;
}

// Element offset of this lane's 4 values; each warp owns one 128-chunk. Widths
// are multiples of 128, so `offset >= width` is warp-uniform and a warp past the
// end exits whole (no shuffle with missing lanes).
__device__ __forceinline__ int glue_offset() {
  return (blockIdx.x * kGlueWarps + (threadIdx.x >> 5)) * 128 +
         (threadIdx.x & 31) * 4;
}

__host__ __device__ constexpr int glue_blocks(int width) {
  return (width / 128 + kGlueWarps - 1) / kGlueWarps;
}

__global__ void transform(const Piece* part, const half* x, const half* scale,
                          half* result) {
  int o = glue_offset();
  for (int r = blockIdx.y; r < part->hits; r += gridDim.y) {
    float v[4], g[4];
    load4h(x + (part->route[r]/TOP) * H + o, v);
    load4h(scale + part->expert[r] * PITCH + o, g);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= g[i];
    fwht128(v);
    store4h(result + r * H + o, v);
  }
}

// Retain the base kernel, including the runtime limit and split argument.
// Specializing its final FWHT changed compiler contraction on SM70.
__global__ void exl3_mid_kernel(const float* __restrict__ yg,
                                const float* __restrict__ yu,
                                const int* __restrict__ eid,
                                const half* __restrict__ svh_g,
                                const half* __restrict__ svh_u,
                                const half* __restrict__ suh_d,
                                half* __restrict__ out, int n, float limit,
                                int ksplit, int split_rows) {
  int s = blockIdx.y;
  if (eid[s] < 0) return;
  int o = glue_offset();
  if (o >= n) return;
  int64_t e = static_cast<int64_t>(eid[s]) * PITCH + o;
  float g[4] = {0.f, 0.f, 0.f, 0.f}, u[4] = {0.f, 0.f, 0.f, 0.f}, sg[4], su[4], sd[4];
  for (int z = 0; z < ksplit; ++z) {  // split-K partials, fixed order
    const int64_t r = (static_cast<int64_t>(z) * split_rows + s) * n + o;
    float4 a = *reinterpret_cast<const float4*>(yg + r);
    float4 b = *reinterpret_cast<const float4*>(yu + r);
    g[0] += a.x;
    g[1] += a.y;
    g[2] += a.z;
    g[3] += a.w;
    u[0] += b.x;
    u[1] += b.y;
    u[2] += b.z;
    u[3] += b.w;
  }
  fwht128(g);
  fwht128(u);
  load4h(svh_g + e, sg);
  load4h(svh_u + e, su);
  load4h(suh_d + e, sd);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float gg = g[i] * sg[i], uu = u[i] * su[i];
    if (limit > 0.f) {  // clamped SwiGLU (DeepSeek-V4.1: gate <= limit, |up| <= limit)
      gg = fminf(gg, limit);
      uu = fminf(fmaxf(uu, -limit), limit);
    }
    g[i] = gg / (1.f + __expf(-gg)) * uu * sd[i];
  }
  fwht128(g);
  store4h(out + static_cast<int64_t>(s) * n + o, g);
}

__global__ void finish(const Plan* plan, int p, const float* down,
                       const float* prob, const half* sv, half* result) {
  int o = glue_offset();
  for (int t = plan->first[p] + blockIdx.y; t < plan->first[p+1]; t += gridDim.y) {
    float acc[4] = {};
    for (int j = 0; j < TOP; ++j) {
      int s = t * TOP + j, r = plan->inverse[s];
      if (r < 0) continue;
      float4 a = *reinterpret_cast<const float4*>(down + r*H + o);
      float v[4] = {0.f+a.x, 0.f+a.y, 0.f+a.z, 0.f+a.w}, scale[4];
      fwht128(v);
      load4h(sv + plan->part[p].expert[r]*PITCH + o, scale);
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] += prob[s] * v[i] * scale[i];
    }
    store4h(result + t*H + o, acc);
  }
}

// One lane needs the previous word and B contiguous words from one half
// of a 32-column strip. The first column wraps inside its own 16x16 tile.
// Use the decode kernel's end-aligned form of the four-state window. The last state
// always ends within the B words, including shifts of exactly 32 bits.
template<int B>
struct Codes {
  uint32_t w[B+1];

  __device__ __forceinline__ void fetch(const uint32_t* src, int t, int row) {
    const uint32_t* base = src + t * 8 * B;
    const uint32_t* p = base + row * B;
    w[0] = __ldg(base + (row ? row*B-1 : 8*B-1));
    if constexpr (B == 4) {
      uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
      w[1] = v.x; w[2] = v.y; w[3] = v.z; w[4] = v.w;
    } else if constexpr (B == 2) {
      uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
      w[1] = v.x; w[2] = v.y;
    } else {
#pragma unroll
      for (int i=0; i<B; ++i) w[i+1] = __ldg(p + i);
    }
  }

  template<int U>
  __device__ __forceinline__ void unpack(int high, uint32_t (&b)[2]) const {
    constexpr int last = (U*8+4)*B, upper = last+4*B;
    constexpr int l = (last-1)/32, h = (upper-1)/32;
    uint32_t v = __funnelshift_lc(high ? w[h+1] : w[l+1], high ? w[h] : w[l],
                                   high ? upper-32*h : last-32*l);
#pragma unroll
    for (int i=0; i<2; ++i) {
      half2 r = mul1_2((v >> ((3-2*i)*B)) & 65535u, (v >> ((2-2*i)*B)) & 65535u);
      b[i] = *reinterpret_cast<const uint32_t*>(&r);
    }
  }
};

// Double-buffer K=32. All four warps use one input panel and own disjoint
// columns. A lane decodes its column once for up to eight groups of eight.
// No barrier depends on the length of the final panel.
template<int B>
__device__ __forceinline__ void panel(const uint32_t* tr, const half* x,
                                      float* out, int rows, int k, int n,
                                      uint4 (&a)[2][Tile][5]) {
  int tid = threadIdx.x, lane = tid & 31;
  int row = (lane & 3) + (lane >> 4)*4;
  int column = blockIdx.x * 128 + (tid >> 5)*32;
  int t = (lane >> 3) & 1, high = (lane >> 2) & 1;
  tr += (column/32) * k * B;
  constexpr int Groups = Tile/8;
  float sum[Groups][8] = {};
  Codes<B> codes[2];
  uint4 act[2];
  const uint4* src = reinterpret_cast<const uint4*>(x) + (tid&3);
  auto fetch = [&](int step) {
#pragma unroll
    for (int u=0; u<2; ++u) {
      codes[u].fetch(tr + (2*step+u)*16*B, t, row);
      int r = (tid>>2) + u*32;
      if (r < rows) act[u] = __ldg(src + r*(k/8) + step*4);
    }
  };
  fetch(0);
#pragma unroll 1
  for (int step=0; step<k/32; ++step) {
    int buf = step & 1;
#pragma unroll
    for (int u=0; u<2; ++u) {
      int r = (tid>>2) + u*32;
      a[buf][r][tid & 3] = r < rows ? act[u] : make_uint4(0,0,0,0);
    }
    __syncthreads();
    Codes<B> cur[2] = {codes[0],codes[1]};
    if (step+1 < k/32) fetch(step+1);
#pragma unroll
    for (int u=0; u<2; ++u) {
      uint32_t b[4][2];
      cur[u].template unpack<0>(high,b[0]);
      cur[u].template unpack<1>(high,b[1]);
      cur[u].template unpack<2>(high,b[2]);
      cur[u].template unpack<3>(high,b[3]);
#pragma unroll
      for (int g=0; g<Groups; ++g) {
        if (8*g < rows) {
          const uint4 l = a[buf][8*g+row][2*u], h = a[buf][8*g+row][2*u+1];
          const uint32_t av[4][2] = {{l.x,h.x},{l.y,h.y},{l.z,h.z},{l.w,h.w}};
#pragma unroll
          for (int j=0; j<4; ++j) mma884(sum[g], av[j], b[j]);
        }
      }
    }
  }
#pragma unroll
  for (int g=0; g<Groups; ++g) {
#pragma unroll
    for (int i=0; i<8; i+=2) {
      int r = 8*g + (lane & 1) + (i & 2) + (lane >> 4)*4;
      int c = column + 8*((lane>>2)&3) + (i & 4) + (lane & 2);
      if (r < rows)
        *reinterpret_cast<float2*>(out + r*n + c) = make_float2(sum[g][i], sum[g][i+1]);
    }
  }
}

__global__ void __launch_bounds__(128,3) project(
    const Piece* part, const uint32_t* tr, const int64_t* offsets, const int* bits,
    const half* x, float* y, int k, int n) {
  if (blockIdx.y >= part->ntiles) return;
  int4 tile = part->tiles[blockIdx.y];
  __shared__ uint4 a[2][Tile][5];
  tr += offsets[tile.x];
  x += tile.y * k;
  y += tile.y * n;
  switch (bits[tile.x]) {
    case 2: panel<2>(tr,x,y,tile.z,k,n,a); break;
    case 3: panel<3>(tr,x,y,tile.z,k,n,a); break;
    case 4: panel<4>(tr,x,y,tile.z,k,n,a); break;
    case 5: panel<5>(tr,x,y,tile.z,k,n,a); break;
    default: asm volatile("trap;");
  }
}

}  // namespace

extern "C" int exl3_run(cudaStream_t stream, const uint32_t* tr, const half* scales,
                        const int64_t* off, const int* bits, const int* local,
                        const half* x, const int* ids, const float* weights,
                        half* out, uint8_t* scratch, int capacity, int tokens) {
  if (tokens < 7 || tokens > MaxRows || capacity < 24 || capacity > 1024)
    return cudaErrorInvalidValue;
  auto* plan = reinterpret_cast<Plan*>(scratch);
  // Reduced-capacity probes can use smaller batches with the same plan.
  int limit = capacity >= 192 ? 4 * capacity : capacity;
  for (int start = 0; start < tokens; start += limit) {
    int n = min(limit,tokens-start);
    int space = min(n*TOP,9*capacity);
    int stride = n*TOP <= space ? n*TOP : space - Bucket*TOP;
    int pieces = (n*TOP + stride - 1) / stride;
    if (pieces > Pieces) return cudaErrorInvalidValue;
    int tiles = min(space,E + (space-1)/Tile);
    group_rows<<<1,256,0,stream>>>(ids+start*TOP,local,n,stride,pieces,space,plan);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
    half* input = reinterpret_cast<half*>(scratch + IndexBytes);
    float* gate = reinterpret_cast<float*>(input + space*H);
    float* up = gate + space*I;
    half* mid = input;
    float* down = reinterpret_cast<float*>(mid + space*I);
    for (int p=0; p<pieces; ++p) {
      Piece* piece = &plan->part[p];
      for (int j=0; j<2; ++j) {
        transform<<<dim3(glue_blocks(H),min(space,512)),128,0,stream>>>(
            piece,x+start*H,scales+j*E*PITCH,input);
        project<<<dim3(I/128,tiles),128,0,stream>>>(
            piece,tr,off+j*E,bits,input,j?up:gate,H,I);
      }
      exl3_mid_kernel<<<dim3(glue_blocks(I),space),128,0,stream>>>(
          gate,up,piece->expert,scales+H,scales+E*PITCH+H,scales+2*E*PITCH,
          mid,I,10.f,1,space);
      project<<<dim3(H/128,tiles),128,0,stream>>>(
          piece,tr,off+2*E,bits+E,mid,down,I,H);
      finish<<<dim3(glue_blocks(H),min(n,512)),128,0,stream>>>(
          plan,p,down,weights+start*TOP,scales+2*E*PITCH+I,out+start*H);
      if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
    }
  }
  return cudaSuccess;
}
