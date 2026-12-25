// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
// dmv13_x for M = 1..24 rows (several requests),
// each row's output bit-identical to dmv13_x on that row's request alone.
//
// dmv13_x (gguf_dmv13_x.cuh) runs the M <= 8 tokens as the 8 rows of the
// m8n8k4 A operand: per (token, output row) one fp32 HMMA chain over the K
// steps of the warp's K slots, then the K-slot sum k = 0..KW-1 and the split
// sum p = 0..7, rounded once to fp16. Nothing in that chain involves another
// token. dmv_xb keeps every one of those statements and runs CH = ceil(M / 8)
// chunks of 8 tokens per decoded weight step: chunk ch has its own
// accumulator chain acc[ch] (same mma order as dmv_x), so the weights are
// read and decoded once for all M rows. ACC = 1 only (the deployed config).
//
// Differences from dmv_x (scheduling only): x fragments are read with __ldg
// straight from global/L1 instead of a two-slot shared staging buffer (24
// rows of staging would need 96 KiB per CTA at KW = 8); the K-slot reduction
// buffer is reused per chunk; split-K partials are stored per chunk.
//
// Bit identity with dmv_x requires the same (warps, split) per projection
// (dense_tm default_config) and position independence of the m8n8k4 result
// for a token row (checked on hardware by kcamp_conc/dense_check.py, not
// assumed). Include after gguf_dmv13_x.cuh in the same translation unit.

namespace {

constexpr int kXbMaxM = 24, kXbMaxCh = 3;

template <int FMT, int KW, int CH>
__device__ __forceinline__ void xb_body(const XSeg& sg, int t, int kslot,
                                        int g0, int g1, int G,
                                        const half* __restrict__ x, int ldx,
                                        int M, float (&acc)[CH][8]) {
  const int lane = threadIdx.x % 32;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  XLd<FMT> A;
  int g = g0 + kslot;
  if (g >= g1) return;
  x_load<FMT>(A, sg, t, g, G, lane);
  while (true) {
    XLd<FMT> B;
    const int gn = g + KW;
    const bool more = gn < g1;
    if (more) x_load<FMT>(B, sg, t, gn, G, lane);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      uint32_t hw[16];
      x_decode<FMT>(A, st, hw);
#pragma unroll
      for (int ch = 0; ch < CH; ++ch) {
        const int row = ch * 8 + r;
        uint4 xa[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          xa[j] = row < M ? __ldg(reinterpret_cast<const uint4*>(
                                x + int64_t(row) * ldx + g * 128 +
                                (st * 4 + j) * 8))
                          : make_uint4(0, 0, 0, 0);
        float (&a)[8] = acc[ch];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          x_mma(a, xa[j].x, xa[j].y, hw[4 * j], hw[4 * j + 1]);
          x_mma(a, xa[j].z, xa[j].w, hw[4 * j + 2], hw[4 * j + 3]);
        }
      }
    }
    if (!more) break;
    A = B;
    g = gn;
  }
}

// x_write for chunk ch (tokens 8 ch .. 8 ch + 7).
__device__ __forceinline__ void xb_write(const XSeg& sg, int t, int v,
                                         float val, int M, int ch) {
  const int lv = v >> 3, i = v & 7;
  const int token =
      ch * 8 + ((i & 2) | ((lv & 16) ? 4 : 0) | (lv & 1));
  const int col = (i & 1) | (((lv >> 1) & 1) << 1) | ((i >> 2) << 2);
  const int row = t * 32 + ((lv >> 2) & 3) * 8 + col;
  if (token < M && row < sg.n)
    sg.out[token * sg.out_ld + row] = __float2half_rn(val);
}

template <int KW, int FMT, int CH>
__global__ void __launch_bounds__(32 * KW)
    dmv_xb(XSegs segs, const half* __restrict__ x, int ldx, int M, int G,
           int split, float* __restrict__ ws, int* __restrict__ cnt,
           int tiles) {
  __shared__ float red[KW * 256];
  __shared__ int last;
  const int tg = blockIdx.x, sp = blockIdx.y;
  int si = 0;
#pragma unroll
  for (int i = 1; i < kXMaxSeg; ++i)
    if (i < segs.nseg && tg >= segs.s[i].tile0) si = i;
  const XSeg& sg = segs.s[si];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int t = tg - sg.tile0;
  const int gps = (G + split - 1) / split;
  const int g0 = min(G, sp * gps), g1 = min(G, g0 + gps);
  float acc[CH][8] = {};
  xb_body<FMT, KW, CH>(sg, t, warp, g0, g1, G, x + sg.x_off, ldx, M, acc);
#pragma unroll
  for (int ch = 0; ch < CH; ++ch) {
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e) red[warp * 256 + lane * 8 + e] = acc[ch][e];
    __syncthreads();
    for (int v = threadIdx.x; v < 256; v += 32 * KW) {
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < KW; ++k) s += red[k * 256 + v];
      if (split == 1)
        xb_write(sg, t, v, s, M, ch);
      else
        __stcg(ws + ((static_cast<size_t>(ch) * tiles + tg) * split + sp) * 256 +
                   v,
               s);
    }
  }
  if (split == 1) return;
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(cnt + tg, 1) == split - 1;
    if (last) __threadfence();
  }
  __syncthreads();
  if (!last) return;
#pragma unroll
  for (int ch = 0; ch < CH; ++ch)
    for (int v = threadIdx.x; v < 256; v += 32 * KW) {
      float pv[8];
#pragma unroll
      for (int p = 0; p < 8; ++p)
        pv[p] = p < split ? __ldcg(ws + ((static_cast<size_t>(ch) * tiles + tg) *
                                             split +
                                         p) *
                                            256 +
                                        v)
                          : 0.f;
      float s = 0.f;
#pragma unroll
      for (int p = 0; p < 8; ++p) s += pv[p];
      xb_write(sg, t, v, s, M, ch);
    }
  if (threadIdx.x == 0) cnt[tg] = 0;
}

// Chunk-parallel form : blockIdx.z = chunk of 8 rows,
// each CTA one chunk with the CH = 1 body (dmv_x's chain for those rows), so
// a launch with few tiles (split 1, warps 4: e.g. qkv's 56 tiles) fills the
// SMs. Weights are read once per chunk (the repeats mostly from L2).
// Split-K partials and counters are per (chunk, tile).
template <int KW, int FMT>
__global__ void __launch_bounds__(32 * KW)
    dmv_xbz(XSegs segs, const half* __restrict__ x, int ldx, int M, int G,
            int split, float* __restrict__ ws, int* __restrict__ cnt,
            int tiles) {
  __shared__ float red[KW * 256];
  __shared__ int last;
  const int tg = blockIdx.x, sp = blockIdx.y, ch = blockIdx.z;
  int si = 0;
#pragma unroll
  for (int i = 1; i < kXMaxSeg; ++i)
    if (i < segs.nseg && tg >= segs.s[i].tile0) si = i;
  const XSeg& sg = segs.s[si];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int t = tg - sg.tile0;
  const int gps = (G + split - 1) / split;
  const int g0 = min(G, sp * gps), g1 = min(G, g0 + gps);
  float acc[1][8] = {};
  xb_body<FMT, KW, 1>(sg, t, warp, g0, g1, G,
                      x + sg.x_off + int64_t(ch) * 8 * ldx, ldx, M - ch * 8,
                      acc);
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 8; ++e) red[warp * 256 + lane * 8 + e] = acc[0][e];
  __syncthreads();
  for (int v = threadIdx.x; v < 256; v += 32 * KW) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < KW; ++k) s += red[k * 256 + v];
    if (split == 1)
      xb_write(sg, t, v, s, M, ch);
    else
      __stcg(ws + ((static_cast<size_t>(ch) * tiles + tg) * split + sp) * 256 + v,
             s);
  }
  if (split == 1) return;
  int* c = cnt + ch * tiles + tg;
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(c, 1) == split - 1;
    if (last) __threadfence();
  }
  __syncthreads();
  if (!last) return;
  for (int v = threadIdx.x; v < 256; v += 32 * KW) {
    float pv[8];
#pragma unroll
    for (int p = 0; p < 8; ++p)
      pv[p] = p < split ? __ldcg(ws + ((static_cast<size_t>(ch) * tiles + tg) *
                                           split +
                                       p) *
                                          256 +
                                      v)
                        : 0.f;
    float s = 0.f;
#pragma unroll
    for (int p = 0; p < 8; ++p) s += pv[p];
    xb_write(sg, t, v, s, M, ch);
  }
  if (threadIdx.x == 0) *c = 0;
}

}  // namespace

// dmv13_x_run's contract for M = 1..24 rows (ACC 1, no probe); ws must hold
// ceil(M / 8) x tiles x split x 256 floats, cnt ceil(M / 8) x tiles ints.
// Schedule (bytes identical either way): chunk-parallel dmv_xbz when the
// launch is small - warps 4 and tiles x chunks <= 320 (measured on a V100, layers
// 10/30: qkv 56 tiles 1.22-1.35x, wo_b 160 tiles at 2 chunks 1.07-1.12x;
// q_b 256 tiles and the warps-8 roles were slower) - else dmv_xb.
// zgrid forces dmv_xbz (sanitizer coverage).
inline void dmv13_xb_run(torch::Tensor x, std::vector<torch::Tensor> codes,
                         std::vector<torch::Tensor> high,
                         std::vector<torch::Tensor> scale,
                         std::vector<torch::Tensor> out,
                         std::vector<int64_t> x_off, int64_t fmt, int64_t K,
                         int64_t split, int64_t warps, torch::Tensor ws,
                         torch::Tensor cnt, bool zgrid = false) {
  const int nseg = static_cast<int>(codes.size());
  TORCH_CHECK(nseg >= 1 && nseg <= kXMaxSeg && high.size() == codes.size() &&
                  scale.size() == codes.size() && out.size() == codes.size() &&
                  x_off.size() == codes.size(),
              "dmv13_xb: 1..4 segments with codes/high/scale/out/x_off each");
  TORCH_CHECK(fmt == kXQ5K || fmt == kXQ8, "dmv13_xb: Q5_K or Q8_0 only");
  TORCH_CHECK(K > 0 && K % 128 == 0, "dmv13_xb: K must be a multiple of 128");
  TORCH_CHECK(split >= 1 && split <= 8, "dmv13_xb: split 1..8");
  TORCH_CHECK(x.scalar_type() == torch::kHalf && x.dim() == 2 &&
                  x.stride(1) == 1 && x.size(0) >= 1 && x.size(0) <= kXbMaxM,
              "dmv13_xb: x must be FP16 [1..24, *] with unit column stride");
  const int M = static_cast<int>(x.size(0));
  const int CH = (M + 7) / 8;
  const int ldx = static_cast<int>(x.stride(0));
  const int G = static_cast<int>(K / 128);
  TORCH_CHECK(
      ldx % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
      "dmv13_xb: x rows must be 16-byte aligned");
  const int cw = fmt == kXQ8 ? 2 : 1;
  constexpr int kXbzMaxWarpTiles = 320;
  XSegs segs{};
  segs.nseg = nseg;
  int tiles = 0;
  for (int i = 0; i < nseg; ++i) {
    XSeg& s = segs.s[i];
    const int64_t n = out[i].size(1);
    const int64_t t = (n + 31) / 32;
    TORCH_CHECK(out[i].scalar_type() == torch::kHalf && out[i].dim() == 2 &&
                    out[i].size(0) == M && out[i].stride(1) == 1,
                "dmv13_xb: out views must be FP16 [M, n] with unit stride");
    TORCH_CHECK(x_off[i] >= 0 && x_off[i] % 8 == 0 && x_off[i] + K <= x.size(1),
                "dmv13_xb: x_off out of range or misaligned");
    TORCH_CHECK(codes[i].nbytes() >= static_cast<size_t>(t) * G * 2048 * cw &&
                    scale[i].nbytes() >= static_cast<size_t>(t) * G * 512 &&
                    (fmt != kXQ5K ||
                     high[i].nbytes() >= static_cast<size_t>(t) * G * 512),
                "dmv13_xb: planes too small for n and K");
    s.codes = reinterpret_cast<const uint4*>(codes[i].data_ptr());
    s.high = fmt == kXQ5K ? reinterpret_cast<const uint4*>(high[i].data_ptr())
                          : nullptr;
    s.scale = reinterpret_cast<const uint4*>(scale[i].data_ptr());
    s.out = reinterpret_cast<half*>(out[i].data_ptr());
    s.out_ld = out[i].stride(0);
    s.x_off = x_off[i];
    s.n = static_cast<int>(n);
    s.tile0 = tiles;
    tiles += static_cast<int>(t);
  }
  TORCH_CHECK(
      split == 1 ||
          (ws.scalar_type() == torch::kFloat &&
           ws.numel() >= static_cast<int64_t>(CH) * tiles * split * 256 &&
           cnt.scalar_type() == torch::kInt &&
           cnt.numel() >= static_cast<int64_t>(CH) * tiles),
      "dmv13_xb: workspace/counters too small for chunks x tiles x split");
  auto st = at::cuda::getCurrentCUDAStream();
  const half* xp = reinterpret_cast<const half*>(x.data_ptr());
  float* wsp = split > 1 ? ws.data_ptr<float>() : nullptr;
  int* cp = split > 1 ? cnt.data_ptr<int>() : nullptr;
  if (zgrid || (CH > 1 && warps == 4 && tiles * CH <= kXbzMaxWarpTiles)) {
#define DMVXBZ_GO(KWV, F)                                                     \
  if (warps == KWV && fmt == F) {                                            \
    dmv_xbz<KWV, F><<<dim3(tiles, split, CH), 32 * KWV, 0, st>>>(            \
        segs, xp, ldx, M, G, static_cast<int>(split), wsp, cp, tiles);       \
    const cudaError_t e = cudaGetLastError();                                \
    TORCH_CHECK(e == cudaSuccess, "dmv13_xb launch: ", cudaGetErrorString(e)); \
    return;                                                                  \
  }
    DMVXBZ_GO(2, kXQ5K);
    DMVXBZ_GO(2, kXQ8);
    DMVXBZ_GO(4, kXQ5K);
    DMVXBZ_GO(4, kXQ8);
    DMVXBZ_GO(8, kXQ5K);
    DMVXBZ_GO(8, kXQ8);
#undef DMVXBZ_GO
    TORCH_CHECK(false, "dmv13_xb: warps must be 2, 4 or 8");
  }
#define DMVXB_GO(KWV, F, C)                                                  \
  if (warps == KWV && fmt == F && CH == C) {                                 \
    dmv_xb<KWV, F, C><<<dim3(tiles, split), 32 * KWV, 0, st>>>(              \
        segs, xp, ldx, M, G, static_cast<int>(split), wsp, cp, tiles);       \
    const cudaError_t e = cudaGetLastError();                                \
    TORCH_CHECK(e == cudaSuccess, "dmv13_xb launch: ", cudaGetErrorString(e)); \
    return;                                                                  \
  }
#define DMVXB_W(KWV)          \
  DMVXB_GO(KWV, kXQ5K, 1);    \
  DMVXB_GO(KWV, kXQ5K, 2);    \
  DMVXB_GO(KWV, kXQ5K, 3);    \
  DMVXB_GO(KWV, kXQ8, 1);     \
  DMVXB_GO(KWV, kXQ8, 2);     \
  DMVXB_GO(KWV, kXQ8, 3);
  DMVXB_W(2);
  DMVXB_W(4);
  DMVXB_W(8);
#undef DMVXB_W
#undef DMVXB_GO
  TORCH_CHECK(false, "dmv13_xb: warps must be 2, 4 or 8");
}
