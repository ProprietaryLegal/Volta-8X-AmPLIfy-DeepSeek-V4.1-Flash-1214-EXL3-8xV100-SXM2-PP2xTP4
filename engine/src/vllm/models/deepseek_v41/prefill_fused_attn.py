# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_PREFILL_FUSED_ATTN: one fused CUDA kernel per layer for prefill
sparse attention.

The kernel is philbert440/deepseek-v4.1-v100 ``csrc/ds41_sparse_prefill_sm70.cu``
(Apache-2.0, upstream 23cec6a9fc, unmodified), prebuilt for sm_70 and imported
by path from ``VLLM_V41_PREFILL_FUSED_SO``. One CTA per (query, 16 heads) reads
its window rows (FP16) and compressed rows (packed FP4 E2M1 x E4M3/16, 288 B,
the same record as ``kv_pack.unpack_c_row``) by row id, with WMMA QK / PV, FP32
online softmax and the sink in the denominator. It replaces the per-64-token
gather -> [64, 640, 512] FP16 tile -> bmm -> sink softmax -> bmm passes of
``attend_paged_latents`` for the two production prefill layouts:

- ring window only (layers without a compressed source);
- ring window + packed store (hot ring) compressed rows.

This module only builds the row ids. Window ids address ``cat(ring, values)``:
position ``at`` of the 128-row window is ``values[at - start]`` inside this
forward (``start`` = ``positions[0]``) and ``ring[at % RING]`` before it, as
``_gather_attention_ring`` / ``_gather_attention_packed``. Compressed ids are
the top-k indices (valid when ``0 <= index < (position + 1) // ratio``)
addressing the hot ring at ``index % hot_rows``. That needs every row in the
hot ring: index < (position + 1) // ratio <= max_len // ratio, so the rule is
max_len // ratio <= hot_rows (true when ``max_model_len <=
VLLM_V41_KV_HOT_POSITIONS``); ``check_store`` refuses otherwise. The store's
staging buffer is NOT the test: host rows are max_len // ratio + 1, so the
production store keeps a 1-row staging buffer that no index can reach.
Invalid query rows get all ids -1 (output 0, as the gather path).

Numerics (build version 2): VLLM_V41_PREFILL_FUSED_MODE
selects the kernel's softmax form. 2 (default) = production rounding: two passes,
normalised P = exp(s - m) / l rounded to FP16 once, FP32 P.V, FP16 out, as
``attention_ops._attend_fused`` (only FP32 summation order differs). 0 = the
upstream online softmax with P as FP16 hi + lo (closer to exact arithmetic,
further from production: near-tie tokens change). 1 = online
with P FP16. VLLM_V41_PREFILL_FUSED_FLAVOR (0..3) picks exp/div lowering (bit 0
ex2.approx, bit 1 div.full, as Triton). Default off; knob on and a missing .so raise.

Mode 3 (build version 3) = BITWISE production. Measured on a V100: production's cuBLAS QK and PV
are each ONE sequential HMMA chain (k ascending from a zero accumulator), and modes 0..2 split QK over 4 warps x 128
dims, which is what moves the scores (only ~20% bit-equal). Mode 3 runs, per slice of SLICE3 tokens, the kernel's
fwd_qk (a 4-warp pipeline that hands the FP32 accumulator from warp to warp, so each score is one chain over
k = 0..511), then production's own Triton ``attention_ops._sink_softmax`` with production's arguments, then the
kernel's fwd_pv (sequential over all W key slots, dead slots +0, FP16 round-to-nearest). FLAVOR is unused there.
Production's passes are 64 tokens; cuBLAS picks a different kernel (another reduction order) for some LAST-pass
sizes (measured: n = 1 for QK and PV at W 640 and 128, n <= 17 for PV at W 128). So mode 3 runs the
fused kernels on the whole 64-token passes only and the final partial pass (T mod 64 tokens, if any) through
production's own per-pass code (_production_pass: the same gather, torch.bmm, sink softmax, torch.bmm calls).
The optional LAST60 path includes a 60-token final pass in the preceding slice on 4092-row, width-640
packed chunks. That shape follows the same accumulation order as a 64-token pass.
"""

from __future__ import annotations

import importlib.util
import os
from types import ModuleType

import torch

import vllm.envs as envs

_HOT_TAIL = envs.VLLM_V41_ATTN_HOT_TAIL
_PREFILL_IDS = envs.VLLM_V41_ATTN_PREFILL_IDS
_PACKED_PREFILL = envs.VLLM_V41_ATTN_PACKED_PREFILL
_LAST60 = envs.VLLM_V41_ATTN_LAST60
_WARP_PASS = envs.VLLM_V41_ATTN_WARP_PASS
_BANKS = envs.VLLM_V41_ATTN_BANKS
KNOB = "VLLM_V41_PREFILL_FUSED_ATTN"
SO_KNOB = "VLLM_V41_PREFILL_FUSED_SO"
ENABLED = os.environ.get(KNOB, "0") == "1"
MIN_TOKENS = 17  # decode / draft-verify shapes keep the gather path
MODE = int(os.environ.get("VLLM_V41_PREFILL_FUSED_MODE", "2"))
FLAVOR = int(os.environ.get("VLLM_V41_PREFILL_FUSED_FLAVOR", "3"))
if MODE not in (0, 1, 2, 3) or FLAVOR not in (0, 1, 2, 3):
    raise ValueError("VLLM_V41_PREFILL_FUSED_MODE must be 0..3 and VLLM_V41_PREFILL_FUSED_FLAVOR 0..3")
SLICE3 = 1024  # mode 3 tokens per qk / softmax / pv slice: FP32 scores 42 MB + FP16 P 21 MB at W 640, H 16
PACKED_ROW = 288
_EXT: list[ModuleType] = []


def extension() -> ModuleType:
    if _EXT:
        return _EXT[0]
    path = os.environ.get(SO_KNOB, "")
    if not os.path.isfile(path):
        raise ImportError(f"{KNOB}=1 requires {SO_KNOB} to name the built .so (got {path!r})")
    spec = importlib.util.spec_from_file_location("ds41_sparse_prefill", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if getattr(module, "version", None) not in ((2, 3) if MODE < 3 else (3,)) or module.latent_dim != 512:
        raise ImportError(f"{path}: unexpected ds41_sparse_prefill build")
    _EXT.append(module)
    # Activation line, once per worker.
    print(f"V4.1 prefill fused attention active ({path}; mode {MODE} flavor {FLAVOR})", flush=True)
    return module


def check_store(store, source) -> None:
    """Every compressed index a request can address must sit in the hot ring."""
    reach = store.max_len // store.sources[source]
    if reach > store.hot_rows[source]:
        raise ValueError(
            f"{KNOB}=1 requires max_model_len <= VLLM_V41_KV_HOT_POSITIONS "
            f"(source {source}: {reach} addressable rows, hot ring {store.hot_rows[source]})"
        )


def applies(q: torch.Tensor, ring: bool, compressed: bool, packed) -> bool:
    """The layouts this path covers (dispatch rule, not a fallback)."""
    return (
        ENABLED
        and q.shape[0] >= MIN_TOKENS
        and q.shape[1] % 16 == 0
        and ring
        and (packed is not None or not compressed)
        and not torch.cuda.is_current_stream_capturing()
    )


def window_ids(positions, valid, tokens_in_ring: int, window: int) -> torch.Tensor:
    """[T, window] int64 ids into cat(ring[tokens_in_ring], values[T])."""
    positions = positions.to(torch.int64)
    start = positions[:1]
    at = positions[:, None] - window + 1 + torch.arange(window, device=positions.device)
    inside = at >= start
    ids = torch.where(inside, at - start + tokens_in_ring, at.remainder(tokens_in_ring))
    keep = (at >= 0) & valid[:, None]
    return torch.where(keep, ids, -1)


def dead_window(positions: torch.Tensor, floor: int, window: int) -> torch.Tensor | None:
    """VLLM_V41_LAST_ROWS: which window slots of the first rows lie at positions below ``floor``, the first
    position that may be read. No row from the ``window``-th on reaches below it: the chunk starts there or
    behind it. None: there is nothing to leave out."""
    if not floor or not len(positions):
        return None
    first = positions[: window - 1].to(torch.int64)
    return first[:, None] - window + 1 + torch.arange(window, device=positions.device) < floor


def compressed_ids(positions, valid, topk, ratio: int, hot_rows: int) -> torch.Tensor:
    """[T, K] int64 ids into the hot ring."""
    index = topk.to(torch.int64)
    limit = (positions.to(torch.int64) + 1) // ratio
    keep = (index >= 0) & (index < limit[:, None]) & valid[:, None]
    return torch.where(keep, index.remainder(hot_rows), -1)


def attend(
    q,
    positions,
    valid,
    attn_sink,
    *,
    window_ring,
    window_values,
    ring_rows: int,
    window: int,
    ratio: int,
    topk,
    packed,
    mode: int = MODE,
    flavor: int = FLAVOR,
    floor: int = 0,
    over_query: bool = False,
) -> torch.Tensor:
    if over_query and mode != 3:
        raise ValueError("only mode 3 has read a slice's query before it writes the answer")
    ext = extension()
    tokens = q.shape[0]
    if window_values.shape != (tokens, 512) or window_values.dtype != torch.float16:
        raise ValueError("window values must be FP16 [T, 512]")
    if window_ring.shape != (ring_rows, 512):
        raise ValueError("window ring must be [RING, 512]")
    direct = mode == 3 and packed is not None and window == 128 and topk.shape[1] == 512
    unused = None
    if packed is not None:
        store, source = packed
        check_store(store, source)
        hot = store.hot[source]
        if hot.dtype != torch.uint8 or hot.shape[1] != PACKED_ROW:
            raise ValueError("packed hot ring must be uint8 [rows, 288]")
        if direct and (_HOT_TAIL or _PREFILL_IDS):
            if ring_rows != 256 or store.hot_rows[source] != hot.shape[0]:
                raise ValueError("Incompatible resident attention rings")
            from vllm.model_executor.kernels import v41astra

            v41astra.load()
            # For short prompts no whole pass uses the concatenated rows or IDs.
            if _HOT_TAIL and tokens < PASS:
                from vllm.models.deepseek_v41 import attention_ops as ops

                if not ops._ATTN_FUSED:
                    raise ValueError("mode 3 requires VLLM_V41_ATTN_FUSED")
                query = q.contiguous()
                output = query if over_query else torch.empty_like(query)
                _production_pass(0, query, positions, valid, attn_sink, window_ring, window_values,
                                 window, ratio, topk, packed, output, floor)
                return output
    rows = torch.cat([window_ring, window_values])
    if direct and _PREFILL_IDS:
        widx = torch.empty((tokens, 128), device=q.device, dtype=torch.int64)
        cidx = torch.empty((tokens, 512), device=q.device, dtype=torch.int64)
        unused = torch.empty((tokens, 640), device=q.device, dtype=torch.bool)
        torch.ops.v41astra.setup_indices(
            positions, valid, topk, widx, cidx, unused, hot.shape[0], ratio,
        )
    else:
        widx = window_ids(positions, valid, ring_rows, window)
        if packed is not None:
            cidx = compressed_ids(positions, valid, topk, ratio, store.hot_rows[source])
        else:
            hot = rows.new_empty((0, PACKED_ROW), dtype=torch.uint8)
            cidx = widx.new_empty((tokens, 0))
    dead = dead_window(positions, floor, window)
    if dead is not None:
        widx[: len(dead)].masked_fill_(dead, -1)
        if unused is not None:
            unused[: len(dead), :window].logical_or_(dead)
    query = q if q.is_contiguous() and q.data_ptr() % 32 == 0 else q.contiguous()
    output = query if over_query else torch.empty_like(query)
    if mode == 3:
        from vllm.models.deepseek_v41 import attention_ops as ops

        if not ops._ATTN_FUSED:
            raise ValueError("mode 3 reproduces production's VLLM_V41_ATTN_FUSED=1 path; it is off")
        packed16 = direct and q.shape[1] == 16
        include_tail = _LAST60 and packed16 and tokens == 4092
        warp_pass = _WARP_PASS and packed16 and tokens >= 960
        banks = _BANKS and packed16 and tokens >= 960
        whole = tokens if include_tail else tokens - tokens % PASS
        if whole:
            if packed16 and (_PACKED_PREFILL or warp_pass or include_tail or banks):
                from vllm.model_executor.kernels import v41astra

                v41astra.load()
                if _PACKED_PREFILL:
                    ext = torch.ops.v41astra
            _attend_bitwise(ext, query[:whole], rows, widx[:whole], hot, cidx[:whole], attn_sink.contiguous(),
                            output[:whole], None if unused is None else unused[:whole],
                            warp_pass=warp_pass, include_tail=include_tail, banks=banks)
        if whole < tokens:
            _production_pass(whole, query, positions, valid, attn_sink, window_ring, window_values, window, ratio,
                             topk, packed, output, floor)
        return output
    ext.fwd(query, rows, widx, hot, cidx, attn_sink.contiguous(), 512**-0.5, output, mode, flavor)
    return output


PASS = 64  # attention_ops.attend_paged_latents tokens_per_pass (production default)


def _production_pass(first, q, positions, valid, attn_sink, window_ring, window_values, window, ratio, topk,
                     packed, result, floor: int = 0) -> None:
    """Production's per-pass body of attend_paged_latents for its LAST pass [first, T) (T - first < 64), with
    the packed or ring gather, then _attend_fused. Bit-equal to production by construction."""
    from vllm.models.deepseek_v41 import attention_ops as ops

    last = q.shape[0]
    n, heads = last - first, q.shape[1]
    count = topk.shape[1] if packed is not None else 0
    width = window + count
    keys = torch.empty(n, width, 512, dtype=torch.float16, device=q.device)
    unused = torch.empty(n, width, dtype=torch.bool, device=q.device)
    if packed is not None:
        store, source = packed
        if _HOT_TAIL and window == 128 and count == 512:
            torch.ops.v41astra.gather_hot(
                window_ring, window_values, positions, valid, topk, store.hot[source],
                keys, unused, ratio, first, width,
            )
        else:
            ops._gather_attention_packed[(n, width)](
                window_ring,
                window_values,
                positions,
                store.selected,  # decode = q.shape[0] <= 8 is False here (applies() needs >= MIN_TOKENS)
                store.hot[source],
                store.staging if store.staging is not None else store.hot[source],
                positions[first:last],
                valid[first:last],
                topk[first:last],
                keys,
                unused,
                store.hot_rows[source],
                positions.numel(),
                RATIO=ratio,
                WINDOW=window,
                TOPK=count,
                RING=ops.WINDOW_RING,
                SELECTED=False,
            )
    else:
        ops._gather_attention_ring[(n, width)](
            window_ring,
            window_values,
            positions,
            window_ring,
            positions,
            positions[first:last],
            valid[first:last],
            positions,
            keys,
            unused,
            COMPRESSED_STRIDE=0,
            COMPRESSED_BLOCK=16,
            RATIO=ratio,
            WINDOW=window,
            TOPK=0,
            RING=ops.WINDOW_RING,
        )
    dead = dead_window(positions, floor, window)
    if dead is not None and first < len(dead):
        dead = dead[first:last]
        keys[: len(dead), :window].masked_fill_(dead[:, :, None], 0)
        unused[: len(dead), :window].logical_or_(dead)
    scores = torch.empty(n, heads, width, dtype=torch.float32, device=q.device)
    ops._attend_fused(q[first:last], keys, unused, 512**-0.5, attn_sink, result[first:last], scores)


def _attend_bitwise(ext, query, rows, widx, hot, cidx, sink, output, unused=None,
                    *, warp_pass: bool = False, include_tail: bool = False, banks: bool = False) -> None:
    """Mode 3: fused gather + production-order QK, production's Triton sink softmax, fused gather + P.V."""
    import triton

    from vllm.models.deepseek_v41 import attention_ops as ops

    tokens, heads = query.shape[0], query.shape[1]
    width = widx.shape[1] + cidx.shape[1]
    if unused is None:
        unused = torch.cat([widx, cidx], 1) < 0  # production's gather marks exactly these slots unused
    span = min(tokens, SLICE3)
    scores = torch.empty(span, heads, width, dtype=torch.float32, device=query.device)
    probs = torch.empty(span, heads, width, dtype=torch.float16, device=query.device)
    for first in range(0, tokens, SLICE3):
        last = min(first + SLICE3, tokens)
        n = last - first
        s, p = scores[:n], probs[:n]
        wide = (include_tail and n == 1020) or (warp_pass and n in (960, 1024))
        bank_pass = banks and n in (960, 1020, 1024)
        if bank_pass:
            torch.ops.v41astra.fwd_qk_banks(query[first:last], rows, widx[first:last], hot,
                                             cidx[first:last], s)
        elif wide:
            torch.ops.v41astra.fwd_qk_pass(query[first:last], rows, widx[first:last], hot,
                                            cidx[first:last], s, warp_pass)
        else:
            ext.fwd_qk(query[first:last], rows, widx[first:last], hot, cidx[first:last], s)
        ops._sink_softmax[(n * heads,)](
            s,
            unused[first:last],
            sink,
            p,
            512**-0.5,
            HEADS=heads,
            WIDTH=width,
            BLOCK=triton.next_power_of_2(width),
            num_warps=4,
        )
        if bank_pass:
            torch.ops.v41astra.fwd_pv_banks(p, rows, widx[first:last], hot, cidx[first:last],
                                             output[first:last])
        elif wide:
            torch.ops.v41astra.fwd_pv_pass(p, rows, widx[first:last], hot, cidx[first:last],
                                            output[first:last], warp_pass)
        else:
            ext.fwd_pv(p, rows, widx[first:last], hot, cidx[first:last], output[first:last])
