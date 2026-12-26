# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic-length top-k for the V4.1 indexer (fp16 scores, ascending output)."""

import os

import torch

from vllm import envs
from vllm.triton_utils import tl, triton

from . import multi_rows


@triton.jit
def _orderable(x):
    bits = x.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    return tl.where(bits >= 0x8000, 0xFFFF - bits, bits | 0x8000)


@triton.jit(do_not_specialize=["width"])
def _index_topk(
    scores,
    out,
    positions,
    valid,
    width,
    stride,
    out_stride,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.load(positions + row).to(tl.int32)
    n = tl.minimum((pos + 1) // RATIO, width)
    n = tl.where(tl.load(valid + row) != 0, n, 0)
    lanes = tl.arange(0, K)
    dst = out + row * out_stride
    if n <= K:
        tl.store(dst + lanes, tl.where(lanes < n, lanes, -1))
    else:
        src = scores + row.to(tl.int64) * stride
        bins = tl.arange(0, 256)
        # pass 1: high byte
        hist = tl.zeros((256,), dtype=tl.int32)
        for start in range(0, n, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            m = idx < n
            u = _orderable(tl.load(src + idx, mask=m, other=0.0))
            hist += tl.histogram(u >> 8, 256, mask=m)
        total = tl.sum(hist, 0)
        suffix = total - (tl.cumsum(hist, 0) - hist)
        hi = tl.max(tl.where(suffix >= K, bins, -1), 0)
        want = K - tl.sum(tl.where(bins > hi, hist, 0), 0)
        # pass 2: low byte among the high-byte matches
        hist = tl.zeros((256,), dtype=tl.int32)
        for start in range(0, n, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            m = idx < n
            u = _orderable(tl.load(src + idx, mask=m, other=0.0))
            hist += tl.histogram(u & 255, 256, mask=m & ((u >> 8) == hi))
        total = tl.sum(hist, 0)
        suffix = total - (tl.cumsum(hist, 0) - hist)
        lo = tl.max(tl.where(suffix >= want, bins, -1), 0)
        want = want - tl.sum(tl.where(bins > lo, hist, 0), 0)
        threshold = hi * 256 + lo
        written = 0
        ties = 0
        for start in range(0, n, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            m = idx < n
            u = _orderable(tl.load(src + idx, mask=m, other=0.0))
            gt = (m & (u > threshold)).to(tl.int32)
            eq = (m & (u == threshold)).to(tl.int32)
            rank = ties + tl.cumsum(eq, 0) - eq
            take = gt | (eq & (rank < want).to(tl.int32))
            at = written + tl.cumsum(take, 0) - take
            tl.store(dst + at, idx, mask=take != 0)
            written += tl.sum(take, 0)
            ties += tl.sum(eq, 0)


_INDEX_PREFILL = envs.VLLM_V41_INDEX_PREFILL
_INDEX_SPARSE = envs.VLLM_V41_INDEX_SPARSE
_INDEX_WARP = envs.VLLM_V41_INDEX_WARP


def index_topk(out, scores, positions, valid, ratio, k=512):
    """out[r] = ascending indices of the top-k of scores[r, :n_r], -1 padded,
    n_r = (positions[r] + 1) // ratio (0 for invalid rows)."""
    assert scores.dtype == torch.float16 and scores.stride(1) == 1 and out.shape[1] == k
    # One warp per segment only pays for large blocks. In particular,
    # short final blocks have too few independent warps to fill a V100.
    warp = (
        _INDEX_WARP
        and ratio == 1
        and scores.shape[0] >= 128
        and scores.shape[1] >= 172032
        and scores.numel() >= (27 << 20)
    )
    if (
        (warp or _INDEX_SPARSE or _INDEX_PREFILL)
        and k == 512
        and ratio in (1, 2)
        and 64 <= scores.shape[0] <= 1024
        and 32768 <= scores.shape[1] <= 262144
        and scores.numel() <= (32 << 20)
        and scores.is_contiguous()
    ):
        from vllm.model_executor.kernels import v41astra

        v41astra.load()
        if warp:
            torch.ops.v41astra.index_warp(scores, positions, valid, out, ratio)
        elif _INDEX_SPARSE:
            torch.ops.v41astra.index_sparse(scores, positions, valid, out, ratio)
        else:
            torch.ops.v41astra.index_prefill(scores, positions, valid, out, ratio)
        return out
    _index_topk[(scores.shape[0],)](
        scores,
        out,
        positions,
        valid,
        scores.shape[1],
        scores.stride(0),
        out.stride(0),
        RATIO=ratio,
        K=k,
        BLOCK=1024,
        num_warps=8,
    )
    return out


def _segment_width():
    # VLLM_V41_TOPK_SEG sets the decode top-k segment width
    # (default 8192 = the deployed width). The selection is the same for every
    # width: thresholds come from whole-row histograms and _seg_write places
    # each index by the counts of all lower segments, so only the grid
    # (rows x live / SEG programs) changes.
    raw = os.environ.get("VLLM_V41_TOPK_SEG", "8192")
    seg = int(raw)
    if seg not in (1024, 2048, 4096, 8192):
        raise ValueError(f"VLLM_V41_TOPK_SEG={raw}: expected 1024, 2048, 4096 or 8192")
    return seg


SEG = _segment_width()


@triton.jit
def _row_length(positions, valid, width, row, RATIO: tl.constexpr):
    pos = tl.load(positions + row).to(tl.int32)
    n = tl.minimum((pos + 1) // RATIO, width)
    return tl.where(tl.load(valid + row) != 0, n, 0)


@triton.jit(do_not_specialize=["width"])
def _seg_hist(
    scores,
    positions,
    valid,
    width,
    stride,
    hist,
    meta,
    PASS: tl.constexpr,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    SEGMENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, seg = tl.program_id(0), tl.program_id(1)
    n = _row_length(positions, valid, width, row, RATIO)
    first = seg * SEGMENT
    if (n > K) & (first < n):
        src = scores + row.to(tl.int64) * stride
        hi = tl.load(meta + row * 4)
        acc = tl.zeros((256,), dtype=tl.int32)
        for start in range(first, tl.minimum(first + SEGMENT, n), BLOCK):
            idx = start + tl.arange(0, BLOCK)
            m = idx < tl.minimum(first + SEGMENT, n)
            u = _orderable(tl.load(src + idx, mask=m, other=0.0))
            if PASS == 1:
                acc += tl.histogram(u >> 8, 256, mask=m)
            else:
                acc += tl.histogram(u & 255, 256, mask=m & ((u >> 8) == hi))
        tl.atomic_add(hist + row * 256 + tl.arange(0, 256), acc)


@triton.jit(do_not_specialize=["width"])
def _seg_select(
    hist,
    meta,
    out,
    positions,
    valid,
    width,
    out_stride,
    PASS: tl.constexpr,
    RATIO: tl.constexpr,
    K: tl.constexpr,
):
    row = tl.program_id(0)
    n = _row_length(positions, valid, width, row, RATIO)
    lanes = tl.arange(0, K)
    if n <= K:
        if PASS == 1:
            tl.store(out + row * out_stride + lanes, tl.where(lanes < n, lanes, -1))
    else:
        bins = tl.arange(0, 256)
        h = tl.load(hist + row * 256 + bins)
        total = tl.sum(h, 0)
        suffix = total - (tl.cumsum(h, 0) - h)
        want = K if PASS == 1 else tl.load(meta + row * 4 + 1)
        pick = tl.max(tl.where(suffix >= want, bins, -1), 0)
        left = want - tl.sum(tl.where(bins > pick, h, 0), 0)
        if PASS == 1:
            tl.store(meta + row * 4, pick)
            tl.store(meta + row * 4 + 1, left)
        else:
            tl.store(meta + row * 4 + 2, tl.load(meta + row * 4) * 256 + pick)
            tl.store(meta + row * 4 + 3, left)


@triton.jit(do_not_specialize=["width"])
def _seg_count(
    scores,
    positions,
    valid,
    width,
    stride,
    meta,
    counts,
    NSEG,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    SEGMENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, seg = tl.program_id(0), tl.program_id(1)
    n = _row_length(positions, valid, width, row, RATIO)
    first = seg * SEGMENT
    gt = 0
    eq = 0
    if (n > K) & (first < n):
        src = scores + row.to(tl.int64) * stride
        threshold = tl.load(meta + row * 4 + 2)
        stop = tl.minimum(first + SEGMENT, n)
        for start in range(first, stop, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            m = idx < stop
            u = _orderable(tl.load(src + idx, mask=m, other=0.0))
            gt += tl.sum((m & (u > threshold)).to(tl.int32), 0)
            eq += tl.sum((m & (u == threshold)).to(tl.int32), 0)
    tl.store(counts + (row * NSEG + seg) * 2, gt)
    tl.store(counts + (row * NSEG + seg) * 2 + 1, eq)


@triton.jit(do_not_specialize=["width"])
def _seg_write(
    scores,
    out,
    positions,
    valid,
    width,
    stride,
    out_stride,
    meta,
    counts,
    NSEG,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    SEGMENT: tl.constexpr,
    BLOCK: tl.constexpr,
    SEGS: tl.constexpr,
):
    row, seg = tl.program_id(0), tl.program_id(1)
    n = _row_length(positions, valid, width, row, RATIO)
    first = seg * SEGMENT
    if (n > K) & (first < n):
        j = tl.arange(0, SEGS)
        before = (j < seg) & (j < NSEG)
        gt_before = tl.sum(
            tl.where(before, tl.load(counts + (row * NSEG + j) * 2, j < NSEG, 0), 0), 0
        )
        eq_before = tl.sum(
            tl.where(
                before, tl.load(counts + (row * NSEG + j) * 2 + 1, j < NSEG, 0), 0
            ),
            0,
        )
        threshold = tl.load(meta + row * 4 + 2)
        want = tl.load(meta + row * 4 + 3)
        src = scores + row.to(tl.int64) * stride
        dst = out + row * out_stride
        stop = tl.minimum(first + SEGMENT, n)
        for start in range(first, stop, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            m = idx < stop
            u = _orderable(tl.load(src + idx, mask=m, other=0.0))
            g = (m & (u > threshold)).to(tl.int32)
            e = (m & (u == threshold)).to(tl.int32)
            ge = gt_before + tl.cumsum(g, 0) - g
            ee = eq_before + tl.cumsum(e, 0) - e
            take = (g != 0) | ((e != 0) & (ee < want))
            tl.store(dst + ge + tl.minimum(ee, want), idx, mask=take)
            gt_before += tl.sum(g, 0)
            eq_before += tl.sum(e, 0)


_SEG_WORK = {}
_INDEX_SELECT = envs.VLLM_V41_INDEX_SELECT
_INDEX_SELECT_WIDE = envs.VLLM_V41_INDEX_SELECT_WIDE


def index_topk_few(out, scores, positions, valid, ratio, k=512):
    """index_topk for a prompt step (VLLM_V41_INDEX_TWO). Under 64 rows one
    program a row leaves most of the card idle: 29 rows of 126,852 keys took
    0.7 ms. Row counts vary there, so their counters are not kept."""
    if scores.shape[0] >= 64:
        return index_topk(out, scores, positions, valid, ratio, k)
    return index_topk_parallel(out, scores, positions, valid, ratio, k, keep=False)


def index_topk_parallel(out, scores, positions, valid, ratio, k=512, seg=None, keep=True):
    """Same output as index_topk; segments of SEG scores run in parallel (few rows).

    seg overrides the module width (tests compare widths in one process)."""
    assert scores.dtype == torch.float16 and scores.stride(1) == 1 and out.shape[1] == k
    rows, width = scores.shape
    if _INDEX_SELECT and seg is None and rows == 6 and k == 512 and 0 < width <= 524289:
        from vllm.model_executor.kernels import v41astra

        v41astra.load()
        # Stream-ordered allocation, including the private pool of each CUDA
        # graph. No shared mutable counters across concurrent decode streams.
        work = torch.empty((6, 1552), dtype=torch.int32, device=scores.device)
        if _INDEX_SELECT_WIDE:
            torch.ops.v41astra.index_select_wide(scores, positions, valid, out, work, ratio)
        else:
            torch.ops.v41astra.index_select(scores, positions, valid, out, work, ratio)
        return out
    seg = SEG if seg is None else seg
    nseg = triton.cdiv(width, seg)
    # With VLLM_V41_MULTI_ROWS only: one work set per stream.
    # Several requests' decode selections run as concurrent branches (one
    # stream each) with the same (rows, nseg); a shared set would race.
    # Same-stream calls are ordered. Switch off: the deployed key.
    stream = (
        torch.cuda.current_stream(scores.device).cuda_stream
        if multi_rows.ENABLED
        else None
    )
    key = (scores.device, rows, nseg, stream)
    work = _SEG_WORK.get(key)
    if work is None:
        work = (
            torch.zeros(2, rows, 256, dtype=torch.int32, device=scores.device),
            torch.zeros(rows, 4, dtype=torch.int32, device=scores.device),
            torch.zeros(rows, nseg, 2, dtype=torch.int32, device=scores.device),
        )
        if keep:
            _SEG_WORK[key] = work
    hist, meta, counts = work
    hist.zero_()
    grid = (rows, nseg)
    common = dict(RATIO=ratio, K=k)
    _seg_hist[grid](
        scores,
        positions,
        valid,
        width,
        scores.stride(0),
        hist[0],
        meta,
        PASS=1,
        SEGMENT=seg,
        BLOCK=1024,
        **common,
    )
    _seg_select[(rows,)](
        hist[0], meta, out, positions, valid, width, out.stride(0), PASS=1, **common
    )
    _seg_hist[grid](
        scores,
        positions,
        valid,
        width,
        scores.stride(0),
        hist[1],
        meta,
        PASS=2,
        SEGMENT=seg,
        BLOCK=1024,
        **common,
    )
    _seg_select[(rows,)](
        hist[1], meta, out, positions, valid, width, out.stride(0), PASS=2, **common
    )
    _seg_count[grid](
        scores,
        positions,
        valid,
        width,
        scores.stride(0),
        meta,
        counts,
        nseg,
        SEGMENT=seg,
        BLOCK=1024,
        **common,
    )
    _seg_write[grid](
        scores,
        out,
        positions,
        valid,
        width,
        scores.stride(0),
        out.stride(0),
        meta,
        counts,
        nseg,
        SEGMENT=seg,
        BLOCK=1024,
        SEGS=triton.next_power_of_2(nseg),
        **common,
    )
    return out
