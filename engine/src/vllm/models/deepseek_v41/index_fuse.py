# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_INDEX_FUSE: fused SM70 prefill index scores.

The prefill indexer (``attention_ops.select_packed_positions`` ->
``select_compressed_positions``) scores each all-reduce tile of R query rows
as ``torch.mm`` -> ``relu_`` -> ``mul_`` -> ``sum(1)``: a [R, 8, N] fp16 tile
written once and read three times per rank (~96 bytes per query-key pair),
then the per-tile TP all-reduce and one 32-CTA top-k launch per tile at long
context. With the knob on, ``select`` replaces that loop:

1. ``torch.ops.v41pidx.index_head_sum`` (benchmarks/deepseek_v41/v41pidx)
   computes the per-rank head sums of a block of whole tiles in one kernel
   (mma.m8n8k4 scores in registers; 2 bytes per pair written);
2. every tile of the block goes through the same ``all_reduce`` call as
   today: the same rows, the same shape, the same contents, so the same
   collective and the same bits;
3. one ``index_top_k`` launch over the block's rows (top-k is per row; the
   same kernel and inputs per row).

Exactness: the selected index sets equal today's if and only if step 1 gives
today's per-rank partial sums bit for bit. Two things decide that, and both
are GPU facts: whether cuBLAS feeds the K quads of each dot product in order
(``index_head_scores`` vs ``torch.mm``) and which FP32 order PyTorch's
``sum(1)`` uses for 8 heads. The knob value names the order (seq, ilp2,
ilp4, tree); the GPU check (index_fuse_gpu_check.py) finds the one that
matches, and the knob stays 0 if none does. Columns at or past the live key
count are +0 here and uninitialized-key scores today; top-k never reads them.

Knobs (read here with os.getenv; vllm/envs.py is not touched):
VLLM_V41_INDEX_FUSE 0 (default: off, nothing loads) | seq | ilp2 | ilp4 | tree;
VLLM_V41_INDEX_FUSE_LIB path of v41pidx.so (required when on);
VLLM_V41_INDEX_FUSE_MB scored block budget in MiB (default 64).
Activation: one "V4.1 indexer: VLLM_V41_INDEX_FUSE=<order> ..." line per rank
at import and one "V4.1 indexer: v41pidx fused prefill select first call"
line per rank at the first long prefill.

With VLLM_V41_INDEX_OVERLAP=1 too, a block's reductions and top-k run on the
L4 side stream while the next block is scored (same kernels, same order of
collectives on every rank).
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm import envs

if TYPE_CHECKING:
    from vllm.model_executor.kernels.v41_index_push import IndexPush

KNOB = "VLLM_V41_INDEX_FUSE"
LIB_KNOB = "VLLM_V41_INDEX_FUSE_LIB"
MB_KNOB = "VLLM_V41_INDEX_FUSE_MB"
# by2 (block.y 2, vt0 4) adds in the same order as ilp2, so it is not listed.
ORDERS = {"seq": 0, "ilp2": 1, "ilp4": 2, "tree": 3}
HEADS = 8
DIM = 128

# A child of the "vllm" logger: lands in serve-pp2.log with vLLM's handler.
logger = logging.getLogger("vllm.models.deepseek_v41.index_fuse")
_ANNOUNCED = [False]


@dataclass(frozen=True)
class Fuse:
    """The knob turned on: a loaded library, a checked order and budget."""

    name: str
    order: int
    budget: int
    scorer: Callable


def fuse_order(value: str | None) -> int | None:
    """None = off ("0" or unset); else the head-sum order code. Anything else
    refuses, so a typo never runs an unchecked order."""
    text = str(value if value is not None else "0").strip() or "0"
    if text == "0":
        return None
    if text not in ORDERS:
        raise ValueError(f"{KNOB}={text!r}: use 0 (off) or one of {sorted(ORDERS)}")
    return ORDERS[text]


def fuse_budget(value: str | None) -> int:
    """VLLM_V41_INDEX_FUSE_MB in bytes (>= 1 MiB)."""
    text = str(value if value is not None else "64").strip()
    try:
        mib = int(text)
    except ValueError as err:
        raise ValueError(
            f"VLLM_V41_INDEX_FUSE_MB must be an integer, got {text!r}"
        ) from err
    if mib < 1:
        raise ValueError(f"VLLM_V41_INDEX_FUSE_MB must be >= 1, got {mib}")
    return mib << 20


def today_tile(tile_bytes: int, heads: int, keys: int) -> int:
    """select_compressed_positions' all-reduce tile (rows), unchanged."""
    budget = tile_bytes // max(1, heads * keys * 2)
    return max(32, min(1024, budget // 32 * 32))


def block_rows(tile: int, keys: int, budget: int) -> int:
    """Rows of one fused block: a whole number (>= 1) of all-reduce tiles."""
    return tile * max(1, budget // max(1, tile * keys * 2))


def load_library(path: str | None) -> None:
    """Load v41pidx.so from VLLM_V41_INDEX_FUSE_LIB; fail loudly otherwise."""
    if not path:
        raise RuntimeError(f"{KNOB} is on but {LIB_KNOB} is not set")
    if not os.path.isfile(path):
        raise RuntimeError(f"{KNOB}: {LIB_KNOB}={path!r} does not exist")
    torch.ops.load_library(path)
    if not hasattr(torch.ops.v41pidx, "index_head_sum"):
        raise RuntimeError(f"{KNOB}: {path!r} has no v41pidx.index_head_sum")


def cuda_scorer(order: int) -> Callable:
    def score(out, q, w, keys, live):
        torch.ops.v41pidx.index_head_sum(out, q, w, keys, order, live)

    return score


def from_env(getenv: Callable = os.getenv) -> Fuse | None:
    """None when VLLM_V41_INDEX_FUSE is 0/unset (nothing loads); else the
    loaded Fuse. Any bad value or a missing library raises."""
    order = fuse_order(getenv(KNOB))
    if order is None:
        return None
    name = next(k for k, v in ORDERS.items() if v == order)
    budget = fuse_budget(getenv(MB_KNOB))
    lib = getenv(LIB_KNOB)
    load_library(lib)
    logger.info(
        "V4.1 indexer: %s=%s v41pidx fused prefill scorer (%s, block %d MiB)",
        KNOB,
        name,
        lib,
        budget >> 20,
    )
    return Fuse(name, order, budget, cuda_scorer(order))


def _share_rows(rows: int, width: int, ratio: int, top_k: int) -> bool:
    # Stay in the same selector on both sides of the split. Widths below
    # 32768 always take Triton. Above it both launches use 64..1024 rows
    # within the sparse kernel's 32M cap. Never cross the 172032 warp gate.
    return (
        top_k == 512
        and ratio in (1, 2)
        and 256 <= rows <= 4096
        and rows % 4 == 0
        and 8192 <= width <= 131072
        and rows * width <= (32 << 20)
        and (width < 32768 or rows <= 1024)
    )


def _row_topk(
    index_topk: Callable,
    out: torch.Tensor,
    scores: torch.Tensor,
    positions: torch.Tensor,
    valid: torch.Tensor,
    ratio: int,
    top_k: int,
) -> None:
    from vllm.distributed import get_tp_group

    comm = get_tp_group().device_communicator.pynccl_comm
    if comm is None or comm.disabled or comm.world_size != 4:
        raise RuntimeError("VLLM_V41_INDEX_ROWS requires the TP4 PyNCCL communicator")
    count = out.shape[0] // 4
    owned = slice(comm.rank * count, (comm.rank + 1) * count)
    # NCCL in-place gather. Keep every FP16 reduction and tie rule unchanged.
    local = out[owned]
    if scores.shape[0] != count:  # all rows; VLLM_V41_INDEX_PUSH hands over this card's only
        scores = scores[owned]
    index_topk(local, scores, positions[owned], valid[owned], ratio, top_k)
    comm.all_gather(out, local)


def _today_scores(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    live: int,
    all_reduce: Callable,
    tile: int,
    scorer: Callable,
) -> torch.Tensor:
    """A block's finished scores by the loop below, for VLLM_V41_INDEX_PUSH=check."""
    partial = torch.empty(
        q.shape[0], keys.shape[0], dtype=torch.float16, device=q.device
    )
    scorer(partial, q, weights, keys, live)
    return torch.cat([all_reduce(t) for t in partial.split(tile)])


def select(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    live: int,
    positions: torch.Tensor,
    valid_tokens: torch.Tensor,
    ratio: int,
    all_reduce: Callable,
    *,
    top_k: int,
    tile: int,
    budget: int,
    scorer: Callable,
    index_topk: Callable,
    side: Callable | None = None,
    join: Callable | None = None,
    push: IndexPush | None = None,
    picking: Callable[[Callable], Callable] | None = None,
    spare: int = 0,
    today_scorer: Callable | None = None,
) -> torch.Tensor:
    """Top-k index rows of select_compressed_positions (fused-top-k branch).

    keys: fp16 [K, 128] with K >= top_k (rows >= live unset); tile: today's
    all-reduce tile; scorer(out, q, w, keys, live) writes the per-rank head
    sums; side(tensor) -> context manager and join() for the L4 overlap;
    push: VLLM_V41_INDEX_PUSH, or None. With VLLM_V41_INDEX_PACKED keys are the
    store's uint8 [K, 68] and scorer reads those; today_scorer (default: scorer)
    is what the pushes' check mode compares with. picking: makes of a picker one
    that writes `spare` columns more behind a row's top_k (VLLM_V41_INDEX_BLOCKS).
    """
    tokens, heads = q.shape[0], q.shape[1]
    width = keys.shape[0]
    if (
        q.dtype != torch.float16
        or q.shape[2] != DIM
        or heads != HEADS
        or weights.shape != (tokens, heads)
        or weights.dtype != torch.float16
        or (keys.dtype, keys.shape[1]) not in ((torch.float16, DIM), (torch.uint8, 68))
        or width < top_k
        or not 0 <= live <= width
    ):
        raise ValueError(
            f"{KNOB}: needs fp16 q [T, {HEADS}, {DIM}], weights [T, {HEADS}], "
            f"fp16 keys [K >= top_k, {DIM}] and 0 <= live <= K"
        )
    if (picking is None) != (spare == 0):
        raise ValueError(f"{KNOB}: picking and spare go together")
    if picking is not None:
        index_topk = picking(index_topk)
    if (side is None) != (join is None):
        raise ValueError(f"{KNOB}: side and join go together")
    q = q.contiguous()
    weights = weights.contiguous()
    result = torch.empty(tokens, top_k + spare, dtype=torch.int32, device=q.device)
    rows = block_rows(tile, width, budget)
    if not _ANNOUNCED[0]:
        _ANNOUNCED[0] = True
        logger.info(
            "V4.1 indexer: v41pidx fused prefill select first call "
            "(%d rows, %d keys, %d live, tile %d, block %d)",
            tokens,
            width,
            live,
            tile,
            rows,
        )
    # One block's scores at a time. The L4 overlap reads them on its own stream: not there.
    one = envs.VLLM_V41_INDEX_ONE_BLOCK and side is None
    done = 0

    def today(a: int, b: int) -> torch.Tensor:
        return _today_scores(
            q[a:b], weights[a:b], keys, live, all_reduce, tile, today_scorer or scorer
        )

    if push is not None and side is None:
        if (
            push.place is not None
            and push.place.takes(tokens, width, keys, tile, ratio, top_k)
        ):
            done = push.place.select(
                result, q, weights, keys, live, positions, valid_tokens, ratio, tile, today,
                picking,
            )
        elif push.long is not None and push.long.takes(tokens, width, tile, ratio, top_k):
            done = push.long.select(
                result, q, weights, keys, live, positions, valid_tokens, ratio,
                block=rows, index_topk=index_topk, today=today,
            )
    for first in range(done, tokens, rows):
        last = min(first + rows, tokens)
        if one:
            mine = partial = reduced = None
        if (
            push is not None
            and _share_rows(last - first, width, ratio, top_k)
            and push.takes(last - first, width, tile)
        ):
            mine = push.own_scores(
                q[first:last], weights[first:last], keys, live, tile
            )
            if push.check:
                push.compare(
                    mine,
                    lambda a=first, b=last: _today_scores(
                        q[a:b], weights[a:b], keys, live, all_reduce, tile, today_scorer or scorer
                    ),
                )
            _row_topk(
                index_topk,
                result[first:last],
                mine,
                positions[first:last],
                valid_tokens[first:last],
                ratio,
                top_k,
            )
            continue
        partial = torch.empty(last - first, width, dtype=torch.float16, device=q.device)
        scorer(partial, q[first:last], weights[first:last], keys, live)
        with side(partial) if side is not None else contextlib.nullcontext():
            reduced = partial if one else torch.empty_like(partial)
            for a in range(0, last - first, tile):
                b = min(a + tile, last - first)
                reduced[a:b].copy_(all_reduce(partial[a:b]))
            if envs.VLLM_V41_INDEX_ROWS and _share_rows(
                last - first, width, ratio, top_k
            ):
                _row_topk(
                    index_topk,
                    result[first:last],
                    reduced,
                    positions[first:last],
                    valid_tokens[first:last],
                    ratio,
                    top_k,
                )
                continue
            index_topk(
                result[first:last],
                reduced,
                positions[first:last],
                valid_tokens[first:last],
                ratio,
                top_k,
            )
    if join is not None:
        join()
    return result
