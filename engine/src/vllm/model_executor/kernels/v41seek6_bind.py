# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_SEEK6: a card's part of the index search's scores for a round's six rows (kernels/v41seek6/seek6.cu).

The first of v41index.so's launches (VLLM_V41_INDEX_OWN6) in another form; the same halves in the same mailboxes, and the
search's other launches stay as they are. No memory of its own.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from vllm.logger import init_logger

logger = init_logger(__name__)
ROWS, HEADS, HEAD, KEY, CARDS, TOP = 6, 8, 128, 68, 4, 512
COUNTS = ROWS * 2048 + ROWS  # slim_index.cu's Work, the last 4 * COUNTS bytes of a card's mailbox


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    pointers = ct.POINTER(ct.c_void_p)
    lib.seek6.argtypes, lib.seek6.restype = [ct.c_int, pointers, pointers, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p], ct.c_int
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41seek6.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41seek6 digest mismatch at {path}")
    return load(path)


@cache
def _witness() -> None:
    logger.info("VLLM_V41_SEEK6=1 captured on SM70: an index search's scores, keys as the rows of the multiply")


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def pitch(width: int) -> int:
    return (width + TOP - 1) // TOP * TOP


def seek6(
    boxes: Sequence[int], rank: int, width: int, work: int, q: Tensor, w: Tensor, keys: Tensor, positions: Tensor, valid: Tensor, ratio: int,
    counts: Tensor, lib: ct.CDLL | None = None, stream: Callable[[], int | None] = _stream,
) -> None:  # fmt: skip
    """boxes: the four cards' mailboxes for `width` places; work: this card's counts (the last bytes of its own). Everything else as search6."""
    places, on = keys.shape[0], keys.device
    if len(boxes) != CARDS or not 0 <= rank < CARDS or any(p % 16 for p in (*boxes, work)) or ratio not in (1, 2) or not 0 < places <= width:
        raise ValueError(f"v41seek6: {len(boxes)} mailboxes, rank {rank}, {places} places of {width}, one every {ratio}")
    f16, i64 = torch.float16, torch.int64
    wanted = [
        (q, (ROWS * HEADS, HEAD), f16, 16), (w, (ROWS * HEADS,), f16, 4), (keys, (places, KEY), torch.uint8, 4), (positions, (ROWS,), i64, 8),
        (valid, (ROWS,), torch.bool, 1), (counts, (4,), i64, 8),
    ]  # fmt: skip
    for t, shape, dtype, align in wanted:
        if t.shape != shape or t.dtype != dtype or t.device != on or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41seek6 needs aligned contiguous {shape} {dtype} on {on}, got {tuple(t.shape)} {t.dtype} on {t.device}")
    at = (ct.c_void_p * 7)(*(t.data_ptr() for t, *_ in wanted), work)
    if code := (lib or library()).seek6(rank, (ct.c_void_p * CARDS)(*boxes), at, pitch(width), places, ratio, stream()):
        raise RuntimeError(f"v41seek6 failed with CUDA {code}")
    if on.type == "cuda" and torch.cuda.is_current_stream_capturing():
        _witness()
