# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_BEST6: each row's best 512 places among those the four cards sent for a round's six rows (kernels/v41best6/best6.cu).

The last of v41index.so's launches (VLLM_V41_INDEX_OWN6) in another form; the same places, the same emptied mailbox, and the
search's other launches stay as they are. No memory of its own.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from vllm.logger import init_logger

logger = init_logger(__name__)
ROWS, CARDS, TOP, ROOM, WIDEST = 6, 4, 512, 1024, 524800


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.best6.argtypes, lib.best6.restype = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_int, ct.c_int, ct.c_void_p], ct.c_int
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41best6.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41best6 digest mismatch at {path}")
    return load(path)


@cache
def _witness() -> None:
    logger.info("VLLM_V41_BEST6=1 captured on SM70: an index search's best 512 places by one count of scores and a map of places")


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def mail_at(width: int) -> int:
    """Where the places that came lie in a mailbox for `width` places (slim_index.cu)."""
    return ROWS * ((width + TOP - 1) // TOP * TOP) * 2


def best6(
    box: int, width: int, places: int, positions: Tensor, valid: Tensor, ratio: int, out: Tensor,
    lib: ct.CDLL | None = None, stream: Callable[[], int | None] = _stream,
) -> None:  # fmt: skip
    """box: this card's mailbox for `width` places. Everything else as search6."""
    if not box or box % 16 or ratio not in (1, 2) or not 0 < places <= width <= WIDEST:
        raise ValueError(f"v41best6: a mailbox at {box}, {places} places of {width}, one every {ratio}")
    wanted = [(positions, (ROWS,), torch.int64, 8), (valid, (ROWS,), torch.bool, 1), (out, (ROWS, TOP), torch.int32, 4)]
    for t, shape, dtype, align in wanted:
        if t.shape != shape or t.dtype != dtype or t.device != out.device or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41best6 needs aligned contiguous {shape} {dtype} on {out.device}, got {tuple(t.shape)} {t.dtype} on {t.device}")
    at = (ct.c_void_p * 3)(*(t.data_ptr() for t, *_ in wanted))
    if code := (lib or library()).best6(box + mail_at(width), at, places, ratio, stream()):
        raise RuntimeError(f"v41best6 failed with CUDA {code}")
    if out.is_cuda and torch.cuda.is_current_stream_capturing():
        _witness()
