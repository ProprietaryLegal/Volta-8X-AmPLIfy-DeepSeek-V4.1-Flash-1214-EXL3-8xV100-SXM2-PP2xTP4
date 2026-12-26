# SPDX-License-Identifier: Apache-2.0
"""The index search of a round's six rows over a stage's four cards (v41index.so): each row's best 512 places.

Every card adds the four cards' scores for a quarter of the places, chooses among them and sends the others only what
can still be among the best 512. The same bytes as v41decode's score_push6 and v41astra's index_select, which are seven
launches and give every card every score. The scores themselves are no longer made: nothing else reads them.

The mailbox needs no turns, but every card must run the same searches in the same order with the same positions.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from vllm.logger import init_logger

logger = init_logger(__name__)
ROWS, TOP, KEY = 6, 512, 68
WIDEST = 524800  # places a mailbox can have
SHORT = {1: 40960, 2: 81920}  # by ratio: up to this many places the scorer takes 64 at a time (score_layout.h)
STEPS = {"four": 15, "three": 19}  # send and merge as two launches, or as one


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.slim_index_bytes.argtypes, lib.slim_index_bytes.restype = [ct.c_int], ct.c_longlong
    lib.slim_index_open.argtypes, lib.slim_index_open.restype = [ct.c_void_p, ct.c_int], ct.c_int
    lib.slim_index.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p), *[ct.c_int] * 5, ct.c_void_p]
    lib.slim_index.restype = ct.c_int
    return lib


@cache
def _library() -> ct.CDLL:
    path = Path(__file__).with_name("v41index.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41index digest mismatch at {path}")
    return load(path)


@cache
def _witness() -> None:
    logger.info("VLLM_V41_INDEX_OWN6=1 captured on SM70: the six-row index search, each card its own quarter")


def box_bytes(width: int) -> int:
    if not TOP <= width <= WIDEST:
        raise ValueError(f"v41index: a mailbox of {width} places")
    return _library().slim_index_bytes(width)


def open_box(box: int, width: int) -> None:
    """Empty this card's own mailbox, once, before any card writes into it."""
    if rc := _library().slim_index_open(box, width):
        raise RuntimeError(f"v41index: mailbox, CUDA error {rc}")


def choose6(
    boxes: Sequence[int], rank: int, width: int, newest: Tensor, valid: Tensor, places: int, out: Tensor, steps: str = "four", best: bool = False,
) -> None:  # fmt: skip
    """search6 without its first launch: the four cards' scores of ``places`` columns are being put into the mailboxes by another kernel.

    newest[row]: the row's last column; out as search6's, in columns. best: VLLM_V41_BEST6, as search6's.
    """
    if best and steps != "four":
        raise ValueError("v41index: BEST6 takes the place of a launch of its own")
    if not 0 < places <= width <= WIDEST or not 0 <= rank < 4 or len(boxes) != 4:
        raise ValueError(f"v41index: {places} columns of {width}, card {rank}")
    for t, shape, dtype, align in ((newest, (ROWS,), torch.int64, 8), (valid, (ROWS,), torch.bool, 1), (out, (ROWS, TOP), torch.int32, 4)):
        if t.shape != shape or t.dtype != dtype or t.device != out.device or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41index requires aligned contiguous {shape} {dtype} on {out.device}, got {tuple(t.shape)} {t.dtype}")
    with torch.cuda.device(out.device):
        at = (ct.c_void_p * 7)(None, None, None, newest.data_ptr(), valid.data_ptr(), None, out.data_ptr())
        stream = torch.cuda.current_stream().cuda_stream
        if rc := _library().slim_index(rank, (ct.c_void_p * 4)(*boxes), at, width, places, 1, 0, STEPS[steps] - 1 - 8 * best, stream):
            raise RuntimeError(f"v41index CUDA error {rc}")
        if best:
            from vllm.model_executor.kernels.v41best6_bind import best6

            best6(boxes[rank], width, places, newest, valid, 1, out)


def search6(
    boxes: Sequence[int], rank: int, width: int, q: Tensor, w: Tensor, keys: Tensor, positions: Tensor, valid: Tensor,
    ratio: int, counts: Tensor, out: Tensor, steps: str = "four", seek: bool = False, best: bool = False,
) -> None:  # fmt: skip
    """out[row]: the places of the row's best 512 keys, ascending; -1 after the last where there are fewer. width: the mailboxes' places.
    seek: VLLM_V41_SEEK6, the scores by v41seek6.so; best: VLLM_V41_BEST6, the last choice by v41best6.so. The rest of the search as it is."""
    if not keys.is_cuda or torch.cuda.get_device_capability(keys.device) != (7, 0):
        raise ValueError("v41index requires SM70")
    if len(boxes) != 4 or len(set(boxes)) != 4 or not 0 <= rank < 4 or any(not p or p % 16 for p in boxes):
        raise ValueError("v41index: four different aligned mailboxes and a rank of four")
    places = keys.shape[0]
    if ratio not in SHORT or not 0 < places <= width <= WIDEST:
        raise ValueError(f"v41index: {places} places of {width}, one every {ratio}")
    if best and steps != "four":
        raise ValueError("v41index: BEST6 takes the place of a launch of its own")
    f16, i64 = torch.float16, torch.int64
    wanted = [
        (q, (ROWS * 8, 128), f16, 8), (w, (ROWS * 8,), f16, 2), (keys, (places, KEY), torch.uint8, 4), (positions, (ROWS,), i64, 8),
        (valid, (ROWS,), torch.bool, 1), (counts, (4,), i64, 8), (out, (ROWS, TOP), torch.int32, 4),
    ]  # fmt: skip
    for t, shape, dtype, align in wanted:
        if t.shape != shape or t.dtype != dtype or t.device != keys.device or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41index requires aligned contiguous {shape} {dtype} on {keys.device}, got {tuple(t.shape)} {t.dtype}")
    with torch.cuda.device(keys.device):
        at = (ct.c_void_p * len(wanted))(*(t.data_ptr() for t, *_ in wanted))
        stream, todo = torch.cuda.current_stream().cuda_stream, STEPS[steps]
        if seek:
            from vllm.model_executor.kernels.v41seek6_bind import COUNTS, seek6

            seek6(boxes, rank, width, boxes[rank] + box_bytes(width) - 4 * COUNTS, q, w, keys, positions, valid, ratio, counts)
            todo &= ~1
        if best:
            todo &= ~8
        if rc := _library().slim_index(rank, (ct.c_void_p * 4)(*boxes), at, width, places, ratio, SHORT[ratio], todo, stream):
            raise RuntimeError(f"v41index CUDA error {rc}")
        if best:
            from vllm.model_executor.kernels.v41best6_bind import best6

            best6(boxes[rank], width, places, positions, valid, ratio, out)
        if torch.cuda.is_current_stream_capturing():
            _witness()
