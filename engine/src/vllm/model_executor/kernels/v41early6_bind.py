# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_PP_EARLY6: the three launches of kernels/v41early6/early6.cu, by which a round's six rows cross between the boards."""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Final

import torch
from torch import Tensor

ROWS: Final = 6
STREAMS: Final = 4
WIDTH: Final = 5120
CARDS: Final = 4
SLOTS: Final = 8  # rounds that pinned host memory holds
TILES: Final = 30
COUNTS: Final = 35  # words in which the sending card counts its rounds
LANDING: Final = 147_456  # bytes of a slot
BOXES: Final = 853_504  # bytes of a receiving card's two boxes

HIDDEN: Final = (ROWS, STREAMS, WIDTH)
PRE: Final = (ROWS, STREAMS)


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    p, i = ct.c_void_p, ct.c_int
    for name, arguments in (
        ("rows", (i, p, p, p, p)),
        ("last", (i, p, p, p, p, p, p, p)),
        ("take", (i, p, p, p, p, p, p, p, p, ct.c_uint64, p)),
        ("expect", (p, ct.c_uint32, p)),
    ):
        call = getattr(lib, f"v41early6_{name}")
        call.argtypes, call.restype = list(arguments), i
    lib.v41early6_landing_bytes.restype = lib.v41early6_box_bytes.restype = ct.c_int64
    mine = (lib.v41early6_landing_bytes(), lib.v41early6_box_bytes(), lib.v41early6_slots(), lib.v41early6_tiles(), lib.v41early6_counts())
    if mine != (LANDING, BOXES, SLOTS, TILES, COUNTS):
        raise RuntimeError(f"v41early6 has other sizes than its binding: {mine}")
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41early6.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41early6 digest mismatch at {path}")
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("v41early6 requires sm_70")
    return load(path)


def _at(t: Tensor, shape: tuple[int, ...], dtype: torch.dtype, align: int = 16) -> int:
    if t.shape != shape or t.dtype != dtype or not t.is_contiguous() or t.data_ptr() % align:
        raise ValueError(f"v41early6 needs aligned contiguous {shape} {dtype}, got {tuple(t.shape)} {t.dtype}")
    return t.data_ptr()


def _done(code: int, what: str) -> None:
    if code:
        raise RuntimeError(f"v41early6 {what} failed with CUDA {code}")


def rows(lib: ct.CDLL, rank: int, hidden: Tensor, land: int, counts: Tensor, stream: int | None) -> None:
    """The residual as it stands before the last experts: this card's quarter into the slot of its next round."""
    _done(lib.v41early6_rows(rank, _at(hidden, HIDDEN, torch.float32), land, _at(counts, (COUNTS,), torch.int32, 4), stream), "rows")


def last(lib: ct.CDLL, rank: int, y: Tensor, pre: Tensor, post: Tensor, comb: Tensor, land: int, counts: Tensor, stream: int | None) -> None:
    """The experts' output and the layer's weights, into the same slot."""
    f32 = torch.float32
    _done(
        lib.v41early6_last(
            rank, _at(y, (ROWS, WIDTH), torch.float16), _at(pre, PRE, f32), _at(post, PRE, f32), _at(comb, (ROWS, STREAMS, STREAMS), f32),
            land, _at(counts, (COUNTS,), torch.int32, 4), stream,
        ),
        "last",
    )  # fmt: skip


def take(
    lib: ct.CDLL, rank: int, land: int, boxes: Sequence[int], number: Tensor, turns: Tensor, hidden: Tensor, pre: Tensor,
    taken: int, status: int, limit_ns: int, stream: int | None,
) -> None:  # fmt: skip
    """Waits for the round that ``number`` says and makes the residual behind it in ``hidden``, its weights in ``pre``."""
    if len(boxes) != CARDS:
        raise ValueError(f"v41early6: {len(boxes)} cards' boxes")
    i32 = torch.int32
    _done(
        lib.v41early6_take(
            rank, land, (ct.c_void_p * CARDS)(*boxes), _at(number, (1,), i32, 4), _at(turns, (TILES,), i32, 4),
            _at(hidden, HIDDEN, torch.float32), _at(pre, PRE, torch.float32), taken, status, limit_ns, stream,
        ),
        "take",
    )  # fmt: skip


def expect(lib: ct.CDLL, word: Tensor, number: int, stream: int | None) -> None:
    """In the order of the stream: which round the next ``take`` waits for."""
    _done(lib.v41early6_expect(_at(word, (1,), torch.int32, 4), number, stream), "expect")
