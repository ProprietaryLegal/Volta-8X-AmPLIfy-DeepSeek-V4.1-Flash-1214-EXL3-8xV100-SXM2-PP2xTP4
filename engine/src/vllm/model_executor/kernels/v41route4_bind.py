# SPDX-License-Identifier: Apache-2.0
"""From an expert layer's input to its experts' work plan for a round's six rows, in one launch over a stage's four cards (v41route4.so).

Every card makes the scores of 96 of the 384 experts and writes them into a mailbox on all four; the block that
takes a row chooses its six experts, and the last of the six puts the 36 routes in the order of their experts. The
same bytes as v41retry's gate6, the router's _live_pick6 / _astra_pick6 and v41astra's group6, which are three launches.

The mailbox holds one launch: between two of them the caller has a four-card sum on the same stream, as every
layer does after its attention.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from vllm.logger import init_logger

logger = init_logger(__name__)
ROWS, WIDTH, EXPERTS, TOP = 6, 5120, 384, 6
ROUTES = ROWS * TOP
BYTES = (ROWS * EXPERTS + 4) * 4  # a mailbox


class Live(NamedTuple):
    """Which rows count (live_rows.py): a draft whose token is `dead` takes row 0's route."""

    tokens: Tensor  # int32 [6]
    drafts: Tensor  # int32 [1]: whether rows 1 to 5 are drafts
    dead: int


class Routes(NamedTuple):
    weights: Tensor  # FP32 [6, 6]
    experts: Tensor  # int32 [6, 6]
    perm: Tensor  # int32 [36]: the routes in the order of their experts' places
    groups: Tensor  # int32 [36]: each expert's place, then 0
    starts: Tensor  # int32 [37]: its first route, then 36


def empty_routes(device: torch.device | int) -> Routes:
    i32 = torch.int32
    return Routes(
        torch.empty(ROWS, TOP, dtype=torch.float32, device=device), torch.empty(ROWS, TOP, dtype=i32, device=device),
        torch.empty(ROUTES, dtype=i32, device=device), torch.empty(ROUTES, dtype=i32, device=device), torch.empty(ROUTES + 1, dtype=i32, device=device),
    )  # fmt: skip


def new_work(device: torch.device | int) -> tuple[Tensor, Tensor]:
    """Two launches never share it at the same time; the count must be 0 before the first."""
    return torch.zeros(ROUTES, dtype=torch.int32, device=device), torch.zeros(1, dtype=torch.int32, device=device)


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.slim_route4.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p), ct.c_int, ct.c_void_p]
    lib.slim_route4.restype = lib.slim_route4_open.restype = ct.c_int
    lib.slim_route4_open.argtypes, lib.slim_route4_bytes.restype = [ct.c_void_p], ct.c_longlong
    if lib.slim_route4_bytes() != BYTES:
        raise RuntimeError(f"v41route4: a mailbox of {lib.slim_route4_bytes()} bytes, not {BYTES}")
    return lib


@cache
def _library() -> ct.CDLL:
    path = Path(__file__).with_name("v41route4.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41route4 digest mismatch at {path}")
    return load(path)


@cache
def _witness() -> None:
    logger.info("VLLM_V41_ROUTE4=1 captured on SM70: the router over four cards, with the experts' plan")


def open_box(box: int) -> None:
    """Empty this card's own mailbox, once, before any card writes into it."""
    if rc := _library().slim_route4_open(box):
        raise RuntimeError(f"v41route4: mailbox, CUDA error {rc}")


def route6(
    boxes: Sequence[int], rank: int, x: Tensor, weight: Tensor, bias: Tensor, live: Live | None, place: Tensor,
    work: tuple[Tensor, Tensor], out: Routes,
) -> None:  # fmt: skip
    """place: where each expert's weights lie on the card."""
    if not x.is_cuda or torch.cuda.get_device_capability(x.device) != (7, 0):
        raise ValueError("v41route4 requires SM70")
    if len(boxes) != 4 or len(set(boxes)) != 4 or not 0 <= rank < 4 or any(not p or p % 16 for p in boxes):
        raise ValueError("v41route4: four different aligned mailboxes and a rank of four")
    f32, i32 = torch.float32, torch.int32
    wanted = [
        (x, (ROWS, WIDTH), torch.float16, 16), (weight, (EXPERTS, WIDTH), torch.bfloat16, 16), (bias, (EXPERTS,), f32, 4),
        *(((live.tokens, (ROWS,), i32, 4), (live.drafts, (1,), i32, 4)) if live else (None, None)),
        (place, (EXPERTS,), i32, 4), (work[0], (ROUTES,), i32, 4), (work[1], (1,), i32, 4), (out.weights, (ROWS, TOP), f32, 4),
        (out.experts, (ROWS, TOP), i32, 4), (out.perm, (ROUTES,), i32, 4), (out.groups, (ROUTES,), i32, 4), (out.starts, (ROUTES + 1,), i32, 4),
    ]  # fmt: skip
    for t, shape, dtype, align in filter(None, wanted):
        if t.shape != shape or t.dtype != dtype or t.device != x.device or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41route4 requires aligned contiguous {shape} {dtype} on {x.device}, got {tuple(t.shape)} {t.dtype}")
    with torch.cuda.device(x.device):
        places = (ct.c_void_p * len(wanted))(*(w and w[0].data_ptr() for w in wanted))
        stream = torch.cuda.current_stream().cuda_stream
        rc = _library().slim_route4(rank, (ct.c_void_p * 4)(*boxes), places, live.dead if live else 0, stream)
        if rc:
            raise RuntimeError(f"v41route4 CUDA error {rc}")
        if torch.cuda.is_current_stream_capturing():
            _witness()
