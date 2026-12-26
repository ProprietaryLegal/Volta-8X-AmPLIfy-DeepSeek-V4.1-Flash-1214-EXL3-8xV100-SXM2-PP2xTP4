# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_TURN_ATTEND6: a target layer's attention for a round's six rows, from what wq_b and wkv wrote (kernels/v41turn6/turn6.cu).

The bytes of astra_rope.prepare_q_window and v41slima's attend6, which are two launches. 7 KB of work space a card more.

VLLM_V41_TURN2: the same launch with each of its two products in two sums (v41turn2.so), so that all of a block's warps multiply and no chain
of tensor-core steps is longer than half. Other last bits, with a smaller error; no memory more.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from vllm.logger import init_logger
from vllm.model_executor.kernels.v41late6_bind import Late, places

logger = init_logger(__name__)
ROWS, HEADS, DIM, FAR, KEYS, PACKED, EPS = 6, 16, 512, 512, 640, 288, 1e-20


class Work(NamedTuple):
    """Between the blocks of one launch. Two launches never use it at the same time."""

    scores: Tensor  # FP32 [6, 16, 640]
    arrived: Tensor  # int32 [6], zero before the first launch
    made: Tensor  # FP16 [7, 512]: after a launch, the rows' own window keys as prepare_q_window gives them; the seventh row is zeros


class Keys(NamedTuple):
    """What the rows look at."""

    ring: Tensor  # FP16 [256, 512], the window keys of earlier positions; the launch puts the rows' own in
    hot: Tensor  # uint8 [a power of two, 288], the packed rows
    topk: Tensor  # int32 [6, 512], the chosen ones
    ratio: int  # tokens a packed row


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.turn6.argtypes, lib.turn6.restype = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_int, ct.c_int, ct.c_void_p], ct.c_int
    return lib


@cache
def library(two: bool = False) -> ct.CDLL:
    path = Path(__file__).with_name("v41turn2.so" if two else "v41turn6.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"{path.stem} digest mismatch at {path}")
    lib = load(path)
    if hasattr(lib, "turn2") != two:
        raise RuntimeError(f"{path} is the other form")
    return lib


def new_work(device: torch.device) -> Work:
    """Before any capture: a graph does not run while it is captured."""
    return Work(
        torch.empty(ROWS, HEADS, KEYS, dtype=torch.float32, device=device), torch.zeros(ROWS, dtype=torch.int32, device=device),
        torch.zeros(ROWS + 1, DIM, dtype=torch.float16, device=device),
    )  # fmt: skip


@cache
def _witness(two: bool) -> None:
    logger.info("VLLM_V41_TURN_ATTEND6=1 captured on SM70: the attention turns its queries and makes its own window keys")
    if two:
        logger.info("VLLM_V41_TURN2=1 captured on SM70: each of the attention's products in two sums")


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def turn6(
    q: Tensor, low: Tensor, norm: Tensor, positions: Tensor, valid: Tensor, angles: Tensor, keys: Keys, sink: Tensor, work: Work,
    lib: ct.CDLL | None = None, stream: Callable[[], int | None] = _stream, stamps: Tensor | None = None,
    late: Late | None = None,
) -> Tensor:  # fmt: skip
    """FP16 [6, 16, 512], turned back and rounded, as wo_a reads it. `stamps`: only for a build with -DSTAMPS.
    `late`: the settle before this launch, whose coefficients it makes too; only v41late6's build can."""
    lib, on, rows = lib or library(), q.device, keys.hot.shape[0]
    f16, f32, i32 = torch.float16, torch.float32, torch.int32
    if keys.ratio not in (1, 2) or not 512 <= rows <= 1 << 30 or rows & rows - 1:
        raise ValueError(f"v41turn6: ratio 1 or 2 and a power of two of packed rows, got {keys.ratio} and {rows}")
    out = torch.empty(ROWS, HEADS, DIM, dtype=f16, device=on)
    wanted = [
        (q, (ROWS, HEADS, DIM), f16, 16), (low, (ROWS, DIM), f16, 16), (norm, (DIM,), f32, 16), (keys.ring, (256, DIM), f16, 16),
        (positions, (ROWS,), torch.int64, 8), (valid, (ROWS,), torch.bool, 1), (keys.topk, (ROWS, FAR), i32, 16),
        (keys.hot, (rows, PACKED), torch.uint8, 16), (sink, (HEADS,), f32, 4), (angles, (ROWS, 64), f32, 16),
        (work.scores, (ROWS, HEADS, KEYS), f32, 16), (work.arrived, (ROWS,), i32, 4), (work.made, (ROWS + 1, DIM), f16, 16),
        (out, (ROWS, HEADS, DIM), f16, 16), *([] if stamps is None else [(stamps, (60, 8, 2), torch.int64, 8)]),
    ]  # fmt: skip
    own, more = len(wanted), places(late, wanted)
    if late is not None and (stamps is not None or not (hasattr(lib, "settle6") or hasattr(lib, "turn2"))):
        raise ValueError("v41turn6: this build has no block for a settle's coefficients")
    for t, shape, dtype, align in wanted:
        if t.shape != shape or t.dtype != dtype or t.device != on or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41turn6 needs aligned contiguous {shape} {dtype} on {on}, got {tuple(t.shape)} {t.dtype} on {t.device}")
    at = [t.data_ptr() for t, *_ in wanted[:own]] + more
    if code := lib.turn6((ct.c_void_p * len(at))(*at), rows, keys.ratio, 1, stream()):
        raise RuntimeError(f"v41turn6 failed with CUDA {code}")
    if on.type == "cuda" and torch.cuda.is_current_stream_capturing():
        _witness(hasattr(lib, "turn2"))
    return out
