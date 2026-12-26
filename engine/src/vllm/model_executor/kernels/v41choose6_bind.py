# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_CHOOSE6: the router of a target layer for a round's six rows in one launch (kernels/v41choose6/choose6.cu).

The bytes of v41retry's gate6 and the router's _live_pick6 / _astra_pick6, which are two launches. 18 KB of work space a card.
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

from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.kernels.v41late6_bind import Late, places

logger = init_logger(__name__)
ROWS, DEEP, EXPERTS, TOP = 6, 5120, 384, 6


class Live(NamedTuple):
    """Which rows count (live_rows.py): a draft whose token is `dead` takes row 0's experts."""

    tokens: Tensor  # int32 [6]
    drafts: Tensor  # int32 [1]: whether rows 1 to 5 are drafts
    dead: int


class Choice(NamedTuple):
    weights: Tensor  # FP32 [6, 6]
    experts: Tensor  # int32 [6, 6]


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.choose6.argtypes, lib.choose6.restype = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_void_p], ct.c_int
    lib.choose6_work.argtypes, lib.choose6_work.restype = [], ct.c_int
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41choose6.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41choose6 digest mismatch at {path}")
    return load(path)


def new_work(lib: ct.CDLL, device: torch.device) -> Tensor:
    """Before any capture: its count must be 0 at the first launch. Two launches never use it at the same time."""
    return torch.zeros(lib.choose6_work(), dtype=torch.uint8, device=device)


@cache
def _witness(live: bool) -> None:
    logger.info("VLLM_V41_CHOOSE6=1 captured on SM70: the router in one launch%s", ", drafts that do not count among the rows" if live else "")


@cache
def _unit_witness() -> None:
    logger.info("VLLM_V41_UNIT6=1 captured on SM70: the router with one block a unit and a block that chooses")


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def choose6(
    x: Tensor, gate: Tensor, bias: Tensor, live: Live | None, work: Tensor, lib: ct.CDLL | None = None, stream: Callable[[], int | None] = _stream,
    late: Late | None = None,
) -> Choice:  # fmt: skip
    """`late`: the settle before this launch, whose coefficients it makes too; only v41late6's build can."""
    lib, on = lib or library(), x.device
    f32, i32 = torch.float32, torch.int32
    out = Choice(torch.empty(ROWS, TOP, dtype=f32, device=on), torch.empty(ROWS, TOP, dtype=i32, device=on))
    wanted = [
        (x, (ROWS, DEEP), torch.float16, 16), (gate, (EXPERTS, DEEP), torch.bfloat16, 16), (bias, (EXPERTS,), f32, 4),
        *([] if live is None else [(live.tokens, (ROWS,), i32, 4), (live.drafts, (1,), i32, 4)]),
        (work, (lib.choose6_work(),), torch.uint8, 16), (out.weights, (ROWS, TOP), f32, 4), (out.experts, (ROWS, TOP), i32, 4),
    ]  # fmt: skip
    own, more = len(wanted), places(late, wanted)
    if late is not None and not hasattr(lib, "settle6"):
        raise ValueError("v41choose6: this build has no block for a settle's coefficients")
    for t, shape, dtype, align in wanted:
        if t.shape != shape or t.dtype != dtype or t.device != on or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41choose6 needs aligned contiguous {shape} {dtype} on {on}, got {tuple(t.shape)} {t.dtype} on {t.device}")
    at = [t.data_ptr() for t, *_ in wanted[:own]]
    if live is None:
        at[3:3] = [None, None]
    at += more
    if code := lib.choose6((ct.c_void_p * len(at))(*at), 0 if live is None else live.dead, stream()):
        raise RuntimeError(f"v41choose6 failed with CUDA {code}")
    if on.type == "cuda" and torch.cuda.is_current_stream_capturing():
        _witness(live is not None)
        if envs.VLLM_V41_UNIT6:
            _unit_witness()
    return out
