# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ASK6: what a round's six rows ask of the index in one launch (kernels/v41ask6/ask6.cu): queries and weights.

The bytes of the indexer's wq_b, the turn, the rounding in groups of 32, weights_proj and the product with 1/64, which are
seven launches. The library reads the engine's own FP16 matrices: no memory of its own.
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
ROWS, HEADS, HEAD, LOW, DEEP, TURN = 6, 8, 128, 1280, 5120, 64


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.ask6.argtypes, lib.ask6.restype = [ct.POINTER(ct.c_void_p), ct.c_void_p], ct.c_int
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41ask6.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41ask6 digest mismatch at {path}")
    return load(path)


@cache
def _witness() -> None:
    logger.info("VLLM_V41_ASK6=1 captured on SM70: an index search's queries and weights in one launch")


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def ask6(
    low: Tensor, wq: Tensor, angles: Tensor, x: Tensor, wp: Tensor, lib: ct.CDLL | None = None, stream: Callable[[], int | None] = _stream,
) -> tuple[Tensor, Tensor]:  # fmt: skip
    """low: the normed low-rank rows; angles: the step's rows of this layer's base. Returns FP16 [6, 8, 128] and [6, 8]."""
    f16, on = torch.float16, low.device
    query, weights = torch.empty(ROWS, HEADS, HEAD, dtype=f16, device=on), torch.empty(ROWS, HEADS, dtype=f16, device=on)
    wanted = [
        (low, (ROWS, LOW), f16, 16), (wq, (HEADS * HEAD, LOW), f16, 16), (angles, (ROWS, TURN), torch.float32, 4),
        (x, (ROWS, DEEP), f16, 16), (wp, (HEADS, DEEP), f16, 16), (query, (ROWS, HEADS, HEAD), f16, 4), (weights, (ROWS, HEADS), f16, 2),
    ]  # fmt: skip
    for t, shape, dtype, align in wanted:
        if t.shape != shape or t.dtype != dtype or t.device != on or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41ask6 needs aligned contiguous {shape} {dtype} on {on}, got {tuple(t.shape)} {t.dtype} on {t.device}")
    at = (ct.c_void_p * len(wanted))(*(t.data_ptr() for t, *_ in wanted))
    if code := (lib or library()).ask6(at, stream()):
        raise RuntimeError(f"v41ask6 failed with CUDA {code}")
    if on.type == "cuda" and torch.cuda.is_current_stream_capturing():
        _witness()
    return query, weights
