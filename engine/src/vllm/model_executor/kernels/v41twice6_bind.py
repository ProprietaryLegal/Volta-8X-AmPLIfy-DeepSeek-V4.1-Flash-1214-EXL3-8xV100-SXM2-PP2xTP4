# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_TWICE6: a think-twice add-on's corrections of a round in two launches a projection (kernels/v41twice6/twice6.cu)."""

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
RANK, MOST = 24, 6


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.twice6.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p]
    lib.twice6.restype = ct.c_int
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41twice6.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41twice6 digest mismatch at {path}")
    return load(path)


@cache
def _witness() -> None:
    logger.info("VLLM_V41_TWICE6=1 captured on SM70: a correction in two small launches")


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def add(
    x: Tensor, down: Tensor, ups: Sequence[Tensor], outs: Sequence[Tensor], on: Tensor | None = None,
    lib: ct.CDLL | None = None, stream: Callable[[], int | None] = _stream,
) -> None:  # fmt: skip
    """``outs[i] += (x @ down[24 i : 24 i + 24].T) @ ups[i]``, in place, for one or two projections that read the same x.
    A row whose ``on`` is 0 is not written."""
    rows, width = x.shape
    half, columns = torch.float16, RANK * len(ups)
    if not 1 <= rows <= MOST or not 1 <= len(ups) <= 2 or len(outs) != len(ups):
        raise ValueError(f"v41twice6: {rows} rows, {len(ups)} projections and {len(outs)} outputs")
    work = torch.empty(rows, columns, dtype=torch.float32, device=x.device)
    wanted = [(x, (rows, width), half, 8), (down, (columns, width), half, 8), (work, (rows, columns), torch.float32, 4)]
    if on is not None:
        wanted.append((on, (rows, 1), half, 2))
    for up, out in zip(ups, outs, strict=True):
        wanted += [(up, (RANK, up.shape[-1]), half, 8), (out, (rows, up.shape[-1]), half, 8)]
    for t, shape, dtype, align in wanted:
        if t.shape != shape or t.dtype != dtype or t.device != x.device or not t.is_contiguous() or t.data_ptr() % align or t.shape[-1] % 4 and t is not on:
            raise ValueError(f"v41twice6 needs aligned contiguous {shape} {dtype} on {x.device}, got {tuple(t.shape)} {t.dtype} on {t.device}")
    second = (ups[1].data_ptr(), outs[1].data_ptr()) if len(ups) == 2 else (None, None)
    at = [x.data_ptr(), down.data_ptr(), None if on is None else on.data_ptr(), work.data_ptr(), ups[0].data_ptr(), outs[0].data_ptr(), *second]
    widths = ups[0].shape[-1], ups[1].shape[-1] if len(ups) == 2 else 0
    if code := (lib or library()).twice6((ct.c_void_p * len(at))(*at), rows, width, *widths, stream()):
        raise RuntimeError(f"v41twice6 failed with CUDA {code}")
    if x.is_cuda and torch.cuda.is_current_stream_capturing():
        _witness()
