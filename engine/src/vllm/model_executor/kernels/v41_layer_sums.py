# SPDX-License-Identifier: Apache-2.0
"""Two sums inside a layer of a V4.1 prompt chunk (v41pf23_layer.cu).

VLLM_V41_FFN_SUM: the routed experts' weighted sum, its rounding to FP16 and the
shared expert's FP16 output added to it, in one launch instead of three.
VLLM_V41_HC_FOLD: v41mhc.coefficient_partials with the lane sums of eight rows
folded together. Both give the bits of what they replace.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path
from typing import Final

import torch
from torch import Tensor

WIDTH: Final = 5120
MAX_ROWS: Final = 4096
_LIBRARY: Final = Path(__file__).with_name("v41pf23_layer.so")


@cache
def _library(path: Path = _LIBRARY) -> ct.CDLL:
    expected = path.with_suffix(".sha256").read_text().split()[0]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"V4.1 layer sums: library digest mismatch at {path}")
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("V4.1 layer sums require sm_70")
    lib, p = ct.CDLL(str(path)), ct.c_void_p
    lib.v41pf23_ffn_sum.argtypes = [p, p, p, p, ct.c_int, p]
    lib.v41pf23_fold.argtypes = [p, p, p, p, ct.c_int, p]
    return lib


def _need(what: str, x: Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> int:
    if x.shape != shape or x.dtype != dtype or not x.is_contiguous():
        raise ValueError(f"V4.1 layer sums: {what} is {tuple(x.shape)} {x.dtype}, not contiguous {shape} {dtype}")
    return x.data_ptr()


def _run(name: str, *args: int) -> None:
    code = getattr(_library(), name)(*args, torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f"V4.1 layer sums: {name} failed with CUDA {code}")


def ffn_sum(down: Tensor, weights: Tensor, shared: Tensor) -> Tensor:
    """half(shared + half(sum of weights * down over the six slots))."""
    rows = weights.shape[0]
    out = torch.empty(rows, WIDTH, dtype=torch.float16, device=down.device)
    _run(
        "v41pf23_ffn_sum",
        _need("down", down, (rows * 6, WIDTH), torch.float16),
        _need("weights", weights, (rows, 6), torch.float32),
        _need("shared", shared, (rows, WIDTH), torch.float16),
        out.data_ptr(),
        rows,
    )
    return out


def coefficient_partials(residual: Tensor, fn: Tensor, dots: Tensor, squares: Tensor) -> None:
    rows, single = residual.shape[0], torch.float32
    _run(
        "v41pf23_fold",
        _need("residual", residual, (rows, 4, WIDTH), single),
        _need("fn", fn, (24, 4 * WIDTH), single),
        _need("dots", dots, (rows, 20, 24), single),
        _need("squares", squares, (rows, 20), single),
        rows,
    )
