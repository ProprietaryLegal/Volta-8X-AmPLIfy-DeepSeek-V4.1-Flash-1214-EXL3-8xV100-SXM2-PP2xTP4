# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_DOWN6: the shared expert's second multiply of a six-row round by kernels/v41down6/down6.cu, with cuBLAS's bytes.

It reads the FP16 weights where the loader put them, as the first to leave the card's second cache.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from vllm.logger import init_logger

logger = init_logger(__name__)
ROWS, WIDTH, HIDDEN = 6, 576, 5120


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.down6_run.argtypes, lib.down6_run.restype = [ct.c_void_p] * 4, ct.c_int
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41down6.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41down6 digest mismatch at {path}")
    return load(path)


def checked(weight: Tensor) -> Tensor:
    if weight.shape != (HIDDEN, WIDTH) or weight.dtype != torch.float16 or not weight.is_contiguous() or weight.data_ptr() % 16:
        raise ValueError(f"VLLM_V41_DOWN6 takes the shared expert's FP16 [5120, 576], got {weight.dtype} {tuple(weight.shape)}")
    return weight


def down6(x: Tensor, weight: Tensor, lib: ct.CDLL | None = None) -> Tensor:
    """``x`` FP16 [6, 576] times ``weight`` FP16 [5120, 576] turned over, the call F.linear makes."""
    if x.shape != (ROWS, WIDTH) or x.dtype != torch.float16 or not x.is_contiguous() or x.device != weight.device:
        raise ValueError(f"down6 takes FP16 [6, 576] on the weights' card, got {x.dtype} {tuple(x.shape)}")
    checked(weight)
    out = x.new_empty((ROWS, HIDDEN))
    if code := (lib or library()).down6_run(x.data_ptr(), weight.data_ptr(), out.data_ptr(), torch.cuda.current_stream(x.device).cuda_stream):
        raise RuntimeError(f"down6: launch failed with {code}")
    if torch.cuda.is_current_stream_capturing():
        logger.info_once("VLLM_V41_DOWN6=1 captured on SM70: the shared expert's second multiply")
    return out
