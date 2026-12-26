# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_NORM_ONE: a prompt step's norms in one launch each (v41pf25_norm.so).

V41Norm.forward past six rows is eight launches, each of them a pass through the card's memory: to FP32, squares, mean,
+ eps, 1/sqrt, two products, to FP16. The window's keys then take two more, their turn and their FP8 rounding. Here a
warp holds a row in registers from the first load to the only store.

The same bits: the mean's additions run in the order of PyTorch 2.10's reduce kernel, and no product is fused with a sum.
That order is another one under 16 rows, so such steps keep today's launches.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path
from typing import Final

import torch
from torch import Tensor

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor import kernels
from vllm.models.deepseek_v41.step_rope import STEP_COLS, STEP_ROWS

logger = init_logger(__name__)

KNOB: Final = "VLLM_V41_NORM_ONE"
ON: Final[bool] = envs.VLLM_V41_NORM_ONE
MIN_ROWS: Final = 16
MAX_ROWS: Final = STEP_ROWS
WIDTHS: Final = (128, 512, 1280)
WINDOW: Final = 512
EPS: Final = 1e-20  # the library's
TORCH: Final = "2.10."  # whose order of adding it follows
_LIBRARY: Final = Path(kernels.__file__).with_name("v41pf25_norm.so")


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.v41pf25_norm.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 2 + [ct.c_void_p]
    lib.v41pf25_norm.restype = ct.c_int
    return lib


@cache
def _library() -> ct.CDLL:
    if hashlib.sha256(_LIBRARY.read_bytes()).hexdigest() != _LIBRARY.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"{KNOB}: {_LIBRARY} is not the library its .sha256 names")
    return load(_LIBRARY)


@cache
def _witness() -> None:
    logger.info("%s=1 ran", KNOB)


def prepare() -> None:
    """At boot: the PyTorch whose sums it repeats, and its library."""
    if not torch.__version__.startswith(TORCH):
        raise RuntimeError(f"{KNOB} adds in the order of PyTorch {TORCH}x, this is {torch.__version__}")
    _library()


def takes(x: Tensor, eps: float) -> bool:
    """Whether x is rows of a step that a launch is made for."""
    return (
        x.is_cuda
        and x.dtype == torch.float16
        and x.ndim == 2
        and MIN_ROWS <= x.shape[0] <= MAX_ROWS
        and x.shape[1] in WIDTHS
        and x.is_contiguous()
        and eps == EPS
    )


def _run(x: Tensor, weight: Tensor, angles: Tensor | None) -> Tensor:
    rows, width = x.shape
    if weight.shape != (width,) or weight.dtype != torch.float32 or weight.device != x.device or not weight.is_contiguous():
        raise ValueError(f"{KNOB} needs {width} FP32 weights on {x.device}, got {tuple(weight.shape)} {weight.dtype} on {weight.device}")
    out = torch.empty_like(x)
    turn = None if angles is None else angles.data_ptr()
    stream = torch.cuda.current_stream(x.device).cuda_stream
    code = _library().v41pf25_norm(x.data_ptr(), weight.data_ptr(), turn, out.data_ptr(), width, rows, stream)
    if code:
        raise RuntimeError(f"{KNOB}: {rows} rows of {width} failed with CUDA {code}")
    _witness()
    return out


def rms(x: Tensor, weight: Tensor) -> Tensor:
    """V41Norm.forward(x)."""
    return _run(x, weight, None)


def window(x: Tensor, weight: Tensor, angles: Tensor) -> Tensor:
    """attention_qdq(turn(V41Norm.forward(x), angles)): the rows the window's ring keeps."""
    if (
        x.shape[1] != WINDOW
        or angles.ndim != 2
        or angles.shape[0] < x.shape[0]
        or angles.shape[1] != STEP_COLS
        or angles.dtype != torch.float32
        or angles.device != x.device
        or not angles.is_contiguous()
    ):
        raise ValueError(f"{KNOB} cannot turn {tuple(x.shape)} by {tuple(angles.shape)} {angles.dtype}")
    return _run(x, weight, angles)
