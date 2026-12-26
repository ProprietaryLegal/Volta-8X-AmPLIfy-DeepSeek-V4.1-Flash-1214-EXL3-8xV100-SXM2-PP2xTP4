# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_ROWS_ONE: two small steps of a prompt's index layer, a warp a row (v41pf25_rows.so).

The index query's turn and E2M1 rounding were two launches, the second a program of 128 threads for each 32 numbers; the
compressed rows were packed by such a program for each 16. Here a warp takes 128 numbers of a query's head or a whole row.
Same arithmetic, same bytes.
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

KNOB: Final = "VLLM_V41_ROWS_ONE"
ON: Final[bool] = envs.VLLM_V41_ROWS_ONE
MIN_ROWS: Final = 16  # a round's six rows have kernels of their own
MAX_ROWS: Final = STEP_ROWS
WIDTH, PACKED = 512, 288
_LIBRARY: Final = Path(kernels.__file__).with_name("v41pf25_rows.so")


def load(path: Path) -> ct.CDLL:
    lib, p = ct.CDLL(str(path)), ct.c_void_p
    lib.v41pf25_ask.argtypes = [p, p, p, ct.c_int, ct.c_int, p]
    lib.v41pf25_keep.argtypes = [p, p, p, p, ct.c_int, ct.c_int, ct.c_int, p]
    lib.v41pf25_ask.restype = lib.v41pf25_keep.restype = ct.c_int
    return lib


@cache
def _library() -> ct.CDLL:
    if hashlib.sha256(_LIBRARY.read_bytes()).hexdigest() != _LIBRARY.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"{KNOB}: {_LIBRARY} is not the library its .sha256 names")
    return load(_LIBRARY)


@cache
def _witness(what: str) -> None:
    logger.info("%s=1 ran: %s", KNOB, what)


def prepare() -> None:
    """At boot: its library."""
    _library()


def takes(rows: int) -> bool:
    return ON and MIN_ROWS <= rows <= MAX_ROWS


def _need(t: Tensor, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> int:
    if t.shape != shape or t.dtype != dtype or t.device != device or not t.is_contiguous():
        raise ValueError(f"{KNOB} needs {shape} {dtype} in one piece on {device}, got {tuple(t.shape)} {t.dtype} on {t.device}")
    return t.data_ptr()


def _run(name: str, device: torch.device, *args: int) -> None:
    code = getattr(_library(), name)(*args, torch.cuda.current_stream(device).cuda_stream)
    if code:
        raise RuntimeError(f"{KNOB}: {name} failed with CUDA {code}")
    _witness(name)


def ask(query: Tensor, angles: Tensor) -> Tensor:
    """attention_qdq(turn(query, angles), fp4=True, group=32), written over the query FP16 [rows, heads, 128]."""
    rows, heads, _ = query.shape
    at = _need(query, (rows, heads, 128), torch.float16, query.device)
    if len(angles) < rows:
        raise ValueError(f"{KNOB} has {len(angles)} rows of angles for {rows} rows")
    turn = _need(angles, (len(angles), STEP_COLS), torch.float32, query.device)
    _run("v41pf25_ask", query.device, at, turn, at, rows, heads)
    return query


def keep(values: Tensor, positions: Tensor, valid: Tensor, hot: Tensor, ratio: int) -> None:
    """kv_store._insert_c(values, positions, valid, hot) without its host copy."""
    rows, on = len(values), values.device
    if ratio not in (1, 2) or len(hot) * ratio < rows:
        raise ValueError(f"{KNOB} cannot keep {rows} rows at ratio {ratio} in a ring of {len(hot)}")
    _run(
        "v41pf25_keep",
        on,
        _need(values, (rows, WIDTH), torch.float16, on),
        _need(positions, (rows,), torch.int64, on),
        _need(valid, (rows,), torch.bool, on),
        _need(hot, (len(hot), PACKED), torch.uint8, on),
        rows,
        len(hot),
        ratio,
    )
