# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_TWICE_MIX: what lies between two passes of a round that thinks twice (kernels/v41twicemix/mix.cu), in five launches for torch's fifty."""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.models.deepseek_v41.think_twice import Mixer

logger = init_logger(__name__)
STREAMS, WIDTH, MOST = 4, 5120, 6
FP32, FP16 = torch.float32, torch.float16
Stream = Callable[[], int | None]


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    places, stream = ct.POINTER(ct.c_void_p), ct.c_void_p
    lib.mix_prepare.argtypes = lib.mix_finish.argtypes = [places, ct.c_int, stream]
    lib.mix_take.argtypes = [places, ct.c_int, ct.c_float, ct.POINTER(ct.c_int), stream]
    for launch in (lib.mix_prepare, lib.mix_finish, lib.mix_take):
        launch.restype = ct.c_int
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41twicemix.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41twicemix digest mismatch at {path}")
    return load(path)


@cache
def _witness() -> None:
    logger.info("VLLM_V41_TWICE_MIX=1 captured on SM70: from pass to pass in five launches")


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def _places(rows: int, device: torch.device, *wanted: tuple[Tensor, tuple[int, ...], torch.dtype]) -> ct.Array:
    if not 1 <= rows <= MOST:
        raise ValueError(f"v41twicemix: {rows} rows")
    for t, shape, dtype in wanted:
        align = 16 if shape[-1] >= WIDTH else t.element_size()  # the states and gates are read four numbers at a time
        if t.shape != shape or t.dtype != dtype or t.device != device or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41twicemix needs aligned contiguous {shape} {dtype} on {device}, got {tuple(t.shape)} {t.dtype} on {t.device}")
    return (ct.c_void_p * len(wanted))(*(t.data_ptr() for t, _, _ in wanted))


def _launched(code: int) -> None:
    if code:
        raise RuntimeError(f"v41twicemix failed with CUDA {code}")


def enter(anchor: Tensor, before: Tensor, mixer: Mixer, lib: ct.CDLL | None = None, stream: Stream = _stream) -> Tensor:
    """think_twice.enter: the entry of a further pass, FP32 [rows, 4, 5120]."""
    lib, rows, device = lib or library(), len(anchor), anchor.device
    state, whole = (rows, STREAMS, WIDTH), (STREAMS, WIDTH)
    units = torch.empty(rows * STREAMS, 2 * WIDTH, dtype=FP32, device=device)
    factor = torch.empty(rows * STREAMS, dtype=FP32, device=device)
    at = _places(rows, device, (before, state, FP32), (anchor, state, FP32), (units, units.shape, FP32), (factor, factor.shape, FP32))
    _launched(lib.mix_prepare(at, rows, stream()))
    high, out = (units @ mixer.a) @ mixer.b, torch.empty_like(anchor)
    at = _places(
        rows, device, (anchor, state, FP32), (units, units.shape, FP32), (factor, factor.shape, FP32), (high, (rows * STREAMS, WIDTH), FP32),
        (mixer.mix, whole, FP32), (mixer.blend, whole, FP32), (out, state, FP32),
    )  # fmt: skip
    _launched(lib.mix_finish(at, rows, stream()))
    return out


def choose(
    states: Sequence[Tensor], pres: Sequence[Tensor], tokens: Tensor, marks: Sequence[int], push: float,
    lib: ct.CDLL | None = None, stream: Stream = _stream,
) -> tuple[Tensor, Tensor, Tensor]:  # fmt: skip
    """think_twice.choose without a stop rule, and think_twice.inside: the state, the collapse weights and [rows, 1] FP16, 1 for a row inside thinking."""
    lib, rows, device = lib or library(), len(tokens), tokens.device
    state, pre = (rows, STREAMS, WIDTH), (rows, STREAMS)
    made = torch.empty(state, dtype=FP32, device=device), torch.empty(pre, dtype=FP32, device=device), torch.empty(rows, 1, dtype=FP16, device=device)
    if len(states) < 2 or len(pres) != len(states) or len(marks) != 3:
        raise ValueError(f"v41twicemix: {len(states)} states, {len(pres)} weights, {len(marks)} marks")
    at = _places(
        rows, device, (states[0], state, FP32), (states[-2], state, FP32), (states[-1], state, FP32), (pres[0], pre, FP32), (pres[-1], pre, FP32),
        (tokens, (rows,), torch.int32), (made[0], state, FP32), (made[1], pre, FP32), (made[2], (rows, 1), FP16),
    )  # fmt: skip
    _launched(lib.mix_take(at, rows, push, (ct.c_int * 3)(*marks), stream()))
    if tokens.is_cuda and torch.cuda.is_current_stream_capturing():
        _witness()
    return made
