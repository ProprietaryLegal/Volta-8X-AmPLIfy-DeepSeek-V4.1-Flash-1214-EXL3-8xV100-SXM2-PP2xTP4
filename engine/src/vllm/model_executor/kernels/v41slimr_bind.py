# SPDX-License-Identifier: Apache-2.0
"""The router of a target layer for the six rows of a round, in little program (v41slimr.so).

gate6 stands for v41retry's (the 384 scores of a row), pick6 for the router's _astra_pick6 and
_live_pick6 (its six experts and their weights): the same bytes, 5.7 KB of program in place of 20.8.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import os
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)
ROWS, WIDTH, EXPERTS, TOP = 6, 5120, 384, 6


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.slim_gate6.argtypes = [ct.c_void_p] * 4
    lib.slim_pick6.argtypes = [ct.c_void_p] * 4 + [ct.c_int] + [ct.c_void_p] * 3
    lib.slim_gate6.restype = lib.slim_pick6.restype = ct.c_int
    return lib


@cache
def _library() -> ct.CDLL:
    path = Path(__file__).with_name("v41slimr.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41slimr digest mismatch at {path}")
    return load(path)


def prepare() -> None:
    """At a gate's birth: the launches this stands for must be the chosen ones, and the library whole."""
    missing = [n for n in ("VLLM_V41_GATE6", "VLLM_V41_ROUTE6") if not getattr(envs, n)]
    missing += [f"{n}={v}" for n, v in (("VLLM_V41_ROUTE_FAST", "1"), ("VLLM_V41_ROUTE_WARPS", "4")) if os.getenv(n) != v]
    if missing:
        raise ValueError(f"VLLM_V41_SLIM_ROUTE6 needs {', '.join(missing)}")
    _library()


@cache
def _witness(name: str) -> None:
    logger.info("VLLM_V41_SLIM_ROUTE6=1 captured on SM70: %s", name)


def _places(device: torch.device, *wanted: tuple[Tensor, tuple[int, ...], torch.dtype]) -> list[int]:
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (7, 0):
        raise ValueError("v41slimr requires SM70")
    for t, shape, dtype in wanted:
        align = 16 if len(shape) == 2 else 4
        if t.shape != shape or t.dtype != dtype or t.device != device or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41slimr requires aligned contiguous {shape} {dtype} on {device}, got {tuple(t.shape)} {t.dtype}")
    return [t.data_ptr() for t, *_ in wanted]


def _done(name: str, rc: int) -> None:
    if rc:
        raise RuntimeError(f"v41slimr {name} CUDA error {rc}")
    if torch.cuda.is_current_stream_capturing():
        _witness(name)


def gate6(x: Tensor, weight: Tensor, out: Tensor) -> None:
    f32 = torch.float32
    places = _places(x.device, (x, (ROWS, WIDTH), torch.float16), (weight, (EXPERTS, WIDTH), torch.bfloat16), (out, (ROWS, EXPERTS), f32))
    with torch.cuda.device(x.device):
        _done("gate6", _library().slim_gate6(*places, torch.cuda.current_stream().cuda_stream))


def pick6(logits: Tensor, bias: Tensor, live: tuple[Tensor, Tensor, int] | None, probs: Tensor, ids: Tensor) -> None:
    """live: the rows' token ids, whether rows 1 to 5 are drafts, and the id a dead draft has; its row takes row 0's route."""
    f32, i32 = torch.float32, torch.int32
    given = _places(logits.device, (logits, (ROWS, EXPERTS), f32), (bias, (EXPERTS,), f32))
    rows = [None, None] if live is None else _places(logits.device, (live[0], (ROWS,), i32), (live[1], (1,), i32))
    out = _places(logits.device, (probs, (ROWS, TOP), f32), (ids, (ROWS, TOP), i32))
    with torch.cuda.device(logits.device):
        stream = torch.cuda.current_stream().cuda_stream
        _done("pick6", _library().slim_pick6(*given, *rows, 0 if live is None else live[2], *out, stream))
