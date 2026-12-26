# SPDX-License-Identifier: Apache-2.0
"""The six-row dense projections in little program (v41slim.so): the calls of v41tiles and v41retry, the same bytes."""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)
QKV, WQ_B, WO_A, WO_B, UP = range(5)
NAMES = ("qkv", "wq_b", "wo_a", "wo_b", "shared")


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.slim_dense.argtypes = [ct.c_int, ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_void_p, ct.c_void_p]
    lib.slim_dense.restype = ct.c_int
    return lib


@cache
def _library() -> ct.CDLL:
    path = Path(__file__).with_name("v41slim.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41slim digest mismatch at {path}")
    return load(path)


def _dense(kind: int) -> Callable[..., int]:
    """The library's entry; with VLLM_V41_LEAN6 the leaner one's for the four Q5_K launches."""
    if kind == QKV or not envs.VLLM_V41_LEAN6:
        return _library().slim_dense
    from vllm.model_executor.kernels import v41lean6_bind

    return v41lean6_bind.library().lean_dense


@cache
def _witness(kind: int) -> None:
    logger.info("%s=1 captured on SM70: %s", "VLLM_V41_SLIM_EXPERTS6" if kind == UP else "VLLM_V41_SLIM6", NAMES[kind])
    if kind != QKV and envs.VLLM_V41_LEAN6:
        logger.info("VLLM_V41_LEAN6=1 captured on SM70: %s", NAMES[kind])


def _launch(kind: int, x: Tensor, width: int, planes: Sequence[Sequence[Tensor | None]], sizes: Sequence[int], outs: Sequence[tuple[Tensor, int]]) -> None:
    """`planes`: codes, high bits (or None) and scales of each segment; `sizes`: the weights of each."""
    dev = x.device
    if not x.is_cuda or torch.cuda.get_device_capability(dev) != (7, 0):
        raise ValueError("v41slim requires SM70")

    def at(t: Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> int:
        if t.shape != shape or t.dtype != dtype or t.device != dev or not t.is_contiguous() or t.data_ptr() % 16:
            raise ValueError(f"v41slim {NAMES[kind]} requires aligned contiguous {shape} {dtype} on {dev}")
        return t.data_ptr()

    places: list[int | None] = []
    for (codes, high, scale), n in zip(planes, sizes, strict=True):
        places.append(at(codes, (n if high is None else n // 2,), torch.uint8))
        places.append(None if high is None else at(high, (n // 8,), torch.uint8))
        places.append(at(scale, (n // 8,), torch.uint8))
    out = [at(y, (6, wide), torch.float16) for y, wide in outs] + [None]
    with torch.cuda.device(dev):
        rc = _dense(kind)(
            kind, at(x, (6, width), torch.float16), (ct.c_void_p * 6)(*places), out[0], out[1], torch.cuda.current_stream().cuda_stream
        )
        if rc:
            raise RuntimeError(f"v41slim {NAMES[kind]} CUDA error {rc}")
        if torch.cuda.is_current_stream_capturing():
            _witness(kind)


def qkv6(x: Tensor, codes: Sequence[Tensor], scale: Sequence[Tensor], out: Sequence[Tensor]) -> None:
    if not len(codes) == len(scale) == len(out) == 2:
        raise ValueError("v41slim requires Q8 query and key/value planes")
    _launch(QKV, x, 5120, [(c, None, s) for c, s in zip(codes, scale)], [1280 * 5120, 512 * 5120], [(out[0], 1280), (out[1], 512)])


def dense6(x: Tensor, codes: Sequence[Tensor], high: Sequence[Tensor], scale: Sequence[Tensor], out: Sequence[Tensor]) -> None:
    if not len(codes) == len(high) == len(scale) == len(out) == 1 or x.shape[-1] not in (1280, 2048):
        raise ValueError("v41slim requires one Q5_K segment of width 1280 or 2048")
    kind, wide = (WQ_B, 8192) if x.shape[-1] == 1280 else (WO_B, 5120)
    _launch(kind, x, x.shape[-1], [(codes[0], high[0], scale[0])], [x.shape[-1] * wide], [(out[0], wide)])


def woa6(x: Tensor, codes: Sequence[Tensor], high: Sequence[Tensor], scale: Sequence[Tensor], out: Tensor) -> None:
    if not len(codes) == len(high) == len(scale) == 2:
        raise ValueError("v41slim requires two Q5_K segments")
    _launch(WO_A, x, 8192, list(zip(codes, high, scale)), [4096 * 1024] * 2, [(out, 2048)])


def shared6(x: Tensor, codes: Sequence[Tensor], high: Sequence[Tensor], scale: Sequence[Tensor], out: Sequence[Tensor]) -> None:
    if not len(codes) == len(high) == len(scale) == len(out) == 2:
        raise ValueError("v41slim requires the shared expert's two Q5_K segments")
    _launch(UP, x, 5120, list(zip(codes, high, scale)), [5120 * 576] * 2, [(out[0], 576), (out[1], 576)])
