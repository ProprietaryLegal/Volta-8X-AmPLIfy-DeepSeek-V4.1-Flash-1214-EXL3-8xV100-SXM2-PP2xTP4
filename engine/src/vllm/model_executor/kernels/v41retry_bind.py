# SPDX-License-Identifier: Apache-2.0
"""Byte-preserving SM70 decode projections. No persistent device workspace."""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from vllm.logger import init_logger

logger = init_logger(__name__)


@cache
def _library() -> ct.CDLL:
    path = Path(__file__).with_name("v41retry.so")
    expected = path.with_suffix(".sha256").read_text().strip()
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"v41retry digest mismatch at {path}")
    lib = ct.CDLL(str(path))
    for name, count in (("retry_qkv", 7), ("retry_gate", 3)):
        op = getattr(lib, name)
        op.argtypes = [ct.c_void_p] * count + [ct.c_int, ct.c_void_p]
        op.restype = ct.c_int
    return lib


def _ptr(
    t: Tensor, shape: tuple[int, ...], dtype: torch.dtype, dev: torch.device
) -> int:
    if (
        t.shape != shape
        or t.dtype != dtype
        or t.device != dev
        or not t.is_contiguous()
        or t.data_ptr() % 16
    ):
        raise ValueError(
            f"v41retry requires aligned contiguous {shape} {dtype} on {dev}"
        )
    return t.data_ptr()


def _input(x: Tensor) -> int:
    if not x.is_cuda or torch.cuda.get_device_capability(x.device) != (7, 0):
        raise ValueError("v41retry requires SM70")
    return _ptr(x, (6, 5120), torch.float16, x.device)


@cache
def _witness(role: str) -> None:
    logger.info("VLLM_V41_RETRY_%s=1 captured on SM70", role)


def gate6(x: Tensor, weight: Tensor, out: Tensor) -> None:
    args = (
        _input(x),
        _ptr(weight, (384, 5120), torch.bfloat16, x.device),
        _ptr(out, (6, 384), torch.float32, x.device),
    )
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream().cuda_stream
        rc = _library().retry_gate(*args, 7, stream)
        if rc:
            raise RuntimeError(f"v41retry gate6 CUDA error {rc}")
        if torch.cuda.is_current_stream_capturing():
            _witness("GATE6")


def qkv6(
    x: Tensor,
    codes: Sequence[Tensor],
    scale: Sequence[Tensor],
    out: Sequence[Tensor],
) -> None:
    if not len(codes) == len(scale) == len(out) == 2:
        raise ValueError("v41retry requires Q8 query and key/value planes")
    dev = x.device
    args = (
        _input(x),
        _ptr(codes[0], (1280 * 5120,), torch.uint8, dev),
        _ptr(codes[1], (512 * 5120,), torch.uint8, dev),
        _ptr(scale[0], (1280 * 640,), torch.uint8, dev),
        _ptr(scale[1], (512 * 640,), torch.uint8, dev),
        _ptr(out[0], (6, 1280), torch.float16, dev),
        _ptr(out[1], (6, 512), torch.float16, dev),
    )
    with torch.cuda.device(dev):
        stream = torch.cuda.current_stream().cuda_stream
        rc = _library().retry_qkv(*args, 2, stream)
        if rc:
            raise RuntimeError(f"v41retry qkv6 CUDA error {rc}")
        if torch.cuda.is_current_stream_capturing():
            _witness("QKV6")
