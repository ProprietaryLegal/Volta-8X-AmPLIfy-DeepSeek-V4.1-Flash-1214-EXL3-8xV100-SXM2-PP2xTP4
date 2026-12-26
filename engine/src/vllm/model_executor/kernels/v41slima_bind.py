# SPDX-License-Identifier: Apache-2.0
"""A target layer's attention for the six rows of a round, in one launch of little program (v41slima.so): v41dk23's attend6, the same bytes."""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from vllm.logger import init_logger

logger = init_logger(__name__)
ROWS, HEADS, DIM, FAR, NEAR, PACKED = 6, 16, 512, 512, 128, 288


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.slim_attend6.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_int, ct.c_int, ct.c_void_p]
    lib.slim_attend6.restype = ct.c_int
    return lib


@cache
def _library() -> ct.CDLL:
    path = Path(__file__).with_name("v41slima.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41slima digest mismatch at {path}")
    return load(path)


@cache
def _witness() -> None:
    logger.info("VLLM_V41_SLIM_ATTEND6=1 captured on SM70: attend6")


def attend6(
    q: Tensor, ring: Tensor, values: Tensor, positions: Tensor, valid: Tensor, topk: Tensor, hot: Tensor, sink: Tensor, angles: Tensor,
    ratio: int, insert: bool, scores: Tensor, arrived: Tensor, out: Tensor,
) -> None:  # fmt: skip
    f16, f32, i32 = torch.float16, torch.float32, torch.int32
    rows = hot.shape[0]
    if not q.is_cuda or torch.cuda.get_device_capability(q.device) != (7, 0):
        raise ValueError("v41slima requires SM70")
    if ratio not in (1, 2) or not 512 <= rows <= 1 << 30 or rows & rows - 1:
        raise ValueError(f"v41slima: ratio 1 or 2 and a power of two of packed rows, got {ratio} and {rows}")
    wanted = (
        (q, (ROWS, HEADS, DIM), f16, 16), (ring, (256, DIM), f16, 16), (values, (ROWS, DIM), f16, 16), (positions, (ROWS,), torch.int64, 8),
        (valid, (ROWS,), torch.bool, 1), (topk, (ROWS, FAR), i32, 16), (hot, (rows, PACKED), torch.uint8, 16), (sink, (HEADS,), f32, 16),
        (angles, (angles.shape[0], 64), f32, 4), (scores, (ROWS, HEADS, NEAR + FAR), f32, 16), (arrived, (ROWS,), i32, 16), (out, (ROWS, HEADS, DIM), f16, 16),
    )  # fmt: skip
    for t, shape, dtype, align in wanted:
        if t.shape != shape or t.dtype != dtype or t.device != q.device or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41slima requires aligned contiguous {shape} {dtype} on {q.device}, got {tuple(t.shape)} {t.dtype}")
    if angles.shape[0] < ROWS:
        raise ValueError("v41slima: a row of angles for each of the six")
    with torch.cuda.device(q.device):
        places = (ct.c_void_p * len(wanted))(*(t.data_ptr() for t, *_ in wanted))
        rc = _library().slim_attend6(places, rows, ratio, insert, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"v41slima CUDA error {rc}")
        if torch.cuda.is_current_stream_capturing():
            _witness()
