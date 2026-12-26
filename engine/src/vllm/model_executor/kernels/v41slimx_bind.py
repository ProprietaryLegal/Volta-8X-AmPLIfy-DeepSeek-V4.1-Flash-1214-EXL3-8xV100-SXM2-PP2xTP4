# SPDX-License-Identifier: Apache-2.0
"""The routed experts' two multiplies of a six-row round in little program (v41slimx.so): v41tiles' w13_six and w2_six, the same bytes."""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from vllm.logger import init_logger

logger = init_logger(__name__)
SLOTS, EXPERTS = 36, 384
UNROLL = {False: 4, True: 1}  # steps in a loop body, of the first multiply and of the second: the best of four pairs in whole layers


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.slim_six.argtypes = [ct.c_int, ct.c_int, ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_void_p]
    lib.slim_six.restype = ct.c_int
    return lib


@cache
def _library() -> ct.CDLL:
    path = Path(__file__).with_name("v41slimx.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41slimx digest mismatch at {path}")
    return load(path)


@cache
def _witness(down: bool) -> None:
    logger.info("VLLM_V41_SLIM_EXPERTS6=1 captured on SM70: %s", "w2" if down else "w13")


def six(down: bool, x: Tensor, codes: Tensor, scales: Tensor, global_scales: Tensor, perm: Tensor, ids: Tensor, off: Tensor, out: Tensor) -> None:
    n, k, rows = (5120, 576, SLOTS) if down else (1152, 5120, 6)
    f16, u8, i32 = torch.float16, torch.uint8, torch.int32
    wanted = (
        (codes, (EXPERTS, n, k // 2), u8, 8), (scales, (EXPERTS, n, k // 32), u8, 1), (global_scales, (EXPERTS,), torch.float32, 4),
        (x, (rows, k), f16, 16), (perm, (SLOTS,), i32, 4), (ids, (SLOTS,), i32, 4), (off, (SLOTS + 1,), i32, 4), (out, (SLOTS, n), f16, 4),
    )
    if not x.is_cuda or torch.cuda.get_device_capability(x.device) != (7, 0):
        raise ValueError("v41slimx requires SM70")
    for t, shape, dtype, align in wanted:
        if t.shape != shape or t.dtype != dtype or t.device != x.device or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41slimx requires aligned contiguous {shape} {dtype} on {x.device}")
    with torch.cuda.device(x.device):
        places = (ct.c_void_p * 7)(*(t.data_ptr() for t, *_ in wanted[:7]))
        rc = _library().slim_six(down, UNROLL[down], places, out.data_ptr(), torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"v41slimx {'w2' if down else 'w13'} CUDA error {rc}")
        if torch.cuda.is_current_stream_capturing():
            _witness(down)
