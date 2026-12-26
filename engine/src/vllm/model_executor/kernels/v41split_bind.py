# SPDX-License-Identifier: Apache-2.0
"""The query projection of a round's six rows split over a stage's four cards, normed where it is collected (v41split.so).

Every card computes 448 of the 1,792 columns of wq_a and wkv and writes them into a mailbox on all four; the
blocks that take a row's four parts norm the query part as norm.py's short_rms_norm does. The same bytes as
slim.cu's qkv and that norm, in one launch. With VLLM_V41_PAIR6 the library is v41pair6.so (kernels/v41pair6): the same
entries, mailbox and bytes, its warps dealt out to reading and multiplying. With VLLM_V41_WIDE6 it is v41wide6.so
(kernels/v41wide6): the same entries and mailbox, each sum in eight chains in place of four, so its last bit may differ.

The mailbox holds one launch: between two of them the caller has a four-card sum on the same stream, as every
layer does after its attention.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)
ROWS, WIDTH, QUERY, KEY, EPS = 6, 5120, 1280, 512, 1.0e-20
BYTES = (ROWS * (QUERY + KEY) // 8 + 1) * 16  # a mailbox


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.slim_split6.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p), ct.c_void_p]
    lib.slim_split6.restype = lib.slim_split_open.restype = ct.c_int
    lib.slim_split_open.argtypes, lib.slim_split_bytes.restype = [ct.c_void_p], ct.c_longlong
    if lib.slim_split_bytes() != BYTES:
        raise RuntimeError(f"v41split: a mailbox of {lib.slim_split_bytes()} bytes, not {BYTES}")
    return lib


@cache
def _library() -> ct.CDLL:
    if envs.VLLM_V41_PAIR6 and envs.VLLM_V41_WIDE6:
        raise ValueError("VLLM_V41_PAIR6 and VLLM_V41_WIDE6 are two forms of one launch: choose one")
    path = Path(__file__).with_name("v41pair6.so" if envs.VLLM_V41_PAIR6 else "v41wide6.so" if envs.VLLM_V41_WIDE6 else "v41split.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"{path.stem} digest mismatch at {path}")
    return load(path)


@cache
def _witness() -> None:
    logger.info("VLLM_V41_SPLIT_QKV6=1 captured on SM70: a quarter of the query projection on each card")
    if envs.VLLM_V41_PAIR6:
        logger.info("VLLM_V41_PAIR6=1 captured on SM70: warps that only multiply")
    if envs.VLLM_V41_WIDE6:
        logger.info("VLLM_V41_WIDE6=1 captured on SM70: the query projection's sums in eight chains")


def open_box(box: int) -> None:
    """Empty this card's own mailbox, once, before any card writes into it."""
    if rc := _library().slim_split_open(box):
        raise RuntimeError(f"v41split: mailbox, CUDA error {rc}")


def qkv6(boxes: Sequence[int], rank: int, x: Tensor, codes: Sequence[Tensor], scale: Sequence[Tensor], norm: Tensor, eps: float, out: Sequence[Tensor]) -> None:
    """out: the normed query [6, 1280] and the key/value part [6, 512] as wkv leaves it."""
    if not x.is_cuda or torch.cuda.get_device_capability(x.device) != (7, 0):
        raise ValueError("v41split requires SM70")
    if len(boxes) != 4 or len(set(boxes)) != 4 or not 0 <= rank < 4 or any(not p or p % 16 for p in boxes):
        raise ValueError("v41split: four different aligned mailboxes and a rank of four")
    if eps != EPS or not len(codes) == len(scale) == len(out) == 2:
        raise ValueError(f"v41split: the norm's eps is {EPS}, two Q8 segments, two outputs")
    wanted = (
        (x, (ROWS, WIDTH), torch.float16), (codes[0], (QUERY * WIDTH,), torch.uint8), (scale[0], (QUERY * WIDTH // 8,), torch.uint8),
        (codes[1], (KEY * WIDTH,), torch.uint8), (scale[1], (KEY * WIDTH // 8,), torch.uint8), (norm, (QUERY,), torch.float32),
        (out[0], (ROWS, QUERY), torch.float16), (out[1], (ROWS, KEY), torch.float16),
    )  # fmt: skip
    for t, shape, dtype in wanted:
        if t.shape != shape or t.dtype != dtype or t.device != x.device or not t.is_contiguous() or t.data_ptr() % 16:
            raise ValueError(f"v41split requires aligned contiguous {shape} {dtype} on {x.device}, got {tuple(t.shape)} {t.dtype}")
    with torch.cuda.device(x.device):
        places = (ct.c_void_p * len(wanted))(*(t.data_ptr() for t, *_ in wanted))
        rc = _library().slim_split6(rank, (ct.c_void_p * 4)(*boxes), places, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"v41split CUDA error {rc}")
        if torch.cuda.is_current_stream_capturing():
            _witness()
