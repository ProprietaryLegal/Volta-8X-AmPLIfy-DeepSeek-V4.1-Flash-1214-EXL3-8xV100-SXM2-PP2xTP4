# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_UNPACK16: a packed dense matrix to FP16 in one pass over card memory.

A prompt step's cuBLAS multiplies need their matrix in FP16. Two kernels made it: one wrote TurboMind's packed layout
to card memory, the next read that back. kernels/v41unpack16/unpack16.cu gives the same values from the resident planes
at once, for one matrix or two side by side.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Final

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)
KNOB: Final = "VLLM_V41_UNPACK16"
ENABLED: Final[bool] = envs.VLLM_V41_UNPACK16
LIBRARY: Final = Path(__file__).parents[2] / "model_executor" / "kernels" / "v41unpack16.so"
BITS: Final = {1: 5, 4: 8}  # by segment format: Q5_K, 8 bits
WARPS: Final = 4  # in a block: small blocks spread evenly over the card's 80 units
Planes = tuple[Tensor, Tensor, Tensor]  # codes, high, scales


class _Bank(ct.Structure):
    _fields_ = [("codes", ct.c_void_p), ("high", ct.c_void_p), ("scale", ct.c_void_p), ("n", ct.c_int64)]


class _Args(ct.Structure):
    _fields_ = [("out", ct.c_void_p), ("ld", ct.c_int64), ("bank", _Bank * 2), ("k", ct.c_int64), ("bits", ct.c_int64)]


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.unpack16_launch.argtypes = [ct.POINTER(_Args), ct.c_int, ct.c_void_p]
    return lib


@cache
def _library() -> ct.CDLL:
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError(f"{KNOB} requires sm_70")
    if hashlib.sha256(LIBRARY.read_bytes()).hexdigest() != LIBRARY.with_suffix(".sha256").read_text().split()[0]:
        raise RuntimeError(f"{KNOB} library digest mismatch at {LIBRARY}")
    logger.info("%s=1 active", KNOB)
    return load(LIBRARY)


def arguments(out: Tensor, matrices: Sequence[Planes], fmt: int) -> _Args:
    """``matrices`` side by side in ``out`` [k, n], each as wide as its planes say. Refuses planes of another size."""
    bits, (k, n) = BITS[fmt], out.shape
    if out.dtype != torch.float16 or out.stride(1) != 1 or k % 128 or not 1 <= len(matrices) <= 2:
        raise ValueError(f"{KNOB} cannot write {tuple(out.shape)} {out.dtype} from {len(matrices)} matrices")
    banks = (_Bank * 2)()
    for bank, (codes, high, scales) in zip(banks, matrices):
        tiles, rest = divmod(scales.numel(), k // 128 * 512)
        sizes = (tiles * k // 128 * 512 * (4 if bits == 5 else 8), tiles * k // 128 * 512 if bits == 5 else 0)
        if (
            rest
            or (codes.numel(), high.numel()) != sizes
            or any(t.dtype != torch.uint8 or t.device != out.device or not t.is_contiguous() for t in (codes, high, scales))
        ):
            raise ValueError(f"{KNOB}: {codes.numel()} + {high.numel()} + {scales.numel()} bytes are no {bits}-bit matrix of {k} rows")
        bank.codes, bank.scale, bank.n = codes.data_ptr(), scales.data_ptr(), tiles * 32
        bank.high = high.data_ptr() if bits == 5 else None
    if sum(bank.n for bank in banks) != n:
        raise ValueError(f"{KNOB}: planes of {[bank.n for bank in banks]} columns do not fill {n}")
    return _Args(out.data_ptr(), out.stride(0), banks, k, bits)


def unpack(out: Tensor, matrices: Sequence[Planes], fmt: int) -> None:
    code = _library().unpack16_launch(
        ct.byref(arguments(out, matrices, fmt)), WARPS, torch.cuda.current_stream(out.device).cuda_stream
    )
    if code:
        raise RuntimeError(f"{KNOB}: the launch failed with CUDA {code}")
