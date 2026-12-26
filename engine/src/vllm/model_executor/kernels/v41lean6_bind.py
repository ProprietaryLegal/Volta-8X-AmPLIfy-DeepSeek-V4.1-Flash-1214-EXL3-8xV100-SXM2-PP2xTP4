# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_LEAN6: a round's wq_b, wo_a, wo_b and the shared expert's gate + up by kernels/v41lean6/lean6.cu.

v41slim_bind makes the launches, with the same arguments and the same bytes in every output as v41slim.so. The kernel's
unpacking holds for steps of the weights up to MOST_STEP; check refuses a plane beyond it when the server starts.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Iterable
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

MOST_STEP = 65504 / 2**20  # step x 2^20 is a finite FP16 number


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.lean_dense.argtypes = [ct.c_int, ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_void_p, ct.c_void_p]
    lib.lean_dense.restype = ct.c_int
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41lean6.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41lean6 digest mismatch at {path}")
    return load(path)


def check(name: str, scales: Iterable[Tensor]) -> None:
    """scales: a Q5_K plane's step and offset of every 32 weights, as bytes."""
    for scale in scales:
        most = scale.view(torch.float16)[::2].abs().max().item()
        if not most <= MOST_STEP:
            raise ValueError(f"VLLM_V41_LEAN6: {name} has a step of {most}, the kernel takes {MOST_STEP} at most")
