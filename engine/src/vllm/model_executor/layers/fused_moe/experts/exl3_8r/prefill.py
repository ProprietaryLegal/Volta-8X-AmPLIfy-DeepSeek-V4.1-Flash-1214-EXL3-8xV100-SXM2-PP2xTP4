# SPDX-License-Identifier: Apache-2.0
"""Select the prompt-only SM70 extension without changing the decode library."""

from __future__ import annotations

import ctypes
import os
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .runtime import Experts


def _enabled() -> bool:
    key = "VLLM_V41_EXL3_PREFILL"
    value = os.environ.get(key, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{key} must be 0 or 1, got {value!r}")
    return value == "1"


ENABLED = _enabled()
# Tiny prompts underfill the four-warp panel. Keep the original path there.
MIN_ROWS = 64


@cache
def _library(base: ctypes.CDLL) -> ctypes.CDLL:
    path = Path(base._name).with_name("exl3_prefill.so").resolve(strict=True)
    lib = ctypes.CDLL(str(path))
    lib.exl3_run.argtypes = base.exl3_run.argtypes
    lib.exl3_run.restype = ctypes.c_int
    return lib


def run_into(
    experts: Experts,
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Forward validated inputs on the same stream and in the same workspace."""
    work = experts.workspace
    if (
        out.shape != x.shape
        or out.device != x.device
        or out.dtype != x.dtype
        or not out.is_contiguous()
        or out.data_ptr() % 8
    ):
        raise ValueError("expected contiguous, aligned EXL3 output matching x")
    error = _library(work.lib).exl3_run(
        torch.cuda.current_stream(work.device).cuda_stream,
        experts.tr.data_ptr(),
        experts.scales.data_ptr(),
        experts.off.data_ptr(),
        experts.bits.data_ptr(),
        experts.local.data_ptr(),
        x.data_ptr(),
        ids.data_ptr(),
        weights.data_ptr(),
        out.data_ptr(),
        work.scratch.data_ptr(),
        work.capacity,
        x.shape[0],
    )
    if error:
        raise RuntimeError(f"EXL3 prefill launch failed at {x.shape[0]} rows ({error})")


def forward(
    experts: Experts, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    run_into(experts, x, ids, weights, out)
    return out
