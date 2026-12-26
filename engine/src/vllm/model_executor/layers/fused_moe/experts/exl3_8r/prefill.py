# SPDX-License-Identifier: Apache-2.0
"""Select the prompt-only SM70 extension without changing the decode library."""

from __future__ import annotations

import ctypes
import logging
import os
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from . import held

if TYPE_CHECKING:
    from .runtime import Experts


def _enabled(key: str) -> bool:
    value = os.environ.get(key, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{key} must be 0 or 1, got {value!r}")
    return value == "1"


ENABLED = _enabled("VLLM_V41_EXL3_PREFILL")
# exl3_panel.so: the words of exl3_prefill.so with half the integer work.
PANEL = _enabled("VLLM_V41_EXL3_PANEL")
if PANEL and not ENABLED:
    raise ValueError("VLLM_V41_EXL3_PANEL=1 requires VLLM_V41_EXL3_PREFILL=1")
# exl3_wide.so: exl3_panel.so's words, its longest tiles first and, in a long chunk, 64 columns a warp.
WIDE = _enabled("VLLM_V41_EXL3_WIDE")
if WIDE and not PANEL:
    raise ValueError("VLLM_V41_EXL3_WIDE=1 requires VLLM_V41_EXL3_PANEL=1")
# exl3_prompt.so: exl3_panel.so's words with fewer launches; it takes the place of both others. In a chunk it does the native experts
# too, in the same launches; a turn's native experts keep their own, which need fewer cycles where an expert has few rows.
PROMPT = _enabled("VLLM_V41_EXL3_PROMPT")
if PROMPT and not PANEL:
    raise ValueError("VLLM_V41_EXL3_PROMPT=1 requires VLLM_V41_EXL3_PANEL=1")
# exl3_native_prompt.so: exl3_native_rows' words for a prompt's native rows, wherever the launch above does not make them: in a turn, and at
# any length in a layer whose EXL3 experts lie in parts.
NATIVE_ROWS = _enabled("VLLM_V41_EXL3_NATIVE_PROMPT")
if NATIVE_ROWS and not os.environ.get("VLLM_V41_EXL3_NATIVE"):
    raise ValueError("VLLM_V41_EXL3_NATIVE_PROMPT=1 requires VLLM_V41_EXL3_NATIVE")
# A turn's official rows on a stream beside its EXL3 rows (mixed.py).
BESIDE = _enabled("VLLM_V41_EXL3_PROMPT_BESIDE")
if BESIDE and not os.environ.get("VLLM_V41_EXL3_NATIVE"):
    raise ValueError("VLLM_V41_EXL3_PROMPT_BESIDE=1 requires VLLM_V41_EXL3_NATIVE")
NATIVE_LEAST = 64  # under it the native launch of a round is as fast
# Tiny prompts underfill the four-warp panel. Keep the original path there.
MIN_ROWS = 64
CHUNK_ROWS = 1536


@cache
def _library(base: ctypes.CDLL) -> ctypes.CDLL:
    name = "exl3_prompt.so" if PROMPT else "exl3_wide.so" if WIDE else "exl3_panel.so" if PANEL else "exl3_prefill.so"
    path = Path(base._name).with_name(name).resolve(strict=True)
    lib = ctypes.CDLL(str(path))
    logging.getLogger(__name__).info("EXL3 prompt rows enabled from %s", path)
    lib.exl3_run.argtypes = base.exl3_run.argtypes
    lib.exl3_run.restype = ctypes.c_int
    return lib


def run_into(
    experts: Experts,
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    out: torch.Tensor,
    capacity: int,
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
    error = held.entry(_library(work.lib), "exl3_run", experts.scales)(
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
        capacity,
        x.shape[0],
    )
    if error:
        raise RuntimeError(f"EXL3 prefill launch failed at {x.shape[0]} rows ({error})")


def forward(
    experts: Experts, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, capacity: int
) -> torch.Tensor:
    out = torch.empty_like(x)
    run_into(experts, x, ids, weights, out, capacity)
    return out
