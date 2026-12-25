# SPDX-License-Identifier: Apache-2.0
"""Exact full-chunk gate/up projection of the shared expert on EXL3 TP4."""

from __future__ import annotations

import ctypes
import os
from functools import cache
from pathlib import Path

import torch


def _enabled() -> bool:
    key = "VLLM_V41_SHARED_PREFILL"
    value = os.environ.get(key, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{key} must be 0 or 1, got {value!r}")
    if value == "1" and os.environ.get("VLLM_V41_EXL3") != "1":
        raise ValueError(f"{key} requires VLLM_V41_EXL3=1")
    return value == "1"


ENABLED = _enabled()


@cache
def _library() -> ctypes.CDLL:
    path = Path(__file__).resolve().parents[4] / "v41_shared4k.so"
    lib = ctypes.CDLL(str(path.resolve(strict=True)))
    lib.v41_shared4k.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.v41_shared4k.restype = ctypes.c_int
    return lib


def project(
    rows: torch.Tensor,
    weight: torch.Tensor,
    stats: torch.Tensor,
    scratch: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Reuse the same stream and the unused bytes after the packed Q5 low plane."""
    m = rows.shape[0]
    k, n = 5120, 576
    if (
        not rows.is_cuda
        or m not in (4092, 4096)
        or rows.shape != (m, k)
        or output.shape != (m, n)
        or rows.dtype != torch.float16
        or output.dtype != torch.float16
        or weight.shape != (k, n // 8)
        or weight.dtype != torch.int32
        or stats.shape != (k // 32, n)
        or stats.dtype != torch.int64
        or scratch.ndim != 1
        or scratch.dtype != torch.uint8
        or scratch.numel() < weight.nbytes + 2 * k * n
        or any(
            t.device != rows.device or not t.is_contiguous()
            for t in (rows, weight, stats, scratch, output)
        )
        or rows.device.index != torch.cuda.current_device()
    ):
        raise ValueError("Unexpected 1214 shared expert geometry or device")
    # A restored cache entry can live outside scratch. The normal restore
    # starts at offset zero. Neither source may overlap the expanded view.
    expanded = (
        scratch.narrow(0, weight.nbytes, 2 * k * n).view(torch.float16).view(k, n)
    )
    start = expanded.data_ptr()
    if any(
        t.data_ptr() < start + expanded.nbytes and t.data_ptr() + t.nbytes > start
        for t in (rows, output, weight, stats)
    ):
        raise ValueError("Shared expert expansion overlaps live tensors")
    lib = _library()
    torch.ops._C.gguf_affine_dequantize_sm70_out(expanded, weight, stats, 5, 32)
    result = lib.v41_shared4k(
        rows.data_ptr(),
        expanded.data_ptr(),
        output.data_ptr(),
        m,
        torch.cuda.current_stream().cuda_stream,
    )
    if result:
        raise RuntimeError(
            f"Shared SM70 projection failed with CUTLASS status {result}"
        )
