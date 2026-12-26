# SPDX-License-Identifier: Apache-2.0
"""A multiply by a cuBLAS program of our choice.

torch.mm leaves the choice to cuBLAS, which picks a program from the shape;
two programs add the products of a sum in two orders, so its bytes change with
the number of rows. cublasGemmEx takes the program's number. Measured on a
V100-SXM2 with the cuBLAS of CUDA 12.6: 100 to 107
give the bytes of the packed multiply at every row count from 65 to 4,096, for
every dense matrix of the model; 108 to 115 do not. ``single``: the FP32
multiplies of the router and the compressors (turn_gate).
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import torch

EXACT = range(100, 108)  # CUBLAS_GEMM_ALGO0_TENSOR_OP to ALGO7_TENSOR_OP
# cuBLAS's own choice among its tensor-core programs, often the fastest, is exact only
# for some shapes: [K, N] to the first and last row count (same measurement).
OWN_CHOICE = 99  # CUBLAS_GEMM_DEFAULT_TENSOR_OP
OWN_CHOICE_ROWS = {
    (5120, 1792): (273, 4096),  # wq_a and wkv
    (4096, 1024): (513, 4096),  # a group of wo_a where it lies: rows 8,192 and columns 2,048 apart
}
# FP32, program: least and most rows measured, all in one order.
SINGLE = {1: (67, 1023)}  # CUBLAS_GEMM_ALGO1
_FULL, _HALF, _SUM32 = 0, 2, 68  # CUDA_R_32F, CUDA_R_16F, CUBLAS_COMPUTE_32F
_MATH = 1 | 16  # tensor cores; FP32 sums, never reduced


class _Handle:
    """One a stream: cuBLAS lets only one stream at a time use a handle."""

    def __init__(self, stream: torch.cuda.Stream) -> None:
        # The library torch has loaded, whose programs were measured.
        paths = {
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "libcublas.so" in line
        }
        if len(paths) != 1:
            raise RuntimeError(f"expected one cuBLAS in this process, found {len(paths)}")
        self.lib, self.handle = ctypes.CDLL(paths.pop()), ctypes.c_void_p()
        self._told(self.lib.cublasCreate_v2(ctypes.byref(self.handle)))
        self._told(
            self.lib.cublasSetStream_v2(self.handle, ctypes.c_void_p(stream.cuda_stream))
        )
        self._told(self.lib.cublasSetMathMode(self.handle, _MATH))
        self.one, self.zero = ctypes.c_float(1), ctypes.c_float(0)

    @staticmethod
    def _told(status: int) -> None:
        if status:
            raise RuntimeError(f"cuBLAS status {status}")

    def multiply(
        self, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, program: int
    ) -> None:
        (m, k), n = x.shape, w.shape[1]
        i = ctypes.c_int

        def p(t: torch.Tensor) -> ctypes.c_void_p:
            return ctypes.c_void_p(t.data_ptr())

        # Row-major x[m, k] w[k, n] is cuBLAS's column-major w[n, k] x[k, m].
        self._told(
            self.lib.cublasGemmEx(
                self.handle, i(0), i(0), i(n), i(m), i(k), ctypes.byref(self.one),
                p(w), i(_HALF), i(w.stride(0)), p(x), i(_HALF), i(x.stride(0)), ctypes.byref(self.zero),
                p(out), i(_HALF), i(out.stride(0)), i(_SUM32), i(program),
            )
        )

    def single(
        self, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, program: int
    ) -> None:
        (m, k), n = x.shape, w.shape[0]
        i = ctypes.c_int

        def p(t: torch.Tensor) -> ctypes.c_void_p:
            return ctypes.c_void_p(t.data_ptr())

        # Row-major x[m, k] times w[n, k] turned over, the call F.linear makes.
        self._told(
            self.lib.cublasGemmEx(
                self.handle, i(1), i(0), i(n), i(m), i(k), ctypes.byref(self.one),
                p(w), i(_FULL), i(k), p(x), i(_FULL), i(k), ctypes.byref(self.zero),
                p(out), i(_FULL), i(n), i(_SUM32), i(program),
            )
        )


    def sums(self, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        (m, k), n = x.shape, w.shape[0]
        i = ctypes.c_int

        def p(t: torch.Tensor) -> ctypes.c_void_p:
            return ctypes.c_void_p(t.data_ptr())

        # Row-major x[m, k] times w[n, k] turned over; the FP32 sums leave as they are.
        self._told(
            self.lib.cublasGemmEx(
                self.handle, i(1), i(0), i(n), i(m), i(k), ctypes.byref(self.one),
                p(w), i(_HALF), i(k), p(x), i(_HALF), i(k), ctypes.byref(self.zero),
                p(out), i(_FULL), i(n), i(_SUM32), i(OWN_CHOICE),
            )
        )


_handles: dict[tuple[torch.device, int], _Handle] = {}


def _handle(device: torch.device) -> _Handle:
    stream = torch.cuda.current_stream(device)
    key = (device, int(stream.cuda_stream))
    if key not in _handles:
        _handles[key] = _Handle(stream)
    return _handles[key]


def _lies(t: torch.Tensor, apart: bool) -> bool:
    return t.stride(1) == 1 and t.stride(0) >= t.shape[1] if apart else t.is_contiguous()


def multiply(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, program: int, *, apart: bool = False
) -> None:
    """``out`` = ``x`` ``w`` on the current stream. ``apart``: each may be columns of a wider matrix."""
    if program == OWN_CHOICE:
        first, last = OWN_CHOICE_ROWS.get(tuple(w.shape), (1, 0))
        if not first <= x.shape[0] <= last:
            raise ValueError(f"cuBLAS's own choice is not exact at {x.shape[0]} rows by {tuple(w.shape)}")
    elif program not in EXACT:
        raise ValueError(f"cuBLAS program {program} is not one of the exact ones")
    if not (
        x.ndim == w.ndim == 2
        and x.shape[1] == w.shape[0]
        and out.shape == (x.shape[0], w.shape[1])
        and x.dtype == w.dtype == out.dtype == torch.float16
        and x.device == w.device == out.device
        and all(_lies(t, apart) for t in (x, w, out))
    ):
        raise ValueError("a fixed multiply needs contiguous FP16 matrices that fit")
    if not 64 < x.shape[0] <= 4096:
        raise ValueError(f"{x.shape[0]} rows were not measured")
    _handle(x.device).multiply(x, w, out, program)


def single(x: torch.Tensor, w: torch.Tensor, program: int) -> torch.Tensor:
    """FP32 ``x`` [rows, k] times ``w`` [columns, k] turned over, on the current stream."""
    least, most = SINGLE.get(program, (1, 0))
    if not least <= x.shape[0] <= most:
        raise ValueError(f"cuBLAS program {program} was not measured in FP32 at {x.shape[0]} rows")
    if not (
        x.ndim == w.ndim == 2
        and x.shape[1] == w.shape[1]
        and x.dtype == w.dtype == torch.float32
        and x.device == w.device
        and x.is_contiguous() and w.is_contiguous()
    ):
        raise ValueError("a fixed multiply needs contiguous FP32 matrices that fit")
    out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device)
    _handle(x.device).single(x, w, out, program)
    return out


def sums(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    """FP32 ``out`` [rows, n] = FP16 ``x`` [rows, k] times FP16 ``w`` [n, k] turned over, on the current stream.

    cuBLAS chooses the program, so the order of a sum may change with the number of rows: only for
    what may differ in its last bit, as the drafter's keys may (prompt_keys)."""
    if not (
        x.ndim == w.ndim == 2
        and x.shape[1] == w.shape[1]
        and out.shape == (x.shape[0], w.shape[0])
        and x.dtype == w.dtype == torch.float16
        and out.dtype == torch.float32
        and x.device == w.device == out.device
        and all(t.is_contiguous() for t in (x, w, out))
    ):
        raise ValueError("a multiply to FP32 sums needs contiguous matrices that fit")
    _handle(x.device).sums(x, w, out)
