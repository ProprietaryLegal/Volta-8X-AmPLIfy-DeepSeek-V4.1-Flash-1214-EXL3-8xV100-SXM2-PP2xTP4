# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_DRAFT_SLIM5: the drafter's matrices, router and window attention by kernels/v41draft5/draft5.cu, small programs with the same bytes in every output.

Small takes the place of torch.ops.v41dk23 in the draft chain: ``dense8``, ``open`` and ``attend`` are its own, everything else is passed on.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from vllm.logger import init_logger

logger = init_logger(__name__)
ROWS, ROUTES, EXPERTS, HIDDEN, KEY, HEADS = 5, 15, 128, 5120, 512, 16
WIDTHS = (5120, 4096, 2048, 1280)
ALONE = 576  # the shared expert's second matrix: no other matrix runs near it, and there today's own program is 6 us a layer faster
F16, F32, I32, U8 = torch.float16, torch.float32, torch.int32, torch.uint8


class Plane(ct.Structure):
    _fields_ = [(n, ct.c_void_p) for n in ("codes", "scale", "x", "y")] + [(n, ct.c_int) for n in ("x_ld", "y_ld", "tile0")]


class Dense(ct.Structure):
    _fields_ = [("s", Plane * 2), ("warps", ct.c_int), ("blocks", ct.c_int)]


class Route(ct.Structure):
    _fields_ = [(n, ct.c_void_p) for n in ("x", "gate", "bias", "logits", "probs", "perm", "groups", "off", "count")]


class Attend(ct.Structure):
    _fields_ = [(n, ct.c_void_p) for n in ("q", "own", "cache", "turn", "sink", "positions", "table", "valid", "out")] + [("stride", ct.c_int64), ("block", ct.c_int)]


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.draft5_dense.argtypes = [ct.POINTER(Dense), ct.c_int, ct.c_int, ct.c_void_p]
    lib.draft5_open.argtypes = [ct.POINTER(Plane), ct.c_int, ct.POINTER(Route), ct.c_void_p]
    lib.draft5_attend.argtypes = [ct.POINTER(Attend), ct.c_void_p]
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41draft5.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41draft5 digest mismatch at {path}")
    return load(path)


def _need(name: str, t: Tensor, shape: tuple[int, ...], dtype: torch.dtype, *, align: int = 4, rows_apart: bool = False) -> int:
    """The address of a tensor that is as the kernel reads it; ``rows_apart``: its rows may lie further apart than they are long."""
    if tuple(t.shape) != shape or t.dtype != dtype or t.data_ptr() % align or not (t.is_contiguous() or rows_apart and t.stride(1) == 1 and not t.stride(0) % 8):
        raise ValueError(f"v41draft5 {name}: {tuple(t.shape)} {t.dtype} strides {t.stride()} at {t.data_ptr() % 64} of 64, wanted {shape} {dtype} on {align}")
    return t.data_ptr()


def _planes(outs: list[Tensor], xs: list[Tensor], codes: list[Tensor], scales: list[Tensor]) -> tuple[Plane * 2, int]:
    p, at = (Plane * 2)(), 0
    p[1].tile0 = 1 << 30  # no second matrix
    for i, (y, x, c, s) in enumerate(zip(outs, xs, codes, scales, strict=True)):
        width, tiles = x.shape[1], len(c)
        p[i] = Plane(
            _need("codes", c, (tiles, width // 16, 32, 16), U8, align=16), _need("scales", s, (tiles, width // 32), U8, align=1),
            _need("x", x, (ROWS, width), F16, align=16, rows_apart=True), _need("y", y, (ROWS, tiles * 32), F16, rows_apart=True),
            x.stride(0), y.stride(0), at,
        )  # fmt: skip
        at += tiles
    return p, at


class Small:
    def __init__(self, today, lib: ct.CDLL) -> None:
        self.today, self.lib = today, lib

    def __getattr__(self, name: str):
        return getattr(self.today, name)

    def _done(self, code: int, what: str) -> None:
        if code:
            raise RuntimeError(f"v41draft5 {what}: CUDA error {code}")

    @staticmethod
    def _stream(x: Tensor) -> int | None:
        return torch.cuda.current_stream(x.device).cuda_stream if x.is_cuda else None

    def dense8(self, outs: list[Tensor], xs: list[Tensor], codes: list[Tensor], scales: list[Tensor]) -> None:
        width = xs[0].shape[1]
        if width == ALONE:
            return self.today.dense8(outs, xs, codes, scales)
        if len(xs) > 2 or width not in WIDTHS or any(x.shape[1] != width for x in xs):
            raise ValueError(f"v41draft5 dense: {len(xs)} matrices of {[x.shape[1] for x in xs]} inputs")
        a = Dense()
        a.s, blocks = _planes(outs, xs, codes, scales)
        self._done(self.lib.draft5_dense(ct.byref(a), width, blocks, self._stream(xs[0])), f"dense {width}")

    def attend(self, q: Tensor, own: Tensor, turn: Tensor, positions: Tensor, valid: Tensor, cache: Tensor, table: Tensor, sink: Tensor, block: int, out: Tensor) -> None:
        if cache.dtype != F16 or cache.dim() < 2 or cache.stride(0) % 8 or cache.stride(0) < block * KEY or block < 1 or cache.data_ptr() % 16:
            raise ValueError(f"v41draft5 attend: cache {tuple(cache.shape)} {cache.dtype}, pages {cache.stride(0)} apart, {block} rows a page")
        a = Attend(
            _need("q", q, (ROWS, HEADS * KEY), F16, align=16), _need("own", own, (ROWS, KEY), F16, align=16), cache.data_ptr(), _need("turn", turn, (ROWS, 64), F32),
            _need("sink", sink, (HEADS,), F32), _need("positions", positions, (ROWS,), torch.int64, align=8), _need("table", table, tuple(table.shape), I32),
            _need("valid", valid, (ROWS,), torch.bool, align=1), _need("out", out, (ROWS, HEADS * KEY), F16), cache.stride(0), block,
        )  # fmt: skip
        self._done(self.lib.draft5_attend(ct.byref(a), self._stream(q)), "attend")

    def open(self, x: Tensor, gate: Tensor, bias: Tensor, shared: list[Tensor], codes: list[Tensor], scales: list[Tensor], logits: Tensor, probs: Tensor,
             perm: Tensor, groups: Tensor, off: Tensor, count: Tensor) -> None:  # fmt: skip
        p, blocks = _planes(shared, [x, x], codes, scales)
        a = Route(
            _need("x", x, (ROWS, HIDDEN), F16, align=16), _need("gate", gate, (EXPERTS, HIDDEN), F32, align=8), _need("bias", bias, (EXPERTS,), F32),
            _need("logits", logits, (ROWS, EXPERTS), F32), _need("probs", probs, (ROWS, 3), F32), _need("perm", perm, (ROUTES,), I32),
            _need("groups", groups, (ROUTES,), I32), _need("off", off, (ROUTES + 1,), I32), _need("count", count, (1,), I32),
        )  # fmt: skip
        self._done(self.lib.draft5_open(p, blocks, ct.byref(a), self._stream(x)), "open")


def small(today) -> Small:
    logger.info("VLLM_V41_DRAFT_SLIM5=1 active: the drafter's matrices, router and window attention in small programs")
    return Small(today, library())
