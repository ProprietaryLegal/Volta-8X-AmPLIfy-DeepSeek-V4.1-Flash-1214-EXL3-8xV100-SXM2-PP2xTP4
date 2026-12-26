# SPDX-License-Identifier: Apache-2.0
"""A round's guesses copied from the chat where it goes on as it did before (v41copies.so, kernels/v41copies/copies.cu)."""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path

GUESSES, REACH = 5, 64
_P, _I = ct.c_void_p, ct.c_int32


class Work(ct.Structure):
    _fields_ = [
        ("row", _P), ("words", _P), ("known", _P), ("total", _P), ("best", _P), ("state", _P), ("tokens", _P), ("score", _P), ("drawn", _P),
        ("start", _I), ("count", _I), ("pitch", _I), ("fresh", _I), ("most", _I), ("least", _I), ("dead", _I),
    ]  # fmt: skip


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.copies_size.restype, lib.copies_run.argtypes = ct.c_int, [ct.POINTER(Work), ct.c_int, _P]
    if (size := lib.copies_size()) != ct.sizeof(Work):
        raise RuntimeError(f"v41copies: the library's size {size} is not this file's")
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41copies.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41copies digest mismatch at {path}")
    return load(path)
