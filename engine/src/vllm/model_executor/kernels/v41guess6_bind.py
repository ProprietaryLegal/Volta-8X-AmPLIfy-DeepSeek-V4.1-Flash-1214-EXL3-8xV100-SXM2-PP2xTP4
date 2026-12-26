# SPDX-License-Identifier: Apache-2.0
"""The drafter's last norm, a coarse output head and a round's five guesses in two launches (v41guess6.so, kernels/v41guess6/guess6.cu)."""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path

CARDS, ROWS, RANK, HIDDEN, DIRECTIONS = 4, 5, 256, 5120, 768
PLACES, WIDE, LANES = 752, 768, 32  # words a block takes, its threads, a warp
MAIL_BYTES = 16 + 2 * CARDS * 16
_P, _I, _F, _L = ct.c_void_p, ct.c_int32, ct.c_float, ct.c_int64


class Look(ct.Structure):
    _fields_ = [(name, _P) for name in ("hidden", "norm", "down", "unit", "shift_of", "trust_of", "x", "y", "shift", "trust")]


class Guess(ct.Structure):
    _fields_ = [
        ("box", _P * CARDS), ("rank", _I), ("start", _I), ("count", _I), ("vocab", _I), ("dead", _I), ("pitch", _I), ("scale", _F), ("keyed", _F), ("fresh", _L),
        *((name, _P) for name in (
            "y", "shift", "x", "table", "size", "head", "high", "step", "code", "row", "embed", "token", "anchor", "key", "positions", "temperature", "slot",
            "best", "arrived", "flag", "tokens", "score", "drawn", "trust", "trust_embed", "row_cost",
        )),
    ]  # fmt: skip


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.guess6_sizes.restype, lib.guess6_sizes.argtypes = ct.c_longlong, [ct.c_int]
    lib.guess6_open.argtypes, lib.guess6_look.argtypes, lib.guess6_draw.argtypes = [_P], [ct.POINTER(Look), _P], [ct.POINTER(Guess), _P]
    sizes = [lib.guess6_sizes(i) for i in range(3)]
    if sizes != [MAIL_BYTES, ct.sizeof(Look), ct.sizeof(Guess)]:
        raise RuntimeError(f"v41guess6: the library's sizes {sizes} are not this file's")
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41guess6.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41guess6 digest mismatch at {path}")
    return load(path)
