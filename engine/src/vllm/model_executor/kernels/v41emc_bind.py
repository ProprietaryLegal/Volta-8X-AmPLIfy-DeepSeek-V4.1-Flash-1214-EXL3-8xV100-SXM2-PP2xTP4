# SPDX-License-Identifier: Apache-2.0
"""A sampled round's five guesses and their check, a guess kept with chance sum min(p, q) (v41emc.so, coupling.cu)."""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path

CARDS, GUESSES, ROWS, LAWS, RANK = 4, 5, 6, 11, 256
MAIL_BYTES = 16 + 2 * CARDS * LAWS * 16
WIDE, SPAN = 768, 2048  # rows a block of `draw`, values a block of `check`
_P, _I, _F = ct.c_void_p, ct.c_int32, ct.c_float


class Draw(ct.Structure):
    _fields_ = [
        ("box", _P * CARDS), ("rank", _I), ("start", _I), ("count", _I), ("stride", _I), ("vocab", _I), ("dead", _I), ("scale", _F), ("pitch", _I),
        ("logits", _P), ("code", _P), ("row", _P), ("embed", _P), ("token", _P), ("anchor", _P), ("key", _P), ("positions", _P), ("temperature", _P),
        ("slot", _P), ("best", _P), ("arrived", _P), ("flag", _P), ("tokens", _P), ("score", _P), ("drawn", _P), ("trust", _P), ("trust_embed", _P),
        ("row_cost", _P),
    ]  # fmt: skip


class Check(ct.Structure):
    _fields_ = [
        ("box", _P * CARDS), ("rank", _I), ("start", _I), ("count", _I), ("stride", _I), ("rows", _I), ("width", _I), ("dead", _I), ("slot", _I),
        ("scale", _F), ("pitch", _I), ("logits", _P), ("temperature", _P), ("key", _P), ("positions", _P), ("drafts", _P), ("score", _P), ("drawn", _P),
        ("part", _P), ("arrived", _P), ("state", _P), ("norm", _P), ("best", _P), ("tokens", _P), ("kept", _P),
    ]  # fmt: skip


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.emc_sizes.restype, lib.emc_sizes.argtypes = ct.c_longlong, [ct.c_int]
    lib.emc_open.argtypes, lib.emc_draw.argtypes, lib.emc_check.argtypes = [_P], [ct.POINTER(Draw), _P], [ct.POINTER(Check), _P]
    sizes = [lib.emc_sizes(i) for i in range(3)]
    if sizes != [MAIL_BYTES, ct.sizeof(Draw), ct.sizeof(Check)]:
        raise RuntimeError(f"v41emc: the library's sizes {sizes} are not this file's")
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41emc.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41emc digest mismatch at {path}")
    return load(path)
