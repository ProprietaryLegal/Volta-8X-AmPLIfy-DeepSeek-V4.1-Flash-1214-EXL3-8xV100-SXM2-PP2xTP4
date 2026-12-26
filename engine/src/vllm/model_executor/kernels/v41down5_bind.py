# SPDX-License-Identifier: Apache-2.0
"""The end of the expert half of a layer of the drafter in one launch (v41down5.so, kernels/v41down5/down5.cu)."""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path

_P = ct.c_void_p


class Args(ct.Structure):
    _fields_ = [(name, _P) for name in ("both", "weight", "perm", "ids", "off", "code", "scale", "factor", "shared", "shared_scale", "out")]


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.down5_size.restype = ct.c_longlong
    lib.down5.argtypes = [ct.POINTER(Args), _P]
    if lib.down5_size() != ct.sizeof(Args):
        raise RuntimeError(f"v41down5: the library's arguments take {lib.down5_size()} bytes, this file's {ct.sizeof(Args)}")
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41down5.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41down5 digest mismatch at {path}")
    return load(path)
