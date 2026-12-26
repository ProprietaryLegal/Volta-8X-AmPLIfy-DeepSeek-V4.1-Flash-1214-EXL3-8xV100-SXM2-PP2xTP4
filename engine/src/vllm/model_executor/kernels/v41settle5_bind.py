# SPDX-License-Identifier: Apache-2.0
"""Between two halves of a layer of the drafter in one launch (v41settle5.so, kernels/v41settle5/settle5.cu)."""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path

CHUNKS, KINDS, MAILBOX_BYTES = 80, 136, 80 * 4 + 2 * 4 * 5 * 5120 * 4
_P = ct.c_void_p


class Args(ct.Structure):
    _fields_ = [
        ("box", _P * 4),
        *((name, _P) for name in (
            "x", "shared", "residual", "post", "comb", "pre", "fn", "scale", "base", "norm", "hidden", "out", "pre_next", "post_next", "comb_next",
            "sums", "arrived",
        )),
        ("rank", ct.c_int32),
    ]  # fmt: skip


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.settle5_size.restype, lib.settle5_size.argtypes = ct.c_longlong, [ct.c_int]
    lib.settle5.argtypes = [ct.POINTER(Args), _P]
    sizes = [lib.settle5_size(i) for i in range(2)]
    if sizes != [MAILBOX_BYTES, ct.sizeof(Args)]:
        raise RuntimeError(f"v41settle5: the library's sizes {sizes} are not this file's")
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41settle5.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41settle5 digest mismatch at {path}")
    return load(path)
