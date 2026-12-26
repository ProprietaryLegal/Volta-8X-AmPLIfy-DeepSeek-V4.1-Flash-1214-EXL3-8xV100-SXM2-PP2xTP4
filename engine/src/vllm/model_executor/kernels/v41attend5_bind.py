# SPDX-License-Identifier: Apache-2.0
"""The attention of a layer of the drafter in one launch (v41attend5.so, kernels/v41attend5/attend5.cu)."""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path

_P = ct.c_void_p
MATRICES = ("wq_a", "wkv", "wq_b", "wo_a_0", "wo_a_1", "wo_b")
ROOMS = ("qa", "kv", "keys", "q", "seen", "low")  # work space, FP16


class Args(ct.Structure):
    _fields_ = [
        *((f"{m}_{part}", _P) for m in MATRICES for part in ("codes", "scales")),
        *((name, _P) for name in ("x", "q_norm", "k_norm", "positions", "slots", "rope", "cache", "table", "sink", *ROOMS, "out", "turn", "scores", "arrived")),
        ("stride", ct.c_int64),
        ("length", ct.c_int64),
        ("block", ct.c_int32),
    ]  # fmt: skip


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.attend5_size.restype = ct.c_longlong
    lib.attend5.argtypes = [ct.POINTER(Args), _P]
    if lib.attend5_size() != ct.sizeof(Args):
        raise RuntimeError(f"v41attend5: the library's arguments take {lib.attend5_size()} bytes, this file's {ct.sizeof(Args)}")
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41attend5.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41attend5 digest mismatch at {path}")
    return load(path)
