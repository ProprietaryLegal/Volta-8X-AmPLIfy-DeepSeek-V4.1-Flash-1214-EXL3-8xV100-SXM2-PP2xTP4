# SPDX-License-Identifier: Apache-2.0
"""Load the six-row operators from the library beside this file."""

import hashlib
from functools import cache
from pathlib import Path

import torch


@cache
def load() -> None:
    library = Path(__file__).with_name("v41decode_ops.so")
    expected = library.with_suffix(".sha256").read_text().strip()
    if hashlib.sha256(library.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"v41decode digest mismatch for {library}")
    torch.ops.load_library(str(library))
    for name in ("tile_keys", "qk6", "pv6", "score_push6"):
        if not hasattr(torch.ops.v41decode, name):
            raise RuntimeError(f"{library} did not register {name}")
