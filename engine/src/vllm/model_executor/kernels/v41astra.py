# SPDX-License-Identifier: Apache-2.0
"""Load the verified V100 operators once, before CUDA graph capture."""

import hashlib
from functools import cache
from pathlib import Path

import torch


@cache
def load() -> None:
    library = Path(__file__).with_name("v41astra_ops.so")
    digest = library.with_suffix(".sha256").read_text().strip()
    if hashlib.sha256(library.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Astra library digest mismatch: {library}")
    torch.ops.load_library(str(library))
    for name in (
        "gate6", "group6", "group_prefill", "fwd_qk", "fwd_pv",
        "gather_hot", "setup_indices", "hc6_parts", "hc6_finish", "hc_mix", "hc_project",
        "index_select",
    ):
        if not hasattr(torch.ops.v41astra, name):
            raise RuntimeError(f"{library} did not register {name}")
