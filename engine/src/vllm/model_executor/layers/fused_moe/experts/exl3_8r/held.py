# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_EXL3_HELD: a layer's scales take room for the experts its card holds, not for 96.

A kernel finds a matrix's scales behind the places of the matrices before it. A library's plain entries count 96 places
a matrix; the ones with _held at the end of their name take the number as one more argument, their last. ``off``, ``bits``
and ``local`` keep their shapes, and so does the bank on disk: the same experts lie in the same places, so nothing else
changes. With this build's list a card holds 43 to 81 of them; about 30 MiB a card come free.
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
from torch import Tensor

from .pack import LOCAL, Bank

SWITCH = "VLLM_V41_EXL3_HELD"


def on() -> bool:
    if (mode := os.environ.get(SWITCH, "0")) not in ("0", "1"):
        raise ValueError(f"{SWITCH} must be 0 or 1, got {mode!r}")
    return mode == "1"


def cut(bank: Bank) -> Bank:
    """``bank`` without the places behind its last expert's. No route leads there."""
    places = int(bank["local"].max()) + 1
    if not 1 <= places <= LOCAL:
        raise ValueError(f"a bank of {places} EXL3 experts")
    return {**bank, "scales": np.ascontiguousarray(bank["scales"][:, :places])}


def entry(library: ctypes.CDLL, name: str, scales: Tensor) -> Callable[..., int]:
    """``name`` of a kernel library for scales as they lie on the card: the plain one for 96 places.

    A library that has no other says so here, while the first layer is loaded."""
    plain = getattr(library, name)
    places = scales.shape[1]
    if places == LOCAL:
        return plain
    if (held := getattr(library, f"{name}_held", None)) is None:
        raise ValueError(f"{SWITCH}=1 cannot stand beside {Path(library._name).name}: that library always counts {LOCAL} places of scales, it has no {name}_held. Take one of the two switches out")
    held.argtypes, held.restype = [*plain.argtypes, ctypes.c_int], plain.restype
    return lambda *arguments: held(*arguments, places)
