# SPDX-License-Identifier: Apache-2.0
"""Select the 1–6 row kernel when the engine captures each decode graph."""

import ctypes
import logging
import os
from functools import cache
from pathlib import Path
from typing import Literal

_SWITCH = "VLLM_V41_EXL3_DECODE"
_WINDOWS = "VLLM_V41_EXL3_WINDOWS"


@cache
def _load(
    reference: ctypes.CDLL, name: Literal["exl3_decode.so", "exl3_windows.so"]
) -> ctypes.CDLL:
    path = Path(reference._name).with_name(name).resolve(strict=True)
    library = ctypes.CDLL(str(path))
    library.exl3_run.argtypes = reference.exl3_run.argtypes
    library.exl3_run.restype = reference.exl3_run.restype
    logging.getLogger(__name__).info("EXL3 decode 1-6 rows enabled from %s", path)
    return library


def _enabled(switch: str) -> bool:
    mode = os.environ.get(switch, "0")
    if mode not in ("0", "1"):
        raise ValueError(f"{switch} must be 0 or 1, got {mode!r}")
    return mode == "1"


def select(reference: ctypes.CDLL, rows: int) -> ctypes.CDLL:
    """Dispatch by row count, including a one-to-six row prompt tail."""
    if rows > 6:
        return reference
    enabled = _enabled(_SWITCH)
    if _enabled(_WINDOWS):
        if not enabled:
            raise ValueError(f"{_WINDOWS}=1 requires {_SWITCH}=1")
        return _load(reference, "exl3_windows.so")
    if not enabled:
        return reference
    return _load(reference, "exl3_decode.so")
