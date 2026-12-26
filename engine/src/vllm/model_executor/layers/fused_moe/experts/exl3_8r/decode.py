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
_SLIM = "VLLM_V41_EXL3_SLIM"
_ONE = "VLLM_V41_EXL3_ONE"
SEND = "VLLM_V41_EXL3_SEND6"
SPLIT_SEND = "VLLM_V41_EXL3_SPLIT_SEND"
ROWS4 = "VLLM_V41_EXL3_ROWS4"
_EVICT = "VLLM_V41_EXL3_EVICT"
_word: int | None = None  # where a launch of exl3_one that gives up writes 1


@cache
def _load(
    reference: ctypes.CDLL,
    name: Literal[
        "exl3_decode.so",
        "exl3_windows.so",
        "exl3_slim.so",
        "exl3_slim_evict.so",
        "exl3_one.so",
        "exl3_send.so",
        "exl3_send_evict.so",
        "exl3_send_rows4.so",
    ],
) -> ctypes.CDLL:
    path = Path(reference._name).with_name(name).resolve(strict=True)
    library = ctypes.CDLL(str(path))
    library.exl3_run.argtypes = reference.exl3_run.argtypes
    library.exl3_run.restype = reference.exl3_run.restype
    logging.getLogger(__name__).info("EXL3 decode 1-6 rows enabled from %s", path)
    return library


def tell(word: int) -> None:
    """The host word, as this card sees it, that is read before a round's tokens leave."""
    global _word
    _word = word


@cache
def _load_one(reference: ctypes.CDLL) -> ctypes.CDLL:
    """Its blocks wait for each other; past a limit it gives up, and only the word says that the output is wrong."""
    if _word is None:
        raise RuntimeError(f"{_ONE}=1: nobody would read that a launch gave up")
    library = _load(reference, "exl3_one.so")
    library.exl3_tell.argtypes = [ctypes.c_void_p]
    library.exl3_tell.restype = ctypes.c_int
    if status := library.exl3_tell(_word):
        raise RuntimeError(f"exl3_tell returned {status}")
    return library


def _enabled(switch: str) -> bool:
    mode = os.environ.get(switch, "0")
    if mode not in ("0", "1"):
        raise ValueError(f"{switch} must be 0 or 1, got {mode!r}")
    return mode == "1"


def one_launch() -> bool:
    return _enabled(_ONE)


def sends() -> bool:
    return _enabled(SEND)


def sends_parts() -> bool:
    """Experts that lie in four parts end in a launch that sends too (exl3_split_send.so). Without it such a layer sums for itself."""
    if (on := _enabled(SPLIT_SEND)) and not sends():
        raise ValueError(f"{SPLIT_SEND}=1 requires {SEND}=1")
    return on


def evict() -> bool:
    """The same words, but the experts' weights leave the card's second cache at once, so that the round's programs stay in it."""
    return _enabled(_EVICT)


def rows4() -> bool:
    """The same words from programs that multiply four rows at a time (exl3_send_rows4.so, exl3_split_send_rows4.so). A multiply has eight; an expert of a
    round has mostly one or two, and here the machine steps for the other four are out."""
    if (on := _enabled(ROWS4)) and (evict() or not sends()):
        raise ValueError(f"{ROWS4}=1 requires {SEND}=1, without {_EVICT}")
    return on


def prepare(reference: ctypes.CDLL) -> None:
    """With the weights, before any graph is captured: the word's address goes to the card by a copy a capture forbids."""
    if one_launch():
        select(reference, 1)


def select(reference: ctypes.CDLL, rows: int) -> ctypes.CDLL:
    """Dispatch by row count, including a one-to-six row prompt tail."""
    if rows > 6:
        return reference
    enabled = _enabled(_SWITCH)
    windows = _enabled(_WINDOWS)
    if windows and not enabled:
        raise ValueError(f"{_WINDOWS}=1 requires {_SWITCH}=1")
    slim = _enabled(_SLIM)
    if slim and not windows:
        raise ValueError(f"{_SLIM}=1 requires {_WINDOWS}=1")
    one = one_launch()
    if one and not slim:
        raise ValueError(f"{_ONE}=1 requires {_SLIM}=1")
    send = sends()
    if send and (not slim or one):
        raise ValueError(f"{SEND}=1 requires {_SLIM}=1 and not {_ONE}=1")
    if evict() and (one or not slim):
        raise ValueError(f"{_EVICT}=1 requires {_SLIM}=1, without {_ONE}")
    by_four = rows4()
    if one:
        return _load_one(reference)
    # exl3_slim.so's programs, and the launch that sums and sends.
    if send:
        return _load(reference, "exl3_send_evict.so" if evict() else "exl3_send_rows4.so" if by_four else "exl3_send.so")
    # The words of exl3_windows.so from a much smaller program.
    if slim:
        return _load(reference, "exl3_slim_evict.so" if evict() else "exl3_slim.so")
    if windows:
        return _load(reference, "exl3_windows.so")
    if not enabled:
        return reference
    return _load(reference, "exl3_decode.so")
