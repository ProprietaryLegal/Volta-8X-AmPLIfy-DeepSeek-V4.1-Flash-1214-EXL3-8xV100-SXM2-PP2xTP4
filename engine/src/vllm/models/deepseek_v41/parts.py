# SPDX-License-Identifier: Apache-2.0
"""A forward with places to stop between its layers (VLLM_V41_READ_SLICES).

A prompt chunk is a generator: it stops behind a layer, the board gives the chats that write their round, and the chunk goes on.
Its own variables stay in the generator. What it shares with every other forward is put by and put back by v41_read_lane.Shelf.
"""

from __future__ import annotations

from collections.abc import Generator
from typing import NamedTuple, TypeVar

_T = TypeVar("_T")


class Progress(NamedTuple):
    """Where a forward in parts stands: the pieces it has run, and the pieces it has on this stage."""

    done: int
    pieces: int


Parts = Generator[Progress, None, _T]


def count_pieces(start: int, end: int, skip: int | None, halves: bool) -> int:
    """The pieces of a forward over layers [start, end). With ``skip`` it stops behind that layer's attention: that layer has no
    second half. A stage behind the skip has one piece."""
    layers = (end if skip is None else min(end, skip + 1)) - start
    if layers <= 0:
        return 1
    if not halves:
        return layers
    return 2 * layers - (1 if skip is not None and skip < end else 0)


def run_to_end(parts: Parts[_T]) -> _T:
    """A forward in parts, with no stop."""
    while True:
        try:
            next(parts)
        except StopIteration as end:
            return end.value
