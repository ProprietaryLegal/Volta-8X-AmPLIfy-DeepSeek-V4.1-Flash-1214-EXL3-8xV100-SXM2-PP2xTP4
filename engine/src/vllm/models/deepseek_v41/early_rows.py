# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_PP_EARLY: a turn's rows leave before the last layers of the first stage have run.

What a stage hands on is a residual of four FP32 streams, 81,920 bytes a row, and the board has one way into host memory at 6.2
GB/s: a turn of 900 rows is 12 ms on its way while every card waits. But half a layer only adds to that residual: with its FP16
output, an eighth of the bytes, and 24 numbers a row anyone who has the residual before can make the residual after. So the first
stage sends the residual as it stands before its last OUTPUTS halves, while it computes them, and behind it only what each of them
gave. The second stage repeats the sums, with the first one's own kernels on the same rows of the same rank, and has the same
bytes. All that is still to come when the first stage ends is the output of its last half: 1.5 ms.

Each card sends and receives its own rows alone (``_PrefillRows``): nobody reads the others before the next exchange. With
VLLM_V41_HC_QUARTER a card has no others, and the second stage makes the residual in the room it has for them.

``1``: on. ``check``: every such hand-off is also made the ordinary way, and the two are compared word by word.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, Protocol

import torch

from vllm.models.deepseek_v41 import hc_quarter
from vllm.sequence import IntermediateTensors

SWITCH: Final = "VLLM_V41_PP_EARLY"
# Fewer rows are not split among the cards; from 2,048 on the host waits for its card inside the forward (run_ahead.py).
MIN_ROWS: Final = hc_quarter.FEWEST
MAX_ROWS: Final = 2047
OUTPUTS: Final = 5  # from layer 17's experts on: about 25 ms, the residual of 900 rows takes 13 to 15 into host memory
STREAMS: Final = 4

Mix = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
Field = tuple[tuple[int, ...], torch.dtype]


def carries(rows: int) -> bool:
    return MIN_ROWS <= rows <= MAX_ROWS


def own_rows(rows: int, rank: int) -> slice:
    """_PrefillRows.split: a quarter, rounded up; the last rank may have fewer."""
    width = (rows + 3) // 4
    return slice(rank * width, min((rank + 1) * width, rows))


def stages(rows: int, rank: int, width: int) -> list[list[Field]]:
    """What travels, in its order: the residual, then for each of the last halves its output and its pre, post and comb."""
    part = own_rows(rows, rank)
    n = part.stop - part.start
    output: list[Field] = [
        ((n, width), torch.float16),
        ((n, STREAMS), torch.float32),
        ((n, STREAMS), torch.float32),
        ((n, STREAMS, STREAMS), torch.float32),
    ]
    return [[((n, STREAMS, width), torch.float32)], *[output] * OUTPUTS]


def checked(tensors: Sequence[torch.Tensor], fields: Sequence[Field]) -> None:
    got = [(tuple(t.shape), t.dtype) for t in tensors]
    if got != list(fields) or not all(t.is_contiguous() for t in tensors):
        raise RuntimeError(f"{SWITCH}: {got} is not what this part carries, {list(fields)}")


class Wire(Protocol):
    """The sending end of a rail for a hand-off in parts (v41_bulk.PartsOut)."""

    def give(self, tensors: Sequence[torch.Tensor]) -> None: ...


class Departing:
    """The first stage's side, for one forward. The model gives each part as it is made."""

    def __init__(self, rows: int, rank: int, width: int, wire: Wire, twice: bool) -> None:
        self.rows, self.twice = rows, twice
        self._fields, self._wire = stages(rows, rank, width), wire
        self._given = 0
        # In the order of the card's stream, before the model writes these tensors again; held until the hand-off has left.
        self.kept: list[torch.Tensor] = []

    @property
    def complete(self) -> bool:
        return self._given == len(self._fields)

    def _give(self, tensors: Sequence[torch.Tensor]) -> None:
        checked(tensors, self._fields[self._given])
        copies = [t.clone() for t in tensors]
        self.kept += copies
        self._wire.give(copies)
        self._given += 1

    def residual(self, own: torch.Tensor) -> None:
        if self._given:
            raise RuntimeError(f"{SWITCH}: the residual comes first, {self._given} parts have left")
        self._give((own,))

    def output(self, own: torch.Tensor, mix: Mix) -> None:
        if not self._given or self.complete:
            raise RuntimeError(f"{SWITCH}: no output is expected after {self._given} parts")
        self._give((own, *mix))


class Departed(IntermediateTensors):
    """All that the first stage hands on has been given to its Departing."""

    def __init__(self) -> None:
        super().__init__({})

    def again(self) -> None:
        """The graph whose output this is will be replayed."""


@dataclass(frozen=True)
class Part:
    """Lies in the card's landing buffer once ``landed`` is over."""

    landed: torch.cuda.Event
    tensors: list[torch.Tensor]

    def take(self) -> list[torch.Tensor]:
        torch.cuda.current_stream().wait_event(self.landed)
        return self.tensors


@dataclass(frozen=True)
class Arriving:
    """The second stage's side, for one forward."""

    rows: int
    residual: Part
    outputs: list[Part]
    release: Callable[[], None]  # the landing buffer has been read
    compare: Callable[[torch.Tensor, torch.Tensor], None] | None  # own rows of the residual and of the collapse weights


class Incoming(IntermediateTensors):
    """The model makes the residual itself, in ``hidden``: the runner's buffer for the longest step."""

    def __init__(self, hidden: torch.Tensor, arriving: Arriving) -> None:
        if not carries(arriving.rows):
            raise RuntimeError(f"{SWITCH}: {arriving.rows} rows do not come in parts")
        super().__init__({"hidden": hidden})
        self.arriving = arriving


def rebuild(
    own: torch.Tensor, arriving: Arriving,
    inside: Callable[[torch.Tensor, torch.Tensor, Mix], None],
    last: Callable[[torch.Tensor, torch.Tensor, Mix], None],
) -> torch.Tensor:
    """The residual after the first stage, in ``own``; returns the collapse weights of its last half. ``inside`` and ``last``
    add an output to the residual with the kernels the first stage has for it."""
    own.copy_(arriving.residual.take()[0])
    for k, part in enumerate(arriving.outputs, 1):
        y, pre, post, comb = part.take()
        (last if k == len(arriving.outputs) else inside)(y, own, (pre, post, comb))
    collapse = pre.clone()
    arriving.release()
    if arriving.compare is not None:
        arriving.compare(own, collapse)
    return collapse
