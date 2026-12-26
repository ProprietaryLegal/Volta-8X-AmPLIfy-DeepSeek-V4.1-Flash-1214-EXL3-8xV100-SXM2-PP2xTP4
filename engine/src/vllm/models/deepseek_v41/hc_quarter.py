# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_HC_QUARTER: of a prompt chunk's residual a card holds its own rows and no others.

The residual is four FP32 streams, 320 MiB for a chunk of 4,092 rows. Since VLLM_V41_EDGE_ROWS
each of the four cards of a stage fills and reads only its own quarter of it, 80 MiB, inside a
tensor made for all rows. With the switch only the quarter exists, in a room of its own:

- the first stage opens a chunk there and sends a copy of it, so that the next chunk may write;
- the second stage takes the quarter from the wire into the same room. What it kept for a whole
  hand-off, 320 MiB at rest, and the gather that filled it are gone. Short steps and the rounds'
  graphs, 1,024 rows at most, use the room too, whole.

One multiply still wants a tensor of the whole chunk's shape: the first mix of a layer behind an
edge (a stage's start, an Engram). cuBLAS picks its order of sums from the number of rows, so a
quarter alone gives other bytes. The other rows may hold anything, for their results are dropped.
The room therefore lies right in front of the experts' scratch, which nothing uses at that moment,
and the multiply reads across both.

Exact: the same rows go through the same kernels. Two stages on two boards, EXL3 experts.

VLLM_V41_QUARTER_FROM: shorter steps are divided too, from so many rows on instead of 768. A card then mixes the streams of a
quarter of the rows and gathers its inputs, where every card mixed all of them, and the residual leaves the first stage in parts
(early_rows.py), where every card waited for the whole. measured on the four cards of the second board, a
layer's two transitions with their gathers: 266 rows 374 -> 279 us, 494 623 -> 379, 576 698 -> 414, 767 925 -> 541,
0 words other than the whole's at 14 counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch

from vllm import envs
from vllm.sequence import IntermediateTensors

KNOB: Final = "VLLM_V41_HC_QUARTER"
ON: Final = envs.VLLM_V41_HC_QUARTER
FROM: Final = "VLLM_V41_QUARTER_FROM"
LEAST: Final = 266  # below it a quarter may have 64 rows or fewer, where the coefficients have another kernel


def fewest(asked: int, on: bool) -> int:
    if asked == 0:
        return 768
    if not on:
        raise ValueError(f"{FROM} needs {KNOB}=1")
    if not LEAST <= asked < 768:
        raise ValueError(f"{FROM} takes 0 or {LEAST} to 767 rows, got {asked}")
    return asked


# Rows of a chunk whose residual is divided among the four cards (model._PrefillRows).
FEWEST: Final = fewest(envs.VLLM_V41_QUARTER_FROM, ON)
MOST: Final = 4092
STREAMS: Final = 4
ROWS: Final = 1024  # that the room holds: a quarter of the longest step


def width(tokens: int) -> int:
    """Rows of a chunk on every card but the last, which may have fewer."""
    return (tokens + 3) // 4


def own_rows(tokens: int, rank: int) -> int:
    return min(width(tokens), tokens - rank * width(tokens))


def divided(tokens: int) -> bool:
    """Whether both stages hold a prompt step of so many rows in quarters."""
    return ON and FEWEST <= tokens <= MOST


def room_bytes(hidden_size: int) -> int:
    return ROWS * STREAMS * hidden_size * 4


class OwnRows(IntermediateTensors):
    """A hand-off whose residual has this card's rows only; its other tensors have every row."""


class Received(dict[str, torch.Tensor]):
    """The same from the wire: the residual lies in the room already."""


@dataclass(frozen=True)
class Room:
    """One card's: `block` begins with ROWS rows of the residual, the experts' scratch follows."""

    block: torch.Tensor
    hidden_size: int

    def __post_init__(self) -> None:
        least = MOST * STREAMS * self.hidden_size * 4
        if self.block.dtype != torch.uint8 or self.block.ndim != 1 or self.block.numel() < least:
            raise ValueError(
                f"{KNOB}: a room of {self.block.numel()} bytes does not span a chunk of {MOST} rows, {least} bytes"
            )

    def _span(self, count: int) -> torch.Tensor:
        shape = (count, STREAMS, self.hidden_size)
        return self.block[: 4 * count * STREAMS * self.hidden_size].view(torch.float32).view(shape)

    def rows(self, count: int) -> torch.Tensor:
        if not 0 < count <= ROWS:
            raise ValueError(f"{KNOB}: the room holds {ROWS} rows, not {count}")
        return self._span(count)

    def beside(self, count: int) -> torch.Tensor:
        """Rows behind the room, in the experts' scratch. Good until the experts run."""
        if not 0 < count <= MOST - ROWS:
            raise ValueError(f"{KNOB}: {count} rows beside the room")
        return self._span(ROWS + count)[ROWS:]

    def whole(self, own: torch.Tensor, tokens: int, rank: int) -> torch.Tensor:
        """[tokens, 4, C] with this card's rows in their place and anything elsewhere. Good until the experts run."""
        if len(own) != own_rows(tokens, rank) or not FEWEST <= tokens <= MOST:
            raise ValueError(f"{KNOB}: {len(own)} rows are not card {rank}'s of a chunk of {tokens}")
        span = self._span(tokens)
        first = rank * width(tokens)
        place = span[first : first + len(own)]
        if place.data_ptr() != own.data_ptr():  # card 0's rows lie there already
            place.copy_(own)
        return span


_room: Room | None = None


def lay(front: torch.Tensor, hidden_size: int) -> None:
    """The experts' workspace, once a worker: the block it cut its scratch from."""
    global _room
    _room = Room(front, hidden_size)


def room() -> Room:
    if _room is None:
        raise RuntimeError(f"{KNOB}=1 needs the scratch of the EXL3 experts, and this worker has none")
    return _room


_elsewhere: torch.Tensor | None = None


def open_elsewhere(block: torch.Tensor | None) -> None:
    """Where the next chunk's own rows begin, if not in the room (VLLM_V41_READ_HALF: several chunks at a time)."""
    global _elsewhere
    _elsewhere = block


def opened(count: int) -> torch.Tensor:
    """A chunk's place for ``count`` own rows of its residual, as it enters the first stage."""
    if _elsewhere is None:
        return room().rows(count)
    if len(_elsewhere) != count:
        raise ValueError(f"{KNOB}: a place for {len(_elsewhere)} rows, not {count}")
    return _elsewhere
