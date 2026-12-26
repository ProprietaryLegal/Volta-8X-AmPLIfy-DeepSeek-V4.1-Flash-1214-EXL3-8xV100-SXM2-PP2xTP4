# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What a six-row round needs later is made beside what it needs now. Same launches, same bytes, another stream.

VLLM_V41_MIX_BESIDE=1: a layer's first coefficients. Inside a stage the settle that ends a half makes the next half's. Behind an
Engram and at a stage's first layer there is none: the layer makes its own from the residual, three launches of 25 us in front of
its attention, which does not read them. The settle behind the attention does, and is the next to write the residual. They have a side
stream of their own.

VLLM_V41_TAP_BESIDE=1: the drafter's taps. At three of the last board's layers the four streams of the residual are averaged for the
drafter, three launches of 14 us in front of that layer's attention. They only read the residual, so they go beside it as well, on the
same stream as the mixes; the settle behind the attention, which writes the residual again, waits for them.

VLLM_V41_ENGRAM_BESIDE=1: a round's rows of the two Engram tables and their projections, 27 MB of weights each. They follow from
its tokens alone, which VLLM_V41_OPEN6's opening has handed to the node's reader. Taken and multiplied behind that opening they lie
ready when layers 1 and 14 gather them. The gather meets the other cards and stays on the round's own stream. A take waits for the reader
with eighteen blocks, and a layer beside them runs several times slower. VLLM_V41_ENGRAM_DOOR=1 lets one block wait in front of each take.

Two rules keep the bytes. What a side launch reads is written by nobody until ``here`` has made its reader wait. What it allocates
goes back to the side stream's pool, so ``launch`` begins behind all that the caller's stream carries, the last reader included.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Generic, TypeVar

import torch

T = TypeVar("T")
MIX: Final = "VLLM_V41_MIX_BESIDE"
TAP: Final = "VLLM_V41_TAP_BESIDE"
ENGRAM: Final = "VLLM_V41_ENGRAM_BESIDE"
DOOR: Final = "VLLM_V41_ENGRAM_DOOR"


@dataclass(frozen=True)
class Coming(Generic[T]):
    """Made on the side stream."""

    value: T
    ready: torch.cuda.Event

    def here(self) -> T:
        """The current stream goes on once it is made."""
        torch.cuda.current_stream().wait_event(self.ready)
        return self.value


class Beside:
    def __init__(self) -> None:
        self.stream = torch.cuda.Stream()

    def launch(self, *makes: Callable[[], T]) -> tuple[Coming[T], ...]:
        """One after another, behind what the current stream has launched so far."""
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            return tuple(Coming(make(), self.stream.record_event()) for make in makes)
