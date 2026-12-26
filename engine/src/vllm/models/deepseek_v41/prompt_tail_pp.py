# SPDX-License-Identifier: Apache-2.0
"""How a moved prompt tail (prompt_tail.py) passes through the runner and the hand-off."""

from __future__ import annotations

import os
from dataclasses import dataclass

from torch import Tensor

from vllm.sequence import IntermediateTensors

from .prompt_tail import ROWS, Link, Mode, ProtocolError, Take, Wire, setting

MODE = setting(os.environ)


@dataclass(frozen=True)
class Announced:
    """The first stage's header said that a chunk's tail follows. ``take``: the
    copy engines' way for it, None for NCCL."""

    take: Take | None


class Incoming(IntermediateTensors):
    """Nothing has been received yet: the model takes the chunk itself."""

    def __init__(self, destination: Tensor, announced: Announced) -> None:
        if MODE is Mode.OFF or len(destination) != ROWS:
            raise ProtocolError("unexpected prompt tail from the first stage")
        super().__init__({"hidden": destination})
        self.take = announced.take


class Outgoing(IntermediateTensors):
    """The first stage stopped before its last layers; the hand-off sends this."""

    def __init__(self, wire: Wire, link: Link) -> None:
        if MODE is Mode.OFF or wire.header.first != MODE.first:
            raise ProtocolError("unexpected prompt tail to the second stage")
        super().__init__({})
        self.wire = wire
        self.link = link
