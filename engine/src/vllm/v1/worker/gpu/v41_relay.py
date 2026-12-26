# SPDX-License-Identifier: Apache-2.0
"""One way of a rail for many messages under way at once: a card asks its partner on the other board, the partner answers.

The copy engines carry a message through pinned host memory in parts, as PP_BULK does (v41_bulk.py), but straight into the tensors
the taker names, and `slots` messages may lie on the way. Neither end stops its host: every wait stands in a stream of the way's
own, and the caller's stream waits only for the message it needs. Two ways, one there and one back, make a rail.

Both ends must name their messages in the same order, and a message may wait only for messages named before it on either board;
then no two streams can wait for each other, even where a card lays several streams on one queue. Sharing a queue costs the
overlap, though: a stream that waits for a message holds up whatever comes behind it (CUDA_DEVICE_MAX_CONNECTIONS, 8 when unset).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import torch
import torch.distributed as dist

from vllm.v1.worker.gpu.v41_bulk import _PAGE, _TO_CARD, _bytes, _Lane, _write_out, cut, slot_bytes
from vllm.v1.worker.gpu.v41_hop import HostBlock, pair

ON_THE_WAY: Final = 4


class _Way(_Lane):
    """A lane with its own number of slots in host memory."""

    def __init__(self, block: HostBlock, slots: int) -> None:
        super().__init__(block)
        self.slots = slots

    @property
    def slot(self) -> int:
        size = (self.block.size - _PAGE) // self.slots
        return self.block.view.data_ptr() + _PAGE + self.number % self.slots * size


class Give:
    """The sending end. Made at the same time as its partner's ``Take``."""

    def __init__(self, pp: dist.ProcessGroup, partner: int) -> None:
        source, self.room, slots = pair(pp, None, partner)  # type: ignore[misc]
        self.lane = _Way(HostBlock.open(source), slots)

    def __call__(self, tensors: Sequence[torch.Tensor]) -> torch.cuda.Event:
        """The next message, as the caller's stream leaves it. The tensors must stay so until the returned event."""
        lane, sizes = self.lane, _bytes(tensors)
        if slot_bytes(sizes) > self.room:
            raise RuntimeError(f"relay: a message of {sizes} bytes, a slot holds {self.room}")
        lane.number += 1
        if lane.number > lane.slots:
            lane.wait(lane.taken, lane.number - lane.slots)
        lane.stream.wait_stream(torch.cuda.current_stream())
        _write_out(lane, tensors, sizes, lane.slot)
        return lane.stream.record_event()


class Take:
    """The receiving end; it owns the host memory. `most`: the bytes of each tensor of the largest message."""

    def __init__(self, pp: dist.ProcessGroup, partner: int, most: Sequence[int], slots: int = ON_THE_WAY) -> None:
        self.room = room = slot_bytes(most)
        block = HostBlock.make(_PAGE + slots * -(-room // _PAGE) * _PAGE)
        self.lane = _Way(block, slots)
        pair(pp, (block.source, room, slots), partner)

    def __call__(self, out: Sequence[torch.Tensor], free: torch.cuda.Event | None) -> torch.cuda.Event:
        """The next message into `out`, beside the caller's stream; whoever reads `out` waits for the returned event.
        `free`: when the last reader of what `out` holds now is done, None if nobody reads it."""
        lane, sizes = self.lane, _bytes(out)
        if slot_bytes(sizes) > self.room:
            raise RuntimeError(f"relay: a message of {sizes} bytes, a slot holds {self.room}")
        lane.number += 1
        if free is not None:
            lane.stream.wait_event(free)
        slot = lane.slot
        for part in cut(sizes):
            lane.parts += 1
            lane.wait(lane.sent, lane.parts)
            for p in part:
                lane.copy(out[p.field].data_ptr() + p.start, slot + p.place, p.count, _TO_CARD)
        lane.write(lane.taken, lane.number)
        return lane.stream.record_event()
