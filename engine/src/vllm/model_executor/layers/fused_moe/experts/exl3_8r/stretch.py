# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_EXL3_STRETCH: a card's experts lie end to end in one piece of its memory.

PyTorch gives a tensor of 10 MiB or more a piece of its own, rounded up to 2 MiB, and takes smaller ones out of pieces of
20 MiB. A layer brings two of the first kind (the native records, the EXL3 words) and one of the second (the EXL3 scales), so
43 to 65 MiB of a card lie idle between forty of them. Here their sizes are counted first, from the plan and the lists, and one
piece is taken for all. Only addresses differ. A layer that takes another size than was counted stops the load.

VLLM_V41_EXL3_STRETCH=2: the large ones only, those that would have a piece of their own. In the server the dense weights are on
the card already and have left holes; the scales, 123 MiB of the first board, lie in them and cost nothing, unless the stretch takes them
too: with 1 a card of the first board had 84 MiB less free, not more (measured).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
from torch import Tensor

SWITCH = "VLLM_V41_EXL3_STRETCH"
ALIGN = 256
OWN_PIECE = 10 << 20  # bytes from which PyTorch gives a tensor a piece of its own


def least() -> int | None:
    """Bytes from which a tensor lies in the stretch; None: there is no stretch."""
    modes = {"0": None, "1": 0, "2": OWN_PIECE}
    if (mode := os.environ.get(SWITCH, "0")) not in modes:
        raise ValueError(f"{SWITCH} must be 0, 1 or 2, got {mode!r}")
    return modes[mode]


def rounded(size: int) -> int:
    return -(-size // ALIGN) * ALIGN


def share(size: int, least: int) -> int:
    """What a tensor of ``size`` bytes takes of a stretch."""
    return rounded(size) if size >= least else 0


@dataclass(slots=True)
class Stretch:
    memory: Tensor  # uint8
    least: int
    taken: int = 0

    @classmethod
    def of(cls, size: int, device: torch.device, least: int) -> Stretch:
        return cls(torch.empty(size, dtype=torch.uint8, device=device), least)

    def take(self, size: int) -> Tensor:
        start, self.taken = self.taken, self.taken + rounded(size)
        if size < 1 or self.taken > self.memory.numel():
            raise ValueError(f"{SWITCH}: {size} bytes at {start} do not fit in {self.memory.numel()}")
        return self.memory[start : start + size]


def empty(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, room: Stretch | None) -> Tensor:
    size = torch.Size(shape).numel() * dtype.itemsize
    if room is None or size < room.least:
        return torch.empty(shape, dtype=dtype, device=device)
    return room.take(size).view(dtype).view(shape)


def put(t: Tensor, device: torch.device, room: Stretch | None) -> Tensor:
    if room is None:
        return t.to(device)
    return empty(tuple(t.shape), t.dtype, device, room).copy_(t)
