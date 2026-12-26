# SPDX-License-Identifier: Apache-2.0
"""Graph-safe EXL3 execution. The stage owns one workspace and immutable banks."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import decode, held, prefill
from .stretch import Stretch, put
from .pack import INTER, LOCAL, Bank, H


def subset(bank: Bank, ids: list[int]) -> Bank:
    """One-card probe only. Retain the real records for six selected experts."""
    if len(set(ids)) != 6 or len(ids) != 6:
        raise ValueError("probe needs six distinct local IDs")
    local = np.full_like(bank["local"], -1)
    off = np.zeros_like(bank["off"])
    pieces = []
    start = 0
    for e in ids:
        index = int(bank["local"][e])
        if index < 0:
            raise ValueError(f"expert {e} is on another rank")
        local[e] = index
        for j in range(3):
            a = int(bank["off"][j, index]) * 2
            length = int(bank["bits"][int(j == 2), index]) * H * INTER // 16
            off[j, index] = start // 2
            pieces.append(bank["tr"][a : a + length])
            start += length
    return {**bank, "off": off, "local": local, "tr": np.concatenate(pieces)}


def check(
    x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, device: torch.device
) -> None:
    rows = x.shape[0]
    if not 1 <= rows <= 4096 or device.index != torch.cuda.current_device():
        raise ValueError(
            f"EXL3 expects 1..4096 rows on current device {device}, got {rows}"
        )
    for t, dtype, n in (
        (x, torch.float16, H),
        (ids, torch.int32, 6),
        (weights, torch.float32, 6),
    ):
        if (
            t.device != device
            or t.shape != (rows, n)
            or t.dtype != dtype
            or not t.is_contiguous()
            or t.data_ptr() % (8 if n == H else 4)
        ):
            raise ValueError(f"EXL3 expected aligned {dtype} [{rows},{n}] on {device}")


class Workspace:
    def __init__(
        self, library: Path, device: torch.device, capacity: int, front: int = 0
    ) -> None:
        """``front``: bytes of the caller's right in front of the scratch, in one block with it."""
        if device.type != "cuda" or device.index != torch.cuda.current_device():
            raise ValueError(f"EXL3 needs current CUDA device, got {device}")
        self.capacity = capacity
        self.device = device
        self.lib = ctypes.CDLL(str(library.resolve(strict=True)))
        self.lib.exl3_scratch.argtypes = [ctypes.c_int]
        self.lib.exl3_scratch.restype = ctypes.c_size_t
        self.lib.exl3_run.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 2
        self.lib.exl3_run.restype = ctypes.c_int
        size = int(self.lib.exl3_scratch(capacity))
        if not size or size != 1048576 + capacity * 6 * (4 * H + 10 * INTER):
            raise RuntimeError(f"wrong EXL3 workspace size {size} for {capacity}")
        self.block = torch.empty(front + size, device=device, dtype=torch.uint8)
        self.scratch = self.block[front:]
        decode.prepare(self.lib)


@dataclass(frozen=True, slots=True)
class Experts:
    workspace: Workspace
    tr: torch.Tensor
    scales: torch.Tensor
    off: torch.Tensor
    bits: torch.Tensor
    local: torch.Tensor

    @classmethod
    def from_cpu(
        cls, library: Path, bank: Bank, device: torch.device, capacity: int
    ) -> Experts:
        return cls.upload(Workspace(library, device, capacity), bank)

    @classmethod
    def upload(cls, workspace: Workspace, bank: Bank, room: Stretch | None = None) -> Experts:
        specs = {
            "tr": (bank["tr"].shape, "int16"),
            "scales": ((3, LOCAL, H + INTER), "float16"),
            "off": ((3, LOCAL), "int64"),
            "bits": ((2, LOCAL), "int32"),
            "local": ((384,), "int32"),
        }
        for name, (shape, dtype) in specs.items():
            t = bank[name]
            if t.shape != shape or t.dtype != dtype or not t.flags.c_contiguous:
                raise ValueError(f"EXL3 {name} expected contiguous {dtype} {shape}")
        tr, widths, offsets = bank["tr"], bank["bits"], bank["off"]
        if tr.ndim != 1 or not np.isin(widths, (2, 3, 4, 5)).all():
            raise ValueError("bad trellis shape or bit width")
        ends = offsets * 2 + widths[[0, 0, 1]].astype(np.int64) * (H * INTER // 16)
        if offsets.min() < 0 or ends.max() > tr.size:
            raise ValueError("trellis offset outside allocation")
        if bank["local"].min() < -1 or bank["local"].max() >= LOCAL:
            raise ValueError("route map outside local bank")
        if held.on():
            bank = held.cut(bank)
        made = cls(
            workspace,
            **{
                name: put(torch.from_numpy(bank[name]), workspace.device, room)
                for name in specs
            },
        )
        # A library that cannot take the number of places stops the load, not the first prompt.
        for library in made._libraries():
            held.entry(library, "exl3_run", made.scales)
        return made

    def _libraries(self) -> list[ctypes.CDLL]:
        """Of rounds, short turns and prompts."""
        lib = self.workspace.lib
        return [decode.select(lib, 6), lib, *([prefill._library(lib)] if prefill.ENABLED else [])]

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in (self.tr, self.scales, self.off, self.bits, self.local))

    @property
    def scratch(self) -> torch.Tensor:
        return self.workspace.scratch

    def forward(
        self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, capacity: int | None = None
    ) -> torch.Tensor:
        """``capacity``: a share of the scratch, for up to four times as many rows; without it all of it."""
        capacity = capacity or self.workspace.capacity
        check(x, ids, weights, self.workspace.device)
        rows, device = x.shape[0], self.workspace.device
        if prefill.ENABLED and rows >= prefill.MIN_ROWS:
            return prefill.forward(self, x, ids, weights, capacity)
        out = torch.empty_like(x)
        error = held.entry(decode.select(self.workspace.lib, rows), "exl3_run", self.scales)(
            torch.cuda.current_stream(device).cuda_stream,
            self.tr.data_ptr(),
            self.scales.data_ptr(),
            self.off.data_ptr(),
            self.bits.data_ptr(),
            self.local.data_ptr(),
            x.data_ptr(),
            ids.data_ptr(),
            weights.data_ptr(),
            out.data_ptr(),
            self.scratch.data_ptr(),
            capacity,
            rows,
        )
        if error:
            raise RuntimeError(
                f"EXL3 CUDA launch failed with status {error} at {rows} rows"
            )
        return out
