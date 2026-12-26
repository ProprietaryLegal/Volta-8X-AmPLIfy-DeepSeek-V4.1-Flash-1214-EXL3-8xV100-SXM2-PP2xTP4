# SPDX-License-Identifier: Apache-2.0
"""A layer whose EXL3 experts lie in four parts, one a card (split.py). Every card meets every route and adds its part of each expert's output; the
four-card sum joins them as it joins whole experts. exl3_split.so has the rounds of one to six rows, exl3_split_prompt.so every longer prompt.
VLLM_V41_EXL3_SPLIT_SEND: exl3_split_send.so in the first one's place, the same programs and one that sums a round's six rows and sends them (send6.py).
VLLM_V41_EXL3_ROWS4: exl3_split_send_rows4.so in its place."""

from __future__ import annotations

import ctypes
import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import torch

from . import decode
from .pack import EXPERTS, Bank, H
from .runtime import Workspace, check
from .split import BLOCK, MOST, PITCH
from .stretch import Stretch, put

ROUND = 6  # rows; more is a prompt
_KINDS = {"tr": "int16", "scales": "float16", "off": "int64", "bits": "int32", "blocks": "int32", "local": "int32"}


def _load(reference: ctypes.CDLL, name: str) -> ctypes.CDLL:
    path = Path(reference._name).with_name(name).resolve(strict=True)
    logging.getLogger(__name__).info("EXL3 experts in four parts: %s", path)
    return ctypes.CDLL(str(path))


@cache
def _libraries(reference: ctypes.CDLL) -> tuple[Callable[..., int], Callable[..., int]]:
    p, i = ctypes.c_void_p, ctypes.c_int
    rounds = sending(reference) if decode.sends_parts() else _load(reference, "exl3_split.so")
    runs = rounds.exl3_split_run, _load(reference, "exl3_split_prompt.so").exl3_split_prompt_run
    for run, sizes in zip(runs, (1, 2), strict=True):
        run.argtypes, run.restype = [p] * 7 + [i] + [p] * 5 + [i] * sizes, i
    return runs


@cache
def sending(reference: ctypes.CDLL) -> ctypes.CDLL:
    """exl3_split_products: a round of six rows without its last launch; exl3_split_send: the one that sums and sends."""
    library = _load(reference, "exl3_split_send_rows4.so" if decode.rows4() else "exl3_split_send.so")
    p, i = ctypes.c_void_p, ctypes.c_int
    library.exl3_split_products.argtypes = [p] * 7 + [i] + [p] * 3
    library.exl3_split_send.argtypes = [p, ctypes.POINTER(p), i, p, p, i, p, p, i, p, p, p]
    library.exl3_split_products.restype = library.exl3_split_send.restype = i
    return library


@dataclass(frozen=True, slots=True)
class Parts:
    """This card's part of every EXL3 expert of a layer."""

    workspace: Workspace
    tr: torch.Tensor
    scales: torch.Tensor
    off: torch.Tensor
    bits: torch.Tensor
    blocks: torch.Tensor
    local: torch.Tensor

    @classmethod
    def upload(cls, workspace: Workspace, bank: Bank, room: Stretch | None = None) -> Parts:
        held = len(bank["blocks"])
        shapes = {"tr": bank["tr"].shape, "scales": (3, held, PITCH), "off": (3, held), "bits": (2, held), "blocks": (held,), "local": (EXPERTS,)}
        for name, kind in _KINDS.items():
            t = bank[name]
            if t.shape != shapes[name] or t.dtype != kind or not t.flags.c_contiguous:
                raise ValueError(f"EXL3 parts: {name} expected contiguous {kind} {shapes[name]}, got {t.dtype} {t.shape}")
        widths, blocks, local = bank["bits"], bank["blocks"], bank["local"]
        if not np.isin(widths, (2, 3, 4, 5)).all() or not np.isin(blocks, (MOST - 1, MOST)).all():
            raise ValueError("EXL3 parts: bad widths or blocks")
        if sorted(local[local >= 0].tolist()) != list(range(held)) or local.min() < -1:
            raise ValueError("EXL3 parts: the map of experts does not meet every place once")
        ends = bank["off"] * 2 + widths[[0, 0, 1]].astype(np.int64) * blocks * (H * BLOCK // 16)
        if bank["tr"].ndim != 1 or bank["off"].min() < 0 or ends.max() > bank["tr"].size:
            raise ValueError("EXL3 parts: a matrix lies outside the words")
        _libraries(workspace.lib)
        return cls(workspace, **{name: put(torch.from_numpy(bank[name]), workspace.device, room) for name in _KINDS})

    @property
    def scratch(self) -> torch.Tensor:
        return self.workspace.scratch

    @property
    def nbytes(self) -> int:
        return sum(getattr(self, name).nbytes for name in _KINDS)

    @property
    def bank(self) -> tuple[int, ...]:
        """As every launch takes it: the addresses, then how many experts."""
        return *(t.data_ptr() for t in (self.tr, self.scales, self.off, self.bits, self.blocks, self.local)), len(self.blocks)

    def forward(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, capacity: int | None = None) -> torch.Tensor:
        """``capacity``: a share of the scratch, for up to four times as many rows of a prompt; without it all of it."""
        work, rows = self.workspace, len(x)
        check(x, ids, weights, work.device)
        out = torch.empty_like(x)
        rest = (t.data_ptr() for t in (x, ids, weights, out, work.scratch))
        run, sizes = (_libraries(work.lib)[0], (rows,)) if rows <= ROUND else (_libraries(work.lib)[1], (capacity or work.capacity, rows))
        if status := run(torch.cuda.current_stream(work.device).cuda_stream, *self.bank, *rest, *sizes):
            raise RuntimeError(f"EXL3 parts: launch failed with status {status} at {rows} rows")
        return out
