# SPDX-License-Identifier: Apache-2.0
"""Layers with native MXFP4 experts (VLLM_V41_EXL3_NATIVE), beside their EXL3 bank or in its place.

An EXL3 expert lies whole on one card, a native one in quarters on all four. Either way a card's output is its
part of the sum, so the two parts are added on the card and the four-card sum after them does not change.
Graph-safe for 1 to 6 rows: fixed buffers, nothing waits for the host.
"""

from __future__ import annotations

import ctypes
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np
import torch
from numpy.typing import NDArray

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.experts import pack_ahead
from vllm.model_executor.layers.fused_moe.experts.expert_pack576 import Layout
from vllm.model_executor.layers.fused_moe.experts.nvfp4_8r_native import _split_records
from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
    qpn_fragment_order,
    rebase_e8m0_for_fp16,
)

from . import decode, held, prefill
from .native_bank import EXPERTS, RECORD
from .parts import Parts
from .runtime import Experts, Workspace, check
from .stretch import Stretch, empty, put, rounded, share

T = TypeVar("T")
GRAPH_ROWS = 6
logger = init_logger(__name__)

SIDE = "VLLM_V41_EXL3_NATIVE_SIDE"
FIRST = "VLLM_V41_EXL3_FIRST"
SIDE_IN_SCRATCH = "VLLM_V41_EXL3_SIDE_IN_SCRATCH"
ROWS4 = "VLLM_V41_EXL3_NATIVE_ROWS4"
_SHAPES = ((1152, 2560), (1152, 160), (5120, 288), (5120, 18))


class _Set(ctypes.Structure):
    """NativeSet of exl3_native.cu."""

    _fields_ = [
        ("codes", ctypes.c_void_p * 2),
        ("scales", ctypes.c_void_p * 2),
        ("globals", ctypes.c_void_p * 2),
        ("slot", ctypes.c_void_p),
        ("count", ctypes.c_int),
    ]


def _on(switch: str) -> bool:
    if (value := os.environ.get(switch, "0")) not in ("0", "1"):
        raise ValueError(f"{switch} must be 0 or 1, got {value!r}")
    return value == "1"


def first() -> bool:
    """Of a round's two kinds of experts EXL3's launches go to the side stream, and it has priority. A card places the blocks of one launch after the
    other: behind the native first multiply, which fills the card, EXL3's would stand until that is nearly through, and its unit that multiplies idles."""
    return _on(FIRST)


def library() -> str:
    """exl3_native_rows4.so: the same words; a round's multiplies in tiles of four rows without the machine steps for the other four, and the activation
    in the first one, no launch of its own."""
    if by_four := _on(ROWS4):
        if decode.evict() or decode.one_launch():
            raise ValueError(f"{ROWS4}=1 goes without VLLM_V41_EXL3_EVICT and VLLM_V41_EXL3_ONE")
    return "exl3_native_evict.so" if decode.evict() else "exl3_native_rows4.so" if by_four else "exl3_native.so"


class OneLaunch:
    """VLLM_V41_EXL3_ONE: both parts of a decode round in one launch of exl3_one.so, with the words of the four."""

    def __init__(self, work: Workspace) -> None:
        self.work = work
        self.lib = decode.select(work.lib, 1)
        self.lib.exl3_run_native.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 2 + [ctypes.POINTER(_Set)]
        self.lib.exl3_run_native.restype = ctypes.c_int
        self.nowhere = torch.full((EXPERTS,), -1, dtype=torch.int32, device=work.device)

    def forward(self, exl3: Experts | None, native: _Set, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """``exl3``: None where every expert of the layer is native."""
        check(x, ids, weights, self.work.device)
        if x.data_ptr() % 16:
            raise ValueError("native experts need their input at a multiple of 16 bytes")
        out = torch.empty_like(x)
        # Without a bank the map of experts leads nowhere, and nothing else of the bank is read.
        bank = (
            (None, None, None, None, self.nowhere.data_ptr())
            if exl3 is None
            else tuple(t.data_ptr() for t in (exl3.tr, exl3.scales, exl3.off, exl3.bits, exl3.local))
        )
        rest = (t.data_ptr() for t in (x, ids, weights, out, self.work.scratch))
        stream = torch.cuda.current_stream(self.work.device).cuda_stream
        run = self.lib.exl3_run_native if exl3 is None else held.entry(self.lib, "exl3_run_native", exl3.scales)
        status = run(stream, *bank, *rest, self.work.capacity, len(x), native)
        if status:
            raise RuntimeError(f"EXL3 and native experts: launch failed with status {status} at {len(x)} rows")
        return out


class Prompt:
    """VLLM_V41_EXL3_PROMPT: both parts of a chunk's rows by exl3_prompt.so, with the words of the launches it replaces."""

    def __init__(self, work: Workspace) -> None:
        self.work, self.lib = work, prefill._library(work.lib)
        p, i = ctypes.c_void_p, ctypes.c_int
        self.lib.exl3_prompt_side.argtypes, self.lib.exl3_prompt_side.restype = [i], ctypes.c_size_t
        self.lib.exl3_prompt_run.argtypes = [p] * 11 + [i, i, ctypes.POINTER(_Set), p]
        self.lib.exl3_prompt_run.restype = i

    def forward(self, exl3: Experts, native: _Set, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        check(x, ids, weights, self.work.device)
        if x.data_ptr() % 16:
            raise ValueError("native experts need their input at a multiple of 16 bytes")
        out = torch.empty_like(x)
        # The native rows' activations; the rows themselves and all of EXL3's buffers lie in the workspace.
        side = torch.empty(self.lib.exl3_prompt_side(len(x)), dtype=torch.uint8, device=self.work.device)
        tensors = (exl3.tr, exl3.scales, exl3.off, exl3.bits, exl3.local, x, ids, weights, out, self.work.scratch)
        stream = torch.cuda.current_stream(self.work.device).cuda_stream
        run = held.entry(self.lib, "exl3_prompt_run", exl3.scales)
        status = run(stream, *(t.data_ptr() for t in tensors), self.work.capacity, len(x), native, side.data_ptr())
        if status:
            raise RuntimeError(f"EXL3 and native experts of a prompt: launch failed with status {status} at {len(x)} rows")
        return out


class Beside:
    """VLLM_V41_EXL3_PROMPT_BESIDE: the two kinds of experts of a turn at once. Each has launches of its own whose last blocks leave the card half
    empty; with the other kind on a second stream its blocks move in. The scratch holds both: EXL3's half of the capacity, and behind it the
    native rows, for up to 2,048 rows. A smaller turn waits for its processor (under about 300 rows), and the second stream costs that 40 to 70 us a layer."""

    CAPACITY, LEAST, ROWS = 512, 337, 2048

    def __init__(self, work: Workspace, wide: Callable[[int], int]) -> None:
        self.stream = torch.cuda.Stream(work.device)
        self.start = (int(work.lib.exl3_scratch(self.CAPACITY)) + 255) // 256 * 256
        self.scratch = work.scratch[self.start :]
        if self.scratch.numel() < wide(self.ROWS):
            raise ValueError("the EXL3 scratch does not hold a turn's rows of both kinds")


class NativeWorkspace:
    """One per card, for all its layers: buffers of a decode round of their own, and EXL3's scratch for prompts."""

    def __init__(self, library: Path, work: Workspace) -> None:
        if (mode := os.environ.get(SIDE, "0")) not in ("0", "1"):
            raise ValueError(f"{SIDE} must be 0 or 1, got {mode!r}")
        self.work, self.device = work, work.device
        self.lib = ctypes.CDLL(str(library.resolve(strict=True)))
        logger.info("native experts of a round: %s", library.name)
        p, i = ctypes.c_void_p, ctypes.c_int
        for name, arguments, result in (
            ("exl3_native_side", [i], ctypes.c_size_t),
            ("exl3_native_wide", [i], ctypes.c_size_t),
            ("exl3_native_rows", [p, ctypes.POINTER(_Set), p, p, p, p, i], i),
            ("exl3_native_add", [p, ctypes.POINTER(_Set), p, p, p, p, i, i], i),
        ):
            function = getattr(self.lib, name)
            function.argtypes, function.restype = arguments, result
        self.rows, self.side_bytes = self.lib.exl3_native_rows, self.lib.exl3_native_side  # of a round, and of a prompt:
        self.prompt_rows, self.prompt_side_bytes = self._prompt_rows(library) if prefill.NATIVE_ROWS else (self.rows, self.side_bytes)
        if self.lib.exl3_native_wide(4096) > work.scratch.numel():
            raise ValueError("the EXL3 scratch does not hold a prompt chunk's native rows")
        # exl3_native_rows4.so: gate and up meet in words of `side` that hold this pattern before a launch and again after it.
        self.side, self.wide = self._side(GRAPH_ROWS).fill_(0x7F), self._bytes(self.lib.exl3_native_wide(GRAPH_ROWS))
        self.side_in_scratch = _on(SIDE_IN_SCRATCH)
        # Both parts of a decode round at once, where a card has room for more warps than one part fills.
        self.exl3_first = first()
        if self.exl3_first and mode == "0":
            raise ValueError(f"{FIRST}=1 needs {SIDE}=1")
        self.stream = None if mode == "0" else torch.cuda.Stream(self.device, **({"priority": -1} if self.exl3_first else {}))
        self.one = OneLaunch(work) if decode.one_launch() else None
        self.prompt = Prompt(work) if prefill.PROMPT else None
        self.beside = Beside(work, self.lib.exl3_native_wide) if prefill.BESIDE else None
        if self.one is not None and self.stream is not None:
            raise ValueError(f"{SIDE}=1 and VLLM_V41_EXL3_ONE=1 are two ways to run both parts at once: choose one")

    def _prompt_rows(self, library: Path) -> tuple[Callable[..., int], Callable[[int], int]]:
        """VLLM_V41_EXL3_NATIVE_PROMPT: exl3_native_prompt.so's, with the same words."""
        path = library.with_name("exl3_native_prompt.so").resolve(strict=True)
        lib = ctypes.CDLL(str(path))
        for new, old in ((lib.exl3_native_prompt_rows, self.rows), (lib.exl3_native_prompt_side, self.side_bytes)):
            new.argtypes, new.restype = old.argtypes, old.restype
        logging.getLogger(__name__).info("native experts of a prompt: %s", path)
        return lib.exl3_native_prompt_rows, lib.exl3_native_prompt_side

    def _bytes(self, size: int) -> torch.Tensor:
        return torch.empty(size, dtype=torch.uint8, device=self.device)

    def _side_size(self, rows: int) -> int:
        return (self.side_bytes if rows < prefill.NATIVE_LEAST else self.prompt_side_bytes)(rows)

    def _side(self, rows: int) -> torch.Tensor:
        return self._bytes(self._side_size(rows))

    def buffers(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """For more rows than a graph has, EXL3's scratch: its kernels are through with it before the native ones start. With
        VLLM_V41_EXL3_SIDE_IN_SCRATCH `side` lies there too, behind the routes' rows, up to 3,925 rows; a chunk of 4,092 leaves no room for it."""
        if rows <= GRAPH_ROWS:
            return self.side, self.wide
        if self.side_in_scratch:
            side = self.work.scratch[rounded(self.lib.exl3_native_wide(rows)) :][: self._side_size(rows)]
            if len(side) == self._side_size(rows):
                return side, self.work.scratch
        return self._side(rows), self.work.scratch


@dataclass(frozen=True, slots=True)
class NativeExperts:
    """A layer's native experts, this card's quarter of each, in the card's fragment order."""

    work: NativeWorkspace
    tensors: tuple[torch.Tensor, ...]  # what `set` points into
    set: _Set

    @staticmethod
    def bytes_of(n: int, least: int = 0) -> int:
        """What `upload` takes of a stretch for ``n`` experts, of tensors of ``least`` bytes and more."""
        return sum(share(size, least) for size in (sum(rounded(n * a * b) for a, b in _SHAPES), 4 * n, 4 * n, 4 * EXPERTS))

    @classmethod
    def upload(cls, work: NativeWorkspace, ids: tuple[int, ...], records: NDArray[np.uint8], room: Stretch | None = None) -> NativeExperts:
        n, device = len(ids), work.device
        if records.shape != (n, RECORD) or records.dtype != np.uint8 or Layout.PACKED.record_bytes != RECORD:
            raise ValueError(f"native records must be uint8 [{n}, {RECORD}], got {records.dtype} {records.shape}")
        order = qpn_fragment_order(device.index)
        # One allocation a layer: the allocator rounds each up to 2 MiB.
        sizes = [n * a * b for a, b in _SHAPES]
        starts = np.cumsum([0, *map(rounded, sizes)]).tolist()
        arena = empty((starts[-1],), torch.uint8, device, room)
        codes13, scales13, codes2, scales2 = (
            arena[at : at + size].view(n, *shape) for at, size, shape in zip(starts, sizes, _SHAPES, strict=False)
        )
        g13, g2 = (empty((n,), torch.float32, device, room) for _ in range(2))
        for i in range(0, n, pack_ahead.PART):
            part = slice(i, i + pack_ahead.PART)
            w1c, w1s, w3c, w3s, w2c, w2s = _split_records(pack_ahead.upload(records[part], device), Layout.PACKED)
            for codes, scales, q, s, g in (
                (torch.cat((w1c, w3c), 1), torch.cat((w1s, w3s), 1), codes13, scales13, g13),
                (w2c.contiguous(), w2s.contiguous(), codes2, scales2, g2),
            ):
                g[part] = rebase_e8m0_for_fp16(scales).to(device)
                q[part], s[part] = pack_ahead.permute(codes, scales, order)
        places = torch.full((EXPERTS,), n, dtype=torch.int32)
        places[list(ids)] = torch.arange(n, dtype=torch.int32)
        slot = put(places, device, room)
        found = _Set(
            (codes13.data_ptr(), codes2.data_ptr()),
            (scales13.data_ptr(), scales2.data_ptr()),
            (g13.data_ptr(), g2.data_ptr()),
            slot.data_ptr(),
            n,
        )
        return cls(work, (arena, g13, g2, slot), found)

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    def rows(self, x: torch.Tensor, ids: torch.Tensor, side: torch.Tensor, wide: torch.Tensor) -> None:
        if x.data_ptr() % 16:
            raise ValueError("native experts need their input at a multiple of 16 bytes")
        stream = torch.cuda.current_stream(self.work.device).cuda_stream
        run = self.work.rows if len(x) < prefill.NATIVE_LEAST else self.work.prompt_rows
        status = run(stream, self.set, x.data_ptr(), ids.data_ptr(), side.data_ptr(), wide.data_ptr(), len(x))
        if status:
            raise RuntimeError(f"native experts: launch failed with status {status} at {len(x)} rows")

    def add(self, ids: torch.Tensor, weights: torch.Tensor, wide: torch.Tensor, out: torch.Tensor, part: bool) -> None:
        if out.data_ptr() % 16 or not out.is_contiguous():
            raise ValueError("native experts need a contiguous output at a multiple of 16 bytes")
        stream = torch.cuda.current_stream(self.work.device).cuda_stream
        status = self.work.lib.exl3_native_add(
            stream, self.set, ids.data_ptr(), weights.data_ptr(), wide.data_ptr(), out.data_ptr(), len(out), part
        )
        if status:
            raise RuntimeError(f"native experts: sum failed with status {status} at {len(out)} rows")


@dataclass(frozen=True, slots=True)
class WholeNative:
    """Every expert of the layer is native."""

    native: NativeExperts

    @property
    def scratch(self) -> torch.Tensor:
        return self.native.work.work.scratch

    def forward(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        work = self.native.work
        if work.one is not None and len(x) <= GRAPH_ROWS:
            return work.one.forward(None, self.native.set, x, ids, weights)
        check(x, ids, weights, work.device)
        side, wide = work.buffers(len(x))
        out = torch.empty_like(x)
        self.native.rows(x, ids, side, wide)
        self.native.add(ids, weights, wide, out, part=False)
        return out


@dataclass(frozen=True, slots=True)
class Mixed:
    """Some experts native, the rest from this card's EXL3 bank."""

    exl3: Experts | Parts
    native: NativeExperts

    @property
    def scratch(self) -> torch.Tensor:
        return self.native.work.work.scratch

    def forward(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        work = self.native.work
        if not isinstance(self.exl3, Parts):  # the launches for both kinds know whole experts only
            if work.one is not None and len(x) <= GRAPH_ROWS:
                return work.one.forward(self.exl3, self.native.set, x, ids, weights)
            if work.prompt is not None and len(x) >= prefill.CHUNK_ROWS:
                return work.prompt.forward(self.exl3, self.native.set, x, ids, weights)
        if work.beside is not None and work.beside.LEAST <= len(x) <= work.beside.ROWS:
            out, wide = self.turn(work.beside, x, ids, weights)
        else:
            out, wide = self.multiply(x, ids, lambda: self.exl3.forward(x, ids, weights))
        self.native.add(ids, weights, wide, out, part=True)
        return out

    def turn(self, beside: Beside, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """What ``multiply`` gives. The buffer beside the rows goes back to the caller's stream, whose next work waits for the join."""
        work = self.native.work
        side, caller = work._side(len(x)), torch.cuda.current_stream(work.device)
        logger.info_once("VLLM_V41_EXL3_PROMPT_BESIDE=1 ran: a turn's two kinds of experts at once", scope="process", key="VLLM_V41_EXL3_PROMPT_BESIDE")
        beside.stream.wait_stream(caller)
        part = self.exl3.forward(x, ids, weights, beside.CAPACITY)
        with torch.cuda.stream(beside.stream):
            self.native.rows(x, ids, side, beside.scratch)
        caller.wait_stream(beside.stream)
        return part, beside.scratch

    def multiply(self, x: torch.Tensor, ids: torch.Tensor, exl3_part: Callable[[], T]) -> tuple[T, torch.Tensor]:
        """``exl3_part`` and the native routes' rows, done and joined on the caller's stream."""
        work = self.native.work
        side, wide = work.buffers(len(x))
        if work.stream is None or len(x) > GRAPH_ROWS:
            part = exl3_part()
            self.native.rows(x, ids, side, wide)
        else:
            # The caller holds x and ids until the parts are joined below.
            caller = torch.cuda.current_stream(work.device)
            work.stream.wait_stream(caller)
            if work.exl3_first:
                logger.info_once("VLLM_V41_EXL3_FIRST=1 ran: a round's EXL3 launches on the side stream", scope="process", key="VLLM_V41_EXL3_FIRST")
                with torch.cuda.stream(work.stream):
                    part = exl3_part()
                self.native.rows(x, ids, side, wide)
            else:
                with torch.cuda.stream(work.stream):
                    self.native.rows(x, ids, side, wide)
                part = exl3_part()
            caller.wait_stream(work.stream)
        return part, wide
