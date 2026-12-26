# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_PP_HOP6: the hand-offs of a six-row decode round without NCCL.

Between two boards a rail (one card of each board, same tensor-parallel rank) owns one ``Hop``: the sender writes its quarter of
the hand-off tensors into the receiver's landing slot, and the receiver's one kernel passes the tiles on to its three neighbours
over NVLink, so that every card of the board holds all four quarters. The landing slots lie in the receiving card's memory where
both cards hang under one PCIe switch, and in pinned host memory elsewhere: across the root ports of this host, copies written by
one card into another have lost words. The two ends read that from the PCI tree, not from their stage numbers. A rail of the last
stage owns one ``BackSend``, the same rail of every earlier stage a ``BackTake``: the round's tokens, drafts and counts. These go
through host memory always, so they also serve two processes on one card.

Every call has a number, counted on both sides. A slot is used again only after ``taken`` shows the receiver is done with it; the
sender's host looks before it launches. A kernel whose wait runs out writes its number to ``status``; the next call raises.

The receiver's kernel waits for its tiles with one block a tile, 31 or 33 of the card's 80 compute units, and each block reads its
flag without a pause, over PCIe where the landing is host memory. Where a second worker computes on the card meanwhile,
VLLM_V41_PP_HOP_STREAM_WAIT=1 lets the stream wait for one tile first, which holds none. The kernel's own look at every tile stays as
it is; the stream's wait only delays its start. It has no time limit of its own.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import mmap
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

SLOTS: Final = 8
ROWS: Final = 6
BACK_BYTES: Final = 128
WAIT_SECONDS: Final = 120
ENGRAM_ROW_WORDS: Final = 864  # contract.py's, one packed row
_CLOCK_HZ: Final = 1_530_000_000
_PAGE: Final = 4096
_TILE: Final = 4096  # bytes; a landing slot is its tiles, then one flag a tile
_AT_LEAST: Final = 0  # CU_STREAM_WAIT_VALUE_GEQ
_LIBRARY: Final = Path(__file__).with_name("v41lk23_hop.so")


class _Library:
    """The digest-checked kernels, one per process."""

    _one: "_Library | None" = None

    def __init__(self, path: Path) -> None:
        expected = path.with_suffix(".sha256").read_text().split()[0]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"PP_HOP6 library digest mismatch at {path}")
        if torch.cuda.get_device_capability() != (7, 0):
            raise RuntimeError("PP_HOP6 requires sm_70")
        lib, p, i, u, n = ct.CDLL(str(path)), ct.c_void_p, ct.c_int, ct.c_uint32, ct.c_int64
        for name, args, result in (
            ("landing_bytes", (), n),
            ("relay_bytes", (), n),
            ("hop_tiles", (i,), i),
            ("hop_send", (i, p, p, p, p, p, p, u, p), i),
            ("hop_take", (i, p, p, p, p, p, p, p, p, p, n, u, p), i),
            ("back_send", (p, i, p, p, p, p, u, p), i),
            ("back_take", (p, p, p, p, p, n, u, p), i),
        ):
            call = getattr(lib, f"v41lk23_{name}")
            call.argtypes, call.restype = list(args), result
            setattr(self, name, call)
        self.landing: int = lib.v41lk23_landing_bytes()
        self.relay: int = lib.v41lk23_relay_bytes()
        self.tiles: int = lib.v41lk23_hop_tiles(1)

    @classmethod
    def get(cls) -> "_Library":
        if cls._one is None:
            cls._one = cls(_LIBRARY)
        return cls._one


def _check(code: int, what: str) -> None:
    if code:
        raise RuntimeError(f"PP_HOP6 {what} failed with CUDA {code}")


@contextmanager
def _near_the_card() -> Iterator[None]:
    """Pages first touched here come from the memory of the card's own processor half, wherever this thread runs."""
    node = int(Path(_card(), "numa_node").read_text())
    if node < 0:  # one half only
        yield
        return
    libc = ct.CDLL(None, use_errno=True)
    set_mempolicy, preferred, default = 238, 1, 0
    if libc.syscall(set_mempolicy, preferred, ct.byref(ct.c_ulong(1 << node)), ct.c_ulong(64)):
        raise OSError(ct.get_errno(), "set_mempolicy")
    try:
        yield
    finally:
        libc.syscall(set_mempolicy, default, None, ct.c_ulong(0))


class HostBlock:
    """Pinned memory two processes share. The owner makes it; the other opens it through the owner's descriptor."""

    @classmethod
    def make(cls, size: int) -> "HostBlock":
        fd = os.memfd_create("v41-hop")
        os.ftruncate(fd, (size + _PAGE - 1) // _PAGE * _PAGE)
        with _near_the_card():  # the registration touches every page
            return cls(fd)

    @classmethod
    def open(cls, source: tuple[int, int]) -> "HostBlock":
        return cls(os.open(f"/proc/{source[0]}/fd/{source[1]}", os.O_RDWR))

    def __init__(self, fd: int) -> None:
        self.fd, self.size = fd, os.fstat(fd).st_size
        self.map = mmap.mmap(fd, self.size)
        self.view = torch.frombuffer(self.map, dtype=torch.int32)
        runtime = CudaRTLibrary().lib
        host, device = ct.c_void_p(self.view.data_ptr()), ct.c_void_p()
        # 1 | 2: usable from every context, mapped into the card's address space
        _check(runtime.cudaHostRegister(host, ct.c_size_t(self.size), 3), "host registration")
        _check(runtime.cudaHostGetDevicePointer(ct.byref(device), host, 0), "host mapping")
        assert device.value is not None
        self.ptr: int = device.value  # as the card sees it

    @property
    def source(self) -> tuple[int, int]:
        return os.getpid(), self.fd


def slot_layout(tiles: int, size: int) -> bool:
    """Whether a landing slot is what the stream's wait takes it for: the tiles, one flag a tile, padding to two full lines."""
    return size == tiles * _TILE + 256


def pair(group: dist.ProcessGroup, mine: object, peer: int) -> object:
    """Give the partner `mine`, get his."""
    box: list[object] = [None]
    me = dist.get_rank()
    for source in sorted((me, peer)):
        if source == me:
            dist.send_object_list([mine], dst=peer, group=group)
        else:
            dist.recv_object_list(box, src=peer, group=group)
    return box[0]


def _card() -> str:
    """This process's card in the PCI tree: root bus, root port, bridges, card."""
    card = torch.cuda.get_device_properties(torch.cuda.current_device())
    name = f"{card.pci_domain_id:04x}:{card.pci_bus_id:02x}:{card.pci_device_id:02x}.0"
    path = os.path.realpath(f"/sys/bus/pci/devices/{name}")
    if not path.endswith(name) or not path.startswith("/sys/devices/pci"):
        raise RuntimeError(f"PP_HOP6: card {name} is not in the PCI tree")
    return path


def one_switch(a: str, b: str) -> bool:
    """Whether two different cards meet below one root port."""
    return a != b and a.split("/")[3:5] == b.split("/")[3:5]


class _Turns:
    """Numbers the calls and refuses to run into a slot that is still in use, or on after a wait ran out."""

    def __init__(self, status: torch.Tensor, taken: list[torch.Tensor]) -> None:
        self.number, self.status, self.taken = 0, status, taken

    def next(self) -> int:
        late = int(self.status[0])
        if late:
            raise RuntimeError(f"PP_HOP6: hand-off {late} did not arrive within {WAIT_SECONDS} s")
        self.number += 1
        oldest = self.number - SLOTS
        if oldest > 0 and any(int(t.min()) < oldest for t in self.taken):
            until = time.monotonic() + WAIT_SECONDS
            while any(int(t.min()) < oldest for t in self.taken):
                if time.monotonic() > until:
                    raise RuntimeError(f"PP_HOP6: hand-off {oldest} was never taken")
        return self.number

    @property
    def slot(self) -> int:
        return self.number % SLOTS


@dataclass(frozen=True)
class HopTensors:
    """The full tensors of one six-row hand-off; rows and keys only where the next board mirrors a KV source, the packed Engram
    rows only where the next board's first Engram layer is looked up on this one."""

    hidden: torch.Tensor
    pre: torch.Tensor
    kv_rows: torch.Tensor | None = None
    index_keys: torch.Tensor | None = None
    engram_rows: torch.Tensor | None = None

    def pointers(self) -> tuple[int, int | None, int | None, int, int | None]:
        for t, tail, dtype in (
            (self.hidden, (4, 5120), torch.float32),
            (self.pre, (4,), torch.float32),
            (self.kv_rows, (512,), torch.float16),
            (self.index_keys, (128,), torch.float16),
            (self.engram_rows, (ENGRAM_ROW_WORDS,), torch.int32),
        ):
            if t is not None and (t.shape != (ROWS, *tail) or t.dtype != dtype or not t.is_contiguous() or not t.is_cuda):
                raise RuntimeError(f"PP_HOP6: hand-off tensor {tuple(t.shape)} {t.dtype}, expected {(ROWS, *tail)} {dtype}")
        rows, keys = self.kv_rows, self.index_keys
        if (rows is None) != (keys is None):
            raise RuntimeError("PP_HOP6: kv_rows and index_keys travel together")
        return (
            self.hidden.data_ptr(),
            None if rows is None else rows.data_ptr(),
            None if keys is None else keys.data_ptr(),
            self.pre.data_ptr(),
            None if self.engram_rows is None else self.engram_rows.data_ptr(),
        )


class HopSend:
    """The sending card of one rail. Made at the same time as its partner's ``HopTake``."""

    def __init__(self, rank: int, pp: dist.ProcessGroup, partner: int, engram: bool = False) -> None:
        from vllm.distributed.device_communicators.custom_all_reduce import ops

        self.lib, self.rank, self.engram = _Library.get(), rank, engram
        mine = _card()
        self.direct = direct = one_switch(mine, str(pair(pp, mine, partner)))
        source, handle = pair(pp, None, partner)  # type: ignore[misc]
        lib = self.lib
        self.block = HostBlock.open(source)
        self.landing: int = ops.open_mem_handle(handle) if direct else self.block.ptr + _PAGE
        words = self.block.view
        self.turns = _Turns(torch.zeros(1, dtype=torch.int32), [words[: lib.hop_tiles(int(engram))]])

    def __call__(self, tensors: HopTensors) -> None:
        hidden, rows, keys, pre, packed = tensors.pointers()
        if (packed is not None) != self.engram:
            raise RuntimeError(f"PP_HOP6: Engram rows {'missing' if self.engram else 'not expected'} at this boundary")
        number, lib = self.turns.next(), self.lib
        _check(
            lib.hop_send(
                self.rank, hidden, rows, keys, pre, packed, self.landing + self.turns.slot * lib.landing, number,
                torch.cuda.current_stream().cuda_stream,
            ),
            "send",
        )


class HopTake:
    """The receiving card of one rail."""

    def __init__(
        self, rank: int, pp: dist.ProcessGroup, tp: dist.ProcessGroup, partner: int, mirror: bool, engram: bool = False,
        stream_wait: bool = False,
    ) -> None:
        from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce, ops

        lib = self.lib = _Library.get()
        self.rank, self.mirror, self.engram = rank, mirror, engram
        self.device = torch.device("cuda", torch.cuda.current_device())
        mine = _card()
        self.direct = direct = one_switch(mine, str(pair(pp, mine, partner)))
        self.block = HostBlock.make(_PAGE + (0 if direct else SLOTS * lib.landing))
        runtime, handle = CudaRTLibrary(), None
        self.landing = self.block.ptr + _PAGE
        if direct:
            self.landing, handle = ops.allocate_shared_buffer_and_handle(SLOTS * lib.landing)
            runtime.cudaMemset(ct.c_void_p(self.landing), 0, SLOTS * lib.landing)
        self.relays: list[int] = CustomAllreduce.create_shared_buffer(SLOTS * lib.relay, group=tp)
        runtime.cudaMemset(ct.c_void_p(self.relays[rank]), 0, SLOTS * lib.relay)
        torch.cuda.synchronize()
        dist.barrier(group=tp)
        pair(pp, (self.block.source, handle), partner)
        words = self.block.view
        self.turns = _Turns(words[lib.tiles : lib.tiles + 1], [])
        self.taken, self.status = self.block.ptr, self.block.ptr + 4 * lib.tiles
        self.stream_wait = None
        if stream_wait:
            if not slot_layout(lib.tiles, lib.landing):
                raise RuntimeError(f"PP_HOP6: a landing slot of {lib.landing} bytes for {lib.tiles} tiles: where are its flags?")
            self.stream_wait = ct.CDLL("libcuda.so.1").cuStreamWaitValue32_v2
            self.stream_wait.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_uint32, ct.c_uint]

    def flag(self, tile: int) -> int:
        """Where the sender raises this call's number for one tile, as the card sees it."""
        return self.landing + self.turns.slot * self.lib.landing + self.lib.tiles * _TILE + 4 * tile

    def __call__(self) -> HopTensors:
        number, lib, device = self.turns.next(), self.lib, self.device
        out = HopTensors(
            torch.empty(ROWS, 4, 5120, dtype=torch.float32, device=device),
            torch.empty(ROWS, 4, dtype=torch.float32, device=device),
            torch.empty(ROWS, 512, dtype=torch.float16, device=device) if self.mirror else None,
            torch.empty(ROWS, 128, dtype=torch.float16, device=device) if self.mirror else None,
            torch.empty(ROWS, ENGRAM_ROW_WORDS, dtype=torch.int32, device=device) if self.engram else None,
        )
        slot = self.turns.slot
        relays = (ct.c_void_p * 4)(*(p + slot * lib.relay for p in self.relays))
        stream = torch.cuda.current_stream().cuda_stream
        if self.stream_wait is not None:
            _check(self.stream_wait(stream, self.flag(0), number, _AT_LEAST), "stream wait")
        _check(
            lib.hop_take(
                self.rank, self.landing + slot * lib.landing, relays, *out.pointers(), self.taken, self.status,
                WAIT_SECONDS * _CLOCK_HZ, number, stream,
            ),
            "take",
        )
        return out


def _left(block: HostBlock, turn: int) -> np.ndarray:
    """A result's 32 words in host memory: six chosen tokens and five drafts of 64 bits, the counts kept and rejected, and
    behind them the turn, which is written last."""
    first = (_PAGE + turn % SLOTS * BACK_BYTES) // 4
    return block.view[first : first + BACK_BYTES // 4].numpy()


class BackSend:
    """The last board's card of one rail: one request's result to the same rail of every earlier board."""

    def __init__(self, pp: dist.ProcessGroup, readers: list[int]) -> None:
        self.lib = _Library.get()
        self.block = HostBlock.make(_PAGE + SLOTS * BACK_BYTES)
        for k, reader in enumerate(readers):
            pair(pp, (self.block.source, k), reader)
        words = self.block.view
        self.turns = _Turns(torch.zeros(1, dtype=torch.int32), [words[k : k + 1] for k in range(len(readers))])

    def left(self, turn: int) -> np.ndarray:
        """What this card has left for that turn, as the host sees it (VLLM_V41_SHADOW)."""
        return _left(self.block, turn)

    def __call__(self, chosen: torch.Tensor, drafts: torch.Tensor, sampled: torch.Tensor, rejected: torch.Tensor) -> None:
        if not (
            chosen.ndim == 2 and chosen.shape[0] == 1 and chosen.shape[1] <= ROWS and chosen.dtype == torch.int64
            and drafts.shape == (1, ROWS - 1) and drafts.dtype == torch.int64
            and sampled.shape == rejected.shape == (1,) and sampled.dtype == rejected.dtype == torch.int32
        ):
            raise RuntimeError(f"PP_HOP6: result of shapes {tuple(chosen.shape)} {tuple(drafts.shape)} {tuple(sampled.shape)}")
        number = self.turns.next()
        _check(
            self.lib.back_send(
                chosen.data_ptr(), chosen.shape[1], drafts.data_ptr(), sampled.data_ptr(), rejected.data_ptr(),
                self.block.ptr + _PAGE + self.turns.slot * BACK_BYTES, number, torch.cuda.current_stream().cuda_stream,
            ),
            "return",
        )


class BackTake:
    """An earlier board's card of one rail."""

    def __init__(self, pp: dist.ProcessGroup, last: int) -> None:
        self.lib = _Library.get()
        source, k = pair(pp, None, last)  # type: ignore[misc]
        self.block = HostBlock.open(source)
        words = self.block.view
        self.turns = _Turns(words[8 + k : 9 + k], [])
        self.taken, self.status = self.block.ptr + 4 * k, self.block.ptr + 4 * (8 + k)

    def left(self, turn: int) -> np.ndarray:
        """What the partner has left for this turn, as the host sees it (VLLM_V41_FOUR_ALIKE, VLLM_V41_SHADOW)."""
        return _left(self.block, turn)

    def __call__(self, packet: torch.Tensor, counts: torch.Tensor) -> None:
        if packet.shape != (1, 2 * ROWS - 1) or packet.dtype != torch.int64 or counts.shape != (2, 1) or counts.dtype != torch.int32:
            raise RuntimeError(f"PP_HOP6: result buffers {tuple(packet.shape)} {tuple(counts.shape)}")
        number = self.turns.next()
        _check(
            self.lib.back_take(
                self.block.ptr + _PAGE + self.turns.slot * BACK_BYTES, packet.data_ptr(), counts.data_ptr(), self.taken,
                self.status, WAIT_SECONDS * _CLOCK_HZ, number, torch.cuda.current_stream().cuda_stream,
            ),
            "result",
        )
