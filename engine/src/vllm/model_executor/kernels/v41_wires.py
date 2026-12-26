# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_WIRES: the four cards' rows travel by copy engine while the cores work.

VLLM_V41_BOARD moves the quarters of a prompt chunk with a kernel that takes
every core until the last byte is there. Here three copy engines of each
card write them into the other cards' memory (v41wires.cu), and the cores go on
with what needs no other card's rows:

* under a row sum, the coefficients of the transition before it (``later``):
  only the next transition reads them;
* under the FFN's input, the router on this card's own rows;
* under the query's rows, this card's rows of the window; under the window's,
  the query projection.

No launch is added to or taken from the arithmetic, and a sum is added in the
order NCCL adds it, so every number is the one the exchange kernel gave.

The rows arrive where they are read, in memory of this card that the other three
write into. Nobody tells a sender that a place has been read, so the order of
the calls must: a place may be sent to again only after a call has arrived that
was posted after its last reader was launched (``_Region``). Every card makes the
same calls in the same order, so each one keeps the rule for all. Where a prompt
chunk makes no such call by itself, an empty one is sent (``Wires._room``).

A short chunk or a turn has too little own-row work to hide a copy under, and its
host too little time for the launches: under ``fly_rows`` rows the board's kernel
moves the quarters.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import torch
from torch import Tensor
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

from .v41_board import RowsOnBoard
from .v41_rows_exchange import _CLOCK_HZ, MAX_ROWS, WAIT_SECONDS, WIDTH, split_width

logger = init_logger(__name__)

KNOB: Final = "VLLM_V41_WIRES"
_LIBRARY: Final = Path(__file__).with_name("v41wires.so")
_ROW: Final = 2 * WIDTH
_QUARTER: Final = MAX_ROWS // 4 * _ROW
_LOGITS: Final = 384 * 4
_ALIGN: Final = 4096
_FIRST: Final = 4096  # before it: the word of each card that says which call has arrived


@dataclass
class _Region:
    """A part of the box, and since when no reader of it is left."""

    name: str
    at: int
    size: int
    used: int = 0  # bytes handed out since it was last free
    freed: int = -1  # the last call that had been posted when its last reader was launched

    def claim(self, size: int) -> int:
        at = self.used
        if at + size > self.size:
            raise RuntimeError(f"{KNOB}: {size} bytes do not fit the {self.name} beside {at}")
        self.used = (at + size + _ALIGN - 1) // _ALIGN * _ALIGN
        return self.at + at

    def free(self, posted: int) -> None:
        if self.used:
            self.used, self.freed = 0, posted


class _View:
    """A tensor over memory torch did not allocate."""

    def __init__(self, pointer: int, shape: tuple[int, int], dtype: torch.dtype) -> None:
        kind = {torch.float16: "<f2", torch.float32: "<f4"}[dtype]
        self.__cuda_array_interface__ = {"shape": shape, "typestr": kind, "data": (pointer, False), "version": 3}


@dataclass
class Flight:
    """Rows of all four cards, of which this card's own are here and the others under way."""

    wires: Wires
    own: Tensor
    rows: Tensor  # all of them, once arrive() has been launched
    _call: int = 0  # 0: not sent yet
    _want: Callable[[Tensor], Tensor] | None = None
    _here: bool = field(default=False, init=False)

    @property
    def shape(self) -> torch.Size:
        return self.rows.shape

    def send(self) -> Flight:
        """What the work launched so far leaves in ``own`` goes to the other three."""
        if self._call:
            raise RuntimeError(f"{KNOB}: these rows have left already")
        self._call = self.wires.post_rows(self.own, self.rows)
        return self

    def arrive(self) -> Tensor:
        """All rows. They stay until this half's sum is sent (Wires.scatter)."""
        if not self._call:
            raise RuntimeError(f"{KNOB}: these rows never left")
        if not self._here:
            self.wires.arrive(self._call)
            self._here = True
            if self.wires.wrong is not None and self._want is not None:
                self.wires.compare(self.rows, self._want(self.own))
        return self.rows


class Wires(RowsOnBoard):
    """One card's side. The four boxes live as long as the communicator."""

    knob = KNOB
    fly_rows = 2048

    def _connect(self, group: ProcessGroup) -> None:
        expected = _LIBRARY.with_suffix(".sha256").read_text().split()[0]
        if hashlib.sha256(_LIBRARY.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"{KNOB} library digest mismatch at {_LIBRARY}")
        lib, p, i, n = ct.CDLL(str(_LIBRARY)), ct.c_void_p, ct.c_int, ct.c_int64
        lib.v41wires_new.argtypes = [p, i, p]
        self._post, self._arrive, self._sum = lib.v41wires_post, lib.v41wires_arrive, lib.v41wires_sum
        self._post.argtypes = [p, ct.c_uint32, p, p, p, p]
        self._arrive.argtypes = [p, ct.c_uint32, n, p, p]
        self._sum.argtypes = [p, p, p, p, i, i, p, p]
        at, self.regions = _FIRST, {}
        for name, size in (("partial sums", 3 * _QUARTER), ("rows", MAX_ROWS * _ROW), ("logits", MAX_ROWS * _LOGITS)):
            self.regions[name] = _Region(name, at, size)
            at += size
        self._share(at, group)
        made = p()
        if code := lib.v41wires_new(self.boxes, self.rank, ct.byref(made)):
            raise RuntimeError(f"{KNOB}: the lanes could not be made, CUDA {code}")
        self._made = made
        self.arrived = 0  # the last call whose rows have come
        self._later: list[Callable[[], None]] = []

    # -- what waits for the next sum
    def later(self, work: Callable[[], None]) -> None:
        """Launches of which only the next transition reads the result: under the
        next row sum, or at once where a chunk's sums do not go this way."""
        if self.flies:
            self._later.append(work)
        else:
            work()

    def settle(self) -> None:
        """Whoever reads what was put off, or changes what it reads, asks for it first."""
        work, self._later = self._later, []
        for launch in work:
            launch()

    def close(self, sums: int) -> None:
        self.settle()
        self._free_rows()
        super().close(sums)

    @property
    def flies(self) -> bool:
        """Whether the open chunk's rows go this way: a half's rows are given back at its sum."""
        return self.rows >= self.fly_rows

    # -- one call
    def _stream(self) -> int:
        return torch.cuda.current_stream(self.device).cuda_stream

    def _start(self, sources: list[int], places: list[int], sizes: list[int]) -> int:
        call = self._next()
        code = self._post(
            self._made, call, (ct.c_void_p * 3)(*sources), (ct.c_int64 * 3)(*places), (ct.c_int64 * 3)(*sizes), self._stream()
        )
        if code:
            raise RuntimeError(f"{KNOB}: call {call} was not sent, CUDA {code}")
        return call

    def arrive(self, call: int) -> None:
        code = self._arrive(self._made, call, WAIT_SECONDS * _CLOCK_HZ, self.status.data_ptr(), self._stream())
        if code:
            raise RuntimeError(f"{KNOB}: the wait for call {call} failed with CUDA {code}")
        self.arrived = max(self.arrived, call)

    def _room(self, name: str, size: int) -> int:
        """A place of so many bytes that no card reads any more."""
        region = self.regions[name]
        if self.arrived <= region.freed:
            self.arrive(self._start([0] * 3, [0] * 3, [0] * 3))
        return region.claim(size)

    def _free_rows(self) -> None:
        self.regions["rows"].free(self.call)
        self.regions["logits"].free(self.call)

    # -- rows of all four cards
    def _view(self, at: int, shape: tuple[int, int], dtype: torch.dtype) -> Tensor:
        return torch.as_tensor(_View(self.boxes[self.rank] + at, shape, dtype), device=self.device)

    @staticmethod
    def _copy(to: Tensor, source: Tensor) -> None:
        to.copy_(source)

    def _bytes(self, rows: int, row: int) -> int:
        part = self._part(rows)
        return (part.stop - part.start) * row

    def place(self, rows: int, columns: int, dtype: torch.dtype, want: Callable[[Tensor], Tensor] | None = None) -> Flight:
        """Room for [rows, columns]; the caller fills ``own`` and calls ``send``."""
        name = "logits" if (columns, dtype) == (384, torch.float32) else "rows"
        view = self._view(self._room(name, rows * columns * dtype.itemsize), (rows, columns), dtype)
        return Flight(self, view[self._part(rows)], view, _want=want)

    def send(self, local: Tensor, rows: int, want: Callable[[Tensor], Tensor] | None = None) -> Flight:
        flight = self.place(rows, local.shape[1], local.dtype, want)
        self._copy(flight.own, local)
        return flight.send()

    def post_rows(self, own: Tensor, view: Tensor) -> int:
        at, size = own.data_ptr() - self.boxes[self.rank], own.numel() * own.element_size()
        if size != self._bytes(len(view), view.shape[1] * view.element_size()):
            raise RuntimeError(f"{KNOB}: {len(own)} rows of {len(view)} are not this card's quarter")
        return self._start([own.data_ptr()] * 3, [at] * 3, [size] * 3)

    def gather(self, local: Tensor, rows: int, nccl_gather: Callable[[Tensor], Tensor]) -> Tensor:
        """All rows of the four cards' quarters, in a tensor of the caller's own."""
        if not self.flies:
            return super().gather(local, rows, nccl_gather)
        alone = not self.regions["rows"].used
        here = self.send(local, rows, nccl_gather).arrive()
        out = torch.empty_like(here)
        self._copy(out, here)
        if alone:  # other rows under way keep the place until this half's sum
            self.regions["rows"].free(self.call)
        return out

    # -- a sum of which each card gets its own rows
    def scatter(self, x: Tensor) -> Tensor:
        """x, in which this card's own rows now hold the sum. The other rows hold what they held."""
        if not self.flies:
            return super().scatter(x)
        rows, width = len(x), split_width(len(x))
        want = None if self.wrong is None else self.nccl_sum(x.clone())[self._part(rows)]
        self._free_rows()  # a half's sum is the last thing it makes of its rows
        first = self._room("partial sums", 3 * _QUARTER)
        mine, peers = x[self._part(rows)], [(self.rank + k) % 4 for k in (1, 2, 3)]
        parts = [slice(q * width, min(q * width + width, rows)) for q in peers]
        # The card k places after this one sees it 4 - k places after itself.
        call = self._start(
            [x.data_ptr() + p.start * _ROW for p in parts],
            [first + (3 - k) * _QUARTER for k in (1, 2, 3)],
            [(p.stop - p.start) * _ROW for p in parts],
        )
        self.settle()
        self.arrive(call)
        code = self._sum(
            self._made, mine.data_ptr(), (ct.c_int64 * 3)(*(first + k * _QUARTER for k in range(3))), mine.data_ptr(), rows, width,
            self.orders, self._stream(),
        )
        if code:
            raise RuntimeError(f"{KNOB}: sum of {rows} rows failed with CUDA {code}")
        self.regions["partial sums"].free(self.call)
        self.sums += 1
        if want is not None:
            self.compare(mine, want)
        return x
