# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_BOARD: the four cards of a board trade without NCCL.

One object in PyNcclCommunicator's place, with the calls this engine makes of it:
gathers, sends and receives between ``group_start`` and ``group_end`` in which
every card has a part for every other (or all know the largest), and sums. All run one kernel (v41board.cu)
through a box of 2 MiB a card. NCCL's own programs, buffers and channels are then
never made: about 500 MiB of each card.

A sum has the bytes of NCCL's. NCCL cuts a buffer into channels and each channel in
four pieces, and adds every piece in one order of the cards: ``nccl_channels`` and
ORDERS. They are NCCL 2.27.5's for FP16 on four cards with two links a pair, read
off on cards at 1,500 sizes from 1 to 21,000,000 numbers and the same on all three
boards of the machine.
``check`` keeps NCCL beside it and compares every call made outside a graph.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Final

import torch
from torch import Tensor
from torch.distributed import ProcessGroup, ReduceOp, barrier, get_rank, get_world_size

from vllm.logger import init_logger

from .v41_rows_exchange import RowsExchange, split_width

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

logger = init_logger(__name__)

KNOB: Final = "VLLM_V41_BOARD"
CARDS: Final = 4
UNIT: Final = 16  # bytes a thread moves; a sum's parts are whole units
WAIT_SECONDS: Final = 120
_CLOCK_HZ: Final = 1_530_000_000
_LIBRARY: Final = Path(__file__).with_name("v41board.so")
# For each of the up to 48 pieces the third card and 4 * the fourth: ((a + b) + third) + fourth.
ORDERS: Final = (3, 4, 9, 14, 2, 4, 13, 11, 1, 8, 14, 7, 3, 8, 6, 13, 2, 12, 7, 9, 1, 12, 11, 6) * 2
LARGE_SUM: Final = 305_533  # FP16 numbers from which NCCL takes its protocol for large sums
SUM_AT_ONCE: Final = 21_000_000  # up to here the rule was compared

_open: list[Board] = []


def nccl_channels(numbers: int) -> tuple[int, int]:
    """How many numbers a channel of NCCL's sum has, and how many channels there are; the last takes what is left."""
    size, traffic = 2 * numbers, 16384  # bytes; the least a channel carries
    if numbers >= LARGE_SUM:
        return -(-(2 * size // 12) // traffic) * 4096, 12
    count = min(max(size // traffic, 1), 12)
    return -(-max(8 * size // count, traffic) // traffic) * 1024, count


def check_waits() -> None:
    """Once a step: a call inside a graph has no Python of its own to say that a card never came."""
    for board in _open:
        board.late()


class Board:
    """One card's side of the four."""

    available, disabled, world_size = True, False, CARDS

    def __init__(self, group: ProcessGroup, device: torch.device, nccl: PyNcclCommunicator | None = None) -> None:
        self.rank, self.device, self.nccl = get_rank(group), device, nccl
        if get_world_size(group) != CARDS or torch.cuda.get_device_capability(device) != (7, 0):
            raise RuntimeError(f"{KNOB} needs four sm_70 cards")
        if hashlib.sha256(_LIBRARY.read_bytes()).hexdigest() != _LIBRARY.with_suffix(".sha256").read_text().split()[0]:
            raise RuntimeError(f"{KNOB}: {_LIBRARY} is not the library its .sha256 names")
        lib, p, n = ct.CDLL(str(_LIBRARY)), ct.c_void_p, ct.c_int64
        lib.v41board_box_bytes.restype = n
        lib.v41board_new.argtypes = [p, ct.c_int, p]
        self._gather, self._trade, self._collect, self._scatter = lib.v41board_gather, lib.v41board_trade, lib.v41board_collect, lib.v41board_scatter
        self._gather.argtypes = [p, p, p, n, n, p, p]
        self._trade.argtypes = [p, p, p, p, p, n, n, p, p]
        self._collect.argtypes = [p, p, p, n, n, n, p, p]
        self._scatter.argtypes = [p, p, p, n, n, n, n, ct.c_int, p, n, p, p]
        self.boxes = self._share(lib.v41board_box_bytes(), group)
        made = p()
        if code := lib.v41board_new((p * CARDS)(*self.boxes), self.rank, ct.byref(made)):
            raise RuntimeError(f"{KNOB}: the box was refused, CUDA {code}")
        self._made = made
        self.status = torch.zeros(1, dtype=torch.int32, device="cpu").pin_memory()  # never the caller's default device
        self._orders = (ct.c_uint8 * len(ORDERS))(*ORDERS)
        self._parts: dict[int, list[Tensor | None]] | None = None  # between group_start and group_end
        self._most = 0
        self.compared = 0
        _open.append(self)
        logger.info("%s=%s active (rank %d, box 2 MiB)", KNOB, "1" if nccl is None else "check", self.rank)

    def _share(self, size: int, group: ProcessGroup) -> list[int]:
        from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
        from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

        boxes = CustomAllreduce.create_shared_buffer(size, group=group)
        CudaRTLibrary().cudaMemset(ct.c_void_p(boxes[self.rank]), 0, size)
        torch.cuda.synchronize(self.device)
        barrier(group=group)  # nobody writes into a box that is still being cleared
        return boxes

    # -- one launch
    def late(self) -> None:
        if late := int(self.status[0]):
            raise RuntimeError(f"{KNOB}: a card waited over {WAIT_SECONDS} s for piece {late}")

    def _run(self, call: ct._CFuncPtr, stream: torch.cuda.Stream | None, *arguments: object) -> None:
        self.late()
        stream = stream or torch.cuda.current_stream(self.device)
        code = call(self._made, *arguments, WAIT_SECONDS * _CLOCK_HZ, self.status.data_ptr(), stream.cuda_stream)
        if code:
            raise RuntimeError(f"{KNOB}: {call.__name__} failed with CUDA {code}")

    def _mine(self, *tensors: Tensor) -> None:
        for t in tensors:
            if t.device != self.device or not t.is_contiguous():
                raise ValueError(f"{KNOB} needs tensors in one piece on {self.device}, got {tuple(t.shape)} on {t.device}")

    @staticmethod
    def _bytes(t: Tensor) -> int:
        return t.numel() * t.element_size()

    # -- PyNcclCommunicator's calls
    def all_gather(self, output_tensor: Tensor, input_tensor: Tensor, stream: torch.cuda.Stream | None = None) -> None:
        self._mine(output_tensor, input_tensor)
        size = self._bytes(input_tensor)
        if self._bytes(output_tensor) != CARDS * size or not size:
            raise ValueError(f"{KNOB}: {CARDS} times {size} bytes do not fill {self._bytes(output_tensor)}")
        self._run(self._gather, stream, input_tensor.data_ptr(), output_tensor.data_ptr(), size)
        if self._compares():
            assert self.nccl is not None
            want = torch.empty_like(output_tensor)
            self.nccl.all_gather(want, input_tensor.clone(), stream)
            self._same(output_tensor, want, "gather")

    def all_reduce(self, in_tensor: Tensor, out_tensor: Tensor | None = None, op: ReduceOp = ReduceOp.SUM, stream: torch.cuda.Stream | None = None) -> Tensor:
        out = torch.empty_like(in_tensor) if out_tensor is None else out_tensor
        self._mine(in_tensor, out)
        if op != ReduceOp.SUM or out.shape != in_tensor.shape or out.dtype != in_tensor.dtype:
            raise ValueError(f"{KNOB} only sums, got {op} of {tuple(in_tensor.shape)} {in_tensor.dtype}")
        want = None
        if self._compares():
            assert self.nccl is not None
            want = self.nccl.all_reduce(in_tensor.clone(), None, op, stream)
        if in_tensor.dtype == torch.float16:
            self._sum(in_tensor, out, stream)
        else:
            self._few(in_tensor, out, stream)
        if want is not None:
            self._same(out, want, "sum")
        return out

    def _sum(self, x: Tensor, out: Tensor, stream: torch.cuda.Stream | None) -> None:
        """NCCL's sum: each card adds its quarter, then all collect. The kernel moves whole units; a sum of few numbers is filled up to 128."""
        numbers = x.numel()
        if not 0 < numbers <= SUM_AT_ONCE:
            raise ValueError(f"{KNOB}: NCCL's order for a sum of {numbers} numbers was not compared")
        size = max(-(-numbers // 8) * 8, 128)
        part = -(-size // (CARDS * 8)) * 8
        a, b = x, out
        if size != numbers or x.data_ptr() % UNIT:
            a = x.new_zeros(size)
            a[:numbers].copy_(x.view(-1))
        if size != numbers or out.data_ptr() % UNIT:
            b = out.new_empty(size)
        own = b.data_ptr() + 2 * self.rank * part
        self._run(self._scatter, stream, a.data_ptr(), own, size, part, numbers, *nccl_channels(numbers), self._orders)
        self._run(self._collect, stream, own, b.data_ptr(), 2 * size, 2 * part)
        if b is not out:
            out.view(-1).copy_(b[:numbers])

    def _few(self, x: Tensor, out: Tensor, stream: torch.cuda.Stream | None) -> None:
        """One FP32 number or a few whole ones, at boot and as a fence: brought together and added in the order of the first piece."""
        if x.numel() > (1 if x.is_floating_point() else 4096):
            raise ValueError(f"{KNOB}: NCCL's order for a sum of {x.numel()} {x.dtype} numbers is not known")
        every = x.new_empty((CARDS, x.numel()))
        self._run(self._gather, stream, x.data_ptr(), every.data_ptr(), self._bytes(x))
        third, fourth = ORDERS[0] & 3, ORDERS[0] >> 2
        first, second = (card for card in range(CARDS) if card not in (third, fourth))
        out.view(-1).copy_(((every[first] + every[second]) + every[third]) + every[fourth])

    def group_start(self, most: int = 0) -> None:
        """``most``: for a trade in which some card has nothing for another, the bytes of the
        largest part between any two; the same on all four, for all count the same pieces."""
        if self._parts is not None:
            raise RuntimeError(f"{KNOB}: a trade is still open")
        self._parts, self._most = {0: [None] * CARDS, 1: [None] * CARDS}, most

    def send(self, tensor: Tensor, dst: int, stream: torch.cuda.Stream | None = None) -> None:
        self._part(0, tensor, dst, stream)

    def recv(self, tensor: Tensor, src: int, stream: torch.cuda.Stream | None = None) -> None:
        self._part(1, tensor, src, stream)

    def _part(self, way: int, tensor: Tensor, peer: int, stream: torch.cuda.Stream | None) -> None:
        self._mine(tensor)
        if self._parts is None or stream is not None or peer == self.rank or self._parts[way][peer] is not None:
            raise RuntimeError(f"{KNOB}: one part for each other card, between group_start and group_end, on the current stream")
        self._parts[way][peer] = tensor

    def group_end(self) -> None:
        parts, self._parts = self._parts, None
        if parts is None or not self._most and any(t is None for way in parts.values() for i, t in enumerate(way) if i != self.rank):
            raise RuntimeError(f"{KNOB}: a trade without a part for every other card")
        sent, come = ([0 if t is None else self._bytes(t) for t in parts[way]] for way in (0, 1))
        # Every card but the last has the largest part, so each of them sees it, and the last one sends it.
        most = max(*sent, *come)
        if self._most:
            if most > self._most:
                raise RuntimeError(f"{KNOB}: a part of {most} bytes in a trade of at most {self._most}")
            most = self._most
        pointers = [(ct.c_void_p * CARDS)(*(0 if t is None else t.data_ptr() for t in parts[way])) for way in (0, 1)]
        sizes = [(ct.c_int64 * CARDS)(*way) for way in (sent, come)]
        self._run(self._trade, None, pointers[0], sizes[0], pointers[1], sizes[1], most)
        if self._compares():
            nccl, wanted = self.nccl, []
            assert nccl is not None
            nccl.group_start()
            for peer in range(CARDS):
                out, into = parts[0][peer], parts[1][peer]
                if out is not None:
                    nccl.send(out, peer)
                if into is not None:
                    wanted.append((into, torch.empty_like(into)))
                    nccl.recv(wanted[-1][1], peer)
            nccl.group_end()
            for got, want in wanted:
                self._same(got, want, "trade")

    def __getattr__(self, name: str) -> object:
        if name in ("broadcast", "reduce_scatter", "reduce_scatterv", "all_gatherv", "register_comm_window", "register_comm_window_raw"):
            raise RuntimeError(f"{KNOB}: {name} is not one of the calls this model makes; NCCL is not there")
        raise AttributeError(name)

    def destroy(self) -> None:
        if self in _open:
            _open.remove(self)
        if self.nccl is not None:
            self.nccl.destroy()

    # -- check
    def _compares(self) -> bool:
        return self.nccl is not None and not torch.cuda.is_current_stream_capturing()

    def _same(self, got: Tensor, want: Tensor, what: str) -> None:
        wrong = int((got.reshape(-1).view(torch.uint8) != want.reshape(-1).view(torch.uint8)).sum())
        self.compared += 1
        if wrong:
            raise RuntimeError(f"{KNOB}=check: {wrong} bytes of a {what} of {tuple(got.shape)} {got.dtype} are not NCCL's")
        if self.compared.bit_count() == 1:
            logger.info("%s=check: %d calls compared so far, 0 bytes differ", KNOB, self.compared)


class RowsOnBoard(RowsExchange):
    """VLLM_V41_ROWS_EXCHANGE's two calls by the board's kernel and through its box, in place of a box of 30 MiB."""

    def __init__(self, rank: int, group: ProcessGroup, device: torch.device, board: Board, check: bool) -> None:
        self.board = board
        super().__init__(rank, group, device, board.all_reduce, check)

    def _connect(self, group: ProcessGroup) -> None:
        self.box_size = 0

    def scatter(self, x: Tensor) -> Tensor:
        board, numbers, part = self.board, x.numel(), split_width(len(x)) * x.shape[1]
        want = None if self.wrong is None else self.nccl_sum(x.clone())[self._part(len(x))]
        own = x.data_ptr() + 2 * self.rank * part
        board._run(board._scatter, None, x.data_ptr(), own, numbers, part, numbers, *nccl_channels(numbers), board._orders)
        self.sums += 1
        if want is not None:
            self.compare(x[self._part(len(x))], want)
        return x

    def gather(self, local: Tensor, rows: int, nccl_gather: Callable[[Tensor], Tensor]) -> Tensor:
        part, board = self._part(rows), self.board
        if len(local) != part.stop - part.start:
            raise RuntimeError(f"{KNOB}: {len(local)} of {part.stop - part.start} rows handed to a gather of {rows}")
        local = local.contiguous()
        out = torch.empty(rows, *local.shape[1:], dtype=local.dtype, device=local.device)
        row = Board._bytes(out) // rows
        board._run(board._collect, None, local.data_ptr(), out.data_ptr(), rows * row, split_width(rows) * row)
        if self.wrong is not None:
            self.compare(out, nccl_gather(local))
        return out
