# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ROWS_EXCHANGE: quarters of a prompt chunk between the four cards.

With VLLM_V41_HC_ROWS every card transforms only its own quarter of a prompt
chunk's rows, yet the two sums of a layer still brought it all rows. This
delivers a card its own quarter of the sum, added in the order NCCL adds (the
result is byte-equal to those rows of NCCL's sum), and carries the gathers that
follow over the same wires.

NCCL's order is learned from NCCL itself when the communicator is made: for each
of the 48 pieces it cuts a buffer into, three sets of four numbers tell the
twelve possible orders apart. A piece that fits none, or two, stops the boot.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Final

import torch
from torch import Tensor
from torch.distributed import ProcessGroup, barrier

from vllm.logger import init_logger

logger = init_logger(__name__)

WIDTH: Final = 5120
MAX_ROWS: Final = 4096
SUM_ROWS: Final = 820  # NCCL adds from here up; below, the engine's own kernel
GATHER_ROWS: Final = 768
CHANNELS: Final = 12
PIECES: Final = 48
WAIT_SECONDS: Final = 120
_CLOCK_HZ: Final = 1_530_000_000
_LIBRARY: Final = Path(__file__).with_name("v41lk23_exchange.so")
# ((first + second) + third) + fourth: third and fourth card, first and second are the
# other two. Then four numbers, one a card, and what each order makes of them in FP16.
_ORDERS: Final = ((2, 3), (3, 2), (1, 3), (3, 1), (1, 2), (2, 1), (0, 3), (3, 0), (0, 2), (2, 0), (0, 1), (1, 0))
_WITNESS: Final = (
    (
        (1.0361328125, -9.828125, 7.578125, -0.13623046875),
        (-1.34765625, -1.34375, -1.34765625, -1.34375, -1.3515625, -1.3515625, -1.349609375, -1.3505859375, -1.34375, -1.3466796875, -1.3515625, -1.3505859375),
    ),
    (
        (64.375, -0.2255859375, -39.125, -18.828125),
        (6.171875, 6.1875, 6.203125, 6.1953125, 6.21875, 6.2109375, 6.203125, 6.1875, 6.1875, 6.1875, 6.2109375, 6.21875),
    ),
    (
        (3.625, 6.04296875, 32.6875, 309.0),
        (351.5, 351.5, 351.25, 351.25, 351.25, 351.25, 351.25, 351.5, 351.25, 351.5, 351.5, 351.5),
    ),
)


def split_width(rows: int) -> int:
    return (rows + 3) // 4


def learn_orders(rank: int, device: torch.device, nccl_sum: Callable[[Tensor], Tensor]) -> list[int]:
    """The order NCCL adds each of the 48 pieces in, as third | fourth << 2."""
    count = MAX_ROWS * WIDTH
    channel = (count + 49151) // 49152 * 4096
    body = (CHANNELS - 1) * channel
    pieces = [(k * (channel // 4), channel // 4) for k in range(PIECES - 4)]
    tail = (count - body) // 4
    pieces += [(body + k * tail, tail) for k in range(4)]
    fits = torch.ones(PIECES, len(_ORDERS), dtype=torch.bool)
    for mine, results in _WITNESS:
        sample = torch.full((MAX_ROWS, WIDTH), mine[rank], dtype=torch.float16, device=device)
        total = nccl_sum(sample).view(-1)
        low = torch.stack([total[a : a + n].min() for a, n in pieces])
        high = torch.stack([total[a : a + n].max() for a, n in pieces])
        expected = torch.tensor(results, dtype=torch.float16, device=device)
        fits &= ((low[:, None] == expected) & (high[:, None] == expected)).cpu()
    if not bool((fits.sum(1) == 1).all()):
        raise RuntimeError(
            f"VLLM_V41_ROWS_EXCHANGE: NCCL adds {int((fits.sum(1) != 1).sum())} of {PIECES} pieces in no single known order"
        )
    return [_ORDERS[k][0] | _ORDERS[k][1] << 2 for k in fits.int().argmax(1).tolist()]


class RowsExchange:
    """One card's side. The four boxes live as long as the communicator."""

    knob = "VLLM_V41_ROWS_EXCHANGE"

    def __init__(self, rank: int, group: ProcessGroup, device: torch.device, nccl_sum: Callable[[Tensor], Tensor], check: bool) -> None:
        if torch.cuda.get_device_capability(device) != (7, 0):
            raise RuntimeError(f"{self.knob} requires sm_70")
        self.rank, self.device, self.nccl_sum = rank, device, nccl_sum
        self._connect(group)
        self.orders = (ct.c_uint8 * PIECES)(*learn_orders(rank, device, nccl_sum))
        self.status = torch.zeros(1, dtype=torch.int32, device="cpu").pin_memory()  # never the caller's default device
        self.call = 0
        self.rows = 0  # of the chunk whose layers want only their quarter; 0 outside
        self.sums = 0
        self.wrong = torch.zeros((), dtype=torch.int64, device=device) if check else None
        self.checked = 0
        logger.info("%s=%s active (rank %d, box %d MiB)", self.knob, "check" if check else "1", rank, self.box_size >> 20)

    def _connect(self, group: ProcessGroup) -> None:
        expected = _LIBRARY.with_suffix(".sha256").read_text().split()[0]
        if hashlib.sha256(_LIBRARY.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"VLLM_V41_ROWS_EXCHANGE library digest mismatch at {_LIBRARY}")
        lib, p, i, n = ct.CDLL(str(_LIBRARY)), ct.c_void_p, ct.c_int, ct.c_int64
        lib.v41lk23_box_bytes.restype = n
        self._scatter, self._gather = lib.v41lk23_scatter, lib.v41lk23_gather
        self._scatter.argtypes = [p, i, ct.c_uint32, p, i, i, p, n, p, p]
        self._gather.argtypes = [p, i, ct.c_uint32, p, p, i, i, n, p, p]
        self._share(lib.v41lk23_box_bytes(), group)

    def _share(self, size: int, group: ProcessGroup) -> None:
        """Memory of this card that the other three write into, all zeros, and theirs."""
        from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
        from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

        boxes = CustomAllreduce.create_shared_buffer(size, group=group)
        CudaRTLibrary().cudaMemset(ct.c_void_p(boxes[self.rank]), 0, size)
        torch.cuda.synchronize(self.device)
        barrier(group=group)  # nobody writes into a box that is still being cleared
        self.boxes, self.box_size = (ct.c_void_p * 4)(*boxes), size

    # The model opens a chunk at the first layer that keeps only its own rows, and closes it at the last.
    def open(self, rows: int) -> None:
        if self.rows:
            raise RuntimeError(f"{self.knob}: a chunk is still open")
        self.rows, self.sums = rows, 0

    def turn(self, rows: int) -> None:
        """Chunks that take turns share one opening (VLLM_V41_READ_HALF): from here on one of so many rows. Nothing while none is open."""
        if rows < SUM_ROWS:
            raise ValueError(f"{self.knob}: a chunk of {rows} rows in turn with others")
        if self.rows:
            self.rows = rows

    def close(self, sums: int) -> None:
        rows, self.rows = self.rows, 0
        expected = sums if rows >= SUM_ROWS else 0
        if self.sums != expected:
            raise RuntimeError(f"{self.knob}: {self.sums} sums in a chunk of {rows} rows, expected {expected}")
        if self.wrong is not None:
            wrong = int(self.wrong)
            if wrong:
                raise RuntimeError(f"{self.knob}=check: {wrong} words differ from NCCL")
            logger.info("%s=check: %d rows, %d calls compared so far, 0 words differ", self.knob, rows, self.checked)

    def takes(self, x: Tensor) -> bool:
        return (
            self.rows >= SUM_ROWS
            and x.shape == (self.rows, WIDTH)
            and x.dtype == torch.float16
            and x.is_contiguous()
        )

    def carries(self, local: Tensor, rows: int) -> bool:
        return GATHER_ROWS <= rows <= MAX_ROWS and local.ndim == 2 and local.shape[1] == WIDTH and local.dtype == torch.float16

    def _next(self) -> int:
        late = int(self.status[0])
        if late:
            raise RuntimeError(f"{self.knob}: a card waited over {WAIT_SECONDS} s in exchange {late}")
        self.call += 1
        return self.call

    def _part(self, rows: int) -> slice:
        width = split_width(rows)
        return slice(self.rank * width, min(self.rank * width + width, rows))

    def scatter(self, x: Tensor) -> Tensor:
        """x, in which this card's own rows now hold the sum. The other rows hold what they held."""
        rows = len(x)
        want = None if self.wrong is None else self.nccl_sum(x.clone())[self._part(rows)]
        code = self._scatter(
            self.boxes, self.rank, self._next(), x.data_ptr(), rows, split_width(rows), self.orders,
            WAIT_SECONDS * _CLOCK_HZ, self.status.data_ptr(), torch.cuda.current_stream(self.device).cuda_stream,
        )
        if code:
            raise RuntimeError(f"VLLM_V41_ROWS_EXCHANGE: sum of {rows} rows failed with CUDA {code}")
        self.sums += 1
        if want is not None:
            self.compare(x[self._part(rows)], want)
        return x

    def gather(self, local: Tensor, rows: int, nccl_gather: Callable[[Tensor], Tensor]) -> Tensor:
        """All rows of the four cards' quarters. The last card's may be short."""
        part = self._part(rows)
        if len(local) != part.stop - part.start:
            raise RuntimeError(f"VLLM_V41_ROWS_EXCHANGE: {len(local)} of {part.stop - part.start} rows handed to a gather of {rows}")
        local = local.contiguous()
        out = torch.empty(rows, WIDTH, dtype=local.dtype, device=self.device)
        code = self._gather(
            self.boxes, self.rank, self._next(), local.data_ptr(), out.data_ptr(), rows, split_width(rows),
            WAIT_SECONDS * _CLOCK_HZ, self.status.data_ptr(), torch.cuda.current_stream(self.device).cuda_stream,
        )
        if code:
            raise RuntimeError(f"VLLM_V41_ROWS_EXCHANGE: gather of {rows} rows failed with CUDA {code}")
        if self.wrong is not None:
            self.compare(out, nccl_gather(local))
        return out

    def compare(self, got: Tensor, want: Tensor) -> None:
        assert self.wrong is not None
        self.wrong += (got.contiguous().view(torch.int16) != want.contiguous().view(torch.int16)).sum()
        self.checked += 1
