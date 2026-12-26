# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_INDEX_LONG: VLLM_V41_INDEX_PUSH past 131,072 keys.

There a tile of 32 rows is 8 MiB or more and NCCL adds it, so every card still
got all sums and picked for all rows. The push is the same, into the same
boxes. The take adds as NCCL does: in FP16, in the order that
VLLM_V41_ROWS_EXCHANGE learned from NCCL at start for each of its 48 pieces
(v41pf23_long.cu).

At these widths a block is 192 rows or fewer and a card's quarter of it too few
to keep a card busy with picking. So the quarters of several blocks are picked
at once. Between two blocks the cards exchange one number each: no card gets
the other three before they have taken their sums, so no box is written over
while it is read.

VLLM_V41_INDEX_TWO: from 32,769 keys on, where a tile is 32 rows, the same way
serves too, so only a last tile whose rows are no four quarters is left to
today's way (29 of the rows of a turn of about 900, not 381). Its library's push multiplies
sixteen rows with each key it reads instead of eight (index_two.cu); its take
is this one, which adds a tile under 8 MiB as the engine does.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    from .v41_index_push import IndexPush

logger = init_logger(__name__)

KNOB: Final = "VLLM_V41_INDEX_LONG"
MIN_KEYS: Final = 131072
MAX_KEYS: Final = 524288
MIN_ROWS: Final = 128
TILE: Final = 32  # rows of a sum at these widths
NCCL_BYTES: Final = 8 << 20
PICKED: Final = 32 << 20  # scores in one selection, as in a block today
TWO_KEYS: Final = 32769  # VLLM_V41_INDEX_TWO: from here on a tile is 32 rows
TWO_PICKED: Final = 16 << 20  # under MIN_KEYS: two blocks' quarters, 32 MiB
_LIBRARY: Final = Path(__file__).with_name("v41pf23_long.so")
_TWO: Final = Path(__file__).with_name("v41pf25_two.so")


def blocks(rows: int, width: int, block: int) -> list[tuple[int, int]]:
    """The blocks that are pushed, whole tiles from row 0 on. A last tile joins if its rows make four
    quarters and the engine would add it in whole units of 16 bytes; else today's way takes it."""
    end = rows if rows % 4 == 0 and width % 2 == 0 else rows // TILE * TILE
    parts = [(a, min(a + block, end)) for a in range(0, end, block)]
    if parts and parts[-1][1] - parts[-1][0] < TILE:
        parts.pop()
    return parts


def groups(parts: Sequence[tuple[int, int]], width: int, most: int = PICKED) -> list[list[tuple[int, int]]]:
    """Blocks whose quarters are picked together."""
    out: list[list[tuple[int, int]]] = []
    size = 0
    for a, b in parts:
        scores = (b - a) // 4 * width
        if not out or size + scores > most:
            out.append([])
            size = 0
        out[-1].append((a, b))
        size += scores
    return out


class IndexLong:
    def __init__(self, push: IndexPush, comm: PyNcclCommunicator, orders: Sequence[int], check: bool, library: Path = _LIBRARY, two: bool = False) -> None:
        lib, p, i = ct.CDLL(str(library)), ct.c_void_p, ct.c_int
        self._push, self._take = lib.v41pf25_push if two else lib.v41pf23_long_push, lib.v41pf23_long_take
        self._push.argtypes = [p, i, ct.c_uint32, p, p, p, i, i, i, p]
        self._take.argtypes = [p, i, ct.c_uint32, p, i, i, i, p, ct.c_int64, ct.c_int64, p, p]
        if len(orders) != 48:
            raise ValueError(f"{KNOB} needs the orders of NCCL's 48 pieces, got {len(orders)}")
        self.push, self.comm, self.check, self.two = push, comm, check, two
        self.orders = (ct.c_uint8 * 48)(*orders)
        self.one = torch.zeros(1, dtype=torch.int32, device=comm.device)
        self.four = torch.zeros(4, dtype=torch.int32, device=comm.device)

    def takes(self, rows: int, width: int, tile: int, ratio: int, top_k: int) -> bool:
        return rows >= MIN_ROWS and (TWO_KEYS if self.two else MIN_KEYS) <= width <= MAX_KEYS and tile == TILE and ratio in (1, 2) and top_k == 512

    def own_scores(self, out: Tensor, q: Tensor, weights: Tensor, keys: Tensor, live: int) -> None:
        """out [rows / 4, keys, one more if that is odd]: the finished scores of this card's quarter of the block."""
        from .v41_index_push import _CLOCK_HZ, WAIT_SECONDS

        push, rows, width = self.push, q.shape[0], keys.shape[0]
        call = push.next_call()
        stream = torch.cuda.current_stream(q.device).cuda_stream
        if keys.dtype == torch.uint8:
            push.packed.push(push, call, q, weights, keys, live)
        elif code := self._push(push.boxes, push.rank, call, q.data_ptr(), weights.data_ptr(), keys.data_ptr(), rows, width, live, stream):
            raise RuntimeError(f"{KNOB}: scores of {rows} rows, {width} keys failed with CUDA {code}")
        code = self._take(
            push.boxes[push.rank], push.rank, call, out.data_ptr(), rows, width, TILE, self.orders, push.largest_sum,
            WAIT_SECONDS * _CLOCK_HZ, push.status.data_ptr(), stream,
        )
        if code:
            raise RuntimeError(f"{KNOB}: sum of {rows} rows, {width} keys failed with CUDA {code}")

    def meet(self) -> None:
        self.comm.all_gather(self.four, self.one)

    def select(
        self, result: Tensor, q: Tensor, weights: Tensor, keys: Tensor, live: int, positions: Tensor, valid: Tensor, ratio: int,
        *, block: int, index_topk: Callable, today: Callable[[int, int], Tensor],
    ) -> int:
        """Fills result's first rows with the picked keys and says how many. today(a, b): the finished scores of rows a..b today's way."""
        width, rank, k = keys.shape[0], self.push.rank, result.shape[1]
        wide = width + width % 2
        parts = blocks(q.shape[0], width, block)
        for group in groups(parts, wide, PICKED if width >= MIN_KEYS else TWO_PICKED):
            own = [slice(a + (b - a) // 4 * rank, a + (b - a) // 4 * (rank + 1)) for a, b in group]
            count = sum(s.stop - s.start for s in own)
            if envs.VLLM_V41_INDEX_ONE_BLOCK:
                scores = picked = local = None  # the last group's go before the next one's come
            scores = torch.empty(count, wide, dtype=torch.float16, device=q.device)
            at = 0
            for (a, b), s in zip(group, own, strict=True):
                n = s.stop - s.start
                if at:
                    self.meet()  # after a group's last block the picked keys' gather does it
                self.own_scores(scores[at : at + n], q[a:b], weights[a:b], keys, live)
                if self.check:
                    self.push.compare(scores[at : at + n, :width], lambda a=a, b=b: today(a, b))
                at += n
            picked = torch.empty(4, count, k, dtype=result.dtype, device=q.device)
            local = picked[rank]
            index_topk(local, scores, torch.cat([positions[s] for s in own]), torch.cat([valid[s] for s in own]), ratio, k)
            self.comm.all_gather(picked, local)
            at = 0
            for a, b in group:
                n = (b - a) // 4
                result[a:b] = picked[:, at : at + n].reshape(b - a, k)
                at += n
        return parts[-1][1] if parts else 0


def attach(push: IndexPush, group, check: bool, two: bool = False) -> None:
    """Every card of a stage, after the boxes are made."""
    from .v41_index_push import IndexPush as Push

    exchange, comm = group.device_communicator.rows_exchange, group.device_communicator.pynccl_comm
    if exchange is None or comm is None or comm.disabled or comm.world_size != 4:
        raise ValueError(f"{KNOB} needs VLLM_V41_ROWS_EXCHANGE, which learns NCCL's order of sums, and the TP4 PyNCCL communicator")
    if push.largest_sum != NCCL_BYTES:
        raise ValueError(f"{KNOB}: NCCL adds from {push.largest_sum} bytes on, its order is known from {NCCL_BYTES}")
    library = _TWO if two else _LIBRARY
    expected = library.with_suffix(".sha256").read_text().split()[0]
    if hashlib.sha256(library.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"{KNOB} library digest mismatch at {library}")
    if Push.box_bytes(library) != Push.box_bytes():
        raise RuntimeError(f"{KNOB}: the two libraries do not agree on the box")
    push.long = IndexLong(push, comm, list(exchange.orders), check, library, two)
    logger.info("%s=%s active (rank %d)%s", KNOB, "check" if check else "1", push.rank, ", VLLM_V41_INDEX_TWO=1" if two else "")
