# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_INDEX_PLACE: a prompt step's index search dealt by place.

Every card holds all index keys. Until now each scored all of them with its own
eight heads and the four partial scores of a row and key met at the card that
picks that row's keys. Here the cards first exchange their questions (560 bytes
a row); then each scores a quarter of the places with all 32 heads, adds the
four partials in registers in the order today's sum adds them, and writes the
finished scores into the box of the card that picks. So a card's box is its
score table: no partials over the links, no launch that adds them, no wait of
one card for another inside a launch, and no rows left to today's way because
they make no four quarters.

Same products, same roundings, same order of the last sum: the same bits.
Today's sum is the engine's own (whole tiles under 8 MiB), or NCCL's: from 8
MiB on, and for a last tile whose numbers are no whole packs of eight. NCCL
adds in the pieces that VLLM_V41_ROWS_EXCHANGE learned; attach() asks NCCL once
that this holds for two such short sums as well. Only shorter ones than those
(a last tile of one to fifteen rows, by the width) stay with today's way.

The boxes are those of VLLM_V41_INDEX_PUSH behind its flags; the pick takes up
to 524,288 keys, where VLLM_V41_INDEX_TWO's stops at 262,144.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final

import torch
from torch import Tensor

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    from .v41_index_push import IndexPush

logger = init_logger(__name__)

KNOB: Final = "VLLM_V41_INDEX_PLACE"
CARDS: Final = 4
KEY_BYTES: Final = 68
ASK_BYTES: Final = 560
LINE: Final = 64  # keys a warp scores at once; the tables' rows are whole lines
TILE: Final = 32  # a tile is a multiple of this
MIN_ROWS: Final = 16
MIN_KEYS: Final = 8192
MAX_KEYS: Final = 524288
MAX_ROWS: Final = 4096
FLAGS: Final = 262144  # the box's first bytes are INDEX_PUSH's flags
SHORT: Final = 512 * 1024  # numbers from which NCCL adds an uneven sum in the learned pieces
_LIBRARY: Final = Path(__file__).with_name("v41place.so")


def last_rows(rows: int, width: int, tile: int) -> int:
    """How many rows, from row 0 on, are taken: all, but for a last tile whose sum NCCL adds in an order nobody has learned."""
    rest = rows % tile
    numbers = rest * width
    return rows - rest if numbers % 8 and numbers < SHORT else rows


def groups(rows: int, stride: int, room: int) -> list[tuple[int, int, int]]:
    """(first row, rows, rows a card picks), each group as large as a box allows."""
    most = room // (stride * 2) // 8 * 8 * CARDS
    if most < 8 * CARDS:
        raise ValueError(f"{KNOB}: a box of {room} bytes holds no eight rows of {stride} keys")
    # equal groups: a small last one would leave the cards idle
    count = -(-rows // most)
    size = -(-rows // count // (8 * CARDS)) * 8 * CARDS
    return [(a, min(size, rows - a), -(-min(size, rows - a) // (8 * CARDS)) * 8) for a in range(0, rows, size)]


class IndexPlace:
    def __init__(self, push: IndexPush, comm: PyNcclCommunicator, orders: Sequence[int], check: bool, room: int, library: Path = _LIBRARY) -> None:
        lib, p, i = ct.CDLL(str(library)), ct.c_void_p, ct.c_int
        self._ask, self._score, self._pick, self._words = lib.v41place_ask, lib.v41place_score, lib.v41place_pick, lib.v41place_pick_words
        self._ask.argtypes = [p, p, p, i, p, p]
        self._score.argtypes = [p, p, p, ct.c_int64, i, i, i, i, i, i, i, i, i, ct.c_int64, p, p]
        self._pick.argtypes = [p, p, p, p, p, i, i, i, i, p]
        if lib.v41place_ask_bytes() != ASK_BYTES or len(orders) != 48:
            raise ValueError(f"{KNOB}: another library, or {len(orders)} orders for NCCL's 48 pieces")
        self.rank, self.comm, self.check, self.room = push.rank, comm, check, room
        self.largest_sum = push.largest_sum
        self.orders = (ct.c_uint8 * 48)(*orders)
        self.boxes = (p * CARDS)(*(b + FLAGS for b in push.boxes))
        # Named device: the model is built inside a cuda device context, where a tensor is born on the card and cannot be pinned.
        self.status = torch.zeros(1, dtype=torch.int32, device="cpu").pin_memory()
        self.one = torch.zeros(1, dtype=torch.int32, device=comm.device)
        self.four = torch.zeros(CARDS, dtype=torch.int32, device=comm.device)

    def takes(self, rows: int, width: int, keys: Tensor, tile: int, ratio: int, top_k: int) -> bool:
        return (
            MIN_ROWS <= rows <= MAX_ROWS
            and MIN_KEYS <= width <= MAX_KEYS
            and not (rows == 256 and width <= 1 << 18)  # today's sum has one full tile there: 8 to 11 % faster
            and keys.dtype == torch.uint8
            and keys.shape[1] == KEY_BYTES
            and tile % TILE == 0
            and ratio in (1, 2)
            and top_k == 512
        )

    def _done(self, code: int, what: str) -> None:
        if code:
            raise RuntimeError(f"{KNOB}: {what} failed with CUDA {code}")

    def select(
        self, result: Tensor, q: Tensor, weights: Tensor, keys: Tensor, live: int, positions: Tensor, valid: Tensor, ratio: int, tile: int,
        today: Callable[[int, int], Tensor], picking: Callable[[Callable], Callable] | None = None,
    ) -> int:
        """Fills result's first rows with the picked keys and says how many. today(a, b): the finished scores of rows a..b today's way.

        picking: index_fuse.select's; result then has its columns behind the 512."""
        pick = self._topk if picking is None else picking(self._topk)
        width, k = keys.shape[0], result.shape[1]
        rows, positions, valid = last_rows(q.shape[0], width, tile), positions.long().contiguous(), valid.contiguous()
        if rows < MIN_ROWS:
            return 0
        if int(self.status[0]):
            raise RuntimeError(f"{KNOB}: a question of an earlier step was no E2M1 number")
        stream = torch.cuda.current_stream(q.device).cuda_stream
        stride = -(-width // LINE) * LINE
        everyone = torch.empty(CARDS, q.shape[0], ASK_BYTES, dtype=torch.uint8, device=q.device)
        mine = everyone[self.rank]
        self._done(self._ask(mine.data_ptr(), q.data_ptr(), weights.data_ptr(), q.shape[0], self.status.data_ptr(), stream), "the questions")
        self.comm.all_gather(everyone, mine)
        for first, count, part in groups(rows, stride, self.room):
            # `rows` here is the step's own count: it says how long the last tile's sum is
            code = self._score(
                everyone.data_ptr(), keys.data_ptr(), self.boxes, self.room, self.rank, q.shape[0], width, live, stride, first, count, part, tile,
                self.largest_sum, self.orders, stream,
            )
            self._done(code, f"scores of {count} rows, {width} keys")
            self.comm.all_gather(self.four, self.one)  # nobody picks before all four have written
            low = first // tile * tile  # today's sums are of whole tiles, and every card takes part in them
            want = today(low, min(-(-(first + count) // tile) * tile, q.shape[0])) if self.check else None
            own = slice(first + self.rank * part, min(first + (self.rank + 1) * part, first + count))
            picked = torch.empty(CARDS, part, k, dtype=result.dtype, device=q.device)
            local = picked[self.rank]
            if own.stop > own.start:
                n = own.stop - own.start
                if want is not None:
                    self._compare(n, stride, want[own.start - low : own.stop - low])
                pick(local[:n], self._table(n, stride)[:, :width], positions[own], valid[own], ratio, 512)
            self.comm.all_gather(picked, local)  # and nobody writes the next group before all four have picked
            result[first : first + count] = picked.view(CARDS * part, k)[:count]
        return rows

    def _topk(self, out: Tensor, scores: Tensor, positions: Tensor, valid: Tensor, ratio: int, _k: int) -> None:
        """index_topk's own terms, by the library's picker."""
        rows, width = scores.shape
        work = torch.empty(self._words(rows, width), dtype=torch.int32, device=out.device)
        code = self._pick(
            scores.data_ptr(), positions.data_ptr(), valid.data_ptr(), out.data_ptr(), work.data_ptr(), rows, width, scores.stride(0), ratio,
            torch.cuda.current_stream(out.device).cuda_stream,
        )
        self._done(code, f"the pick of {rows} rows, {width} keys")

    def _table(self, rows: int, stride: int) -> Tensor:
        """This card's inbox: the finished scores of the rows it picks for."""
        from vllm.model_executor.layers.quantization.gguf_shared_prefill import _DeviceView

        return torch.as_tensor(_DeviceView(self.boxes[self.rank], (rows, stride * 2), "|u1"), device=self.one.device).view(torch.float16)

    def _compare(self, rows: int, stride: int, want: Tensor) -> None:
        """VLLM_V41_INDEX_PLACE=check: today's sum of the same rows, every word."""
        got = self._table(rows, stride).view(torch.int16)
        wrong = int((got[:, : want.shape[1]] != want.contiguous().view(torch.int16)).sum())
        if wrong:
            raise RuntimeError(f"{KNOB}=check: {wrong} of {want.numel()} scores differ from today's sum")


def know_short_sums(rank: int, device: torch.device, orders: Sequence[int], nccl_sum: Callable[[Tensor], Tensor]) -> None:
    """NCCL must add an uneven sum of SHORT numbers, and one as a turn's last tile has, in the pieces and orders it was learned in."""
    from .v41_rows_exchange import _ORDERS, _WITNESS

    kinds = torch.tensor([_ORDERS.index((o & 3, o >> 2)) for o in orders], device=device)
    for numbers in (SHORT + 3, 29 * 126852):
        channel = (numbers + 49151) // 49152 * 4096
        at = torch.arange(numbers, device=device)
        nth = (at // channel).clamp(max=11)
        count = (numbers - nth * channel).clamp(max=channel)
        count = torch.where(nth == 11, numbers - 11 * channel, count)
        piece = 4 * nth + (at - nth * channel) // ((count + 31) // 32 * 8)
        for cards, results in _WITNESS:
            total = nccl_sum(torch.full((numbers,), cards[rank], dtype=torch.float16, device=device))
            wrong = int((total != torch.tensor(results, dtype=torch.float16, device=device)[kinds[piece]]).sum())
            if wrong:
                raise RuntimeError(f"{KNOB}: NCCL adds {wrong} of {numbers} numbers in another order than it was learned in")


def attach(push: IndexPush, check: bool) -> None:
    """Every card of a stage, after the boxes and VLLM_V41_INDEX_LONG's and _PACKED's sides are made."""
    if push.long is None or push.packed is None:
        raise ValueError(f"{KNOB} needs VLLM_V41_INDEX_LONG and VLLM_V41_INDEX_PACKED, whose orders and keys it uses")
    expected = _LIBRARY.with_suffix(".sha256").read_text().split()[0]
    if hashlib.sha256(_LIBRARY.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"{KNOB} library digest mismatch at {_LIBRARY}")
    comm, orders = push.long.comm, list(push.long.orders)
    know_short_sums(push.rank, comm.device, orders, comm.all_reduce)
    push.place = IndexPlace(push, comm, orders, check, push.box_bytes() - FLAGS)
    logger.info("%s=%s active (rank %d)", KNOB, "check" if check else "1", push.rank)
