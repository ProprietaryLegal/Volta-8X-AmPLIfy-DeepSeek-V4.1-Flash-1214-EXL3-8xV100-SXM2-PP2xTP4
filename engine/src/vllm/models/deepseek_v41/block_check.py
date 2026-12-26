# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_BLOCK_CHECK=<draft temperature>: the five guesses of a sampled round are judged together.

VLLM_V41_MAX_COUPLING judges them one after another: at the first refusal the round ends, and what the later guesses
would have been worth is lost. Together (block verification, Sun and others 2024) the longest run that the target's law
allows is kept; every written token still has the target's law (kernels/v41five/law.py proves it by enumeration, with
live rows). Greedy requests do not come here: their text does not change by a word.

What a sampled request's text depends on changes with it: the noise of a round is keyed by the request and the round's
first place, because every guess is looked at in every round. So a round's draw has to know who will check it: steps
with a grammar, top-p, penalties and the like are checked by the engine's keyed choice as before, and for them the
guesses are drawn with the shared noise of their places (and at VLLM_V41_COUPLED_DRAFT_TEMP). The draw goes by who
checked the request's round before; where that changes, one round keeps no guess, and the text is right all the same.
"""

from __future__ import annotations

import ctypes as ct
from collections.abc import Sequence

import torch
from torch import Tensor

from vllm.logger import init_logger
from vllm.model_executor.kernels import v41five_bind as five
from vllm.models.deepseek_v41.live_rows import DEAD
from vllm.models.deepseek_v41.max_coupling import MaxCoupling, _is, _pointer

logger = init_logger(__name__)


class BlockCheck(MaxCoupling):
    """On one card of four. ``scale``: the draft temperature of the rounds judged here; ``keyed``: that of the others."""

    def __init__(self, picks, slots: int, scale: float, keyed: float, boxes: Sequence[int], library: ct.CDLL) -> None:
        if len(boxes) != five.CARDS or len(set(boxes)) != five.CARDS or any(not b or b % 16 for b in boxes):
            raise ValueError("V4.1 block check needs four aligned shared buffers")
        if not 0 < slots < five.KEYED or not scale > 0 or not keyed > 0:
            raise ValueError("V4.1 block check: at least one slot, draft temperatures above 0")
        self.picks, self.slots, self.scale, self.keyed, self.boxes, self.library = picks, slots, scale, keyed, boxes, library
        self.count = len(picks.weight)
        if self.count > five.CHUNKS * five.SPAN:
            raise ValueError(f"V4.1 block check: {self.count} words on a card")
        self.pitch = -(-self.count // 8) * 8
        device, rank = picks.weight.device, picks.rank
        self.device, self.rank = device, rank
        new = lambda *shape, dtype=torch.int32: torch.zeros(shape, dtype=dtype, device=device)  # noqa: E731
        self.score = new(slots, five.GUESSES, self.pitch, dtype=torch.float32)
        self.drawn = new(slots, five.GUESSES, 2, dtype=torch.int64).fill_(-1)
        self.slot, self._slot = new(1), 0
        self.best, self.arrived, self.flag = new(-(-self.count // five.WIDE), 2), new(4), new(4)
        self.part, self.norm = new(five.LAWS, five.CHUNKS, 2, dtype=torch.float32), new(five.LAWS + five.ROWS, dtype=torch.float32)
        self.state, self.last = new(4), new(five.PIECES * five.ROWS, 4)
        self.rounds, self._seen, self._look = 0, 0, None
        self._elsewhere: dict[int, int] = {}  # slot: the request whose last round the keyed choice checked
        if rc := library.five_open(boxes[rank]):
            raise RuntimeError(f"V4.1 block check: mailbox, CUDA error {rc}")

    def select(self, slot: int, request: int = 0) -> None:
        """Outside the graph, before the picks: whose guesses come next. ``request``: its stream's key."""
        if not 0 <= slot < self.slots:
            raise ValueError(f"V4.1 block check: slot {slot} of {self.slots}")
        value = slot + (five.KEYED if self._elsewhere.get(slot) == request else 0)
        if value != self._slot:
            self.slot.fill_(value)
            self._slot = value

    def checked_elsewhere(self, slot: int, request: int) -> None:
        """The engine's keyed choice has checked this request's guesses, and will most likely check the next."""
        self._elsewhere[slot] = request

    def draw(self, logits: Tensor, anchor: Tensor, temperature: Tensor, key: Tensor, positions: Tensor) -> Tensor:
        """This card's [5, n] FP16 base logits to the round's five guesses, the same on every card."""
        p, n = self.picks, five.GUESSES
        if logits.dim() != 2 or logits.shape[0] != n or logits.shape[1] < self.count or logits.dtype != torch.float16:
            raise ValueError(f"V4.1 block check: base logits {tuple(logits.shape)} {logits.dtype}")
        anchor = anchor.reshape(-1)[:1].to(torch.int64)
        tokens = torch.empty(n, dtype=torch.int64, device=logits.device)
        a = five.Draw(
            box=(ct.c_void_p * 4)(*self.boxes), rank=self.rank, start=p.start, count=self.count, stride=logits.stride(0), vocab=len(p.embed),
            dead=DEAD, scale=self.scale, keyed=self.keyed, pitch=self.pitch, logits=logits.data_ptr(),
            code=_pointer(p.code), row=_pointer(p.row), embed=p.embed.data_ptr(), token=_pointer(p.table),
            anchor=anchor.data_ptr(), key=_is("key", key, (1,), torch.int64), positions=_is("positions", positions, (n,), torch.int64),
            temperature=_is("temperature", temperature, (1,), torch.float32), slot=self.slot.data_ptr(), best=self.best.data_ptr(),
            arrived=self.arrived.data_ptr(), flag=self.flag.data_ptr(), tokens=tokens.data_ptr(), score=self.score.data_ptr(),
            drawn=_pointer(self.drawn),
        )  # fmt: skip
        if p.trust is not None:
            a.trust, a.trust_embed, a.row_cost = p.trust.data_ptr(), p.trust_embed.data_ptr(), p.row_cost.data_ptr()
        if rc := self.library.five_draw(a, self._stream()):
            raise RuntimeError(f"V4.1 block check: draw, CUDA error {rc}")
        return tokens

    def check(self, logits: Tensor, slot: int, temperature: Tensor, key: Tensor, positions: Tensor, drafts: Tensor, width: int) -> tuple[Tensor, Tensor]:
        """[1, width] tokens and [1] count, as greedy_verify returns them. Row i of the target's logits is what follows positions[i]."""
        rows = len(logits)
        if not 1 <= rows <= five.ROWS or width < rows or logits.shape[1] < self.count or logits.dtype != torch.float16 or not 0 <= slot < self.slots:
            raise ValueError(f"V4.1 block check: {tuple(logits.shape)} {logits.dtype} target logits, width {width}, slot {slot}")
        tokens = torch.empty((1, width), dtype=torch.int64, device=logits.device)
        kept = torch.empty(1, dtype=torch.int32, device=logits.device)
        a = five.Check(
            box=(ct.c_void_p * 4)(*self.boxes), rank=self.rank, start=self.picks.start, count=self.count, stride=logits.stride(0), rows=rows, width=width,
            dead=DEAD, slot=slot, scale=self.scale, pitch=self.pitch, logits=logits.data_ptr(),
            temperature=_is("temperature", temperature, (1,), torch.float32), key=_is("key", key, (1,), torch.int64),
            positions=_is("positions", positions, (rows,), torch.int64), drafts=_is("drafts", drafts, (rows,), torch.int32),
            score=self.score.data_ptr(), drawn=self.drawn.data_ptr(), part=self.part.data_ptr(), arrived=self.arrived[2:].data_ptr(),
            state=self.state.data_ptr(), norm=self.norm.data_ptr(), best=_pointer(self.last), tokens=tokens.data_ptr(), kept=kept.data_ptr(),
        )  # fmt: skip
        if rc := self.library.five_check(a, self._stream()):
            raise RuntimeError(f"V4.1 block check: check, CUDA error {rc}")
        self._elsewhere.pop(slot, None)
        self._watch()
        return tokens, kept


def build(picks, slots: int, scale: float, keyed: float) -> BlockCheck:
    """Once per last-stage worker, after the picks (their build checked group, cards and direct access)."""
    from vllm.distributed import get_tp_group
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

    group = get_tp_group()
    boxes = CustomAllreduce.create_shared_buffer(five.MAIL_BYTES, group=group.cpu_group)
    check = BlockCheck(picks, slots, scale, keyed, boxes, five.library())
    group.barrier()  # nobody may write into a box before its owner has emptied it
    logger.info(
        "VLLM_V41_BLOCK_CHECK=%.3g active: a sampled round's five guesses judged together, %d slots, draft temperature x %.3g (x %.3g where the keyed "
        "choice checks), rank %d", scale, slots, scale, keyed, picks.rank,
    )
    return check
