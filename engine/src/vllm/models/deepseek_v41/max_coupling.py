# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_MAX_COUPLING=1: a sampled round keeps a guess as often as any exact rule can.

Without it guess and target draw with the same noise (coupled_draw.py), and a guess is kept
when both draws give the same token: with chance at least (1 - d) / (1 + d), d the distance
between the two laws. Here a guess x from the drafter's law q is kept with chance
min(1, p(x) / q(x)), and the first one refused is replaced by a draw from max(p - q, 0):
1 - d, the most there is. Every written token still has the target's law
(shown by enumerating small cases, with live rows).

What changes for a sampled request: the words, not their law. The text now depends on where
rounds begin, so the same seed gives the same text only from the same state. Greedy requests
do not come here. Nor do steps with a grammar, log-probabilities, top-k, top-p, min-p,
penalties or several requests: the guesses are still drawn with the shared noise, so the
paths those steps have always taken check them as before.

``draw`` runs inside the drafter's coupled graph, ``check`` after the target's last stage.
The scores a guess was drawn from stay on the card, one set a request slot, until its check;
a guess that is not the one drawn there is not used (counted in ``foreign``).
"""

from __future__ import annotations

import ctypes as ct
from collections.abc import Sequence

import torch
from torch import Tensor

from vllm.logger import init_logger
from vllm.model_executor.kernels import v41emc_bind as emc
from vllm.models.deepseek_v41.live_rows import DEAD

logger = init_logger(__name__)
LOOK_EVERY = 512  # rounds between two looks at the count of foreign guesses


def _pointer(t: Tensor) -> int:
    if t.data_ptr() % 16 or not t.is_contiguous():
        raise ValueError(f"V4.1 maximal coupling: a buffer {tuple(t.shape)} {t.dtype} that is not aligned and contiguous")
    return t.data_ptr()


def _is(name: str, t: Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> int:
    if tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous():
        raise ValueError(f"V4.1 maximal coupling: {name} must be contiguous {shape} {dtype}, got {tuple(t.shape)} {t.dtype}")
    return t.data_ptr()


class MaxCoupling:
    """On one card of four. ``picks`` is the engine's DraftTokens: its packed table and live-rows state."""

    def __init__(self, picks, slots: int, scale: float, boxes: Sequence[int], library: ct.CDLL) -> None:
        if len(boxes) != emc.CARDS or len(set(boxes)) != emc.CARDS or any(not b or b % 16 for b in boxes):
            raise ValueError("V4.1 maximal coupling needs four aligned shared buffers")
        if slots < 1 or not scale > 0:
            raise ValueError("V4.1 maximal coupling: at least one slot, a draft temperature above 0")
        self.picks, self.slots, self.scale, self.boxes, self.library = picks, slots, scale, boxes, library
        self.count = len(picks.weight)
        self.pitch = -(-self.count // 8) * 8
        device, rank = picks.weight.device, picks.rank
        self.device, self.rank = device, rank
        chunks = -(-self.count // emc.SPAN)
        new = lambda *shape, dtype=torch.int32: torch.zeros(shape, dtype=dtype, device=device)  # noqa: E731
        self.score = new(slots, emc.GUESSES, self.pitch, dtype=torch.float32)
        self.drawn = new(slots, emc.GUESSES, 2, dtype=torch.int64).fill_(-1)
        self.slot, self._slot = new(1), 0
        self.best, self.arrived, self.flag = new(-(-self.count // emc.WIDE), 2), new(4), new(4)
        self.part, self.norm = new(emc.LAWS, chunks, 2, dtype=torch.float32), new(2, dtype=torch.float32)
        self.state, self.last = new(4), new(chunks, 4)
        self.rounds, self._seen, self._look = 0, 0, None
        if rc := library.emc_open(boxes[rank]):
            raise RuntimeError(f"V4.1 maximal coupling: mailbox, CUDA error {rc}")

    def _stream(self) -> int | None:
        return torch.cuda.current_stream(self.device).cuda_stream if self.device.type == "cuda" else None

    def select(self, slot: int, request: int = 0) -> None:
        """Outside the graph, before the picks: the request slot whose guesses come next. ``request``: its stream's key (block_check.py)."""
        if not 0 <= slot < self.slots:
            raise ValueError(f"V4.1 maximal coupling: slot {slot} of {self.slots}")
        if slot != self._slot:
            self.slot.fill_(slot)
            self._slot = slot

    def checked_elsewhere(self, slot: int, request: int) -> None:
        """The engine's keyed choice has checked this request's guesses: here they carry its noise in every round (not so in block_check.py)."""

    def draw(self, logits: Tensor, anchor: Tensor, temperature: Tensor, key: Tensor, positions: Tensor) -> Tensor:
        """This card's [5, n] FP16 base logits to the round's five guesses, the same on every card."""
        p, n = self.picks, emc.GUESSES
        if logits.dim() != 2 or logits.shape[0] != n or logits.shape[1] < self.count or logits.dtype != torch.float16:
            raise ValueError(f"V4.1 maximal coupling: base logits {tuple(logits.shape)} {logits.dtype}")
        anchor = anchor.reshape(-1)[:1].to(torch.int64)
        tokens = torch.empty(n, dtype=torch.int64, device=logits.device)
        a = emc.Draw(
            box=(ct.c_void_p * 4)(*self.boxes), rank=self.rank, start=p.start, count=self.count, stride=logits.stride(0), vocab=len(p.embed),
            dead=DEAD, scale=self.scale, pitch=self.pitch, logits=logits.data_ptr(),
            code=_pointer(p.code), row=_pointer(p.row), embed=p.embed.data_ptr(), token=_pointer(p.table),
            anchor=anchor.data_ptr(), key=_is("key", key, (1,), torch.int64), positions=_is("positions", positions, (n,), torch.int64),
            temperature=_is("temperature", temperature, (1,), torch.float32), slot=self.slot.data_ptr(), best=self.best.data_ptr(),
            arrived=self.arrived.data_ptr(), flag=self.flag.data_ptr(), tokens=tokens.data_ptr(), score=self.score.data_ptr(),
            drawn=_pointer(self.drawn),
        )  # fmt: skip
        if p.trust is not None:
            a.trust, a.trust_embed, a.row_cost = p.trust.data_ptr(), p.trust_embed.data_ptr(), p.row_cost.data_ptr()
        if rc := self.library.emc_draw(a, self._stream()):
            raise RuntimeError(f"V4.1 maximal coupling: draw, CUDA error {rc}")
        return tokens

    def check(self, logits: Tensor, slot: int, temperature: Tensor, key: Tensor, positions: Tensor, drafts: Tensor, width: int) -> tuple[Tensor, Tensor]:
        """[1, width] tokens and [1] count, as greedy_verify returns them. Row i of the target's logits is what follows positions[i]."""
        rows = len(logits)
        if not 1 <= rows <= emc.ROWS or width < rows or logits.shape[1] < self.count or logits.dtype != torch.float16 or not 0 <= slot < self.slots:
            raise ValueError(f"V4.1 maximal coupling: {tuple(logits.shape)} {logits.dtype} target logits, width {width}, slot {slot}")
        tokens = torch.empty((1, width), dtype=torch.int64, device=logits.device)
        kept = torch.empty(1, dtype=torch.int32, device=logits.device)
        a = emc.Check(
            box=(ct.c_void_p * 4)(*self.boxes), rank=self.rank, start=self.picks.start, count=self.count, stride=logits.stride(0), rows=rows, width=width,
            dead=DEAD, slot=slot, scale=self.scale, pitch=self.pitch, logits=logits.data_ptr(),
            temperature=_is("temperature", temperature, (1,), torch.float32), key=_is("key", key, (1,), torch.int64),
            positions=_is("positions", positions, (rows,), torch.int64), drafts=_is("drafts", drafts, (rows,), torch.int32),
            score=self.score.data_ptr(), drawn=self.drawn.data_ptr(), part=self.part.data_ptr(), arrived=self.arrived[2:].data_ptr(),
            state=self.state.data_ptr(), norm=self.norm.data_ptr(), best=_pointer(self.last), tokens=tokens.data_ptr(), kept=kept.data_ptr(),
        )  # fmt: skip
        if rc := self.library.emc_check(a, self._stream()):
            raise RuntimeError(f"V4.1 maximal coupling: check, CUDA error {rc}")
        self._watch()
        return tokens, kept

    def _watch(self) -> None:
        """Every so often the count of rounds that brought a guess nobody drew here, without waiting for the card."""
        self.rounds += 1
        if self.rounds % LOOK_EVERY == 0:
            if self._look is None:
                self._look = torch.zeros(1, dtype=torch.int32, pin_memory=self.device.type == "cuda")
            elif int(self._look) != self._seen:
                logger.warning(
                    "VLLM_V41_MAX_COUPLING: %d rounds so far were checked with a guess that was not drawn for them; such guesses are not used "
                    "(the text is right, the round is slower)", int(self._look),
                )
                self._seen = int(self._look)
            self._look.copy_(self.state[2:3], non_blocking=True)


def build(picks, slots: int, scale: float) -> MaxCoupling:
    """Once per last-stage worker, after the picks (their build checked group, cards and direct access)."""
    from vllm.distributed import get_tp_group
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

    group = get_tp_group()
    boxes = CustomAllreduce.create_shared_buffer(emc.MAIL_BYTES, group=group.cpu_group)
    coupling = MaxCoupling(picks, slots, scale, boxes, emc.library())
    group.barrier()  # nobody may write into a box before its owner has emptied it
    logger.info(
        "VLLM_V41_MAX_COUPLING=1 active: sampled guesses kept with chance sum min(p, q), %d slots, draft temperature x %.3g, rank %d",
        slots, scale, picks.rank,
    )
    return coupling
