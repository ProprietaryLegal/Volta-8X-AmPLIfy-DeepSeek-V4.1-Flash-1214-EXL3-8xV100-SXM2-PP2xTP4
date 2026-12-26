# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_COPY_GUESSES=<n>: where a chat goes on as it already stands somewhere in itself, the round's guesses are copied from there.

A chat repeats itself: a name, a quote, a file it was given and reads back. When the text's last n tokens (or more, the longest
match counts) stood before, and the drafter's own first guess is the word that followed there, the four guesses behind it are
replaced by the words that followed. They are checked like every guess, so greedy text does not change by a word and sampled
text keeps the model's law: why, and what must not be done for it to stay so, is said in kernels/v41copies/copies.cu.

This runs on the last board alone, on the card, between the drafter and the result's way back: the first board, the
scheduler and VLLM_V41_SHADOW see the guesses as the round's own. Each card keeps the text of every request slot (four bytes
a token). Rounds whose tokens the one-launch choice did not choose (grammars, penalties, top-p, several requests) keep the
drafter's guesses.
"""

from __future__ import annotations

import ctypes as ct
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from vllm.logger import init_logger
from vllm.model_executor.kernels import v41copies_bind as bind
from vllm.models.deepseek_v41.live_rows import DEAD

if TYPE_CHECKING:
    from vllm.models.deepseek_v41.max_coupling import MaxCoupling

logger = init_logger(__name__)
KNOB = "VLLM_V41_COPY_GUESSES"
SAY_EVERY = 512  # rounds between two looks at the counters; before that a look at 64, 128 and 256, so that a short run says something too


def _at(name: str, t: Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> int:
    if tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous():
        raise ValueError(f"{KNOB}: {name} must be contiguous {shape} {dtype}, got {tuple(t.shape)} {t.dtype}")
    return t.data_ptr()


class CopiedGuesses:
    """On one card of the last board."""

    def __init__(self, least: int, texts: Tensor, totals: Tensor, device: torch.device, library: ct.CDLL) -> None:
        """``texts`` [slots, most] and ``totals`` [slots]: the engine's own, the texts in host memory that the card reads."""
        slots, self.most = texts.shape
        if not 2 <= least <= bind.REACH:
            raise ValueError(f"{KNOB}={least}: from 2 to {bind.REACH} tokens alike")
        if texts.dtype != torch.int32 or not texts.is_contiguous() or totals.dtype != torch.int32 or tuple(totals.shape) != (slots,):
            raise ValueError(f"{KNOB}: texts {tuple(texts.shape)} {texts.dtype}, lengths {tuple(totals.shape)} {totals.dtype}")
        self.least, self.texts, self.totals, self.device, self.library = least, texts, totals, device, library
        self.words = torch.zeros(slots, self.most, dtype=torch.int32, device=device)
        self.known = torch.zeros(slots, dtype=torch.int32, device=device)
        self.best = torch.zeros(1, dtype=torch.int64, device=device)
        self.state = torch.zeros(4, dtype=torch.int32, device=device)
        self.fresh = set(range(slots))
        self.rounds, self._look = 0, None

    def started(self, slot: int) -> None:
        """A request slot takes a new request."""
        self.fresh.add(slot)

    def __call__(self, slot: int, bound: int, guesses: Tensor, coupling: MaxCoupling | None) -> None:
        """Behind the books of slot's round: its five ``guesses``, changed in place. ``bound``: no fewer than its text has words now.
        ``coupling``: keeps the laws the guesses were drawn from; None if nobody will ask for them (a greedy request)."""
        work = bind.Work(
            row=self.texts.data_ptr() + 4 * slot * self.most, words=self.words[slot].data_ptr(), known=self.known[slot:].data_ptr(),
            total=self.totals.data_ptr() + 4 * slot, best=self.best.data_ptr(), state=self.state.data_ptr(),
            tokens=_at("guesses", guesses, (bind.GUESSES,), torch.int64), fresh=slot in self.fresh, most=self.most, least=self.least, dead=DEAD,
        )  # fmt: skip
        if coupling is not None:
            work.score = _at("scores", coupling.score[slot], (bind.GUESSES, coupling.pitch), torch.float32)
            work.drawn = _at("draws", coupling.drawn[slot], (bind.GUESSES, 2), torch.int64)
            work.start, work.count, work.pitch = coupling.picks.start, coupling.count, coupling.pitch
        stream = torch.cuda.current_stream(self.device).cuda_stream if self.device.type == "cuda" else None
        if rc := self.library.copies_run(work, min(bound, self.most), stream):
            raise RuntimeError(f"{KNOB}: CUDA error {rc}")
        self.fresh.discard(slot)
        self._watch()

    def _watch(self) -> None:
        """Every so often the counters, without waiting for the card."""
        self.rounds += 1
        if self.rounds % SAY_EVERY and self.rounds not in (64, 128, 256):
            return
        if self._look is None:
            self._look = torch.zeros(4, dtype=torch.int32, pin_memory=self.device.type == "cuda")
        else:
            _, rounds, copied, faults = self._look.tolist()
            if faults:
                raise RuntimeError(f"{KNOB}: in {faults} of {rounds} rounds the card's copy of a text and the text did not fit together")
            logger.info("%s: guesses copied from the chat in %d of %d rounds", KNOB, copied, rounds)
        self._look.copy_(self.state, non_blocking=True)


def build(least: int, texts: Tensor, totals: Tensor, device: torch.device) -> CopiedGuesses:
    copied = CopiedGuesses(least, texts, totals, device, bind.library())
    logger.info(
        "%s=%d active: guesses copied from the chat from %d tokens alike on, %d texts of %d tokens (%.0f MiB) on this card",
        KNOB, least, least, *texts.shape, copied.words.numel() * 4 / 2**20,
    )  # fmt: skip
    return copied
