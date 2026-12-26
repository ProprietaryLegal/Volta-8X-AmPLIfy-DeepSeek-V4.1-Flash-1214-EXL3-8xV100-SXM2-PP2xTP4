# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_DRAFT_CONTEXT_ROWS: which rows of a prompt chunk the drafter computes.

The V4.1 drafter turns every target row into three context latents (main_proj,
then one wkv per layer), but its attention reads only the DRAFT_WINDOW rows
before the anchor (attention_ops._gather_draft). A later request can start at
most ``reach`` rows before the last processed position of a chunk
(kv_cache_manager._V41_RING_REACH), and the store saves whole pages of the
window of an earlier grain. So a chunk that ends at e needs its rows of
[e - keep, e) and no others; an earlier chunk wrote the same interval before
its own end, which covers what a short chunk leaves over.

Every step of the computation works on single rows, so the kept rows are also
divided over the four TP ranks and their latents gathered: the same bytes, a
quarter of the work.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import torch

from vllm import envs

DRAFT_WINDOW = 128  # rows before the anchor the draft attention reads
RANKS = 4
# A row gets the bytes an undivided chunk gives it only in a call of at least 16
# rows: below that torch splits the norms' sums another way, and at 8 rows the
# FP8 multiply changes its kernel. MEASURED on a V100 with the 1214 drafter
# against a 4,092-row call: norms differ at 7 to 15 rows, nothing at 16 to 4,091.
MIN_SHARE_ROWS = 16
# From 73 rows on the last share, the shortest, holds at least 16.
MIN_SPLIT_ROWS = 80


def keep_rows(reach: int, page_window: int, grain: int, block: int) -> int:
    """Rows before a chunk's end that anything can still read, rounded up to 64.

    ``page_window``: the sliding window of the drafter's cache spec. The store
    copies the pages of [floor(P / grain) * grain - grain - page_window + 1, P)
    (v41_store.saved_pages), up to one block earlier at the page's start.
    """
    if min(reach, page_window, grain, block) <= 0 or page_window < DRAFT_WINDOW:
        raise ValueError(
            f"V4.1 draft context: reach {reach}, window {page_window}, "
            f"grain {grain}, block {block}"
        )
    needed = max(reach + page_window, 2 * grain + page_window + block)
    return -(-needed // 64) * 64


@dataclass(frozen=True)
class ContextShare:
    """Rows [first, tokens) of a chunk, ``width`` per rank, ``begin:end`` here."""

    tokens: int
    first: int
    width: int
    begin: int
    end: int

    @classmethod
    def plan(cls, tokens: int, keep: int, rank: int) -> "ContextShare | None":
        """None: the chunk is too short to divide; compute it whole."""
        if not 0 <= rank < RANKS or keep < MIN_SPLIT_ROWS:
            raise ValueError(f"V4.1 draft context: rank {rank}, keep {keep}")
        if tokens < MIN_SPLIT_ROWS:
            return None
        first = max(0, tokens - keep)
        width = -(-(tokens - first) // RANKS)
        begin = first + rank * width
        return cls(tokens, first, width, begin, min(begin + width, tokens))

    @classmethod
    def whole(cls, tokens: int, keep: int) -> "ContextShare":
        """VLLM_V41_PROMPT_KEYS: the kept rows, all of them on every rank."""
        first = max(0, tokens - keep)
        return cls(tokens, first, tokens - first, first, tokens)

    @classmethod
    def window_first(cls, tokens: int, keep: int, rank: int) -> "tuple[ContextShare, ContextShare] | None":
        """VLLM_V41_DRAFT_WINDOW_FIRST: the rows of ``plan`` in two parts, the
        DRAFT_WINDOW rows the first drafts read and the rows before them.
        None: too few rows before the window to divide; compute all at once."""
        early, before = tokens - DRAFT_WINDOW, keep - DRAFT_WINDOW
        if min(early, before) < MIN_SPLIT_ROWS:
            return None
        window, late = cls.plan(tokens, DRAFT_WINDOW, rank), cls.plan(early, before, rank)
        assert window is not None and late is not None
        return window, late

    @property
    def rows(self) -> int:
        return self.tokens - self.first


# --- VLLM_V41_TAP_ROWS ------------------------------------------------------
# The target hands the drafter three taps of a prompt chunk. Of each the drafter
# reads the rows above and no others, but every rank used to hold all rows of all
# three from the layer that makes them until the drafts are made: 120 MiB for a
# chunk of 4,092 rows, and at the last stage's highest moment. With the switch the
# ranks exchange and keep only the last ``keep`` rows.
TAPS: Final = "VLLM_V41_TAP_ROWS"
_kept: int | None = None


def keep_taps(keep: int) -> None:
    """The speculator's word, once it knows its windows, before the first prompt."""
    global _kept
    if envs.VLLM_V41_TAP_ROWS:
        _kept = keep


def kept_taps(tokens: int) -> int | None:
    """How many rows of a divided chunk's taps are kept; None: all of them."""
    return None if _kept is None or _kept >= tokens else _kept


class LastRows:
    """A tap of ``tokens`` rows of which only the last ``len(kept)`` exist."""

    __slots__ = ("first", "kept", "tokens")

    def __init__(self, kept: torch.Tensor, tokens: int) -> None:
        if not 0 < len(kept) < tokens:
            raise ValueError(f"{TAPS}: {len(kept)} rows kept of {tokens}")
        self.kept, self.tokens, self.first = kept, tokens, tokens - len(kept)

    def __len__(self) -> int:
        return self.tokens

    def __getitem__(self, part: slice) -> torch.Tensor:
        if not isinstance(part, slice) or part.step is not None or not self.first <= part.start < part.stop <= self.tokens:
            raise IndexError(f"{TAPS}: rows {part} of a tap that holds [{self.first}, {self.tokens})")
        return self.kept[part.start - self.first : part.stop - self.first]

    def for_a_trial(self) -> torch.Tensor:
        """Every row, zeros where none is kept: for a trial run at start, whose drafts nobody reads."""
        whole = self.kept.new_zeros(self.tokens, self.kept.shape[1])
        whole[self.first :] = self.kept
        return whole


def last_rows(
    local: torch.Tensor, tokens: int, rank: int, keep: int, gather: Callable[[torch.Tensor], torch.Tensor]
) -> LastRows:
    """The last ``keep`` rows of a tap from every rank's quarter ``local``.

    Each rank sends the last ``send`` rows of its quarter. Only the last rank's
    quarter can be short; it is filled up in front, with rows nobody takes."""
    width = -(-tokens // RANKS)
    if len(local) != min(width, tokens - rank * width):
        raise ValueError(f"{TAPS}: {len(local)} rows are not rank {rank}'s of a chunk of {tokens}")
    send = min(width, keep)
    mine = local[-send:]
    if len(mine) < send:
        mine = torch.cat((mine[: send - len(mine)], mine))
    blocks, first = gather(mine), tokens - keep
    taken = []
    for r in range(RANKS):
        begin, end = r * width, min((r + 1) * width, tokens)
        if end > first:
            taken.append(blocks[(r + 1) * send - (end - max(begin, first)) : (r + 1) * send])
    return LastRows(torch.cat(taken), tokens)
