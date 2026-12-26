# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_SHADOW=1: the first board runs the next round on words copied from the chat while the second still checks this one.

A round is six rows: a token and five guesses. One chat alone keeps one board busy at a time: Y waits while P does its
half, P waits while Y does the next. Where the text goes on as it already stands somewhere in the chat (a name, a quote,
a file that is read back), the six tokens behind this round's guesses can be copied from there, and Y runs the next round
on them at once: the shadow. This round then either keeps all its six tokens and the last of them is the first copied one,
a HIT: the shadow is the next round. Its first token is the chat's own, its other five are guesses like the drafter's, and
it checks them itself by the model's own choice. P goes straight on with it. Or it does not, a MISS: the shadow is dropped
and the next round is run as always. A copied word never reaches the text without having been checked.

Both boards look for the copy themselves, in the same text by the same rule, so no word about it passes between them. The
scheduler says where a look is allowed (``Offer``, on the round), when the first board may start (``Go``, on the empty
step behind it) and whether the next step's round is under way already (``begun``). The last board says how the round ended
(``Answer``, with its tokens).

This file has no card in it: the search, the words that pass, the scheduler's ``Book`` and a worker's ``Side``. What runs on
the cards is ``vllm/v1/worker/gpu/v41_shadow.py``.
"""

from __future__ import annotations

import enum
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams

KNOB = "VLLM_V41_SHADOW"
ROUND = 6  # a token and five guesses
LEAST, REACH = 5, 64  # so many tokens alike before a place is copied; so far back the longest match is looked for
_ROOM = 8192  # tokens a chat's buffer grows by at least

Tokens = NDArray[np.int32]


def tokens(words: Sequence[int]) -> Tokens:
    return np.asarray(words, dtype=np.int32)


def require(config: VllmConfig) -> None:
    """Scheduler and workers, once: refuses a server on which a round cannot be run ahead. VLLM_V41_MULTI_SEQ and
    VLLM_V41_SNAPSHOT_HIT have their own list (one request a step, five guesses, Model Runner V2, no connector)."""
    from vllm import envs
    from vllm.v1.core.sched.v41_multi_seq import multi_seq_decision, snapshot_hit_requested

    boards = config.parallel_config.pipeline_parallel_size
    wrong = {
        "VLLM_V41_MULTI_SEQ=1": not multi_seq_decision(config)[0],
        "VLLM_V41_SNAPSHOT_HIT=1 (a shadow's rows lie where a chat's oldest window rows lay)": not snapshot_hit_requested(),
        f"two boards, not {boards}": boards != 2,
        f"blocks for {ROUND} rows ahead, not {config.num_lookahead_tokens}": config.num_lookahead_tokens < ROUND,
        "VLLM_V41_PP_HOP6=1": not envs.VLLM_V41_PP_HOP6,
        "VLLM_V41_PP_LEAN_HANDOFF=1": os.environ.get("VLLM_V41_PP_LEAN_HANDOFF") != "1",
        "VLLM_V41_INPUTS_AHEAD": envs.VLLM_V41_INPUTS_AHEAD == "0",
        "VLLM_V41_ACCEPT_SHARD=1 (it checks guesses the drafter did not draw)": not envs.VLLM_V41_ACCEPT_SHARD,
        "VLLM_V41_READ_SLICES=0": envs.VLLM_V41_READ_SLICES != "0",
        "no VLLM_V41_ROUND_CLOCK (its marks follow the ordinary round)": bool(envs.VLLM_V41_ROUND_CLOCK),
        "VLLM_DSPARK_CUT_MODE off": os.environ.get("VLLM_DSPARK_CUT_MODE", "off") != "off",
    }
    if missing := [what for what, is_wrong in wrong.items() if is_wrong]:
        raise ValueError(f"{KNOB}=1 needs {'; '.join(missing)}")


def plain(params: SamplingParams | None) -> bool:
    """Whether a token's choice looks at its own row alone. Rules that count or ban words, and grammars, keep the rounds
    they have: their masks are made for the drafter's guesses."""
    return params is not None and not (
        params.structured_outputs is not None
        or params.presence_penalty != 0.0
        or params.frequency_penalty != 0.0
        or params.repetition_penalty != 1.0
        or params.repetition_detection is not None
        or params.thinking_token_budget is not None
        or params.min_tokens
        or params.logit_bias
        or params.allowed_token_ids
        or params.bad_words
    )


class Answer(enum.IntEnum):
    """How an offered round ended, as the last board found it."""

    NONE = 0  # the chat has no such place: no shadow
    MISS = 1
    HIT = 2


@dataclass(frozen=True)
class Offer:
    """On a round: a copy may be looked for behind it. ``tokens``: the chat's own up to and with the round's first,
    from position ``begins`` on; what is before them the workers have."""

    request: str
    at: int  # the round's first position
    begins: int
    tokens: Tokens = field(repr=False)


@dataclass(frozen=True)
class Go:
    """On the empty step behind an offered round: if a copy was found, the first board runs it now."""

    request: str
    at: int  # the offered round's first position


def goes_on(words: Tokens, last: int) -> tuple[int, int] | None:
    """Where the end of ``words[:last]`` stood before: the place behind the longest earlier match, the latest of equals, and
    how many tokens are alike (looked for up to REACH). None: fewer than LEAST."""
    if last < LEAST + 1:
        return None
    ends, alike = np.flatnonzero(words[: last - 1] == words[last - 1]) + 1, 1
    while alike < REACH and ends.size > 1:
        longer = ends[ends > alike]
        longer = longer[words[longer - 1 - alike] == words[last - 1 - alike]]
        if not longer.size:
            break
        ends, alike = longer, alike + 1
    if not ends.size:
        return None
    end = int(ends[-1])
    if ends.size == 1:  # one place is left: its length at once
        back = min(end, REACH)
        same = words[end - back : end] == words[last - back : last]
        alike = back if same.all() else int(same[::-1].argmin())
    return (end, alike) if alike >= LEAST else None


@dataclass(frozen=True)
class Copy:
    """The six tokens a round may be run ahead on. ``alike``: so many before them are the same in both places."""

    words: Tokens = field(repr=False)
    alike: int


class Text:
    """A request's tokens on a worker, as far as the scheduler has told them."""

    def __init__(self, tokens: Sequence[int] | Tokens) -> None:
        told = np.asarray(tokens, dtype=np.int32)
        self.known = len(told)
        self._words = np.empty(self.known + _ROOM, np.int32)
        self._words[: self.known] = told

    def extend(self, begins: int, tokens: Tokens) -> None:
        if begins != self.known:
            raise RuntimeError(f"{KNOB}: tokens from {begins} on, the text here ends at {self.known}")
        end = begins + len(tokens)
        if end + ROUND > len(self._words):
            grown = np.empty(end + max(_ROOM, end // 8), np.int32)
            grown[:begins] = self._words[:begins]
            self._words = grown
        self._words[begins:end] = tokens
        self.known = end

    def copy(self, guesses: Tokens, dead: int) -> Copy | None:
        """What follows the text and these five guesses where they stood before. ``dead`` is no word: a round with such a
        guess is never kept whole."""
        if len(guesses) != ROUND - 1:
            raise ValueError(f"{KNOB}: {len(guesses)} guesses")
        if (guesses == dead).any():
            return None
        last = self.known + ROUND - 1
        self._words[self.known : last] = guesses
        place = goes_on(self._words, last)
        if place is None:
            return None
        end, alike = place
        # A copy may run on into the words it has itself just given: they stand behind the last one.
        found = self._words[end + np.arange(ROUND) % (last - end)]
        return None if (found == dead).any() else Copy(found, alike)


def judged(copy: Copy | None, kept: int, last: int) -> Answer:
    """``kept``: the tokens the round gives, ``last``: the last of them."""
    if copy is None:
        return Answer.NONE
    return Answer.HIT if kept == ROUND and last == int(copy.words[0]) else Answer.MISS


@dataclass(frozen=True)
class Standing:
    """A round a worker has run ahead: its request, its first position and the six tokens it was run on."""

    request: str
    at: int
    words: Tokens = field(repr=False)


class Side:
    """A worker's side. The workers of both boards hold one and ask it the same questions in the same steps, so each knows
    what the other does. ``dead``: the id that is no word (vllm/models/deepseek_v41/live_rows.py)."""

    def __init__(self, dead: int) -> None:
        self._dead = dead
        self._texts: dict[str, Text | Sequence[int]] = {}  # as it came, until its request has an offer
        self._offer: Offer | None = None  # of the last step with rows
        self._own: Tokens | None = None  # that round's guesses, if it had been run ahead itself
        self._looked = False
        self._copy: Copy | None = None
        self.stands: Standing | None = None

    def started(self, request: str, words: Sequence[int]) -> None:
        self._texts[request] = words

    def gone(self, request: str) -> None:
        self._texts.pop(request, None)

    def taken(self, begun: bool) -> Standing | None:
        """A step with rows starts: the round that stood until now, whether it is this step's (``begun``) or not."""
        stood, self.stands = self.stands, None
        if begun and stood is None:
            raise RuntimeError(f"{KNOB}: the step's round was to be run ahead, and none stands here")
        return stood

    def runs(self, offer: Offer | None, was: Standing | None) -> None:
        """The step's rows are launched. ``was``: they had been, as this round."""
        self._offer, self._own, self._looked, self._copy = offer, None if was is None else was.words[1:], False, None
        if offer is None:
            return
        text = self._texts[offer.request]
        if not isinstance(text, Text):
            text = self._texts[offer.request] = Text(text)
        text.extend(offer.begins, offer.tokens)

    @property
    def offer(self) -> Offer | None:
        return self._offer

    def copy(self, drafted: Callable[[], Tokens]) -> Copy | None:
        """What may be run behind the offered round; looked for once. ``drafted``: the drafter's five guesses in it."""
        if self._offer is None:
            raise RuntimeError(f"{KNOB}: no round was offered")
        if not self._looked:
            text = self._texts[self._offer.request]
            assert isinstance(text, Text)
            self._copy = text.copy(drafted() if self._own is None else self._own, self._dead)
            self._looked = True
        return self._copy

    def ahead(self, go: Go, drafted: Callable[[], Tokens]) -> Standing | None:
        """The empty step says go: the round to run ahead, if there is a copy."""
        offer = self._offer
        if offer is None or (offer.request, offer.at) != (go.request, go.at) or self.stands is not None:
            raise RuntimeError(f"{KNOB}: {go} behind {offer}, {self.stands} stands")
        copy = self.copy(drafted)
        return None if copy is None else Standing(offer.request, offer.at + ROUND, copy.words)


@dataclass(frozen=True)
class Rows:
    """A step that runs rows, as the scheduler is about to send it."""

    request: str
    slot: int
    at: int  # its first position
    count: int
    result: bool  # it ends the prompt or is a round: the last board sends tokens and guesses back
    twice: bool  # VLLM_V41_TWICE: a round that is run through some layers twice


@dataclass
class _Round:
    """An offered round until the next step with rows."""

    offer: Offer
    slot: int
    alive: bool = True  # the request goes on
    stood: bool = False  # Go was said
    answer: Answer | None = None

    @property
    def base(self) -> int:
        """Where the shadow begins."""
        return self.offer.at + ROUND


class Book:
    """The scheduler's side. Only a chat alone on the server has shadows, so at most one round is open.

    ``touch(slot, upto)``: a shadow has written the slot's rings up to a position, whether or not it is used."""

    def __init__(self, touch: Callable[[int, int], None]) -> None:
        self._touch = touch
        self._told: dict[str, int] = {}  # by request: how much of its text the workers have
        self._last: str | None = None  # whose result was sent back last
        self._open: _Round | None = None

    def admitted(self, request: str, tokens: int) -> None:
        """A request starts, or starts again: the workers get the whole text it has so far."""
        self._told[request] = tokens

    def gone(self, request: str) -> None:
        """Finished, aborted or preempted."""
        self._told.pop(request, None)
        if self._open is not None and self._open.offer.request == request:
            self._open.alive = False

    def step(self, rows: Rows, words: Callable[[int, int], Tokens] | None) -> tuple[bool, Offer | None]:
        """A step with rows is sent: whether it is the round that stands already, and the offer that goes with it.
        ``words(begins, end)``: the request's tokens; None: no copy may be looked for behind this step."""
        was, self._open = self._open, None
        if was is not None and was.stood and was.answer is None:
            raise RuntimeError(f"{KNOB}: rows are scheduled before the round at {was.offer.at} has answered")
        begun = (
            was is not None and was.alive and was.stood and was.answer is Answer.HIT and not rows.twice
            and (rows.request, rows.at, rows.count) == (was.offer.request, was.base, ROUND)
        )
        offer = None
        told = self._told.get(rows.request)
        if words is not None and rows.count == ROUND and not rows.twice and self._last == rows.request and told is not None:
            offer = Offer(rows.request, rows.at, told, words(told, rows.at + 1))
            self._told[rows.request] = rows.at + 1
            self._open = _Round(offer, rows.slot)
        if rows.result:
            self._last = rows.request
        return begun, offer

    def go(self) -> Go | None:
        """A step without rows is sent."""
        now = self._open
        if now is None or not now.alive or now.stood or now.answer in (Answer.NONE, Answer.MISS):
            return None
        now.stood = True
        self._ran(now)
        return Go(now.offer.request, now.offer.at)

    def answered(self, offer: Offer, answer: Answer | None) -> None:
        """The offered round's result is in the engine."""
        if answer is None:
            raise RuntimeError(f"{KNOB}: the last board did not say how the round at {offer.at} ended")
        now = self._open
        if now is None or now.offer is not offer:
            return  # another chat's step came in between: no shadow stood
        now.answer = answer
        self._ran(now)

    def _ran(self, now: _Round) -> None:
        if now.stood and now.answer in (Answer.MISS, Answer.HIT):
            self._touch(now.slot, now.base + ROUND)
