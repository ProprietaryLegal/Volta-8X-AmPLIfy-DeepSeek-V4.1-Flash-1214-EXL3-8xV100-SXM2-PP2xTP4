# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_FOUR_ALIKE=<folder>: the four cards of a stage say every round what they hold, and it must be the same.

Once one card of a last stage kept another last token than its three partners. The first stage's Engram reader
refused the round and its cards stopped with an error. This finds such a round before the chat's next one starts:

last stage      the kept tokens and their count, what the round started from, the rows before the output head, and the gathered copy
                of the scores where a round has one. Compared before the output leaves the worker, so the scheduler cannot have
                sent the chat's next round.
earlier stages  the result as it lies in host memory and as the card took it (PPHandler). Compared one step later.
Engram reader   goes on with the first card's rows and says that the four asked for different ones.

What differs is written to <folder>/four-alike-*.json: which card, what, which round, which slot. Never a token, a score or a text.
A difference that can reach the first stage also writes <folder>/HALT. The engine then ends every request with an error, takes no new
one and stays up without work, so that it can be stopped as always. Diagnosis only: it is not free, no timing with it.
"""

from __future__ import annotations

import json
import mmap
import os
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)
CARDS: Final = 4
ROOM: Final = 1000  # words a card can say in one round
WAIT_SECONDS: Final = 60
RECORDS: Final = 40  # files a process writes; more of the same teaches nothing
HALTS: Final = frozenset({"token", "count", "started from", "handed on", "taken"})


def folder() -> Path | None:
    name = envs.VLLM_V41_FOUR_ALIKE
    if not name:
        return None
    path = Path(name)
    if not path.is_absolute() or not path.is_dir():
        raise ValueError(f"VLLM_V41_FOUR_ALIKE: {name} is not the full path of a folder")
    return path


# -- what is compared -----------------------------------------------------------------


@dataclass(frozen=True)
class Part:
    """A stretch of what a card says: `rows` rows of `width` words of one kind."""

    kind: str
    rows: int
    width: int


@dataclass(frozen=True)
class Odd:
    """One place where the four cards are not alike. `groups`: cards with the same number hold the same; card 0 is always 0."""

    kind: str
    row: int
    place: int
    groups: tuple[int, ...]

    @property
    def cards(self) -> tuple[int, ...]:
        """The cards outside the largest group (outside card 0's when two are equally large)."""
        most = max(set(self.groups), key=lambda g: (self.groups.count(g), -g))
        return tuple(c for c, g in enumerate(self.groups) if g != most)


def unlike(said: np.ndarray, parts: Sequence[Part]) -> list[Odd]:
    """said: [4 cards, words]."""
    if said.shape != (CARDS, sum(p.rows * p.width for p in parts)):
        raise RuntimeError(f"VLLM_V41_FOUR_ALIKE: {said.shape} words for {parts}")
    odds, at = [], 0
    for part in parts:
        for row in range(part.rows):
            for place in range(part.width):
                words = said[:, at].tolist()
                at += 1
                if words.count(words[0]) != CARDS:
                    first = list(dict.fromkeys(words))
                    odds.append(Odd(part.kind, row, place, tuple(first.index(w) for w in words)))
    return odds


_weights: dict[torch.device, torch.Tensor] = {}


def row_sums(rows: torch.Tensor, parts: int = 1) -> torch.Tensor:
    """[n, width] of any 2, 4 or 8 byte kind -> int64 [n, parts]. Another bit anywhere in one 32-bit word gives another sum, always."""
    words = rows.contiguous().view(torch.int32).view(rows.shape[0], parts, -1)
    width = words.shape[-1]
    if words.device not in _weights or _weights[words.device].numel() < width:
        draw = np.random.default_rng(1223).integers(0, 2**62, max(width, 32768), dtype=np.int64)  # a longer draw begins with the shorter one
        _weights[words.device] = torch.from_numpy(draw * 2 + 1).to(words.device)  # odd: no difference of one word is lost
    return (words.to(torch.int64) * _weights[words.device][:width]).sum(-1)


# -- where the four meet --------------------------------------------------------------


class Board:
    """Host memory of the four workers of a stage. Each writes its words under the round's number and reads the others'."""

    TURNS: Final = 4  # a card can be one round ahead of another, never two

    def __init__(self, memory: np.ndarray, card: int) -> None:
        self.rows, self.card = memory.reshape(self.TURNS, CARDS, ROOM + 2), card

    @staticmethod
    def shared(card: int, tell: Callable[[Any], Any]) -> "Board":
        """`tell`: the first card's object to all four (get_tp_group().broadcast_object)."""
        size = Board.TURNS * CARDS * (ROOM + 2) * 8
        mine = None
        if card == 0:
            fd = os.memfd_create("v41-four-alike")
            os.ftruncate(fd, size)
            mine = (os.getpid(), fd)
        pid, fd = tell(mine)
        memory = mmap.mmap(os.open(f"/proc/{pid}/fd/{fd}", os.O_RDWR), size)
        return Board(np.frombuffer(memory, dtype=np.int64), card)

    def meet(self, number: int, mine: np.ndarray) -> np.ndarray:
        if number < 1 or mine.ndim != 1 or mine.size > ROOM:
            raise RuntimeError(f"VLLM_V41_FOUR_ALIKE: round {number}, {mine.shape} words")
        turn = self.rows[number % self.TURNS]
        turn[self.card, 1], turn[self.card, 2 : 2 + mine.size] = mine.size, mine
        turn[self.card, 0] = number  # last: whoever sees it sees the words (x86 keeps the order of writes)
        until = time.monotonic() + WAIT_SECONDS
        while (turn[:, 0] != number).any():
            if time.monotonic() > until:
                raise RuntimeError(f"VLLM_V41_FOUR_ALIKE: not every card came to round {number}: {turn[:, 0].tolist()}")
            time.sleep(0)
        if (turn[:, 1] != mine.size).any():
            raise RuntimeError(f"VLLM_V41_FOUR_ALIKE: round {number}: the cards are in different steps, {turn[:, 1].tolist()} words")
        return turn[:, 2 : 2 + mine.size].copy()


# -- the record -----------------------------------------------------------------------


def shape_of(odd: np.ndarray, right: np.ndarray, before: np.ndarray | None) -> dict[str, int]:
    """How a row of 16-bit words is wrong, without saying what it holds. Lines are 128 bytes, sectors 32."""
    at = np.flatnonzero(odd != right)
    if not at.size:
        return {"words": 0}
    return {
        "words": int(at.size), "of": int(odd.size), "first": int(at[0]), "last": int(at[-1]),
        "lines": int(np.unique(at // 64).size), "sectors": int(np.unique(at // 16).size),
        "zero": int((odd[at] == 0).sum()),
        "as_the_round_before": -1 if before is None or before.shape != odd.shape else int((odd[at] == before[at]).sum()),
    }


class Record:
    """Files of one process in the folder of the launch."""

    def __init__(self, path: Path, who: str) -> None:
        self.path, self.who, self.count = path, who, 0

    def write(self, number: int, slots: Sequence[int], odds: Sequence[Odd], more: dict[str, Any]) -> None:
        self.count += 1
        halts = any(o.kind in HALTS for o in odds)
        kinds = sorted({o.kind for o in odds})
        cards = sorted({c for o in odds for c in o.cards})
        if self.count <= RECORDS or halts:
            body = {
                "when": time.strftime("%FT%TZ", time.gmtime()), "who": self.who, "round": number, "slots": list(slots), "halts": halts,
                "kinds": kinds, "cards": cards, "odds": [asdict(o) | {"cards": o.cards} for o in odds[:200]], **more,
            }
            name = f"four-alike-{self.who}-{number}.json"
            (self.path / name).write_text(json.dumps(body, indent=1))
            logger.error("VLLM_V41_FOUR_ALIKE: %s round %d slots %s: %s not alike, card(s) %s; %s", self.who, number, list(slots), " and ".join(kinds), cards, name)
        if halts:
            halt(self.path, f"{self.who} round {number}: {' and '.join(kinds)}")


def halt(path: Path, why: str) -> None:
    fd = os.open(path / "HALT", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a") as file:
        file.write(why + "\n")


def asked_for_different_rows(path: Path, reader: str, lines: list[str]) -> None:
    """The first stage's Engram reader has gone on with card 0's rows. The lines say how the four requests differed, in tokens, not which."""
    name = f"four-alike-reader-{reader}.json"
    (path / name).write_text(json.dumps({"when": time.strftime("%FT%TZ", time.gmtime()), "reader": reader, "asked": lines}, indent=1))
    logger.error("VLLM_V41_FOUR_ALIKE: the Engram reader of the %s was asked for different rows by the four cards; all got card 0's; %s", reader, name)
    halt(path, f"the Engram reader of the {reader}: different rows")


class HaltWatch:
    """The engine's side."""

    def __init__(self, path: Path) -> None:
        self.file, self.stopped = path / "HALT", False
        if self.file.exists():
            raise RuntimeError(f"VLLM_V41_FOUR_ALIKE: {self.file} is from an earlier launch")

    def called(self) -> bool:
        """True once, when the first difference that stops the server is there."""
        if self.stopped or not self.file.exists():
            return False
        self.stopped = True
        logger.error("VLLM_V41_FOUR_ALIKE: %s. Every request ends here, no new one is taken; the server waits to be stopped.", self.file.read_text().strip())
        return True


# -- the last stage -------------------------------------------------------------------


@dataclass
class _Round:
    parts: list[Part]
    slots: list[int]
    rows: torch.Tensor
    scores: torch.Tensor | None
    inputs: list[str]
    settings: list[str]


class LastStage:
    """One worker of the last stage. `chosen` launches, `settle` waits; between them the runner goes on as always."""

    def __init__(self, board: Board, record: Record, gather: Callable[[Any], list[Any] | None], copy: Callable[[torch.Tensor], Callable[[], np.ndarray]]) -> None:
        self.board, self.record, self.gather, self.copy = board, record, gather, copy
        self.number = self.gathered = self.unlike = 0
        self._scores: torch.Tensor | None = None
        self._before: deque[_Round] = deque(maxlen=2)  # the last two rounds with scores, for the shape of an old copy
        self._now: _Round | None = None
        self._words: Callable[[], np.ndarray] | None = None

    def scores(self, gathered: torch.Tensor) -> None:
        """This card's copy of the whole vocabulary's scores, before anything writes into it."""
        self._scores = gathered.clone()

    def chosen(
        self, slots: Sequence[int], rows: torch.Tensor, tokens: torch.Tensor, kept: torch.Tensor, dropped: torch.Tensor,
        inputs: dict[str, torch.Tensor], settings: dict[str, torch.Tensor],
    ) -> None:
        """tokens [n, width], kept and dropped [n]; inputs: what the round started from; settings: what its choice depends on besides."""
        scores, self._scores = self._scores, None
        n = len(slots)
        column = torch.arange(tokens.shape[1], device=tokens.device)
        only_kept = torch.where(column < kept.view(n, 1), tokens, -1)  # what lies behind them is nobody's
        said = [only_kept.view(-1), kept, dropped, *(row_sums(v.view(1, -1)).view(-1) for v in (*inputs.values(), *settings.values())), row_sums(rows).view(-1)]
        parts = [Part("token", n, tokens.shape[1]), Part("count", 2, n), Part("started from", 1, len(inputs)), Part("settings", 1, len(settings)), Part("hidden rows", rows.shape[0], 1)]
        if scores is not None:
            said.append(row_sums(scores, CARDS).view(-1))
            parts.append(Part("scores", scores.shape[0], CARDS))
        self._now = _Round(parts, list(slots), rows.clone(), scores, list(inputs), list(settings))
        self._words = self.copy(torch.cat([s.to(torch.int64) for s in said]))

    def settle(self) -> None:
        now, words, self._now, self._words = self._now, self._words, None, None
        if now is None or words is None:
            raise RuntimeError("VLLM_V41_FOUR_ALIKE: a round without a choice")
        self.number += 1
        self.gathered += now.scores is not None
        said = self.board.meet(self.number, words())
        if self.number == 1 or self.number % 20000 == 0:
            logger.info("VLLM_V41_FOUR_ALIKE: %s has compared %d rounds, %d with gathered scores", self.record.who, self.number, self.gathered)
        if (said != said[0]).any():
            odds, n = unlike(said, now.parts), len(now.slots)
            first = now.parts[0].rows * now.parts[0].width
            if not said[:, first : first + n].any():  # a prompt goes on: what the last stage leaves out of such a step is nobody's
                odds = [o for o in odds if o.kind in HALTS]
            self.unlike += bool(odds)
            if odds and (self.unlike <= RECORDS or any(o.kind in HALTS for o in odds)):
                self._write(now, odds)
        if now.scores is not None:
            self._before.append(now)

    def _write(self, now: _Round, odds: list[Odd]) -> None:
        """All four come here together: they have seen the same words."""
        old = self._before[-1] if self._before else None
        mine = {
            "rows": halves(now.rows), "scores": None if now.scores is None else halves(now.scores),
            "rows before": None if old is None else halves(old.rows), "scores before": None if old is None or old.scores is None else halves(old.scores),
        }
        held = self.gather(mine)
        if held is None:
            return
        shapes: list[dict[str, Any]] = []
        for o in odds:
            what, right = {"hidden rows": "rows", "scores": "scores"}.get(o.kind), next(c for c in range(CARDS) if c not in o.cards)
            if what is None or len(shapes) >= 64:
                continue
            width = held[0][what].shape[1] // (CARDS if what == "scores" else 1)
            cut = slice(o.place * width, (o.place + 1) * width)
            for card in o.cards:
                before = held[card][f"{what} before"]
                shape = shape_of(held[card][what][o.row, cut], held[right][what][o.row, cut], None if before is None or before.shape != held[card][what].shape else before[o.row, cut])
                shapes.append({"kind": o.kind, "card": card, "row": o.row, **({"sent by card": o.place} if what == "scores" else {}), **shape})
        self.record.write(self.number, now.slots, odds, {
            "scores gathered": now.scores is not None, "started from": now.inputs, "settings": now.settings, "shapes": shapes, "rounds compared": self.number, "rounds with scores": self.gathered,
        })


def halves(rows: torch.Tensor) -> np.ndarray:
    """The rows as 16-bit words."""
    return rows.contiguous().view(torch.int16).cpu().numpy()


# The place in the sampler that has the gathered scores does not know the runner.
_last_stage: LastStage | None = None


def last_stage() -> LastStage | None:
    return _last_stage


def see_scores(gathered: torch.Tensor) -> torch.Tensor:
    if _last_stage is not None:
        _last_stage.scores(gathered)
    return gathered


# -- the earlier stages ---------------------------------------------------------------


class EarlierStage:
    """One worker of an earlier stage: the round's result as its partner on the last stage left it in host memory, and as this card took it."""

    WORDS: Final = 24  # v41lk23_hop.cu, struct Back: six tokens, five guesses, how many kept, how many not

    def __init__(self, board: Board, record: Record, copy: Callable[[torch.Tensor], Callable[[], np.ndarray]]) -> None:
        self.board, self.record, self.copy, self.number = board, record, copy, 0
        self._last: tuple[int, int, np.ndarray, Callable[[], np.ndarray]] | None = None

    def took(self, turn: int, slot: int, left: np.ndarray, packet: torch.Tensor, counts: torch.Tensor) -> None:
        """After the launch that takes a result. `left` is a view of the partner's slot in host memory; it stays as it is for seven more turns."""
        self.settle()
        words = torch.cat([packet.view(-1).view(torch.int32), counts.view(-1)]).to(torch.int64)
        self._last = turn, slot, left, self.copy(words)

    def settle(self) -> None:
        if self._last is None:
            return
        (turn, slot, left, words), self._last = self._last, None
        taken = words()  # first: when the card has it, the partner has written it
        self.number += 1
        handed = left[: self.WORDS].astype(np.int64)
        wrong_here = (taken != handed).astype(np.int64)
        handed[2 * min(max(int(handed[22]), 0), 6) : 12] = -1  # what lies behind the kept tokens is nobody's
        mine = np.concatenate([handed, wrong_here])
        said = self.board.meet(self.number, mine)
        if self.number == 1 or self.number % 20000 == 0:
            logger.info("VLLM_V41_FOUR_ALIKE: %s has compared %d results", self.record.who, self.number)
        if (said[:, : self.WORDS] == said[0, : self.WORDS]).all() and not said[:, self.WORDS :].any():
            return
        if self.board.card:
            return
        odds = unlike(said[:, : self.WORDS], [Part("handed on", 1, self.WORDS)])
        wrong = said[:, self.WORDS :]
        odds += [Odd("taken", 0, int(p), tuple(int(x) for x in wrong[:, p])) for p in np.flatnonzero(wrong.any(0))]
        self.record.write(self.number, [slot], odds, {
            "turn": turn, "places": "0-11 kept tokens, 12-21 guesses, 22 how many kept, 23 how many not",
            "taken wrong": "1 where a card took another word than its partner had left", "taken": wrong.tolist(),
        })


# -- set up in a worker ---------------------------------------------------------------


def _copier(main: torch.cuda.Stream, side: torch.cuda.Stream) -> Callable[[torch.Tensor], Callable[[], np.ndarray]]:
    """Words of the card to the host, on the side stream. The words are read before the next call."""
    host = torch.empty(ROOM, dtype=torch.int64, pin_memory=True)
    event = torch.cuda.Event()

    def copy(words: torch.Tensor) -> Callable[[], np.ndarray]:
        torch.cuda.set_stream(side)
        try:
            side.wait_stream(main)
            host[: words.numel()].copy_(words, non_blocking=True)
            event.record(side)
        finally:
            torch.cuda.set_stream(main)

        def read() -> np.ndarray:
            event.synchronize()
            return host[: words.numel()].numpy().copy()  # holds `words` until here

        return read

    return copy


def for_worker(main: torch.cuda.Stream, side: torch.cuda.Stream, *, waits_for_output: bool) -> LastStage | EarlierStage | None:
    """What this worker compares; None with the switch off."""
    path = folder()
    if path is None:
        return None
    from vllm.distributed.parallel_state import get_pp_group, get_tp_group

    pp, tp = get_pp_group(), get_tp_group()
    if tp.world_size != CARDS or pp.world_size < 2:
        raise ValueError("VLLM_V41_FOUR_ALIKE is for stages of four cards")
    if not waits_for_output:
        raise ValueError("VLLM_V41_FOUR_ALIKE needs --no-async-scheduling: else a chat's next round is out before this one was compared")
    card = tp.rank_in_group
    board = Board.shared(card, lambda mine: tp.broadcast_object(mine, src=0))
    record = Record(path, f"stage{pp.rank_in_group}")
    copy = _copier(main, side)
    logger.info("VLLM_V41_FOUR_ALIKE active: stage %d, card %d, records in %s", pp.rank_in_group, card, path)
    if not pp.is_last_rank:
        return EarlierStage(board, record, copy)

    def gather(mine: Any) -> list[Any] | None:
        box = [None] * CARDS if card == 0 else None
        torch.distributed.gather_object(mine, box, dst=tp.ranks[0], group=tp.cpu_group)
        return box

    global _last_stage
    _last_stage = LastStage(board, record, gather, copy)
    return _last_stage
