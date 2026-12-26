# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_READ_SLICES=<ms>: a prompt is read in parts, and the chats that write get a round after every part.

Off (0, the default) nothing here is used. A value of 30 cuts a prompt chunk between layers into parts of about
30 ms, a value of 15 also between a layer's attention and its experts. Nobody else busy: no cut, today's steps.

This file is the order of steps and nothing else: no engine types, no clock of its own, no tensors. The
rules below were first tested in a simulation with random orders. The
engine sends one stream of steps; every worker keeps the same ``Lanes`` and works out from the
stream alone what its own board does in each step.

Steps of the stream (``SchedulerOutput.v41_read``; None only with the switch off):

- ``Uncut``: today's step. A round of a writing chat, or a prompt chunk that passes every board in one step. A
  chunk of more than ``SMALL`` rows is sent so only while no lane holds a chunk.
- ``Part``: every board goes on by ``parts`` parts with the chunk at the head of its own lane; ``enter`` is the
  chunk (scheduled in this step) that joins the first board's lane first.
- ``Empty``: nothing to compute. The boards before the last one get a chat's sampled tokens from a ring as long as
  the pipeline, turned by one at every step, so a chat's next round goes out at least ``boards`` steps after the
  step that sampled for it. Empty steps that keep this distance go out right behind the part, before any answer is
  back, and count in no limit: when the answer comes, the round leaves at once.

Rules of the lanes (each has a broken version its test catches):

1. A chunk that ends on board b may begin on b + 1 only in a later Part, so every wait points to an earlier step.
2. While chunks are cut it begins ``lag[b]`` Parts later: the copy between the boards has then landed.
3. One landing place a boundary and lane: board b does not run a chunk's last part while the chunk before it still
   waits, not begun, on board b + 1.
4. A prompt step of at most ``SMALL`` rows is sent Uncut, once no lane holds a chunk of that chat or one that the
   workers save from (a request may start from a save that is still to come).
5. A slot and the blocks of a chat are given away only when no lane holds a chunk of it.
"""

from __future__ import annotations

import enum
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

KNOB = "VLLM_V41_READ_SLICES"
CALM_KNOB = "VLLM_V41_READ_SLICES_CALM"
COMPANY_KNOB = "VLLM_V41_COMPANY_FILE"
SMALL = 8  # rows that take the rounds' way between the boards
WHOLE = 1 << 30  # a Part of this many parts runs every board's chunk to its end
FULL_CHUNK = 4092
LAYERS_WHEN_SKIPPED = 21  # a chunk far from the prompt's end stops behind layer 20, the last KV source


class Fault(RuntimeError):
    """The order of steps is not what this state machine allows."""


# -- the switches ----------------------------------------------------------------
def part_ms(value: str) -> int:
    """The switch: 0 (off), or the length of a part in ms: 15 or 30."""
    if value not in ("0", "15", "30"):
        raise ValueError(f"{KNOB} must be 0 (off), 15 or 30, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class Company:
    """What VLLM_V41_COMPANY_FILE says: which of the two ways to serve several chats may be used now."""

    slices: bool
    groups: bool

    def __str__(self) -> str:
        """The words ``read_company`` reads."""
        return f"slices={int(self.slices)} groups={int(self.groups)}"


def read_company(text: str) -> Company:
    """Exactly the two words ``slices=0|1`` and ``groups=0|1``, in any order; anything else raises."""
    words = {"slices=0": ("slices", False), "slices=1": ("slices", True),
             "groups=0": ("groups", False), "groups=1": ("groups", True)}
    found: dict[str, bool] = {}
    for word in text.split():
        if word not in words or words[word][0] in found:
            raise ValueError(f"{COMPANY_KNOB}: {text!r}: expected slices=0|1 and groups=0|1, once each")
        name, on = words[word]
        found[name] = on
    if len(found) != 2:
        raise ValueError(f"{COMPANY_KNOB}: {text!r}: expected slices=0|1 and groups=0|1, once each")
    return Company(**found)


# -- the layout: one place for every figure ----------------------------------------
@dataclass(frozen=True)
class Layout:
    """One pipeline. ``layer_ms``: a full chunk's time in one layer of each board; ``fixed_ms``: the part of it
    that does not shrink with the rows. ``lag``: per part length, Parts between a chunk's end on board b and its
    start on b + 1. ``own_copy``: per board, whether a chunk's send takes its own copy of the rows it hands on
    (80 MiB) or the board waits until they have left. ``passing``: a short turn may pass a long read (the
    workers have no such lane yet)."""

    layers: tuple[int, ...]
    layer_ms: tuple[float, ...]
    fixed_ms: float
    lag: dict[int, tuple[int, ...]]
    own_copy: tuple[bool, ...]
    passing: bool

    def __post_init__(self) -> None:
        n = len(self.layers)
        if not (len(self.layer_ms) == len(self.own_copy) == n) or any(len(v) != n - 1 for v in self.lag.values()):
            raise ValueError(f"{KNOB}: a layout of {n} boards with figures for another number")
        if set(self.lag) != {15, 30} or any(k < 1 for v in self.lag.values() for k in v):
            raise ValueError(f"{KNOB}: a layout needs a lag of 1 or more for parts of 15 and of 30 ms")

    @property
    def boards(self) -> int:
        return len(self.layers)

    def parts(self, rows: int, ms: int, layers_read: int | None) -> tuple[int, ...]:
        """How many parts a chunk of ``rows`` rows has on each board. ``layers_read``: a chunk that stops early
        runs only the model's first so many layers (None: all of them)."""
        parts = []
        start = 0
        for layers, full in zip(self.layers, self.layer_ms):
            run = layers if layers_read is None else max(0, min(layers, layers_read - start))
            start += layers
            layer = self.fixed_ms + (full - self.fixed_ms) * min(rows, FULL_CHUNK) / FULL_CHUNK
            most = run * (2 if ms == 15 else 1)
            parts.append(max(1, min(most, round(run * layer / ms))))
        return tuple(parts)


# MEASURED on three stages (403 ms for the first board's 14 layers, 213 for the 7 layers of the second that
# a skipped chunk runs), estimated for five (34 to 35 ms, two workers a card).
LAYOUTS: dict[int, Layout] = {
    3: Layout(
        layers=(14, 14, 12), layer_ms=(29.0, 30.0, 34.0), fixed_ms=4.0,
        lag={30: (1, 2), 15: (2, 3)}, own_copy=(True, True, True), passing=False,
    ),
    # P X Y X P: stages 0 and 4 share the cards of P, stages 1 and 3 those of X, which have the least room.
    5: Layout(
        layers=(8, 6, 14, 8, 4), layer_ms=(34.5, 34.5, 34.5, 34.5, 34.5), fixed_ms=4.0,
        lag={30: (2, 1, 1, 2), 15: (5, 1, 1, 5)}, own_copy=(True, False, True, False, True), passing=False,
    ),
}


def start_problems(
    boards: int, partition: str | None, bulk: str, hop6: bool, one_split: bool, stream_wait: bool, v2_runner: bool,
    async_scheduling: bool,
) -> list[str]:
    """Why a server with the switch on may not start (empty: it may)."""
    layout = LAYOUTS.get(boards)
    if layout is None:
        return [f"{boards} pipeline stages (only {sorted(LAYOUTS)} have a layout)"]
    problems = []
    if partition != ",".join(map(str, layout.layers)):
        problems.append(f"VLLM_PP_LAYER_PARTITION={partition} (the layout is {layout.layers})")
    if bulk != "1":  # "check" hands every chunk over by NCCL too, on the rounds' way
        problems.append(f"VLLM_V41_PP_BULK={bulk}, must be 1")
    if not hop6:
        problems.append("VLLM_V41_PP_HOP6 is off")
    if boards == 5 and not one_split:
        problems.append("VLLM_V41_ONE_SPLIT is off (two workers share a card)")
    if boards == 5 and not stream_wait:
        problems.append("VLLM_V41_PP_HOP_STREAM_WAIT is off (two workers share a card)")
    if not v2_runner:
        problems.append("model runner V1")
    if async_scheduling:
        problems.append("async scheduling")
    return problems


# -- the steps -----------------------------------------------------------------------
class Lane(enum.Enum):
    READ = "read"
    TURN = "turn"  # a short prompt that passes the long reads


@dataclass(frozen=True)
class Cut:
    """A prompt chunk that goes through the lanes. ``parts``: how many on each board."""

    number: int  # counts the cut chunks of the stream
    chat: str
    slot: int
    rows: int
    parts: tuple[int, ...]
    lane: Lane
    ends_prompt: bool
    saves: bool  # the workers save the slot behind it (store or mark)

    def __post_init__(self) -> None:
        if self.rows <= SMALL or any(n < 1 for n in self.parts):
            raise Fault(f"{KNOB}: not a chunk to cut: {self}")


@dataclass(frozen=True)
class Uncut:
    pass


@dataclass(frozen=True)
class Empty:
    pass


@dataclass(frozen=True)
class Part:
    enter: Cut | None
    parts: int
    out: int | None  # number of the chunk that leaves the last board in this step: it is sampled here
    answer: int  # the board that answers this step


ReadStep = Uncut | Part | Empty


# -- where every cut chunk is ----------------------------------------------------------
@dataclass(frozen=True)
class Work:
    """Parts [first, end) of ``cut`` on one board."""

    cut: Cut
    first: int
    end: int

    def ends(self, board: int) -> bool:
        return self.end == self.cut.parts[board]


@dataclass
class _Place:
    cut: Cut
    done: int = 0
    ready: int = 0  # the first Part in which it may begin here while chunks are cut (never the one it ended in)


class Lanes:
    """Where every cut chunk is, worked out from the stream alone (the same on every card)."""

    def __init__(self, boards: int, lag: Sequence[int]) -> None:
        if len(lag) != boards - 1:
            raise ValueError(f"{KNOB}: {boards} boards, lags {tuple(lag)}")
        self.boards = boards
        self.lag = tuple(lag)
        self.lane: list[list[_Place]] = [[] for _ in range(boards)]
        self.count = 0

    def _head(self, board: int, whole: bool) -> _Place | None:
        for lane in (Lane.TURN, Lane.READ):
            place = next((p for p in self.lane[board] if p.cut.lane is lane), None)
            if place and (whole or place.done or self.count >= place.ready):
                return place
        return None

    def _blocked(self, board: int, place: _Place) -> bool:
        return board + 1 < self.boards and any(
            q.done == 0 and q.cut.lane is place.cut.lane for q in self.lane[board + 1]
        )

    def under_way(self, lane: Lane) -> int:
        return sum(p.cut.lane is lane for places in self.lane for p in places)

    def waits_to_enter(self, lane: Lane) -> bool:
        return any(p.cut.lane is lane for p in self.lane[0])

    def holds(self, chat: str) -> bool:
        return any(p.cut.chat == chat for places in self.lane for p in places)

    def saves(self) -> bool:
        return any(p.cut.saves for places in self.lane for p in places)

    def empty(self) -> bool:
        return not any(self.lane)

    def advance(self, enter: Cut | None, parts: int) -> tuple[tuple[Work | None, ...], Cut | None]:
        """One Part: what each board runs, and the chunk that leaves the last board."""
        if enter is not None:
            if len(enter.parts) != self.boards:
                raise Fault(f"{KNOB}: a chunk for {len(enter.parts)} boards, there are {self.boards}")
            self.lane[0].append(_Place(enter))
        whole = parts >= WHOLE
        heads = [self._head(b, whole) for b in range(self.boards)]
        stop = [p is not None and self._blocked(b, p) for b, p in enumerate(heads)]
        works: list[Work | None] = []
        moved: list[tuple[int, _Place]] = []
        for board, place in enumerate(heads):
            if place is None:
                works.append(None)
                continue
            end = min(place.cut.parts[board] - stop[board], place.done + parts)
            if end <= place.done:
                works.append(None)
                continue
            works.append(Work(place.cut, place.done, end))
            place.done = end
            if end == place.cut.parts[board]:
                moved.append((board, place))
        out = None
        for board, place in moved:
            self.lane[board].remove(place)
            if board + 1 < self.boards:
                lag = 1 if place.cut.lane is Lane.TURN else self.lag[board]
                self.lane[board + 1].append(_Place(place.cut, 0, self.count + lag))
            else:
                out = place.cut
        self.count += 1
        return tuple(works), out


# -- the engine's side --------------------------------------------------------------------
@dataclass(frozen=True)
class Writer:
    """A chat whose prompt has been answered. ``eligible``: the first step number its next round may have."""

    chat: str
    eligible: int


@dataclass(frozen=True)
class Reading:
    """The running chat whose next prompt chunk is due, and how many rows that chunk has."""

    chat: str
    rows: int


@dataclass(frozen=True)
class Arriving:
    """A waiting request may be admitted; its first chunk's rows are known only then."""


Reader = Reading | Arriving


@dataclass(frozen=True)
class View:
    """What the scheduler sees before a step. ``open``: requests running or waiting. ``now``: seconds."""

    step: int  # the number the next step will have
    writers: tuple[Writer, ...]
    reader: Reader | None
    open: int
    now: float


@dataclass(frozen=True)
class Today:
    """Schedule as without the switch."""


@dataclass(frozen=True)
class Wait:
    """Send nothing: take the oldest step's answer."""


@dataclass(frozen=True)
class SendRound:
    chat: str


@dataclass(frozen=True)
class SendEmpty:
    pass


@dataclass(frozen=True)
class SendPart:
    enter: Reader | None
    parts: int


@dataclass(frozen=True)
class SendSmall:
    """A prompt step of at most SMALL rows, uncut, between the parts of other chunks."""

    chat: str


Choice = Today | Wait | SendRound | SendEmpty | SendPart | SendSmall


@dataclass(frozen=True)
class _Flight:
    step: ReadStep
    chats: tuple[str, ...]  # of an Uncut step
    ends: str | None  # the chat whose prompt this step's answer ends


@dataclass
class ReadSlices:
    """The order of steps. ``choose`` says what the next step is, ``sent`` takes note of it, ``answered`` of the
    oldest step's answer. While a chunk is in a lane, or a chat reads beside one that writes, the order is this
    one: each writer's answer releases its next round, and when every writer had its round, one more part goes
    out. Otherwise it is today's."""

    layout: Layout
    ms: int
    calm_s: float  # a lone reader is cut while other chats were seen beside it within so many seconds
    lanes: Lanes = field(init=False)
    enabled: bool = field(default=True, init=False)  # VLLM_V41_COMPANY_FILE
    draining: bool = field(default=False, init=False)
    flight: deque[_Flight] = field(default_factory=deque, init=False)
    owed: list[str] = field(default_factory=list, init=False)
    known: set[str] = field(default_factory=set, init=False)
    company_at: float | None = field(default=None, init=False)
    numbers: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.ms not in (15, 30) or self.calm_s < 0:
            raise ValueError(f"{KNOB}: parts of {self.ms} ms, {CALM_KNOB} {self.calm_s}")
        self.lanes = Lanes(self.layout.boards, self.layout.lag[self.ms])

    @property
    def boards(self) -> int:
        return self.layout.boards

    @property
    def under_way(self) -> bool:
        return bool(self.flight) or not self.lanes.empty()

    # -- what the scheduler asks ----------------------------------------------
    def answer_owed(self, chat: str) -> bool:
        """A prompt step of the chat has not been answered: it does not write yet."""
        return self.lanes.holds(chat) or any(f.ends == chat for f in self.flight)

    def flying(self, chat: str) -> bool:
        return any(chat in f.chats for f in self.flight)

    def small_may_go(self, chat: str | None) -> bool:
        """Rule 4. ``chat``: None for a request that is being admitted."""
        return not self.lanes.saves() and (chat is None or not self.lanes.holds(chat))

    def _calm(self, now: float) -> bool:
        return self.company_at is not None and now - self.company_at <= self.calm_s and self.calm_s > 0

    def cutting(self, view: View) -> bool:
        if not self.lanes.empty():
            return True
        if not self.enabled or view.reader is None:
            return False
        return bool(view.writers) or (view.open == 1 and self._calm(view.now))

    def choose(self, view: View) -> Choice:
        if view.open > 1:
            self.company_at = view.now
        if self.draining:
            if self.flight:
                return Wait() if self.lanes.empty() or len(self.flight) >= self.boards else SendPart(None, WHOLE)
            if not self.lanes.empty():
                return SendPart(None, WHOLE)
            self.draining = False
            return Today()  # it sets the chat back
        if not self.cutting(view):
            self.owed.clear()
            self.known.clear()
            return Wait() if len(self.flight) >= self.boards else Today()
        writers = {w.chat: w for w in view.writers}
        self.owed = [c for c in self.owed if c in writers]
        self.known &= writers.keys()
        for chat in writers:  # a chat that begins to write, or a cut that begins beside it
            if chat not in self.known:
                self.known.add(chat)
                if not self.flying(chat):
                    self.owed.append(chat)
        if not writers:
            if len(self.flight) >= self.boards:
                return Wait()
            return self._small(view.reader) or self._part(view, 1 if self._calm(view.now) else WHOLE)
        spacing = self.flight and isinstance(self.flight[-1].step, Part | Empty)
        if spacing and view.step < min(w.eligible for w in view.writers):
            return SendEmpty()
        if sum(not isinstance(f.step, Empty) for f in self.flight) >= len(writers) + 2:
            return Wait()
        ready = next((c for c in self.owed if not self.flying(c)), None)
        if ready is not None:
            return SendRound(ready) if view.step >= writers[ready].eligible else SendEmpty()
        if self.owed or sum(isinstance(f.step, Part) for f in self.flight) >= 2:
            return Wait()
        return self._small(view.reader) or self._part(view, 1)

    def _small(self, reader: Reader | None) -> SendSmall | None:
        if isinstance(reader, Reading) and reader.rows <= SMALL and self.small_may_go(reader.chat):
            return SendSmall(reader.chat)
        return None

    def _part(self, view: View, parts: int) -> SendPart:
        reader = view.reader
        if isinstance(reader, Reading) and reader.rows <= SMALL:
            reader = None  # it waits until its other chunks have left the lanes
        if reader is not None and not self._room():
            reader = None
        if reader is None and self.lanes.empty():
            raise Fault(f"{KNOB}: nothing to read in {view}")
        return SendPart(reader, parts)

    def _room(self) -> bool:
        return self.lanes.under_way(Lane.READ) < self.boards and not self.lanes.waits_to_enter(Lane.READ)

    def drain(self) -> None:
        """A chat is to be set back for want of blocks: first every lane is run empty and every answer taken. (An
        answer that came after the chat was admitted again would be taken for the new read's.)"""
        if self.lanes.empty() and not self.flight:
            raise Fault(f"{KNOB}: nothing to drain")
        self.draining = True

    # -- what was sent and what came back ------------------------------------------
    def cut(self, chat: str, slot: int, rows: int, layers_read: int | None, ends_prompt: bool, saves: bool) -> Cut:
        number = self.numbers
        self.numbers += 1
        return Cut(number, chat, slot, rows, self.layout.parts(rows, self.ms, layers_read), Lane.READ, ends_prompt,
                   saves)

    def send_uncut(self, chats: tuple[str, ...], rows: int, ends: str | None) -> Uncut:
        if not chats:
            raise Fault(f"{KNOB}: an uncut step of nobody")
        if rows > SMALL * len(chats) and not self.lanes.empty():
            raise Fault(f"{KNOB}: an uncut chunk of {rows} rows while chunks are in the lanes")
        if any(self.lanes.holds(c) for c in chats):
            raise Fault(f"{KNOB}: a step of {chats} while a chunk of it is in a lane")
        self.owed = [c for c in self.owed if c not in chats]
        step = Uncut()
        self.flight.append(_Flight(step, chats, ends))
        return step

    def send_empty(self) -> Empty:
        step = Empty()
        self.flight.append(_Flight(step, (), None))
        return step

    def send_part(self, enter: Cut | None, parts: int) -> tuple[Part, Cut | None]:
        works, out = self.lanes.advance(enter, parts)
        busy = next((b for b, w in enumerate(works) if w is not None), None)
        # A step that samples nothing is answered by the first board that works in it, when its card has run the
        # part: answered by the last board it would come back at once, and with nobody writing the engine would
        # pile up whole chunks in front of the next question.
        answer = self.boards - 1 if out is not None or busy is None else busy
        step = Part(enter, parts, None if out is None else out.number, answer)
        self.flight.append(_Flight(step, (), out.chat if out is not None and out.ends_prompt else None))
        self.owed += [c for c in self.known if c not in self.owed]
        return step, out

    def answered(self) -> None:
        if not self.flight:
            raise Fault(f"{KNOB}: an answer to no step")
        self.flight.popleft()
