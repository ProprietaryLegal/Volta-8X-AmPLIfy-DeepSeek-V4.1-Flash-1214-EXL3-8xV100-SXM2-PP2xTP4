# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_READ_HALF: in a lone long read the second board makes the attention of the first board's layers.

Two stages on two boards. While a long prompt is read the first board (layers 0 to 19) stands at its
power limit for the whole read and the second waits: of a chunk that ends 3,072 rows or more before the
prompt's end it only keeps layer 20's rows and keys. With the switch such a read goes in steps of two or
three chunks, cut as ever, and of layers 1 to 19 the first board leaves to the second one half: the query and
output multiplies, the index selection, the attention and the sum of its four parts. That half needs no expert
and no residual. What it needs is small, a card's own quarter of the normed queries and of the window.

One chunk alone would gain nothing: it would wait for each answer. So the chunks of a step, its LANES,
go in turn. The first board takes a lane's answer, runs the experts behind it and the next layer up to
its attention, asks, and goes on with the next lane while the second board works:

    first board     E(l-1,0) A(l,0) ask | E(l-1,1) A(l,1) ask | E(l-1,2) A(l,2) ask | E(l,0) ...
    second board                  attention(l,0) | attention(l,1) | attention(l,2) | ...

Exact. Every multiply, norm and sum is the call the first board makes itself, on the same share of the
same rows, and the four cards of either board add in one order. The lanes pass each layer in the order of
their rows, so a lane finds the window, the compressor's half pair, the keys and the rows of the lane
before it, as a chunk finds those of the chunk before.

The first board keeps writing all of its own state (rows, keys, windows, the Engram's history), so any
step may follow and nobody ever reads anything the second board kept. The second board's copies (three
matrices a layer, the rows and keys of the sources, the windows) live in pages of the chat store that no
chat uses, for as long as the read lasts, and so do the first board's residuals. Where those pages are not
free, fewer layers are served, whole index groups from the top; where there is no room at all the lanes run
one after another on the first board, as chunks always did.

Who else may come. Steps are this wide only while one request is open and nobody waits (Scheduler._v41_reads_alone).
A second read or any other chat waits for the steps under way, two at most; beside it the read goes on in single
chunks, and in wide steps again once it is alone. The first forward of anything else, and every request that begins
(DeepseekV41ModelState.add_request), ends the read on both boards before that chat's own pages may grow, and the
borrowed ones go back. The reader loses nothing by it but the opening of its next wide step. A reader that is
cancelled leaves its pages lent until then. A window pool without free blocks for a whole step gives a single chunk.

This file says who sends what when. read_half_run.py does it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from vllm import envs
from vllm.sequence import IntermediateTensors

if TYPE_CHECKING:
    import torch

KNOB: Final = "VLLM_V41_READ_HALF"
ON: Final = envs.VLLM_V41_READ_HALF

CHUNK: Final = 4092
LANES: Final = 3
STEP: Final = LANES * CHUNK  # the most rows of a step
# The last chunk of a step may be a shorter one, the second or the third from so many rows on. With a short
# second one the first board waits longer for the first one's answer than it saves; under 1,024 rows other kernels run.
LEAST: Final = (CHUNK, 2048, 1024)
BOARD: Final = 4
SHARE: Final = CHUNK // BOARD  # rows a card has of a whole chunk
SKIPPED: Final = 3072  # VLLM_V41_PREFILL_SKIP_ROWS: chunks ending so far before the prompt's end stop at layer 20
CUT: Final = 20
RATIO: Final = 2
SOURCES: Final = (2, 8, 14)
# What is served goes by whole index groups: a selection serves every layer up to the next one.
GROUPS: Final = (range(14, 20), range(8, 14), range(2, 8), range(1, 2))

HIDDEN: Final = 5120
QUERY: Final = 1280
WINDOW: Final = 512
WINDOW_ROWS: Final = 256
INDEX_HEADS: Final = 8
ROW_BYTES: Final = 288  # kv_pack.C_ROW, which only a worker can import
KEY_BYTES: Final = 68  # kv_pack.I_ROW
HALF_BYTES: Final = 2
ANSWER_BYTES: Final = SHARE * HIDDEN * HALF_BYTES  # of a whole chunk, the most


def cut(rows: int) -> tuple[slice, ...]:
    """The chunks of a step of so many rows: whole ones, and a shorter one last."""
    return tuple(slice(first, min(first + CHUNK, rows)) for first in range(0, rows, CHUNK))


def joined(start: int, left: int, chunks: Iterable[int]) -> int:
    """How many rows a read at ``start`` with ``left`` rows to go takes in one step, if its next chunks have so many
    rows each: two or three chunks that all end SKIPPED rows or more before the prompt's end; 0 where one goes alone.
    Never a text's first step: the experts are open to its first row (VLLM_V41_NON_BOS_GUARD)."""
    if start <= 0 or start % RATIO:
        return 0
    rows = 0
    for chunk, least in zip(chunks, LEAST, strict=False):
        if not least <= chunk <= CHUNK or rows + chunk > left - SKIPPED:
            break
        rows += chunk
        if chunk < CHUNK:
            break
    return rows if rows > CHUNK else 0


def share(rows: int, rank: int) -> int:
    """The rows of a chunk that a card has: a quarter, the last card's may be the shorter one."""
    width = -(-rows // BOARD)
    return min(width, rows - rank * width)


@dataclass(frozen=True)
class Step:
    """Two or three chunks of one request's prompt."""

    slot: int
    start: int
    prompt: int
    rows: int

    def __post_init__(self) -> None:
        if not self.rows or joined(self.start, self.prompt - self.start, (c.stop - c.start for c in self.chunks)) != self.rows:
            raise ValueError(f"{KNOB}: {self.rows} rows from {self.start} of a prompt of {self.prompt}")

    @property
    def chunks(self) -> tuple[slice, ...]:
        return cut(self.rows)

    @property
    def lanes(self) -> range:
        return range(len(self.chunks))

    @property
    def end(self) -> int:
        return self.start + self.rows

    @property
    def pairs_before(self) -> int:
        return self.start // RATIO

    def lane_rows(self, lane: int) -> int:
        chunk = self.chunks[lane]
        return chunk.stop - chunk.start

    def pairs(self, lane: int) -> slice:
        """The rows of a source's tables that a lane fills. An odd last row waits for the chunk behind it."""
        chunk = self.chunks[lane]
        return slice((self.start + chunk.start) // RATIO, (self.start + chunk.stop) // RATIO)

    def lane_end(self, lane: int) -> int:
        return self.start + self.chunks[lane].stop

    def follows(self, before: Step | None) -> bool:
        """Whether this step goes on where ``before``, the step run last on this stage, stopped."""
        return before is not None and (before.slot, before.prompt, before.end) == (self.slot, self.prompt, self.start)


def most_rows(budget: int) -> int:
    """The most rows one step may have where a chunk has at most ``budget``: what buffers are sized for."""
    return max(budget, STEP) if ON else budget


def is_step(rows: int) -> bool:
    """Whether a forward of so many rows of one request is such a step. A chunk alone never has more than CHUNK
    rows, and a trial run of the whole budget has 4 more."""
    return ON and rows >= CHUNK + LEAST[1]


class Crossed(IntermediateTensors):
    """The hand-off of a step of several chunks: its rows are on the other board when its forward is over."""

    def __init__(self) -> None:
        super().__init__({})


def served(groups: int) -> tuple[int, ...]:
    """The layers whose attention half the second board makes when it has room for so many groups."""
    if not 0 <= groups <= len(GROUPS):
        raise ValueError(f"{KNOB}: {groups} of {len(GROUPS)} index groups")
    return tuple(sorted(layer for group in GROUPS[:groups] for layer in group))


def source(layer: int) -> int | None:
    """The source whose rows and keys a layer attends to."""
    return max((s for s in SOURCES if s <= layer), default=None)


def sources(layers: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted({s for layer in layers if (s := source(layer)) is not None}))


class Sum(ABC):
    """A half's sum over the four cards, of which this card has its own rows and no others."""

    @abstractmethod
    def __getitem__(self, part: slice) -> torch.Tensor: ...


class Promised(ABC):
    """What a served layer's attention returns on the first board. Other lanes run until ``take``."""

    @abstractmethod
    def take(self) -> Sum: ...


# ---- what goes over, in this order on both boards ---------------------------------------------


@dataclass(frozen=True)
class Windows:
    """The last 256 window rows of every served layer, as a read begins."""


@dataclass(frozen=True)
class Before:
    """A source's keys (``index``) or rows as they stand where a read begins."""

    source: int
    index: bool


@dataclass(frozen=True)
class Matrices:
    """A served layer's matrices, in a read's first step."""

    layer: int


@dataclass(frozen=True)
class Ask:
    """A lane's queries and window before a layer's attention; at a source its new rows and keys too.
    The answer to every Ask comes back in the same order."""

    layer: int
    lane: int


@dataclass(frozen=True)
class Top:
    """What a lane leaves the first board with: layer 20's input, a card's own quarter."""

    lane: int


Luggage = Windows | Before | Matrices
Message = Luggage | Ask | Top


def _tables(layer: int, step: Step) -> Iterator[Luggage]:
    if layer in SOURCES and step.pairs_before:
        yield Before(layer, index=True)
        yield Before(layer, index=False)


def opening(step: Step, layers: tuple[int, ...]) -> Iterator[Luggage]:
    """What a read's first step sends before anything else: every window, and what the first served layer needs."""
    if layers:
        yield Windows()
        yield from _tables(layers[0], step)
        yield Matrices(layers[0])


def behind(ask: Ask, step: Step) -> Iterator[Luggage]:
    """What a read's first step sends right behind an ask: the next layer's matrices behind the first lane's, the tables a
    source goes on from behind the last lane's. There the way is free: the first board works on its next ask for longer
    than either takes (81 MB of matrices and, at 131,072 rows, 93 MB of tables for four cards, at 6.2 GB/s)."""
    if ask.layer + 1 < CUT:
        if ask.lane == step.lanes[0]:
            yield Matrices(ask.layer + 1)
        if ask.lane == step.lanes[-1]:
            yield from _tables(ask.layer + 1, step)


def messages(step: Step, layers: tuple[int, ...], opens: bool) -> Iterator[Message]:
    """All that a step sends, in the order in which one board posts it and the other takes it."""
    if layers != tuple(range(CUT - len(layers), CUT)):
        raise ValueError(f"{KNOB}: layers {layers} do not end at the cut")
    if opens:
        yield from opening(step, layers)
    for layer in layers:
        for lane in step.lanes:
            ask = Ask(layer, lane)
            yield ask
            if opens:
                yield from behind(ask, step)
    for lane in step.lanes:
        yield Top(lane)


def sizes(message: Windows | Before | Ask | Top, step: Step, layers: tuple[int, ...], rank: int) -> list[int]:
    """The byte counts of a message's fields between the two cards of a rail, which have one rank on their boards;
    a layer's matrices tell theirs at the start."""
    match message:
        case Windows():
            return [WINDOW_ROWS * WINDOW * HALF_BYTES] * len(layers)
        case Before(index=index):
            return [step.pairs_before * (KEY_BYTES if index else ROW_BYTES)]
        case Ask(layer=layer, lane=lane):
            rows, pairs = step.lane_rows(lane), step.pairs(lane)
            own = [share(rows, rank) * QUERY * HALF_BYTES, share(rows, rank) * WINDOW * HALF_BYTES]
            if layer in SOURCES:
                count = pairs.stop - pairs.start
                own += [rows * INDEX_HEADS * HALF_BYTES, count * KEY_BYTES, count * ROW_BYTES]
            return own
        case Top(lane=lane):
            return [answer_bytes(step.lane_rows(lane), rank)]


def answer_bytes(rows: int, rank: int) -> int:
    """A card's own rows of a half's sum over a chunk of ``rows``."""
    return share(rows, rank) * HIDDEN * HALF_BYTES


# ---- who has room ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Offer:
    """The first board's word as a read begins."""

    step: Step
    room: bool

    WORDS = 5

    def words(self) -> list[int]:
        return [self.step.slot, self.step.start, self.step.prompt, int(self.room), self.step.rows]

    @classmethod
    def read(cls, words: list[int]) -> Offer:
        slot, start, prompt, room, rows = words
        if room not in (0, 1):
            raise RuntimeError(f"{KNOB}: the first board opened a read with {words}")
        return cls(Step(slot, start, prompt, rows), bool(room))


@dataclass(frozen=True)
class Reply:
    """The second board's: how many index groups it takes. None where either board has no room."""

    groups: int

    WORDS = 1

    def words(self) -> list[int]:
        return [self.groups]

    @classmethod
    def read(cls, words: list[int]) -> Reply:
        (groups,) = words
        served(groups)
        return cls(groups)


# ---- where it lies: one stretch of borrowed pages a card -------------------------------------------

PAGE: Final = 2 << 20  # what a card lends at a time
LINE: Final = 4096  # where a part may begin
OUT_PLACES: Final = 3
ANGLES_BYTES: Final = 2 * 4096 * 64 * 4  # step_rope.StepRope
RESIDUAL_BYTES: Final = SHARE * 4 * HIDDEN * 4  # four FP32 streams of a card's own rows

# A kind of part, whose it is (a lane, a place, a layer or a source) and which of several.
Part = tuple[str, int, int]


def residual(lane: int) -> Part:
    return "residual", lane, 0


def angles(lane: int) -> Part:
    return "angles", lane, 0


def out(place: int) -> Part:
    return "out", place, 0


def ring(layer: int) -> Part:
    return "ring", layer, 0


def matrix(layer: int, which: int) -> Part:
    return "matrix", layer, which


def keys(source_: int) -> Part:
    return "keys", source_, 0


def kept_rows(source_: int) -> Part:
    return "rows", source_, 0


def mirrored(prompt: int) -> int:
    """Rows of a source's tables that a prompt's reads can reach."""
    return prompt // RATIO + 1


def first_parts() -> list[tuple[Part, int]]:
    """What the first board borrows: a residual, angles and an outbox place for every lane."""
    return [
        *((residual(lane), RESIDUAL_BYTES) for lane in range(LANES)),
        *((angles(lane), ANGLES_BYTES) for lane in range(LANES)),
        *((out(place), ANSWER_BYTES) for place in range(OUT_PLACES)),
    ]


def second_parts(layers: tuple[int, ...], matrices: dict[int, list[int]], prompt: int) -> list[tuple[Part, int]]:
    """What the second board borrows to serve ``layers``: their matrices and windows, the sources' rows and
    keys for the whole prompt, angles and an outbox."""
    return [
        *((angles(lane), ANGLES_BYTES) for lane in range(LANES)),
        *((out(place), ANSWER_BYTES) for place in range(OUT_PLACES)),
        *((ring(layer), WINDOW_ROWS * WINDOW * HALF_BYTES) for layer in layers),
        *((matrix(layer, i), size) for layer in layers for i, size in enumerate(matrices[layer])),
        *((keys(s), mirrored(prompt) * KEY_BYTES) for s in sources(layers)),
        *((kept_rows(s), mirrored(prompt) * ROW_BYTES) for s in sources(layers)),
    ]


def lay(parts: list[tuple[Part, int]]) -> tuple[dict[Part, int], int]:
    """Where each part begins, and the whole pages all of them take."""
    places: dict[Part, int] = {}
    at = 0
    for part, size in parts:
        if part in places or size <= 0:
            raise ValueError(f"{KNOB}: part {part} of {size} bytes")
        places[part] = at
        at += -(-size // LINE) * LINE
    return places, -(-at // PAGE) * PAGE


def most_groups(free: int, matrices: dict[int, list[int]], prompt: int) -> int:
    """How many index groups the second board can serve with ``free`` bytes of pages that no chat uses."""
    return max(
        groups
        for groups in range(len(GROUPS) + 1)
        if not groups or lay(second_parts(served(groups), matrices, prompt))[1] <= free
    )
