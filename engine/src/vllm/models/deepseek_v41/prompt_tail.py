# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_PROMPT_TAIL: the first board's last layers of a prompt chunk on the second.

Two stages of twenty layers. While a long prompt is read the first board (Y)
computes layers 0-19 of every chunk and the second (P) one attention: Y sets
the pace and P waits. With the switch P holds a second copy of layers 17-19
(or 18-19) and computes them for the chunks that nobody samples from. Y stops
behind the transition into that attention, so P goes on with Y's own numbers:
the residual, the layer's input, its mixes, the selected rows and the packed
rows of KV source 14. Sending the residual alone would mix it again and round
elsewhere.

Everything else runs as before: the last rows of a prompt, short turns and
every decode round use Y's own layers 17-19. These need the windows (the last
256 rows) that P has computed meanwhile, so P answers each chunk with them.

Chunks of one read follow each other. P then already holds the windows and the
packed rows of the chunk before, and Y sends only the 2,046 new rows. Y takes
the windows from the last answer when the run of chunks ends: at the first step
that is not such a chunk, at a change of slot, before anybody reads a ring.

Y decides whether a chunk continues the run and says so in the header. P
refuses a header that does not fit what it holds.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import astuple, dataclass, field
from enum import IntEnum
from typing import Protocol

import torch
import torch.distributed as dist
from torch import Tensor

KNOB = "VLLM_V41_PROMPT_TAIL"
ROWS = 4092
SKIPPED = 3072  # VLLM_V41_PREFILL_SKIP_ROWS: these last rows of a prompt stay local
CONTEXT = 524288
SLOTS = 4
TP = 4
PART = ROWS // TP
STOP = 20  # the second stage's first layer
SOURCE = 14
PACKED_WIDTH = 288
RING = (256, 512)
HIDDEN = 5120
TAG = 1701  # on the pair's CPU group, which the hand-off uses untagged
ANSWERS = 4  # how many answers may be under way before Y waits for the oldest

# out, own part: every rank's part one after the other into out
Gather = Callable[[Tensor, Tensor], None]
# The payload's way by the cards' copy engines (v41_bulk.py), in the order of the
# caller's stream. None: by NCCL, whose kernel slows the sender's next chunk.
Send = Callable[[tuple[Tensor, ...]], "Moving"]
Take = Callable[[tuple[Tensor, ...]], None]


class Moving(Protocol):
    def wait(self) -> object: ...


class ProtocolError(ValueError):
    """The two boards disagree, or a tensor is not what the contract says."""


class Mode(IntEnum):
    """How many layers of the first stage the second one takes."""

    OFF = 0
    TWO = 2
    THREE = 3

    @property
    def first(self) -> int:
        return STOP - int(self)


def setting(env: Mapping[str, str]) -> Mode:
    value = env.get(KNOB, "0")
    if value not in ("0", "2", "3"):
        raise ProtocolError(f"{KNOB} must be 0, 2 or 3, got {value!r}")
    return Mode(int(value))


@dataclass(frozen=True, slots=True)
class Chunk:
    """A full chunk of a prompt whose rows nobody samples from."""

    slot: int
    start: int
    prompt_end: int

    def __post_init__(self) -> None:
        if not 0 <= self.slot < SLOTS:
            raise ProtocolError(f"slot {self.slot}")
        if not 0 <= self.start <= self.start + ROWS <= self.prompt_end - SKIPPED:
            raise ProtocolError(f"rows {self.start} of a prompt of {self.prompt_end}")
        if self.prompt_end > CONTEXT:
            raise ProtocolError(f"prompt of {self.prompt_end} tokens")

    @property
    def live(self) -> int:
        """Rows of the ratio-two source after this chunk: a row is written when
        the second token of its pair has come."""
        return (self.start + ROWS) // 2

    def follows(self, before: Chunk) -> bool:
        return (
            self.slot == before.slot
            and self.prompt_end == before.prompt_end
            and self.start == before.start + ROWS
        )


def choose(
    mode: Mode, slot: int, start: int, rows: int, prompt_end: int, skip: bool
) -> Chunk | None:
    """The chunk whose tail moves, None for a step that runs as before.
    ``skip``: the runner's own decision that the last board skips this step."""
    if mode is Mode.OFF or not skip or rows != ROWS:
        return None
    return Chunk(slot, start, prompt_end)


@dataclass(frozen=True, slots=True)
class Header:
    ordinal: int
    slot: int
    start: int
    prompt_end: int
    first: int
    known: int  # packed rows P holds from the chunk before; 0: a new run
    rail: int

    @property
    def chunk(self) -> Chunk:
        return Chunk(self.slot, self.start, self.prompt_end)

    def tensor(self) -> Tensor:
        return torch.tensor(astuple(self), dtype=torch.int64, device="cpu")

    @classmethod
    def empty(cls) -> Tensor:
        return torch.empty(7, dtype=torch.int64, device="cpu")

    @classmethod
    def parse(cls, record: Tensor) -> Header:
        return cls(*record.tolist())


def _check(
    t: Tensor, size: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> None:
    if t.shape != size or t.dtype != dtype or t.device != device:
        raise ProtocolError(
            f"expected {size} {dtype} on {device}, got {tuple(t.shape)} "
            f"{t.dtype} on {t.device}"
        )
    if not t.is_contiguous():
        raise ProtocolError(f"{size} {dtype} is not contiguous")


def _check_rings(rings: tuple[Tensor, ...], depth: int, device: torch.device) -> None:
    if len(rings) != depth or len({r.data_ptr() for r in rings}) != depth:
        raise ProtocolError(f"expected {depth} windows of their own")
    for ring in rings:
        _check(ring, RING, torch.float16, device)


@dataclass(frozen=True, slots=True)
class Mix:
    """This card's rows of the mixes of the attention P starts with."""

    pre: Tensor
    post: Tensor
    comb: Tensor

    def check(self, device: torch.device) -> None:
        _check(self.pre, (PART, 4), torch.float32, device)
        _check(self.post, (PART, 4), torch.float32, device)
        _check(self.comb, (PART, 4, 4), torch.float32, device)


@dataclass(frozen=True, slots=True)
class Wire:
    """What one card of Y sends to its partner on P."""

    header: Header
    payload: tuple[Tensor, ...]

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.payload)


def stripe(rail: int) -> slice:
    return slice(PART * rail, PART * (rail + 1))


def payload_bytes(mode: Mode) -> tuple[int, ...]:
    """The largest payload, field by field: the first chunk of a run whose packed
    rows are all new."""
    return (
        PART * 4 * HIDDEN * 4, PART * HIDDEN * 2, PART * 16, PART * 16, PART * 64,
        PART * 512 * 4, CONTEXT // 2 * PACKED_WIDTH // TP,
        int(mode) * RING[0] * RING[1] * 2 // TP,
    )


def pack(
    header: Header,
    hidden: Tensor,
    x: Tensor,
    mix: Mix,
    topk: Tensor,
    table: Tensor,
    rings: tuple[Tensor, ...],
) -> Wire:
    """This rail's views. Whoever sends them keeps them until they have left."""
    device = hidden.device
    _check(hidden, (ROWS, 4, HIDDEN), torch.float32, device)
    _check(x, (ROWS, HIDDEN), torch.float16, device)
    mix.check(device)
    _check(topk, (ROWS, 512), torch.int32, device)
    _check(table, (CONTEXT // 2, PACKED_WIDTH), torch.uint8, device)
    _check_rings(rings, STOP - header.first, device)
    part = stripe(header.rail)
    # Bytes, not rows: a number of rows need not divide by four, and behind the
    # live rows the table may have no memory.
    rows = table[header.known : header.chunk.live].view(TP, -1)[header.rail]
    payload = (hidden[part], x[part], mix.pre, mix.post, mix.comb, topk[part], rows)
    if not header.known:
        payload += (torch.stack([r.view(TP, -1)[header.rail] for r in rings]),)
    return Wire(header, payload)


@dataclass(frozen=True, slots=True)
class Pending:
    """Tensors on their way. They live here until their work is done."""

    owners: tuple[Tensor, ...]
    works: tuple[Moving, ...]

    def wait(self) -> None:
        for work in self.works:
            work.wait()


class Link:
    """One pair of cards, the same rail of the two boards."""

    def __init__(
        self,
        pair: dist.ProcessGroup,
        control: dist.ProcessGroup,
        stage: int,
        rail: int,
        gather: Gather,
    ) -> None:
        ranks = dist.get_process_group_ranks(pair)
        if len(ranks) != 2 or ranks != dist.get_process_group_ranks(control):
            raise ProtocolError("the prompt tail needs two stages")
        if stage not in (0, 1) or not 0 <= rail < TP:
            raise ProtocolError(f"stage {stage}, rail {rail}")
        self.pair, self.control = pair, control
        self.rail, self.peer = rail, ranks[1 - stage]
        self.gather = gather

    def _post(
        self,
        call: Callable[..., dist.Work | None],
        tensors: tuple[Tensor, ...],
        group: dist.ProcessGroup,
        tag: int = 0,
    ) -> Pending:
        works = []
        for i, t in enumerate(tensors):
            work = call(t, self.peer, group=group, tag=tag and tag + i)
            if work is None:
                raise ProtocolError("this rank is not one of the pair")
            works.append(work)
        return Pending(tensors, tuple(works))

    # Y to P
    def submit(self, wire: Wire, send: Send | None = None) -> Pending:
        header = self._post(dist.isend, (wire.header.tensor(),), self.control, TAG)
        if send is not None:
            body = Pending(wire.payload, (send(wire.payload),))
        else:
            body = self._post(dist.isend, wire.payload, self.pair)
        return Pending(header.owners + body.owners, header.works + body.works)

    def header(self) -> Header:
        record = Header.empty()
        self._post(dist.irecv, (record,), self.control, TAG).wait()
        return Header.parse(record)

    def take(self, payload: tuple[Tensor, ...]) -> None:
        self._post(dist.irecv, payload, self.pair).wait()

    # P to Y, through host memory: the boards' other traffic keeps its order.
    def answer(self, header: Header, rings: tuple[Tensor, ...]) -> Pending:
        data = torch.stack(rings).cpu()
        return self._post(dist.isend, (header.tensor(), data), self.control, TAG)

    def expect(self, header: Header) -> Answer:
        record = Header.empty()
        data = torch.empty(
            (STOP - header.first, *RING), dtype=torch.float16, device="cpu"
        )
        return Answer(
            header, self._post(dist.irecv, (record, data), self.control, TAG)
        )


@dataclass(frozen=True, slots=True)
class Answer:
    """P's windows after one chunk, on their way to Y."""

    header: Header
    pending: Pending

    def take(self) -> Tensor:
        self.pending.wait()
        record, data = self.pending.owners
        got = Header.parse(record)
        if got != self.header:
            raise ProtocolError(f"answer to {got}, expected {self.header}")
        return data


@dataclass(slots=True)
class Run:
    """Chunks that followed each other. Y's own windows are out of date."""

    last: Chunk
    rings: tuple[Tensor, ...]
    answers: deque[Answer] = field(default_factory=deque)


class Sender:
    """The second board's side: it owns every slot's windows."""

    def __init__(self, mode: Mode, link: Link) -> None:
        if mode is Mode.OFF:
            raise ProtocolError(f"{KNOB}=0 has no sender")
        self.mode, self.link = mode, link
        self.active: Chunk | None = None
        self.run: Run | None = None
        self.chunks = 0

    def bind(
        self, slot: int, start: int, rows: int, prompt_end: int, skip: bool
    ) -> None:
        """Around one forward, before it."""
        if self.active is not None:
            raise ProtocolError("the forward before is still bound")
        chunk = choose(self.mode, slot, start, rows, prompt_end, skip)
        if chunk is None or self.run is None or not chunk.follows(self.run.last):
            self.settle()
        self.active = chunk

    def unbind(self) -> None:
        self.active = None

    def depart(
        self,
        hidden: Tensor,
        x: Tensor,
        mix: Mix,
        topk: Tensor,
        table: Tensor,
        rings: tuple[Tensor, ...],
    ) -> Wire:
        """At layer ``mode.first`` of a chunk: what goes to P."""
        chunk, run = self.active, self.run
        if chunk is None:
            raise ProtocolError("this forward's tail stays here")
        if run is not None and [r.data_ptr() for r in run.rings] != [
            r.data_ptr() for r in rings
        ]:
            raise ProtocolError("another slot's windows in a run of chunks")
        header = Header(
            self.chunks, chunk.slot, chunk.start, chunk.prompt_end,
            self.mode.first, 0 if run is None else run.last.live, self.link.rail,
        )
        wire = pack(header, hidden, x, mix, topk, table, rings)
        if run is None:
            run = self.run = Run(chunk, rings)
        run.last = chunk
        run.answers.append(self.link.expect(header))
        if len(run.answers) > ANSWERS:
            run.answers.popleft().take()
        self.chunks += 1
        return wire

    def settle(self) -> None:
        """Before anybody but P's next chunk uses the windows: take the last
        answer. It waits for P; between two chunks of a run nothing does."""
        run, self.run = self.run, None
        if run is None:
            return
        for answer in run.answers:
            data = answer.take()
        for ring, rows in zip(run.rings, data, strict=True):
            ring.copy_(rows)


class Source:
    """KV source 14 as the attention of a prompt chunk reads it: no indexer, no
    compressor, no staging."""

    def __init__(self, table: Tensor) -> None:
        self.max_len = CONTEXT
        self.sources = {SOURCE: 2}
        self.hot_rows = {SOURCE: CONTEXT // 2}
        self.hot = {SOURCE: table}


@dataclass(frozen=True, slots=True)
class Arrival:
    header: Header
    x: Tensor
    mix: Mix
    topk: Tensor


class Receiver:
    """P's side. ``rings``: the windows of its copies of the layers."""

    def __init__(self, mode: Mode, link: Link, device: torch.device) -> None:
        if mode is Mode.OFF:
            raise ProtocolError(f"{KNOB}=0 has no receiver")
        self.mode, self.link, self.device = mode, link, device
        # 72 MiB, once: a chunk adds its rows.
        self.table = torch.zeros(
            (CONTEXT // 2, PACKED_WIDTH), dtype=torch.uint8, device=device
        )
        self.source = Source(self.table)
        self.active: Chunk | None = None
        self.held: Header | None = None
        self.answer: Pending | None = None
        self.chunks = 0

    def bind(
        self, slot: int, start: int, rows: int, prompt_end: int, skip: bool
    ) -> None:
        if self.active is not None:
            raise ProtocolError("the forward before is still bound")
        self.active = choose(self.mode, slot, start, rows, prompt_end, skip)

    def unbind(self) -> None:
        self.active = None

    def settle(self) -> None:
        """Nothing here is read by anybody else."""

    def _admit(self, header: Header) -> None:
        held = self.held
        if (
            header.ordinal != self.chunks
            or header.first != self.mode.first
            or header.rail != self.link.rail
            or header.chunk != self.active
        ):
            raise ProtocolError(f"{header} for chunk {self.chunks}, {self.active}")
        if header.known and (
            held is None
            or not header.chunk.follows(held.chunk)
            or header.known != held.chunk.live
        ):
            raise ProtocolError(f"{header} continues {held}")

    def _whole(self, part: Tensor) -> Tensor:
        whole = part.new_empty((TP * part.shape[0], *part.shape[1:]))
        self.link.gather(whole, part)
        return whole

    def receive(
        self, hidden: Tensor, rings: tuple[Tensor, ...], take: Take | None = None
    ) -> Arrival:
        """Y's rows into ``hidden`` (this rail's quarter; the others stay as
        they are) and, for a new run, its windows into ``rings``."""
        header = self.link.header()
        self._admit(header)
        device = self.device
        _check(hidden, (ROWS, 4, HIDDEN), torch.float32, device)
        _check_rings(rings, int(self.mode), device)
        new = hidden.new_empty
        live = header.chunk.live
        x = new((PART, HIDDEN), dtype=torch.float16)
        mix = Mix(new((PART, 4)), new((PART, 4)), new((PART, 4, 4)))
        topk = new((PART, 512), dtype=torch.int32)
        rows = new(((live - header.known) * PACKED_WIDTH // TP,), dtype=torch.uint8)
        payload = (
            hidden[stripe(header.rail)], x, mix.pre, mix.post, mix.comb, topk, rows,
        )
        windows = None
        if not header.known:
            windows = new((len(rings), RING[0] * RING[1] // TP), dtype=torch.float16)
            payload += (windows,)
        self.held = None  # until all of it is here
        (take or self.link.take)(payload)
        self.link.gather(self.table[header.known : live].view(-1), rows)
        if windows is not None:
            for ring, quarter in zip(rings, windows, strict=True):
                self.link.gather(ring.view(-1), quarter)
        return Arrival(header, self._whole(x), mix, self._whole(topk))

    def reply(self, header: Header, rings: tuple[Tensor, ...]) -> None:
        """The chunk is computed: its windows go back."""
        _check_rings(rings, int(self.mode), self.device)
        if self.answer is not None:
            self.answer.wait()
        self.answer = self.link.answer(header, rings)
        self.held = header
        self.chunks += 1
