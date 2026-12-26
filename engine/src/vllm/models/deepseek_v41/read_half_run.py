# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_READ_HALF at work: a step of two or three prompt chunks on both boards (the why and the plan: read_half.py).

First is the first board's side. Each lane is the served layer loop (model._fused_parts) over its own chunk; at a served
layer the attention hands over what the second board needs and the loop stops until the answer is asked for. Second is
the other side: the served attention again, in copies of its own layers that hold the first board's matrices.

No host waits for a card here, but for four words as a read begins. A card waits only for what was launched before it on
the other board: an answer needs the asks before it, an ask needs the answers to earlier asks. So neither can wait for ever,
and not even where all streams of a card share one hardware queue, in which a wait holds back all that is launched after it:
so a board launches the wait for the other's next message behind its own last one. (The second board once waited for the
second ask before it answered the first one, and the first board for that answer before it asked.)
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Generator, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol

import torch
from torch import Tensor, nn

from vllm.distributed import get_tensor_model_parallel_rank
from vllm.logger import init_logger

from . import draft_context, hc_quarter, prompt_cache, read_half, run_ahead
from .attention_ops import WINDOW_RING, insert_window_ring
from .kv_pack import C_ROW, I_ROW
from .model import (
    V41Attention,
    _join_expert_writebacks,
    _OwnRows,
    _PrefillRows,
    _rows_exchange,
    _SharedAttention,
    collapse_hc,
)
from .read_half import CHUNK, HIDDEN, KNOB, LANES, QUERY, WINDOW, Crossed, Step
from .step_rope import STEP_COLS, STEP_ROWS, StepRope

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.v41_bulk import Moved

    from .kv_store import V41PackedKV
    from .model import DeepseekV41Model

logger = init_logger(__name__)

if (C_ROW, I_ROW, WINDOW_RING) != (read_half.ROW_BYTES, read_half.KEY_BYTES, read_half.WINDOW_ROWS):
    raise RuntimeError(f"{KNOB}: the plan's row sizes are not the store's")


class Sends(Protocol):
    """One way to the partner card; BulkSend in a server."""

    def __call__(self, tensors: Sequence[Tensor]) -> Moved: ...


class Takes(Protocol):
    """Its other end; BulkTake in a server."""

    def land(self, sizes: list[int]) -> None: ...

    def start(self, out: Sequence[Tensor]) -> None: ...


class Words(Protocol):
    """A few numbers from host to host."""

    def tell(self, words: list[int]) -> None: ...

    def hear(self, count: int) -> list[int]: ...


@dataclass(frozen=True)
class Wires:
    """What one card has of the two ways between it and its partner."""

    out: Sends
    into: Takes
    words: Words


@dataclass(frozen=True)
class About:
    """What the second board must know of the first before it can serve any layer."""

    forms: dict[int, tuple[object, ...]]  # ``describe`` of every layer it may serve
    orders: tuple[int, ...]  # in which its four cards add, piece by piece

    @classmethod
    def of(cls, model: DeepseekV41Model) -> About:
        layers = read_half.served(len(read_half.GROUPS))
        return cls({layer: describe(model.layers[layer].attn) for layer in layers}, _orders())


def _orders() -> tuple[int, ...]:
    return tuple(_rows_exchange().orders)


class Arena:
    """This card's borrowed pages, cut as the plan lays them out."""

    def __init__(self, store: V41PackedKV, parts: list[tuple[read_half.Part, int]]) -> None:
        self.places, size = read_half.lay(parts)
        self.guest = prompt_cache.lend(store, size)

    def view(self, part: read_half.Part, shape: tuple[int, ...], dtype: torch.dtype = torch.float16) -> Tensor:
        return self.guest.view(self.places[part], shape, dtype)

    def check(self) -> None:
        if prompt_cache.guest() is not self.guest:
            raise RuntimeError(f"{KNOB}: a chat took the borrowed pages in the middle of a read")


class Outbox:
    """Messages wait here for their wire, so that what they were copied from can go."""

    def __init__(self, wire: Sends, places: list[Tensor]) -> None:
        self.wire, self.places = wire, places
        self.moving: list[Moved | None] = [None] * len(places)
        self.next = 0

    def send(self, fields: Sequence[Tensor]) -> None:
        place, before = self.places[self.next], self.moving[self.next]
        if before is not None:
            before.wait()  # the card's stream, not the host
        copies, at = [], 0
        for field in fields:
            size = field.numel() * field.element_size()
            copies.append(place[at : at + size].view(field.dtype).view(field.shape).copy_(field))
            at += -(-size // 256) * 256
        self.moving[self.next] = self.wire(copies)
        self.next = (self.next + 1) % len(self.places)

    def stay(self, fields: Sequence[Tensor]) -> None:
        """Fields that nobody changes or frees until the read is over."""
        self.wire(fields)

    def close(self) -> None:
        for moved in self.moving:
            if moved is not None:
                moved.wait()


def _outbox(wire: Sends, arena: Arena | None, device: torch.device, alone: int) -> Outbox:
    """In the borrowed pages. Where there are none, the chats leave little: ``alone`` places in memory of its own."""
    size = (read_half.ANSWER_BYTES,)
    if arena is None:
        return Outbox(wire, [torch.empty(size, dtype=torch.uint8, device=device) for _ in range(alone)])
    return Outbox(wire, [arena.view(read_half.out(i), size, torch.uint8) for i in range(read_half.OUT_PLACES)])


class Lane:
    """One chunk of a step on one board: what its layers read beside their input."""

    def __init__(self, step: Step, index: int, positions: Tensor, valid: Tensor, rope: StepRope) -> None:
        chunk = step.chunks[index]
        self.step, self.index, self.rope = step, index, rope
        self.rows = _PrefillRows.split(step.lane_rows(index))
        self.positions, self.valid = positions[chunk], valid[chunk]
        self.clock = run_ahead.Lane(self.rows.tokens, step.lane_end(index))
        self.topk: Tensor | None = None

    @property
    def last(self) -> bool:
        return self.index == self.step.lanes[-1]

    @property
    def own(self) -> int:
        """How many of its rows are this card's."""
        return self.rows.part.stop - self.rows.part.start

    @contextmanager
    def turn(self, shared: _SharedAttention) -> Iterator[None]:
        """Around each piece of the lane: its rows are the ones that the layers of ``shared`` see."""
        before = shared.valid, shared.angles, shared.topk
        shared.valid, shared.angles, shared.topk = self.valid, self.rope.angles, self.topk
        _rows_exchange().turn(self.rows.tokens)
        try:
            with self.clock.turn():
                yield
        finally:
            self.topk = shared.topk
            shared.valid, shared.angles, shared.topk = before


def _ropes(arena: Arena | None, model: DeepseekV41Model) -> list[StepRope]:
    """Angles for each lane; without borrowed pages the lanes come one after another and use the step's own."""
    if arena is None:
        assert model.step_rope is not None
        return [model.step_rope] * LANES
    shape = (2, STEP_ROWS, STEP_COLS)
    device = model.window_rope.device
    return [StepRope(device, into=arena.view(read_half.angles(k), shape, torch.float32)) for k in range(LANES)]


def _step_metadata(model: DeepseekV41Model, rows: int) -> tuple[Any, Tensor]:
    """This forward's KV metadata on this stage, and which of its rows are real."""
    anchor = model.layers[model.start_layer].attn
    metadata = anchor.window_cache.metadata()
    if metadata is None:
        raise RuntimeError(f"{KNOB}: a step of a read without KV pages")
    shared = anchor.shared
    shared.metadata, shared.export = metadata, None
    model._v41_has_metadata = True
    return metadata, metadata.slot_mapping[:rows] >= 0


def _pending(model: DeepseekV41Model, metadata: Any, positions: Tensor) -> None:
    """The rows this stage commits, or clips its samples by, when the forward is over."""
    model.pending_length.fill_(positions.numel())
    model.pending_position.copy_(positions[:1])
    model.pending_prefill.copy_(metadata.is_prefilling[:1])


# ---- the matrices ----------------------------------------------------------------------------------


_PLANES: Final = ("codes", "segment_high", "stats")
_PROJECTIONS: Final = ("wq_b", "wo_a", "wo_b")


def _projection(module: nn.Module) -> nn.Module:
    (projection,) = module.gguf_tm_projections
    return projection


def _prepared(linear: nn.Module) -> nn.Module | None:
    """The state that holds the index queries' matrix in the dense library's own form, if a whole chunk is
    multiplied by that one (kernels/linear/sm70_dense.py); else the plain matrix is what counts."""
    state = linear._modules.get("_sm70_dense_state")
    if state is None or not getattr(state, "_sm70_f16_prepared", False):
        return None
    most = state._sm70_f16_max_m
    return state if most is None or CHUNK <= most else None


def matrices(attention: V41Attention) -> list[Tensor]:
    """The matrices of a layer's served half, in the order in which they go over."""
    own = [getattr(_projection(getattr(attention, name)), plane) for name in _PROJECTIONS for plane in _PLANES]
    own.append(attention.attn_sink)
    if hasattr(attention, "indexer"):
        linear = attention.indexer.wq_b
        state = _prepared(linear)
        own.append(linear.weight if state is None else state._sm70_f16_tm_weight)
    return [t.data for t in own]


def describe(attention: V41Attention) -> tuple[object, ...]:
    """What must be the same on both boards for one layer's kernels to run another's matrices."""
    forms: list[object] = []
    for name in _PROJECTIONS:
        p = _projection(getattr(attention, name))
        forms.append((
            name, p.segment_format, p.gguf_tm_k_ld, p.gguf_tm_q_ld, p.logical_output_size,
            tuple(p.kernel.config.partition_weight_shape),
        ))
    if hasattr(attention, "indexer"):
        state = _prepared(attention.indexer.wq_b)
        forms.append(("indexer.wq_b", None if state is None else state._sm70_f16_k_ld))
    shapes = tuple((tuple(t.shape), str(t.dtype)) for t in matrices(attention))
    return (*forms, shapes)


def _twin(module: nn.Module, without: tuple[str, ...] = ()) -> Any:
    """A module of its own around the same parts, so that some can be exchanged."""
    twin = copy.copy(module)
    for registry in ("_parameters", "_buffers", "_modules"):
        twin.__dict__[registry] = {k: v for k, v in module.__dict__[registry].items() if k not in without}
    for name in without:
        twin.__dict__.pop(name, None)
    return twin


_SMALL_STEPS: Final = ("v41_small_m", "v41_small_m_peer", "v41_group_runners", "v41_group_merged")


@dataclass(frozen=True)
class _Asked(_OwnRows):
    """An attention's input as the second board has it: what the first made of it."""

    query: Tensor
    window: Tensor
    weights: Tensor | None

    @property
    def shape(self) -> tuple[int, int]:
        return self.rows.tokens, HIDDEN


class _Weights(nn.Module):
    """In the place of a source's index weights: they came over."""

    def forward(self, x: _Asked) -> Tensor:
        if x.weights is None:
            raise RuntimeError(f"{KNOB}: an index selection without its weights")
        return x.weights


class TwinAttention(V41Attention):
    """The served half of a layer of the first board, on the second. All but the matrices, the layer's
    number and its window is the template's, a layer of the second board."""

    def __init__(self, template: V41Attention, indexer: nn.Module | None, layer: int, ratio: int, shared: _SharedAttention) -> None:
        for name, value in _twin(template).__dict__.items():
            self.__dict__[name] = value
        self.layer, self.ratio, self.shared = layer, ratio, shared
        source = read_half.source(layer)
        self.source = -1 if source is None else source
        self.ring_window, self.anchor_ring, self.export_rows, self.keys6 = True, False, False, None
        for name in _PROJECTIONS:
            linear = _twin(getattr(template, name), _SMALL_STEPS)
            linear.gguf_tm_projections = nn.ModuleList([_twin(_projection(linear))])
            setattr(self, name, linear)
        if indexer is not None:
            own = _twin(indexer, ("wk", "k_norm", "k_cache"))
            linear, state = _twin(indexer.wq_b), _prepared(indexer.wq_b)
            if state is None:
                linear._modules.pop("_sm70_dense_state", None)  # it would do nothing at this size
            else:
                linear._modules["_sm70_dense_state"] = _twin(state)
            own.wq_b, own.weights_proj = linear, _Weights()
            self.indexer = own

    def hold(self, tensors: list[Tensor], ring: Tensor) -> None:
        """This read's borrowed places for the layer's matrices and its window."""
        left = deque(tensors)
        for name in _PROJECTIONS:
            projection = _projection(getattr(self, name))
            for plane in _PLANES:
                projection._parameters[plane] = nn.Parameter(left.popleft(), requires_grad=False)
        self._parameters["attn_sink"] = nn.Parameter(left.popleft(), requires_grad=False)
        if hasattr(self, "indexer"):
            linear = self.indexer.wq_b
            state = _prepared(linear)
            if state is None:
                linear._parameters["weight"] = nn.Parameter(left.popleft(), requires_grad=False)
            else:  # its multiply reads this form alone
                state._buffers["_sm70_f16_tm_weight"] = left.popleft()
        if left:
            raise RuntimeError(f"{KNOB}: layer {self.layer} has {len(left)} matrices too many")
        self._buffers["window_ring"] = ring

    def _window_rows(self, x: Any, positions: Tensor, table: Tensor, *, window_only: bool = False) -> tuple[Tensor, Tensor]:
        if not isinstance(x, _Asked) or window_only:
            raise RuntimeError(f"{KNOB}: layer {self.layer} serves what the first board asks and nothing else")
        return x.query, x.window


class Mirror:
    """The first board's sources as the attention wants a store: rows and keys of one read, in borrowed pages.
    Its tables have the store's shapes; only the prompt's rows are there, and no launch reads another."""

    staging = None
    index_bank = None

    def __init__(self, store: V41PackedKV, arena: Arena, sources: tuple[int, ...]) -> None:
        rows = store.max_len // read_half.RATIO
        self.max_len = store.max_len
        self.sources = {s: read_half.RATIO for s in sources}
        self.hot_rows = {s: rows for s in sources}
        self.rows = {s: rows + 1 for s in sources}
        self.hot = {s: arena.view(read_half.kept_rows(s), (rows, C_ROW), torch.uint8) for s in sources}
        self.index = {s: arena.view(read_half.keys(s), (rows + 1, I_ROW), torch.uint8) for s in sources}


# ---- the first board -------------------------------------------------------------------------------


class Far(ABC):
    """Who has some layers' attention made on the other board."""

    @abstractmethod
    def serves(self, layer: int) -> bool: ...

    @abstractmethod
    def ask(self, attention: V41Attention, x: Tensor | _OwnRows, positions: Tensor, table: Tensor) -> read_half.Promised: ...


@dataclass(frozen=True)
class _Received(read_half.Sum):
    part: slice
    rows: Tensor

    def __getitem__(self, part: slice) -> Tensor:
        if part != self.part:
            raise IndexError(f"{KNOB}: rows {part} of a sum of which this card has {self.part}")
        return self.rows


class Answers:
    """The sums on their way back, in the order of the asks."""

    def __init__(self, wire: Takes, device: torch.device) -> None:
        self.wire, self.device = wire, device
        self.due: deque[int] = deque()  # this card's rows in each
        self.landing = False

    def expect(self, rows: int) -> None:
        self.due.append(rows)
        self._land()

    def _land(self) -> None:
        if self.due and not self.landing:
            self.wire.land([self.due[0] * HIDDEN * read_half.HALF_BYTES])
            self.landing = True

    def take(self) -> Tensor:
        if not self.landing:
            raise RuntimeError(f"{KNOB}: an answer to no question")
        rows = torch.empty(self.due.popleft(), HIDDEN, dtype=torch.float16, device=self.device)
        self.wire.start([rows])
        self.landing = False
        self._land()
        return rows


@dataclass(frozen=True)
class _Answer(read_half.Promised):
    answers: Answers
    part: slice

    def take(self) -> _Received:
        return _Received(self.part, self.answers.take())


@dataclass
class _FirstRead:
    """What the first board keeps from a read's first step to its last."""

    last: Step
    layers: tuple[int, ...]
    arena: Arena | None
    outbox: Outbox
    ropes: list[StepRope]


class FirstLane(Lane, Far):
    def __init__(self, first: First, read: _FirstRead, opens: bool, index: int, positions: Tensor, valid: Tensor) -> None:
        super().__init__(read.last, index, positions, valid, read.ropes[index])
        self.first, self.read, self.opens = first, read, opens
        self.residual: Tensor | None = None
        if read.arena is not None:
            self.residual = read.arena.view(read_half.residual(index), (self.own, hc_quarter.STREAMS, HIDDEN), torch.float32)

    def serves(self, layer: int) -> bool:
        return layer in self.read.layers

    @contextmanager
    def turn(self, shared: _SharedAttention) -> Iterator[None]:
        model = self.first.model
        kept = model.engram_io, model._v41_lanes
        model.engram_io, model._v41_lanes = self.first.readers[self.index], bool(self.read.layers)
        shared.far = self if self.read.layers else None
        shared.between = None if self.last else self.first.count
        hc_quarter.open_elsewhere(self.residual)
        try:
            with super().turn(shared):
                yield
        finally:
            hc_quarter.open_elsewhere(None)
            shared.far = shared.between = None
            model.engram_io, model._v41_lanes = kept

    def run(self, input_ids: Tensor, metadata: Any) -> Generator[None, None, None]:
        """The chunk through the first board's layers. With served layers it also stops before the first one."""
        model = self.first.model
        ids, rows = input_ids[self.step.chunks[self.index]], self.rows.tokens
        self.rope.fill(self.positions, model.window_rope, model.compressed_rope)
        hashes = model.hash_state(ids, self.positions, self.valid)
        model.engram_io.runtime.prefetch(hashes)
        if not self.last:
            model.hash_state.commit(self.first.count)
        edges = model._edge_rows(rows)
        hidden = edges.open(model.embed_tokens(ids))
        pre = torch.zeros(rows, hc_quarter.STREAMS, device=hidden.device, dtype=torch.float32)
        pre[:, 0] = 1
        if self.read.layers:
            yield
        handed = yield from model._fused_parts(hidden, self.positions, pre, metadata, self.valid, [], None)
        hidden, pre = handed["hidden"], handed["pre"]
        self.read.outbox.send([collapse_hc(hidden, pre[edges.part], self.first.top_norm)])

    def ask(self, attention: V41Attention, x: Tensor | _OwnRows, positions: Tensor, table: Tensor) -> read_half.Promised:
        layer, shared, read = attention.layer, attention.shared, self.read
        rows, query, window = attention._window_share(x, positions, table)
        fields = [query, window]
        if layer in read_half.SOURCES:
            store, pairs = shared.store, self.step.pairs(self.index)
            fields.append(attention.indexer.weights_proj(x))
            attention._keep_rows(x, positions, self.valid, table, store)
            fields += [store.index[layer][pairs], store.hot[layer][pairs]]
        read.outbox.send(fields)
        if self.opens:
            self.first.pack(read_half.behind(read_half.Ask(layer, self.index), self.step), read)
        self.first.answers.expect(self.own)
        if self.last:  # what a later step on this board begins from
            insert_window_ring(attention.window_ring, rows.gather(window), positions, self.valid)
        return _Answer(self.first.answers, rows.part)


class First:
    """The first board's side of the switch, one a worker."""

    def __init__(self, model: DeepseekV41Model, wires: Wires, top_norm: Tensor, readers: list[Any]) -> None:
        if len(readers) != LANES:
            raise ValueError(f"{KNOB}: {len(readers)} Engram readers for {LANES} lanes")
        self.model, self.wires, self.top_norm, self.readers = model, wires, top_norm, readers
        self.device = top_norm.device
        self.answers = Answers(wires.into, self.device)
        self.count = torch.full((1,), CHUNK, dtype=torch.int64, device=self.device)  # of every lane that another follows
        self.bound: Step | None = None
        self.read: _FirstRead | None = None

    def bind(self, step: Step | None) -> None:
        """The runner's word before every forward: the step of a read, or that it is something else."""
        self.bound = step
        if step is None:
            self.end()

    def end(self) -> None:
        read, self.read = self.read, None
        if read is not None:
            if self.answers.due:
                raise RuntimeError(f"{KNOB}: a read ended with {len(self.answers.due)} answers on their way")
            read.outbox.close()
            if read.arena is not None:
                prompt_cache.take_back()

    def _open(self, step: Step) -> _FirstRead:
        self.end()
        model, words = self.model, self.wires.words
        store = model._v41_shared.store
        parts = read_half.first_parts()
        words.tell(read_half.Offer(step, read_half.lay(parts)[1] <= prompt_cache.guest_room(store)).words())
        layers = read_half.served(read_half.Reply.read(words.hear(read_half.Reply.WORDS)).groups)
        arena = Arena(store, parts) if layers else None
        outbox = _outbox(self.wires.out, arena, self.device, alone=1)  # one lane's top after the other
        read = _FirstRead(step, layers, arena, outbox, _ropes(arena, model))
        self.pack(read_half.opening(step, layers), read)
        logger.info("%s: a read of %d tokens from %d on, %d layers served", KNOB, step.prompt, step.start, len(layers))
        return read

    def pack(self, luggage: Iterable[read_half.Luggage], read: _FirstRead) -> None:
        """What the second board needs once, from where it lies. ``read.last`` is the read's first step."""
        layers, store = self.model.layers, self.model._v41_shared.store
        for piece in luggage:
            match piece:
                case read_half.Windows():  # this read's lanes write over them
                    read.outbox.send([layers[layer].attn.window_ring for layer in read.layers])
                case read_half.Before(source=source, index=index):
                    read.outbox.stay([(store.index if index else store.hot)[source][: read.last.pairs_before]])
                case read_half.Matrices(layer=layer):
                    read.outbox.stay(matrices(layers[layer].attn))

    def forward(self, input_ids: Tensor, positions: Tensor, intermediate_tensors: object) -> Crossed:
        step, model = self.bound, self.model
        if step is None or intermediate_tensors is not None or not positions.shape == input_ids.shape == (step.rows,):
            raise RuntimeError(f"{KNOB}: {tuple(positions.shape)} positions for {step}")
        opens = self.read is None or not step.follows(self.read.last)
        if opens:
            self.read = self._open(step)
        read = self.read
        assert read is not None
        read.last = step
        if read.arena is not None:
            read.arena.check()
        metadata, valid = _step_metadata(model, step.rows)
        shared = model._v41_shared
        model.borrow_matrices()
        lanes = [FirstLane(self, read, opens, k, positions, valid) for k in step.lanes]
        parts = [lane.run(input_ids, metadata) for lane in lanes]
        exchange = _rows_exchange()
        if read.layers:
            for lane, part in zip(lanes, parts, strict=True):
                with lane.turn(shared):
                    next(part)
            exchange.open(CHUNK)
        going = deque(zip(lanes, parts, strict=True))
        while going:
            lane, part = going.popleft()
            with lane.turn(shared):
                try:
                    next(part)
                except StopIteration:
                    continue
            going.append((lane, part))
        if read.layers:
            exchange.close(len(lanes) * (2 * (model.end_layer - model.start_layer) - len(read.layers)))
        _join_expert_writebacks()
        _pending(model, metadata, lanes[-1].positions)
        return Crossed()


# ---- the second board ------------------------------------------------------------------------------


@dataclass
class _SecondRead:
    last: Step
    layers: tuple[int, ...]
    arena: Arena | None
    outbox: Outbox
    ropes: list[StepRope]
    mirror: Mirror | None


class Second:
    """The second board's side of the switch, one a worker."""

    def __init__(self, model: DeepseekV41Model, wires: Wires, first: About) -> None:
        if first.orders != _orders():
            raise RuntimeError(f"{KNOB}: the two boards add their four parts in different orders")
        self.model, self.wires = model, wires
        self.device = model.window_rope.device
        self.shared = _SharedAttention(replica=True)
        self.shared.prep_stream = None
        plain, indexed = (model.layers[i].attn for i in (read_half.CUT + 1, read_half.CUT + 4))
        ratios = model.config.compress_ratios
        self.twins = {
            layer: TwinAttention(plain, indexed.indexer if layer in read_half.SOURCES else None, layer, ratios[layer], self.shared)
            for layer in read_half.served(len(read_half.GROUPS))
        }
        for layer, twin in self.twins.items():
            if describe(twin) != first.forms[layer]:
                raise RuntimeError(f"{KNOB}: layer {layer}'s matrices are {first.forms[layer]}, this board's kernels take {describe(twin)}")
        self.shapes = {layer: [(tuple(t.shape), t.dtype) for t in matrices(twin)] for layer, twin in self.twins.items()}
        self.matrix_bytes = {layer: [t.numel() * t.element_size() for t in matrices(twin)] for layer, twin in self.twins.items()}
        self.bound: Step | None = None
        self.read: _SecondRead | None = None

    def bind(self, step: Step | None) -> None:
        self.bound = step
        if step is None:
            self.end()

    def end(self) -> None:
        read, self.read = self.read, None
        if read is not None:
            read.outbox.close()
            if read.arena is not None:
                self.shared.store = None
                prompt_cache.take_back()

    def _open(self, step: Step) -> _SecondRead:
        self.end()
        words, store = self.wires.words, self.model._v41_shared.store
        offer = read_half.Offer.read(words.hear(read_half.Offer.WORDS))
        if offer.step != step:
            raise RuntimeError(f"{KNOB}: the first board reads {offer.step}, this one {step}")
        free = prompt_cache.guest_room(store) if offer.room else 0
        groups = read_half.most_groups(free, self.matrix_bytes, step.prompt)
        words.tell(read_half.Reply(groups).words())
        layers = read_half.served(groups)
        arena = mirror = None
        if layers:
            prompt_cache.give_back()  # its matrices are of layers that a read leaves out
            arena = Arena(store, read_half.second_parts(layers, self.matrix_bytes, step.prompt))
            mirror = Mirror(store, arena, read_half.sources(layers))
            self.shared.store = mirror
            for layer in layers:
                places = [arena.view(read_half.matrix(layer, i), shape, dtype) for i, (shape, dtype) in enumerate(self.shapes[layer])]
                self.twins[layer].hold(places, arena.view(read_half.ring(layer), (WINDOW_RING, WINDOW)))
        outbox = _outbox(self.wires.out, arena, self.device, alone=0)  # it answers nothing
        return _SecondRead(step, layers, arena, outbox, _ropes(arena, self.model), mirror)

    def forward(self, input_ids: Tensor, positions: Tensor, intermediate_tensors: object) -> tuple[Tensor, list[Any]]:
        parts = self.parts(positions)
        while True:
            try:
                next(parts)
            except StopIteration as end:
                return end.value

    def parts(self, positions: Tensor) -> Generator[None, None, tuple[Tensor, list[Any]]]:
        """The step, with a stop behind every message."""
        step, model = self.bound, self.model
        if step is None or positions.shape != (step.rows,):
            raise RuntimeError(f"{KNOB}: {tuple(positions.shape)} positions for {step}")
        opens = self.read is None or not step.follows(self.read.last)
        if opens:
            self.read = self._open(step)
        read = self.read
        assert read is not None
        read.last = step
        if read.arena is not None:
            read.arena.check()
        metadata, valid = _step_metadata(model, step.rows)
        self.shared.metadata = metadata
        lanes = [Lane(step, k, positions, valid, read.ropes[k]) for k in step.lanes]
        if read.layers:
            for lane in lanes:
                lane.rope.fill(lane.positions, model.window_rope, model.compressed_rope)
        exchange = _rows_exchange()
        messages = [*read_half.messages(step, read.layers, opens)]
        self._land(messages[0], step, read.layers)
        if read.layers:
            exchange.open(CHUNK)
        for i, message in enumerate(messages):
            into = self._places(message, read, step)
            self.wires.into.start(into)
            match message:
                case read_half.Ask(layer=layer, lane=k):
                    self._answer(self.twins[layer], lanes[k], into, read.outbox)
                case read_half.Top(lane=k):
                    if k == 0 and read.layers:
                        exchange.close(len(lanes) * len(read.layers))
                    self._keep(lanes[k], into[0], fill=not read.layers)
            if i + 1 < len(messages):  # behind the answer, never before it: the module's words on who waits
                self._land(messages[i + 1], step, read.layers)
            del into
            yield
        for layer in range(read_half.CUT + 1, model.end_layer):  # as after every chunk that stops at layer 20
            model.layers[layer].attn.window_ring.zero_()
        _pending(model, metadata, positions)
        return self._nothing(step.rows)

    def _land(self, message: read_half.Message, step: Step, layers: tuple[int, ...]) -> None:
        if isinstance(message, read_half.Matrices):
            self.wires.into.land(self.matrix_bytes[message.layer])
        else:
            self.wires.into.land(read_half.sizes(message, step, layers, get_tensor_model_parallel_rank()))

    def _places(self, message: read_half.Message, read: _SecondRead, step: Step) -> list[Tensor]:
        """Where a message's fields go: a read's copies into their places, a lane's rows into new tensors."""

        def new(rows: int, width: int) -> Tensor:
            return torch.empty(rows, width, dtype=torch.float16, device=self.device)

        mirror, rank = read.mirror, get_tensor_model_parallel_rank()
        match message:
            case read_half.Windows():
                return [self.twins[layer].window_ring for layer in read.layers]
            case read_half.Before(source=source, index=index):
                assert mirror is not None
                return [(mirror.index if index else mirror.hot)[source][: step.pairs_before]]
            case read_half.Matrices(layer=layer):
                return matrices(self.twins[layer])
            case read_half.Ask(layer=layer, lane=k):
                own = read_half.share(step.lane_rows(k), rank)
                into = [new(own, QUERY), new(own, WINDOW)]
                if layer in read_half.SOURCES:
                    assert mirror is not None
                    pairs = step.pairs(k)
                    into += [new(step.lane_rows(k), read_half.INDEX_HEADS), mirror.index[layer][pairs], mirror.hot[layer][pairs]]
                return into
            case read_half.Top(lane=k):
                return [new(read_half.share(step.lane_rows(k), rank), HIDDEN)]

    def _answer(self, twin: TwinAttention, lane: Lane, asked: list[Tensor], outbox: Outbox) -> None:
        rows = lane.rows
        table = self.model.compressed_rope if twin.ratio else self.model.window_rope
        weights = asked[2] if twin.layer in read_half.SOURCES else None
        x = _Asked(rows, asked[0], rows.gather(asked[0]), rows.gather(asked[1]), weights)
        with lane.turn(self.shared):
            y = twin(x, lane.positions, table)
        outbox.send([y[rows.part]])

    def _keep(self, lane: Lane, top: Tensor, fill: bool) -> None:
        """What a chunk that ends so far before the prompt's end does on this board: layer 20's rows and keys."""
        model = self.model
        if fill:
            lane.rope.fill(lane.positions, model.window_rope, model.compressed_rope)
        with lane.turn(model._v41_shared):
            model.layers[read_half.CUT].attn(lane.rows.gather(top), lane.positions, model.compressed_rope, keys_only=True)

    def _nothing(self, rows: int) -> tuple[Tensor, list[Any]]:
        """A step of which nobody reads a row: zeros, as after every chunk that stops at layer 20."""
        kept = draft_context.kept_taps(rows)
        assert kept is not None
        zeros = torch.zeros(kept, HIDDEN, dtype=torch.float16, device=self.device)
        return zeros[:1].expand(rows, HIDDEN), [draft_context.LastRows(zeros, rows) for _ in self.model.aux_hidden_state_layers]

