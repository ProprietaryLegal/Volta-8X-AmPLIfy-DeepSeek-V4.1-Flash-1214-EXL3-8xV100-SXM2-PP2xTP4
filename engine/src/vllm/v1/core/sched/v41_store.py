# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_STORE: a conversation store in host RAM and on disk.

The pure part: types, arithmetic and the scheduler's index. No torch and no
I/O here; the disk layer is ``v41_store_files.py`` and the worker side is
``vllm/models/deepseek_v41/store_io.py``. Imported only with the switch on
(``v41_multi_seq.store_config``): with it off no store code runs.
"""

from __future__ import annotations

import enum
import hashlib
import os
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NewType

from vllm.v1.core.sched.v41_multi_seq import RING_ROWS, RingTrack

EntryId = NewType("EntryId", str)  # 32 hex characters, made by the scheduler
ChunkId = NewType("ChunkId", str)  # 32 hex characters, made by the scheduler
Position = NewType("Position", int)  # a token position
ByteCount = NewType("ByteCount", int)

# kv_pack.py C_ROW and I_ROW (a test checks they are equal): one packed
# compressed row and one index-key row.
C_ROW = 288
I_ROW = 68
# attention_ops.WINDOW_RING rows of 512 FP16 values (model.py window_ring).
RING_WIDTH = 512
RING_BYTES = RING_ROWS * RING_WIDTH * 2
# cache.py V41LatentCache: one FP16 512-wide vector per row of a page.
LATENT_ROW_BYTES = 512 * 2
# Positions per lineage chunk: a multiple of the grain and of both ratios.
CHUNK = 16_384


# --- configuration ------------------------------------------------------------
def store_flag(name: str) -> bool:
    value = os.environ.get(name, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


@dataclass(frozen=True)
class StoreConfig:
    """A store on one folder of records: a record set's folder
    (``StoreRoot.in_set``), or in a scheduler-only test
    a bare folder. ``pinned/`` and ``conversations/`` are directly under it."""

    directory: Path
    budgets: "Budgets"
    dump: Path | None  # VLLM_V41_STORE_DUMP (test only)


@dataclass(frozen=True)
class StoreRoot:
    """The switches, parsed once (``v41_multi_seq.store_config``); there is
    none with the store off. ``directory`` is VLLM_V41_STORE_DIR, the ROOT:
    no record is directly under it. A boot's records
    are in its record set, a folder under the root that the engine core opens
    (``v41_store_files.open_record_set``)."""

    directory: Path
    budgets: "Budgets"
    dump: Path | None  # VLLM_V41_STORE_DUMP (test only)

    def in_set(self, directory: Path) -> StoreConfig:
        if directory.parent != self.directory:
            raise ValueError(f"V4.1 store: {directory} is not a folder of the root {self.directory}")
        return StoreConfig(directory=directory, budgets=self.budgets, dump=self.dump)


class Pool(enum.Enum):
    """The two kinds of entry keep separate budgets and folders."""

    PINNED = "pinned"  # documents and preambles, by a key; never evicted
    CONVERSATION = "conversation"  # ended turns; least recently used leave first

    @property
    def folder(self) -> str:
        return "pinned" if self is Pool.PINNED else "conversations"


@dataclass(frozen=True)
class Budgets:
    """Four byte budgets, no defaults. RAM: worker RAM
    summed over all worker processes; disk: bytes owned by the pool."""

    pinned_ram: ByteCount
    conversation_ram: ByteCount
    pinned_disk: ByteCount
    conversation_disk: ByteCount

    def __post_init__(self) -> None:
        for name in ("pinned_ram", "conversation_ram", "pinned_disk", "conversation_disk"):
            if getattr(self, name) <= 0:
                raise ValueError(f"V4.1 store budget {name} = {getattr(self, name)}")

    def ram(self, pool: Pool) -> int:
        return self.pinned_ram if pool is Pool.PINNED else self.conversation_ram

    def disk(self, pool: Pool) -> int:
        return self.pinned_disk if pool is Pool.PINNED else self.conversation_disk


PinKey = NewType("PinKey", str)
PIN_KEY_MAX = 64


def parse_pin_key(value: object) -> PinKey:
    """An opaque key of the client's choice: letters, digits and dash,
    1 to 64 characters. Anything else raises."""
    import re

    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9-]{1,64}", value):
        raise ValueError(
            "v41_store_pin must be 1 to 64 letters, digits or dashes, got "
            f"{type(value).__name__} of length {len(value) if isinstance(value, str) else '-'}"
        )
    return PinKey(value)


@dataclass(frozen=True)
class Pinned:
    key: PinKey


@dataclass(frozen=True)
class Conversation:
    pass


@dataclass(frozen=True)
class Mark:
    """VLLM_V41_STORE_MARKS: the slot as it stood at a chunk edge inside a
    cold read. A later prompt with the same first tokens starts exactly there
    and reads on in the cold read's own chunks. In the conversation pool."""


EntryKind = Pinned | Conversation | Mark


def kind_name(kind: EntryKind) -> str:
    if isinstance(kind, Pinned):
        return "pinned"
    return "mark" if isinstance(kind, Mark) else "conversation"


def pool_of(kind: EntryKind) -> Pool:
    return Pool.PINNED if isinstance(kind, Pinned) else Pool.CONVERSATION


class PerCard(enum.Enum):
    """The per-card pieces (index rows, rings,
    pages) are kept per rank, or once per stage if the ranks hold the same bytes."""

    PER_RANK = "per_rank"
    PER_STAGE = "per_stage"


@dataclass(frozen=True)
class Stage:
    start: int  # [start, end) target layers
    end: int
    sources: tuple[tuple[int, int], ...]  # (KV source layer, ratio) in the stage
    ring_layers: tuple[int, ...]  # layers whose window ring is saved
    page_layers: tuple[str, ...]  # paged window caches whose pages are saved
    # The drafter's page layers (the last stage; a subset of page_layers). The drafter writes
    # their rows of a forward after that forward, in the runner's sample_tokens, so a save
    # copies them only then (StoreWorker.after_draft).
    draft_layers: tuple[str, ...]

    def __post_init__(self) -> None:
        if not set(self.draft_layers) <= set(self.page_layers):
            raise ValueError(
                f"V4.1 store geometry: drafter layers {self.draft_layers} not among the "
                f"page layers {self.page_layers}"
            )


@dataclass(frozen=True)
class Geometry:
    """The same in every process: from the model config and the KV cache
    config (build_geometry)."""

    stages: tuple[Stage, ...]
    tp: int
    block_size: int
    grain: int
    window: int  # the paged window caches' sliding window (134)
    per_card: PerCard
    chunk: int = CHUNK

    def __post_init__(self) -> None:
        if self.tp < 1 or self.block_size < 1:
            raise ValueError(f"V4.1 store geometry: tp {self.tp}, block {self.block_size}")
        if self.grain % self.block_size or self.grain % 2:
            raise ValueError(
                f"V4.1 store geometry: grain {self.grain} must be an even multiple "
                f"of the block size {self.block_size}"
            )
        if self.chunk % self.grain or self.chunk % 2:
            raise ValueError(f"V4.1 store geometry: chunk {self.chunk} vs grain {self.grain}")
        if not self.stages or self.stages[0].start != 0:
            raise ValueError("V4.1 store geometry: stages must start at layer 0")
        for a, b in zip(self.stages, self.stages[1:]):
            if a.end != b.start:
                raise ValueError("V4.1 store geometry: stages must be contiguous")
        for stage in self.stages:
            if any(r not in (1, 2) for _, r in stage.sources):
                raise ValueError(f"V4.1 store geometry: source ratios {stage.sources}")


def build_geometry(
    *,
    compress_ratios: Sequence[int],
    kv_sources: Sequence[int],
    num_layers: int,
    stage_starts: Sequence[int],
    tp: int,
    block_size: int,
    grain: int,
    window: int,
    target_prefix: str,
    draft_window_layers: Sequence[str],
    per_card: PerCard,
) -> Geometry:
    """The geometry of stages that each hold exactly the KV sources among
    their own layers (one stage; two stages split at a KV source: the KV20
    rule). A layout with a mirrored source is built by build_stage_geometry
    from the engine's stage plan."""
    starts = tuple(stage_starts)
    if starts[:1] != (0,) or list(starts) != sorted(set(starts)):
        raise ValueError(f"V4.1 store geometry: stage starts {starts}")
    for start in starts[1:]:
        if start not in kv_sources:
            raise ValueError(
                f"V4.1 store geometry: a stage starts at layer {start}, not a KV source"
            )
    bounds = zip(starts, (*starts[1:], num_layers))
    return build_stage_geometry(
        compress_ratios=compress_ratios,
        kv_sources=kv_sources,
        num_layers=num_layers,
        stage_starts=starts,
        stage_sources=tuple(
            tuple(s for s in kv_sources if start <= s < end) for start, end in bounds
        ),
        tp=tp,
        block_size=block_size,
        grain=grain,
        window=window,
        target_prefix=target_prefix,
        draft_window_layers=draft_window_layers,
        per_card=per_card,
    )


def build_stage_geometry(
    *,
    compress_ratios: Sequence[int],
    kv_sources: Sequence[int],
    num_layers: int,
    stage_starts: Sequence[int],
    stage_sources: Sequence[Sequence[int]],
    tp: int,
    block_size: int,
    grain: int,
    window: int,
    target_prefix: str,
    draft_window_layers: Sequence[str],
    per_card: PerCard,
) -> Geometry:
    """The pieces each stage holds.

    ``stage_sources`` names, per stage, the KV sources its packed store
    holds rows for: the sources among its own layers and, on a stage that
    starts above a source it reads, that source's mirror (three stages:
    source 20 on the stage of layers 28-39). It comes from the engine's
    stage plan (contract.StagePlan.store_sources). Checked here: a stage
    holds every KV source among its own layers and the source each of its
    compressed layers reads (the nearest at or below the layer), and
    nothing above its last layer.

    The first layer of each stage keeps a paged window cache, every later
    target layer a ring, and a first layer with a nonzero ratio (layer 20 on
    the second of two stages; 14 and 28 with three stages) an anchor ring as
    well. Pages are saved for a first layer with ratio 0 (layer 0) and, on
    the last stage, for the drafter's layers; an anchor's pages are never
    read and not saved."""
    if grain % block_size:
        raise ValueError(f"V4.1 store geometry: grain {grain} vs block size {block_size}")
    ratios = tuple(compress_ratios)
    sources = tuple(kv_sources)
    starts = tuple(stage_starts)
    if starts[:1] != (0,) or list(starts) != sorted(set(starts)):
        raise ValueError(f"V4.1 store geometry: stage starts {starts}")
    if len(stage_sources) != len(starts):
        raise ValueError(
            f"V4.1 store geometry: stage sources {tuple(map(tuple, stage_sources))} for "
            f"stage starts {starts}: one entry per stage"
        )
    bounds = list(zip(starts, (*starts[1:], num_layers)))
    stages = []
    for index, (start, end) in enumerate(bounds):
        held = tuple(sorted(set(stage_sources[index])))
        where = f"V4.1 store geometry: stage {index} (layers {start}-{end - 1})"
        bad = tuple(s for s in held if s not in sources or s >= end)
        if bad:
            raise ValueError(f"{where} cannot hold {bad}: not a KV source at or below it")
        for own in sources:
            if start <= own < end and own not in held:
                raise ValueError(f"{where} does not hold its own KV source {own}")
        for layer in range(start, end):
            if ratios[layer]:
                read = max(s for s in sources if s <= layer)
                if read not in held:
                    raise ValueError(
                        f"{where} does not hold KV source {read}, which its layer {layer} reads"
                    )
        pages = []
        if ratios[start] == 0:
            pages.append(f"{target_prefix}.layers.{start}.attn.window_cache")
        drafts = tuple(draft_window_layers) if index == len(bounds) - 1 else ()
        pages.extend(drafts)
        stages.append(
            Stage(
                start=start,
                end=end,
                sources=tuple((s, ratios[s]) for s in held),
                ring_layers=tuple(
                    layer
                    for layer in range(start, end)
                    if layer > start or (layer > 0 and ratios[layer] != 0)
                ),
                page_layers=tuple(pages),
                draft_layers=drafts,
            )
        )
    return Geometry(
        stages=tuple(stages),
        tp=tp,
        block_size=block_size,
        grain=grain,
        window=window,
        per_card=per_card,
    )


# --- pieces -------------------------------------------------------------------
@dataclass(frozen=True)
class HostPiece:
    """Packed host rows of one source (the stage's shared arena; rank 0)."""

    stage: int
    source: int

    @property
    def rank(self) -> int:
        return 0


@dataclass(frozen=True)
class IndexPiece:
    """Index-key rows of one source on one card."""

    stage: int
    rank: int
    source: int


@dataclass(frozen=True)
class RingPiece:
    """One layer's window ring as it stood at the prompt end (head only)."""

    stage: int
    rank: int
    layer: int


@dataclass(frozen=True)
class PagePiece:
    """One paged window cache's saved pages (head only)."""

    stage: int
    rank: int
    layer: str


Piece = HostPiece | IndexPiece | RingPiece | PagePiece


def writer_ranks(geometry: Geometry) -> tuple[int, ...]:
    """The ranks that write (and whose copies are read for) per-card pieces."""
    if geometry.per_card is PerCard.PER_STAGE:
        return (0,)
    return tuple(range(geometry.tp))


def span_pieces(geometry: Geometry, stage: int, *, head: bool) -> tuple[Piece, ...]:
    """Every piece of one stage for a chunk (rows only) or a head (rows,
    rings and pages), in a fixed order."""
    s = geometry.stages[stage]
    ranks = writer_ranks(geometry)
    pieces: list[Piece] = [HostPiece(stage, src) for src, _ in s.sources]
    pieces += [IndexPiece(stage, r, src) for r in ranks for src, _ in s.sources]
    if head:
        pieces += [RingPiece(stage, r, layer) for r in ranks for layer in s.ring_layers]
        pieces += [PagePiece(stage, r, name) for r in ranks for name in s.page_layers]
    return tuple(pieces)


def source_ratio(geometry: Geometry, stage: int, source: int) -> int:
    for s, ratio in geometry.stages[stage].sources:
        if s == source:
            return ratio
    raise ValueError(f"V4.1 store: source {source} is not on stage {stage}")


def row_range(start: int, end: int, ratio: int) -> range:
    """The compressed rows of positions [start, end): row c covers positions
    [c * ratio, (c + 1) * ratio) and exists once all of them are computed."""
    if start % ratio:
        raise ValueError(f"V4.1 store: span start {start} not a multiple of {ratio}")
    return range(start // ratio, end // ratio)


@dataclass(frozen=True)
class ChunkSpan:
    """A full lineage chunk: rows only."""

    start: int
    end: int


@dataclass(frozen=True)
class HeadSpan:
    """An entry's head: rows of [start, P), the rings and the saved pages.
    ``forward_start``: the first position of the forward that ended the
    prompt (vLLM freed the window blocks before it when it scheduled that
    forward, so they are not saved)."""

    start: int
    end: int  # P
    forward_start: int

    def __post_init__(self) -> None:
        if not 0 <= self.forward_start < self.end or self.start > self.end:
            raise ValueError(
                f"V4.1 store: head [{self.start}, {self.end}) with a forward from "
                f"{self.forward_start}"
            )


Span = ChunkSpan | HeadSpan


def saved_pages(
    prompt_end: int, block_size: int, window: int, grain: int, forward_start: int
) -> range:
    """Block indices whose pages a save at P copies.

    Any store hit H for P is at least floor(P / grain) * grain - grain; an
    external hit at H reads the pages of blocks floor((H - W + 1) / B) to
    ceil(H / B) - 1. So the save copies the pages holding [S, P) with
    S = B * floor((floor(P / g) * g - g - W + 1) / B), at least 0, but not
    below the blocks vLLM still holds for the request when it schedules the
    prompt-end forward from F: SlidingWindowManager frees the blocks before
    floor((F - W + 1) / B) then (remove_skipped_blocks)."""
    lowest = prompt_end // grain * grain - grain
    first = max(0, lowest - window + 1) // block_size
    live = max(0, forward_start - window + 1) // block_size
    return range(max(first, live), -(-prompt_end // block_size))


def restored_blocks(at: int, block_size: int, window: int) -> range:
    """Block indices vLLM allocates fresh (not null) below H for an external
    hit at H with a sliding window W (SlidingWindowManager skips H - W + 1
    tokens); the restore writes exactly these pages."""
    return range(max(0, at - window + 1) // block_size, -(-at // block_size))


def head_pages(geometry: Geometry, span: HeadSpan) -> range:
    return saved_pages(
        span.end, geometry.block_size, geometry.window, geometry.grain, span.forward_start
    )


def piece_bytes(geometry: Geometry, piece: Piece, span: Span) -> int:
    """Bytes of one piece of a chunk or a head."""
    if isinstance(piece, HostPiece):
        ratio = source_ratio(geometry, piece.stage, piece.source)
        return len(row_range(span.start, span.end, ratio)) * C_ROW
    if isinstance(piece, IndexPiece):
        ratio = source_ratio(geometry, piece.stage, piece.source)
        return len(row_range(span.start, span.end, ratio)) * I_ROW
    if not isinstance(span, HeadSpan):
        raise ValueError(f"V4.1 store: {piece} belongs to a head, not a chunk")
    if isinstance(piece, RingPiece):
        return RING_BYTES
    return len(head_pages(geometry, span)) * geometry.block_size * LATENT_ROW_BYTES


def span_bytes(geometry: Geometry, span: Span) -> int:
    """Bytes of a chunk or a head over every stage and rank."""
    head = isinstance(span, HeadSpan)
    return sum(
        piece_bytes(geometry, piece, span)
        for stage in range(len(geometry.stages))
        for piece in span_pieces(geometry, stage, head=head)
    )


def entry_spans(geometry: Geometry, prompt_end: int, forward_start: int) -> tuple[Span, ...]:
    """The full chunks and the head of an entry for [0, P)."""
    full = prompt_end // geometry.chunk
    chunks = tuple(
        ChunkSpan(k * geometry.chunk, (k + 1) * geometry.chunk) for k in range(full)
    )
    return (*chunks, HeadSpan(full * geometry.chunk, prompt_end, forward_start))


def entry_bytes(geometry: Geometry, prompt_end: int, forward_start: int) -> int:
    """Bytes of an entry for [0, P) with no shared chunk (all processes)."""
    return sum(span_bytes(geometry, s) for s in entry_spans(geometry, prompt_end, forward_start))


def token_bytes(prompt_end: int) -> int:
    """The entry's token file: int32 little-endian ids."""
    return 4 * prompt_end


# --- start position and lineage ----------------------------------------------
def store_at(prompt_end: int, request_len: int, grain: int, ring_lo: int) -> Position | None:
    """H for a request of n tokens that contains the whole prompt [0, P):
    floor(min(P, n - 1) / grain) * grain,
    or None when H would be 0 or the rings saved at P ([ring_lo, P)) do not
    hold the 127 rows before H."""
    at = min(prompt_end, request_len - 1) // grain * grain
    if at <= 0 or not RingTrack._holds(ring_lo, prompt_end, at):
        return None
    if at % 2:
        raise ValueError(f"V4.1 store: hit {at} is odd (grain {grain})")
    return Position(at)


@dataclass(frozen=True)
class Lineage:
    """A slot's rows [0, end) are byte for byte those of the entry whose
    full chunks are ``chunks``."""

    chunks: tuple[ChunkId, ...]
    end: int


@dataclass(frozen=True)
class SavePlan:
    inherited: tuple[ChunkId, ...]  # chunks 0 .. k - 1, shared with the base
    new: tuple[tuple[int, int], ...]  # [start, end) of each new full chunk
    head: tuple[int, int]  # [last full chunk end, P)


def plan_save(base: Lineage | None, prompt_end: int, chunk: int) -> SavePlan:
    """Chunk k is inherited when the base covers it whole, (k+1) * CHUNK <=
    base end; every other full chunk is copied from the slot."""
    full = prompt_end // chunk
    inherited: list[ChunkId] = []
    if base is not None:
        for k in range(full):
            if (k + 1) * chunk > base.end:
                break
            if k >= len(base.chunks):
                raise ValueError(
                    f"V4.1 store: lineage end {base.end} past its {len(base.chunks)} chunks"
                )
            inherited.append(base.chunks[k])
    new = tuple((k * chunk, (k + 1) * chunk) for k in range(len(inherited), full))
    return SavePlan(tuple(inherited), new, (full * chunk, prompt_end))


# --- eviction -----------------------------------------------------------------
@dataclass(frozen=True)
class Usage:
    chunk: ChunkId
    last_use: int
    nbytes: int


@dataclass(frozen=True)
class EntryUsage:
    entry: EntryId
    last_use: int
    chunks: tuple[ChunkId, ...]  # every chunk it lists, its head included
    own_bytes: int  # bytes that go with the entry alone (its token file)


@dataclass(frozen=True)
class Evict:
    """Room is made by evicting these, in order (possibly none)."""

    victims: tuple[str, ...]


@dataclass(frozen=True)
class NoRoom:
    """The new pieces do not fit even after every allowed eviction."""

    need: int
    budget: int


EvictionPlan = Evict | NoRoom


@dataclass(frozen=True)
class _OrderedRam:
    """Lazy view of eligible chunks in (last_use, chunk ID) order."""

    oldest_first: Iterable[Usage]


def evict_ram(
    chunks: Sequence[Usage] | _OrderedRam, used: int, budget: int, need: int, pinned: frozenset[str]
) -> EvictionPlan:
    """RAM chunks to move to disk, least recently used first, until the new
    pieces fit."""
    if need > budget:
        return NoRoom(need, budget)
    victims: list[str] = []
    ordered = (chunks.oldest_first if isinstance(chunks, _OrderedRam)
               else sorted(chunks, key=lambda u: (u.last_use, u.chunk)))
    for usage in ordered:
        if used + need <= budget:
            break
        if usage.chunk in pinned:
            continue
        victims.append(usage.chunk)
        used -= usage.nbytes
    if used + need > budget:
        return NoRoom(need, budget)
    return Evict(tuple(victims))


def evict_disk(
    entries: Sequence[EntryUsage],
    sizes: Mapping[str, int],
    refs: Mapping[str, int],
    used: int,
    budget: int,
    need: int,
    pinned: frozenset[str],
) -> EvictionPlan:
    """Whole entries to drop, least recently used first, until the disk bytes
    plus the new pieces fit; a chunk's bytes are freed when its last
    referencing entry goes."""
    if need > budget:
        return NoRoom(need, budget)
    left = dict(refs)
    victims: list[str] = []
    for usage in sorted(entries, key=lambda u: (u.last_use, u.entry)):
        if used + need <= budget:
            break
        if usage.entry in pinned:
            continue
        victims.append(usage.entry)
        used -= usage.own_bytes
        for chunk in usage.chunks:
            left[chunk] -= 1
            if left[chunk] == 0:
                used -= sizes[chunk]
    if used + need > budget:
        return NoRoom(need, budget)
    return Evict(tuple(victims))


# --- the index (scheduler process) --------------------------------------------
class Tier(enum.Enum):
    RAM = "ram"  # worker RAM holds it; its disk write may still be queued
    DISK = "disk"  # RAM freed after the worker joined its writer


@dataclass(frozen=True)
class Chunk:
    id: ChunkId
    start: Position
    end: Position
    tier: Tier
    folder: Pool  # where its files are: the pool of the entry that made it


@dataclass(frozen=True)
class Entry:
    id: EntryId
    prompt_end: Position  # P
    ring_lo: Position  # the rings saved at P hold rows [ring_lo, P)
    chunks: tuple[ChunkId, ...]  # full chunks, in order
    head: ChunkId  # rows [last chunk end, P), rings, pages
    forward_start: Position  # first position of the forward that ended the prompt
    kind: EntryKind

    def head_span(self, chunk: int) -> HeadSpan:
        return HeadSpan(self.prompt_end // chunk * chunk, self.prompt_end, self.forward_start)


class Refusal(enum.Enum):
    MANIFEST = "manifest"
    FORMAT = "format"
    FINGERPRINT = "fingerprint"
    TOKENS = "tokens"
    PIECE_MISSING = "piece_missing"
    PIECE_SIZE = "piece_size"
    PIECE_SHA256 = "piece_sha256"
    # A worker's write of a chunk that left RAM ended in
    # error (its failure record); the entry is refused as a damaged entry is.
    WRITE_FAILED = "write_failed"


# The result of one store lookup (code branches on the variant).
@dataclass(frozen=True)
class NoEntry:
    """No entry's whole prompt is a prefix of the request."""


class NotRestorable(enum.Enum):
    """Why an entry gives no hit to a request that continues it."""

    H_ZERO = "h_zero"  # floor(P / grain) * grain is 0
    RINGS = "rings"  # the rings saved at P do not hold the 127 rows before H
    PAGES_FREED = "pages_freed_before_save"  # the prompt-end forward started past H's pages


@dataclass(frozen=True)
class TooShort:
    """H would be 0, or the rings at P do not hold [H - 127, H)."""

    entry: EntryId
    prompt_end: Position


@dataclass(frozen=True)
class StoreRefused:
    """The entry continues the prompt but failed the disk check."""

    entry: EntryId
    prompt_end: Position
    file: str
    reason: Refusal


@dataclass(frozen=True)
class StoreHit:
    entry: EntryId
    prompt_end: Position
    at: Position  # H


@dataclass(frozen=True)
class StoreWriting:
    """The entry continues the prompt, but a chunk of it that left RAM is
    still being written: some worker's piece manifest
    is not on disk yet. The request reads cold; the entry stays."""

    entry: EntryId
    prompt_end: Position
    chunks: tuple[ChunkId, ...]  # the chunks still being written


StoreLookup = NoEntry | TooShort | StoreRefused | StoreWriting | StoreHit


@dataclass(frozen=True)
class Candidate:
    """An entry whose whole prompt the request contains, at H; a StoreHit
    once every DISK piece passes the check (``disk`` lists them) and no chunk
    is still being written (``writing``: chunks moved RAM -> DISK whose files
    the files layer has not yet seen complete)."""

    entry: EntryId
    prompt_end: Position
    at: Position
    disk: tuple[ChunkId, ...]
    writing: tuple[ChunkId, ...]


# Ops to the workers (a sum type).
@dataclass(frozen=True)
class SaveOp:
    """Run by every worker after the forward that ends the prompt at P."""

    entry: EntryId
    slot: int
    prompt_end: Position
    ring_lo: Position
    forward_start: Position
    inherited: tuple[ChunkId, ...]
    new: tuple[Chunk, ...]
    head: Chunk


@dataclass(frozen=True)
class MarkSaveOp(SaveOp):
    """VLLM_V41_STORE_MARKS: run after the forward that ends at the chunk edge
    ``prompt_end``; the request's prompt goes on. The rings are the live ones."""


@dataclass(frozen=True)
class SkipSaveOp:
    """The forward ends a prompt, but its pieces do not fit a budget: no
    entry. Carried so the workers' check (a Save in exactly the steps whose
    forward ends a prompt) stays exact."""

    slot: int
    prompt_end: Position
    need: ByteCount
    budget: ByteCount
    budget_name: str  # the switch whose budget is short


@dataclass(frozen=True)
class KeptOp:
    """The forward ends a prompt that a pinned entry already holds (the same
    key and tokens, or a conversation repeating a pinned prompt): no save."""

    slot: int
    prompt_end: Position
    entry: EntryId


# The result of a pin request (to the log and to the warm call's reply).
@dataclass(frozen=True)
class PinSaved:
    key: PinKey
    entry: EntryId
    prompt_end: Position
    replaced: EntryId | None  # the key's older entry, dropped


@dataclass(frozen=True)
class PinExists:
    key: PinKey
    entry: EntryId
    prompt_end: Position


@dataclass(frozen=True)
class PinRefused:
    key: PinKey
    prompt_end: Position
    need: ByteCount
    budget: ByteCount
    shortfall: ByteCount
    budget_name: str  # the switch whose budget is short


@dataclass(frozen=True)
class PinConflict:
    """The same tokens are pinned under another key."""

    key: PinKey
    other_key: PinKey
    entry: EntryId


PinResult = PinSaved | PinExists | PinRefused | PinConflict


def pin_reply(result: PinResult) -> dict:
    """The warm call's reply field (numbers, ids and the key only)."""
    if isinstance(result, PinSaved):
        return {"result": "pinned", "key": result.key, "entry": result.entry,
                "prompt_end": result.prompt_end, "replaced": result.replaced}
    if isinstance(result, PinExists):
        return {"result": "exists", "key": result.key, "entry": result.entry,
                "prompt_end": result.prompt_end}
    if isinstance(result, PinConflict):
        return {"result": "conflict", "key": result.key, "other_key": result.other_key,
                "entry": result.entry}
    return {"result": "refused", "key": result.key, "prompt_end": result.prompt_end,
            "need": result.need, "budget": result.budget, "shortfall": result.shortfall,
            "budget_name": result.budget_name}


@dataclass(frozen=True)
class RestoreOp:
    """Run by every worker in add_request of a store hit (NewRequestData)."""

    entry: EntryId
    at: Position
    prompt_end: Position
    ring_lo: Position
    forward_start: Position
    chunks: tuple[Chunk, ...]
    head: Chunk


@dataclass(frozen=True)
class MarkRestoreOp(RestoreOp):
    """VLLM_V41_STORE_MARKS: a start at the chunk edge ``at`` == ``prompt_end``."""

    def __post_init__(self) -> None:
        if self.at != self.prompt_end or self.at % 2:
            raise ValueError(f"V4.1 store: a mark at {self.prompt_end} cannot start at {self.at}")


@dataclass(frozen=True)
class DropOp:
    """Run by every worker at the start of the step: free the chunks' RAM
    (joining any job that still uses them), and delete this worker's files
    for them when ``delete_files``."""

    chunks: tuple[ChunkId, ...]
    delete_files: bool


StepOp = SaveOp | SkipSaveOp | KeptOp | DropOp


def tokens_bytes(tokens: Sequence[int]) -> bytes:
    """Token ids as int32 little-endian bytes (the token file's format)."""
    from array import array
    import sys

    import numpy as np

    if isinstance(tokens, np.ndarray):  # VLLM_V41_TOKEN_I32
        if tokens.dtype != np.int32:
            raise ValueError(f"V4.1 store: token ids of type {tokens.dtype}")
        return tokens.astype("<i4", copy=False).tobytes()
    data = array("i", tokens)
    if sys.byteorder != "little":
        data.byteswap()
    return data.tobytes()


# hashlib releases the GIL for an update of 2048 bytes or more (CPython's
# HASHLIB_GIL_MINSIZE). On the scheduling thread, inside a save, that release
# hands the GIL to any thread running Python, and the save then waits a whole
# switch interval (5 ms) to get it back (measured: a
# thread running Python beside the saves made every hold 5 ms longer while its
# CPU time did not change). Updates below that size keep the GIL.
_HASH_PIECE = 2047


def sha256_holding_the_gil(data: bytes) -> bytes:
    """sha256 of ``data`` without letting the GIL go."""
    h = hashlib.sha256()
    view = memoryview(data)
    for i in range(0, len(view), _HASH_PIECE):
        h.update(view[i:i + _HASH_PIECE])
    return h.digest()


@dataclass(frozen=True)
class _PromptBytes:
    data: bytes  # int32 LE ids of the prompt (the token file)
    digest: bytes  # sha256 of ``data``


@dataclass
class _EntryRecord:
    entry: Entry
    tokens: bytes  # int32 LE ids of [0, P)
    digest: bytes  # sha256 of ``tokens``
    last_use: int


@dataclass
class _ChunkRecord:
    chunk: Chunk
    refs: int
    last_use: int
    nbytes: int  # all worker processes; the same in RAM and on disk
    pool: Pool  # whose budgets pay for it (re-owned when its pinned entries go)


def _new_id() -> str:
    import secrets

    return secrets.token_hex(16)


class _EvictionOrder:
    """The scheduler stamps exactly one entry per clock tick. Within a tick
    all its RAM chunks tie, so append those in chunk ID order. No stale nodes.
    Only losing a pin can insert older RAM chunks in the middle of the order.
    """

    def __init__(self) -> None:
        self.ram: OrderedDict[ChunkId, None] = OrderedDict()
        self.disk: OrderedDict[EntryId, None] = OrderedDict()
        self.check_ownership = False

    def touch(self, entry: Entry, chunks: Mapping[ChunkId, _ChunkRecord]) -> None:
        if isinstance(entry.kind, Pinned):
            return
        self.disk[entry.id] = None
        self.disk.move_to_end(entry.id)
        for c in sorted(c for c in (*entry.chunks, entry.head)
                        if chunks[c].pool is Pool.CONVERSATION
                        and chunks[c].chunk.tier is Tier.RAM):
            self.ram[c] = None
            self.ram.move_to_end(c)

    def reowned(self, chunks: Mapping[ChunkId, _ChunkRecord]) -> None:
        ordered = sorted((r.last_use, c) for c, r in chunks.items()
                         if r.pool is Pool.CONVERSATION and r.chunk.tier is Tier.RAM)
        self.ram = OrderedDict.fromkeys(c for _, c in ordered)


@dataclass(frozen=True)
class MarkUse:
    """The marks a request may start from: chunk edges of its own cold read
    (multiples of ``rows``) that this read would skip up to (at most ``last``)."""

    rows: int
    last: int

    def allows(self, at: int) -> bool:
        return at <= self.last and at % self.rows == 0


class StoreIndex:
    """The store's index, budgets and eviction (the scheduler is its one
    owner; workers hold bytes and execute ops). Pure: no I/O.

    Two pools: a pinned entry references only pinned-owned chunks
    and leaves only by replacement under its key or a drop; conversation
    entries may inherit pinned chunks (their bytes stay with the pinned
    pool) and are the only ones eviction touches."""

    def __init__(self, geometry: Geometry, budgets: Budgets, num_slots: int,
                 new_id=_new_id) -> None:
        self.geometry = geometry
        self.budgets = budgets
        self._new_id = new_id
        self.entries: dict[EntryId, _EntryRecord] = {}
        self.chunks: dict[ChunkId, _ChunkRecord] = {}
        self.by_key: dict[tuple[int, bytes], EntryId] = {}
        self.prompt_ends: dict[int, int] = {}  # P -> number of entries
        self.pins: dict[PinKey, EntryId] = {}
        self.ram = {Pool.PINNED: 0, Pool.CONVERSATION: 0}
        self.disk = {Pool.PINNED: 0, Pool.CONVERSATION: 0}
        self.clock = 0
        # Per slot: the entry whose rows [0, end) the slot holds byte for
        # byte, or None.
        self.bases: list[tuple[EntryId, int] | None] = [None] * num_slots
        self._ops: list[StepOp] = []
        self._dropped: list[EntryId] = []  # entries whose files the owner deletes
        # Writing: chunks moved RAM -> DISK whose files
        # the files layer has not yet seen complete. A worker's RAM -> DISK drop
        # does not wait for its write, so the files may land steps later (or,
        # with pipeline stages, the DropOp may not have run yet). A chunk
        # leaves this set when every worker's piece manifest is on disk
        # (``written``; then the normal check runs) or with its entry.
        self.writing: set[ChunkId] = set()
        # Restore holds: a RestoreOp reads its entry's chunks in
        # the step that carries it, after the workers ran that step's
        # DropOps. Until the scheduler has that step's output back, the
        # chunks of every handed-out RestoreOp are held: an entry dropped
        # meanwhile leaves its unlisted held chunks in ``orphans`` (still
        # counted in RAM and disk bytes, never demoted), and their DropOp goes
        # out only when the last hold is released.
        self.leases: dict[str, tuple[ChunkId, ...]] = {}
        self._held: dict[ChunkId, int] = {}
        self.orphans: dict[ChunkId, _ChunkRecord] = {}
        # The entries by kind and tier, which stats() reads on every
        # scheduler step, are kept where they change (an entry added or
        # dropped, a chunk demoted) instead of recounted from listing(), whose
        # cost grows with the entries and their chunks (with
        # 6,330 entries the scheduler's turn grew from about 9 to 55 ms; with
        # 8,249 entries the old stats() took 58 ms a call, these counts
        # 0.003 ms). ``_listers``: for each listed
        # chunk, the entries that list it and how many times; ``_ram_listed``:
        # per entry, how many of its listed chunks (entry_chunks) are RAM tier;
        # ``_tier_counts``: "<kind>/<tier>" -> entries, exactly listing()'s
        # kind and tier.
        self._listers: dict[ChunkId, dict[EntryId, int]] = {}
        self._ram_listed: dict[EntryId, int] = {}
        self._tier_counts: dict[str, int] = {}
        self._order = _EvictionOrder() if store_flag("VLLM_V41_STORE_LRU") else None

    @property
    def ram_used(self) -> int:
        return self.ram[Pool.PINNED] + self.ram[Pool.CONVERSATION]

    @property
    def disk_used(self) -> int:
        return self.disk[Pool.PINNED] + self.disk[Pool.CONVERSATION]

    # -- lookup -----------------------------------------------------------
    def lookup(
        self, tokens: Sequence[int], grain: int, marks: MarkUse | None = None
    ) -> NoEntry | TooShort | Candidate:
        """The longest entry of either kind whose whole prompt the request
        contains (one incremental sha256 over the request's tokens, then the
        token ids themselves), and H for it. A mark counts only where
        ``marks`` allows it; one that does not is passed over, and so is, for
        a shorter mark, a prompt too short to start from."""
        import hashlib

        n = len(tokens)
        ends = sorted(p for p in self.prompt_ends if p <= n)
        if not ends:
            return NoEntry()
        hasher = hashlib.sha256()
        done = 0
        found: list[EntryId] = []
        for p in ends:
            hasher.update(tokens_bytes(tokens[done:p]))
            done = p
            entry = self.by_key.get((p, hasher.copy().digest()))
            if entry is not None:
                found.append(entry)
        short: TooShort | None = None
        for entry_id in reversed(found):
            record = self.entries[entry_id]
            p = record.entry.prompt_end
            mark = isinstance(record.entry.kind, Mark)
            if (short is not None and not mark) or (
                mark and (marks is None or not marks.allows(p))
            ):
                continue
            if tokens_bytes(tokens[:p]) != record.tokens:
                continue  # a digest collision: compare the ids themselves
            at = p if mark else self.restore_at(entry_id, n, grain)
            if isinstance(at, NotRestorable):
                short = TooShort(entry_id, p)
                continue
            on_disk = [c for c in self.entry_chunks(entry_id)
                       if self.chunks[c].chunk.tier is Tier.DISK]
            return Candidate(entry_id, p, at,
                             tuple(c for c in on_disk if c not in self.writing),
                             tuple(c for c in on_disk if c in self.writing))
        return NoEntry() if short is None else short

    def restore_at(
        self, entry_id: EntryId, request_len: int, grain: int
    ) -> Position | NotRestorable:
        """H for a request of ``request_len`` tokens that contains the entry's
        whole prompt, or why there is none (lookup's test, and the listing's)."""
        entry = self.entries[entry_id].entry
        p = entry.prompt_end
        if min(p, request_len - 1) // grain * grain <= 0:
            return NotRestorable.H_ZERO
        at = store_at(p, request_len, grain, entry.ring_lo)
        if at is None:
            return NotRestorable.RINGS
        g = self.geometry
        if restored_blocks(at, g.block_size, g.window).start < head_pages(
            g, entry.head_span(g.chunk)
        ).start:
            return NotRestorable.PAGES_FREED
        return at

    def entry_chunks(self, entry_id: EntryId) -> tuple[ChunkId, ...]:
        entry = self.entries[entry_id].entry
        return (*entry.chunks, entry.head)

    def hit(self, candidate: Candidate, holder: str) -> RestoreOp:
        """A store hit is taken for request ``holder``: stamp the entry and its
        chunks, hold them until ``release(holder)``, and the restore the
        workers run. A holder's earlier hold (a lookup that was not admitted)
        is released first."""
        self.release(holder)
        record = self.entries[candidate.entry]
        self.clock += 1
        record.last_use = self.clock
        held = self.entry_chunks(candidate.entry)
        for c in held:
            self.chunks[c].last_use = self.clock
            self._held[c] = self._held.get(c, 0) + 1
        self.leases[holder] = held
        entry = record.entry
        if self._order is not None:
            self._order.touch(entry, self.chunks)
        kind = MarkRestoreOp if isinstance(entry.kind, Mark) else RestoreOp
        return kind(
            entry=entry.id,
            at=candidate.at,
            prompt_end=entry.prompt_end,
            ring_lo=entry.ring_lo,
            forward_start=entry.forward_start,
            chunks=tuple(self.chunks[c].chunk for c in entry.chunks),
            head=self.chunks[entry.head].chunk,
        )

    def release(self, holder: str) -> None:
        """The scheduler has the output of the step that carried ``holder``'s
        RestoreOp (or the hold will never be used): its chunks are free to go.
        Orphans whose last hold this was are dropped (one DropOp, deletion)."""
        gone = []
        for c in self.leases.pop(holder, ()):
            n = self._held[c] - 1
            if n:
                self._held[c] = n
                continue
            del self._held[c]
            record = self.orphans.pop(c, None)
            if record is not None:
                self.disk[record.pool] -= record.nbytes
                if record.chunk.tier is Tier.RAM:
                    self.ram[record.pool] -= record.nbytes
                gone.append(c)
        if gone:
            self._ops.append(DropOp(tuple(gone), delete_files=True))

    def held(self) -> frozenset[ChunkId]:
        return frozenset(self._held)

    def _refs(self) -> dict[ChunkId, int]:
        """Reference counts for an eviction plan: a held chunk is never freed."""
        return {c: r.refs + (1 if c in self._held else 0) for c, r in self.chunks.items()}

    def refuse(self, entry_id: EntryId, damaged: ChunkId | None) -> tuple[EntryId, ...]:
        """A failed check: drop the entry and, for a damaged chunk, every
        other entry that lists it. Returns the dropped entries."""
        victims = [entry_id]
        if damaged is not None:
            victims += [
                e
                for e in self.entries
                if e != entry_id and damaged in self.entry_chunks(e)
            ]
        self._drop_entries(victims)
        return tuple(victims)

    def drop_pin(self, key: PinKey) -> EntryId | None:
        """Drop the key's entry (None: no such key)."""
        entry = self.pins.get(key)
        if entry is None:
            return None
        self._drop_entries([entry])
        return entry

    # -- slot lineage -------------------------------------------------------
    def set_base(self, slot: int, base: tuple[EntryId, int] | None) -> None:
        self.bases[slot] = base

    def base_after_hit(self, slot: int, at: int) -> None:
        """A session or snapshot hit at ``at`` on the slot's own rows: they
        stay the base entry's below min(at, base end)."""
        base = self.bases[slot]
        if base is not None:
            self.bases[slot] = (base[0], min(at, base[1]))

    # -- save -----------------------------------------------------------------
    def save(
        self,
        slot: int,
        tokens: Sequence[int],
        ring_lo: int,
        pinned_entries: frozenset[EntryId],
        forward_start: int,
    ) -> SaveOp | SkipSaveOp | KeptOp:
        """The forward that ends a prompt [0, P) in ``slot`` was scheduled:
        plan a conversation entry (lineage, budgets, evictions) and queue its
        ops. ``pinned_entries``: entries restored in this step; neither they
        nor their chunks are evicted (the workers read them in this step)."""
        plan = self._plan(slot, len(tokens), Pool.CONVERSATION)
        prompt = self._prompt_bytes(slot, tokens, plan)
        same = self._same_tokens(prompt)
        if same is not None and isinstance(self.entries[same].entry.kind, Pinned):
            # A conversation repeating a pinned prompt: the pinned entry holds it.
            op = KeptOp(slot, Position(len(tokens)), same)
            self._ops.append(op)
            self.bases[slot] = (same, len(tokens))
            return op
        op, _ = self._save(slot, tokens, ring_lo, pinned_entries, forward_start, Conversation(),
                           plan, prompt)
        return op

    def mark(
        self,
        slot: int,
        tokens: Sequence[int],
        ring_lo: int,
        pinned_entries: frozenset[EntryId],
        forward_start: int,
    ) -> MarkSaveOp | None:
        """VLLM_V41_STORE_MARKS: a forward of a cold read that ends at the
        chunk edge [0, len(tokens)) was scheduled. None (and no op): an entry
        holds these tokens already, or there is no room."""
        plan = self._plan(slot, len(tokens), Pool.CONVERSATION)
        prompt = self._prompt_bytes(slot, tokens, plan)
        if self._same_tokens(prompt) is not None:
            return None
        op, _ = self._save(slot, tokens, ring_lo, pinned_entries, forward_start, Mark(),
                           plan, prompt)
        return op if isinstance(op, MarkSaveOp) else None

    def pin(
        self,
        slot: int,
        tokens: Sequence[int],
        ring_lo: int,
        pinned_entries: frozenset[EntryId],
        forward_start: int,
        key: PinKey,
    ) -> tuple[SaveOp | SkipSaveOp | KeptOp, PinResult]:
        """The forward that ends a warm request's prompt. The same key
        and tokens: no-op; the same tokens under another key: refused; else a
        pinned entry (refused, saving nothing, if it does not fit), which
        replaces the key's older entry."""
        prompt_end = Position(len(tokens))
        plan = self._plan(slot, len(tokens), Pool.PINNED)
        prompt = self._prompt_bytes(slot, tokens, plan)
        same = self._same_tokens(prompt)
        if same is not None and isinstance(self.entries[same].entry.kind, Pinned):
            other = self.entries[same].entry.kind.key
            result: PinResult = (
                PinExists(key, same, prompt_end) if other == key
                else PinConflict(key, other, same)
            )
            op = KeptOp(slot, prompt_end, same)
            self._ops.append(op)
            self.bases[slot] = (same, prompt_end)
            return op, result
        old = self.pins.get(key)
        op, refused = self._save(slot, tokens, ring_lo, pinned_entries, forward_start,
                                 Pinned(key), plan, prompt)
        if refused is not None:
            return op, refused
        assert isinstance(op, SaveOp)
        if old is not None and old in self.entries:
            self._drop_entries([old])
        self.pins[key] = op.entry
        return op, PinSaved(key, op.entry, prompt_end, old)

    def _plan(self, slot: int, prompt_end: int, pool: Pool) -> SavePlan:
        """The new entry's chunks: those of the slot's base entry it inherits, the full chunks it copies, its head."""
        base = self.bases[slot]
        lineage = None
        if base is not None and base[0] in self.entries:
            base_entry = self.entries[base[0]].entry
            # A pinned entry references only pinned-owned chunks.
            if pool is Pool.CONVERSATION or all(
                self.chunks[c].pool is Pool.PINNED for c in base_entry.chunks
            ):
                lineage = Lineage(base_entry.chunks, base[1])
        return plan_save(lineage, prompt_end, self.geometry.chunk)

    def _prompt_bytes(self, slot: int, tokens: Sequence[int], plan: SavePlan) -> "_PromptBytes":
        """The prompt's token file bytes and their sha256, made once per save.
        The rows of the inherited chunks are the base entry's (the lineage
        the entry's state is built on), so its token bytes over them are
        reused and only the tokens after them are converted (two whole conversions of the prompt were most of the
        scheduling thread's hold)."""
        reused = len(plan.inherited) * self.geometry.chunk
        if reused == 0:
            data = tokens_bytes(tokens)
        else:
            base = self.bases[slot]
            assert base is not None  # chunks are inherited from the slot's base entry
            saved = self.entries[base[0]].tokens
            if len(saved) < 4 * reused:
                raise RuntimeError(f"V4.1 store: slot {slot} inherits {len(plan.inherited)} "
                                   f"chunks of entry {base[0]} of {len(saved) // 4} tokens")
            data = saved[: 4 * reused] + tokens_bytes(tokens[reused:])
        return _PromptBytes(data, sha256_holding_the_gil(data))

    def _same_tokens(self, prompt: "_PromptBytes") -> EntryId | None:
        entry = self.by_key.get((len(prompt.data) // 4, prompt.digest))
        if entry is not None and self.entries[entry].tokens == prompt.data:
            return entry
        return None

    def _save(self, slot, tokens, ring_lo, pinned_entries, forward_start, kind: EntryKind,
              plan: SavePlan, prompt: "_PromptBytes"):
        g = self.geometry
        pool = pool_of(kind)
        prompt_end = len(tokens)
        new_bytes = [span_bytes(g, ChunkSpan(a, b)) for a, b in plan.new]
        head_bytes = span_bytes(g, HeadSpan(plan.head[0], prompt_end, forward_start))
        need_ram = sum(new_bytes) + head_bytes
        need_disk = need_ram + token_bytes(prompt_end)
        from vllm.v1.core.sched.v41_multi_seq import (
            STORE_CONVERSATION_DISK_KNOB,
            STORE_CONVERSATION_RAM_KNOB,
            STORE_PINNED_DISK_KNOB,
            STORE_PINNED_RAM_KNOB,
        )

        if pool is Pool.PINNED:
            # Nothing is evicted for a pin: it fits as is, or it is refused.
            for used, budget, need, name in (
                (self.ram[pool], self.budgets.pinned_ram, need_ram, STORE_PINNED_RAM_KNOB),
                (self.disk[pool], self.budgets.pinned_disk, need_disk, STORE_PINNED_DISK_KNOB),
            ):
                if used + need > budget:
                    assert isinstance(kind, Pinned)
                    skip = SkipSaveOp(slot, Position(prompt_end), ByteCount(need),
                                      ByteCount(budget), name)
                    self._ops.append(skip)
                    return skip, PinRefused(kind.key, Position(prompt_end), ByteCount(need),
                                            ByteCount(budget),
                                            ByteCount(used + need - budget), name)
            ram, disk = Evict(()), Evict(())
        else:
            keep = frozenset(plan.inherited).union(
                *(self.entry_chunks(e) for e in pinned_entries)
            )
            ram = self._plan_ram(need_ram, keep)
            # the new entry's references to its inherited chunks are not freed
            disk = self._plan_disk(need_disk, pinned_entries, plan.inherited)
            short = None
            if isinstance(ram, NoRoom):
                short = SkipSaveOp(slot, Position(prompt_end), ByteCount(need_ram),
                                   ByteCount(self.budgets.conversation_ram),
                                   STORE_CONVERSATION_RAM_KNOB)
            elif isinstance(disk, NoRoom):
                short = SkipSaveOp(slot, Position(prompt_end), ByteCount(need_disk),
                                   ByteCount(self.budgets.conversation_disk),
                                   STORE_CONVERSATION_DISK_KNOB)
            if short is not None:
                if not isinstance(kind, Mark):  # no prompt ends: the workers expect no op
                    self._ops.append(short)
                return short, None
        assert isinstance(ram, Evict) and isinstance(disk, Evict)
        # Inherited chunks gain their reference before any entry is dropped.
        for c in plan.inherited:
            self.chunks[c].refs += 1
        self._drop_entries([EntryId(e) for e in disk.victims])
        self._demote([ChunkId(c) for c in ram.victims if c in self.chunks])
        self.clock += 1
        new_chunks = [self._add_chunk(a, b, n, pool) for (a, b), n in zip(plan.new, new_bytes)]
        head = self._add_chunk(plan.head[0], prompt_end, head_bytes, pool)
        for c in plan.inherited:
            self.chunks[c].last_use = self.clock
        entry = Entry(
            id=EntryId(self._new_id()),
            prompt_end=Position(prompt_end),
            ring_lo=Position(ring_lo),
            chunks=(*plan.inherited, *(c.id for c in new_chunks)),
            head=head.id,
            forward_start=Position(forward_start),
            kind=kind,
        )
        self._add_entry(entry, prompt.data, prompt.digest)
        self.disk[pool] += token_bytes(prompt_end)
        self.bases[slot] = (entry.id, prompt_end)
        op = (MarkSaveOp if isinstance(kind, Mark) else SaveOp)(
            entry=entry.id,
            slot=slot,
            prompt_end=entry.prompt_end,
            ring_lo=entry.ring_lo,
            forward_start=entry.forward_start,
            inherited=plan.inherited,
            new=tuple(new_chunks),
            head=head,
        )
        self._ops.append(op)
        return op, None

    def _plan_ram(self, need: int, keep: frozenset) -> EvictionPlan:
        pool = Pool.CONVERSATION
        if self.ram[pool] + need <= self.budgets.conversation_ram:
            # It fits: evict_ram would evict nothing. No list of every RAM chunk
            # is built (that would be linear in the store's size, each save).
            return Evict(())
        # Held chunks (and orphans, which are not in self.chunks) stay in RAM:
        # their bytes count in self.ram until released.
        if self._order is not None:
            ordered = _OrderedRam(Usage(c, self.chunks[c].last_use, self.chunks[c].nbytes)
                                  for c in self._order.ram)
            return evict_ram(ordered, self.ram[pool], self.budgets.conversation_ram,
                             need, keep | self.held())
        return evict_ram(
            [Usage(c, r.last_use, r.nbytes) for c, r in self.chunks.items()
             if r.chunk.tier is Tier.RAM and r.pool is pool],
            self.ram[pool], self.budgets.conversation_ram, need, keep | self.held(),
        )

    def _plan_disk(self, need: int, pinned_entries: frozenset,
                   inherited: Sequence[ChunkId] = ()) -> EvictionPlan:
        """``inherited``: chunks a new entry will reference (one more each)."""
        pool = Pool.CONVERSATION
        if self.disk[pool] + need <= self.budgets.conversation_disk:
            return Evict(())  # it fits: evict_disk would drop nothing
        if self._order is not None:
            budget = self.budgets.conversation_disk
            if need > budget:
                return NoRoom(need, budget)
            excess = self.disk[pool] + need - budget
            victims: list[str] = []
            # Simulate only the references changed by the proposed eviction.
            # Never change live counts or order on a refusal.
            removed: dict[ChunkId, int] = {}
            for e in self._order.disk:
                if e in pinned_entries:
                    continue
                victims.append(e)
                excess -= token_bytes(self.entries[e].entry.prompt_end)
                for c in self.entry_chunks(e):
                    r = self.chunks[c]
                    if r.pool is not pool or c in self._held or c in inherited:
                        continue
                    removed[c] = removed.get(c, 0) + 1
                    if removed[c] == r.refs:
                        excess -= r.nbytes
                if excess <= 0:
                    return Evict(tuple(victims))
            return NoRoom(need, budget)
        refs = self._refs()
        for c in inherited:
            refs[c] += 1
        return evict_disk(
            [EntryUsage(e, r.last_use, self.entry_chunks(e), token_bytes(r.entry.prompt_end))
             for e, r in self.entries.items() if not isinstance(r.entry.kind, Pinned)],
            {c: (r.nbytes if r.pool is pool else 0) for c, r in self.chunks.items()},
            refs, self.disk[pool], self.budgets.conversation_disk, need, pinned_entries,
        )

    def _demote(self, chunks: Sequence[ChunkId]) -> None:
        held = [c for c in chunks if c in self._held]
        if held:
            raise RuntimeError(f"V4.1 store: demoting chunks {held} held by a restore")
        for c in chunks:
            record = self.chunks[c]
            if record.pool is not Pool.CONVERSATION:
                raise RuntimeError(f"V4.1 store: demoting pinned chunk {c}")
            if record.chunk.tier is Tier.RAM:
                for e, times in self._listers.get(c, {}).items():
                    self._count(e, -1)
                    self._ram_listed[e] -= times
                    self._count(e, 1)
            record.chunk = replace_tier(record.chunk, Tier.DISK)
            if self._order is not None:
                del self._order.ram[c]
            self.ram[record.pool] -= record.nbytes
        if chunks:
            self._ops.append(DropOp(tuple(chunks), delete_files=False))
            self.writing.update(chunks)

    def written(self, chunks: Sequence[ChunkId]) -> None:
        """The files layer saw every worker's piece manifest of ``chunks``:
        Writing ends; the normal check runs on them from now on."""
        stray = [c for c in chunks if c not in self.writing]
        if stray:
            raise RuntimeError(f"V4.1 store: chunks {stray} are not being written")
        self.writing.difference_update(chunks)

    def take_dropped(self) -> tuple[EntryId, ...]:
        """Entries dropped since the last call (their manifests and token
        files are deleted by the files layer before anything else)."""
        dropped, self._dropped = tuple(self._dropped), []
        return dropped

    def queue_drop(self, chunks: Sequence[ChunkId]) -> None:
        """Chunks no entry lists (boot: unlisted chunk directories)."""
        for c in chunks:
            if c in self.chunks:
                raise ValueError(f"V4.1 store: chunk {c} is listed by an entry")
        self._ops.append(DropOp(tuple(chunks), delete_files=True))

    # -- boot ---------------------------------------------------------------
    def load(self, entry: Entry, tokens: bytes, spans: Mapping[ChunkId, tuple[int, int]],
             folders: Mapping[ChunkId, Pool], ram: bool = False) -> None:
        """An entry that passed the boot scan, oldest first (the load order is
        the LRU order). Its new chunks are DISK tier, or RAM tier for a pinned
        entry the boot plan loaded into worker RAM (``ram``)."""
        if len(tokens) != token_bytes(entry.prompt_end):
            raise ValueError(f"V4.1 store: {len(tokens)} token bytes for P {entry.prompt_end}")
        if ram and not isinstance(entry.kind, Pinned):
            raise ValueError("V4.1 store: only pinned entries load into RAM at boot")
        self.clock += 1
        g = self.geometry
        pool = pool_of(entry.kind)
        # Boot may find conversation references to a formerly pinned folder
        # without any corresponding pin. Keep the original first drop scan.
        if self._order is not None and Pool.PINNED in folders.values():
            self._order.check_ownership = True
        for c in (*entry.chunks, entry.head):
            record = self.chunks.get(c)
            if record is None:
                start, end = spans[c]
                span = entry.head_span(g.chunk) if c == entry.head else ChunkSpan(start, end)
                if (span.start, span.end) != (start, end):
                    raise ValueError(f"V4.1 store: head {c} listed as [{start}, {end})")
                nbytes = span_bytes(g, span)
                tier = Tier.RAM if ram else Tier.DISK
                chunk = Chunk(c, Position(start), Position(end), tier, folders[c])
                self.chunks[c] = _ChunkRecord(chunk, 1, self.clock, nbytes, folders[c])
                self.disk[folders[c]] += nbytes
                if ram:
                    self.ram[folders[c]] += nbytes
            else:
                if (record.chunk.start, record.chunk.end) != spans[c]:
                    raise ValueError(f"V4.1 store: chunk {c} listed with two spans")
                if pool is Pool.PINNED and record.pool is not Pool.PINNED:
                    raise ValueError(f"V4.1 store: pinned entry {entry.id} lists "
                                     f"conversation chunk {c}")
                record.refs += 1
                record.last_use = self.clock
        self._add_entry(entry, tokens, hashlib.sha256(tokens).digest())
        self.disk[pool] += token_bytes(entry.prompt_end)
        if isinstance(entry.kind, Pinned):
            if entry.kind.key in self.pins:
                raise ValueError(f"V4.1 store: two pinned entries for key {entry.kind.key}")
            self.pins[entry.kind.key] = entry.id

    def fit_disk_budget(self) -> tuple[EntryId, ...]:
        """Boot: drop the least recently used conversation entries until they
        fit the conversation disk budget (an operator may lower it). Pinned
        entries are never dropped here; a pinned pool over its budget is
        reported by the caller."""
        plan = self._plan_disk(0, frozenset())
        assert isinstance(plan, Evict)  # with nothing pinned every entry may go
        victims = [EntryId(e) for e in plan.victims]
        self._drop_entries(victims)
        return tuple(victims)

    def take_ops(self) -> tuple[StepOp, ...]:
        """This step's ops for SchedulerOutput, in the order they were made."""
        ops, self._ops = tuple(self._ops), []
        return ops

    # -- listing --------------------------------------------------
    def listing(self) -> list[dict]:
        out = []
        for e, r in self.entries.items():
            chunks = [self.chunks[c] for c in self.entry_chunks(e)]
            kind = r.entry.kind
            # H for a request that continues this entry (P + 1 tokens or more).
            at = (r.entry.prompt_end if isinstance(kind, Mark)
                  else self.restore_at(e, r.entry.prompt_end + 1, self.geometry.grain))
            out.append({
                "entry": e,
                "kind": kind_name(kind),
                "key": kind.key if isinstance(kind, Pinned) else None,
                "prompt_tokens": r.entry.prompt_end,
                "ram_bytes": sum(c.nbytes for c in chunks if c.chunk.tier is Tier.RAM),
                "disk_bytes": sum(c.nbytes for c in chunks) + token_bytes(r.entry.prompt_end),
                "tier": "ram" if all(c.chunk.tier is Tier.RAM for c in chunks)
                else "disk" if all(c.chunk.tier is Tier.DISK for c in chunks) else "mixed",
                "last_use": r.last_use,
                "restore_at": None if isinstance(at, NotRestorable) else int(at),
                "not_restorable": at.value if isinstance(at, NotRestorable) else None,
            })
        return out

    def entry_counts(self) -> dict[str, int]:
        """Kit 9Z: the number of entries by "<kind>/<tier>", the counts of
        listing()'s "kind" and "tier" fields (a key is present only while an
        entry has it), without walking the entries."""
        return dict(self._tier_counts)

    def _tier_key(self, entry_id: EntryId) -> str:
        """listing()'s kind and tier of the entry, from ``_ram_listed``."""
        entry = self.entries[entry_id].entry
        kind = kind_name(entry.kind)
        ram = self._ram_listed[entry_id]
        tier = ("ram" if ram == len(entry.chunks) + 1 else "disk" if ram == 0 else "mixed")
        return f"{kind}/{tier}"

    def _count(self, entry_id: EntryId, delta: int) -> None:
        key = self._tier_key(entry_id)
        n = self._tier_counts.get(key, 0) + delta
        if n < 0:
            raise RuntimeError(f"V4.1 store: {key} entries counted below zero")
        if n:
            self._tier_counts[key] = n
        else:
            del self._tier_counts[key]

    # -- records ------------------------------------------------------------
    def _add_chunk(self, start: int, end: int, nbytes: int, pool: Pool) -> Chunk:
        chunk = Chunk(ChunkId(self._new_id()), Position(start), Position(end), Tier.RAM, pool)
        self.chunks[chunk.id] = _ChunkRecord(chunk, 1, self.clock, nbytes, pool)
        self.ram[pool] += nbytes
        self.disk[pool] += nbytes
        return chunk

    def _add_entry(self, entry: Entry, tokens: bytes, digest: bytes) -> None:
        """``digest``: sha256 of ``tokens``."""
        key = (entry.prompt_end, digest)
        old = self.by_key.get(key)
        if old is not None and self.entries[old].tokens == tokens:
            # The same prompt saved again (a later turn that repeats it, or a
            # pin of a conversation's prompt): the newer entry replaces it.
            if isinstance(self.entries[old].entry.kind, Pinned):
                raise RuntimeError(f"V4.1 store: entry {entry.id} would replace pinned {old}")
            self._drop_entries([old])
        self.entries[entry.id] = _EntryRecord(entry, tokens, digest, self.clock)
        ram = 0
        for c in self.entry_chunks(entry.id):
            listers = self._listers.setdefault(c, {})
            listers[entry.id] = listers.get(entry.id, 0) + 1
            if self.chunks[c].chunk.tier is Tier.RAM:
                ram += 1
        self._ram_listed[entry.id] = ram
        self._count(entry.id, 1)
        if self._order is not None:
            self._order.touch(entry, self.chunks)
        self.by_key[key] = entry.id
        self.prompt_ends[entry.prompt_end] = self.prompt_ends.get(entry.prompt_end, 0) + 1

    def _drop_entries(self, victims: Sequence[EntryId]) -> None:
        gone = [c for e in victims for c in self._drop_entry(e)]
        if gone:
            self._ops.append(DropOp(tuple(gone), delete_files=True))
        if self._order is not None:
            if not self._order.check_ownership:
                return
            self._order.check_ownership = False
        if self._reown():
            if self._order is not None:
                self._order.reowned(self.chunks)
            self._fit_conversations()

    def _reown(self) -> bool:
        """Pinned-owned chunks no pinned entry lists any more (their entry
        went; conversations that inherited them keep them) move to the
        conversation pool. True if any moved."""
        listed = {c for r in self.entries.values() if isinstance(r.entry.kind, Pinned)
                  for c in (*r.entry.chunks, r.entry.head)}
        moved = False
        for c, record in self.chunks.items():
            if record.pool is Pool.PINNED and c not in listed:
                self.disk[Pool.PINNED] -= record.nbytes
                self.disk[Pool.CONVERSATION] += record.nbytes
                if record.chunk.tier is Tier.RAM:
                    self.ram[Pool.PINNED] -= record.nbytes
                    self.ram[Pool.CONVERSATION] += record.nbytes
                record.pool = Pool.CONVERSATION
                moved = True
        return moved

    def _fit_conversations(self) -> None:
        disk = self._plan_disk(0, frozenset())
        assert isinstance(disk, Evict)
        if disk.victims:
            gone = [c for e in disk.victims for c in self._drop_entry(EntryId(e))]
            if gone:
                self._ops.append(DropOp(tuple(gone), delete_files=True))
        ram = self._plan_ram(0, frozenset())
        assert isinstance(ram, Evict)
        self._demote([ChunkId(c) for c in ram.victims if c in self.chunks])

    def _drop_entry(self, entry_id: EntryId) -> tuple[ChunkId, ...]:
        """Remove the entry; returns its chunks that no entry lists any more
        (the caller emits one DropOp with deletion for them)."""
        self._count(entry_id, -1)
        record = self.entries.pop(entry_id)
        del self._ram_listed[entry_id]
        self._dropped.append(entry_id)
        entry = record.entry
        if self._order is not None:
            if isinstance(entry.kind, Pinned):
                self._order.check_ownership = True
            else:
                del self._order.disk[entry_id]
        for c in {*entry.chunks, entry.head}:
            listers = self._listers[c]
            del listers[entry_id]
            if not listers:
                del self._listers[c]
        if isinstance(entry.kind, Pinned) and self.pins.get(entry.kind.key) == entry_id:
            del self.pins[entry.kind.key]
        if self.by_key.get((entry.prompt_end, record.digest)) == entry_id:
            del self.by_key[(entry.prompt_end, record.digest)]
        self.prompt_ends[entry.prompt_end] -= 1
        if not self.prompt_ends[entry.prompt_end]:
            del self.prompt_ends[entry.prompt_end]
        self.disk[pool_of(entry.kind)] -= token_bytes(entry.prompt_end)
        gone = []
        for c in (*entry.chunks, entry.head):
            chunk = self.chunks[c]
            chunk.refs -= 1
            if chunk.refs == 0:
                del self.chunks[c]
                if self._order is not None:
                    self._order.ram.pop(c, None)
                # A chunk another entry still lists stays Writing for that entry.
                self.writing.discard(c)
                if c in self._held:
                    # A RestoreOp in flight reads it: kept (and counted) until
                    # its hold is released, then dropped (release).
                    self.orphans[c] = chunk
                    continue
                self.disk[chunk.pool] -= chunk.nbytes
                if chunk.chunk.tier is Tier.RAM:
                    self.ram[chunk.pool] -= chunk.nbytes
                gone.append(c)
        for slot, base in enumerate(self.bases):
            if base is not None and base[0] == entry_id:
                self.bases[slot] = None
        return tuple(gone)


def replace_tier(chunk: Chunk, tier: Tier) -> Chunk:
    return Chunk(chunk.id, chunk.start, chunk.end, tier, chunk.folder)
