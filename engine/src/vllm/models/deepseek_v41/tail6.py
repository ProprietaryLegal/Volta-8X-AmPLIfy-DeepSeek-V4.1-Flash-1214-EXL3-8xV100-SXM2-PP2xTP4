# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_TAIL6: two steps of the drafter at the end of a round, one launch each in place of some thirty-five.

The keys a round of at most six tokens leaves in the drafter's caches: the model projects the residual of three target
layers, normalises it, and projects that once more for each of its own three layers. The factor the first norm takes out
of a row is taken out again by the norm of the keys, so one matrix a layer does both projections: ``merge``, once at
load, eight bits a weight. A key then carries 0.9 % of noise more than today, where the FP8 round trip that follows adds
2.7 % (measured on the 1214 weights). And the draft rows' embedding, read from the
cards that hold it (kernels/v41tail6/tail6.cu). Prompt chunks keep the model's launches.

Only the drafter's guesses depend on any of this, and the target checks each guess: a greedy answer cannot change, and a
sampled one (VLLM_V41_MAX_COUPLING) becomes another draw from the same distribution. How many guesses are kept can change,
and is what a comparison has to count.

VLLM_V41_BOOKS6 puts what lay in front of that launch into it: the count of rejected tokens, the request's state after the
round, the drafter's inputs with their positions and slots. Same values as the runner's own three launches (input_batch.py
and spec_decode/dflash/speculator.py), one request, one draft block of five, no context parallelism.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import torch
from torch import Tensor, nn

from vllm.logger import init_logger
from vllm.models.deepseek_v41.draft_pack import DENSE_K, lane_columns

logger = init_logger(__name__)
KNOB: Final = "VLLM_V41_TAIL6"
BOOKS: Final = "VLLM_V41_BOOKS6"
ROWS: Final = 6
DRAFT_ROWS: Final = 5
CARDS: Final = 4
LAYERS: Final = 3
TAPS: Final = 3
WIDTH: Final = 5120
KEY: Final = 512
_LIBRARY: Final = Path(__file__).parents[2] / "model_executor" / "kernels" / "v41tail6.so"
_P, _I, _L = ct.c_void_p, ct.c_int, ct.c_int64


class _Context(ct.Structure):
    _fields_ = [
        ("tap", _P * TAPS), ("code", _P), ("unit", _P), ("norm", _P * LAYERS), ("positions", _P), ("slot", _P * LAYERS), ("rope", _P),
        ("cache", _P * LAYERS), ("sums", _P), ("arrived", _P), ("stride", _L * LAYERS), ("length", _L), ("block", _I * LAYERS),
        ("rows", _I), ("wide", _I),
    ]  # fmt: skip


class _Books(ct.Structure):
    _fields_ = [
        ("tokens", _P), ("kept", _P), ("table", _P * LAYERS), ("map", _P * LAYERS), ("rejected", _P), ("last", _P), ("total", _P), ("all", _P),
        ("bins", _P), ("computed", _P), ("ids", _P), ("at", _P), ("predicted", _P), ("ends", _P), ("length", _I * LAYERS), ("noise", _I), ("most", _I),
    ]  # fmt: skip


class _Embed(ct.Structure):
    _fields_ = [("ids", _P), ("table", _P * CARDS), ("out", _P), ("vocab", _L), ("tokens", _I), ("per_card", _I), ("wide", _I)]


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    for name, kind in (("context", _Context), ("embed", _Embed)):
        getattr(lib, f"tail6_{name}").argtypes = [ct.POINTER(kind), _P]
    lib.tail6_books.argtypes = [ct.POINTER(_Context), ct.POINTER(_Books), _P]
    lib.tail6_share.argtypes = [_P, _P]
    return lib


@dataclass(frozen=True)
class Merged:
    """M = wkv diag(main_norm) main_proj of the three draft layers: ``unit`` times (``code`` - 128)."""

    code: Tensor  # [LAYERS, TAPS, KEY / 32, WIDTH / 16, 32, 16] uint8, the kernel's order
    unit: Tensor  # [LAYERS, TAPS, KEY]


def fp8_values(weight: Tensor, scale: Tensor) -> Tensor:
    """[N, K] E4M3 bytes with an UE8M0 scale for each 32 x 32 to FP32."""
    values = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().to(weight.device)
    power = torch.exp2(torch.arange(256, dtype=torch.float32) - 127).to(weight.device)
    blocks = power[scale.view(torch.uint8).long()]
    return values[weight.view(torch.uint8).long()] * blocks.repeat_interleave(32, 0).repeat_interleave(32, 1)


def merge(main_proj: tuple[Tensor, Tensor], main_norm: Tensor, wkv: Sequence[tuple[Tensor, Tensor]]) -> Merged:
    """Each matrix as its FP8 bytes and block scales. The same on every card: one library, one order of sums."""
    if len(wkv) != LAYERS or main_proj[0].shape != (WIDTH, TAPS * WIDTH) or any(w[0].shape != (KEY, WIDTH) for w in wkv):
        raise ValueError(f"{KNOB}: main_proj {tuple(main_proj[0].shape)}, wkv {[tuple(w[0].shape) for w in wkv]}")
    order = torch.tensor(DENSE_K, device=main_norm.device)
    lanes = lane_columns(main_norm.device)
    codes: list[list[Tensor]] = [[] for _ in wkv]
    units: list[list[Tensor]] = [[] for _ in wkv]
    left = [fp8_values(*w) * main_norm.float() for w in wkv]
    for tap in range(TAPS):
        first = tap * WIDTH
        right = fp8_values(main_proj[0][:, first : first + WIDTH], main_proj[1][:, first // 32 : (first + WIDTH) // 32])
        for layer, w in enumerate(left):
            product = w @ right
            unit = product.abs().amax(1).clamp(min=1e-30) / 127
            code = ((product / unit[:, None]).round() + 128).to(torch.uint8)
            tiles = code.view(KEY // 32, 32, WIDTH // 16, 16)
            codes[layer].append(tiles[:, lanes][..., order].transpose(1, 2))
            units[layer].append(unit)
    return Merged(torch.stack([torch.stack(c) for c in codes]).contiguous(), torch.stack([torch.stack(u) for u in units]))


def _at(t: Tensor, shape: tuple[int, ...], dtype: torch.dtype | tuple[torch.dtype, ...], device: torch.device, align: int = 1) -> int:
    kinds = dtype if isinstance(dtype, tuple) else (dtype,)
    if t.shape != shape or t.dtype not in kinds or t.device != device or not t.is_contiguous() or t.data_ptr() % align:
        raise ValueError(f"{KNOB} needs contiguous {shape} {kinds} on {device}, got {tuple(t.shape)} {t.dtype} on {t.device}")
    return t.data_ptr()


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


class Tail6:
    """One card's side. ``tables``: every card's rows of the embedding as this card sees them."""

    def __init__(
        self, lib: ct.CDLL, merged: Merged, norms: Sequence[Tensor], rope: Tensor, table: Tensor, tables: Sequence[int], rank: int,
        stream: Callable[[], int | None] = _stream,
    ) -> None:  # fmt: skip
        on = self.device = merged.code.device
        if len(set(tables)) != CARDS or tables[rank] != table.data_ptr() or any(p % 16 for p in tables):
            raise ValueError(f"{KNOB} needs four cards' aligned rows of the embedding, this card's own among them")
        self.lib, self.merged, self.norms, self.rope, self.table, self.rank, self.stream = lib, merged, list(norms), rope, table, rank, stream
        self.tables = (_P * CARDS)(*tables)
        self.code = _at(merged.code, (LAYERS, TAPS, KEY // 32, WIDTH // 16, 32, 16), torch.uint8, on, 16)
        self.unit = _at(merged.unit, (LAYERS, TAPS, KEY), torch.float32, on, 8)
        self.norm = (_P * LAYERS)(*(_at(n, (KEY,), torch.float32, on) for n in self.norms))
        self.length = len(rope) - 1  # its last row: the frequencies
        self.turns = _at(rope, (self.length + 1, 64), torch.float32, on)
        self.sums = torch.zeros(LAYERS, TAPS, ROWS, KEY, dtype=torch.float32, device=on)
        self.arrived = torch.zeros(LAYERS, dtype=torch.int32, device=on)

    def _launch(self, name: str, args: ct.Structure) -> None:
        code = getattr(self.lib, f"tail6_{name}")(ct.byref(args), self.stream())
        if code:
            raise RuntimeError(f"{KNOB}: {name} failed with CUDA {code}")

    def context(self, taps: Sequence[Tensor], positions: Tensor, slots: Sequence[Tensor], caches: Sequence[Tensor]) -> None:
        """combine_hidden_states and precompute_and_store_context_kv for a round. A negative slot: the row leaves no key."""
        n, on = positions.numel(), self.device
        if not 0 < n <= ROWS or not len(taps) == TAPS == len(slots) == len(caches):
            raise ValueError(f"{KNOB}: {n} rows, {len(taps)} taps, {len(slots)} slot maps, {len(caches)} caches")
        for cache in caches:
            if cache.ndim != 3 or cache.shape[2] != KEY or cache.stride(1) != KEY or cache.dtype != torch.float16 or cache.device != on:
                raise ValueError(f"{KNOB}: a draft cache of {tuple(cache.shape)} {cache.dtype} on {cache.device}")
        self._launch("context", _Context(
            tap=(_P * TAPS)(*(_at(t, (n, WIDTH), torch.float16, on, 16) for t in taps)), code=self.code, unit=self.unit, norm=self.norm,
            positions=_at(positions, (n,), (torch.int32, torch.int64), on), slot=(_P * LAYERS)(*(_at(s, (n,), torch.int64, on) for s in slots)),
            rope=self.turns, cache=(_P * LAYERS)(*(c.data_ptr() for c in caches)), sums=self.sums.data_ptr(), arrived=self.arrived.data_ptr(),
            stride=(_L * LAYERS)(*(c.stride(0) for c in caches)), length=self.length, block=(_I * LAYERS)(*(c.shape[1] for c in caches)),
            rows=n, wide=positions.dtype == torch.int64,
        ))  # fmt: skip

    def embed(self, ids: Tensor) -> Tensor:
        """The draft rows' embeddings, [5, 5120] FP16."""
        if self.table.data_ptr() != self.tables[self.rank]:
            raise RuntimeError(f"{KNOB}: the embedding has moved since the cards exchanged its address")
        out = torch.empty(DRAFT_ROWS, WIDTH, dtype=torch.float16, device=self.device)
        per_card = self.table.shape[0]
        self._launch("embed", _Embed(
            ids=_at(ids, (DRAFT_ROWS,), (torch.int32, torch.int64), self.device), table=self.tables, out=out.data_ptr(), vocab=per_card * CARDS,
            tokens=DRAFT_ROWS, per_card=per_card, wide=ids.dtype == torch.int64,
        ))  # fmt: skip
        return out


@dataclass(frozen=True)
class Books:
    """Where a round of one request is written down. What the runner keeps for every request has its slots first."""

    tables: Sequence[Tensor]  # by draft layer: [batch, blocks] int32, the step's block table
    maps: Sequence[Tensor]  # by draft layer: [5 or more] int64, the draft rows' slots
    last: Tensor  # [slots, 1] int64
    total: Tensor  # [slots] int32
    all: Tensor  # [slots, tokens] int32
    bins: Tensor  # [slots, vocabulary] int32
    computed: Tensor  # [slots] int32
    ids: Tensor  # [5 or more] int32
    at: Tensor  # [5 or more] int64
    predicted: Tensor  # [5 or more] int64
    ends: Tensor  # [1 or more] int32
    noise: int
    most: int  # positions a request may have


class Books6:
    """Tail6.context with the books, for the drafter's three ``caches``. Holds the addresses: nothing here may move."""

    def __init__(self, tail: Tail6, books: Books, caches: Sequence[Tensor]) -> None:
        i32, i64 = torch.int32, torch.int64
        kinds = {"last": i64, "total": i32, "all": i32, "bins": i32, "computed": i32, "ids": i32, "at": i64, "predicted": i64, "ends": i32}
        wrong = [n for n, kind in kinds.items() if (t := getattr(books, n)).dtype != kind or not t.is_contiguous()]
        wrong += [n for n in ("ids", "at", "predicted") if len(getattr(books, n)) < DRAFT_ROWS]
        wrong += [n for n, ts, kind in (("tables", books.tables, i32), ("maps", books.maps, i64)) if len(ts) != LAYERS or any(t.dtype != kind for t in ts)]
        if wrong or len({len(getattr(books, n)) for n in ("last", "total", "all", "bins", "computed")}) != 1 or any(len(m) < DRAFT_ROWS for m in books.maps):
            raise ValueError(f"{BOOKS}: the books do not have the runner's shapes and types: {wrong}")
        if len(caches) != LAYERS or any(c.ndim != 3 or c.shape[2] != KEY or c.stride(1) != KEY or c.dtype != torch.float16 for c in caches):
            raise ValueError(f"{BOOKS}: draft caches of {[tuple(c.shape) for c in caches]}")
        self.tail, self.books, self.caches, self.slots = tail, books, list(caches), len(books.total)
        self._context = _Context(
            code=tail.code, unit=tail.unit, norm=tail.norm, rope=tail.turns, cache=(_P * LAYERS)(*(c.data_ptr() for c in caches)),
            sums=tail.sums.data_ptr(), arrived=tail.arrived.data_ptr(), stride=(_L * LAYERS)(*(c.stride(0) for c in caches)), length=tail.length,
            block=(_I * LAYERS)(*(c.shape[1] for c in caches)),
        )  # fmt: skip
        self._books = _Books(
            table=(_P * LAYERS)(*(t.data_ptr() for t in books.tables)), map=(_P * LAYERS)(*(m.data_ptr() for m in books.maps)),
            ids=books.ids.data_ptr(), at=books.at.data_ptr(), predicted=books.predicted.data_ptr(),
            ends=books.ends.data_ptr(), length=(_I * LAYERS)(*(t.shape[1] for t in books.tables)), noise=books.noise, most=books.most,
        )  # fmt: skip

    def __call__(self, taps: Sequence[Tensor], positions: Tensor, tokens: Tensor, kept: Tensor, rejected: Tensor, slot: int) -> None:
        """Right behind the choice of a round's tokens: ``kept`` of [1, width] ``tokens`` were written after ``positions``, by request ``slot``; ``rejected`` takes the rest."""
        n, on, a, b = positions.numel(), self.tail.device, self._context, self._books
        if not 0 < n <= ROWS or len(taps) != TAPS or not 0 <= slot < self.slots or tokens.numel() < n or tokens.dtype != torch.int64:
            raise ValueError(f"{BOOKS}: {n} rows, {len(taps)} taps, slot {slot} of {self.slots}, tokens {tuple(tokens.shape)} {tokens.dtype}")
        for i, tap in enumerate(taps):
            a.tap[i] = _at(tap, (n, WIDTH), torch.float16, on, 16)
        a.positions, a.wide, a.rows = _at(positions, (n,), (torch.int32, torch.int64), on), positions.dtype == torch.int64, n
        b.tokens, b.kept, b.rejected = tokens.data_ptr(), _at(kept, (1,), torch.int32, on), _at(rejected, (1,), torch.int32, on)
        for name in ("last", "total", "all", "bins", "computed"):
            kind = getattr(self.books, name)
            setattr(b, name, kind.data_ptr() + slot * kind.stride(0) * kind.element_size())
        if code := self.tail.lib.tail6_books(ct.byref(a), ct.byref(b), self.tail.stream()):
            raise RuntimeError(f"{BOOKS}: failed with CUDA {code}")


def build(model: nn.Module, library: Path = _LIBRARY) -> Tail6:
    """Collective: once per worker of the last stage, after the weights and the target's embedding are in place."""
    from vllm.distributed import get_tp_group
    from vllm.models.deepseek_v41.open6 import embedding_tables

    group = get_tp_group()
    if group.world_size != CARDS or torch.cuda.get_device_capability() != (7, 0):
        raise ValueError(f"{KNOB} needs four SM70 cards in one tensor-parallel group")
    if hashlib.sha256(library.read_bytes()).hexdigest() != library.with_suffix(".sha256").read_text().split()[0]:
        raise RuntimeError(f"{KNOB} library digest mismatch at {library}")
    lib = load(library)
    attention = [layer.attn for layer in model.layers]
    merged = merge(_bytes(model.main_proj), model.main_norm.weight.data, [_bytes(a.wkv) for a in attention])
    every: list[int | None] = [None] * CARDS
    torch.distributed.all_gather_object(every, zlib.crc32(merged.code.cpu().numpy()), group=group.cpu_group)
    if len(set(every)) != 1:  # the cards would draft from different keys
        raise RuntimeError(f"{KNOB}: the cards merged the context's matrices differently: {every}")
    table, tables = embedding_tables(group, model.embed_tokens, lib.tail6_share)
    tail = Tail6(lib, merged, [a.kv_norm.weight.data for a in attention], model.rope, table, tables, group.rank_in_group)
    torch.cuda.empty_cache()  # the merge's FP32 matrices
    logger.info("%s=1 active (rank %d): a round's draft context in one launch from %d MiB, the draft rows' embedding in one",
                KNOB, group.rank_in_group, merged.code.numel() >> 20)  # fmt: skip
    return tail


def _bytes(linear: nn.Module) -> tuple[Tensor, Tensor]:
    return linear.weight.data, linear.weight_scale_inv.data
