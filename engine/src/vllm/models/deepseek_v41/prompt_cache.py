# SPDX-License-Identifier: Apache-2.0
"""Prompt weight cache. One immutable target per worker, eager reads only.

A single driver allocation borrows only bytes already unmapped from KV.
Any physical KV growth first revokes the whole loan. No graph refers to
these addresses. Rebuild lazily from resident segment banks on the next
full read. The quantized decode banks are never modified.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.model_executor.kernels import v41_few_rows

from . import unpack16

if TYPE_CHECKING:
    from .kv_store import V41PackedKV


class Mode(Enum):
    OFF = "0"
    RESTORE = "1"
    PAIRS = "2"
    ALL = "3"
    # ALL, and where the wq_b and wo_b of all layers do not fit, as many as do.
    FILL = "4"


_MIB = 1 << 20
MODE = Mode(envs.VLLM_V41_PROMPT_CACHE)
ENABLED = MODE is not Mode.OFF
# wq_b and wo_b that are not kept ready: unpacked for the one multiply.
UNPACK = envs.VLLM_V41_PROMPT_UNPACK
if UNPACK and MODE in (Mode.RESTORE, Mode.PAIRS):
    raise ValueError("VLLM_V41_PROMPT_UNPACK=1 goes with VLLM_V41_PROMPT_CACHE=0, 3 or 4")
# The shared expert's gate and up as one FP16 matrix also at the row counts where
# torch.mm is not exact, and unpacked for the one multiply where it is not kept.
JOINED_BLAS = envs.VLLM_V41_JOINED_BLAS
# wq_a and wkv as one FP16 matrix, unpacked for the one multiply.
QKV_BLAS = envs.VLLM_V41_QKV_BLAS
if QKV_BLAS and not unpack16.ENABLED:
    raise ValueError("VLLM_V41_QKV_BLAS=1 requires VLLM_V41_UNPACK16=1")
# The rooms a prompt step's dense multiplies work in, unpacked matrices and the packed
# multiply's restored form, last for one call each and lie idle at no other moment.
CALL_ROOMS = envs.VLLM_V41_CALL_ROOMS
if CALL_ROOMS and not unpack16.ENABLED:
    raise ValueError("VLLM_V41_CALL_ROOMS=1 requires VLLM_V41_UNPACK16=1")
if CALL_ROOMS and MODE in (Mode.RESTORE, Mode.PAIRS):
    raise ValueError("VLLM_V41_CALL_ROOMS=1 goes with VLLM_V41_PROMPT_CACHE=0, 3 or 4")
_BY_KIND = (Mode.ALL, Mode.FILL)
_PAIR_SHAPES = frozenset(((1280, 8192, 1), (2048, 5120, 1)))


class Half(Enum):
    """The FP16 matrices of modes ALL and FILL, borrowed kind by kind."""

    PAIRS = "wq_b and wo_b"
    JOINED = "the shared expert's gate and up, one matrix"
    ENGRAM = "the Engram projections"


@dataclass(frozen=True)
class _Exact:
    """Where one torch.mm gives the bytes of today's packed multiply."""

    kind: Half
    rows: tuple[tuple[int, int], ...]
    # The packed bytes do not depend on the row count, so a chunk may be padded
    # with zero rows up to the next exact count while that is still faster.
    stretch: float

    def count(self, rows: int) -> int | None:
        """The exact row count to run ``rows`` at, or None: run packed."""
        for first, last in self.rows:
            if rows <= last:
                n = max(first, rows)
                return n if rows > 64 and n <= rows * self.stretch else None
        return None

    def multiply(
        self, rows: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
    ) -> None:
        have = rows.shape[0]
        n = self.count(have)
        if n is None:
            raise RuntimeError(f"No exact FP16 multiply at {have} rows")
        if n == have:
            torch.mm(rows, weight, out=out)
            return
        padded = rows.new_zeros((n, rows.shape[1]))
        padded[:have].copy_(rows)
        out.copy_(torch.mm(padded, weight)[:have])


# MEASURED on V100s at every row count from 65 to 4,096 with real
# 1214 weights: the same ranges in two layers and in every rank's share tried
# (cuBLAS picks its order of sums from the shape alone). gate and up are equal
# only as one 1,152-column matrix; apart they differ at every count.
_JOINED = _Exact(Half.JOINED, ((1665, 2176), (3713, 4096)), 2.0)
_EXACT = {
    (1280, 8192, 1): _Exact(Half.PAIRS, ((65, 896), (937, 2560), (2985, 4096)), 1.25),
    (2048, 5120, 1): _Exact(
        Half.PAIRS,
        ((65, 512), (641, 896), (937, 1024), (1217, 2560), (2985, 4096)),
        1.25,
    ),
    (6144, 6400, 1): _Exact(
        Half.ENGRAM,
        (
            (257, 384),
            (641, 768),
            (1025, 1152),
            (1409, 1536),
            (1793, 2048),
            (2177, 2432),
            (2561, 2816),
            (3073, 3200),
            (3457, 3584),
            (3841, 4096),
        ),
        1.25,
    ),
}
# ms of a full chunk each layer (or Engram) saves, to pick what fits.
_SAVES = {Half.PAIRS: 1.1, Half.JOINED: 1.7, Half.ENGRAM: 2.8}
_KIND_MIB = {Half.PAIRS: 40.0, Half.JOINED: 11.25, Half.ENGRAM: 75.0}
_SHARED_K, _SHARED_N = 5120, 576


def choose(
    layers: int, engrams: int, unused: int
) -> tuple[frozenset[Half], int]:
    """The kinds worth most time for a stage of ``layers`` layers that applies
    ``engrams`` Engrams, whose matrices fit ``unused`` bytes, and the bytes to
    borrow (whole 2 MiB pages)."""
    count = {Half.PAIRS: layers, Half.JOINED: layers}
    if engrams:
        count[Half.ENGRAM] = engrams
    best: tuple[float, frozenset[Half], int] = (0.0, frozenset(), 0)
    for n in range(1, len(count) + 1):
        for kinds in combinations(count, n):
            mib = sum(count[k] * _KIND_MIB[k] for k in kinds)
            size = math.ceil(mib / 2) * 2 * _MIB
            saved = sum(count[k] * _SAVES[k] for k in kinds)
            if size <= unused and saved > best[0]:
                best = (saved, frozenset(kinds), size)
    return best[1], best[2]


# One wq_b (1,280 x 8,192) or wo_b (2,048 x 5,120) in FP16.
_SINGLE_MIB = 20
# What FILL leaves to the chats, so that their answers do not take the loan back
# every few turns: on eight cards some 120,000 tokens of the first stage's rows.
_SPARE_MIB = 64


def fill(layers: int, engrams: int, unused: int) -> tuple[frozenset[Half], int, int]:
    """``choose``, then single wq_b and wo_b matrices in what it leaves: the
    whole kinds, how many single matrices, and the bytes to borrow."""
    kinds, size = choose(layers, engrams, unused)
    if Half.PAIRS in kinds:
        return kinds, 0, size
    room = (unused - size) // _MIB - _SPARE_MIB
    singles = min(max(0, room // _SINGLE_MIB), 2 * layers)
    return kinds, singles, size + singles * _SINGLE_MIB * _MIB


# TP4: Q8 wq_a and wkv, Q5 wq_b, wo_b, gate/up and Engram.
_PACKED = frozenset(
    (
        (5120, 1280, 4),
        (5120, 512, 4),
        (1280, 8192, 1),
        (2048, 5120, 1),
        (5120, 576, 1),
        (6144, 6400, 1),
    )
)
# Per block 45.0625 MiB, plus two 28.125 MiB Engram projections on the first stage.
_MIB_BY_SOURCES = {(2, 8): 688, (14, 20): 632, (20,): 542}


@dataclass(frozen=True)
class _Entry:
    # Keep all source addresses live until release, including the high plane.
    source: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    stream: int
    value: tuple[torch.Tensor, ...]
    filled: torch.cuda.Event | None = None


class _Loan:
    def __init__(
        self,
        store: V41PackedKV,
        size: int,
        kinds: frozenset[Half] = frozenset(),
        singles: int = 0,
    ) -> None:
        from vllm.model_executor.layers.quantization.gguf_shared_prefill import (
            _DeviceView,
        )

        from .kv_pages import _Mapping

        self.owner = store
        self.kinds = kinds
        self.singles = singles
        self.mapping = _Mapping(store.device, size, size)
        self.mapping.grow(size)
        view = _DeviceView(self.mapping.base, (size,), "|u1")
        self.arena = torch.as_tensor(view, device=store.device)
        if self.arena.data_ptr() != self.mapping.base:
            raise RuntimeError("Dense loan must be a zero-copy view")
        self.offset = 0
        self.entries: dict[int, _Entry] = {}
        self.hits = 0

    def holds(self, kind: Half, codes: torch.Tensor) -> bool:
        """Whether this matrix has a place here. The single places go to the
        wq_b and wo_b that come first, which keep them while the loan lasts."""
        if kind in self.kinds or codes.data_ptr() in self.entries:
            return True
        if kind is not Half.PAIRS or self.singles == 0:
            return False
        self.singles -= 1
        return True

    def take(self, like: torch.Tensor) -> torch.Tensor:
        return (
            self.reserve(like.numel() * like.element_size())
            .view(like.dtype)
            .view(like.shape)
        )

    def reserve(self, size: int) -> torch.Tensor:
        start = self.offset
        self.offset += size
        if self.offset > self.arena.numel() or start % 256:
            raise RuntimeError("Dense cache admission and restored layout disagree")
        return self.arena[start : self.offset]

    def get(
        self,
        codes: torch.Tensor,
        high: torch.Tensor,
        scales: torch.Tensor,
        fmt: int,
        k: int,
        n: int,
        weight: torch.Tensor | None,
        stats: torch.Tensor | None,
        half: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        key = codes.data_ptr()
        stream = int(torch.cuda.current_stream(codes.device).cuda_stream)
        entry = self.entries.get(key)
        if entry is not None:
            if (
                entry.stream != stream
                or high.data_ptr() != entry.source[1].data_ptr()
                or scales.data_ptr() != entry.source[2].data_ptr()
            ):
                raise RuntimeError("Dense projection stream or source changed")
            self.hits += 1
            return entry.value
        value: tuple[torch.Tensor, ...]
        if not half:
            assert weight is not None and stats is not None
            weight, stats = self.take(weight), self.take(stats)
            torch.ops._C.gguf_dense_restore_canonical_sm70_out(
                weight, stats, codes, high, scales, fmt, k, n
            )
            value = (weight, stats)
        else:
            restored = self.reserve(k * n * 2).view(torch.float16).view(k, n)
            _unpack(restored, (codes, high, scales), fmt, weight, stats)
            value = (restored,)
        self.entries[key] = _Entry((codes, high, scales), stream, value)
        return value

    def joined(self, gate: torch.nn.Module, up: torch.nn.Module) -> torch.Tensor:
        """[5120, 1152] FP16: the gate's columns, then the up projection's."""
        parts = _shared_parts(gate, up)
        key = parts[0][0].data_ptr()
        stream = torch.cuda.current_stream(parts[0][0].device)
        entry = self.entries.get(key)
        if entry is not None:
            if entry.stream != int(stream.cuda_stream):
                assert entry.filled is not None
                entry.filled.wait(stream)
            self.hits += 1
            return entry.value[0]
        k, n = _SHARED_K, _SHARED_N
        joined = self.reserve(k * 2 * n * 2).view(torch.float16).view(k, 2 * n)
        _unpack_joined(parts, joined)
        self.entries[key] = _Entry(
            parts[0], int(stream.cuda_stream), (joined,), stream.record_event()
        )
        return joined


_Planes = tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # codes, high, scales


def _unpack(
    out: torch.Tensor, planes: _Planes, fmt: int, weight: torch.Tensor | None, stats: torch.Tensor | None
) -> None:
    """A resident Q5 matrix to FP16 in ``out``; ``weight`` and ``stats`` are the
    two-pass way's workspace."""
    if unpack16.ENABLED:
        unpack16.unpack(out, (planes,), fmt)
        return
    assert weight is not None and stats is not None
    k, n = out.shape
    torch.ops._C.gguf_dense_restore_canonical_sm70_out(
        weight, stats, *planes, fmt, k, n
    )
    torch.ops._C.gguf_affine_dequantize_sm70_out(out, weight, stats, 5, 32)


def _shared_parts(gate: torch.nn.Module, up: torch.nn.Module) -> list[_Planes]:
    parts = []
    for module in (gate, up):
        (p,) = module.gguf_tm_projections
        shape = tuple(p.kernel.config.partition_weight_shape)
        if shape != (_SHARED_K, _SHARED_N) or p.segment_format != 1:
            raise RuntimeError(f"V4.1 shared expert {shape} is not Q5 5120 x 576")
        parts.append((p.codes, p.segment_high, p.stats))
    return parts


def _unpack_joined(parts: list[_Planes], joined: torch.Tensor) -> None:
    if unpack16.ENABLED:
        unpack16.unpack(joined, parts, 1)
        return
    from vllm.model_executor.layers.quantization.gguf_dense_hmma import workspace

    k, n = _SHARED_K, _SHARED_N
    scratch = workspace(joined.device, False)
    weight = scratch["weight"][: k * n // 2].view(torch.int32).view(k, -1)
    stats = scratch["stats"][: k // 32 * n * 8].view(torch.int64).view(k // 32, n)
    half = torch.empty((k, n), dtype=torch.float16, device=joined.device)
    for i, (codes, high, scales) in enumerate(parts):
        torch.ops._C.gguf_dense_restore_canonical_sm70_out(
            weight, stats, codes, high, scales, 1, k, n
        )
        torch.ops._C.gguf_affine_dequantize_sm70_out(half, weight, stats, 5, 32)
        joined[:, i * n : (i + 1) * n].copy_(half)


_loan: _Loan | None = None


class Guest:
    """Unused chat pages lent for something else than these matrices, one at a time (VLLM_V41_READ_HALF).
    The loan above and the guest together never take more than the chats leave."""

    def __init__(self, store: V41PackedKV, size: int) -> None:
        from .kv_pages import _Mapping

        self.owner = store
        self.mapping = _Mapping(store.device, size, size)
        self.mapping.grow(size)

    def view(self, at: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """The bytes from ``at`` on as a tensor. Its shape may reach past the guest's end, as a chat's
        tables reach past their mapped rows: whoever asks must touch no row that is not there."""
        from vllm.model_executor.layers.quantization.gguf_shared_prefill import (
            _DeviceView,
        )

        if not 0 <= at < self.mapping.mapped or at % 256:
            raise ValueError(f"No place {at} in a guest of {self.mapping.mapped} bytes")
        width = torch.empty(0, dtype=dtype).element_size()
        flat = (*shape[:-1], shape[-1] * width)
        view = torch.as_tensor(
            _DeviceView(self.mapping.base + at, flat, "|u1"), device=self.owner.device
        )
        return view.view(dtype)


_guest: Guest | None = None
_grants = 0
_returns = 0
_peak_bytes = 0
_returned_hits = 0


def loan_stats() -> dict[str, int]:
    """Host counters for this worker, sampled outside the timed request."""
    return dict(
        grants=_grants,
        returns=_returns,
        peak_bytes=_peak_bytes,
        resident_bytes=resident(),
        hits=_returned_hits + hits(),
    )


def resident() -> int:
    """Bytes of the chats' unused pages in use here, by the loan and by a guest."""
    return _borrowed() + (0 if _guest is None else _guest.mapping.mapped)


def _borrowed() -> int:
    return 0 if _loan is None else _loan.mapping.mapped


def hits() -> int:
    return 0 if _loan is None else _loan.hits


def wants(tokens: int) -> bool:
    """Whether a prompt chunk of this length uses a borrowed matrix."""
    return tokens > 64 if MODE in _BY_KIND else tokens in (4092, 4096)


def _unused(store: V41PackedKV) -> int:
    return sum(
        t.mapping.size - t.mapping.mapped
        for slot in store.loan_slots
        for t in slot.tables
    )


def fits(growth: int) -> bool:
    """Whether the loan can stay while the KV maps ``growth`` more bytes: KV
    and loan together never exceed the KV's own full size."""
    lender = _loan or _guest
    return (
        lender is not None
        and MODE in _BY_KIND
        and _unused(lender.owner) - growth >= resident()
    )


def guest() -> Guest | None:
    return _guest


def guest_room(store: V41PackedKV) -> int:
    """The most a guest could have, the loan given back for it."""
    if not ENABLED or not store.paged or store._warm_slots or _guest is not None:
        return 0
    return _unused(store)


def lend(store: V41PackedKV, size: int) -> Guest:
    """Pages for a guest. The loan goes back first where both do not fit; the next chunk that wants
    one borrows again, out of what the guest leaves."""
    global _guest, _peak_bytes
    free = guest_room(store)
    if size > free:
        raise RuntimeError(f"A guest of {size} bytes, the chats leave {free}")
    if _borrowed() + size > free:
        give_back()
    _guest = Guest(store, size)
    _peak_bytes = max(_peak_bytes, resident())
    return _guest


def take_back() -> None:
    """The guest's pages. close synchronizes the whole card first."""
    global _guest
    if _guest is not None:
        _guest.mapping.close()
        _guest = None


def borrow(store: V41PackedKV, layers: int, engrams: int) -> None:
    global _loan, _grants, _peak_bytes
    if not ENABLED or not store.paged or torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prompt weight loans require eager execution and paged KV")
    if _loan is not None:
        if _loan.owner is not store:
            raise RuntimeError("Multiple dense loan owners in a worker")
        return
    if store._warm_slots:
        # Profile and capture run before initial admission at full KV capacity.
        return
    if MODE in _BY_KIND:
        singles = 0
        unused = _unused(store) - resident()
        if MODE is Mode.FILL:
            kinds, singles, size = fill(layers, engrams, unused)
        else:
            kinds, size = choose(layers, engrams, unused)
        if size:
            _loan = _Loan(store, size, kinds, singles)
            _grants += 1
            _peak_bytes = max(_peak_bytes, resident())
        return
    if store.max_len != 524288:
        raise ValueError("Prompt weight loans require full-length slots")
    if MODE is Mode.PAIRS:
        # Two 10,485,760-element half matrices per layer.
        size = layers * 40 * _MIB
    else:
        if len(store.loan_slots) != 8:
            raise ValueError("Packed restore loans require the F8allon layout")
        size = _MIB_BY_SOURCES[tuple(sorted(store.sources))] * _MIB
    if _unused(store) - resident() >= size:
        _loan = _Loan(store, size)
        _grants += 1
        _peak_bytes = max(_peak_bytes, resident())


def release() -> None:
    """Everything back to the chats."""
    give_back()
    take_back()


def give_back() -> None:
    """The loan's pages."""
    global _loan, _returns, _returned_hits
    if _loan is not None:
        # close synchronizes the entire device before unmapping, including
        # the shared expert stream. No torch caching allocator to drain.
        _loan.mapping.close()
        _returned_hits += _loan.hits
        _returns += 1
        _loan = None


def packed(
    codes: torch.Tensor,
    high: torch.Tensor,
    scales: torch.Tensor,
    fmt: int,
    k: int,
    n: int,
    weight: torch.Tensor,
    stats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (
        _loan is None
        or MODE is not Mode.RESTORE
        or (k, n, fmt) not in _PACKED
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    w, s = _loan.get(codes, high, scales, fmt, k, n, weight, stats)
    return w, s


def wo_a(
    codes: torch.Tensor,
    high: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    stats: torch.Tensor,
) -> torch.Tensor | None:
    if _loan is None or MODE is not Mode.RESTORE:
        return None
    (result,) = _loan.get(codes, high, scales, 1, 4096, 2048, weight, stats, half=True)
    return result


def pair(
    rows: torch.Tensor,
    output: torch.Tensor,
    codes: torch.Tensor,
    high: torch.Tensor,
    scales: torch.Tensor,
    fmt: int,
    k: int,
    n: int,
    weight: torch.Tensor | None,
    stats: torch.Tensor | None,
) -> bool:
    """Write rows x matrix to ``output`` from an FP16 matrix, the borrowed one
    or one unpacked for this call; False where the packed multiply runs.
    ``weight`` and ``stats`` are None under VLLM_V41_CALL_ROOMS: one pass needs neither."""
    if _kept(rows, output, codes, high, scales, fmt, k, n, weight, stats):
        return True
    exact = _EXACT.get((k, n, fmt))
    few = v41_few_rows.form(rows.shape[0], k, n)
    if (
        not UNPACK
        or exact is None
        or exact.kind is not Half.PAIRS
        or (few is None and rows.shape[0] < _UNPACK_ROWS)
        or exact.count(rows.shape[0]) is None
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    half = _scratch(codes.device, k, n)
    _unpack(half, (codes, high, scales), fmt, weight, stats)
    if few is None:
        exact.multiply(rows, half, output)
    else:
        v41_few_rows.multiply(rows.contiguous(), half, output, few)
    return True


# The fastest exact programs for gate and up: 102 0.187 ms
# at about 900 rows and 0.428 at 2,046, 106 0.292 and 0.331; packed 0.440 and 1.201.
# Below 224 rows nothing was timed.
_JOINED_ROWS = 224
_JOINED_SHORT, _JOINED_LONG, _JOINED_LONG_ROWS = 102, 106, 1400
# Unpacking takes about 0.04 ms, what the FP16 multiply gains on some 150 rows.
_UNPACK_ROWS = 256
_scratches: dict[tuple[torch.device, int], torch.Tensor] = {}


def call_room(device: torch.device, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Memory for one eager multiply, given back when the caller drops it: PyTorch gives it
    only to work launched later on the same stream. A graph would keep the address.
    Ask for the multiply's result first: a result that lies behind the room leaves a gap
    where the room was, and a card's stretch grew by 20 MiB for it (measured)."""
    if not CALL_ROOMS:
        raise RuntimeError("A room for one call needs VLLM_V41_CALL_ROOMS=1")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("VLLM_V41_CALL_ROOMS: a captured graph cannot use a room that is given back")
    return torch.empty(shape, dtype=dtype, device=device)


def _scratch(device: torch.device, k: int, n: int) -> torch.Tensor:
    """20 MiB for one unpacked matrix, one a stream: two streams' prompt work may
    overlap, a stream's own is in order."""
    if CALL_ROOMS:
        return call_room(device, (k, n), torch.float16)
    key = (device, int(torch.cuda.current_stream(device).cuda_stream))
    if key not in _scratches:
        _scratches[key] = torch.empty(
            _SINGLE_MIB * _MIB // 2, dtype=torch.float16, device=device
        )
    return _scratches[key][: k * n].view(k, n)


def _kept(
    rows: torch.Tensor,
    output: torch.Tensor,
    codes: torch.Tensor,
    high: torch.Tensor,
    scales: torch.Tensor,
    fmt: int,
    k: int,
    n: int,
    weight: torch.Tensor | None,
    stats: torch.Tensor | None,
) -> bool:
    """``pair`` from the loan."""
    if _loan is None:
        return False
    exact = _EXACT.get((k, n, fmt))
    if exact is None or torch.cuda.is_current_stream_capturing():
        return False
    if MODE in _BY_KIND:
        use = exact.count(rows.shape[0]) is not None and _loan.holds(exact.kind, codes)
    else:
        use = (
            MODE is Mode.PAIRS
            and rows.shape[0] in (4092, 4096)
            and (k, n, fmt) in _PAIR_SHAPES
        )
    if not use:
        return False
    (half,) = _loan.get(codes, high, scales, fmt, k, n, weight, stats, half=True)
    exact.multiply(rows, half, output)
    return True


def shared_joined(
    rows: torch.Tensor, gate: torch.nn.Module, up: torch.nn.Module
) -> torch.Tensor | None:
    """The shared expert's gate and up outputs side by side from one FP16
    multiply, or None where the packed multiplies run."""
    have = rows.shape[0]
    kept = _loan is not None and Half.JOINED in _loan.kinds
    few = v41_few_rows.form(have, _SHARED_K, 2 * _SHARED_N)
    fixed = JOINED_BLAS and (few is not None or _JOINED_ROWS <= have <= 4096)
    if (
        not (fixed or (kept and _JOINED.count(have) is not None))
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    if rows.dtype != torch.float16 or rows.shape[1] != _SHARED_K:
        raise ValueError("V4.1 shared expert needs FP16 rows of 5,120")
    both = rows.new_empty((have, 2 * _SHARED_N))  # before the room: call_room
    if kept:
        assert _loan is not None
        weight = _loan.joined(gate, up)
    else:
        weight = _scratch(rows.device, _SHARED_K, 2 * _SHARED_N)
        _unpack_joined(_shared_parts(gate, up), weight)
    if fixed and few is not None:
        v41_few_rows.multiply(rows.contiguous(), weight, both, few)
    elif fixed and _JOINED.count(have) != have:
        from . import fixed_blas

        program = _JOINED_SHORT if have < _JOINED_LONG_ROWS else _JOINED_LONG
        fixed_blas.multiply(rows.contiguous(), weight, both, program)
    else:
        _JOINED.multiply(rows, weight, both)
    return both


def shared_pair(
    rows: torch.Tensor, gate: torch.nn.Module, up: torch.nn.Module
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``shared_joined``, each output in one piece."""
    both = shared_joined(rows, gate, up)
    if both is None:
        return None
    return both[:, :_SHARED_N].contiguous(), both[:, _SHARED_N:].contiguous()


_QKV_K, _QKV_NS = 5120, (1280, 512)
# cuBLAS's own choice gives the packed bytes from 273 rows on (fixed_blas). The fewest rows
# that a card's share of a prompt chunk, or a chunk not shared out, may have: at 65 to 220
# rows, filled up to 273, 0.20 to 0.22 ms with the unpacking against 0.26 to 0.27 packed, at
# 1,023 rows 0.36 against 0.55 (memory 1,053 MHz).
_QKV_ROWS = 65


def qkv(
    x: torch.Tensor, query: torch.nn.Module, window: torch.nn.Module
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """wq_a's and wkv's outputs for the rows ``x`` from one FP16 multiply, or None
    where the packed multiplies run. The words of a row do not depend on the rows
    beside it: fewer rows than the program is exact for are filled up with themselves."""
    have = x.shape[0]
    if (
        not QKV_BLAS
        or not _QKV_ROWS <= have <= 4096
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    from . import fixed_blas

    if x.dtype != torch.float16 or x.shape[1:] != (_QKV_K,):
        raise ValueError("V4.1 wq_a and wkv need FP16 rows of 5,120")
    planes = []
    for module, n in zip((query, window), _QKV_NS):
        (p,) = module.gguf_tm_projections
        shape = tuple(p.kernel.config.partition_weight_shape)
        if shape != (_QKV_K, n) or p.segment_format != 4:
            raise RuntimeError(f"V4.1 wq_a or wkv {shape} is not 8 bits of 5120 x {n}")
        planes.append((p.codes, p.segment_high, p.stats))
    least = fixed_blas.OWN_CHOICE_ROWS[(_QKV_K, sum(_QKV_NS))][0]
    few = v41_few_rows.form(have, _QKV_K, sum(_QKV_NS))
    if few is None and have < least:
        x = torch.cat([x] * -(-least // have))[:least]
    both = x.new_empty((x.shape[0], sum(_QKV_NS)))  # before the room: call_room
    weight = _scratch(x.device, _QKV_K, sum(_QKV_NS))
    unpack16.unpack(weight, planes, 4)
    if few is None:
        fixed_blas.multiply(x.contiguous(), weight, both, fixed_blas.OWN_CHOICE)
    else:
        v41_few_rows.multiply(x.contiguous(), weight, both, few)
    mine = both[:have]
    return mine[:, : _QKV_NS[0]].contiguous(), mine[:, _QKV_NS[0] :].contiguous()
