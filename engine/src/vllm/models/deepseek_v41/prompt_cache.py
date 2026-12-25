# SPDX-License-Identifier: Apache-2.0
"""Prompt weight cache. One immutable target per worker, eager reads only.

A single driver allocation borrows only bytes already unmapped from KV.
Any physical KV growth first revokes the whole loan. No graph refers to
these addresses. Rebuild lazily from resident segment banks on the next
full read. The quantized decode banks are never modified.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import torch

from vllm import envs

if TYPE_CHECKING:
    from .kv_store import V41PackedKV


class Mode(Enum):
    OFF = "0"
    RESTORE = "1"
    PAIRS = "2"


MODE = Mode(envs.VLLM_V41_PROMPT_CACHE)
ENABLED = MODE is not Mode.OFF
_PAIR_SHAPES = frozenset(((1280, 8192, 1), (2048, 5120, 1)))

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
_MIB = 1 << 20
# Per block 45.0625 MiB, plus two 28.125 MiB Engram projections on the first stage.
_MIB_BY_SOURCES = {(2, 8): 688, (14, 20): 632, (20,): 542}


@dataclass(frozen=True)
class _Entry:
    # Keep all source addresses live until release, including the high plane.
    source: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    stream: int
    value: tuple[torch.Tensor, ...]


class _Loan:
    def __init__(self, store: V41PackedKV, size: int) -> None:
        from vllm.model_executor.layers.quantization.gguf_shared_prefill import (
            _DeviceView,
        )

        from .kv_pages import _Mapping

        self.owner = store
        self.mapping = _Mapping(store.device, size, size)
        self.mapping.grow(size)
        view = _DeviceView(self.mapping.base, (size,), "|u1")
        self.arena = torch.as_tensor(view, device=store.device)
        if self.arena.data_ptr() != self.mapping.base:
            raise RuntimeError("Dense loan must be a zero-copy view")
        self.offset = 0
        self.entries: dict[int, _Entry] = {}
        self.hits = 0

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
        weight: torch.Tensor,
        stats: torch.Tensor,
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
        if not half:
            weight, stats = self.take(weight), self.take(stats)
        torch.ops._C.gguf_dense_restore_canonical_sm70_out(
            weight, stats, codes, high, scales, fmt, k, n
        )
        value: tuple[torch.Tensor, ...]
        if not half:
            value = (weight, stats)
        else:
            restored = self.reserve(k * n * 2).view(torch.float16).view(k, n)
            torch.ops._C.gguf_affine_dequantize_sm70_out(restored, weight, stats, 5, 32)
            value = (restored,)
        self.entries[key] = _Entry((codes, high, scales), stream, value)
        return value


_loan: _Loan | None = None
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
    return 0 if _loan is None else _loan.mapping.mapped


def hits() -> int:
    return 0 if _loan is None else _loan.hits


def pair_bytes(slots: int, sources: tuple[int, ...]) -> int:
    """Two 10,485,760-element half matrices per local layer."""
    layers = {
        (4, (2, 8, 14)): 20,
        (4, (20,)): 20,
        (8, (2, 8)): 14,
        (8, (14, 20)): 14,
        (8, (20,)): 12,
    }.get((slots, sources))
    if layers is None:
        raise ValueError(f"Unsupported pair cache geometry {slots}, {sources}")
    return layers * 40 * _MIB


def borrow(store: V41PackedKV) -> None:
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
    slots = len(store.loan_slots)
    if store.max_len != 524288:
        raise ValueError("Prompt weight loans require full-length slots")
    sources = tuple(sorted(store.sources))
    if MODE is Mode.PAIRS:
        size = pair_bytes(slots, sources)
    else:
        if slots != 8:
            raise ValueError("Packed restore loans require the F8allon layout")
        size = _MIB_BY_SOURCES[sources] * _MIB
    unused = sum(
        t.mapping.size - t.mapping.mapped
        for slot in store.loan_slots
        for t in slot.tables
    )
    if unused >= size:
        _loan = _Loan(store, size)
        _grants += 1
        _peak_bytes = max(_peak_bytes, resident())


def release() -> None:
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
    codes: torch.Tensor,
    high: torch.Tensor,
    scales: torch.Tensor,
    fmt: int,
    k: int,
    n: int,
    weight: torch.Tensor,
    stats: torch.Tensor,
) -> torch.Tensor | None:
    if (
        _loan is None
        or MODE is not Mode.PAIRS
        or rows.shape[0] not in (4092, 4096)
        or (k, n, fmt) not in _PAIR_SHAPES
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    (result,) = _loan.get(codes, high, scales, fmt, k, n, weight, stats, half=True)
    return result
