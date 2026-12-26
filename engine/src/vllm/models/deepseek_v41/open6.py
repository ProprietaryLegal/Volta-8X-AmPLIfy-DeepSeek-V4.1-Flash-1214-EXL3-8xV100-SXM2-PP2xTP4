# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_OPEN6: a decode round's opening on the first stage in one launch, each Engram lookup in one and its gather in one.

Before its first layer a round of at most six tokens hashes them, asks the node's reader for their Engram rows and
fetches their embeddings: some twenty launches of a few microseconds. Each of the two Engram layers then waits for its
rows, expands them and says they are used in eleven, and gathers its projection through NCCL. kernels/v41open6/open6.cu
does the same work with the same bytes in 1 + 2 + 2 launches. A prompt keeps the ordinary launches: both kinds follow
the same shared-memory protocol and may take turns.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import torch
from torch import Tensor

from vllm.logger import init_logger
from vllm.models.deepseek_v41.alloc_grow import leave_stretch
from vllm.models.deepseek_v41.round_beside import Coming

if TYPE_CHECKING:
    from vllm.model_executor.layers.deepseek_v41_engram import V41EngramHashState
    from vllm.model_executor.layers.deepseek_v41_engram_io import SharedEngramRank

logger = init_logger(__name__)
KNOB: Final = "VLLM_V41_OPEN6"
ROWS: Final = 6
CARDS: Final = 4
WIDTH: Final = 5120
HEADS: Final = 24
ENGRAM: Final = 6144  # a token's 24 rows of 256
PART: Final = 5 * WIDTH // CARDS
ROW_BYTES: Final = 144
Q5_K: Final = 13
Q5_K_ROW: Final = WIDTH // 256 * 176
_LIBRARY: Final = Path(__file__).parents[2] / "model_executor" / "kernels" / "v41open6.so"
_P, _I, _L = ct.c_void_p, ct.c_int, ct.c_int64


class _Start(ct.Structure):
    _fields_ = [
        *((name, _P) for name in (
            "ids", "positions", "token_map", "valid", "prefilling", "primes", "offsets", "multipliers", "pad", "history",
            "candidates", "metadata", "length", "position", "prefill", "control", "counters",
        )),
        ("table", _P * CARDS), ("hidden", _P), ("pre", _P),
        ("channel_words", _L), ("rank_words", _L), ("vocab", _L), ("max_context", _L),
        ("tokens", _I), ("rank", _I), ("per_card", _I), ("wide", _I),
    ]  # fmt: skip


class _Take(ct.Structure):
    _fields_ = [*((name, _P) for name in ("channel", "request", "counter", "statistics", "rows", "out", "done")), ("count", _I)]


class _Gather(ct.Structure):
    _fields_ = [("box", _P * CARDS), ("part", _P), ("out", _P), ("tokens", _I), ("rank", _I)]


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    for name, kind in (("start", _Start), ("take", _Take), ("gather", _Gather)):
        getattr(lib, f"open6_{name}").argtypes = [ct.POINTER(kind), _P]
    lib.open6_door.argtypes = [_P, _P, _P]
    lib.open6_box_clear.argtypes = [_P]
    lib.open6_share.argtypes = [_P, _P]
    return lib


@dataclass(frozen=True)
class Pending:
    """What the round's commit reads later (V41Model.pending_*)."""

    length: Tensor
    position: Tensor
    prefill: Tensor


def _at(t: Tensor, shape: tuple[int, ...], dtype: torch.dtype | tuple[torch.dtype, ...], device: torch.device, align: int = 1) -> int:
    kinds = dtype if isinstance(dtype, tuple) else (dtype,)
    if t.shape != shape or t.dtype not in kinds or t.device != device or not t.is_contiguous() or t.data_ptr() % align:
        raise ValueError(f"{KNOB} needs contiguous {shape} {kinds} on {device}, got {tuple(t.shape)} {t.dtype} on {t.device}")
    return t.data_ptr()


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


class Open6:
    """One card's side. ``tables``: every card's rows of the embedding as this card sees them; ``boxes``: every card's inbox."""

    def __init__(
        self, lib: ct.CDLL, rank: int, io: SharedEngramRank, table: Tensor, tables: Sequence[int], boxes: Sequence[int],
        stream: Callable[[], int | None] = _stream,
    ) -> None:  # fmt: skip
        if not 0 <= rank < CARDS or len(set(tables)) != CARDS or len(set(boxes)) != CARDS or any(p % 16 for p in (*tables, *boxes)):
            raise ValueError(f"{KNOB} needs four cards' aligned tables and boxes")
        if io.codec != "mxfp4" or tables[rank] != table.data_ptr():
            raise ValueError(f"{KNOB} needs MXFP4 Engram rows and this card's own embedding among the four")
        self.lib, self.rank, self.io, self.table = lib, rank, io, table
        self.tables, self.boxes = (_P * CARDS)(*tables), (_P * CARDS)(*boxes)
        self.device = io.counters.device
        self.done = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.stream = stream
        self.announced = False
        # VLLM_V41_ENGRAM_BESIDE: by table, this card's projected rows that the round's opening has begun.
        self.ahead: dict[int, Coming[Tensor]] = {}

    def _launch(self, name: str, args: ct.Structure) -> None:
        code = getattr(self.lib, f"open6_{name}")(ct.byref(args), self.stream())
        if code:
            raise RuntimeError(f"{KNOB}: {name} failed with CUDA {code}")

    def start(
        self, state: V41EngramHashState, ids: Tensor, positions: Tensor, valid: Tensor, prefilling: Tensor, pending: Pending,
    ) -> tuple[Tensor, Tensor]:  # fmt: skip
        """The round's residual [n, 4, 5120] and first weights [n, 4]; its Engram rows are asked for, its commit's words are set."""
        n, io, integer = ids.numel(), self.io, (torch.int32, torch.int64)
        if not 0 < n <= ROWS or not io.ready or io.control_view is None:
            raise ValueError(f"{KNOB}: {n} tokens, or the Engram reader is not there")
        if self.table.data_ptr() != self.tables[self.rank]:
            raise RuntimeError(f"{KNOB}: the embedding has moved since the cards exchanged its address")
        on = self.device
        hidden = torch.empty(n, 4, WIDTH, dtype=torch.float32, device=on)
        pre = torch.empty(n, 4, dtype=torch.float32, device=on)
        i64 = torch.int64
        self._launch("start", _Start(
            ids=_at(ids, (n,), integer, on), positions=_at(positions, (n,), integer, on),
            token_map=_at(state.token_map, (state.token_map.numel(),), integer, on), valid=_at(valid, (n,), torch.bool, on),
            prefilling=_at(prefilling, (1,), torch.bool, on), primes=_at(state.primes, (2, HEADS), i64, on),
            offsets=_at(state.offsets, (2, HEADS), i64, on), multipliers=_at(state.multipliers, (2, 4), i64, on),
            pad=_at(state.pad, (1,), i64, on), history=_at(state.history, (4,), i64, on),
            candidates=_at(state.candidates, (state.max_tokens + 1, 3), i64, on), metadata=_at(state.metadata, (3,), i64, on),
            length=_at(pending.length, (1,), i64, on), position=_at(pending.position, (1,), i64, on),
            prefill=_at(pending.prefill, (1,), torch.bool, on), control=io.control_view.data_ptr(),
            counters=_at(io.counters, (2,), i64, on), table=self.tables, hidden=_at(hidden, (n, 4, WIDTH), torch.float32, on, 16),
            pre=pre.data_ptr(), channel_words=io.channel_words, rank_words=io.rank_words, vocab=state.token_map.numel(),
            max_context=state.max_context, tokens=n, rank=self.rank, per_card=self.table.shape[0],
            wide=(ids.dtype == i64) | (positions.dtype == i64) << 1 | (state.token_map.dtype == i64) << 2,
        ))  # fmt: skip
        if not self.announced and on.type == "cuda" and torch.cuda.is_current_stream_capturing():
            logger.info("%s=1 captured on SM70: a round's opening of %d tokens", KNOB, n)
            self.announced = True
        return hidden, pre

    def door(self, table: int) -> None:
        """VLLM_V41_ENGRAM_DOOR: one block that stands until the reader has answered. The take behind it on this stream finds its rows
        there; its own eighteen blocks, waiting beside a layer, slow that layer several times."""
        io = self.io
        if table not in (0, 1) or not io.ready or io.control_view is None:
            raise ValueError(f"{KNOB}: the door of Engram table {table}")
        code = self.lib.open6_door(io.control_view.data_ptr() + table * io.channel_words * 8, io.counters.data_ptr() + table * 8, self.stream())
        if code:
            raise RuntimeError(f"{KNOB}: door failed with CUDA {code}")

    def take(self, table: int, tokens: int) -> Tensor:
        """SharedEngramRank.lookup: wait for the reader, the rows as FP16 [tokens, 6144], and say that they are used."""
        io, count = self.io, tokens * HEADS
        if table not in (0, 1) or not 0 < tokens <= ROWS or not io.ready or io.mapped is None or io.control_view is None:
            raise ValueError(f"{KNOB}: Engram table {table}, {tokens} tokens")
        channel = io.control_view.data_ptr() + table * io.channel_words * 8
        out = torch.empty(tokens, ENGRAM, dtype=torch.float16, device=self.device)
        self._launch("take", _Take(
            channel=channel, request=channel + (8 + self.rank * io.rank_words) * 8, counter=io.counters.data_ptr() + table * 8,
            statistics=io.statistics.data_ptr() + table * 32, rows=io.mapped.data_ptr() + table * io.maximum * ROW_BYTES,
            out=_at(out, (tokens, ENGRAM), torch.float16, self.device, 16), done=self.done.data_ptr() + table * 4, count=count,
        ))  # fmt: skip
        return out

    def gather(self, part: Tensor) -> Tensor:
        """The four cards' parts [n, 6400] side by side. Every card calls it for the same rows, in the same order."""
        n = part.shape[0]
        if not 0 < n <= ROWS:
            raise ValueError(f"{KNOB}: a gather of {n} rows")
        out = torch.empty(n, CARDS * PART, dtype=torch.float16, device=self.device)
        self._launch("gather", _Gather(
            box=self.boxes, part=_at(part, (n, PART), torch.float16, self.device, 16), out=_at(out, (n, CARDS * PART), torch.float16, self.device, 16),
            tokens=n, rank=self.rank,
        ))  # fmt: skip
        return out


def _allocation(pointer: int) -> int:
    """Where the allocation that holds ``pointer`` begins: what CUDA lets another process map."""
    base, size = ct.c_uint64(), ct.c_size_t()
    code = ct.CDLL("libcuda.so.1").cuMemGetAddressRange_v2(ct.byref(base), ct.byref(size), ct.c_uint64(pointer))
    if code:
        raise RuntimeError(f"{KNOB}: no allocation at the embedding (CUDA {code})")
    return base.value


def _embedding_rows(layer: torch.nn.Module, rank: int) -> Tensor:
    """This card's packed rows, if every token's row lies whole on one card, a quarter of them on each."""
    rows, shard = layer.qweight.data, layer.shard_indices
    per_card = rows.shape[0]
    if (
        int(layer.qweight_type.weight_type) != Q5_K
        or rows.dtype != torch.uint8
        or rows.shape != (per_card, Q5_K_ROW)
        or not rows.is_contiguous()
        or rows.data_ptr() % 16
        or (shard.org_vocab_start_index, shard.org_vocab_end_index) != (rank * per_card, (rank + 1) * per_card)
        or shard.added_vocab_start_index != shard.added_vocab_end_index
        or per_card * CARDS != layer.org_vocab_size
    ):
        raise ValueError(f"V4.1 needs a q5_K embedding of width {WIDTH}, a quarter of the vocabulary on each of four cards")
    return rows


def embedding_tables(group, embedding: torch.nn.Module, share: Callable[[int, int], int]) -> tuple[Tensor, list[int]]:
    """Collective: this card's packed rows, and every card's as this card sees them. ``share(base, handle)``: cudaIpcGetMemHandle."""
    from vllm import _custom_ops as ops

    rank = group.rank_in_group
    leave_stretch(embedding.qweight)
    rows = _embedding_rows(embedding, rank)
    base, handle = _allocation(rows.data_ptr()), torch.empty(64, dtype=torch.uint8, device="cpu")
    code = share(base, handle.data_ptr())
    if code:
        raise RuntimeError(f"V4.1: the embedding cannot be shared (CUDA {code})")
    mine = (bytes(handle.numpy()), rows.data_ptr() - base, rows.shape[0])
    every: list[tuple[bytes, int, int] | None] = [None] * CARDS
    torch.distributed.all_gather_object(every, mine, group=group.cpu_group)
    tables = []
    for r, seen in enumerate(every):
        if seen is None or seen[2] != rows.shape[0]:
            raise RuntimeError(f"V4.1: card {r} holds another number of embedding rows")
        tables.append(rows.data_ptr() if r == rank else ops.open_mem_handle(torch.frombuffer(bytearray(seen[0]), dtype=torch.uint8)) + seen[1])
    return rows, tables


def start(group, io: SharedEngramRank, embedding: torch.nn.Module, library: Path = _LIBRARY) -> Open6:
    """Collective: the four cards of the first stage call it once, after the weights are in place."""
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

    ca, rank = getattr(group.device_communicator, "ca_comm", None), group.rank_in_group
    if group.world_size != CARDS or ca is None or ca.disabled or not ca.fully_connected:
        raise RuntimeError(f"{KNOB} needs TP4 and a fully connected custom all-reduce")
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError(f"{KNOB} requires sm_70")
    if hashlib.sha256(library.read_bytes()).hexdigest() != library.with_suffix(".sha256").read_text().split()[0]:
        raise RuntimeError(f"{KNOB} library digest mismatch at {library}")
    lib = load(library)
    rows, tables = embedding_tables(group, embedding, lib.open6_share)
    boxes = [int(b) for b in CustomAllreduce.create_shared_buffer(lib.open6_box_bytes(), group.cpu_group)]
    code = lib.open6_box_clear(boxes[rank])
    if code:
        raise RuntimeError(f"{KNOB}: its box cannot be cleared (CUDA {code})")
    torch.accelerator.synchronize()
    torch.distributed.barrier(group=group.cpu_group)  # nobody writes into a box that is still being cleared
    logger.info("%s=1 active (rank %d, box %d KiB, %d embedding rows a card)", KNOB, rank, lib.open6_box_bytes() >> 10, rows.shape[0])
    return Open6(lib, rank, io, rows, tables, boxes)
