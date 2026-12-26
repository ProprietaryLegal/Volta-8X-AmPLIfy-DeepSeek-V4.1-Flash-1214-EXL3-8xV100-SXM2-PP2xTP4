# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One node-level Engram reader and bounded shared IQ4_NL row buffers."""

import atexit
import hashlib
import json
import os
import socket
import struct
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import gguf
import torch

from vllm import envs
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.shared_host import SharedHostArena
from vllm.v1 import v41_four_alike

from .quantization.gguf_expert_cache import _native
from .quantization.gguf_shared_protocol import _fail_if, wait_shared_sequence
from .v41_engram_reader import PATIENT, EngramTable, QuickEngramReader, ReaderWatch

if TYPE_CHECKING:
    from vllm.models.deepseek_v41.open6 import Open6

logger = init_logger(__name__)

# VLLM_V41_ENGRAM_QUARTER: prompt steps of this many tokens. Under it the gather costs what the shorter way from host memory saves.
QUARTER_FEWEST, QUARTER_MOST = 256, 4096


@dataclass(frozen=True)
class EngramTableSpec:
    path: str
    offset: int
    rows: int
    # Row codec of the 144-byte rows: "iq4_nl" (GGUF type 20 sidecar) or
    # "mxfp4" (NVFP4-8R repack of the checkpoint's MXFP4 table).
    codec: str


MXFP4_TABLE_FORMAT = "nvfp4-8r-engram-mxfp4-144-v1"


def _mxfp4_table_specs(path):
    with open(path) as source:
        manifest = json.load(source)
    if manifest.get("format") != MXFP4_TABLE_FORMAT or manifest.get("row_bytes") != 144:
        raise ValueError(f"{path}: not an {MXFP4_TABLE_FORMAT} manifest")
    tables = manifest["tables"]
    if [t["layer"] for t in tables] != [1, 14]:
        raise ValueError("V4.1 MXFP4 Engram must contain exactly layers 1 and 14")
    binary = os.path.join(os.path.dirname(os.path.abspath(path)), manifest["file"])
    if os.path.getsize(binary) != sum(t["rows"] * 144 for t in tables):
        raise ValueError(f"{binary}: size does not match its manifest")
    return tuple(
        EngramTableSpec(binary, int(t["offset"]), int(t["rows"]), "mxfp4")
        for t in tables
    )


def engram_table_specs(path):
    if path.endswith(".json"):
        return _mxfp4_table_specs(path)
    reader = gguf.GGUFReader(path, mode="r")
    expected = ("blk.1.engram_embd.weight", "blk.14.engram_embd.weight")
    tensors = {t.name: t for t in reader.tensors}
    if set(tensors) != set(expected):
        raise ValueError("V4.1 Engram sidecar must contain exactly layers 1 and 14")
    result = []
    for name in expected:
        t = tensors[name]
        if int(t.tensor_type) != 20 or len(t.shape) != 2 or int(t.shape[0]) != 256:
            raise ValueError("V4.1 shared Engram requires IQ4_NL rows of width 256")
        result.append(
            EngramTableSpec(
                os.path.abspath(path), int(t.data_offset), int(t.shape[1]), "iq4_nl"
            )
        )
    return tuple(result)


def _fingerprint(specs, maximum):
    value = dict(tables=[asdict(s) for s in specs], maximum=maximum, row_bytes=144)
    return int.from_bytes(
        hashlib.sha256(json.dumps(value, sort_keys=True).encode()).digest()[:8], "big"
    ) & ((1 << 63) - 1)


class SharedEngramOwner:
    def __init__(
        self, specs, max_tokens=2048, timeout_ns=60_000_000_000, for_chunks=False
    ):
        """``for_chunks``: a second reader beside the rounds' one, for prompt
        chunks that wait between two of their layers (VLLM_V41_READ_SLICES)."""
        if for_chunks and not envs.VLLM_V41_ENGRAM_QUICK:
            raise ValueError("A chunk's own Engram reader needs VLLM_V41_ENGRAM_QUICK=1")
        if envs.VLLM_V41_ENGRAM_MAPPED and not envs.VLLM_V41_ENGRAM_QUICK:
            raise ValueError("VLLM_V41_ENGRAM_MAPPED needs VLLM_V41_ENGRAM_QUICK=1")
        if len(specs) != 2 or not 1 <= max_tokens <= 16384:
            raise ValueError("V4.1 Engram requires two bounded table channels")
        maximum = max_tokens * 24
        native = _native()
        words, channel_words, _ = native.shared_engram_control_layout(maximum)
        self.data = self.control = self.reader = self.watch = None
        try:
            self.data = SharedHostArena.create(2 * maximum * 144, "vllm-engram-rows")
            self.control = SharedHostArena.create(words * 8, "vllm-engram-control")
            files = []
            try:
                for spec in specs:
                    files.append(os.open(spec.path, os.O_RDONLY | os.O_CLOEXEC))
                quick = envs.VLLM_V41_ENGRAM_QUICK
                table = EngramTable if quick else native.SharedEngramTable
                self.reader = (
                    QuickEngramReader if quick else native.SharedEngramReader
                )(
                    self.data.address,
                    self.data.size,
                    self.control.address,
                    maximum,
                    144,
                    [
                        table(fd, s.offset, s.rows)
                        for fd, s in zip(files, specs)
                    ],
                    timeout_ns,
                    *((PATIENT,) if for_chunks else ()),
                )
            finally:
                for fd in files:
                    os.close(fd)
            for channel in range(2):
                struct.pack_into(
                    "=q",
                    self.control.buffer,
                    (channel * channel_words + 6) * 8,
                    _fingerprint(specs, maximum),
                )
            self.watch = ReaderWatch(
                "chunks" if for_chunks else "rounds",
                self.reader,
                self.control.buffer,
                maximum,
            )
            if envs.VLLM_V41_ENGRAM_MAPPED:
                self.watch.map_tables(self.reader)
            records = v41_four_alike.folder()
            if records is not None:
                # Before any card asks: the cards map this memory after this.
                if not envs.VLLM_V41_ENGRAM_QUICK:
                    raise ValueError("VLLM_V41_FOUR_ALIKE needs VLLM_V41_ENGRAM_QUICK=1")
                self.reader.go_on()
                self.watch.tell(partial(v41_four_alike.asked_for_different_rows, records), self.reader)
        except BaseException:
            self.close()
            raise

    def send(self, connection: socket.socket):
        if self.data is None or self.control is None:
            raise RuntimeError("Shared Engram owner is closed")
        self.data.send(connection)
        self.control.send(connection)

    def close(self):
        if self.watch is not None:
            self.watch.close()
            self.watch = None
        if self.reader is not None:
            self.reader.stop()
            self.reader = None
        if self.control is not None:
            self.control.close()
            self.control = None
        if self.data is not None:
            self.data.close()
            self.data = None


@triton.jit
def _can_publish(
    control,
    counters,
    CHANNEL: tl.constexpr,
    CHANNEL_WORDS: tl.constexpr,
    RANK_WORDS: tl.constexpr,
    RANK: tl.constexpr,
):
    channel = control + CHANNEL * CHANNEL_WORDS
    request = channel + 8 + RANK * RANK_WORDS
    _fail_if(
        (tl.load(request, volatile=True) >= tl.load(counters + CHANNEL))
        | tl.load(channel + 1, volatile=True)
    )


@triton.jit(do_not_specialize=["COUNT"])
def _copy_request(
    ids,
    control,
    COUNT,
    CHANNEL: tl.constexpr,
    CHANNEL_WORDS: tl.constexpr,
    RANK_WORDS: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(ids + (i // 24) * 48 + CHANNEL * 24 + i % 24, i < COUNT, 0)
    request = control + CHANNEL * CHANNEL_WORDS + 8 + RANK * RANK_WORDS
    tl.store(request + 8 + i, value, i < COUNT)


@triton.jit(do_not_specialize=["COUNT"])
def _publish(
    control,
    counters,
    COUNT,
    CHANNEL: tl.constexpr,
    CHANNEL_WORDS: tl.constexpr,
    RANK_WORDS: tl.constexpr,
    RANK: tl.constexpr,
):
    request = control + CHANNEL * CHANNEL_WORDS + 8 + RANK * RANK_WORDS
    tl.store(request + 2, COUNT)
    tl.atomic_xchg(request, tl.load(counters + CHANNEL), sem="release", scope="sys")


@triton.jit(do_not_specialize=["COUNT"])
def _wait(
    control,
    counters,
    statistics,
    COUNT,
    CHANNEL: tl.constexpr,
    CHANNEL_WORDS: tl.constexpr,
):
    channel = control + CHANNEL * CHANNEL_WORDS
    sequence = tl.load(counters + CHANNEL)
    wait_shared_sequence(channel, channel + 1, sequence)
    # The CPU rewrites this field on every request. Use a volatile load so
    # the new readiness tag cannot be paired with a cached previous count.
    _fail_if(tl.load(channel + 5, volatile=True) != COUNT)
    lanes = tl.arange(0, 4)
    values = tl.load(channel + 1 + lanes, volatile=True)
    values = tl.where(lanes == 0, 1, values)
    target = statistics + CHANNEL * 4 + lanes
    tl.store(target, tl.load(target) + values)


@triton.jit
def _consume(
    control,
    counters,
    CHANNEL: tl.constexpr,
    CHANNEL_WORDS: tl.constexpr,
    RANK_WORDS: tl.constexpr,
    RANK: tl.constexpr,
):
    request = control + CHANNEL * CHANNEL_WORDS + 8 + RANK * RANK_WORDS
    sequence = tl.load(counters + CHANNEL)
    tl.atomic_xchg(request + 1, sequence, sem="release", scope="sys")
    tl.store(counters + CHANNEL, sequence + 1)


@dataclass(frozen=True)
class _PromptPayload:
    """Large MXFP4 prompts only. Keep decode, reader ownership and flags intact."""

    dma: bool
    unpack: bool

    @classmethod
    def from_env(cls, codec: str) -> "_PromptPayload":
        ops = cls(envs.VLLM_V41_ENGRAM_DMA, envs.VLLM_V41_ENGRAM_UNPACK)
        if not (ops.dma or ops.unpack):
            return ops
        if codec != "mxfp4":
            raise ValueError("Prompt payload switches require MXFP4 Engram rows")
        library = Path(__file__).with_name("v41pf20.so")
        digest = library.with_suffix(".sha256").read_text().strip()
        if hashlib.sha256(library.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Engram payload library digest mismatch: {library}")
        torch.ops.load_library(str(library))
        if not all(hasattr(torch.ops.v41pf20, op) for op in ("split", "unpack")):
            raise RuntimeError(f"{library} did not register both payload operations")
        return ops

    def planes(self, hashes: torch.Tensor) -> torch.Tensor | None:
        if self.dma and 256 <= hashes.shape[0] <= 4096:
            planes = hashes.new_empty((2, hashes.shape[0] * 24))
            torch.ops.v41pf20.split(hashes, planes)
            return planes
        return None

    def decode(self, raw: torch.Tensor, codec: str) -> torch.Tensor:
        if self.unpack and 256 * 24 <= raw.shape[0] <= 4096 * 24:
            rows = raw.new_empty((raw.shape[0], 256), dtype=torch.float16)
            torch.ops.v41pf20.unpack(raw, rows)
            return rows
        return _decode_rows(raw, codec)


class SharedEngramRank:
    """Per-process CUDA registration; each GPU dequantizes the shared raw rows."""

    def __init__(self, data, control, rank, specs, max_tokens=2048):
        if rank not in range(4) or torch.accelerator.current_device_index() != rank:
            raise ValueError("Select the TP rank's CUDA device before mapping Engram")
        self.data, self.control, self.rank = data, control, rank
        if {spec.codec for spec in specs} not in ({"iq4_nl"}, {"mxfp4"}):
            raise ValueError("Both Engram tables must use one row codec")
        self.codec = specs[0].codec
        self.payload = _PromptPayload.from_env(self.codec)
        self.quarter = envs.VLLM_V41_ENGRAM_QUARTER
        # VLLM_V41_ENGRAM_ASK_BESIDE: where a prompt step's ids leave the card.
        self.asks = None
        if envs.VLLM_V41_ENGRAM_ASK_BESIDE:
            if not self.payload.dma:
                raise ValueError("VLLM_V41_ENGRAM_ASK_BESIDE needs VLLM_V41_ENGRAM_DMA=1")
            self.asks = torch.cuda.Stream(rank)
        self.maximum = max_tokens * 24
        self.native = _native()
        words, self.channel_words, self.rank_words = (
            self.native.shared_engram_control_layout(self.maximum)
        )
        if data.size < 2 * self.maximum * 144 or control.size < words * 8:
            raise ValueError("Engram mapping is smaller than its declared capacity")
        self._registered = []
        self.host = self.control_host = self.mapped = self.control_view = None
        self.ready = False
        try:
            self.host = torch.frombuffer(data.buffer, dtype=torch.uint8)
            self.control_host = torch.frombuffer(control.buffer, dtype=torch.int64)
            for channel in range(2):
                if int(
                    self.control_host[channel * self.channel_words + 6]
                ) != _fingerprint(specs, self.maximum):
                    raise ValueError(
                        "Engram ranks disagree about the sidecar or capacity"
                    )
            with control.registration_guard():
                for name, tensor, arena in (
                    ("rows", self.host, data),
                    ("control", self.control_host, control),
                ):
                    pointer = tensor.data_ptr()
                    size = tensor.numel() * tensor.element_size()
                    try:
                        self.native.host_register(pointer, size)
                    except RuntimeError as error:
                        raise RuntimeError(
                            f"Engram {name} registration failed on TP{rank}: "
                            f"pointer={pointer:#x}, bytes={size}, "
                            f"identity={vars(arena.identity)}"
                        ) from error
                    self._registered.append(pointer)
            self.mapped = self.native.mapped_view(self.host, rank)
            self.control_view = self.native.mapped_view(self.control_host, rank)
            self.counters = torch.ones(2, device=rank, dtype=torch.int64)
            # Requests, unique file rows, file bytes, and CPU reader request ns.
            # Counts are replicated observations, not four separate file reads.
            self.statistics = torch.zeros(2, 4, device=rank, dtype=torch.int64)
        except BaseException:
            self.close()
            raise

    def _meta(self, channel):
        return dict(
            CHANNEL=channel,
            CHANNEL_WORDS=self.channel_words,
            RANK_WORDS=self.rank_words,
            RANK=self.rank,
        )

    def warmup(self):

        dummy = torch.zeros(1, 2, 24, device=self.rank, dtype=torch.int64)
        for channel in range(2):
            meta = self._meta(channel)
            _can_publish.warmup(self.control_view, self.counters, **meta, grid=(1,))
            _copy_request.warmup(
                dummy, self.control_view, COUNT=24, BLOCK=256, **meta, grid=(1,)
            )
            _publish.warmup(
                self.control_view, self.counters, COUNT=24, **meta, grid=(1,)
            )
            _wait.warmup(
                self.control_view,
                self.counters,
                self.statistics,
                COUNT=24,
                CHANNEL=channel,
                CHANNEL_WORDS=self.channel_words,
                grid=(1,),
            )
            _consume.warmup(self.control_view, self.counters, **meta, grid=(1,))
        _decode_rows(
            torch.zeros(1, 144, device=self.rank, dtype=torch.uint8), self.codec
        )
        torch.accelerator.synchronize(self.rank)
        self.ready = True

    def prefetch(self, hashes):
        if (
            not self.ready
            or hashes.ndim != 3
            or hashes.shape[1:] != (2, 24)
            or hashes.dtype != torch.int64
            or hashes.device != torch.device("cuda", self.rank)
            or not hashes.is_contiguous()
            or not 0 < hashes.shape[0] * 24 <= self.maximum
        ):
            raise ValueError("Engram prefetch requires warmed, contiguous GPU hashes")
        count = hashes.shape[0] * 24
        planes = self.payload.planes(hashes)
        if planes is None or self.asks is None:
            self._ask(hashes, planes, count)
            return
        # The card has one engine to the host. While the store copies a chunk
        # there, these two small copies stand behind its large ones, and the
        # layers behind them: 7.6 ms a chunk. Nothing before _wait needs them.
        # _wait passes only behind the reader's answer to this _publish, so the
        # counters it read cannot be moved by _consume before.
        self.asks.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.asks):
            self._ask(hashes, planes, count)
        planes.record_stream(self.asks)
        logger.info_once("VLLM_V41_ENGRAM_ASK_BESIDE ran: a prompt step's Engram ids leave the card beside its layers")

    def _ask(self, hashes, planes, count):
        """Hand the reader this card's ids of both tables, on the current stream."""
        for channel in range(2):
            meta = self._meta(channel)
            _can_publish[(1,)](self.control_view, self.counters, **meta)
            if planes is None:
                _copy_request[(triton.cdiv(count, 256),)](
                    hashes, self.control_view, COUNT=count, BLOCK=256, **meta
                )
            else:
                # Same registered host words as _copy_request. Only the payload
                # moves by DMA, ordered between both checks on the same stream.
                start = channel * self.channel_words + 16 + self.rank * self.rank_words
                self.control_host[start : start + count].copy_(
                    planes[channel], non_blocking=True
                )
            _publish[(1,)](self.control_view, self.counters, COUNT=count, **meta)

    def lookup(self, channel, tokens):
        """The rows of ``tokens`` tokens as FP16 [tokens, 6144]."""
        there = self._arrived(channel, tokens)
        if self.quarter and QUARTER_FEWEST <= tokens <= QUARTER_MOST:
            raw = self._joined(there, tokens)
        else:
            raw = self.mapped[there].view(-1, 144)
        result = self.payload.decode(raw, self.codec)
        _consume[(1,)](self.control_view, self.counters, **self._meta(channel))
        return result.view(tokens, 6144)

    def packed(self, channel, tokens):
        """The same rows as they lie in the table, copied to this card: int32
        [tokens, 864], for a stage that has no reader (HandedEngram)."""
        host = self.host[self._arrived(channel, tokens)].view(torch.int32)
        rows = torch.empty(host.shape, dtype=torch.int32, device=self.rank)
        rows.copy_(host, non_blocking=True)  # registered memory, on this stream
        _consume[(1,)](self.control_view, self.counters, **self._meta(channel))
        return rows.view(tokens, -1)

    def _joined(self, there: slice, tokens: int) -> torch.Tensor:
        """The same packed rows, on this card: each of the four fetches its quarter of the tokens from host
        memory with a copy engine, and the board's links join them. Host memory is read once and not four times."""
        rows = self.host[there].view(torch.int32).view(tokens, -1)
        width = (tokens + 3) // 4
        mine = rows[self.rank * width : (self.rank + 1) * width]  # the last card's may be shorter; nobody reads what is behind it
        own = rows.new_empty((width, rows.shape[1]), device=self.counters.device)
        own[: len(mine)].copy_(mine, non_blocking=True)  # registered memory, on this stream
        return tensor_model_parallel_all_gather(own, dim=0)[:tokens].view(torch.uint8).view(-1, 144)

    def _arrived(self, channel, tokens) -> slice:
        """Wait on the card for the reader; where the rows lie."""
        if (
            not self.ready
            or self.mapped is None
            or channel not in (0, 1)
            or not 0 < tokens * 24 <= self.maximum
        ):
            raise ValueError("Invalid Engram table or row count")
        count = tokens * 24
        _wait[(1,)](
            self.control_view,
            self.counters,
            self.statistics,
            COUNT=count,
            CHANNEL=channel,
            CHANNEL_WORDS=self.channel_words,
        )
        first = channel * self.maximum * 144
        return slice(first, first + count * 144)

    def close(self):
        try:
            if self._registered:
                torch.accelerator.synchronize(self.rank)
        finally:
            self.mapped = self.control_view = None
            for pointer in reversed(self._registered):
                self.native.host_unregister(pointer)
            self._registered.clear()
            self.host = self.control_host = None
            self.ready = False


class HandedEngram:
    """Stands where SharedEngramIO does on a stage without a reader: the first
    stage hands the packed rows of one table with the residual."""

    few: None = None

    def __init__(self, path: str, channel: int, device: torch.device) -> None:
        self.codec = engram_table_specs(path)[channel].codec
        self.channel = channel
        self.payload = _PromptPayload.from_env(self.codec)
        self.runtime = self
        self._rows: torch.Tensor | None = None
        # The decoder's table must exist before a graph is captured.
        _decode_rows(torch.zeros(1, 144, device=device, dtype=torch.uint8), self.codec)

    def hand(self, rows: torch.Tensor) -> None:
        if rows.dtype != torch.int32 or rows.ndim != 2 or rows.shape[1] != 864:
            raise ValueError(f"Handed Engram rows are {tuple(rows.shape)} {rows.dtype}")
        self._rows = rows

    def lookup(self, channel: int, tokens: int) -> torch.Tensor:
        rows, self._rows = self._rows, None
        if channel != self.channel or rows is None or rows.shape[0] != tokens:
            raise RuntimeError(
                f"Engram table {channel}, {tokens} rows: this stage was handed "
                f"table {self.channel}, {None if rows is None else rows.shape[0]} rows"
            )
        raw = rows.view(torch.uint8).view(tokens * 24, 144)
        return self.payload.decode(raw, self.codec).view(tokens, 6144)


class SharedEngramIO:
    # VLLM_V41_OPEN6: how a round of at most six tokens asks for and takes its rows.
    few: "Open6 | None" = None

    def __init__(self, path, max_tokens=2048, group=None, for_chunks=False):
        from .quantization.gguf_shared_storage import _join_shared_group

        if group is None:
            from vllm.distributed import get_tp_group

            group = get_tp_group()
        if group.world_size != 4:
            raise ValueError("V4.1 shared Engram currently requires local TP4")
        specs = group.broadcast_object(
            engram_table_specs(path) if group.rank_in_group == 0 else None, src=0
        )
        self.owner, self.data, self.control = _join_shared_group(
            None,
            group,
            owner_factory=lambda: SharedEngramOwner(
                specs, max_tokens, for_chunks=for_chunks
            ),
        )
        self.runtime = None
        try:
            self.runtime = SharedEngramRank(
                self.data, self.control, group.rank_in_group, specs, max_tokens
            )
            self.runtime.warmup()
            torch.distributed.barrier(group=group.cpu_group)
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def close(self):
        if self.runtime is not None:
            self.runtime.close()
            self.runtime = None
        if self.owner is not None:
            self.owner.close()
            self.owner = self.data = self.control = None
        else:
            if self.control is not None:
                self.control.close()
                self.control = None
            if self.data is not None:
                self.data.close()
                self.data = None


# NVFP4-8R: the checkpoint's MXFP4 Engram table in the reader's
# 144-byte row (128 code bytes | 8 E8M0 scales | 8 zero bytes), dequantized on
# the GPU. Same row size as IQ4_NL, so the node reader and shared buffers are
# unchanged; only the table file and the row decoder differ.
MXFP4_ROW_BYTES = 144
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_mxfp4_lut: dict[torch.device, torch.Tensor] = {}


def _decode_rows(raw: torch.Tensor, codec: str) -> torch.Tensor:
    if codec == "mxfp4":
        return dequantize_mxfp4_rows(raw, torch.float16)
    if codec == "iq4_nl":
        from .quantization.gguf import dequantize_gguf_rows

        return dequantize_gguf_rows(raw, 20, 256, torch.float16, True)
    raise ValueError(f"unknown Engram row codec {codec!r}")


def pack_mxfp4_rows(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Checkpoint rows (codes [N, 128] u8, E8M0 scales [N, 8] u8) -> [N, 144]."""
    if (
        codes.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or codes.ndim != 2
        or codes.shape[1] != 128
        or scales.shape != (codes.shape[0], 8)
    ):
        raise ValueError("MXFP4 Engram rows need u8 codes [N, 128] and scales [N, 8]")
    if bool((scales == 255).any()):
        raise ValueError("E8M0 NaN scale in MXFP4 Engram rows")
    out = torch.zeros(
        (codes.shape[0], MXFP4_ROW_BYTES), dtype=torch.uint8, device=codes.device
    )
    out[:, :128] = codes
    out[:, 128:136] = scales
    return out


def dequantize_mxfp4_rows(raw: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """[N, 144] packed rows -> [N, 256]: e2m1(nibble) x 2^(s - 127), the low
    nibble holding the even element. Exact in fp32, rounded once to dtype.
    Graph-capturable (no host sync)."""
    if raw.dtype != torch.uint8 or raw.ndim != 2 or raw.shape[1] != MXFP4_ROW_BYTES:
        raise ValueError("MXFP4 Engram rows must be uint8 [N, 144]")
    lut = _mxfp4_lut.get(raw.device)
    if lut is None:
        lut = torch.tensor(
            _E2M1 + tuple(-v for v in _E2M1), dtype=torch.float32, device=raw.device
        )
        _mxfp4_lut[raw.device] = lut
    n = raw.shape[0]
    codes = raw[:, :128]
    nib = torch.stack((codes & 15, codes >> 4), dim=-1).view(n, 256)
    values = lut[nib.long()]
    # 2^(s - 127) built from the fp32 exponent bits: exact for s in 1..254.
    block = (raw[:, 128:136].to(torch.int32) << 23).view(torch.float32)
    return (values.view(n, 8, 32) * block[:, :, None]).view(n, 256).to(dtype)
