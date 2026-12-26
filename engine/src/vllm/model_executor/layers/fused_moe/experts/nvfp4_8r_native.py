# SPDX-License-Identifier: Apache-2.0
"""NVFP4-8R native V4.1 routed experts: MXFP4 E8M0/32 packs on SM70 QPN.

Packs come from benchmarks.nvfp4_8r.build_packs: per (layer, TP rank) a hot
and a cold file, experts in ascending id order, each expert one fixed record:
  w1 codes [576, 2560] | w1 E8M0 [576, 160] | w3 codes | w3 E8M0 |
  w2 codes [5120, 320] | w2 E8M0 [5120, 20]
W2's K is zero-padded 576 -> 640 (codes zero; the padding scale bytes are
rewritten to the expert's last real scale so they never widen the rebase span).

The forward is the grouped QPN path (skinny_moe_qpn_sm70, E8M0 scale mode)
with V4.1's limited SwiGLU (min(g, 10), clamp(u, +-10)) in FP32 and an FP32
weighted reduce. All shapes are fixed per M and nothing syncs with the host,
so it captures into a CUDA graph.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.experts.expert_pack576 import (
    FileKey, Layout, PACKED_FORMAT, PackedPack, SWITCH, requested_layout,
)
from vllm.model_executor.layers.fused_moe.experts import nvfp4_8r_group_plan as gplan
from vllm.model_executor.layers.fused_moe.experts import pack_ahead
from vllm.model_executor.layers.fused_moe.experts import nvfp4_8r_iq_tail as iqt
from vllm.model_executor.layers.fused_moe.experts import nvfp4_8r_qpn_rb as qrb
from vllm.model_executor.layers.fused_moe.experts import nvfp4_8r_stats as route_stats
from vllm.model_executor.layers.fused_moe.experts import nvfp4_8r_swiglu as swig
from vllm.model_executor.layers.fused_moe.experts import nvfp4_8r_tiers as tiers
from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
    _QPN_MAX_M,
    QpnFragmentOrder,
    grouped_splitk,
    qpn_fragment_order,
    qpn_prepack,
    rebase_e8m0_for_fp16,
)
from vllm.model_executor.layers.fused_moe.sm70.reduction import _mtp_weighted_reduce
from vllm.model_executor.layers.quantization.gguf_expert_cache import (
    _native as _cache_native,
)

if TYPE_CHECKING:
    from vllm.model_executor.kernels.v41route4_bind import Routes
    from vllm.model_executor.layers.fused_moe.experts.nvfp4_8r_warm_prefill import (
        IqLayerPrefill,
        IqStagePrefill,
    )

logger = init_logger(__name__)

HIDDEN = 5120
TP_INTER = 576
W2_K = 640
TOP_K = 6
NUM_EXPERTS = 384
SWIGLU_LIMIT = 10.0
PACK_FORMAT = "nvfp4-8r-mxfp4-v1"
# A published package's packs: one file per (layer, rank), all 384 records in
# expert-id order, so the file order carries no ranking.
PACK_FORMAT_ID_ORDER = "nvfp4-8r-mxfp4-v2-id-order"

_W13_CODES = TP_INTER * HIDDEN // 2
_W13_SCALES = TP_INTER * HIDDEN // 32
_W2_CODES = HIDDEN * W2_K // 2
_W2_SCALES = HIDDEN * W2_K // 32
EXPERT_BYTES = 2 * (_W13_CODES + _W13_SCALES) + _W2_CODES + _W2_SCALES
assert EXPERT_BYTES == 4_874_240

# -- prefill timing tool -------------------------------------
PREFILL_TRACE_ENV = "VLLM_NVFP4_8R_PREFILL_TRACE"
PREFILL_TRACE_WINDOW = 50


@dataclass
class PrefillTrace:
    """Sums over this process's forward_prefill calls, logged and reset every
    PREFILL_TRACE_WINDOW calls. Aggregates only: calls, rows, experts staged
    from host RAM, seconds in the staged launches, in the IQ part and in the
    whole call. The marks synchronize the device, so a traced run is a little
    slower than an untraced one (the first staging copy cannot overlap the
    hot launch)."""

    calls: int = 0
    rows: int = 0
    staged_experts: int = 0
    seconds_staged: float = 0.0
    seconds_iq: float = 0.0
    seconds_total: float = 0.0

    def add(
        self, rows: int, staged_experts: int, seconds_staged: float,
        seconds_iq: float, seconds_total: float,
    ) -> None:
        self.calls += 1
        self.rows += rows
        self.staged_experts += staged_experts
        self.seconds_staged += seconds_staged
        self.seconds_iq += seconds_iq
        self.seconds_total += seconds_total
        if self.calls == PREFILL_TRACE_WINDOW:
            logger.info(
                "nvfp4_8r prefill trace: calls=%d rows=%d staged_experts=%d "
                "seconds_staged=%.9f seconds_iq=%.9f seconds_total=%.9f",
                self.calls, self.rows, self.staged_experts, self.seconds_staged,
                self.seconds_iq, self.seconds_total,
            )
            self.calls = self.rows = self.staged_experts = 0
            self.seconds_staged = self.seconds_iq = self.seconds_total = 0.0


def _prefill_trace_from_env(raw: str | None) -> PrefillTrace | None:
    if raw is None or raw == "0":
        return None
    if raw == "1":
        return PrefillTrace()
    raise ValueError(f"{PREFILL_TRACE_ENV} must be 0 or 1, got {raw!r}")


_PREFILL_TRACE = _prefill_trace_from_env(os.environ.get(PREFILL_TRACE_ENV))

LOAD_TRACE_ENV = "VLLM_NVFP4_8R_LOAD_TRACE"


def _load_trace_from_env(raw: str | None) -> bool:
    if raw is None or raw == "0":
        return False
    if raw == "1":
        return True
    raise ValueError(f"{LOAD_TRACE_ENV} must be 0 or 1, got {raw!r}")


_LOAD_TRACE = _load_trace_from_env(os.environ.get(LOAD_TRACE_ENV))
# Decode route counters: off unless the switch is 1.
_STATS = route_stats.stats_from_env(os.environ.get(route_stats.STATS_ENV))


def _load_trace(device: torch.device, rank: int, at: str, tier) -> None:
    """One line of card and torch allocator state during the stage build
    (LOAD_TRACE_ENV=1 only). Counts and bytes only; ``tier`` is the layer's
    tier array or None outside a layer."""
    free, total = torch.cuda.mem_get_info(device)
    stats = torch.cuda.memory_stats(device)
    allocated = stats["allocated_bytes.all.current"]
    reserved = stats["reserved_bytes.all.current"]
    counts = [0, 0, 0] if tier is None else [
        int((tier == t).sum())
        for t in (tiers.Tier.HOT, tiers.Tier.WARM, tiers.Tier.HOST)
    ]
    # card_used = allocated (tensors) + cached (torch holds, no tensor uses)
    # + outside_torch (the context, CUDA-IPC banks, any other process).
    logger.info(
        "nvfp4_8r load trace: rank=%d at=%s hot=%d warm=%d host=%d card_free=%d "
        "card_used=%d allocated=%d cached=%d outside_torch=%d inactive_split=%d "
        "alloc_retries=%d ooms=%d",
        rank, at, *counts, free, total - free, allocated, reserved - allocated,
        total - free - reserved, stats["inactive_split_bytes.all.current"],
        stats["num_alloc_retries"], stats["num_ooms"],
    )


def _mark(device: torch.device) -> float:
    """The clock once everything queued on ``device`` has run."""
    torch.cuda.synchronize(device)
    return time.perf_counter()


def read_manifest(packs: Path) -> list[list[dict[str, list[int]]]]:
    manifest = json.loads((packs / "manifest.json").read_text())
    if manifest["format"] != PACK_FORMAT:
        raise ValueError(f"unknown pack format {manifest['format']!r}")
    return manifest["layers"]


def read_id_order_manifest(packs: Path) -> dict:
    """The v2 (expert-id order) manifest, checked whole."""
    manifest = json.loads((packs / "manifest.json").read_text())
    want = {"format": PACK_FORMAT_ID_ORDER, "num_layers": 40, "tp_ranks": 4,
            "num_experts": NUM_EXPERTS, "expert_bytes": EXPERT_BYTES, "file": "L{layer:02d}-r{rank}.bin"}
    got = {k: manifest.get(k) for k in want}
    if got != want or set(manifest) - set(want) - {"comment"}:
        raise ValueError(f"{packs}/manifest.json is not an {PACK_FORMAT_ID_ORDER} manifest: {got}")
    return manifest


def check_packs(packs: Path) -> str:
    """The format of a pack directory (v1 split or v2 id order), validated."""
    if not (packs / "manifest.json").is_file():
        raise ValueError(f"no pack manifest in {packs}")
    fmt = json.loads((packs / "manifest.json").read_text())["format"]
    if fmt == PACK_FORMAT_ID_ORDER:
        read_id_order_manifest(packs)
    else:
        read_manifest(packs)
    return fmt


def _manifest_for_layout(packs: Path, layout: Layout) -> PackedPack | None:
    if not (packs / "manifest.json").is_file():
        raise ValueError(f"no pack manifest in {packs}")
    doc = json.loads((packs / "manifest.json").read_bytes())
    if layout is Layout.PACKED:
        if doc.get("format") != PACKED_FORMAT:
            raise ValueError(f"{SWITCH}=1 requires a {PACKED_FORMAT} pack")
        return PackedPack.parse(packs, doc)
    if doc.get("format") == PACKED_FORMAT:
        raise ValueError(f"{PACKED_FORMAT} requires {SWITCH}=1")
    check_packs(packs)
    return None


def read_rank_experts(
    packs: Path, layer: int, rank: int, *, packed: PackedPack | None = None,
) -> np.ndarray:
    """All 384 expert records of one (layer, rank), indexed by expert id."""
    if packed is not None:
        if packed.root != packs:
            raise ValueError("packed reader received a manifest from another directory")
        out = np.empty((NUM_EXPERTS, Layout.PACKED.record_bytes), np.uint8)
        for tier in ("hot", "cold"):
            row = packed.files[FileKey(layer, rank, tier)]
            path = packs / row.key.name
            if path.stat().st_size != row.bytes_after:
                raise ValueError(f"packed size mismatch: {path}")
            data = np.fromfile(path, np.uint8)
            if data.size != row.bytes_after:
                raise ValueError(f"packed size mismatch: {path}")
            if hashlib.sha256(data).hexdigest() != row.sha256_after:
                raise ValueError(f"packed digest mismatch: {path}")
            out[np.asarray(row.ids, np.int64)] = data.reshape(len(row.ids), out.shape[1])
        return out
    if json.loads((packs / "manifest.json").read_text())["format"] == PACK_FORMAT_ID_ORDER:
        read_id_order_manifest(packs)
        if not (0 <= layer < 40 and 0 <= rank < 4):
            raise ValueError(f"no pack file for layer {layer} rank {rank}")
        path = packs / f"L{layer:02d}-r{rank}.bin"
        data = np.fromfile(path, np.uint8)
        if data.size != NUM_EXPERTS * EXPERT_BYTES:
            raise ValueError(f"{path}: {data.size} bytes, want {NUM_EXPERTS} x {EXPERT_BYTES}")
        return data.reshape(NUM_EXPERTS, EXPERT_BYTES)
    split = read_manifest(packs)[layer][rank]
    out = np.empty((NUM_EXPERTS, EXPERT_BYTES), np.uint8)
    seen = 0
    for temp in ("hot", "cold"):
        ids = split[temp]
        path = packs / f"L{layer:02d}-r{rank}-{temp}.bin"
        data = np.fromfile(path, np.uint8)
        if data.size != len(ids) * EXPERT_BYTES:
            raise ValueError(f"{path}: {data.size} bytes for {len(ids)} experts")
        out[np.asarray(ids, np.int64)] = data.reshape(len(ids), EXPERT_BYTES)
        seen += len(ids)
    if seen != NUM_EXPERTS or sorted(split["hot"] + split["cold"]) != list(
        range(NUM_EXPERTS)
    ):
        raise ValueError(f"L{layer} r{rank}: hot+cold is not a partition of 384")
    return out


def _split_records(
    raw: torch.Tensor, layout: Layout = Layout.PADDED,
) -> tuple[torch.Tensor, ...]:
    e = raw.size(0)
    width = layout.record_bytes
    if raw.dtype != torch.uint8 or raw.shape != (e, width):
        raise ValueError(f"expert records must be uint8 [E, {width}]")
    k = layout.w2_k
    o = 0
    parts = []
    for size, shape in (
        (_W13_CODES, (TP_INTER, HIDDEN // 2)),
        (_W13_SCALES, (TP_INTER, HIDDEN // 32)),
        (_W13_CODES, (TP_INTER, HIDDEN // 2)),
        (_W13_SCALES, (TP_INTER, HIDDEN // 32)),
        (HIDDEN * k // 2, (HIDDEN, k // 2)),
        (HIDDEN * k // 32, (HIDDEN, k // 32)),
    ):
        parts.append(raw[:, o : o + size].view(e, *shape))
        o += size
    return tuple(parts)


def _load_packed_qpn() -> None:
    library = Path(__file__).with_name("v41qpn576.so")
    if not hasattr(torch.ops.v41qpn576, "w2"):
        digest = library.with_suffix(".sha256").read_text().strip()
        if hashlib.sha256(library.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"packed576 library digest mismatch: {library}")
        torch.ops.load_library(str(library))
    if not hasattr(torch.ops.v41qpn576, "w2"):
        raise RuntimeError(f"{library} did not register v41qpn576.w2")


def _load_w2_k80() -> None:
    library = Path(__file__).with_name("v41pfw2.so")
    if not hasattr(torch.ops.v41pfw2, "w2"):
        digest = library.with_suffix(".sha256").read_text().strip()
        if hashlib.sha256(library.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"expert W2 library digest mismatch: {library}")
        torch.ops.load_library(str(library))
    if not hasattr(torch.ops.v41pfw2, "w2"):
        raise RuntimeError(f"{library} did not register v41pfw2.w2")


def _load_tiles() -> None:
    library = Path(__file__).with_name("v41tiles.so")
    if not hasattr(torch.ops.v41tiles, "w13"):
        digest = library.with_suffix(".sha256").read_text().strip()
        if hashlib.sha256(library.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"expert projection library digest mismatch: {library}")
        torch.ops.load_library(str(library))
    if not all(hasattr(torch.ops.v41tiles, op) for op in ("w13", "w2")):
        raise RuntimeError(f"{library} did not register both expert projections")


def _cuda_index(device: torch.device) -> int:
    """The card a set lives on. An index-less ``cuda`` device means "the
    current card" and differs per TP worker: the caller resolves it once."""
    if device.type != "cuda" or device.index is None:
        raise ValueError(f"nvfp4_8r needs an indexed CUDA device, got {device}")
    return device.index


@dataclass(frozen=True)
class NativeExpertSet:
    """Device-resident experts in QPN fragment order with rebased E8M0."""

    q13: torch.Tensor  # [E, 1152, 2560] uint8
    s13: torch.Tensor  # [E, 1152 * 160] uint8
    q2: torch.Tensor  # [E, 5120, 320] uint8
    s2: torch.Tensor  # [E, 5120 * 20] uint8
    g1: torch.Tensor  # [E] float32
    g2: torch.Tensor  # [E] float32
    order: QpnFragmentOrder
    # Pinned host tensors behind UVA views (from_raw_host); empty in HBM.
    host_backing: tuple[torch.Tensor, ...] = ()
    layout: Layout = Layout.PADDED

    @staticmethod
    def _prepack(
        raw: torch.Tensor, device: torch.device, order: QpnFragmentOrder,
        layout: Layout = Layout.PADDED,
    ) -> tuple[torch.Tensor, ...]:
        """Prepack E expert records on ``device``: (q13, s13, q2, s2, g1, g2)."""
        w1c, w1s, w3c, w3s, w2c, w2s = _split_records(raw, layout)
        if layout is Layout.PADDED and bool((w2c[..., TP_INTER // 2 :] != 0).any()):
            raise ValueError("W2 K padding codes are not zero")
        q13 = torch.cat((w1c, w3c), 1).to(device)
        s13 = torch.cat((w1s, w3s), 1).to(device)
        q2 = w2c.contiguous().to(device)
        s2 = w2s.contiguous().to(device)
        # Padding columns carry zero codes: any scale is exact there.
        if layout is Layout.PADDED:
            s2[..., TP_INTER // 32 :] = s2[..., TP_INTER // 32 - 1 : TP_INTER // 32]
        g1 = rebase_e8m0_for_fp16(s13).to(device)
        g2 = rebase_e8m0_for_fp16(s2).to(device)
        for e in range(q13.size(0)):
            for q, sc in ((q13, s13), (q2, s2)):
                qc, qs = qpn_prepack(q[e], sc[e], 32, order)
                q[e].view(-1).copy_(qc)
                sc[e].view(-1).copy_(qs)
        return q13, s13, q2, s2, g1, g2

    @staticmethod
    def _shapes(n: int, layout: Layout = Layout.PADDED) -> list[tuple[int, ...]]:
        return [(n, 2 * TP_INTER, HIDDEN // 2), (n, 2 * TP_INTER, HIDDEN // 32),
                (n, HIDDEN, layout.w2_k // 2), (n, HIDDEN, layout.w2_k // 32)]

    @classmethod
    def _fill(
        cls, raw: torch.Tensor, device: torch.device, order: QpnFragmentOrder,
        dests: list[torch.Tensor], g1: torch.Tensor, g2: torch.Tensor, chunk: int,
        layout: Layout = Layout.PADDED,
    ) -> None:
        # Bounded load transients: at most ``chunk`` records staged in HBM.
        for i in range(0, raw.size(0), chunk):
            parts = cls._prepack(raw[i : i + chunk], device, order, layout)
            for dest, part in zip(dests, parts[:4]):
                dest[i : i + part.size(0)].copy_(part)
            g1[i : i + chunk].copy_(parts[4])
            g2[i : i + chunk].copy_(parts[5])
            del parts

    @classmethod
    def from_raw(
        cls, raw: torch.Tensor, device: torch.device, chunk: int = 32,
        *, layout: Layout = Layout.PADDED,
    ) -> NativeExpertSet:
        """HBM-resident set from host records, prepacked ``chunk`` at a time."""
        order = qpn_fragment_order(_cuda_index(device))
        n = raw.size(0)
        dests = [torch.empty(sh, dtype=torch.uint8, device=device)
                 for sh in cls._shapes(n, layout)]
        g1 = torch.empty(n, dtype=torch.float32, device=device)
        g2 = torch.empty(n, dtype=torch.float32, device=device)
        cls._fill(raw, device, order, dests, g1, g2, chunk, layout)
        return cls(*dests, g1, g2, order, layout=layout)

    @classmethod
    def from_files(
        cls, files: tuple[pack_ahead.CheckedFile, ...], device: torch.device,
    ) -> NativeExpertSet:
        """from_raw's set of all experts, from a layer's packed576 files (VLLM_V41_LOAD_AHEAD): expert ``id`` in slot ``id``."""
        ids = [e for f in files for e in f.ids]
        if sorted(ids) != list(range(NUM_EXPERTS)):
            raise ValueError(f"the files hold {len(ids)} records, not each of the {NUM_EXPERTS} experts once")
        layout = Layout.PACKED
        order = qpn_fragment_order(_cuda_index(device))
        dests = [torch.empty(sh, dtype=torch.uint8, device=device) for sh in cls._shapes(NUM_EXPERTS, layout)]
        g1 = torch.empty(NUM_EXPERTS, dtype=torch.float32, device=device)
        g2 = torch.empty(NUM_EXPERTS, dtype=torch.float32, device=device)
        for f in files:
            for i in range(0, len(f.ids), pack_ahead.PART):
                slots = torch.tensor(f.ids[i : i + pack_ahead.PART], device=device)
                w1c, w1s, w3c, w3s, w2c, w2s = _split_records(
                    pack_ahead.upload(f.records[i : i + pack_ahead.PART], device), layout
                )
                for codes, scales, q, s, g in (
                    (torch.cat((w1c, w3c), 1), torch.cat((w1s, w3s), 1), dests[0], dests[1], g1),
                    (w2c.contiguous(), w2s.contiguous(), dests[2], dests[3], g2),
                ):
                    g.index_copy_(0, slots, rebase_e8m0_for_fp16(scales).to(device))
                    qc, qs = pack_ahead.permute(codes, scales, order)
                    q.index_copy_(0, slots, qc)
                    s.index_copy_(0, slots, qs)
        return cls(*dests, g1, g2, order, layout=layout)

    @classmethod
    def from_raw_host(
        cls, raw: torch.Tensor, device: torch.device, chunk: int = 32
    ) -> NativeExpertSet:
        """Registered-host set the QPN kernels read in place over PCIe. Same
        mechanism as the engine's expert cache (host_register + mapped_view,
        never a copy); only the per-expert global scales stay in HBM. Records
        are prepacked on the device ``chunk`` at a time and copied out."""
        order = qpn_fragment_order(_cuda_index(device))
        n = raw.size(0)
        shapes = cls._shapes(n)
        page = 4096
        spans = [(math.prod(sh) + page - 1) // page * page for sh in shapes]
        total = sum(spans)
        backing = torch.empty(total + page, dtype=torch.uint8)
        start = (-backing.data_ptr()) % page
        arena = backing[start : start + total]
        host_views, offset = [], 0
        for sh, span in zip(shapes, spans):
            host_views.append(arena[offset : offset + math.prod(sh)].view(sh))
            offset += span
        g1 = torch.empty(n, dtype=torch.float32, device=device)
        g2 = torch.empty(n, dtype=torch.float32, device=device)
        cls._fill(raw, device, order, host_views, g1, g2, chunk)
        lane = _cache_native()
        lane.host_register(arena.data_ptr(), total)
        mapped = lane.mapped_view(arena, _cuda_index(device))
        if mapped.data_ptr() != arena.data_ptr():
            raise RuntimeError("mapped host arena does not alias host memory (no UVA)")
        views, offset = [], 0
        for sh, span in zip(shapes, spans):
            views.append(mapped[offset : offset + math.prod(sh)].view(sh))
            offset += span
        out = cls(*views, g1, g2, order, (backing, arena))
        weakref.finalize(out, lane.host_unregister, arena.data_ptr())
        return out

    @property
    def num_slots(self) -> int:
        return self.q13.size(0)


_STAGED_FIELDS = ("q13", "s13", "q2", "s2", "g1", "g2")


@dataclass(frozen=True)
class PrefillStaging:
    """Two HBM banks of ``batch`` expert records plus the stream that fills
    them. One per card: prefill is eager and runs one layer at a time, and
    every layer's records have the same shape, so the layers of a card share
    it. (One per layer cost 2 x 32 x 4.87 MB x 20 layers = 5.8 GiB a card.)"""

    banks: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]
    copy_stream: torch.cuda.Stream

    def batch(self) -> int:
        return self.banks[0]["q13"].size(0)


_PREFILL_STAGING: dict[int, PrefillStaging] = {}


def prefill_staging(
    cold: NativeExpertSet, device: torch.device, batch: int
) -> PrefillStaging:
    """The staging of ``device``'s card, created on first use."""
    index = _cuda_index(device)
    staging = _PREFILL_STAGING.get(index)
    if staging is None:
        bank = lambda: {  # noqa: E731
            name: torch.empty((batch, *getattr(cold, name).shape[1:]),
                              dtype=getattr(cold, name).dtype, device=device)
            for name in _STAGED_FIELDS
        }
        staging = PrefillStaging((bank(), bank()), torch.cuda.Stream(device))
        _PREFILL_STAGING[index] = staging
    if staging.batch() != batch:
        raise ValueError(
            f"card {index} staging holds {staging.batch()} experts, asked {batch}"
        )
    for name in _STAGED_FIELDS:
        have = staging.banks[0][name].shape[1:]
        if have != getattr(cold, name).shape[1:]:
            raise ValueError(f"card {index} staging {name} {tuple(have)} != cold set")
    return staging


# -- WARM tier: production's IQ records ---------------------------
# One TP4 rank's rows of a projection, row-split (VLLM_V41_DOWN_ROWS=1):
# role -> (rows of all four ranks, rows of one rank, 256-weight blocks per row).
_IQ_ROWS = {"w1": (2304, 576, 20), "w3": (2304, 576, 20), "w2": (5120, 1280, 9)}
_IQ_FILES: dict[str, int] = {}  # slice-file descriptors, open for the process


@dataclass(frozen=True)
class IqShardSource:
    """Where one rank's rows of one projection of a layer's 384 IQ experts
    sit in a file: expert e's rows start at ``offset + e * expert_stride``."""

    role: str
    ggml_type: int
    fd: int
    offset: int
    expert_stride: int

    def __post_init__(self) -> None:
        if self.role not in _IQ_ROWS or self.ggml_type not in tiers.IQ_BLOCK_BYTES:
            raise ValueError(f"IQ shard {self.role!r} of GGML type {self.ggml_type!r}")
        if self.fd < 0 or self.offset < 0 or self.expert_stride < self.rows * self.row_bytes:
            raise ValueError(f"IQ shard {self.role}: bad file position")

    @property
    def rows(self) -> int:
        return _IQ_ROWS[self.role][1]

    @property
    def row_bytes(self) -> int:
        return _IQ_ROWS[self.role][2] * tiers.IQ_BLOCK_BYTES[self.ggml_type]

    @classmethod
    def from_gguf_tensor(cls, tensor, role: str, rank: int) -> IqShardSource:
        """This rank's rows inside the lane GGUF's [384, rows, row bytes] tensor."""
        from vllm.model_executor.layers.quantization.gguf_expert_storage import _source

        if role not in _IQ_ROWS or not 0 <= rank < 4:
            raise ValueError(f"IQ shard {role!r} for TP rank {rank}")
        all_rows, local_rows, blocks = _IQ_ROWS[role]
        kind = int(tensor.tensor_type)
        if kind not in tiers.IQ_BLOCK_BYTES:
            raise ValueError(f"routed-expert GGML type {kind} is not IQ1_M/IQ2_XXS/IQ2_XS")
        width = blocks * tiers.IQ_BLOCK_BYTES[kind]
        if tuple(tensor.data.shape) != (NUM_EXPERTS, all_rows, width):
            raise ValueError(
                f"{role} expert tensor is {tuple(tensor.data.shape)}, "
                f"want {(NUM_EXPERTS, all_rows, width)}"
            )
        source = _source(tensor)
        if source is None:
            raise ValueError(f"{role} expert tensor is not a file-backed memory map")
        fd, offset = source
        return cls(role, kind, fd, offset + rank * local_rows * width, all_rows * width)

    @classmethod
    def from_slice_file(cls, path: Path, role: str, ggml_type: int) -> IqShardSource:
        """A file holding exactly this rank's [384, rows, row bytes] slice."""
        import os

        key = str(path)
        if key not in _IQ_FILES:
            _IQ_FILES[key] = os.open(key, os.O_RDONLY)
        shard = cls(role, ggml_type, _IQ_FILES[key], 0, 0x7FFFFFFFFFFFFFFF)
        stride = shard.rows * shard.row_bytes
        if os.fstat(shard.fd).st_size != NUM_EXPERTS * stride:
            raise ValueError(f"{path}: size is not {NUM_EXPERTS} x {stride} bytes")
        return cls(role, ggml_type, shard.fd, 0, stride)

    def read(self, experts: list[int], out: np.ndarray) -> None:
        """The rows of ``experts`` back to back into ``out`` [n, rows, row bytes]."""
        from vllm.model_executor.layers.quantization.gguf_expert_storage import _read

        if out.shape != (len(experts), self.rows, self.row_bytes) or out.dtype != np.uint8:
            raise ValueError(f"IQ read buffer {out.shape} for {len(experts)} experts")
        length = self.rows * self.row_bytes
        _read(self.fd, [(self.offset + e * self.expert_stride, length) for e in experts], out)


@dataclass(frozen=True)
class IqLayerSource:
    """The three IQ shards of one layer for one TP rank."""

    w1: IqShardSource
    w3: IqShardSource
    w2: IqShardSource

    def __post_init__(self) -> None:
        if (self.w1.role, self.w3.role, self.w2.role) != ("w1", "w3", "w2"):
            raise ValueError("IQ layer source takes its shards as w1, w3, w2")
        if self.w1.ggml_type != self.w3.ggml_type:
            raise ValueError(
                f"gate type {self.w1.ggml_type} != up type {self.w3.ggml_type}: "
                "the IQ op takes one type for both"
            )

    @property
    def type13(self) -> int:
        return self.w1.ggml_type

    @property
    def type2(self) -> int:
        return self.w2.ggml_type

    @property
    def record_bytes(self) -> int:
        return tiers.iq_record_bytes(self.type13, self.type2)


@dataclass(frozen=True)
class IqWarmBank:
    """One layer's WARM experts on one card in production's device layout:
    w1, w3 uint8 [W, 576, 20 x block bytes], w2 uint8 [W, 1280, 9 x block
    bytes]; slot = rank of the expert among the layer's WARM ids."""

    w1: torch.Tensor
    w3: torch.Tensor
    w2: torch.Tensor
    type13: int
    type2: int

    def __post_init__(self) -> None:
        n = self.w1.shape[0] if self.w1.ndim == 3 else 0
        for role, bank, kind in (
            ("w1", self.w1, self.type13), ("w3", self.w3, self.type13), ("w2", self.w2, self.type2)
        ):
            if kind not in tiers.IQ_BLOCK_BYTES:
                raise ValueError(f"IQ bank {role}: GGML type {kind!r}")
            _, rows, blocks = _IQ_ROWS[role]
            want = (n, rows, blocks * tiers.IQ_BLOCK_BYTES[kind])
            if n < 1 or tuple(bank.shape) != want or bank.dtype != torch.uint8:
                raise ValueError(f"IQ bank {role} is {tuple(bank.shape)} {bank.dtype}, want {want}")
            if bank.device != self.w1.device:
                raise ValueError("IQ banks of one layer sit on different devices")

    @property
    def num_slots(self) -> int:
        return int(self.w1.shape[0])

    @classmethod
    def from_source(
        cls, source: IqLayerSource, experts: list[int], device: torch.device
    ) -> IqWarmBank:
        """Read the IQ records of ``experts`` (ascending ids) onto ``device``."""
        from vllm.model_executor.layers.quantization.gguf_native import empty_guarded_weight

        if not experts or experts != sorted(set(experts)) or not (
            0 <= experts[0] and experts[-1] < NUM_EXPERTS
        ):
            raise ValueError("warm experts must be distinct ascending ids in 0..383")
        banks = []
        for shard in (source.w1, source.w3, source.w2):
            shape = (len(experts), shard.rows, shard.row_bytes)
            host = torch.empty(shape, dtype=torch.uint8, pin_memory=device.type == "cuda")
            shard.read(experts, host.numpy())
            bank = empty_guarded_weight(shape, shard.ggml_type, device)
            bank.copy_(host)
            banks.append(bank)
        return cls(banks[0], banks[1], banks[2], source.type13, source.type2)


def split_maps(
    hot: list[int], cold: list[int], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """int32 [384] slot maps of a hot/cold partition, -1 where absent."""
    if sorted(hot + cold) != list(range(NUM_EXPERTS)):
        raise ValueError("hot and cold experts must partition 0..383")
    maps = []
    for ids in (hot, cold):
        m = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32)
        m[torch.tensor(ids, dtype=torch.long)] = torch.arange(len(ids), dtype=torch.int32)
        maps.append(m.to(device))
    return maps[0], maps[1]


@dataclass(frozen=True)
class WarmTier:
    """The WARM side of a three-tier layer: the IQ bank and the
    two extra slot maps, int32 [384], -1 where the expert is absent.
    ``host_slot_of_expert`` is the cold-set slot of each HOST expert;
    ``host_in_decode`` is true when the layer has one (a second QPN launch
    per projection over the host-RAM set). ``prefill`` is the layer's handle
    on production's IQ prefill over this bank, or None when
    prefill runs a WARM expert from its native record staged from host RAM.
    ``tail`` (required) says how decode joins the native and the IQ
    partial: the torch-op chain, or IQ slots from the group-plan kernel and
    one launch of nvfp4_8r_iq_tail (same FP32 output, bit for bit; needs the
    group-plan kernel)."""

    iq: IqWarmBank
    iq_slot_of_expert: torch.Tensor
    host_slot_of_expert: torch.Tensor
    host_in_decode: bool
    prefill: IqLayerPrefill | None
    tail: iqt.IqTail


class NativeV41Moe:
    """Rank-local V4.1 routed-expert MoE over a NativeExpertSet.

    ``slot_of_expert`` [384] int32 maps a global expert id to its slot in the
    set. Without ``cold`` every routed id must map to a slot (all resident).
    With ``cold`` (a host-resident set) and its ``cold_slot_of_expert``
    the two maps must partition the 384 ids; one compaction sorts hot slots
    first, and each projection runs the grouped kernel twice into the same
    slot rows: once over the HBM bank, once over the host bank with its
    groups rotated to the front (the kernel's grid covers min(S, E) groups).

    With ``warm`` (built by ``three_tier``) the cold set holds every
    non-HOT expert for prefill, but decode runs a WARM expert's routes in
    production's IQ op from the HBM bank; only HOST routes use the cold set.

    ``group_plan`` (required) says how ``forward`` builds the
    QPN launches' route plan: the tensor-op chain or the one-launch Triton
    kernel of nvfp4_8r_group_plan (same int32 tensors, bit for bit).
    ``forward_prefill`` always uses the chain (eager, any M).

    ``swiglu`` (required) says how ``forward`` computes the
    limited SwiGLU between the two QPN projections: the torch-op chain or the
    one-launch Triton kernel of nvfp4_8r_swiglu (same FP16 output, bit for
    bit). ``prefill_swiglu`` (required) makes the same choice for
    ``forward_prefill`` (eager, any M).

    ``prefill_rb`` (required) says which op runs
    ``forward_prefill``'s QPN launches: the installed op (rb2) or
    nvfp4_8r_qpn_rb's library at RB 4 (rb4; same FP16 output, bit for bit).
    """

    def __init__(
        self,
        experts: NativeExpertSet,
        slot_of_expert: torch.Tensor,
        max_tokens: int,
        cold: NativeExpertSet | None = None,
        cold_slot_of_expert: torch.Tensor | None = None,
        warm: WarmTier | None = None,
        *,
        group_plan: gplan.GroupPlan,
        swiglu: swig.Swiglu,
        prefill_swiglu: swig.Swiglu,
        prefill_rb: qrb.PrefillRb,
    ):
        group_plan = gplan.check_group_plan(group_plan)
        swiglu = swig.check_swiglu(swiglu)
        prefill_swiglu = swig.check_swiglu(prefill_swiglu)
        prefill_rb = qrb.check_prefill_rb(prefill_rb)
        if experts.layout is Layout.PACKED and (cold is not None or warm is not None):
            raise ValueError("packed576 requires all routed experts resident")
        if (cold is None) != (cold_slot_of_expert is None):
            raise ValueError("cold set and cold slot map come together")
        if warm is not None and cold is None:
            raise ValueError("a WARM tier needs the host-RAM native set for prefill")
        if not 0 < max_tokens <= _QPN_MAX_M:
            raise ValueError(f"max_tokens must be 1..{_QPN_MAX_M}")
        if slot_of_expert.shape != (NUM_EXPERTS,) or slot_of_expert.dtype != torch.int32:
            raise ValueError("slot_of_expert must be int32 [384]")
        dev = experts.q13.device
        self.experts = experts
        self.slot_of_expert = slot_of_expert.to(dev)
        self.max_tokens = max_tokens
        # Set by three_tier when the stats switch is on; None otherwise.
        self.stats: route_stats.RouteStats | None = None
        # Set around one call by a caller that sums a row's routes itself
        # (six_rows.py): forward returns them, and `kept` is their weights.
        self.keep_routes = False
        self.kept: torch.Tensor | None = None
        # The same caller's work plan for that call, when its router made one (v41route4_bind.Routes).
        self.planned: Routes | None = None
        self.cold = cold
        self.cold_slot_of_expert = None
        if cold is not None:
            assert cold_slot_of_expert is not None
            if cold.order != experts.order:
                raise ValueError("hot and cold sets use different fragment orders")
            both = (self.slot_of_expert >= 0).int() + (cold_slot_of_expert.to(dev) >= 0).int()
            if not bool((both == 1).all()):
                raise ValueError("hot and cold slot maps must partition the experts")
            self.cold_slot_of_expert = cold_slot_of_expert.to(dev)
        self.warm = None
        if warm is not None:
            assert self.cold_slot_of_expert is not None
            # Registers torch.ops.vllm.gguf_v41_original_expert_dp4a.
            from vllm.model_executor.layers.quantization import gguf_v41_moe  # noqa: F401

            iq_slot, host_slot = warm.iq_slot_of_expert.to(dev), warm.host_slot_of_expert.to(dev)
            for name, m in (("iq", iq_slot), ("host", host_slot)):
                if m.shape != (NUM_EXPERTS,) or m.dtype != torch.int32:
                    raise ValueError(f"{name} slot map must be int32 [384]")
            is_warm, is_host = iq_slot >= 0, host_slot >= 0
            not_hot = self.cold_slot_of_expert >= 0
            if bool((is_warm & is_host).any()) or not bool(((is_warm | is_host) == not_hot).all()):
                raise ValueError("WARM and HOST must partition the non-HOT experts")
            if not bool((host_slot[is_host] == self.cold_slot_of_expert[is_host]).all()):
                raise ValueError("a HOST expert's slot is its slot in the host-RAM set")
            n_warm = int(is_warm.sum())
            if n_warm != warm.iq.num_slots or sorted(iq_slot[is_warm].tolist()) != list(range(n_warm)):
                raise ValueError("the IQ slot map does not cover the IQ bank's slots")
            if warm.host_in_decode != bool(is_host.any()):
                raise ValueError("host_in_decode must say whether the layer has a HOST expert")
            if warm.iq.w1.device != dev:
                raise ValueError("the IQ bank and the hot set sit on different devices")
            if warm.prefill is not None and not warm.prefill.serves(warm.iq):
                raise ValueError("the IQ prefill handle was made for another bank")
            if type(warm.tail) is not iqt.IqTail:
                raise ValueError(f"{iqt.IQ_TAIL_KEY}: {warm.tail!r} is not an IqTail")
            if warm.tail is iqt.IqTail.FUSED and group_plan is not gplan.GroupPlan.KERNEL:
                raise ValueError(f"{iqt.IQ_TAIL_KEY} fused needs {gplan.GROUP_PLAN_KEY} kernel")
            self.warm = WarmTier(
                warm.iq, iq_slot, host_slot, warm.host_in_decode, warm.prefill, warm.tail
            )
        s = max_tokens * TOP_K
        # Three-tier: the QPN launches never write a WARM route's slot rows, so
        # those rows keep older values; zeros make the first ones finite and
        # the reduce multiplies them by 0.0.
        alloc = torch.empty if warm is None else torch.zeros
        self.y13 = alloc((s, 2 * TP_INTER), dtype=torch.float16, device=dev)
        # Columns 576..639 stay zero forever: they meet W2's zero padding.
        self.inter = torch.zeros((s, experts.layout.w2_k), dtype=torch.float16, device=dev)
        self.y2 = alloc((s, HIDDEN), dtype=torch.float16, device=dev)
        self.out = torch.empty((max_tokens, HIDDEN), dtype=torch.float32, device=dev)
        self.split13 = grouped_splitk(HIDDEN, experts.order)
        # Both W2 layouts preserve the padded path's eight 5-group splits.
        self.split2 = grouped_splitk(W2_K, experts.order)
        if experts.layout is Layout.PACKED:
            if experts.order is not QpnFragmentOrder.M8N8K4 or torch.cuda.get_device_capability(dev) != (7, 0):
                raise ValueError("packed576 requires SM70")
            _load_packed_qpn()
        self.act6 = envs.VLLM_V41_SWIGLU6 and swiglu is swig.Swiglu.KERNEL
        self.act_prefill = (
            envs.VLLM_V41_SWIGLU_TAIL and prefill_swiglu is swig.Swiglu.KERNEL
        )
        self.tile_decode = envs.VLLM_V41_EXPERT_DECODE
        self.tile_prefill = envs.VLLM_V41_EXPERT_PREFILL
        self.expert_panels = envs.VLLM_V41_EXPERT_PANELS
        self.w13_k64 = envs.VLLM_V41_EXPERT_W13_K64
        self.w2_k80 = envs.VLLM_V41_EXPERT_W2_K80
        if self.w2_k80:
            if not self.expert_panels:
                raise ValueError("VLLM_V41_EXPERT_W2_K80 requires expert panels")
            _load_w2_k80()
        self.reduce_prefill = envs.VLLM_V41_EXPERT_REDUCE_PREFILL
        self.inter_full = envs.VLLM_V41_EXPERT_INTER_FULL
        self.six_w13 = envs.VLLM_V41_EXPERT6_W13
        self.six_w2 = envs.VLLM_V41_EXPERT6_W2
        self.slim_six = envs.VLLM_V41_SLIM_EXPERTS6
        if self.slim_six:
            if not (self.six_w13 and self.six_w2):
                raise ValueError("VLLM_V41_SLIM_EXPERTS6 requires VLLM_V41_EXPERT6_W13 and VLLM_V41_EXPERT6_W2")
            from vllm.model_executor.kernels import v41slimx_bind

            v41slimx_bind._library()  # a missing or changed library stops the boot
        if (self.tile_decode or self.tile_prefill or self.expert_panels
                or self.w13_k64 or self.reduce_prefill or self.six_w13 or self.six_w2 or self.act6 or self.act_prefill):
            if (experts.layout is not Layout.PACKED or experts.num_slots != NUM_EXPERTS
                    or self.split13 != 8 or self.split2 != 8):
                raise ValueError("expert tiles require all 384 packed576 experts and eight splits")
            _load_tiles()
            if (self.act6 or self.act_prefill) and not hasattr(torch.ops.v41tiles, "swiglu"):
                raise RuntimeError("v41tiles did not register swiglu")
            if self.six_w13 and not hasattr(torch.ops.v41tiles, "w13_six"):
                raise RuntimeError("v41tiles did not register w13_six")
            if self.six_w2 and not hasattr(torch.ops.v41tiles, "w2_six"):
                raise RuntimeError("v41tiles did not register w2_six")
            if self.reduce_prefill and not hasattr(torch.ops.v41tiles, "reduce_prefill"):
                raise RuntimeError("v41tiles did not register reduce_prefill")
            if self.w13_k64 and not hasattr(torch.ops.v41tiles, "w13_k64"):
                raise RuntimeError("v41tiles did not register w13_k64")
            if self.expert_panels and not all(
                hasattr(torch.ops.v41tiles, op) for op in ("w13_panels", "w2_panels")
            ):
                raise RuntimeError("v41tiles did not register both expert panel projections")
        self.group6 = envs.VLLM_V41_GROUP6
        self.group_prefill = envs.VLLM_V41_GROUP_PREFILL
        if self.group6 or self.group_prefill:
            from vllm.model_executor.kernels import v41astra

            if experts.num_slots != NUM_EXPERTS or self.cold is not None or self.warm is not None:
                raise ValueError("Astra group plans require all 384 experts resident")
            if self.group6 and group_plan is not gplan.GroupPlan.KERNEL:
                raise ValueError("six-row groups require the kernel group plan buffers")
            v41astra.load()
        self.group_plan = group_plan
        # Built (and its kernel compiled) here, before any graph capture.
        self._planner = (
            gplan.GroupPlanner(self._plan_keys(), max_tokens, dev)
            if group_plan is gplan.GroupPlan.KERNEL else None
        )
        self.swiglu = swiglu
        self.prefill_swiglu = prefill_swiglu
        self.prefill_rb = prefill_rb
        if prefill_rb is qrb.PrefillRb.RB4:
            qrb.load_library()  # refuses a missing or different library
        # Compiled here too, before any graph capture.
        self._swiglu_kernel = (
            swig.SwigluKernel(max_tokens, TOP_K, dev, out_cols=experts.layout.w2_k)
            if swiglu is swig.Swiglu.KERNEL else None
        )
        # The fused tail of a three-tier layer, compiled here as well.
        self._iq_tail = (
            iqt.IqTailKernel(max_tokens, dev)
            if self.warm is not None and self.warm.tail is iqt.IqTail.FUSED else None
        )

    def _plan_keys(self) -> gplan.PlanKeys:
        """The kernel's inputs: the same keys as _groups / _split_groups / _tier_groups."""
        if self.cold is None:
            return gplan.ResidentKeys(self.slot_of_expert)
        assert self.cold_slot_of_expert is not None
        nh, nc = self.experts.num_slots, self.cold.num_slots
        if self.warm is None:
            return gplan.SplitKeys(self.slot_of_expert, self.cold_slot_of_expert, nh, nc, True)
        split = gplan.SplitKeys(self.slot_of_expert, self.warm.host_slot_of_expert, nh, nc,
                                self.warm.host_in_decode)
        if self.warm.tail is iqt.IqTail.FUSED:
            # The same plan, and the IQ slot of every route in the same launch.
            return gplan.TierKeys(split, self.warm.iq_slot_of_expert)
        return split

    @classmethod
    def three_tier(
        cls,
        experts: NativeExpertSet,
        cold: NativeExpertSet,
        iq: IqWarmBank,
        tier: np.ndarray,
        max_tokens: int,
        prefill: IqLayerPrefill | None,
        *,
        group_plan: gplan.GroupPlan,
        swiglu: swig.Swiglu,
        prefill_swiglu: swig.Swiglu,
        prefill_rb: qrb.PrefillRb,
        iq_tail: iqt.IqTail,
    ) -> NativeV41Moe:
        """The layer of one tier array (int8 [384] of tiers.Tier): ``experts``
        holds the HOT experts, ``cold`` every non-HOT one, ``iq`` the WARM
        ones, each in ascending expert id. All four slot maps come from the
        one array, so they cannot disagree. ``prefill`` and ``iq_tail``: see
        WarmTier."""
        maps = tiers.slot_maps(tier)
        counts = [int((tier == t).sum()) for t in (tiers.Tier.HOT, tiers.Tier.WARM, tiers.Tier.HOST)]
        if counts[0] == 0 or counts[1] == 0:
            raise ValueError("a three-tier layer needs a HOT and a WARM expert")
        if (experts.num_slots, cold.num_slots, iq.num_slots) != (
            counts[0], counts[1] + counts[2], counts[1]
        ):
            raise ValueError(
                f"banks hold {experts.num_slots} hot / {cold.num_slots} host-RAM / "
                f"{iq.num_slots} IQ experts; the tier array has {counts} HOT/WARM/HOST"
            )
        dev = experts.q13.device
        to = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
        moe = cls(
            experts, to(maps.hot), max_tokens, cold=cold, cold_slot_of_expert=to(maps.cold),
            warm=WarmTier(iq, to(maps.iq), to(maps.host), counts[2] > 0, prefill, iq_tail),
            group_plan=group_plan, swiglu=swiglu, prefill_swiglu=prefill_swiglu,
            prefill_rb=prefill_rb,
        )
        if _STATS:
            moe.stats = route_stats.RouteStats(tier, dev)
        return moe

    @staticmethod
    def _compact(flat: torch.Tensor):
        # Same device-side compaction as Nvfp4SkinnySm70Experts._apply_grouped.
        n = flat.numel()
        dev = flat.device
        perm = torch.argsort(flat, stable=True).to(torch.int32)
        sorted_e = flat[perm.long()]
        new_group = torch.ones(n, dtype=torch.bool, device=dev)
        new_group[1:] = sorted_e[1:] != sorted_e[:-1]
        gidx = torch.cumsum(new_group, 0) - 1
        goff = torch.full((n + 1,), n, dtype=torch.int64, device=dev)
        goff.scatter_reduce_(
            0, gidx, torch.arange(n, dtype=torch.int64, device=dev), reduce="amin"
        )
        gids = torch.zeros(n, dtype=torch.int64, device=dev)
        gids.scatter_(0, gidx, sorted_e)
        return perm, gids, goff, sorted_e, new_group

    def _groups(self, ids: torch.Tensor):
        flat = self.slot_of_expert[ids.reshape(-1).long()].long()
        perm, gids, goff, _, _ = self._compact(flat)
        return [(self.experts, perm, gids.to(torch.int32), goff.to(torch.int32))]

    def _split_groups(self, ids: torch.Tensor):
        assert self.cold is not None and self.cold_slot_of_expert is not None
        flat_ids = ids.reshape(-1).long()
        hot = self.slot_of_expert[flat_ids].long()
        nh = self.experts.num_slots
        key = torch.where(hot >= 0, hot, nh + self.cold_slot_of_expert[flat_ids].long())
        perm, gids, goff, sorted_e, new_group = self._compact(key)
        n = key.numel()
        count_hot = (key < nh).sum()
        groups_hot = (new_group & (sorted_e < nh)).sum()
        gids_h = torch.where(gids < nh, gids, 0).to(torch.int32)
        goff_h = torch.minimum(goff, count_hot).to(torch.int32)
        idx = (torch.arange(n + 1, device=key.device) + groups_hot).clamp(max=n)
        goff_c = goff[idx].to(torch.int32)
        gids_c = (gids[idx[:n].clamp(max=n - 1)] - nh).clamp(min=0).to(torch.int32)
        return [(self.experts, perm, gids_h, goff_h), (self.cold, perm, gids_c, goff_c)]

    def _tier_groups(self, ids: torch.Tensor):
        """QPN launches of a three-tier layer: the HOT routes over the HBM set
        and, if the layer has a HOST tier, the HOST routes over the host-RAM
        set. One compaction keys HOT slots first, then HOST slots, then one
        sentinel for every WARM route; clamping the group offsets to the count
        of HOT (or of native) routes empties the sentinel group and every
        later one, and the kernel skips empty groups."""
        assert self.warm is not None and self.cold is not None
        flat = ids.reshape(-1).long()
        n = flat.numel()
        nh, nc = self.experts.num_slots, self.cold.num_slots
        hot = self.slot_of_expert[flat].long()
        host = self.warm.host_slot_of_expert[flat].long()
        key = torch.where(hot >= 0, hot, torch.where(host >= 0, nh + host, nh + nc))
        perm, gids, goff, sorted_e, new_group = self._compact(key)
        count_hot = (key < nh).sum()
        gids_h = torch.where(gids < nh, gids, 0).to(torch.int32)
        goff_h = torch.minimum(goff, count_hot).to(torch.int32)
        launches = [(self.experts, perm, gids_h, goff_h)]
        if self.warm.host_in_decode:
            count_native = (key < nh + nc).sum()
            groups_hot = (new_group & (sorted_e < nh)).sum()
            idx = (torch.arange(n + 1, device=key.device) + groups_hot).clamp(max=n)
            goff_c = torch.minimum(goff[idx], count_native).to(torch.int32)
            gids_c = (gids[idx[:n].clamp(max=n - 1)] - nh).clamp(min=0, max=nc - 1).to(torch.int32)
            launches.append((self.cold, perm, gids_c, goff_c))
        return launches

    def _route_plan(self, topk_ids: torch.Tensor):
        """([(bank, perm, gids, goff)] of the QPN launches of one decode call,
        the IQ slot of every route as int32 [6 M] when the plan kernel writes
        it (a three-tier layer with the fused tail) and None otherwise)."""
        if (made := self.planned) is not None:
            if topk_ids.data_ptr() != made.experts.data_ptr():
                raise RuntimeError("VLLM_V41_ROUTE4: the plan belongs to other experts")
            return [(self.experts, made.perm, made.groups, made.starts)], None
        if self._planner is not None:
            if self.group6 and topk_ids.shape == (6, TOP_K):
                b = self._planner.buffers
                n = 6 * TOP_K
                perm, gids, offsets = b.perm[:n], b.gids_hot[:n], b.goff_hot[: n + 1]
                torch.ops.v41astra.group6(topk_ids, self.slot_of_expert, perm, gids, offsets)
                return [(self.experts, perm, gids, offsets)], None
            plan = self._planner.plan(topk_ids)
            launches = [(self.experts, plan.perm, plan.gids_hot, plan.goff_hot)]
            if plan.host is not None:
                assert self.cold is not None
                launches.append((self.cold, plan.perm, *plan.host))
            return launches, plan.iq
        if self.warm is not None:
            return self._tier_groups(topk_ids), None
        if self.cold is None:
            return self._groups(topk_ids), None
        return self._split_groups(topk_ids), None

    def _launches(self, topk_ids: torch.Tensor):
        """[(bank, perm, gids, goff)] of the QPN launches of one decode call."""
        return self._route_plan(topk_ids)[0]

    def _iq_routes(
        self, topk_ids: torch.Tensor, topk_weights: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(IQ slot of each route or -1, router weights with WARM routes 0.0)."""
        assert self.warm is not None
        iq_ids = self.warm.iq_slot_of_expert[topk_ids.long()]
        return iq_ids, torch.where(iq_ids < 0, topk_weights, 0.0)

    def _iq_partial(
        self, x: torch.Tensor, iq_ids: torch.Tensor, topk_weights: torch.Tensor
    ) -> torch.Tensor:
        """Production's IQ op over the WARM routes; it drops ids < 0."""
        assert self.warm is not None
        iq = self.warm.iq
        return torch.ops.vllm.gguf_v41_original_expert_dp4a(
            x, iq_ids, topk_weights, iq.w1, iq.w3, iq.w2, iq.type13, iq.type2, 0, SWIGLU_LIMIT
        )

    def forward(
        self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor
    ) -> torch.Tensor:
        """x fp16 [M, 5120] -> this rank's FP32 partial [M, 5120] (a buffer
        view; a new tensor for a three-tier layer with the torch tail)."""
        m = x.size(0)
        if not 0 < m <= self.max_tokens or topk_ids.shape != (m, TOP_K):
            raise ValueError(f"bad routing shape {tuple(topk_ids.shape)} for M={m}")
        if x.dtype != torch.float16 or topk_weights.dtype != torch.float32:
            raise ValueError("x must be fp16 and topk_weights fp32")
        s = m * TOP_K
        launches, iq_plan = self._route_plan(topk_ids)
        if self.stats is not None:
            self.stats.count(topk_ids)
        y13, inter, y2, out = self.y13[:s], self.inter[:s], self.y2[:s], self.out[:m]
        tiled = self.tile_decode and m >= 6
        # Each launch writes only the slot rows of its own groups.
        slim_six = self.slim_six and m == 6
        if slim_six:
            from vllm.model_executor.kernels.v41slimx_bind import six
        for e, perm, gids, goff in launches:
            if slim_six:
                six(False, x, e.q13, e.s13, e.g1, perm, gids, goff, y13)
            elif self.six_w13 and m == 6:
                torch.ops.v41tiles.w13_six(x, e.q13, e.s13, e.g1, perm, gids, goff, y13)
            elif tiled:
                torch.ops.v41tiles.w13(x, e.q13, e.s13, e.g1, perm, gids, goff, y13)
            else:
                torch.ops._C.skinny_moe_qpn_sm70(
                    x, e.q13, e.s13, e.g1, perm, gids, goff, TOP_K, y13, False, m,
                    self.split13, 1, int(e.order),
                )
        if self.act6 and m == 6:
            torch.ops.v41tiles.swiglu(y13, inter)
        elif self._swiglu_kernel is not None:
            self._swiglu_kernel(y13, inter)
        else:
            g = y13[:, :TP_INTER].float().clamp(max=SWIGLU_LIMIT)
            u = y13[:, TP_INTER:].float().clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
            inter[:, :TP_INTER].copy_(torch.nn.functional.silu(g) * u)
        if slim_six:
            for e, perm, gids, goff in launches:
                six(True, inter, e.q2, e.s2, e.g2, perm, gids, goff, y2)
        elif self.six_w2 and m == 6:
            for e, perm, gids, goff in launches:
                torch.ops.v41tiles.w2_six(inter, e.q2, e.s2, e.g2, perm, gids, goff, y2)
        elif tiled:
            for e, perm, gids, goff in launches:
                torch.ops.v41tiles.w2(inter, e.q2, e.s2, e.g2, perm, gids, goff, y2)
        elif self.experts.layout is Layout.PACKED:
            for e, perm, gids, goff in launches:
                torch.ops.v41qpn576.w2(
                    inter, e.q2, e.s2, e.g2, perm, gids, goff, TOP_K, y2, m, 2,
                )
        else:
            for e, perm, gids, goff in launches:
                torch.ops._C.skinny_moe_qpn_sm70(
                    inter, e.q2, e.s2, e.g2, perm, gids, goff, TOP_K, y2, True, m,
                    self.split2, 1, int(e.order),
                )
        if self.warm is not None:
            # Both partials are additive: the native one is this rank's K
            # slice of every native route on all rows, the IQ one the full-K
            # result of every WARM route on this rank's rows.
            if self._iq_tail is not None:
                # The plan kernel wrote the IQ slots; one launch sums
                # the native rows (a WARM route's weight is 0.0) and adds the
                # IQ partial into the layer's buffer.
                assert iq_plan is not None
                part = self._iq_partial(x, iq_plan.view(m, TOP_K), topk_weights)
                self._iq_tail(y2, topk_weights.contiguous(), iq_plan, part, out)
                return out
            iq_ids, w_native = self._iq_routes(topk_ids, topk_weights)
            _mtp_weighted_reduce(y2, w_native.contiguous(), out)
            return out + self._iq_partial(x, iq_ids, topk_weights).float()
        if self.keep_routes:
            self.kept = topk_weights.contiguous()
            return y2
        _mtp_weighted_reduce(y2, topk_weights.contiguous(), out)
        return out

    # -- prefill (eager, any M) -------------------------------------------
    def _stage_buffers(self, batch: int) -> PrefillStaging:
        """This card's prefill staging (shared by every layer on the card)."""
        c = self.cold
        assert c is not None
        return prefill_staging(c, self.experts.q13.device, batch)

    def _prefill_inter(self, m: int, dev: torch.device) -> torch.Tensor:
        # The prefill SwiGLU kernel overwrites all 576 columns of each
        # resident route. Padded W2 still needs zeros in columns 576..639.
        layout = self.experts.layout
        full = (
            self.inter_full
            and 1024 <= m <= 4096
            and layout is Layout.PACKED
            and layout.w2_k == TP_INTER
            and self.experts.num_slots == NUM_EXPERTS
            and self.cold is None
            and self.warm is None
            and self.prefill_swiglu is swig.Swiglu.KERNEL
        )
        alloc = torch.empty if full else torch.zeros
        return alloc((m * TOP_K, layout.w2_k), dtype=torch.float16, device=dev)

    def forward_prefill(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        batch_experts: int = 32,
        shared: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Any-M eager path (prefill chunks; never graph-captured).

        With ``shared``, the shared expert's FP16 output, the result is FP16:
        shared + half(routed sum), as the caller would have added them.

        Hot experts run from HBM. The cold experts this chunk routes to are
        staged from host RAM into HBM in batches of ``batch_experts`` by a
        copy stream, double-buffered so batch i + 1 copies while batch i
        computes; each cold expert crosses PCIe once per chunk (W13 bytes in
        the first pass, W2 bytes in the second). Returns a new FP32 tensor.

        With the WARM tier's IQ prefill handle only HOST
        experts are staged: a WARM route gets router weight 0.0 in the native
        reduce and runs from its IQ record in HBM instead, as in decode. The
        four TP ranks then call this in step (the IQ part takes NCCL turns).
        """
        m = x.size(0)
        if topk_ids.shape != (m, TOP_K) or x.dtype != torch.float16:
            raise ValueError("prefill takes fp16 x [M, 5120] and top-6 ids")
        if topk_weights.dtype != torch.float32:
            raise ValueError("topk_weights must be fp32")
        dev, s = x.device, m * TOP_K
        trace = _PREFILL_TRACE
        started = _mark(dev) if trace is not None else 0.0
        staged_experts, seconds_staged, seconds_iq = 0, 0.0, 0.0
        iq_prefill = self.warm.prefill if self.warm is not None else None
        flat = topk_ids.reshape(-1)
        if self.group_prefill and 0 < m <= 4096:
            # All experts are resident. No sentinel or HOST plan.
            perm = torch.empty(s, device=dev, dtype=torch.int32)
            gids = torch.empty_like(perm)
            goff = torch.empty(s + 1, device=dev, dtype=torch.int32)
            torch.ops.v41astra.group_prefill(topk_ids, self.slot_of_expert, perm, gids, goff)
            hot_launch = (perm, gids, goff)
        else:
            flat = flat.long()
            nh = self.experts.num_slots
            hot = self.slot_of_expert[flat].long()
            hot_key = torch.where(hot >= 0, hot, nh)
            perm, gids, goff, _, _ = self._compact(hot_key)
            count = (hot_key < nh).sum()
            hot_launch = (perm, torch.where(gids < nh, gids, 0).to(torch.int32),
                          torch.minimum(goff, count).to(torch.int32))
        cold_launches = []
        if self.cold is not None:
            assert self.cold_slot_of_expert is not None
            if iq_prefill is None:
                cold = self.cold_slot_of_expert[flat].long()
            else:  # a HOST expert's slot is its slot in the host-RAM set
                assert self.warm is not None
                cold = self.warm.host_slot_of_expert[flat].long()
            used = torch.unique(cold[cold >= 0]).tolist()  # host sync: eager path
            staged_experts = len(used)
            local = torch.full((self.cold.num_slots,), -1, dtype=torch.int64, device=dev)
            for i in range(0, len(used), batch_experts):
                ids = torch.tensor(used[i : i + batch_experts], dtype=torch.int64, device=dev)
                local.fill_(-1)
                local[ids] = torch.arange(ids.numel(), device=dev)
                lk = torch.where(cold >= 0, local[cold.clamp(min=0)], -1)
                key = torch.where(lk >= 0, lk, batch_experts)
                bperm, bgids, bgoff, _, _ = self._compact(key)
                bcount = (key < batch_experts).sum()
                cold_launches.append((
                    ids, bperm, torch.where(bgids < batch_experts, bgids, 0).to(torch.int32),
                    torch.minimum(bgoff, bcount).to(torch.int32),
                ))
        inter = self._prefill_inter(m, dev)
        e = self.experts
        # Peak HBM of this call: each pass's output is allocated when the pass
        # starts, and y13 with the activation's FP32 temporaries is freed
        # before y2 exists. With all of them alive at once a full chunk held
        # 1.21 GiB here and a stage-0 card ran out at the activation;
        # now 0.63 GiB.
        y2 = None
        for names, slot_major, split in (
            (("q13", "s13", "g1"), False, self.split13),
            (("q2", "s2", "g2"), True, self.split2),
        ):
            first = names[0] == "q13"
            if first:
                xin = x
                y = torch.empty((s, 2 * TP_INTER), dtype=torch.float16, device=dev)
            else:
                xin = inter
                # IQ prefill: no launch writes a WARM route's y2 row; zeros
                # keep it finite and the reduce multiplies it by 0.0. (Its y13
                # and inter rows are never read: the W2 launches read only
                # their own groups' rows.)
                y = y2 = (torch.empty if iq_prefill is None else torch.zeros)(
                    (s, HIDDEN), dtype=torch.float16, device=dev
                )
            q, sc, g = names
            if first and self.w13_k64 and 192 <= m <= 4096:
                torch.ops.v41tiles.w13_k64(xin, e.q13, e.s13, e.g1, *hot_launch, y)
            elif not first and self.w2_k80 and 192 <= m <= 4096:
                torch.ops.v41pfw2.w2(xin, e.q2, e.s2, e.g2, *hot_launch, y)
            elif self.expert_panels and 192 <= m <= 4096:
                op = torch.ops.v41tiles.w13_panels if first else torch.ops.v41tiles.w2_panels
                op(xin, getattr(e, q), getattr(e, sc), getattr(e, g), *hot_launch, y)
            elif self.tile_prefill and m > 6:
                op = torch.ops.v41tiles.w13 if first else torch.ops.v41tiles.w2
                op(xin, getattr(e, q), getattr(e, sc), getattr(e, g), *hot_launch, y)
            elif not first and e.layout is Layout.PACKED:
                rb = 4 if self.prefill_rb is qrb.PrefillRb.RB4 else 2
                torch.ops.v41qpn576.w2(xin, e.q2, e.s2, e.g2, *hot_launch, TOP_K, y, m, rb)
            else:
                qrb.prefill_qpn(
                    self.prefill_rb, xin, getattr(e, q), getattr(e, sc), getattr(e, g), *hot_launch,
                    TOP_K, y, slot_major, m, split, 1, int(e.order),
                )
            if cold_launches:
                mark = _mark(dev) if trace is not None else 0.0
                self._run_cold(cold_launches, names, xin, y, slot_major, split, m, batch_experts)
                if trace is not None:
                    seconds_staged += _mark(dev) - mark
            if first and self.act_prefill and 7 <= m <= 36:
                torch.ops.v41tiles.swiglu(y, inter)
            elif first and self.prefill_swiglu is swig.Swiglu.KERNEL:
                # D3: one launch, the same FP16 bits as the chain below, and no
                # FP32 temporaries.
                swig.swiglu_into(y, inter)
            elif first:
                g13 = y[:, :TP_INTER].float().clamp(max=SWIGLU_LIMIT)
                u13 = y[:, TP_INTER:].float().clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
                inter[:, :TP_INTER].copy_(torch.nn.functional.silu(g13) * u13)
                del g13, u13
            del y, xin
        assert y2 is not None
        del inter
        if shared is not None:
            if iq_prefill is not None:
                raise RuntimeError("VLLM_V41_FFN_SUM needs every expert on the card")
            from vllm.model_executor.kernels.v41_layer_sums import ffn_sum

            return ffn_sum(y2, topk_weights.contiguous(), shared)
        out = torch.empty((m, HIDDEN), dtype=torch.float32, device=dev)
        if iq_prefill is None:
            if self.reduce_prefill and 1024 <= m <= 4096:
                torch.ops.v41tiles.reduce_prefill(y2, topk_weights.contiguous(), out)
            else:
                _mtp_weighted_reduce(y2, topk_weights.contiguous(), out)
        else:
            # Additive partials, as in decode: the native one is this rank's
            # K slice of every HOT and HOST route on all rows, the IQ one the
            # full-K result of every WARM route on this rank's rows.
            iq_ids, w_native = self._iq_routes(topk_ids, topk_weights)
            _mtp_weighted_reduce(y2, w_native.contiguous(), out)
            del y2  # not held across the IQ part's own workspace
            mark = _mark(dev) if trace is not None else 0.0
            out.add_(iq_prefill.partial(x, iq_ids, topk_weights))
            if trace is not None:
                seconds_iq = _mark(dev) - mark
        if trace is not None:
            trace.add(m, staged_experts, seconds_staged, seconds_iq, _mark(dev) - started)
        return out

    def _run_cold(self, launches, names, xin, y, slot_major, split, m, batch):
        c = self.cold
        assert c is not None
        staging = self._stage_buffers(batch)
        bufs = staging.banks
        compute, copy = torch.cuda.current_stream(), staging.copy_stream
        free = [torch.cuda.Event(), torch.cuda.Event()]
        for ev in free:
            ev.record(compute)
        for i, (ids, perm, gids, goff) in enumerate(launches):
            buf = bufs[i % 2]
            copy.wait_event(free[i % 2])  # the previous batch in this buffer is done
            with torch.cuda.stream(copy):
                for name in names:
                    torch.index_select(getattr(c, name), 0, ids, out=buf[name][: ids.numel()])
                ready = torch.cuda.Event()
                ready.record(copy)
            compute.wait_event(ready)
            q, sc, g = (buf[n] for n in names)
            qrb.prefill_qpn(
                self.prefill_rb, xin, q, sc, g, perm, gids, goff, TOP_K, y, slot_major, m, split, 1,
                int(c.order),
            )
            free[i % 2] = torch.cuda.Event()
            free[i % 2].record(compute)
            # Index tensors are used on the copy stream: keep them alive.
            ids.record_stream(copy)


def choose_residency(
    decode_counts: np.ndarray, layers: range, hot_budget_bytes: int
) -> dict[int, tuple[list[int], list[int]]]:
    """Per-layer (hot, cold) expert ids for one pipeline stage's TP rank.

    The stage's least-routed experts by the decode tally go to host RAM until
    the hot experts fit ``hot_budget_bytes`` per card (one TP slice each).
    Ties break by (layer, expert) so the choice is deterministic. Counts stay
    in memory; only ids leave this function.
    """
    if decode_counts.ndim != 2 or decode_counts.shape[1] != NUM_EXPERTS:
        raise ValueError(f"decode tally must be [layers, 384], got {decode_counts.shape}")
    if hot_budget_bytes <= 0:
        raise ValueError("hot budget must be positive")
    total = len(layers) * NUM_EXPERTS
    max_hot = hot_budget_bytes // EXPERT_BYTES
    n_cold = max(0, total - max_hot)
    ranked = sorted(
        (int(decode_counts[layer, e]), layer, e) for layer in layers for e in range(NUM_EXPERTS)
    )
    cold = {(layer, e) for _, layer, e in ranked[:n_cold]}
    return {
        layer: (
            [e for e in range(NUM_EXPERTS) if (layer, e) not in cold],
            [e for e in range(NUM_EXPERTS) if (layer, e) in cold],
        )
        for layer in layers
    }


REQUIRED_KEYS = (
    "nvfp4_8r_packs", "nvfp4_8r_reserve_bytes", tiers.RESIDENCY_KEY, tiers.PREFILL_WARM_KEY,
    gplan.GROUP_PLAN_KEY, swig.SWIGLU_KEY, swig.PREFILL_SWIGLU_KEY, qrb.PREFILL_RB_KEY,
)
# Exactly one: the private tally the planner ranks by, or a fixed tier map.
TIER_SOURCE_KEYS = ("nvfp4_8r_tally", tiers.TIER_MAP_KEY)
EXTRA_KEYS = REQUIRED_KEYS + TIER_SOURCE_KEYS
# Valid only beside EXTRA_KEYS, and only for the residency that needs them.
CONDITIONAL_KEYS = (tiers.HOST_SHARE_KEY, iqt.IQ_TAIL_KEY)
TALLY_PHASE = "teacher"  # the phase of the tally file that stands for decode routing


def _parse_reserve(raw: object) -> dict[int, int]:
    """{first layer of a stage: positive bytes}; keys may arrive as text."""
    bad = ValueError(
        "nvfp4_8r_reserve_bytes must map each stage's first layer to a positive "
        f"int of bytes, got {raw!r}"
    )
    if not isinstance(raw, dict) or not raw:
        raise bad
    out: dict[int, int] = {}
    for key, value in raw.items():
        if type(key) is str and key.isdecimal():
            key = int(key)
        if type(key) is not int or key < 0 or type(value) is not int or value <= 0:
            raise bad
        if key in out:
            raise bad
        out[key] = value
    return out


@dataclass(frozen=True)
class TallySource:
    """Tiers planned at load from the free HBM and this decode tally (private)."""

    path: Path


@dataclass(frozen=True, eq=False)
class TierMapSource:
    """Tiers fixed by a tier map file: no tally, no planning."""

    path: Path
    tier_map: tiers.TierMap


TierSource = TallySource | TierMapSource


@dataclass(frozen=True)
class NativePackConfig:
    """model-loader-extra-config for native experts, parsed once at the loader.

    ``reserve_by_stage`` is the per-card HBM kept free after dense weights
    load (KV cache, CUDA graphs, drafter, prefill staging, transients), one
    value per pipeline stage keyed by the stage's first layer: the stages
    need different head-room (the last stage also holds the drafter and the
    head). The hot expert budget is the measured free HBM minus this, never
    a constant. ``residency`` says which tiers a stage's experts are split
    into: two_tier is the hot/cold build, the other two add the
    production IQ record as a WARM tier in HBM. ``prefill_warm`` says which
    record of a WARM expert prefill computes with; iq with
    two_tier cannot be constructed. ``tier_source`` says where the tiers come
    from: the tally (planned at load) or a tier map (hot_iq only).
    ``group_plan`` says how decode builds the QPN route plan:
    chain or kernel, no default, whichever the tier source. ``swiglu`` says
    how decode computes the limited SwiGLU: chain or kernel,
    no default, independent of ``group_plan``. ``prefill_swiglu`` makes the
    same choice for prefill, no default, independent of ``swiglu``.
    ``prefill_rb`` says which op runs prefill's QPN launches:
    rb2 or rb4, no default, independent of every other key.
    ``iq_tail`` says how a
    three-tier layer's decode joins its native and IQ partials:
    torch or fused, no default, an IqTail exactly when the residency has a
    WARM tier and None for two_tier; fused needs the group-plan kernel.
    """

    packs: Path
    tier_source: TierSource
    reserve_by_stage: dict[int, int]
    residency: tiers.Residency
    prefill_warm: tiers.PrefillWarm
    group_plan: gplan.GroupPlan
    swiglu: swig.Swiglu
    iq_tail: iqt.IqTail | None
    prefill_swiglu: swig.Swiglu
    prefill_rb: qrb.PrefillRb

    packed: PackedPack | None = None

    @property
    def layout(self) -> Layout:
        return Layout.PADDED if self.packed is None else Layout.PACKED

    def __post_init__(self) -> None:
        if self.packed is not None:
            self.packed.require_complete()
            if self.packed.root != self.packs or not isinstance(self.residency, tiers.TwoTier):
                raise ValueError("packed576 requires the configured pack and two_tier residency")
        tiers.check_prefill_warm(self.prefill_warm, self.residency)
        gplan.check_group_plan(self.group_plan)
        swig.check_swiglu(self.swiglu)
        swig.check_swiglu(self.prefill_swiglu)
        qrb.check_prefill_rb(self.prefill_rb)
        iqt.check_iq_tail(self.iq_tail, self.residency, self.group_plan)
        if isinstance(self.tier_source, TierMapSource) and not isinstance(self.residency, tiers.HotIq):
            raise ValueError(
                f"{tiers.TIER_MAP_KEY} serves {tiers.RESIDENCY_KEY} hot_iq only, got {self.residency!r}"
            )

    @property
    def tally(self) -> Path:
        """The tally's path; a tier-map config has none."""
        if not isinstance(self.tier_source, TallySource):
            raise ValueError(f"this config takes its tiers from {self.tier_source.path}, not a tally")
        return self.tier_source.path

    def warm_iq_tail(self) -> iqt.IqTail:
        """The IQ tail of a config with a WARM tier; two_tier has none."""
        if self.iq_tail is None:
            raise ValueError(f"{tiers.RESIDENCY_KEY} two_tier has no {iqt.IQ_TAIL_KEY}")
        return self.iq_tail

    def reserve_for(self, layers: range) -> int:
        if layers.start not in self.reserve_by_stage:
            raise ValueError(
                f"nvfp4_8r_reserve_bytes has no entry for the stage starting at "
                f"layer {layers.start} (has {sorted(self.reserve_by_stage)})"
            )
        return self.reserve_by_stage[layers.start]

    @classmethod
    def from_extra(cls, extra: dict) -> NativePackConfig | None:
        layout = requested_layout(os.environ.get(SWITCH, "0"))
        present = [k for k in EXTRA_KEYS if k in extra]
        if not present:
            if layout is Layout.PACKED:
                raise ValueError(f"{SWITCH}=1 requires a {PACKED_FORMAT} pack")
            stray = [k for k in CONDITIONAL_KEYS if k in extra]
            if stray:
                raise ValueError(f"{stray} need the nvfp4_8r pack keys {list(EXTRA_KEYS)}")
            return None
        missing = sorted(set(REQUIRED_KEYS) - set(present))
        sources = [k for k in TIER_SOURCE_KEYS if k in extra]
        if missing:
            raise ValueError(f"nvfp4_8r native experts need {missing} as well")
        if len(sources) != 1:
            raise ValueError(
                f"nvfp4_8r native experts need exactly one of {list(TIER_SOURCE_KEYS)}, got {sources}"
            )
        reserve = _parse_reserve(extra["nvfp4_8r_reserve_bytes"])
        packs = Path(extra["nvfp4_8r_packs"])
        packed = _manifest_for_layout(packs, layout)
        if packed is not None:
            packed.require_complete()
        source: TierSource
        if sources == ["nvfp4_8r_tally"]:
            tally = Path(extra["nvfp4_8r_tally"])
            if not tally.is_file():
                raise ValueError(f"no routing tally at {tally}")
            source = TallySource(tally)
        else:
            path = Path(extra[tiers.TIER_MAP_KEY])
            if not path.is_file():
                raise ValueError(f"no tier map at {path}")
            source = TierMapSource(path, tiers.load_tier_map(path))
        residency = tiers.parse_residency(extra)
        group_plan = gplan.parse_group_plan(extra)
        return cls(packs, source, reserve, residency,
                   tiers.parse_prefill_warm(extra, residency), group_plan,
                   swig.parse_swiglu(extra), iqt.parse_iq_tail(extra, residency, group_plan),
                   swig.parse_prefill_swiglu(extra), qrb.parse_prefill_rb(extra), packed=packed)

    def decode_counts(self) -> np.ndarray:
        with np.load(self.tally, allow_pickle=False) as data:
            phases = [str(p) for p in data["phases"]]
            return np.asarray(data["counts"][phases.index(TALLY_PHASE)])


def is_routed_expert_name(name: str) -> bool:
    """The V4.1 adapter's own routed-expert split (shared experts excluded)."""
    return ".ffn.experts." in name


@dataclass(frozen=True)
class StagePlan:
    free_bytes: int
    reserve_bytes: int
    hot_budget_bytes: int
    layers: range
    residency: dict[int, tuple[list[int], list[int]]]


def plan_stage(
    cfg: NativePackConfig, layer_ids: list[int], free_bytes: int
) -> StagePlan:
    """Residency for one stage's TP rank from the measured free HBM."""
    ordered = sorted(layer_ids)
    if not ordered or ordered != list(range(ordered[0], ordered[-1] + 1)):
        raise ValueError(f"stage MoE layers are not one contiguous run: {ordered}")
    layers = range(ordered[0], ordered[-1] + 1)
    if _STATS:
        raise ValueError(f"{route_stats.STATS_ENV}=1 needs a residency with a WARM tier")
    reserve = cfg.reserve_for(layers)
    budget = free_bytes - reserve
    if cfg.packed is not None:
        needed = len(layers) * NUM_EXPERTS * cfg.layout.record_bytes
        if budget < needed:
            raise ValueError(f"packed576 requires all routed experts resident: need {needed}, have {budget}")
        logger.info("nvfp4_8r: packed576 active layers %d-%d record_bytes=%d",
                    layers.start, layers.stop - 1, cfg.layout.record_bytes)
        return StagePlan(free_bytes, reserve, budget, layers, {
            layer: (list(range(NUM_EXPERTS)), []) for layer in layers
        })
    if budget < EXPERT_BYTES:
        raise ValueError(
            f"free HBM {free_bytes} minus reserve {reserve} holds no expert"
        )
    return StagePlan(free_bytes, reserve, budget, layers,
                     choose_residency(cfg.decode_counts(), layers, budget))


def two_tier_array(hot: list[int], cold: list[int]) -> np.ndarray:
    """The tier array of a hot/cold partition: cold experts are HOST."""
    if sorted(hot + cold) != list(range(NUM_EXPERTS)):
        raise ValueError("hot and cold experts must partition 0..383")
    tier = np.full(NUM_EXPERTS, tiers.Tier.HOST, np.int8)
    tier[hot] = tiers.Tier.HOT
    return tier


# Cards whose slot of the IQ op's peer bank this process registered.
_IQ_PEER_CARDS: set[torch.device] = set()


def _require_iq_decode(rank: int, device: torch.device) -> None:
    """What the IQ op needs before a card's row bank is registered."""
    import vllm.envs as envs
    from vllm.model_executor.layers.quantization import gguf_shared_layout
    from vllm.model_executor.layers.quantization import gguf_v41_moe as moe

    if device.type != "cuda" or device.index is None:
        raise ValueError(f"the IQ peer bank needs an indexed CUDA device, got {device}")
    if not 0 <= rank < 4:
        raise ValueError(f"TP rank {rank} is outside the TP4 group")
    if device in _IQ_PEER_CARDS or moe._PEER.get(device) is not None:
        raise ValueError(f"the IQ peer bank of {device} is already registered")
    wrong = [
        name
        for name, ok in (
            ("VLLM_V41_DOWN_ROWS=1", gguf_shared_layout.DOWN_ROWS),
            ("VLLM_V41_EM=1", envs.VLLM_V41_EM == "1"),
            ("VLLM_V41_EXPERT_FAST=1", moe._EXPERT_FAST),
            ("VLLM_V41_PLAN_FUSE=1", moe._PLAN_FUSE),
            ("VLLM_V41_ROWS_TILE=4,8", envs.VLLM_V41_ROWS_TILE == "4,8"),
        )
        if not ok
    ]
    if wrong:
        raise ValueError(f"a WARM tier needs {wrong} in the environment")
    if not moe._expert_major_ready():
        raise ValueError(f"a WARM tier needs the v41k library at {moe.default_v41k_library()}")


def attach_iq_peer(cpu_group, rank: int, device: torch.device) -> None:
    """Map and register this card's slot of the CUDA-IPC row bank that the IQ
    op's peer gather reads (gate_up_fast writes a rank's intermediate rows
    there). Production registers it in SharedOriginalPrefill._init_rows, which
    the native-staged build never constructs. A collective: the stage's four
    TP ranks call it together, once per card, before the first IQ op."""
    import torch.distributed as dist

    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
    from vllm.model_executor.layers.quantization import gguf_v41_moe as moe
    from vllm.model_executor.layers.quantization.gguf_shared_prefill import _DeviceView

    _require_iq_decode(rank, device)
    pointers = CustomAllreduce.create_shared_buffer(moe.ROWS_BYTES, cpu_group)
    own = torch.as_tensor(_DeviceView(pointers[rank], (moe.ROWS_BYTES,), "|u1"), device=device)
    moe.register_rows_peer(device, rank, pointers, own)
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)  # every rank's flags are zero before any gather
    if moe._PEER.get(device) is None:
        raise RuntimeError(f"the IQ peer bank of {device} did not register")
    _IQ_PEER_CARDS.add(device)


def warm_prefill_bytes(
    cfg: NativePackConfig, sources: dict[int, IqLayerSource], prefill_tokens: int
) -> int:
    """HBM a card keeps for WARM prefill beyond the records: nothing when
    WARM experts are staged from host RAM, production's IQ prefill workspace
    (two row banks and a canonical tile) when they run from IQ records."""
    if cfg.prefill_warm is tiers.PrefillWarm.NATIVE_STAGED:
        return 0
    from vllm.model_executor.layers.fused_moe.experts import nvfp4_8r_warm_prefill

    return nvfp4_8r_warm_prefill.iq_prefill_bytes(
        [(s.type13, s.type2) for s in sources.values()], prefill_tokens
    )


def attach_iq_prefill(
    plan: tiers.TierPlan,
    sources: dict[int, IqLayerSource],
    rank: int,
    device: torch.device,
    group,
    prefill_tokens: int,
) -> IqStagePrefill:
    """Production's IQ prefill over the stage's WARM tier on this card (plan
    04 part B). It registers the decode row bank itself, so it stands in for
    attach_iq_peer. A collective of the stage's four TP ranks; ``group`` is
    their TP group (its cpu_group and its NCCL communicator)."""
    from vllm.model_executor.layers.fused_moe.experts import nvfp4_8r_warm_prefill

    _require_iq_decode(rank, device)
    shapes = [
        nvfp4_8r_warm_prefill.WarmLayerShape(
            layer, int((plan.tiers[layer] == tiers.Tier.WARM).sum()),
            sources[layer].type13, sources[layer].type2,
        )
        for layer in plan.layers
    ]
    stage = nvfp4_8r_warm_prefill.IqStagePrefill(shapes, rank, device, group, prefill_tokens)
    _IQ_PEER_CARDS.add(device)
    return stage


def build_layer(
    cfg: NativePackConfig,
    layer: int,
    rank: int,
    tier: np.ndarray,
    iq_source: IqLayerSource | None,
    device: torch.device,
    max_tokens: int,
    stage_prefill: IqStagePrefill | None,
    ahead: pack_ahead.PackAhead | None = None,
) -> NativeV41Moe:
    """One layer's TP slice from its tier array (int8 [384] of tiers.Tier).

    HOT experts go to HBM and every other one to registered host RAM (the
    native record, for prefill and for HOST decode routes). A layer with WARM
    experts also gets their IQ records in HBM from ``iq_source`` and is the
    three-tier object; a layer without them is the hot/cold object.
    ``stage_prefill`` is the card's IQ prefill exactly when the config runs
    WARM prefill on IQ records and the layer has WARM experts. ``ahead`` is
    the stage's reader under VLLM_V41_LOAD_AHEAD (every expert HOT).
    """
    ids = np.arange(NUM_EXPERTS)
    maps = tiers.slot_maps(tier)  # validates the array
    hot = ids[tier == tiers.Tier.HOT].tolist()
    cold = ids[tier != tiers.Tier.HOT].tolist()
    warm = ids[tier == tiers.Tier.WARM].tolist()
    if not hot:
        raise ValueError(f"L{layer}: no HOT expert; the budget cannot hold this stage")
    if bool(warm) != (iq_source is not None):
        raise ValueError(f"L{layer}: {len(warm)} WARM experts but IQ source {iq_source!r}")
    wants_iq_prefill = bool(warm) and cfg.prefill_warm is tiers.PrefillWarm.IQ
    if wants_iq_prefill != (stage_prefill is not None):
        raise ValueError(
            f"L{layer}: {len(warm)} WARM experts under {cfg.prefill_warm}, "
            f"IQ prefill {'given' if stage_prefill is not None else 'absent'}"
        )
    if cfg.packed is not None and (cold or warm):
        raise ValueError(f"L{layer}: packed576 requires all routed experts resident")
    if ahead is not None and (cfg.packed is None or cold):
        raise ValueError(f"L{layer}: VLLM_V41_LOAD_AHEAD reads packed576 files with every expert resident")
    if ahead is None:
        raw = torch.from_numpy(read_rank_experts(cfg.packs, layer, rank, packed=cfg.packed))
    # Same order of device allocations as the hot/cold build without a WARM tier.
    hot_slot = torch.from_numpy(maps.hot).to(device)
    cold_slot = torch.from_numpy(maps.cold).to(device)
    if ahead is None:
        hot_set = NativeExpertSet.from_raw(raw[hot], device, layout=cfg.layout)
    else:
        hot_set = NativeExpertSet.from_files(ahead.take(layer), device)
    if not cold:
        return NativeV41Moe(hot_set, hot_slot, max_tokens, group_plan=cfg.group_plan,
                            swiglu=cfg.swiglu, prefill_swiglu=cfg.prefill_swiglu,
                            prefill_rb=cfg.prefill_rb)
    cold_set = NativeExpertSet.from_raw_host(raw[cold], device)
    if iq_source is None:
        return NativeV41Moe(hot_set, hot_slot, max_tokens, cold=cold_set,
                            cold_slot_of_expert=cold_slot, group_plan=cfg.group_plan,
                            swiglu=cfg.swiglu, prefill_swiglu=cfg.prefill_swiglu,
                            prefill_rb=cfg.prefill_rb)
    if device not in _IQ_PEER_CARDS:
        raise ValueError(f"L{layer}: attach_iq_peer has not run for {device}")
    bank = IqWarmBank.from_source(iq_source, warm, device)
    handle = None if stage_prefill is None else stage_prefill.layer(layer, bank)
    return NativeV41Moe.three_tier(hot_set, cold_set, bank, tier, max_tokens, handle,
                                   group_plan=cfg.group_plan, swiglu=cfg.swiglu, prefill_swiglu=cfg.prefill_swiglu,
                                   prefill_rb=cfg.prefill_rb,
                                   iq_tail=cfg.warm_iq_tail())


# -- three-tier stage: what the loader hands over ------------------
_IQ_PROJECTIONS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}


def routed_expert_shards(name_map: dict[str, str], layer_of) -> dict[int, dict[str, str]]:
    """{layer: {w1|w3|w2: raw GGUF tensor name}} of a stage's weight map,
    read before the loader drops the routed experts. ``layer_of`` maps the
    expert module's name (``model.layers.N.ffn.experts``) to its layer id."""
    found: dict[int, dict[str, str]] = {}
    for raw, name in name_map.items():
        if not is_routed_expert_name(name):
            continue
        prefix, projection, leaf = name.rsplit(".", 2)
        if leaf != "weight" or projection not in _IQ_PROJECTIONS:
            raise ValueError(f"unexpected routed-expert tensor {name}")
        shards = found.setdefault(int(layer_of(prefix)), {})
        role = _IQ_PROJECTIONS[projection]
        if role in shards:
            raise ValueError(f"two {projection} tensors for {prefix}")
        shards[role] = raw
    for layer, shards in found.items():
        if sorted(shards) != ["w1", "w2", "w3"]:
            raise ValueError(f"layer {layer} has routed-expert shards {sorted(shards)} only")
    return found


def iq_layer_sources(
    tensors, names: dict[int, dict[str, str]], rank: int
) -> dict[int, IqLayerSource]:
    """This TP rank's IQ sources per layer from the GGUF tensor index."""
    return {
        layer: IqLayerSource(*(
            IqShardSource.from_gguf_tensor(tensors[shards[role]], role, rank)
            for role in ("w1", "w3", "w2")
        ))
        for layer, shards in names.items()
    }


def stage_min_free(cpu_group, free_bytes: int) -> int:
    """The least free HBM over the stage's TP ranks (a collective)."""
    import torch.distributed as dist

    frees: list = [None] * dist.get_world_size(group=cpu_group)
    dist.all_gather_object(frees, int(free_bytes), group=cpu_group)
    return min(frees)


@dataclass(frozen=True)
class TierStagePlan:
    free_bytes: int  # the least free HBM over the stage's four ranks
    reserve_bytes: int
    plan: tiers.TierPlan
    # Share of the stage's decode-tally routes in HOT, WARM, HOST; None when
    # the tiers come from a tier map (there is no tally to share out).
    route_share: tuple[float, float, float] | None
    prefill_bytes: int  # warm_prefill_bytes, taken out of the record budget


def plan_tiers(
    cfg: NativePackConfig,
    layer_ids: list[int],
    free_bytes: int,
    iq_bytes: dict[int, int],
    prefill_bytes: int,
) -> TierStagePlan:
    """Tiers of one stage from the least free HBM over its ranks. The record
    budget is that minus the stage's reserve minus ``prefill_bytes`` (the
    config's warm_prefill_bytes)."""
    if isinstance(cfg.residency, tiers.TwoTier):
        raise ValueError("two_tier has no tier plan; use plan_stage")
    if type(prefill_bytes) is not int or prefill_bytes < 0 or (
        (prefill_bytes > 0) != (cfg.prefill_warm is tiers.PrefillWarm.IQ)
    ):
        raise ValueError(f"WARM prefill bytes {prefill_bytes!r} under {cfg.prefill_warm}")
    ordered = sorted(layer_ids)
    if not ordered or ordered != list(range(ordered[0], ordered[-1] + 1)):
        raise ValueError(f"stage MoE layers are not one contiguous run: {ordered}")
    layers = range(ordered[0], ordered[-1] + 1)
    reserve = cfg.reserve_for(layers)
    if isinstance(cfg.tier_source, TierMapSource):
        if _STATS:
            raise ValueError(
                f"{route_stats.STATS_ENV}=1 writes snapshots beside a tally; a tier-map config has none"
            )
        plan = tiers.plan_from_map(
            cfg.tier_source.tier_map, layers, iq_bytes, free_bytes - reserve - prefill_bytes,
            cfg.residency,
        )
        return TierStagePlan(free_bytes, reserve, plan, None, prefill_bytes)
    counts = cfg.decode_counts()
    plan = tiers.choose_tiers(
        counts, layers, iq_bytes, free_bytes - reserve - prefill_bytes, cfg.residency
    )
    total = int(counts[layers.start : layers.stop].sum())
    if total <= 0:
        raise ValueError(f"the decode tally has no routes in layers {layers}")
    share = tuple(
        sum(int(counts[layer][plan.tiers[layer] == t].sum()) for layer in layers) / total
        for t in (tiers.Tier.HOT, tiers.Tier.WARM, tiers.Tier.HOST)
    )
    return TierStagePlan(free_bytes, reserve, plan, share, prefill_bytes)  # type: ignore[arg-type]


def require_one_digest(digests: list[str]) -> None:
    """Refuse a stage whose four TP ranks did not choose the same tiers: the
    IQ op's peer gather would read rows of another route set, silently."""
    if len(digests) != 4 or len(set(digests)) != 1:
        raise ValueError(
            f"the stage's TP ranks chose different tiers: {len(set(digests))} "
            f"distinct digests from {len(digests)} ranks"
        )


def build_stage(
    cfg: NativePackConfig,
    rank: int,
    plan: tiers.TierPlan,
    sources: dict[int, IqLayerSource],
    device: torch.device,
    group,
    max_tokens: int,
    prefill_tokens: int,
) -> dict[int, NativeV41Moe]:
    """The three-tier layers of one stage on one TP rank. A collective: the
    four ranks call it together (digest check, then the peer bank or, when
    WARM prefill runs on IQ records, production's IQ prefill). ``group`` is
    the stage's TP group; ``prefill_tokens`` the prefill route group
    (expert_cache_prefill_tokens), which only the IQ prefill uses."""
    import torch.distributed as dist

    cpu_group = group.cpu_group
    if sorted(sources) != list(plan.layers):
        raise ValueError(f"IQ sources cover {sorted(sources)}, the plan {plan.layers}")
    for layer in plan.layers:
        if sources[layer].record_bytes != plan.iq_bytes[layer]:
            raise ValueError(f"L{layer}: the plan was sized for another IQ record")
    digests: list = [None] * dist.get_world_size(group=cpu_group)
    dist.all_gather_object(digests, plan.digest, group=cpu_group)
    require_one_digest(digests)
    if _LOAD_TRACE:
        _load_trace(device, rank, "enter", None)
    if cfg.prefill_warm is tiers.PrefillWarm.IQ:
        stage_prefill = attach_iq_prefill(plan, sources, rank, device, group, prefill_tokens)
    else:
        attach_iq_peer(cpu_group, rank, device)
        stage_prefill = None
    if _LOAD_TRACE:
        _load_trace(device, rank, "attached", None)
    built: dict[int, NativeV41Moe] = {}
    for layer in plan.layers:
        built[layer] = build_layer(
            cfg, layer, rank, plan.tiers[layer], sources[layer], device, max_tokens,
            stage_prefill,
        )
        if _LOAD_TRACE:
            _load_trace(device, rank, f"L{layer}", plan.tiers[layer])
    if _STATS:
        # Snapshots go beside the tally, in its private directory.
        counters = {}
        for layer, moe in built.items():
            if moe.stats is None:
                raise ValueError(f"L{layer}: the stats switch is on and the layer has no counters")
            counters[layer] = moe.stats
        route_stats.StatsWriter(
            cfg.tally.parent / route_stats.STATS_DIR, plan.layers.start, rank, counters,
            dict(plan.tiers),
        ).start()
    return built
