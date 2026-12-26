# SPDX-License-Identifier: Apache-2.0
"""Install each bank only on the owning pipeline stage and TP rank."""

import logging
from collections.abc import Iterable

import torch
from torch import nn

from vllm.distributed import get_pp_group, get_tp_group
from vllm.model_executor.layers.fused_moe.layer import FusedMoE
from vllm.model_executor.layers.quantization.gguf_moe import GGUFNativeMoEMethod
from vllm.models.deepseek_v41 import hc_quarter

from . import held, pack, split, stretch
from .config import Config
from .mixed import Mixed, NativeExperts, NativeWorkspace, WholeNative, library
from .native_bank import read_records, without
from .pack import H, INTER, LOCAL, read_bank
from .parts import Parts
from .runtime import Experts, Workspace

logger = logging.getLogger(__name__)

# Layers 0-19 / 20-39, or 0-13 / 14-35 / 36-39 on two boards.
STAGES = (2, 3)


class Uploader:
    """Puts expert layers on one card, each in the form the configuration gives it, and counts what they take."""

    def __init__(self, cfg: Config, workspace: Workspace, rank: int) -> None:
        self.cfg, self.workspace, self.rank = cfg, workspace, rank
        self.native = (
            None
            if cfg.native is None
            else NativeWorkspace(cfg.library.with_name(library()), workspace)
        )
        self.bank_bytes = self.experts = 0  # of the EXL3 banks
        self.native_bytes = self.native_experts = 0
        self.mixed = self.whole = 0
        self.split = self.split_blocks = 0  # layers in parts; blocks of 128 hidden columns of them on this card
        self.room: stretch.Stretch | None = None

    def in_parts(self, layer: int) -> bool:
        return self.cfg.split is not None and layer in self.cfg.split.left_out

    def bytes_of(self, layer: int, least: int = 0) -> int:
        """What the layer takes of a stretch for tensors of ``least`` bytes and more, from the plan and the lists alone."""
        cfg, gone = self.cfg, self._natives(layer)
        native = NativeExperts.bytes_of(len(gone), least) if gone else 0
        if len(gone) == pack.EXPERTS:
            return native
        if self.in_parts(layer):
            meta, words = split.layout(cfg.plan[layer], self.rank, cfg.split.left_out[layer] | set(gone))
            scales = 3 * len(meta["blocks"]) * split.PITCH
        else:
            meta, words = pack.layout(cfg.plan[layer], cfg.assignment[layer][self.rank], frozenset(gone))
            scales = 3 * (int(meta["local"].max()) + 1 if held.on() else LOCAL) * (H + INTER)
        return native + sum(stretch.share(n, least) for n in (2 * words, 2 * scales, *(v.nbytes for v in meta.values())))

    def all_of(self, layers: Iterable[int]) -> dict[int, Experts | Parts | Mixed | WholeNative]:
        """With VLLM_V41_EXL3_STRETCH they lie end to end, or with 2 their large tensors; a layer uploaded later has pieces of its own."""
        layers, least = list(layers), stretch.least()
        if least is None:
            return {n: self.layer(n) for n in layers}
        sizes = {n: self.bytes_of(n, least) for n in layers}
        self.room, made, end = stretch.Stretch.of(sum(sizes.values()), self.workspace.device, least), {}, 0
        for n in layers:
            made[n], end = self.layer(n), end + sizes[n]
            if self.room.taken != end:
                raise ValueError(f"{stretch.SWITCH}: layers to L{n} took {self.room.taken} bytes, {end} counted")
        what = "layers" if least == 0 else "layers' large tensors"
        logger.info("%s active TP=%d: %d %s in one piece of %.1f MiB", stretch.SWITCH, self.rank, len(layers), what, end / 2**20)
        self.room = None
        return made

    def layer(self, layer: int) -> Experts | Parts | Mixed | WholeNative:
        cfg, rank = self.cfg, self.rank
        row = None if cfg.native is None else cfg.native.layers.get(layer)
        native = None
        if row is not None:
            assert cfg.native is not None and self.native is not None
            records = read_records(cfg.native, layer, rank)
            native = NativeExperts.upload(self.native, row.ids, records, self.room)
            self.native_bytes += native.nbytes
            self.native_experts += len(row.ids)
            if row.whole:
                self.whole += 1
                return WholeNative(native)
        exl3 = self._parts(layer) if self.in_parts(layer) else self._whole(layer)
        if native is None:
            return exl3
        self.mixed += 1
        return Mixed(exl3, native)

    def _natives(self, layer: int) -> tuple[int, ...]:
        row = None if self.cfg.native is None else self.cfg.native.layers.get(layer)
        return () if row is None else row.ids

    def _whole(self, layer: int) -> Experts:
        cfg, rank = self.cfg, self.rank
        bank = read_bank(cfg.root, layer, rank, cfg.plan[layer], cfg.assignment[layer][rank])
        if gone := self._natives(layer):
            bank = without(bank, gone)
        made = Experts.upload(self.workspace, bank, self.room)
        self.bank_bytes += made.nbytes
        self.experts += int((bank["local"] >= 0).sum())
        return made

    def _parts(self, layer: int) -> Parts:
        cfg, rank, bits = self.cfg, self.rank, self.cfg.plan[layer]
        assert cfg.split is not None
        bank = split.read(cfg.split.root, layer, rank, bits, cfg.split.plan, cfg.split.left_out[layer])
        made = Parts.upload(self.workspace, split.without(bank, bits, rank, frozenset(self._natives(layer))), self.room)
        self.bank_bytes += made.nbytes
        self.split += 1
        self.split_blocks += int(made.blocks.sum())
        return made


def attach(
    model: nn.Module, target: torch.device, cfg: Config, layers: range
) -> Uploader:
    """``layers``: those of this pipeline stage (contract.StagePlan). What comes back uploads copies of others."""
    tp, pp = get_tp_group(), get_pp_group()
    if target.type != "cuda" or tp.world_size != 4 or pp.world_size not in STAGES:
        raise ValueError(f"EXL3 1214 requires CUDA, TP4 and {STAGES} stages")
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if target.index is None
        else target
    )
    if torch.cuda.get_device_capability(device) != (7, 0):
        raise ValueError("EXL3 1214 engine requires SM70")
    rank = tp.rank_in_group
    methods: dict[int, GGUFNativeMoEMethod] = {}
    for m in model.modules():
        if isinstance(m, FusedMoE):
            if not isinstance(m.quant_method, GGUFNativeMoEMethod):
                raise TypeError(f"{m.layer_name} must use the native GGUF MoE method")
            if m.tp_size != 4 or m.tp_rank != rank or m.expert_map is not None:
                raise ValueError(f"{m.layer_name} must use TP4 global expert IDs")
            if m.layer_id in methods or m.quant_method.exl3_8r is not cfg:
                raise ValueError(f"{m.layer_name} inconsistent EXL3 layer binding")
            methods[m.layer_id] = m.quant_method
    if sorted(methods) != list(layers):
        raise ValueError(
            f"EXL3 expected layers {layers[0]}..{layers[-1]}, got {sorted(methods)}"
        )
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    # VLLM_V41_HC_QUARTER: a prompt chunk's residual lies right in front of the scratch.
    front = hc_quarter.room_bytes(H) if hc_quarter.ON else 0
    workspace = Workspace(cfg.library, device, 1024, front)
    if front:
        hc_quarter.lay(workspace.block, H)
    uploader = Uploader(cfg, workspace, rank)
    for layer, moe in uploader.all_of(sorted(methods)).items():
        methods[layer].exl3_moe = moe
    torch.cuda.synchronize(device)
    if uploader.native is not None:
        # What the uploads needed for a moment goes back to the card before the caches are laid out.
        torch.cuda.empty_cache()
        logger.info(
            "EXL3 with native experts TP=%d layers=%d mixed=%d whole=%d "
            "native_experts=%d native_bytes=%d side_stream=%s",
            rank,
            len(methods),
            uploader.mixed,
            uploader.whole,
            uploader.native_experts,
            uploader.native_bytes,
            uploader.native.stream is not None,
        )
    if cfg.split is not None:
        logger.info("EXL3 experts in four parts TP=%d layers=%d of %d..%d blocks=%d of %s", rank, uploader.split, min(cfg.split.left_out), max(cfg.split.left_out), uploader.split_blocks, cfg.split.root)
    logger.info(
        "EXL3 resident PP=%d TP=%d layers=%d..%d experts=%d "
        "bank_bytes=%d scratch_bytes=%d free_bytes=%d",
        pp.rank_in_group,
        rank,
        layers[0],
        layers[-1],
        uploader.experts,
        uploader.bank_bytes,
        workspace.scratch.numel(),
        torch.cuda.mem_get_info(device)[0],
    )
    return uploader
