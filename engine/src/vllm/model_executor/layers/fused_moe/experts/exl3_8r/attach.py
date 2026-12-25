# SPDX-License-Identifier: Apache-2.0
"""Install each bank only on the owning pipeline stage and TP rank."""

import logging

import torch
from torch import nn

from vllm.distributed import get_pp_group, get_tp_group
from vllm.model_executor.layers.fused_moe.layer import FusedMoE
from vllm.model_executor.layers.quantization.gguf_moe import GGUFNativeMoEMethod

from .config import Config
from .pack import read_bank
from .runtime import Experts, Workspace

logger = logging.getLogger(__name__)


def attach(model: nn.Module, target: torch.device, cfg: Config) -> None:
    tp, pp = get_tp_group(), get_pp_group()
    if target.type != "cuda" or tp.world_size != 4 or pp.world_size != 2:
        raise ValueError("EXL3 1214 requires CUDA PP2 x TP4")
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if target.index is None
        else target
    )
    if torch.cuda.get_device_capability(device) != (7, 0):
        raise ValueError("EXL3 1214 engine requires SM70")
    first = pp.rank_in_group * 20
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
    if sorted(methods) != list(range(first, first + 20)):
        raise ValueError(
            f"EXL3 expected layers {first}..{first + 19}, got {sorted(methods)}"
        )
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    workspace = Workspace(cfg.library, device, 1024)
    total = 0
    for layer in sorted(methods):
        ids = cfg.assignment[layer][rank]
        bank = read_bank(cfg.root, layer, rank, cfg.plan[layer], ids)
        methods[layer].exl3_moe = Experts.upload(workspace, bank)
        total += sum(t.nbytes for t in bank.values())
        del bank
    torch.cuda.synchronize(device)
    logger.info(
        "EXL3 resident PP=%d TP=%d layers=%d..%d experts=1920 "
        "bank_bytes=%d scratch_bytes=%d free_bytes=%d",
        pp.rank_in_group,
        rank,
        first,
        first + 19,
        total,
        workspace.scratch.numel(),
        torch.cuda.mem_get_info(device)[0],
    )
