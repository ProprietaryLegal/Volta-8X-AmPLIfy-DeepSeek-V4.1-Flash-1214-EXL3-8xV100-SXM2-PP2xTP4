# SPDX-License-Identifier: Apache-2.0
"""Attach prompt replicas after the ordinary 20-layer EXL3 audit."""

from __future__ import annotations

from torch import nn

from vllm.model_executor.layers.fused_moe.experts.exl3_8r.attach import Uploader


def attach(
    replicas: tuple[nn.Module, ...], anchor: nn.Module, uploader: Uploader
) -> None:
    """A copy takes its layer's own form: where layer 17 has native experts, its copy has the same ones."""
    from vllm.model_executor.layers.fused_moe.layer import FusedMoE
    from vllm.model_executor.layers.quantization.gguf_moe import GGUFNativeMoEMethod

    if len(replicas) not in (2, 3):
        raise ValueError("unqualified EXL3 tail")

    def method(block: nn.Module, layer: int) -> GGUFNativeMoEMethod:
        (moe,) = [m for m in block.modules() if isinstance(m, FusedMoE)]
        q = moe.quant_method
        if (
            not isinstance(q, GGUFNativeMoEMethod)
            or q.exl3_8r is not uploader.cfg
            or moe.layer_id != layer
            or moe.tp_rank != uploader.rank
            or moe.tp_size != 4
            or moe.expert_map is not None
        ):
            raise ValueError(f"incorrect PP2 binding for layer {layer}")
        return q

    if method(anchor, 20).exl3_moe is None:
        raise ValueError("L20 has no experts yet")
    for i, block in enumerate(replicas, 20 - len(replicas)):
        q = method(block, i)
        if q.exl3_moe is not None:
            raise ValueError("duplicate EXL3 attachment")
        q.exl3_moe = uploader.layer(i)
