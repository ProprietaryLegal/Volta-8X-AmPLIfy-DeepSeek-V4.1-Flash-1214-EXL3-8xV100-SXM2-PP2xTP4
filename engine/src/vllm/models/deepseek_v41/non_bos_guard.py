# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_NON_BOS_GUARD=1: the begin-of-text token keeps its experts to itself. Changes answers.

In DeepSeek-V4.1-Flash-1214 22 experts of 19 layers carry the very large activations of the
begin-of-text token at position 0. In a text of a few tokens another row can be routed into
them, and the answer breaks: stray signs, no end. With the switch these experts are closed to
every row but that one.

How: the gate's own bias is lowered at the closed experts, in place, before a graph is
captured. So every launch that chooses experts reads it: prompt chunks, the copies of layers
17-19 that a prompt tail runs on, the six-row and live-row kernels, the one-launch routers,
steps of several requests, and what follows a resumed or restored chat. The one exception is
row 0 of a step that begins at position 0 with the begin-of-text token; that one is routed
with the bias as published (open_first_row), and the runner runs such a step without a
captured graph.

The list is sgl-project/sglang#58929's, by way of ashhart/TensorFold bff83f21cb (Apache-2.0).
Layer 36's expert 370 is left out on purpose, as there: ordinary texts use it, and closing it
moved long answers most. sglang excepts every begin-of-text token and TensorFold every
position 0; here both must hold. The drafter has gates of its own and is not touched.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor, nn

from vllm import envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.models.deepseek_v41.model import V41MoE

logger = init_logger(__name__)

BOS = 0  # in the tokenizer of the weights GATES names
CLOSED = -10000.0  # a score is a square root of a softplus: never near it

EXPERTS = {
    15: (355,), 16: (3,), 18: (147,), 20: (180,), 21: (320,), 22: (121,), 23: (268,),
    24: (339,), 25: (244,), 26: (170,), 27: (223,), 28: (7,), 29: (18, 243), 30: (50,),
    31: (370,), 33: (332,), 34: (344,), 35: (282, 316, 364), 37: (290,),
}  # fmt: skip

# Expert numbers mean something in one set of weights only: the first half of the SHA-256 of each
# layer's gate rows (BF16, 384 x 5,120) in deepseek-ai/DeepSeek-V4.1-Flash-1214 at 8108c1f4.
GATES = {
    15: "1797c19afa3953b49513308c5a611278", 16: "c638227fb13fc4a1fca3d75712e8d9be",
    18: "6b2d3d0f29752e455cc0dcc0cc645d39", 20: "87fefa0056ab93c668d04e408eec54ac",
    21: "9e5d9bf2f5b89c4b804fe13b4099b848", 22: "06b5fb0f735d994a52df7ca074ad9597",
    23: "0aff3dc7a88a36a93ddd3978597c52a6", 24: "eebb459b4dbcdf1aa5bdf8b62c611be8",
    25: "f95e07e1d5d05d952fe2d019a7b49202", 26: "3e44db1df7b1dd4f0383cc07f0b389bd",
    27: "2b83cad5abb8c87105d0ae1d569ebbb4", 28: "5ae53b0bcc6e51365a0f3bccc4c78526",
    29: "df6ee72cb7355429eea69f870d54d56c", 30: "be6e63d3a6df116f86a8e3c2dcbb4e5c",
    31: "9020dc2ba34637a99292883c1a088f60", 33: "7b960bea1f8f22720261c81b7e76e891",
    34: "7f95ed049cdd05da2c6ddd069c6b701b", 35: "fdfb4479b6d9ecb2f940ed5c4551e56c",
    37: "0c12234f630674ae681a95cf4f6e8ade",
}  # fmt: skip


def gate_digest(weight: Tensor) -> str:
    narrow = weight.to(torch.bfloat16)
    if not torch.equal(narrow.float(), weight.float()):
        return "not BF16 values"
    rows = narrow.contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(rows.tobytes()).hexdigest()[:32]


def bind(model: nn.Module) -> None:
    """Once per worker, after its weights are loaded and before a graph is captured. ``model``: this stage's target."""
    if not envs.VLLM_V41_NON_BOS_GUARD:
        return
    if envs.VLLM_V41_HC_FUSED != "1":
        raise ValueError("VLLM_V41_NON_BOS_GUARD needs VLLM_V41_HC_FUSED=1")
    # From replica_start: with VLLM_V41_PROMPT_TAIL the second stage also holds copies of the first one's last layers.
    layers = [i for i in range(model.replica_start, model.end_layer) if i in EXPERTS]
    for i in layers:
        moe = model.layers[i].ffn
        digest = gate_digest(moe.gate.weight.data)
        if digest != GATES[i]:
            raise ValueError(
                f"VLLM_V41_NON_BOS_GUARD: layer {i}'s gate is not DeepSeek-V4.1-Flash-1214's "
                f"({digest}, expected {GATES[i]}): its expert numbers do not hold for these weights"
            )
        moe.published_bias = moe.gate.bias.data.clone()
        moe.gate.bias.data[list(EXPERTS[i])] = CLOSED
    logger.info(
        "VLLM_V41_NON_BOS_GUARD=1 active: %d experts of %d layers (of layers %d-%d) closed to every row but the "
        "begin-of-text token at position 0; gates checked. Answers change.",
        sum(len(EXPERTS[i]) for i in layers), len(layers), model.replica_start, model.end_layer - 1,
    )  # fmt: skip


class Chosen(NamedTuple):
    weights: Tensor
    experts: Tensor


def open_first_row(moe: V41MoE, x: Tensor) -> Tensor:
    """A guarded layer in the step that begins a text: row 0 takes its published route, the others the closed one.
    Every row is routed twice, so that row 0 comes from the launch it takes without the switch."""
    logits, top_k = moe.gate(x), moe.experts.top_k
    published = moe._route(x, logits, top_k, True, moe.published_bias)
    routed = moe._route(x, logits, top_k, True)
    for rows, own in zip(routed, published, strict=True):
        rows[:1] = own[:1]
    moe.routed = Chosen(*routed)
    try:
        return moe.forward(x)
    finally:
        moe.routed = None
