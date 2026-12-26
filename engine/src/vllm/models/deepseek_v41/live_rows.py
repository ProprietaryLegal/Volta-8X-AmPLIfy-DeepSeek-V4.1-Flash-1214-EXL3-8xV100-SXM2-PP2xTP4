# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_LIVE_ROWS=<cost>: a doubtful draft gives up its experts, not its row.

A decode round checks one token and five drafts. Each of the six rows brings its own six
experts a layer, and reading experts is what a round spends most of its time on, so a row
costs about a twenty-fifth of a round whether or not its draft has a chance. ``<cost>`` is
that part. After the picks, the drafter's confidence head says how likely each draft is to
be confirmed; the drafts that lower the expected tokens per time become ``DEAD``.

The round keeps its six rows, its graph and its kernels. The router of every stage gives a
dead row the experts of row 0, which are read anyway. A live row never sees a dead one:
attention looks back only, each row's products are its own, and the check stops at the first
dead draft. So the text is the one the target writes without this switch.

``DEAD`` is the last id of the vocabulary, a placeholder. The picks never return it as a
guess (they return 0, a wrong guess), the check never confirms it, row 0 is always live and a
prompt's rows are not looked at. So the id has this one meaning wherever a router sees it.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)

DEAD = 129279
ROWS = 6


class LiveRows:
    """What a stage's routers read: the runner's ids and whether rows 1 to 5 are drafts."""

    dead = DEAD

    def __init__(self, input_ids: Tensor) -> None:
        if input_ids.dtype != torch.int32 or input_ids.dim() != 1 or len(input_ids) < ROWS:
            raise ValueError("V4.1 live rows need the runner's int32 token buffer")
        self.input_ids = input_ids[:ROWS]
        self.drafts = torch.ones(1, dtype=torch.int32, device=input_ids.device)
        self._drafts = True

    def expect(self, drafts: bool) -> None:
        """Before each step: a prompt's six rows are all live, whatever they say."""
        if drafts != self._drafts:
            self.drafts.fill_(int(drafts))
            self._drafts = drafts


def bind(model: nn.Module, input_ids: Tensor) -> LiveRows | None:
    """Once per worker, before graphs are captured. ``model``: this stage's target layers."""
    from vllm.models.deepseek_v41.model import V41MoE

    if not envs.VLLM_V41_LIVE_ROWS:
        return None
    if not envs.VLLM_V41_DRAFT_TOKENS or not envs.VLLM_V41_ACCEPT_SHARD:
        raise ValueError("VLLM_V41_LIVE_ROWS needs VLLM_V41_DRAFT_TOKENS=1 and VLLM_V41_ACCEPT_SHARD=1")
    live = LiveRows(input_ids)
    layers = [m for m in model.modules() if isinstance(m, V41MoE)]
    if not layers:
        raise ValueError("VLLM_V41_LIVE_ROWS found no expert layer on this stage")
    for layer in layers:
        layer.live = live
    logger.info("VLLM_V41_LIVE_ROWS=%s active: %d routers, dead id %d", envs.VLLM_V41_LIVE_ROWS, len(layers), DEAD)
    return live
