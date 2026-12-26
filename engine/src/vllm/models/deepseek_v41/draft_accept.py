# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_ACCEPT_SHARD=1: check a round's drafts from the vocabulary shards.

One launch takes the target's token of every verify row, argmax(logits) or, for a sampled
request, argmax(logits / T + G(key, position)), over the four cards' shards and keeps the
longest draft prefix that equals them. The tokens are those of the gathered greedy path and
of coupled_draw.KeyedShard, lowest id on a tie, so the text does not change. The all-gather
of the logits, the block statistics and the resampling kernel are not needed for this.
"""

from __future__ import annotations

import torch
from torch import Tensor

from vllm.logger import init_logger
from vllm.models.deepseek_v41.draft_chain import ops

logger = init_logger(__name__)

ROWS = 8
CHUNK = 2048
BOX_BYTES = 16 + 2 * 4 * (ROWS // 2) * 16


class ShardAccept:
    """The last stage's check of one request's verify rows, on one card of four."""

    def __init__(self, start: int, count: int, rank: int, boxes: list[int], device: torch.device) -> None:
        if len(set(boxes)) != 4 or any(b % 16 or not b for b in boxes):
            raise ValueError("V4.1 shard acceptance needs four aligned shared buffers")
        self.op = ops()
        self.start, self.count, self.rank, self.boxes = start, count, rank, boxes
        chunks = -(-count // CHUNK)
        self.scratch = torch.zeros(ROWS * chunks * 2, dtype=torch.int32, device=device)
        self.arrived = torch.zeros(1, dtype=torch.int32, device=device)
        self._own_temperature, self._holds = torch.zeros(1, dtype=torch.float32, device=device), 0.0
        self.op.pick_reset(boxes[rank], BOX_BYTES)

    def on_card(self, temperature: float) -> Tensor:
        """VLLM_V41_ACCEPT_TEMP: the request's temperature in the card's own memory.

        The sampler's tensor is host memory, and every thread of a check reads it: 97 us
        a round for a launch that takes 7 us from card memory.
        A launch of its own only when the value changes, in order on the check's stream.
        """
        if temperature != self._holds:
            self._own_temperature.fill_(temperature)
            self._holds = temperature
        return self._own_temperature

    def __call__(self, logits: Tensor, temperature: Tensor, key: Tensor, positions: Tensor,
                 drafts: Tensor, width: int, dead: int = -1) -> tuple[Tensor, Tensor]:
        """[1, width] tokens and [1] count, as greedy_verify returns them.

        ``positions`` are the rows' own: row i gives the token after positions[i].
        A draft ``dead`` is never confirmed (live_rows.py).
        """
        tokens = torch.empty((1, width), dtype=torch.int64, device=logits.device)
        kept = torch.empty(1, dtype=torch.int32, device=logits.device)
        self.op.accept(self.boxes, self.rank, logits, self.start, temperature, key, positions,
                       drafts, self.scratch, self.arrived, tokens, kept, dead)
        return tokens, kept


def build(layout: tuple[int, int] | None, device: torch.device) -> ShardAccept:
    """Once per last-stage worker. ``layout``: the target's local_vocab()."""
    from vllm.distributed import get_tp_group
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

    group = get_tp_group()
    if layout is None:
        raise ValueError("VLLM_V41_ACCEPT_SHARD needs logits laid out as vocabulary shards")
    if group.world_size != 4 or torch.cuda.get_device_capability() != (7, 0):
        raise ValueError("VLLM_V41_ACCEPT_SHARD needs four SM70 cards in one tensor-parallel group")
    if group.device_communicator.ca_comm is None or group.device_communicator.ca_comm.disabled:
        raise ValueError("VLLM_V41_ACCEPT_SHARD needs direct access between the four cards")
    boxes = CustomAllreduce.create_shared_buffer(BOX_BYTES, group=group.cpu_group)
    accept = ShardAccept(*layout, group.rank_in_group, boxes, device)
    group.barrier()  # nobody may write into a box before its owner has emptied it
    logger.info(
        "VLLM_V41_ACCEPT_SHARD=1 active: drafts checked from vocabulary shard %d+%d, rank %d",
        *layout, group.rank_in_group,
    )
    return accept
