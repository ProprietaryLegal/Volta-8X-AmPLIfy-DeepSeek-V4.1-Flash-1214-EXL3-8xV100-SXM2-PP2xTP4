# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_DRAFT_TOKENS=1: the drafter's five picks in one launch.

The picks of ``markov_shard`` and ``markov_coupled``: argmax over the vocabulary of base
logits plus the bias of the previous pick, keyed noise added for a sampled request, lowest
id on a tie. Here one kernel (tokens.cu) stays on the card for all five. A 4-bit copy of the
table ranks the rows; those that may still win get the exact product from their BF16 row.
With live rows (live_rows.py) the same launch marks the drafts not worth a verify row.
"""

from __future__ import annotations

import torch
from torch import Tensor

from vllm.logger import init_logger
from vllm.models.deepseek_v41.draft_accept import BOX_BYTES
from vllm.models.deepseek_v41.draft_chain import ops
from vllm.models.deepseek_v41.live_rows import DEAD

logger = init_logger(__name__)

STEPS, RANK, BLOCK = 5, 256, 256
EMPTY = -(1 << 31)
UP = 1.0 + 1e-6  # lengths are rounded up


def pack_rows(weight: Tensor) -> tuple[Tensor, Tensor]:
    """[n, 256] BF16 rows to [n, 8, 4] 4-bit words (value + 8) and [n, 4] bounds.

    The scale of a row is the one of 24 that leaves the smallest error.
    """
    n = len(weight)
    codes = torch.empty(n, RANK // 8, dtype=torch.int32, device=weight.device)
    bounds = torch.zeros(n, 4, dtype=torch.float32, device=weight.device)
    shift = torch.arange(0, 32, 4, device=weight.device)
    # byte lanes of the kernel: dims 0..3 in the low nibbles of a word, 4..7 in the high ones
    lane = torch.tensor((0, 4, 1, 5, 2, 6, 3, 7), device=weight.device)
    for at in range(0, n, 4096):
        w = weight[at : at + 4096].double()
        top = w.abs().amax(1, keepdim=True).clamp(min=1e-30)
        best = torch.full((len(w), 1), torch.inf, dtype=torch.float64, device=w.device)
        scale = top / 7
        for step in range(24):
            s = top / 7 * (1.12 - 0.03 * step)
            error = (w - (w / s).round().clamp(-8, 7) * s).square().sum(1, keepdim=True)
            scale = torch.where(error < best, s, scale)
            best = torch.minimum(error, best)
        scale = scale.float().double()  # the value the kernel multiplies with
        q = (w / scale).round().clamp(-8, 7)
        near = q * scale
        bounds[at : at + len(w), 0] = scale[:, 0].float()
        bounds[at : at + len(w), 1] = ((w - near).norm(dim=1) * UP).float()
        bounds[at : at + len(w), 2] = (torch.maximum(w.norm(dim=1), near.norm(dim=1)) * UP).float()
        nibbles = (q.long() + 8).view(len(w), -1, 8)[..., lane]
        word = (nibbles << shift).sum(-1)
        codes[at : at + len(w)] = torch.where(word >= 1 << 31, word - (1 << 32), word).int()
    return codes.view(n, RANK // 32, 4), bounds


def pack_embedding(embed: Tensor) -> tuple[Tensor, Tensor]:
    """[V, 256] FP16 rows to [V, 4] (se, 1 / se, |e|, sum of e8) and [V] |e - se e8|."""
    table = torch.empty(len(embed), 4, dtype=torch.float32, device=embed.device)
    error = torch.empty(len(embed), dtype=torch.float32, device=embed.device)
    for at in range(0, len(embed), 8192):
        e = embed[at : at + 8192].float()
        se = e.abs().amax(1).clamp(min=1e-20) / 127
        inverse = 1 / se
        e8 = (e * inverse[:, None]).round()
        if bool((e8.abs() > 127).any()):
            raise ValueError("V4.1 draft picks: an embedding row does not fit eight bits")
        table[at : at + len(e)] = torch.stack((se, inverse, e.double().norm(dim=1).mul(UP).float(), e8.sum(1)), 1)
        error[at : at + len(e)] = ((e.double() - e8.double() * se[:, None].double()).norm(dim=1) * UP).float()
    return table, error


class DraftTokens:
    """Five picks for one request on one card of four."""

    def __init__(self, weight: Tensor, embed: Tensor, start: int, rank: int, boxes: list[int]) -> None:
        """``weight``: this card's [n, 256] rows, BF16 bits as int16. ``embed``: [V, 256] FP16."""
        if len(set(boxes)) != 4 or any(b % 16 or not b for b in boxes):
            raise ValueError("V4.1 draft picks need four aligned shared buffers")
        self.op = ops()
        self.weight, self.embed, self.start, self.rank, self.boxes = weight, embed, start, rank, boxes
        self.code, self.row = pack_rows(weight.view(torch.bfloat16))
        self.table, self.error = pack_embedding(embed)
        device = weight.device
        self.floor = torch.full((STEPS,), EMPTY, dtype=torch.int32, device=device)
        self.best = torch.zeros(-(-len(weight) // BLOCK), 2, dtype=torch.int32, device=device)
        self.state = torch.zeros(3, dtype=torch.int32, device=device)  # flag, token; arrived
        self.greedy = torch.zeros(1, dtype=torch.float32, device=device)
        self.no_key = torch.zeros(1, dtype=torch.int64, device=device)
        self.no_positions = torch.zeros(STEPS, dtype=torch.int64, device=device)
        self.op.pick_reset(boxes[rank], BOX_BYTES)
        self.trust: Tensor | None = None

    def mark_dead_rows(self, confidence: Tensor, row_cost: float) -> None:
        """From now on ``head_input`` and the picks also weigh each draft against its row.

        ``confidence``: the drafter's [1, 5376] confidence head. ``row_cost``: the part of a
        full round that one verify row takes.
        """
        width = confidence.numel() - RANK
        if not 0.0 <= row_cost < 1.0 / STEPS or width != 5120:
            raise ValueError("V4.1 live rows: a row costs less than a fifth of a round; the head is [1, 5376]")
        head = confidence.reshape(-1).to(self.weight.device, torch.float32)
        self.trust_hidden, self.trust_embed = head[:width].clone(), head[width:].clone()
        self.row_cost = torch.full((1,), row_cost, dtype=torch.float32, device=head.device)
        self._cost, self._weighed = row_cost, True
        self.trust = torch.zeros(2 * STEPS, dtype=torch.float32, device=head.device)

    def weigh(self, on: bool) -> None:
        """Outside the graph, before the picks: may drafts of this round be marked dead?

        Only a round that ShardAccept checks can tell a dead draft from a guess.
        """
        if self.trust is not None and on != self._weighed:
            self.row_cost.fill_(self._cost if on else -1.0)
            self._weighed = on

    def head_input(self, hidden: Tensor, norm: Tensor) -> Tensor:
        """The drafter's last norm: [n, 5120] FP32 rows to the head's FP16 input."""
        x = torch.empty(hidden.shape, dtype=torch.float16, device=hidden.device)
        extra = () if self.trust is None else (self.trust_hidden, self.trust[: len(x)])
        self.op.head_input(hidden.float().contiguous(), norm, x, *extra)
        return x

    def __call__(self, logits: Tensor, anchor: Tensor, temperature: Tensor | None = None,
                 key: Tensor | None = None, positions: Tensor | None = None,
                 temperature_scale: float = 1.0) -> Tensor:
        """This card's [5, n] FP16 base logits to the five tokens, the same on every card.

        With live rows the drafts not worth a row are DEAD; ``head_input`` ran just before.
        """
        if temperature is None:
            temperature, key, positions = self.greedy, self.no_key, self.no_positions
        anchor = anchor.reshape(-1)[:1].to(torch.int64)
        tokens = torch.empty(STEPS, dtype=torch.int64, device=logits.device)
        extra = () if self.trust is None else (self.trust, self.trust_embed, self.row_cost, DEAD)
        self.op.tokens(self.boxes, self.rank, logits, self.start, self.code, self.row, self.weight,
                       self.embed, self.table, self.error, anchor, temperature, temperature_scale,
                       key, positions, self.floor, self.best, self.state, tokens, *extra)
        return tokens


def build(markov, layout: tuple[int, int]) -> DraftTokens:
    """Once per last-stage worker. ``markov``: the drafter's MarkovGreedy (whole table)."""
    from vllm.distributed import get_tp_group
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

    group = get_tp_group()
    if group.world_size != 4 or torch.cuda.get_device_capability() != (7, 0):
        raise ValueError("VLLM_V41_DRAFT_TOKENS needs four SM70 cards in one tensor-parallel group")
    if group.device_communicator.ca_comm is None or group.device_communicator.ca_comm.disabled:
        raise ValueError("VLLM_V41_DRAFT_TOKENS needs direct access between the four cards")
    start, count = layout
    boxes = CustomAllreduce.create_shared_buffer(BOX_BYTES, group=group.cpu_group)
    picks = DraftTokens(markov.weight[start : start + count], markov.embed, start, group.rank_in_group, boxes)
    group.barrier()  # nobody may write into a box before its owner has emptied it
    logger.info("VLLM_V41_DRAFT_TOKENS=1 active: five picks a launch from shard %d+%d, rank %d",
                start, count, group.rank_in_group)
    return picks
