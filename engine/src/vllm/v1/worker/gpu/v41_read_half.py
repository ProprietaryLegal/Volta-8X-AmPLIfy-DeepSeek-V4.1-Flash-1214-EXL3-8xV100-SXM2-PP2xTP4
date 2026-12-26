# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_READ_HALF in a worker: what the switch needs of the server, the way back between the boards, and which side
of a long read this card has. What a step does is models/deepseek_v41/read_half_run.py, the why read_half.py.

The first board's asks take the hand-off's own way (PP_BULK), one message behind the other, between the hand-offs of the
steps before and after: a step of several chunks has none of its own. The answers need a way back, opened here, with a
landing buffer of 10 MiB a card of the first board for as long as the server runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import torch
import torch.distributed as dist

from vllm import envs
from vllm.logger import init_logger
from vllm.models.deepseek_v41 import read_half
from vllm.models.deepseek_v41.read_half import KNOB
from vllm.models.deepseek_v41.read_half_run import About, First, Second, Wires
from vllm.v1.worker.gpu.v41_bulk import BulkSend, BulkTake
from vllm.v1.worker.gpu.v41_hop import pair

if TYPE_CHECKING:
    from vllm.models.deepseek_v41.model import DeepseekV41Model
    from vllm.v1.worker.gpu.v41_pp_handoff import LeanHandoff

logger = init_logger(__name__)

_TAG: Final = 1223  # between the hosts of a rail, apart from the hand-offs' headers

# Each of these decides what a chunk looks like between two layers, or what buffers a longer step would take. The last one
# lets the second board begin: without it a step's header leaves behind the first board's forward, which waits for the
# second board's answers, and both hosts stand still for good.
_ON: Final = (
    "HC_ROWS", "HC_QUARTER", "EDGE_ROWS", "NORM_ROWS", "QKV_ROWS", "STEP_ROPE", "SKIP_SPLIT",
    "DRAFT_CONTEXT_ROWS", "DRAFT_FEW_ROWS", "TAP_ROWS", "ENGRAM_QUICK", "PP_CONTROL_AHEAD",
)
_AS: Final = (("PP_BULK", "1"), ("ROWS_EXCHANGE", "1"), ("PROMPT_CACHE", "3"), ("PREFILL_SKIP_ROWS", str(read_half.SKIPPED)))
# WIRES and BOARD keep an order of calls for one chunk at a time; nobody has shown yet that several in turn keep it.
_OFF: Final = (
    ("READ_SLICES", "0"), ("PROMPT_TAIL", "0"), ("PP_ROUND_AS", ""), ("PP_BOUNDARY_SIM", None), ("WIRES", "0"), ("BOARD", "0"),
)


def faults(model: DeepseekV41Model, max_rows: int) -> list[str]:
    """Why this server cannot read that way."""

    def value(name: str) -> object:
        return getattr(envs, f"VLLM_V41_{name}")

    stage, store = model.stage, model._v41_shared.store
    found = [f"VLLM_V41_{name}=1 is needed" for name in _ON if value(name) is not True]
    found += [f"VLLM_V41_{name}={want} is needed, not {value(name)!r}" for name, want in _AS if value(name) != want]
    found += [f"VLLM_V41_{name} is {value(name)!r}" for name, want in _OFF if value(name) != want]
    if stage.stages != 2 or read_half.CUT not in (stage.first, stage.stop):
        found.append(f"{stage.stages} stages, this one of layers {stage.first} to {stage.stop}")
    if tuple(model.config.compress_ratios[1:read_half.CUT]) != (0, *[read_half.RATIO] * (read_half.CUT - 2)):
        found.append("the first layers' keys are compressed in another way")
    if not getattr(store, "paged", False):
        found.append("the chats have no pages of their own (VLLM_V41_PACKED_KV, VLLM_V41_KV_PAGES)")
    if envs.VLLM_V41_WINDOW_RING != "1":
        found.append("VLLM_V41_WINDOW_RING=1 is needed")
    if max_rows < read_half.CHUNK:
        found.append(f"a chunk has at most {max_rows} rows")
    if not 0 < envs.VLLM_V41_TURN_ROWS <= read_half.LEAST[-1]:
        found.append(f"VLLM_V41_TURN_ROWS is {envs.VLLM_V41_TURN_ROWS}: the cards must divide a chunk of {read_half.LEAST[-1]} rows too")
    taps = model.aux_hidden_state_layers
    if stage.is_last and (not taps or min(taps) <= read_half.CUT):
        found.append(f"the drafter reads layers {sorted(taps)}")
    return found


class HostWords:
    """A few numbers from one host to the other end of the rail."""

    def __init__(self, group: dist.ProcessGroup, partner: int) -> None:
        self.group, self.partner = group, partner

    def tell(self, words: list[int]) -> None:
        dist.send(torch.tensor(words, dtype=torch.int64), dst=self.partner, group=self.group, tag=_TAG)

    def hear(self, count: int) -> list[int]:
        words = torch.empty(count, dtype=torch.int64)
        dist.recv(words, src=self.partner, group=self.group, tag=_TAG)
        return words.tolist()


def open_read_half(model: DeepseekV41Model, handoff: LeanHandoff) -> None:
    """Both boards at the same time, once the matrices are loaded and before anything counts the cards' free memory."""
    found = faults(model, handoff.max_rows)
    if found:
        raise ValueError(f"{KNOB}=1: " + "; ".join(found))
    pp = handoff.pp
    group, partner = pp.cpu_group, pp.ranks[1 - pp.rank_in_group]
    words = HostWords(group, partner)
    if model.stage.is_first:
        assert handoff.bulk_send is not None and model.engram_io is not None
        norm = pair(group, About.of(model), partner)
        assert isinstance(norm, torch.Tensor)
        back = BulkTake(group, partner, [read_half.ANSWER_BYTES])
        readers = [model.engram_io, *(model.chunk_engram_io() for _ in range(read_half.LANES - 1))]
        model.read_half = First(model, Wires(handoff.bulk_send, back, words), norm.to(handoff.device), readers)
    else:
        assert handoff.bulk_take is not None
        about = pair(group, model.layers[read_half.CUT].attn_norm.weight.detach().cpu(), partner)
        assert isinstance(about, About)
        out = BulkSend(group, partner)
        model.read_half = second = Second(model, Wires(out, handoff.bulk_take, words), about)
        most = max(sum(sizes) for sizes in second.matrix_bytes.values())
        if most > handoff.bulk_take.room:
            raise ValueError(f"{KNOB}: a layer's matrices take {most} bytes, the hand-off's buffer has {handoff.bulk_take.room}")
    logger.info("%s=1 active (stage %d, TP rank %d)", KNOB, pp.rank_in_group, handoff.tp.rank_in_group)
