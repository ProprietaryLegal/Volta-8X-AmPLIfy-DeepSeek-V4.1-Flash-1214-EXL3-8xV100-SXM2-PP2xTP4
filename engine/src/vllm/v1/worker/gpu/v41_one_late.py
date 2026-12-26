# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_EXL3_ONE: no token leaves after a launch of exl3_one that gave up waiting.

The blocks of that launch wait for each other. By their order that cannot stand still; should it all the same, each wait
ends after about ten seconds, the launch ends with words that are no result, and its card writes 1 into host memory. All
workers share that page, a word each, because a wrong sum on one card is in the answer of all: the last stage reads every
word once the round's tokens have arrived and before they are handed out. By then every launch the tokens come from has
ended, on the boards before this one too, and a card's word is in host memory before its launch ends. A word stays set.

The server ends there, as after every error in a step: no worker leaves before every card has had the time to finish what
it holds (MultiprocExecutor.end_after_error; 25 s with this switch, for the launches behind it may stand still as well).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, ClassVar

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.v1.worker.worker_base import AfterTheStep

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.v41_hop import HostBlock

logger = init_logger(__name__)
SWITCH = "VLLM_V41_EXL3_ONE"
GAVE_UP = f"{SWITCH}: an expert launch stood still and gave up on worker"
APART = 16  # words between two workers': a cache line


class Words:
    """The page. ``here`` is this process's; None: the switch is off."""

    here: ClassVar[Words | None] = None

    def __init__(self, block: HostBlock, workers: int) -> None:
        self.block = block
        self.words = block.view[: workers * APART : APART]

    @classmethod
    def join(cls, rank: int, workers: int, group: dist.ProcessGroup) -> Words:
        """Worker 0 makes the page, the others open it. Every worker calls this."""
        from vllm.v1.worker.gpu.v41_hop import HostBlock

        block = HostBlock.make(workers * APART * 4) if rank == 0 else None
        source = [None if block is None else block.source]
        dist.broadcast_object_list(source, src=0, group=group)
        if block is None:
            assert source[0] is not None
            block = HostBlock.open(source[0])
        dist.barrier(group=group)  # worker 0 lives on while the others open its page
        return cls(block, workers)

    def address(self, rank: int) -> int:
        """This worker's word, as its card sees it."""
        return self.block.ptr + rank * APART * 4

    def check(self) -> None:
        if gave_up := torch.nonzero(self.words).flatten().tolist():
            raise AfterTheStep(f"{GAVE_UP} {', '.join(map(str, gave_up))}; this round's tokens are not handed out")


def start(rank: int, config: VllmConfig, v2_runner: bool) -> None:
    """For every worker, before the first launch of the model."""
    from vllm.distributed.parallel_state import get_world_group
    from vllm.model_executor.layers.fused_moe.experts.exl3_8r import decode
    from vllm.models.deepseek_v41.contract import require_one_split

    if not decode.one_launch():
        return
    parallel = config.parallel_config
    require_one_split(SWITCH, parallel.pipeline_parallel_size, parallel.tensor_parallel_size)
    if not v2_runner or config.scheduler_config.async_scheduling or parallel.data_parallel_size != 1:
        raise ValueError(f"{SWITCH}=1 needs model runner V2 without async scheduling, one engine: the words are read there")
    if os.environ.get("VLLM_V41_STORE", "0") != "0":
        raise ValueError(f"{SWITCH}=1 does not run with VLLM_V41_STORE: rows of a round that is held back could already be on disk")
    world = get_world_group()
    words = Words.join(rank, world.world_size, world.cpu_group)
    decode.tell(words.address(rank))
    Words.here = words
    logger.info("%s: worker %d of %d writes and reads the shared page", SWITCH, rank, world.world_size)


def check() -> None:
    """After the round's tokens have arrived, before they leave this worker."""
    if Words.here is not None:
        Words.here.check()
