# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_PP_EARLY6: a round's residual leaves the first board before the last experts have run.

A round of six rows hands 492 KB on, the residual's four FP32 streams, and a board writes 6.2 GB/s into host memory. From the
last sum on the first board to the first mix on the second that made 185 us (measured): the expansion, copies out
of the graph, 95 us of writing, the partner's reading, copies into the graph, and five small launches in it. But the second
half of a layer only adds to the residual: with its output, an eighth of the bytes, and 24 weights a row anyone who has the
residual before can make the residual after. So the first board's graph sends the residual itself while its last experts run,
and behind their sum that sum (kernels/v41early6). The second board's graph waits for both behind its small launches, adds the
one to the other in the runner's input buffers with expand_hc's own sums, and goes on.

The arguments of a graph's launches never change. The sending cards count their rounds in their own memory, and their host
counts along (``Rounds``): every forward of six rows is one, warm-ups too. The control record that goes ahead of a forward says
which number it has; the receiving host writes that number where its graph looks. A number nobody is told of does no harm.
"""

from __future__ import annotations

import ctypes as ct
import time
from collections.abc import Callable
from typing import Final

import torch
import torch.distributed as dist
from torch import Tensor

from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm.logger import init_logger
from vllm.model_executor.kernels import v41early6_bind as launches
from vllm.model_executor.kernels.v41early6_bind import BOXES, COUNTS, LANDING, PRE, ROWS, SLOTS, TILES
from vllm.models.deepseek_v41.early_rows import Departed, Mix
from vllm.v1.worker.gpu.v41_hop import _PAGE, WAIT_SECONDS, HostBlock, pair

SWITCH: Final = "VLLM_V41_PP_EARLY6"
_MOST: Final = 2**31  # a number is a word of the card's
logger = init_logger(__name__)


class Rounds:
    """The numbers of the first board's rounds, as this host knows them, and which of the eight slots may be written.

    ``taken``: the words in which the partner's card says which round it read last. ``counted``: what this card has counted."""

    def __init__(self, taken: Tensor, counted: Callable[[], list[int]]) -> None:
        self._taken, self._counted = taken.numpy(), counted
        self.last: int | None = None  # the number of the last launch; None: nobody has asked yet
        self._read = 0  # up to here every tile has been read
        self._told = [0] * SLOTS  # by slot: the round in it that the partner was told of, 0 for none
        self._ahead = False  # the last launch is of a round whose step has not come

    def ahead(self) -> None:
        """VLLM_V41_ROUND_AHEAD: the next launch is of a round whose step comes later."""
        self.coming()
        self._ahead = True

    def dropped(self) -> None:
        """The step came and was another one: the partner is never told of the round launched for it."""
        self._ahead = False

    def coming(self) -> int:
        """The number that the next launch will have, or has if it went ahead of its step. The first time the card says how many
        warm-ups it has counted."""
        if self._ahead:
            assert self.last is not None
            return self.last
        if self.last is None:
            counted = set(self._counted())
            if len(counted) != 1:
                raise RuntimeError(f"{SWITCH}: the launches of one round have counted {sorted(counted)}")
            self.last = counted.pop()
        if self.last + 1 >= _MOST:
            raise RuntimeError(f"{SWITCH}: {self.last} rounds, a word holds no more")
        return self.last + 1

    def tell(self, number: int) -> int:
        """The partner will be told to take this round."""
        self._free(number)
        self._told[number % SLOTS], self._ahead = number, False
        return number

    def leaves(self) -> None:
        """Right before a launch or a replay."""
        if self.last is not None:
            self.last += 1
            self._free(self.last)

    def _free(self, number: int) -> None:
        """The slot's last round has been read, or nobody was to read it."""
        slot = number % SLOTS
        old = self._told[slot]
        if old in (0, number):
            return
        if self._read < old:
            until = time.monotonic() + WAIT_SECONDS
            while (read := int(self._taken.min())) < old:
                if time.monotonic() > until:
                    raise RuntimeError(f"{SWITCH}: round {old} was never taken")
            self._read = read
        self._told[slot] = 0


class Left(Departed):
    """What a forward returns whose launches have sent the round."""

    def __init__(self, rounds: Rounds) -> None:
        super().__init__()
        self.rounds = rounds

    def again(self) -> None:
        self.rounds.leaves()


class Early6Send:
    """The first board's card of one rail. Made at the same time as its partner's ``Early6Take``."""

    def __init__(self, rank: int, pp: dist.ProcessGroup, partner: int, device: torch.device) -> None:
        self.lib, self.rank = launches.library(), rank
        source = pair(pp, None, partner)
        self.block = HostBlock.open(source)  # type: ignore[arg-type]
        self.land = self.block.ptr + _PAGE
        self.counts = torch.zeros(COUNTS, dtype=torch.int32, device=device)
        self.side = torch.cuda.Stream()
        self.rounds = Rounds(self.block.view[:TILES], self._counted)

    def _counted(self) -> list[int]:
        torch.cuda.synchronize()
        return self.counts.tolist()

    def rows(self, hidden: Tensor) -> None:
        """The residual before the last experts, on a stream of its own beside them. Nothing writes it any more in this forward."""
        if not torch.cuda.is_current_stream_capturing():
            self.rounds.leaves()
        self.side.wait_stream(torch.cuda.current_stream())
        launches.rows(self.lib, self.rank, hidden, self.land, self.counts, self.side.cuda_stream)

    def last(self, y: Tensor, mix: Mix) -> Left:
        """The experts' sum and the layer's weights. The forward ends here: there is no residual to expand on this board."""
        pre, post, comb = mix
        stream = torch.cuda.current_stream()
        launches.last(self.lib, self.rank, y, pre, post, comb, self.land, self.counts, stream.cuda_stream)
        stream.wait_stream(self.side)
        if torch.cuda.is_current_stream_capturing():
            logger.info_once("%s=1 captured: a round's six rows leave inside the graph", SWITCH, scope="process")
        return Left(self.rounds)


class Early6Take:
    """The second board's card of one rail."""

    def __init__(self, rank: int, pp: dist.ProcessGroup, tp: dist.ProcessGroup, partner: int, device: torch.device) -> None:
        from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

        self.lib, self.rank = launches.library(), rank
        self.block = HostBlock.make(_PAGE + SLOTS * LANDING)
        self.boxes: list[int] = CustomAllreduce.create_shared_buffer(BOXES, group=tp)
        CudaRTLibrary().cudaMemset(ct.c_void_p(self.boxes[rank]), 0, BOXES)
        self.number = torch.zeros(1, dtype=torch.int32, device=device)  # 0: a forward that nothing is sent for, a warm-up
        self.turns = torch.zeros(TILES, dtype=torch.int32, device=device)
        torch.cuda.synchronize()
        dist.barrier(group=tp)
        pair(pp, self.block.source, partner)
        self.status = self.block.view[TILES : TILES + 1]
        self.last = 0

    def expect(self, number: int) -> None:
        """Before the forward's launch: the round it waits for."""
        if late := int(self.status[0]):
            raise RuntimeError(f"{SWITCH}: round {late} did not arrive within {WAIT_SECONDS} s")
        if not self.last < number < _MOST:
            raise RuntimeError(f"{SWITCH}: round {number} was announced behind round {self.last}")
        self.last = number
        launches.expect(self.lib, self.number, number, torch.cuda.current_stream().cuda_stream)

    def __call__(self, hidden: Tensor, pre: Tensor) -> None:
        """In the forward, behind what needs no residual: its launch waits for the round and writes both tensors."""
        at = self.block.ptr
        launches.take(
            self.lib, self.rank, at + _PAGE, self.boxes, self.number, self.turns, hidden, pre, at, at + 4 * TILES,
            WAIT_SECONDS * 10**9, torch.cuda.current_stream().cuda_stream,
        )  # fmt: skip
        if torch.cuda.is_current_stream_capturing():
            logger.info_once("%s=1 captured: a round's graph waits for its six rows", SWITCH, scope="process")


def places(buffers: dict[str, Tensor] | None) -> dict[str, Tensor]:
    """The runner's input buffers, in which the second board's launch makes the residual."""
    if buffers is None:
        raise RuntimeError(f"{SWITCH}: a round without the runner's input buffers")
    at = {name: buffers[name][:ROWS] for name in ("hidden", "pre")}
    if at["pre"].shape != PRE:
        raise RuntimeError(f"{SWITCH}: input buffers of {[tuple(t.shape) for t in at.values()]}")
    return at
