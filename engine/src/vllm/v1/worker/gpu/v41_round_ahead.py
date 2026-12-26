# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ROUND_AHEAD=1: the first board runs a lone chat's next round as soon as its inputs are ready, without waiting for its step.

With VLLM_V41_INPUTS_AHEAD the next round's inputs lie on the first board's card behind the last board's guesses. The step that launches the
round's graph has a longer way: the last board's worker reads the round's tokens, the engine takes them in and schedules, the first board's
workers unpack the step. The card waited 640 us of a 16.7 ms round for it (measured, 900 rounds). But a chat that writes alone gives that
step again and again, and its graph takes nothing from the step that the card does not have. So the empty step launches the graph too.

The step finds one of these:

- no round ahead: it runs its own, as without the switch;
- the round ahead is this step's: nothing is launched for its forward. All that surrounds a forward is done now, with this step's numbers: the
  announcement to the last board, the hand-off of what the graph gives, the notes about commit and rings;
- another step came (the chat ended, a grammar or another chat began, a prompt): the round is not used. Its tokens were the chat's own and
  its state was committed before it ran, so it leaves what refused guesses leave, rows that every later round writes before it reads them, and
  a forward that waits for its commit: ``step`` takes that note back.

Its rows in the window's rings lie where the chat's oldest rows lay. Whether a round ran ahead is the first board's own affair, so the scheduler
and both boards count it behind every round (``v41_multi_seq.RingTrack``, ``rounds_ahead``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.v1.core.sched.v41_multi_seq import snapshot_hit_requested
from vllm.v1.v41_round_clock import Card
from vllm.v1.worker.gpu.model_states.deepseek_v41 import DeepseekV41ModelState
from vllm.v1.worker.gpu.v41_inputs_ahead import ROWS, SAY_EVERY, InputsAhead, is_round

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.v41_early6 import Rounds

logger = init_logger(__name__)
SWITCH: Final = "VLLM_V41_ROUND_AHEAD"


@dataclass(frozen=True)
class Begun:
    """A round whose graph is launched before its step."""

    request: str
    desc: BatchExecutionDescriptor  # the graph, as chosen for the chat's length
    output: Any  # what it gives
    pending: list[torch.Tensor]  # the notes its forward leaves until its commit
    numbers: Rounds | None  # VLLM_V41_PP_EARLY6: it has counted itself as one of the board's rounds


def require(runner: GPUModelRunner, stages: int) -> None:
    config = runner.vllm_config
    wrong = {
        f"two boards, not {stages}": stages != 2,
        "VLLM_V41_INPUTS_AHEAD": envs.VLLM_V41_INPUTS_AHEAD == "0",
        "VLLM_V41_MULTI_SEQ=1": runner.v41_multi_seq is None,
        "VLLM_V41_SNAPSHOT_HIT=1 (its rows lie where a chat's oldest window rows lay)": not snapshot_hit_requested(),
        "VLLM_V41_PP_LEAN_HANDOFF=1": os.environ.get("VLLM_V41_PP_LEAN_HANDOFF") != "1",
        "VLLM_V41_GRAPH_OUTPUT=1 (a round's output is the graph's own)": not envs.VLLM_V41_GRAPH_OUTPUT,
        f"blocks for {ROWS} rows ahead, not {config.num_lookahead_tokens}": config.num_lookahead_tokens < ROWS,
        "no VLLM_V41_TWICE": bool(envs.VLLM_V41_TWICE),
    }
    if missing := [what for what, is_wrong in wrong.items() if is_wrong]:
        raise ValueError(f"{SWITCH}=1 needs {'; '.join(missing)}")


class RoundAhead:
    """One a worker of the first board."""

    def __init__(self, runner: GPUModelRunner, inputs: InputsAhead) -> None:
        self.runner, self.inputs = runner, inputs
        self.begun: Begun | None = None
        self.launched = self.taken = self.dropped = 0
        logger.info("%s=1 active: a lone chat's next round is launched behind its inputs", SWITCH)

    def launch(self) -> None:
        """The empty step, behind ``InputsAhead.launch``: the slot is the round's, and what the round before left is committed."""
        ahead = self.inputs.ahead
        if self.begun is not None:
            raise RuntimeError(f"{SWITCH}: a round is launched already")
        if ahead is None or ahead.round.schedule.v41_concurrent:
            return
        runner, graphs = self.runner, self.runner.cudagraph_manager
        assert graphs is not None
        # The host's count is still that of the round before, which gives the chat one to six tokens.
        before = int(ahead.inputs.batch.num_computed_tokens_np[0])
        fewest, most = before + 1 + ROWS, before + 2 * ROWS
        if most > runner.max_model_len:
            return
        desc, longer = (
            graphs.select_attention_graph(ahead.round.desc, torch.tensor([end], dtype=torch.int32)) for end in (fewest, most)
        )
        if desc != longer:
            return  # the chat's length decides which graph it is, and only the step knows it
        state = runner.model_state
        assert isinstance(state, DeepseekV41ModelState)
        state.before_round_ahead(most)
        if runner._live_rows is not None:
            runner._live_rows.expect(True)
        model = runner.get_model().model
        numbers = None if model.leaves6 is None else model.leaves6.rounds
        if numbers is not None:
            numbers.ahead()
        if runner.round_clock is not None:
            runner.round_clock.card(Card.GRAPH)
        output = graphs.run_fullgraph(desc)
        self.launched += 1
        self.begun = Begun(ahead.round.request, desc, output, model.uncommitted(), numbers)

    def step(self, schedule: SchedulerOutput) -> None:
        """The worker has a step, and nothing of it is announced or on the card yet: the round ahead is its own, or is dropped."""
        begun = self.begun
        if begun is None or (is_round(schedule) == begun.request and not schedule.scheduled_new_reqs):
            return
        self.begun = None
        torch._foreach_zero_(begun.pending)
        if begun.numbers is not None:
            begun.numbers.dropped()
        self.dropped += 1

    def take(self, desc: BatchExecutionDescriptor, inputs_taken: bool) -> Begun | None:
        """In place of the graph's replay. ``desc``: the graph the step has chosen."""
        begun, self.begun = self.begun, None
        if begun is None:
            return None
        if desc != begun.desc or not inputs_taken:
            raise RuntimeError(f"{SWITCH}: the step asks for {desc} (its inputs taken: {inputs_taken}), {begun.desc} ran ahead")
        self.taken += 1
        if self.taken == 1 or self.taken % SAY_EVERY == 0:
            logger.info("%s: %d rounds ran ahead of their step, %d were dropped", SWITCH, self.taken, self.dropped)
        return begun
