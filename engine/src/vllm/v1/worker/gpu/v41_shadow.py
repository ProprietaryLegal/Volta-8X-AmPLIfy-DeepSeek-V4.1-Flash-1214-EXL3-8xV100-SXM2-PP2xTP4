# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_SHADOW on a worker: the round that runs ahead. What it is and who decides: vllm/v1/v41_shadow.py.

The runner calls ``begin`` in every step before anything new enters its tables, ``launched`` behind the forward of a step with
rows, ``ahead`` in a step without, ``take`` in place of a forward that stands already, and on the last board ``look`` and
``answered`` around its wait for a round's tokens.

The first board starts the round while the count of the one before is unknown. Everything on the card stands then as if all
six tokens had been kept, which is the only case in which the round is used: the position is six further already, and the
slot's state is committed for six, out of the way of the count that comes later (shadow_commit.py). That count is taken on
the main stream, behind the round's graph. The last board knows how the round before ended and runs its half only if it is
the next round. It always takes the first board's announcement, so both ends of the hand-off count alike.

A round that is not used leaves rows behind that every later round writes before it reads them: a refused guess does no
less. Its places in the window's rings are the exception, and ``RingTrack.touched`` says so.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.models.deepseek_v41.live_rows import DEAD
from vllm.models.deepseek_v41.shadow_commit import ShadowCommit
from vllm.v1.v41_shadow import KNOB, LEAST, ROUND, Answer, Copy, Go, Offer, Side, Standing, Tokens, judged, require
from vllm.v1.worker.gpu.buffer_utils import async_copy_to_gpu
from vllm.v1.worker.gpu.model_states.deepseek_v41 import DeepseekV41ModelState
from vllm.v1.worker.gpu.v41_inputs_ahead import Inputs, prepared, with_attention

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vllm.sequence import IntermediateTensors
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.v41_hop import BackSend, BackTake
    from vllm.v1.worker.gpu.v41_pp_handoff import LeanHandoff

logger = init_logger(__name__)

WAIT_SECONDS: Final = 120.0
SAY_EVERY: Final = 1024  # rounds; before that at every power of two, so that a short run says something too
GUESSES, KEPT, TURN = slice(12, 22, 2), 22, 24  # words of a round's result in host memory (v41_hop.py)


@dataclass(frozen=True)
class _Offered:
    """The last step with rows, if a round may run behind it."""

    schedule: SchedulerOutput
    desc: BatchExecutionDescriptor
    slot: int
    turn: int  # the result that brought this round's guesses
    told: int  # the same one's number among those of VLLM_V41_KEPT_FIRST, where it is on


@dataclass(frozen=True)
class _Ran:
    """A round that ran ahead, for the step that takes it."""

    inputs: Inputs
    desc: BatchExecutionDescriptor
    output: Any  # what its graph gave

    def hidden(self, with_auxiliary: bool) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        """On the last board, as ``GPUModelRunner`` keeps it for the choice and the drafter."""
        return self.output if with_auxiliary else (self.output, None)


def due(rounds: int) -> bool:
    return rounds & (rounds - 1) == 0 or rounds % SAY_EVERY == 0


class _Counted:
    """What the log says: how often, and for which lengths of the match it was right."""

    def __init__(self) -> None:
        self.offers = self.taken = self.dropped = 0
        self.by_length: dict[int, list[int]] = {}  # tokens alike (8: and more): [hits, misses]
        self.looked = 0.0

    def ended(self, alike: int, answer: Answer) -> None:
        self.by_length.setdefault(min(alike, 8), [0, 0])[answer is Answer.MISS] += 1

    def __str__(self) -> str:
        hits = sum(h for h, _ in self.by_length.values())
        misses = sum(m for _, m in self.by_length.values())
        lengths = ", ".join(f"{k}{'+' if k == 8 else ''}: {h}/{h + m}" for k, (h, m) in sorted(self.by_length.items()))
        return (
            f"{self.offers} rounds looked for a copy ({self.looked / max(1, self.offers) * 1e3:.2f} ms each), {hits + misses} found one, "
            f"{hits} were right (by tokens alike: {lengths or 'none'}), {self.taken} taken as the next round, {self.dropped} dropped"
        )


class Shadow:
    """One a worker, on both boards."""

    def __init__(self, runner: GPUModelRunner, wire: LeanHandoff) -> None:
        require(runner.vllm_config)
        state = runner.model_state
        if not isinstance(state, DeepseekV41ModelState) or runner.v41_multi_seq is None or runner.pp_handler is None:
            raise ValueError(f"{KNOB}=1 is for DeepSeek-V4.1's slots on two boards")
        ends = (wire.hop_take, wire.early6_take) if runner.is_last_pp_rank else (wire.hop_send, wire.early6_send)
        if not any(ends) or wire.six_bulk:
            raise ValueError(f"{KNOB}=1: this board has no six-row hand-off of its own")
        self.runner, self.wire, self.state = runner, wire, state
        self.side, self.commit = Side(DEAD), ShadowCommit(runner.get_model().model)
        self.counted = _Counted()
        self._offered: _Offered | None = None
        self._ran: _Ran | None = None
        self._stood: Standing | None = None  # what stood when this step began
        self._answer: Answer | None = None  # the last board's, of the offered round
        logger.info(
            "%s=1 active (%s board): the next round starts on tokens copied from the chat, from %d alike on",
            KNOB, "last" if runner.is_last_pp_rank else "first", LEAST,
        )

    # -- every step ----------------------------------------------------------------------------------------------------------------
    def begin(self, out: SchedulerOutput) -> None:
        """Behind the ring's turn and the slot's binding, before requests are added."""
        for request in out.finished_req_ids | (out.preempted_req_ids or set()):
            self.side.gone(request)
        for new in out.scheduled_new_reqs:
            assert new.prefill_token_ids is not None
            self.side.started(new.req_id, new.prefill_token_ids)
        if not out.num_scheduled_tokens:
            return
        if out.v41_begun:
            self._stood = self.side.taken(True)
        else:
            self._stood = None
            self.drop()

    def drop(self) -> None:
        """What stands is not the next round: the one before did not keep all its tokens, or another step came. Its count is
        committed already, unless its request is gone: then nobody asks for the slot's state again before it is made anew."""
        if self.side.taken(False) is None:
            return
        self._ran = self.state.late_commit = None
        self.commit.drop()
        self.counted.dropped += 1
        self._say_ended()

    def _say_ended(self) -> None:
        """On the first board: a round that ran ahead there was the next one, or was not. The last board says it with its own count."""
        taken, dropped = self.counted.taken, self.counted.dropped
        if not self.runner.is_last_pp_rank and due(taken + dropped):
            logger.info("%s: %d rounds started ahead here, %d were the next round, %d were thrown away", KNOB, taken + dropped, taken, dropped)

    def is_next(self) -> bool:
        """With VLLM_V41_ROUND_AHEAD, on the first board, in the empty step: whether what stands is the next round. The board has
        nothing else to run until it knows. If it is not, the next round's graph leaves right away: its inputs are launched
        already, behind the same result, so the card makes them while this looks. The result it waits for comes from the last
        board's card and needs nothing of this worker."""
        if self.side.stands is None:
            return False
        assert self._offered is not None
        copy, handler = self._copy(), self.runner.pp_handler
        assert handler is not None
        # With VLLM_V41_KEPT_FIRST what the round kept is here before its guesses, so nothing is lost by looking.
        result = self._came(handler.back, self._offered.turn + 1) if handler.kept is None else self._came(handler.kept, self._offered.told + 1)
        kept = int(result[KEPT])
        return judged(copy, kept, int(result[: 2 * ROUND : 2][kept - 1])) is Answer.HIT

    def launched(self, out: SchedulerOutput, desc: BatchExecutionDescriptor, was: Standing | None = None) -> None:
        """Behind the forward of a step with rows (``was``: it had run ahead). ``desc``: the graph it asked for."""
        offer = out.v41_shadow
        assert offer is None or isinstance(offer, Offer)
        self.side.runs(offer, was)
        self._offered = self._answer = None
        if offer is None:
            return
        if desc.cg_mode != CUDAGraphMode.FULL or out.num_scheduled_tokens != {offer.request: ROUND}:
            raise RuntimeError(f"{KNOB}: {offer} on a step of {out.num_scheduled_tokens}, {desc}")
        handler = self.runner.pp_handler
        assert out.v41_slots is not None and handler is not None
        self.counted.offers += 1
        told = 0 if handler.kept is None else handler.kept.turns.number
        self._offered = _Offered(out, desc, out.v41_slots[offer.request], handler.back.turns.number, told)

    # -- the empty step ------------------------------------------------------------------------------------------------------------
    def ahead(self, out: SchedulerOutput) -> None:
        go = out.v41_shadow
        if go is None:
            return
        assert isinstance(go, Go)
        self._copy()
        stands = self.side.ahead(go, self._drafted)
        if stands is None:
            return
        offered, runner = self._offered, self.runner
        assert offered is not None and runner.v41_multi_seq is not None
        runner.v41_multi_seq.bind(offered.slot)
        self.state.ring_touched(stands.at + ROUND)
        if runner.is_last_pp_rank:
            if self._answer not in (Answer.HIT, Answer.MISS):
                raise RuntimeError(f"{KNOB}: {go}, and the round there ended as {self._answer}")
            hit = self._answer is Answer.HIT
            received = self.wire.shadow_take(offered.schedule, wanted=hit, place=runner._place(ROUND))
            if not hit:
                return
            self.commit.hold()
            self._ran = self._run(offered, stands, received)
        else:
            self.commit.put_by()
            self._ran = self._run(offered, stands, None)
            self.wire.shadow_send(offered.schedule, self._ran.output)
            self.state.late_commit = self.commit.commit
        self.side.stands = stands

    def _run(self, offered: _Offered, stands: Standing, received: Mapping[str, torch.Tensor] | None) -> _Ran:
        """The round at ``stands.at``: a step like the offered one, six positions further, on the copied tokens."""
        runner, state, desc = self.runner, self.state, offered.desc
        states, at = runner.req_states, stands.at
        index = states.req_id_to_index[stands.request]
        # The card's own count is there already (and right only if all six are kept). The host's is the last step's.
        before = int(states.num_computed_tokens_np[index])
        if before + ROUND != at:
            raise RuntimeError(f"{KNOB}: a round at {at} behind one at {before}")
        states.num_computed_tokens_np[index] = at
        try:
            inputs = prepared(runner, offered.schedule, desc)
        finally:
            states.num_computed_tokens_np[index] = before
        batch = replace(inputs.batch, copied=True)
        async_copy_to_gpu(stands.words, out=runner.input_buffers.input_ids[:ROUND])
        if received is not None:
            runner._hand_in(received, ROUND, None)
        hooks = runner._pp_stage_hooks
        if hooks is not None:
            hooks[0]([stands.request], [at])
        graphs, slots = runner.cudagraph_manager, runner.v41_multi_seq
        assert graphs is not None and slots is not None
        with state.prefill_skip_context(batch, states, desc.cg_mode, for_shadow=True), slots.round_context(batch):
            if runner._live_rows is not None:
                runner._live_rows.expect(True)
            output = graphs.run_fullgraph(graphs.select_attention_graph(desc, batch.seq_lens_cpu_upper_bound))
        if hooks is not None:
            hooks[1]([stands.request], [at], batch.prefill_len_np[:1].tolist())
        return _Ran(replace(inputs, batch=batch), desc, output)

    # -- its step ------------------------------------------------------------------------------------------------------------------
    def take(self, out: SchedulerOutput) -> _Ran:
        """This step's round ran ahead (``SchedulerOutput.v41_begun``): what is left to do for its forward."""
        runner, stood, ran = self.runner, self._stood, self._ran
        self._ran = None
        if self.state.late_commit is not None or stood is None or ran is None:
            raise RuntimeError(f"{KNOB}: the round ahead is not complete: {stood}")
        index = runner.req_states.req_id_to_index[stood.request]
        at = int(runner.req_states.num_computed_tokens_np[index])
        if out.num_scheduled_tokens != {stood.request: ROUND} or at != stood.at:
            raise RuntimeError(f"{KNOB}: {out.num_scheduled_tokens} at {at}, but {stood} ran ahead")
        if runner.is_last_pp_rank and any(blocks is not None for blocks in out.scheduled_cached_reqs.new_block_ids):
            ran = replace(ran, inputs=with_attention(runner, ran.inputs.batch, ran.desc))  # the drafter writes into them
        self.state._ring_forward(ran.inputs.batch, runner.req_states)
        self.launched(out, ran.desc, stood)
        self.counted.taken += 1
        self._say_ended()
        return ran

    # -- the last board, while its round's tokens are on their way -----------------------------------------------------------------
    def look(self) -> None:
        if self._offered is not None:
            self._copy()

    def answered(self, output: ModelRunnerOutput) -> None:
        if self._offered is None:
            return
        (tokens,) = output.sampled_token_ids
        copy = self._copy()
        self._answer = output.v41_shadow = judged(copy, len(tokens), int(tokens[-1]))
        if copy is not None:
            self.counted.ended(copy.alike, self._answer)
        if due(self.counted.offers):
            logger.info("%s: %s", KNOB, self.counted)

    def _copy(self) -> Copy | None:
        began = time.perf_counter()
        copy = self.side.copy(self._drafted)
        self.counted.looked += time.perf_counter() - began
        return copy

    def _drafted(self) -> Tokens:
        """The five guesses the drafter made for the offered round. They came with the result of the round before, whose words the
        last board's card writes into host memory, the turn last."""
        assert self._offered is not None and self.runner.pp_handler is not None
        return self._came(self.runner.pp_handler.back, self._offered.turn)[GUESSES].astype(np.int32)

    @staticmethod
    def _came(back: BackSend | BackTake, turn: int) -> np.ndarray:
        """A round's result in host memory, once it is there."""
        words, until = back.left(turn), time.monotonic() + WAIT_SECONDS
        while (there := int(words[TURN])) != turn:
            if there > turn:
                raise RuntimeError(f"{KNOB}: result {turn} is overwritten by {there}")
            if time.monotonic() > until:
                raise RuntimeError(f"{KNOB}: result {turn} did not come, its place holds {there}")
        return words
