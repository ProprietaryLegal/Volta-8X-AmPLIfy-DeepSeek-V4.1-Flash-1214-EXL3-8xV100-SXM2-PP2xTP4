# SPDX-License-Identifier: Apache-2.0
"""Worker side of the DSpark confidence cut.

Imported only when ``VLLM_DSPARK_CUT_MODE`` is ``shadow`` or ``on``; the
speculator owns one ``CutState`` and calls it at four points: ``write_round``
in the DeepSeek-V4.1 drafter's real round after its drafts are selected
(``dspark/v41.py``; ``write`` inside the MRV2 DSpark draft graph for other
DSpark models), ``before_propose`` / ``after_propose`` around each proposal,
``next_num_draft_tokens`` when the runner asks how many drafts to schedule, and
``take_report`` for the step's output.

``before_propose`` decides the proposal's ``CutPhase`` once and returns it; the
speculator carries that value through the proposal (``write_round`` and
``after_propose`` take it). It is always ``ACTIVE`` unless the shadow boot sets
``VLLM_DSPARK_CUT_PAUSE_FILE``: then a proposal that
starts while that file exists is ``PAUSED`` and runs none of the cut's card
work (no stream wait, fill, confidence head, lengths, copy or event); its path
counts do not move and it reports no lengths. Each change of state prints
``VLLM_DSPARK_PAUSE state=<paused|active> proposals=P drafted_rounds=R
greedy_graph=a coupled_shard=b coupled_fused=c step_loop=d`` (the counts before
that proposal).

The V4.1 round runs eagerly (its runner-level draft graph is off; the model's
own graphs draw the drafts), so the cut's arithmetic runs eagerly after them:
one pass for all requests of the round, about twenty small kernels, no host
read. ``write_round`` also counts which draft path produced each request's
drafts (``DraftPath``), printed with the proposals every ``LOG_EVERY``:
``VLLM_DSPARK_DRAFT proposals=P drafted_rounds=R greedy_graph=a
coupled_shard=b coupled_fused=c step_loop=d`` (a..d count requests).

Buffers are allocated before any round, at fixed addresses:

- shadow: ``shadow_len`` int32 [max_reqs, 6] (the length each rule of
  ``SHADOW_RULES`` would choose). After each proposal it is copied to one of two
  pinned host slots on a side stream; the next proposal's report reads the
  previous slot, whose draft finished before this step's target ran, so the
  read waits for nothing the step was not already waiting for.
- on: ``verify_len`` int32 [max_reqs] (the cut), copied to pinned memory after
  the proposal and read in ``next_num_draft_tokens``: the one host wait of the
  design, timed here (``wait_s``, ``wait_rounds``) and reported to /metrics.
- both: with ``VLLM_DSPARK_CUT_CHECK=1`` (a test build) the logits are kept
  too, and every on round the old runner's arithmetic runs on them on the host.
"""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.core.sched.dspark_cut_stats import CutReport
from vllm.v1.worker.gpu.spec_decode.dspark.cut import (
    PAUSE_ENV,
    SHADOW_RULES,
    CutConfig,
    CutMode,
    CutPhase,
    PauseSwitch,
    ShadowGrid,
    parse_cut,
    parse_mode,
    parse_pause,
    shadow_lengths,
    verification_lengths,
)
from vllm.v1.worker.gpu.spec_decode.dspark.v41 import DraftPath, V41DSparkSpeculator

logger = init_logger(__name__)

LOG_EVERY = 1000


class CutState:
    def __init__(
        self,
        cut: CutConfig,
        max_num_reqs: int,
        device: torch.device,
        pause: PauseSwitch | None = None,
    ) -> None:
        if pause is not None and cut.mode is not CutMode.SHADOW:
            raise ValueError("the pause switch is for shadow only")
        self.cut = cut
        self.pause = pause
        self.last_phase: CutPhase | None = None  # with the switch: the previous proposal's
        self.block = cut.block
        self.max_num_reqs = max_num_reqs
        self.device = device
        cuda = device.type == "cuda"
        self.temperatures = torch.tensor(
            cut.temperatures, dtype=torch.float32, device=device
        ).view(1, -1)
        self.grid = ShadowGrid.build(self.block, device)
        self.stream = torch.cuda.Stream(device) if cuda else None
        self.num_reqs = 0
        if cut.mode is CutMode.SHADOW:
            self.shadow_len = torch.full(
                (max_num_reqs, len(SHADOW_RULES)), -1, dtype=torch.int32, device=device
            )
            self.slots = [
                torch.full(
                    (max_num_reqs, len(SHADOW_RULES)), -1, dtype=torch.int32, pin_memory=cuda
                )
                for _ in range(2)
            ]
            self.slot_events = [torch.cuda.Event() if cuda else None for _ in range(2)]
            self.slot_req_ids: list[list[str] | None] = [None, None]
            self.slot = 0  # the slot the latest proposal was copied to
            self.proposals = 0
        else:
            self.verify_len = torch.full(
                (max_num_reqs,), self.block, dtype=torch.int32, device=device
            )
            self.verify_len_cpu = torch.zeros(max_num_reqs, dtype=torch.int32, pin_memory=cuda)
            self.verify_event = torch.cuda.Event() if cuda else None
            self.wait_s = 0.0
            self.wait_rounds = 0
            self.rounds = 0
            self.hist = np.zeros(self.block + 1, dtype=np.int64)
        self.check = os.getenv("VLLM_DSPARK_CUT_CHECK", "0") == "1"
        self.mismatches = 0
        if self.check:
            self.logits = torch.zeros(max_num_reqs, self.block, dtype=torch.float32, device=device)
            self.logits_cpu = torch.zeros(
                max_num_reqs, self.block, dtype=torch.float32, pin_memory=cuda
            )
        # Real proposals, the rounds that drafted
        # (a cut was written), and per request the draft path that drafted.
        self.draft_rounds = 0
        self.drafted_rounds = 0
        self.path_counts = dict.fromkeys(DraftPath, 0)
        self.wrote = False  # this proposal wrote a cut

    @classmethod
    def create(cls, speculator, vllm_config, mode: str, device: torch.device) -> CutState:
        from vllm.models.deepseek_v41 import multi_rows

        spec = speculator.speculative_config
        cut = parse_cut(
            mode=parse_mode(mode),
            block=speculator.draft_block,
            threshold=spec.dspark_confidence_threshold,
            temperatures=spec.dspark_confidence_temperatures,
            cap=spec.dspark_max_verification_tokens,
            async_scheduling=bool(vllm_config.scheduler_config.async_scheduling),
            multi_rows=multi_rows.ENABLED,
            max_num_seqs=vllm_config.scheduler_config.max_num_seqs,
            separate_decode_graphs=(
                vllm_config.compilation_config.cudagraph_mode.separate_routine()
            ),
        )
        assert cut is not None
        pause = parse_pause(os.environ.get(PAUSE_ENV), cut.mode)
        if pause is not None and not isinstance(speculator, V41DSparkSpeculator):
            raise ValueError(
                f"{PAUSE_ENV} needs the DeepSeek-V4.1 drafter, whose cut runs in "
                "its eager round; other DSpark drafters write the cut inside a "
                "captured graph, which cannot skip it per proposal."
            )
        if speculator.num_speculative_steps != cut.block:
            raise ValueError(
                f"DSpark cut: proposal width {speculator.num_speculative_steps} "
                f"!= block {cut.block}"
            )
        logger.info(
            "DSpark confidence cut: mode %s, threshold %.3f, cap %d, temperatures %s",
            cut.mode.value,
            cut.threshold,
            cut.cap,
            list(cut.temperatures),
        )
        if pause is not None:
            logger.info("DSpark confidence cut: pause switch %s=%s", PAUSE_ENV, pause.path)
        return cls(cut, speculator.max_num_reqs, device, pause)

    # --- in the drafter's round ------------------------------------------------
    def write_round(
        self,
        phase: CutPhase,
        model,
        num_reqs: int,
        sample_hidden: torch.Tensor,
        anchor: torch.Tensor,
        drafts: torch.Tensor,
        paths: tuple[DraftPath, ...],
    ) -> None:
        """The cut of a V4.1 real round, after its drafts are selected. sample_hidden [num_reqs * block, H] (the rows the drafts
        were drawn from), anchor [num_reqs] (the token before draft 1), drafts
        [num_reqs, block] (as the round wrote them, any path), paths: the path
        of each request. The token before draft i is the anchor for i = 0 and
        draft i - 1 after it, embedded by the drafter's own lookup, which is
        what the old proposer feeds the head (``v1/spec_decode/dspark.py``
        247-281). ``phase``: the proposal's state, which must be active."""
        if not phase.runs:
            raise RuntimeError("DSpark cut: a paused proposal runs none of the cut")
        if len(paths) != num_reqs or drafts.shape != (num_reqs, self.block):
            raise ValueError(
                f"DSpark cut round: {len(paths)} paths, drafts {tuple(drafts.shape)} "
                f"for {num_reqs} requests of block {self.block}"
            )
        if self.stream is not None and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "DSpark cut: write_round runs in the drafter's eager round; under a "
                "graph capture its path counts would be counted once, not per round"
            )
        for path in paths:
            self.path_counts[path] += 1
        self.drafted_rounds += 1
        before = torch.cat(
            (anchor.view(num_reqs, 1).to(drafts.dtype), drafts[:, : self.block - 1]), dim=1
        )
        self.write(model, num_reqs, sample_hidden, model.markov_embed(before))

    def write(
        self, model, num_reqs: int, sample_hidden: torch.Tensor, markov_embeds: torch.Tensor
    ) -> None:
        """Confidence of draft i: the head on the drafter's sample row i and the
        Markov embedding of the token before it (markov_embeds [num_reqs, block,
        256]), as the old proposer computes it (``v1/spec_decode/dspark.py``
        274-281); then the lengths."""
        self.wrote = True
        cut = self.cut
        if not cut.uses_confidence:
            self.verify_len[:num_reqs].fill_(cut.cap)
            return
        logits = model.confidence_logits(
            sample_hidden.view(num_reqs, self.block, -1), markov_embeds
        )
        if self.check:
            self.logits[:num_reqs].copy_(logits)
        if cut.mode is CutMode.SHADOW:
            shadow_lengths(logits, self.temperatures, self.grid, self.shadow_len[:num_reqs])
        else:
            verification_lengths(
                logits, self.temperatures, cut.threshold, cut.cap, self.verify_len[:num_reqs]
            )

    # --- around a proposal --------------------------------------------------------
    def before_propose(self, num_reqs: int) -> CutPhase:
        """The proposal's state, decided here once (the one existence check of
        the switch's file), then the proposal's start on the card if active."""
        self.wrote = False
        self.num_reqs = num_reqs
        if self.pause is None:
            phase = CutPhase.ACTIVE
        else:
            phase = self.pause.phase()
            if phase is not self.last_phase:
                logger.info("VLLM_DSPARK_PAUSE state=%s %s", phase.value, self._counts())
                self.last_phase = phase
        if not phase.runs:
            return phase
        # A proposal that does not draft (context-only prefill, n-gram assist)
        # leaves no cut: shadow -1 (not counted), on the full block.
        if self.stream is not None:
            # The previous proposal copied shadow_len / verify_len to the host on
            # the side stream (_copy). This round's fill and cut overwrite those
            # buffers on the current stream, so the current stream waits on the
            # side stream first: the copy is ordered before the overwrite by
            # construction, not by the target forward that happens to run in
            # between. A device-side wait only; the host does not wait.
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
        if self.cut.mode is CutMode.SHADOW:
            self.shadow_len[:num_reqs].fill_(-1)
        else:
            self.verify_len[:num_reqs].fill_(self.block)
        return phase

    def after_propose(self, phase: CutPhase, req_ids: list[str]) -> None:
        n = self.num_reqs
        self.draft_rounds += 1
        if not phase.runs:
            # Host bookkeeping only. The slot turns as after an active
            # proposal, so this step's report reads the slot before it: the
            # last active proposal's lengths, under its own request ids, once.
            # This proposal's slot holds no request ids, so the next report
            # reads nothing (it never shows that slot's older lengths under
            # anyone's id).
            self.slot ^= 1
            self.slot_req_ids[self.slot] = None
        elif self.cut.mode is CutMode.SHADOW:
            self.slot ^= 1
            self._copy(self.slots[self.slot][:n], self.shadow_len[:n],
                       self.slot_events[self.slot])
            self.slot_req_ids[self.slot] = list(req_ids)
            self.proposals += 1
        else:
            self._copy(self.verify_len_cpu[:n], self.verify_len[:n], self.verify_event)
        if self.draft_rounds % LOG_EVERY == 0:
            logger.info("%s", self.draft_line())

    def draft_line(self) -> str:
        """Proposals, rounds that drafted, and requests
        by the draft path that produced their drafts."""
        return f"VLLM_DSPARK_DRAFT {self._counts()}"

    def _counts(self) -> str:
        counts = " ".join(f"{p.value}={self.path_counts[p]}" for p in DraftPath)
        return f"proposals={self.draft_rounds} drafted_rounds={self.drafted_rounds} {counts}"

    def _copy(self, dst: torch.Tensor, src: torch.Tensor, event) -> None:
        if self.stream is None:
            dst.copy_(src)
            if self.check:
                self.logits_cpu[: self.num_reqs].copy_(self.logits[: self.num_reqs])
            return
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            dst.copy_(src, non_blocking=True)
            if self.check:
                self.logits_cpu[: self.num_reqs].copy_(
                    self.logits[: self.num_reqs], non_blocking=True
                )
            event.record()

    # --- host side ----------------------------------------------------------------
    def next_num_draft_tokens(self, width: int):
        if self.cut.mode is CutMode.SHADOW:
            return width  # every draft is scheduled and verified
        t0 = time.perf_counter()
        if self.verify_event is not None:
            self.verify_event.synchronize()
        self.wait_s += time.perf_counter() - t0
        self.wait_rounds += 1
        lengths = self.verify_len_cpu.numpy()[: self.num_reqs].copy()
        if self.check and self.cut.uses_confidence and self.wrote:
            self.mismatches += int((self.reference_lengths(self.num_reqs) != lengths).sum())
        self.rounds += 1
        self.hist += np.bincount(lengths, minlength=self.block + 1)
        if self.rounds % LOG_EVERY == 0:
            logger.info(
                "VLLM_DSPARK_CUT rounds=%d lengths=%s wait_ms_per_round=%.3f check=%s mismatches=%d",
                self.rounds,
                ",".join(str(int(n)) for n in self.hist),
                1000.0 * self.wait_s / max(self.wait_rounds, 1),
                "on" if self.check else "off",
                self.mismatches,
            )
        return lengths

    def reference_lengths(self, num_reqs: int) -> np.ndarray:
        """The old runner's arithmetic on this round's logits, on the host."""
        from vllm.v1.spec_decode.dspark import DSparkProposer

        ns = SimpleNamespace(
            _confidence_temperatures=torch.tensor(self.cut.temperatures).view(1, -1),
            _confidence_threshold=self.cut.threshold,
            _max_verification_tokens=self.cut.cap,
        )
        return DSparkProposer._select_verification_lengths(
            ns, self.logits_cpu[:num_reqs]
        ).numpy()

    def take_report(self) -> CutReport:
        """Shadow: the lengths of the proposal before the latest one (its draft
        finished before this step's target ran). On: the wait since the last
        report."""
        if self.cut.mode is CutMode.ON:
            report = CutReport(wait_s=self.wait_s, wait_rounds=self.wait_rounds)
            self.wait_s, self.wait_rounds = 0.0, 0
            return report
        prev = self.slot ^ 1
        req_ids = self.slot_req_ids[prev]
        if req_ids is None:
            return CutReport()
        event = self.slot_events[prev]
        if event is not None:
            event.synchronize()
        rows = self.slots[prev][: len(req_ids)].numpy()
        self.slot_req_ids[prev] = None  # each slot is reported once
        return CutReport(
            lengths={
                req_id: tuple(int(x) for x in row)
                for req_id, row in zip(req_ids, rows, strict=True)
                if row[0] >= 0
            }
        )
