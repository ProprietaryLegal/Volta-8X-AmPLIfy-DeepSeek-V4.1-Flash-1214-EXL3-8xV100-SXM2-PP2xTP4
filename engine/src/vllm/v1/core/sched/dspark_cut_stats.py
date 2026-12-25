# SPDX-License-Identifier: Apache-2.0
"""Scheduler side of the DSpark confidence cut.

Imported only when ``VLLM_DSPARK_CUT_MODE`` is ``shadow`` or ``on``.

Shadow: per rule of ``SHADOW_RULES`` (fork and product rule at 0.2, 0.3, 0.4) a
6 x 6 count of verify rounds by (length L the cut would have chosen, drafts k
actually accepted with every draft verified), and the round count. From these
tables alone: rows the cut would have dropped = sum (block - L), drafts it
would have lost = sum max(k - L, 0), and with measured round times by length
the time a threshold t would gain.

On: the host wait for the cut (seconds and rounds) and the lengths it chose.

The worker sends, with each step's output, the shadow lengths of its previous
draft round (one round late, so reading them needs no wait), keyed by request;
a request's lengths wait here until the step that verifies those drafts.
The proposal made in the step where a request stops is reported with the next
step's output, after the scheduler freed the request (``forget``): the
scheduler hands ``receive`` the report ``without`` the requests it no longer
runs, so a finished request leaves nothing here in either order.
Nothing here holds text or token ids.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vllm.v1.worker.gpu.spec_decode.dspark.cut import SHADOW_RULES, CutMode


@dataclass
class CutReport:
    """What one step's output carries (``ModelRunnerOutput.dspark_cut``)."""

    # shadow: request id -> the six lengths of its last draft round (SHADOW_RULES order)
    lengths: dict[str, tuple[int, ...]] = field(default_factory=dict)
    # on: host wait for the cut since the previous report
    wait_s: float = 0.0
    wait_rounds: int = 0

    def without(self, gone: set[str]) -> CutReport:
        """This report less the lengths of requests the scheduler has freed."""
        lengths = {r: v for r, v in self.lengths.items() if r not in gone}
        return CutReport(lengths, self.wait_s, self.wait_rounds)


class CutStats:
    def __init__(self, mode: CutMode, block: int) -> None:
        if mode is CutMode.OFF:
            raise ValueError("no cut statistics with the cut off")
        self.mode = mode
        self.block = block
        self.tables = np.zeros((len(SHADOW_RULES), block + 1, block + 1), dtype=np.int64)
        self.rounds = 0
        self.unpaired = 0
        self.wait_s = 0.0
        self.wait_rounds = 0
        self.on_lengths = np.zeros(block + 1, dtype=np.int64)
        self._pending: dict[str, tuple[int, ...]] = {}

    def receive(self, report: CutReport) -> None:
        """Before the step's requests are accounted: the lengths of drafts that
        this or a later step verifies."""
        for req_id, lengths in report.lengths.items():
            if len(lengths) != len(SHADOW_RULES):
                raise ValueError(f"shadow report with {len(lengths)} lengths")
            self._pending[req_id] = lengths
        self.wait_s += report.wait_s
        self.wait_rounds += report.wait_rounds

    def observe(self, req_id: str, num_draft_tokens: int, num_accepted: int) -> None:
        """A verify of ``num_draft_tokens`` drafts of ``req_id`` accepted ``num_accepted``."""
        if self.mode is CutMode.ON:
            self.on_lengths[num_draft_tokens] += 1
            return
        lengths = self._pending.pop(req_id, None)
        if lengths is None:
            # A verify whose drafts came from no counted proposal: visible on
            # /metrics, so the tables' total cannot silently fall short.
            self.unpaired += 1
            return
        if not 0 <= num_accepted <= num_draft_tokens <= self.block:
            raise ValueError(f"{num_accepted} drafts accepted of {num_draft_tokens}")
        # Every verify with drafts is counted, so the tables' total equals the
        # server's draft rounds and their k equals its accepted-by-position
        # counts. A verify the scheduler trimmed below the block (the token
        # budget or the model length) checked only num_draft_tokens drafts:
        # the cut there is min(L, num_draft_tokens).
        for col, length in enumerate(lengths):
            self.tables[col, min(length, num_draft_tokens), num_accepted] += 1
        self.rounds += 1

    def forget(self, req_id: str) -> None:
        self._pending.pop(req_id, None)

    def snapshot(self) -> dict:
        return {
            "mode": self.mode.value,
            "rules": [f"{rule.value}@{t}" for rule, t in SHADOW_RULES],
            "tables": self.tables.tolist(),
            "rounds": self.rounds,
            "unpaired": self.unpaired,
            "wait_s": self.wait_s,
            "wait_rounds": self.wait_rounds,
            "on_lengths": self.on_lengths.tolist(),
        }
