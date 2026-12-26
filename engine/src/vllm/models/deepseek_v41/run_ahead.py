# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_PP_RUN_AHEAD: in a short prompt step a host does not wait for its card.

The index and the KV store asked the card for the step's last position, once a
source layer, and the host stood still until the card had caught up. The
scheduler chose that position, so the host has it. With no such stop a stage
launches its whole forward while the stage before it still computes, and its
hand-off leaves right behind the forward (v41_pp_handoff.LeanHandoff).

The host's number is checked against the card's: the card writes its last
position to host memory without anyone waiting, and a later step compares.
"""

from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from vllm.sequence import IntermediateTensors

SWITCH = "VLLM_V41_PP_RUN_AHEAD"
# Longer steps keep their stops: the stages overlap there anyway, and what a
# waiting launch holds would add to the largest step's memory.
MAX_ROWS = 2048
# A decode step has at most eight rows and runs as a graph.
MIN_ROWS = 9


def runs_ahead(rows: int) -> bool:
    return MIN_ROWS <= rows < MAX_ROWS


class HandedTensors(IntermediateTensors):
    """A hand-off whose header said whether its sender stopped after the last source."""

    def __init__(self, tensors: dict[str, torch.Tensor], sender_stopped: bool) -> None:
        super().__init__(tensors)
        self.sender_stopped = sender_stopped


@dataclass
class _Step:
    rows: int
    end: int
    witnessed: bool = False


@dataclass(frozen=True)
class _Witness:
    end: int
    seen: torch.Tensor
    written: torch.cuda.Event | None


_step: _Step | None = None
_witnesses: deque[_Witness] = deque()


def _compare_arrived() -> None:
    while _witnesses and (
        _witnesses[0].written is None or _witnesses[0].written.query()
    ):
        w = _witnesses.popleft()
        if int(w.seen[0]) + 1 != w.end:
            raise RuntimeError(
                f"{SWITCH}: the host took a prompt step to end at {w.end}, "
                f"its card at {int(w.seen[0]) + 1}"
            )


@contextmanager
def prompt_step(rows: int, end: int) -> Iterator[None]:
    """Around one request's eager forward: its rows, and the position after the last."""
    global _step
    if _step is not None:
        raise RuntimeError(f"{SWITCH}: a prompt step inside a prompt step")
    if not runs_ahead(rows) or end < rows:
        raise ValueError(f"{SWITCH}: {rows} rows ending at {end}")
    _compare_arrived()
    _step = _Step(rows, end)
    try:
        yield
    finally:
        _step = None


class Lane:
    """One of several chunks that take turns (VLLM_V41_READ_HALF). ``turn`` goes around each of its pieces;
    of any length, for the stages do not wait for one another there."""

    def __init__(self, rows: int, end: int) -> None:
        if not MIN_ROWS <= rows <= end:
            raise ValueError(f"{SWITCH}: {rows} rows ending at {end}")
        _compare_arrived()
        self._step = _Step(rows, end)

    @contextmanager
    def turn(self) -> Iterator[None]:
        global _step
        if _step is not None:
            raise RuntimeError(f"{SWITCH}: a prompt step inside a prompt step")
        _step = self._step
        try:
            yield
        finally:
            _step = None


def keep_last(rows: int) -> None:
    """VLLM_V41_LAST_ROWS: the step goes on with its last ``rows`` rows. It ends where it ended."""
    if _step is not None:
        if not 0 < rows <= _step.rows:
            raise ValueError(f"{SWITCH}: the last {rows} rows of a step of {_step.rows}")
        _step.rows = rows


def end_position(positions: torch.Tensor) -> int:
    """positions[-1] + 1; outside a prompt_step the host waits for it."""
    step = _step
    if step is None:
        return int(positions[-1].item()) + 1
    if positions.shape != (step.rows,):
        raise RuntimeError(
            f"{SWITCH}: {tuple(positions.shape)} positions, a step of {step.rows} rows"
        )
    if not step.witnessed:
        step.witnessed = True
        cuda = positions.is_cuda
        seen = torch.empty(1, dtype=positions.dtype, pin_memory=cuda)
        seen.copy_(positions[-1:], non_blocking=True)
        written = torch.cuda.current_stream().record_event() if cuda else None
        _witnesses.append(_Witness(step.end, seen, written))
    return step.end
