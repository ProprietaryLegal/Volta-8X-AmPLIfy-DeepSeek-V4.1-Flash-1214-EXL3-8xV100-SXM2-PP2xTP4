# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_MULTI_ROWS: several requests' rows in one forward.

The install switch (env, read with os.getenv so envs.py, patched by other
kits, stays untouched):

  0 (default)  nothing here is active; every gate keeps the deployed limit.
  1            load-time buffers are sized for MAX_ROWS rows, and a decode
               step that carries several requests opens ``step(segments)``.

Inside ``step`` (and only there) the row gates widen to MAX_ROWS and the ops
whose bytes depend on how rows are grouped take the step's request
segmentation: each request's rows give the bytes that request gets alone.
Outside a step (one request, prefill chunks of any length) today's paths and
bytes are unchanged, also with the switch on.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

MAX_ROWS = 24  # four requests of target + 5 drafts
MAX_REQUESTS = 4
REQUEST_ROWS = 6  # a request's verify rows (target + 5 DSpark drafts)
DRAFT_ROWS = 5  # a request's DSpark draft block


def _flag() -> bool:
    value = os.getenv("VLLM_V41_MULTI_ROWS", "0") or "0"
    if value not in ("0", "1"):
        raise ValueError(f"VLLM_V41_MULTI_ROWS must be 0 or 1, got {value!r}")
    return value == "1"


ENABLED = _flag()


@dataclass(frozen=True)
class Segments:
    """Rows per request of one multi-request step, in row order.

    Invariants (checked once, here): 2..MAX_REQUESTS requests, each with
    1..REQUEST_ROWS rows, at most MAX_ROWS rows in all.
    """

    rows: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.rows, tuple) or not all(
            type(m) is int for m in self.rows
        ):
            raise TypeError(f"Segments.rows must be a tuple of int, got {self.rows!r}")
        if not 2 <= len(self.rows) <= MAX_REQUESTS:
            raise ValueError(
                f"a multi-request step has 2..{MAX_REQUESTS} requests, got {self.rows}"
            )
        if any(not 1 <= m <= REQUEST_ROWS for m in self.rows):
            raise ValueError(
                f"each request has 1..{REQUEST_ROWS} rows in a step, got {self.rows}"
            )
        if sum(self.rows) > MAX_ROWS:
            raise ValueError(f"at most {MAX_ROWS} rows in a step, got {self.rows}")

    @property
    def total(self) -> int:
        return sum(self.rows)

    def bounds(self) -> tuple[int, ...]:
        """Row offsets 0, m0, m0 + m1, ..., total (len = requests + 1)."""
        out = [0]
        for m in self.rows:
            out.append(out[-1] + m)
        return tuple(out)

    def drafts(self) -> Segments:
        """The step's stacked DSpark draft rows: one DRAFT_ROWS block each."""
        return Segments((DRAFT_ROWS,) * len(self.rows))


_STEP: Segments | None = None


@contextmanager
def step(segments: Segments) -> Iterator[Segments]:
    """Run a forward (eager or CUDA graph capture) for several requests."""
    global _STEP
    if not ENABLED:
        raise RuntimeError(
            "multi-request step without VLLM_V41_MULTI_ROWS=1 (load-time "
            "buffers are sized for one request)"
        )
    if not isinstance(segments, Segments):
        raise TypeError(f"step() takes Segments, got {type(segments).__name__}")
    if _STEP is not None:
        raise RuntimeError(f"nested multi-request step: {_STEP} inside, {segments}")
    _STEP = segments
    try:
        yield segments
    finally:
        _STEP = None


def current() -> Segments | None:
    """The open step's segmentation, or None (one request: deployed paths)."""
    return _STEP


def row_cap(deployed: int) -> int:
    """A row gate's limit: MAX_ROWS inside a step, else the deployed one."""
    return MAX_ROWS if _STEP is not None else deployed


def segments_of(m: int) -> Segments:
    """The open step's segmentation, which must cover exactly m rows.

    The target forward and the drafter forward are separate steps (the
    drafter's is ``segments.drafts()``), so m identifies no other grouping.
    """
    if _STEP is None:
        raise RuntimeError(f"{m} rows need a multi-request step (multi_rows.step)")
    if _STEP.total != m:
        raise ValueError(f"{m} rows in a step of {_STEP.rows} ({_STEP.total} rows)")
    return _STEP
