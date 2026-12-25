# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_GROUP_GRAPHS: FULL CUDA graphs of group steps.

With VLLM_V41_MULTI_ROWS=1 a decode step may carry 2..group_size requests
(group_step.py). The slots' graphs are one request's (sizes 1..6), so such a
step ran eager. With this switch the MRV2 adapter also captures, at start-up,
one FULL graph per group shape:

  key   = (slots in row order, rows per request)
  slots = an ordered tuple of 2..group_size distinct slots: the per-request
          parts bind each slot's private state (slots.py), whose addresses a
          graph bakes in row order
  rows  = 1..6, the same for every request (MRV2 verifies target + 5
          drafts; a group whose requests carry unequal rows runs eager)

One ModelCudaGraphManager per slot tuple (its own pool and output buffers,
as each slot's manager), with exactly the descriptors n x r tokens / n
requests / uniform r. A uniform group whose graph is missing is an error:
capture and scheduling disagree.

  0 (default)  group steps run eager (as without this switch)
  1            needs VLLM_V41_MULTI_ROWS=1; group graphs captured and
               replayed

Host logic here is pure (no device work) so it is CPU-testable.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from vllm.config.compilation import CUDAGraphMode
from vllm.models.deepseek_v41 import multi_rows
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    ModelCudaGraphManager,
)

if TYPE_CHECKING:
    import torch

    from vllm.config import VllmConfig
    from vllm.models.deepseek_v41.group_step import StepPlan

KNOB = "VLLM_V41_GROUP_GRAPHS"
GROUP_ROWS = tuple(range(1, multi_rows.REQUEST_ROWS + 1))

M = TypeVar("M")


def decision(value: str | None, *, multi_rows: bool) -> bool:
    """The switch's value: off unless exactly "1", which needs MULTI_ROWS."""
    if value in (None, "", "0"):
        return False
    if value != "1":
        raise ValueError(f"{KNOB} must be 0 or 1, got {value!r}")
    if not multi_rows:
        raise ValueError(f"{KNOB}=1 needs VLLM_V41_MULTI_ROWS=1 (group steps)")
    return True


def enabled() -> bool:
    return decision(os.getenv(KNOB), multi_rows=multi_rows.ENABLED)


@dataclass(frozen=True)
class GroupKey:
    """A captured group shape: distinct slots in row order, rows each."""

    slots: tuple[int, ...]
    rows: int

    def __post_init__(self) -> None:
        if not isinstance(self.slots, tuple) or not all(
            type(s) is int and s >= 0 for s in self.slots
        ):
            raise TypeError(f"GroupKey.slots: a tuple of slots, got {self.slots}")
        if not 2 <= len(self.slots) <= multi_rows.MAX_REQUESTS:
            raise ValueError(
                f"a group has 2..{multi_rows.MAX_REQUESTS} slots: {self.slots}"
            )
        if len(set(self.slots)) != len(self.slots):
            raise ValueError(f"a slot appears twice in a group: {self.slots}")
        if type(self.rows) is not int or self.rows not in GROUP_ROWS:
            raise ValueError(f"rows per request must be in {GROUP_ROWS}: {self.rows}")


def group_keys(capacity: int, group_size: int) -> tuple[GroupKey, ...]:
    """Every shape a step of 2..group_size of `capacity` slots can take."""
    return tuple(
        GroupKey(slots, rows)
        for n in range(2, group_size + 1)
        for slots in itertools.permutations(range(capacity), n)
        for rows in GROUP_ROWS
    )


def slot_tuples(capacity: int, group_size: int) -> tuple[tuple[int, ...], ...]:
    return tuple(
        slots
        for n in range(2, group_size + 1)
        for slots in itertools.permutations(range(capacity), n)
    )


def key_of(plan: StepPlan) -> GroupKey | None:
    """The step's graph key, or None when its requests carry unequal rows."""
    rows = plan.segments.rows
    if len(set(rows)) != 1:
        return None
    return GroupKey(plan.slots, rows[0])


def descriptor(key: GroupKey) -> BatchExecutionDescriptor:
    n = len(key.slots)
    return BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=n * key.rows,
        num_reqs=n,
        uniform_token_count=key.rows,
    )


def capture_descs(n: int) -> list[BatchExecutionDescriptor]:
    """One slot tuple's descriptors, largest first (the pool's first capture
    is its largest)."""
    return [
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=n * rows,
            num_reqs=n,
            uniform_token_count=rows,
        )
        for rows in sorted(GROUP_ROWS, reverse=True)
    ]


def select(
    plan: StepPlan, managers: Mapping[tuple[int, ...], M]
) -> tuple[M, BatchExecutionDescriptor] | None:
    """(manager, descriptor) replaying this step, None for unequal rows.
    KeyError when a uniform group's slot tuple was never captured."""
    key = key_of(plan)
    if key is None:
        return None
    return managers[key.slots], descriptor(key)


class GroupGraphManager(ModelCudaGraphManager):
    """FULL graphs of one ordered slot tuple's group steps (n requests x
    1..6 rows each). Built on a private B=n config (v41_multi_seq)."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        slots: tuple[int, ...],
    ) -> None:
        self.slots = slots
        super().__init__(
            vllm_config, device, cudagraph_mode, decode_query_len=GROUP_ROWS[-1]
        )
        # The base adds context-bucket variants (long attention, QSA short,
        # compressed index) by shape. The slots' graphs (decode_query_len 1,
        # B=1 mixed descriptors) never take them, so a group's requests must
        # not either: exactly the plain descriptors, replayed by select().
        self._init_candidates()
        self._long_attention_graphs = {}
        self._qsa_short_graphs = {}
        self._compressed_context_graphs = {}
        self._compressed_bucket_descs = set()

    def _init_candidates(self) -> None:
        # Exactly this tuple's shapes; dispatch() is never used (select()).
        self._candidates = []
        self._capture_descs = (
            {CUDAGraphMode.FULL: capture_descs(len(self.slots))}
            if self.cudagraph_mode
            else {}
        )

    def capture_group(
        self, model: Any, model_state: Any, model_module: Any, **kwargs: Any
    ) -> None:
        """Capture every descriptor with the group step open around the
        model call: the plan (this tuple, rows = tokens / n) on the model
        and the model state, and multi_rows.step."""
        from vllm.models.deepseek_v41.group_step import StepPlan

        n = len(self.slots)

        def forward(**inputs: Any) -> Any:
            positions = inputs["positions"]
            rows = positions.shape[0] // n
            if rows * n != positions.shape[0]:
                raise RuntimeError(
                    f"group graph capture: {positions.shape[0]} rows for {n}"
                )
            plan = StepPlan(multi_rows.Segments((rows,) * n), self.slots)
            model_module.v41_plan = plan
            model_state.group_plan = plan
            try:
                with multi_rows.step(plan.segments):
                    return model(**inputs)
            finally:
                model_module.v41_plan = None
                model_state.group_plan = None

        self.capture(
            forward,
            model_state,
            progress_bar_desc=f"Capturing V4.1 group graphs {self.slots}",
            **kwargs,
        )
