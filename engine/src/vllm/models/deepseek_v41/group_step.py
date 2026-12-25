# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_MULTI_ROWS: one forward over several requests.

A multi-request decode step (``multi_rows.step``) stacks 2..4 decoding
requests' rows. Ops that treat rows independently (or that take the step's
segmentation: dense, router, experts, drafter) run on the stacked rows. The
per-sequence parts run once per request, on that request's rows, with its
slot bound (slots.py), as in a one-request step:

- attention (window ring, compressor, indexer, packed KV store, sparse
  attend), with the request's slice of the step's attention metadata and its
  own ``_SharedAttention`` values (window metadata, valid mask, top-k);
- Engram (hash history per slot; one prefetch of every request's hashes, then
  each request's rows of the lookup);
- the pending commit buffers;
- the fused HC transition (its kernel holds at most 8 rows).

This module holds the host-side pieces (no kernels): the per-request view of
the step's attention metadata and the request records.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

from . import multi_rows
from .cache import V41CacheMetadata


@dataclass(frozen=True)
class StepPlan:
    """A multi-request step as the runner sends it to the model: the rows of
    each request in row order and each request's slot."""

    segments: multi_rows.Segments
    slots: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.segments, multi_rows.Segments):
            raise TypeError(f"StepPlan.segments: {type(self.segments).__name__}")
        if not isinstance(self.slots, tuple) or not all(
            type(s) is int and s >= 0 for s in self.slots
        ):
            raise TypeError(f"StepPlan.slots must be a tuple of slots, got {self.slots}")
        if len(self.slots) != len(self.segments.rows):
            raise ValueError(f"{len(self.slots)} slots for {self.segments.rows}")
        if len(set(self.slots)) != len(self.slots):
            raise ValueError(f"a slot appears twice in one step: {self.slots}")


@dataclass
class Request:
    """One request of the step, while the forward runs."""

    index: int
    slot: int
    begin: int
    end: int
    metadata: dict[str, Any]  # attention metadata by layer prefix (its slice)
    topk: Any = field(default=None)  # its _SharedAttention.topk between layers

    @property
    def rows(self) -> slice:
        return slice(self.begin, self.end)


def request_metadata(batch: dict[str, Any], index: int, begin: int, end: int) -> dict:
    """Request ``index``'s view of the step's attention metadata.

    Every V4.1 cache group is V41CacheMetadata: per-request block-table row,
    per-token slot mapping (rows begin..end) and the prefill flag (a group
    step has no prefilling request; the builder enforces it, so the flag is
    the shared one). Any other metadata type is refused.
    """
    out = {}
    for prefix, meta in batch.items():
        if type(meta) is not V41CacheMetadata:
            raise TypeError(
                f"multi-request step: attention metadata {prefix} is "
                f"{type(meta).__name__}, only V41CacheMetadata has a per-request view"
            )
        if not 0 <= index < meta.block_table.shape[0]:
            raise ValueError(
                f"{prefix}: request {index} of {meta.block_table.shape[0]} block-table rows"
            )
        if end > meta.slot_mapping.shape[0]:
            raise ValueError(f"{prefix}: rows {begin}:{end} past the slot mapping")
        out[prefix] = dataclasses.replace(
            meta,
            block_table=meta.block_table[index : index + 1],
            slot_mapping=meta.slot_mapping[begin:end],
        )
    return out


def requests(plan: StepPlan, batch: dict[str, Any]) -> list[Request]:
    bounds = plan.segments.bounds()
    return [
        Request(
            i,
            slot,
            bounds[i],
            bounds[i + 1],
            request_metadata(batch, i, bounds[i], bounds[i + 1]),
        )
        for i, slot in enumerate(plan.slots)
    ]
