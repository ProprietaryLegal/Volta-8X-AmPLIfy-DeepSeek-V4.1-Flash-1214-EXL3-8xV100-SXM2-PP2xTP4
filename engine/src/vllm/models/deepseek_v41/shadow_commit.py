# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_SHADOW: what a round that runs ahead does to a slot's committed state, and how that is taken back.

A forward leaves candidates in its slot: for each count of tokens that may be kept, the state it would leave (pp_commit.py).
The commit picks one when the count is known, and the next forward writes its own over them.

On the first stage a round runs ahead before the count of the round before it is known. It commits six, all that can be kept,
and before that ``put_by`` copies the candidates out of its way. When the count comes, ``commit`` picks from the copy. If six
were kept, that writes again what stands there already. If fewer were, the forward ahead is of no use. The last stage knows
the count before it starts one, and commits as always.

``drop``: the forward ahead is not used. The slot is left as after the commit, with nothing pending.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.model_executor.kernels.deepseek_v41_compression import commit_c2
from vllm.model_executor.layers.deepseek_v41_engram import commit_history

if TYPE_CHECKING:
    from .model import DeepseekV41Model
    from .pp_commit import StageCommit

BOUNDARIES = 7  # none to six of a round's tokens


@dataclass(frozen=True)
class _PutBy:
    """One state's candidates, and which positions they are of."""

    candidates: torch.Tensor
    metadata: torch.Tensor

    @classmethod
    def like(cls, candidates: torch.Tensor, metadata: torch.Tensor) -> _PutBy:
        return cls(torch.empty_like(candidates[:BOUNDARIES]), torch.empty_like(metadata))

    def take(self, candidates: torch.Tensor, metadata: torch.Tensor) -> None:
        self.candidates.copy_(candidates[:BOUNDARIES])
        self.metadata.copy_(metadata)


class ShadowCommit:
    """One a worker. It holds the tensors of the slot that was bound when the forward ahead began, whatever slot is bound when
    the count comes or the forward is dropped."""

    def __init__(self, model: DeepseekV41Model) -> None:
        self.model = model
        late = model.stage_commit is not None  # this stage commits a round after it has handed it on
        self._pairs = [_PutBy.like(s.candidates, s.metadata) for s in model._ratio2_states()] if late else []
        state = model.hash_state
        self._history = _PutBy.like(state.candidates, state.metadata) if late and state is not None else None
        self._late: list[Callable[[torch.Tensor], None]] = []
        self._pending: list[torch.Tensor] = []
        self._stage: StageCommit | None = None

    def hold(self) -> None:
        """Before a forward ahead."""
        states = [*model_states(self.model)]
        self._late, self._pending, self._stage = [], [s.metadata[2:] for s in states], self.model.stage_commit

    def put_by(self) -> None:
        """Also: the first stage, before it commits the six."""
        self.hold()
        if (kept := self._history) is not None:
            state = self.model.hash_state
            assert state is not None
            kept.take(state.candidates, state.metadata)
            self._late.append(lambda count, kept=kept, history=state.history: commit_history(kept.candidates, kept.metadata, history, count))
        for pair, kept in zip(self.model._ratio2_states(), self._pairs, strict=True):
            kept.take(pair.candidates, pair.metadata)
            self._late.append(
                lambda count, kept=kept, partial=pair.partial, position=pair.position: commit_c2(
                    partial, kept.candidates, kept.metadata, position, count
                )
            )

    def commit(self, accepted: torch.Tensor) -> None:
        """The count of the round before is on the card; the forward ahead is launched already."""
        count = accepted.to(torch.int64)
        for late in self._late:
            late(count)

    def drop(self) -> None:
        if self._pending:  # the last stage holds no committed state of its own, and _foreach_zero_ refuses an empty list
            torch._foreach_zero_(self._pending)
        if self._stage is not None:
            self._stage.reset()


def model_states(model: DeepseekV41Model):
    """The states of the bound slot that a forward leaves pending on this stage."""
    if model.hash_state is not None:
        yield model.hash_state
    yield from model._ratio2_states()
