# SPDX-License-Identifier: Apache-2.0
"""Two dependencies of the six-row indexer on the attention projections."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Preparation:
    """A single in-flight pair of projections, consumed on the caller stream.

    The compressor can start immediately. The indexer needs the normalized
    low-rank query. Only attention and the window cache need the second
    projection. None of the collectives move off the caller stream.
    """

    normalized: Tensor
    query: Tensor
    window: Tensor
    caller: torch.cuda.Stream
    producer: torch.cuda.Stream
    normalized_ready: torch.cuda.Event
    # VLLM_V41_ASK6: the index search's queries and weights, made here as well.
    asked: tuple[Tensor, Tensor] | None = None

    def wait_for_index(self) -> None:
        self.caller.wait_event(self.normalized_ready)

    def wait_for_attention(self) -> None:
        self.caller.wait_stream(self.producer)


def launch(
    producer: torch.cuda.Stream,
    project: Callable[[], tuple[Tensor, Tensor]],
    prepare: Callable[[Tensor, Tensor], tuple[Tensor, Tensor]],
    ask: Callable[[Tensor], tuple[Tensor, Tensor]] | None = None,
) -> Preparation:
    """The caller retains inputs until the final join in the same forward."""
    caller = torch.cuda.current_stream()
    producer.wait_stream(caller)
    with torch.cuda.stream(producer):
        qr, kv = project()
        asked = None if ask is None else ask(qr)
        ready = producer.record_event()
        query, window = prepare(qr, kv)
    # These allocations belong to the producer. Their last readers run on
    # the caller, even when the graph reuses a private allocator pool.
    for output in (qr, query, window, *(asked or ())):
        output.record_stream(caller)
    return Preparation(qr, query, window, caller, producer, ready, asked)
