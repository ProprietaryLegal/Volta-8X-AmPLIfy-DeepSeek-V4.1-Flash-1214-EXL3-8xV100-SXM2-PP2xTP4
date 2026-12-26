# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RINGS_BESIDE: a prompt's window rings go to host memory beside the work, not in front of it.

At the end of a prompt every ring of the slot is copied to host memory (VLLM_V41_SNAPSHOT_HIT). One blocking copy a ring, right
behind the forward: on the last stage the head, the first token and the drafts waited for them (4.8 ms of a turn), on the first stage they shared the board's one way into host memory with the hand-off.

Here they travel on a stream of their own, which waits for the forward that wrote them. They start when the step has nothing left
that anyone waits for: behind the hand-off (``follow``), or on the last stage behind the drafts (``depart``). Two rules keep the
bytes those of a blocking copy, and both are kept here: nothing writes a slot's rings before its copies have ended (``settle``,
on the writer's stream, no host stops), and nobody reads the host's copy before then (``host``, which stops the host).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

SWITCH = "VLLM_V41_RINGS_BESIDE"


@dataclass(frozen=True)
class _Due:
    """To be copied, not launched yet."""

    rings: list[torch.Tensor]


@dataclass(frozen=True)
class _Flying:
    landed: torch.cuda.Event


class RingsBeside:
    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, slots: int) -> None:
        # Pinned: a copy into pageable memory stops the host until it has ended.
        self._hosts = [torch.empty(shape, dtype=dtype, pin_memory=True) for _ in range(slots)]
        self._stream = torch.cuda.Stream()
        self._state: list[_Due | _Flying | None] = [None] * slots

    def follow(self, stream: torch.cuda.Stream) -> None:
        """Copy on ``stream`` from now on: behind what it carries already, the hand-off of the same step."""
        if any(self._state):
            raise RuntimeError(f"{SWITCH}: a copy is under way on another stream")
        self._stream = stream

    def take(self, slot: int, rings: list[torch.Tensor]) -> torch.Tensor:
        """These rings, as the caller's stream leaves them, are the slot's next copy. Returns where they will lie."""
        self._state[slot] = _Due(rings)
        return self._hosts[slot]

    def depart(self) -> None:
        """Launch what is due."""
        for slot, state in enumerate(self._state):
            if isinstance(state, _Due):
                self._launch(slot, state)

    def _launch(self, slot: int, due: _Due) -> _Flying:
        self._stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._stream):
            for ring, host in zip(due.rings, self._hosts[slot], strict=True):
                host.copy_(ring, non_blocking=True)
        flying = _Flying(self._stream.record_event())
        self._state[slot] = flying
        return flying

    def _flying(self, slot: int) -> _Flying | None:
        state = self._state[slot]
        return self._launch(slot, state) if isinstance(state, _Due) else state

    def settle(self, slot: int) -> None:
        """What the caller launches next may write the slot's rings."""
        flying = self._flying(slot)
        if flying is None:
            return
        if flying.landed.query():
            self._state[slot] = None
        else:
            torch.cuda.current_stream().wait_event(flying.landed)

    def host(self, slot: int) -> torch.Tensor:
        """The slot's copy, once it lies there."""
        flying = self._flying(slot)
        if flying is not None:
            flying.landed.synchronize()
            self._state[slot] = None
        return self._hosts[slot]
