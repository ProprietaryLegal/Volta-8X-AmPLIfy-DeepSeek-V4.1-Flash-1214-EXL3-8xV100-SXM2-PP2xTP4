# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ROUND_CLOCK=<folder>: when each part of a decode round happens, in every process and on the cards, without a profiler.

A profiler makes every launch of the host slower, so a trace cannot say whether the first board waits for the last board's drafter or for the
host. This writes one line a mark, ``process,mark,nanoseconds``, all on the host's monotonic clock, which its processes share. A card's marks
are events of its stream; their times are read once in EVERY rounds against an event whose end the host saw. The line ``wrote`` stands where a
process stopped to write: leave those rounds out. For measuring, not for serving.
"""

from __future__ import annotations

import time
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Final

import torch

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)
SWITCH: Final = "VLLM_V41_ROUND_CLOCK"
EVERY: Final = 256  # rounds between two writes


class Host(StrEnum):
    """Moments of a process."""

    ANSWER = "answer"  # the engine has a round's answer
    TOKENS = "tokens"  # the engine has submitted a step with tokens
    ENTER = "enter"  # a worker begins a round's step
    LAUNCH = "launch"  # it is about to launch the round's graph
    LAUNCHED = "launched"
    READ = "read"  # the last board's first worker has read the round's answer
    WROTE = "wrote"


class Card(StrEnum):
    """Moments of a card's stream."""

    PREPARED = "prepared"  # the next round's inputs are ready, its tokens among them
    GRAPH = "graph"  # the stream has come to the round's graph
    CHOSEN = "chosen"  # the round's tokens are chosen
    SENT = "sent"  # the drafts have left for the first board


class RoundClock:
    def __init__(self, file: Path, who: str) -> None:
        self.file, self.who = file, who
        self._host: list[tuple[Host, int]] = []
        self._card: list[tuple[Card, torch.cuda.Event]] = []
        self._rounds = 0
        file.touch(exist_ok=False)
        logger.info("%s active: %s writes %s", SWITCH, who, file)

    def host(self, mark: Host) -> None:
        self._host.append((mark, time.monotonic_ns()))

    def card(self, mark: Card) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self._card.append((mark, event))

    def round(self) -> None:
        """Once a round, at a moment that is a mark of no other."""
        self._rounds += 1
        if self._rounds % EVERY == 0:
            self._write()

    def _write(self) -> None:
        times = [(str(mark), when) for mark, when in self._host]
        if self._card:
            zero = torch.cuda.Event(enable_timing=True)
            zero.record()
            zero.synchronize()
            now = time.monotonic_ns()
            times += [(str(mark), now - round(event.elapsed_time(zero) * 1e6)) for mark, event in self._card]
        times.append((str(Host.WROTE), time.monotonic_ns()))
        with self.file.open("a") as out:
            out.writelines(f"{self.who},{mark},{when}\n" for mark, when in times)
        self._host.clear()
        self._card.clear()


@cache
def round_clock(who: str) -> RoundClock | None:
    """This process's clock; ``who`` is one word for the engine, stage and rank for a worker."""
    folder = envs.VLLM_V41_ROUND_CLOCK
    if not folder:
        return None
    if not Path(folder).is_absolute() or not Path(folder).is_dir():
        raise ValueError(f"{SWITCH}: {folder} is not the full path of a folder")
    return RoundClock(Path(folder) / f"round-clock-{who}.csv", who)
