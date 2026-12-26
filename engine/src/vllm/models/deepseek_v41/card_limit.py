# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_CARD_LIMIT_MIB: a ceiling on what one worker's card may hold.

Nothing in the engine caps the caching allocator: after warm-up the long-lived
memory is fixed, but the eager prompt-read path allocates by chunk size and
the allocator keeps what it once reserved unless a segment is wholly free
(model.py releases the cache at every forward of 2,048 rows or more; a segment
pinned by one live block stays). On the twelve-card all-NVFP4 build the middle
stage's cards crept from 31,778 to 31,836 MiB of 32,510 in half an hour.

At the end of warm-up (graphs captured) every worker measures its card:

    used     = total - free          (the driver's figures for the card)
    outside  = used - reserved       (context, NCCL, native work areas, graphs'
                                      driver-side memory: not the allocator's)

and logs them. Unset or empty: that line only (the measurement).

Set to N (MiB): the card's used memory may reach N. The allocator's own limit
is N - outside, given to torch.cuda.set_per_process_memory_fraction. At that
limit the allocator first returns its cached blocks and retries; an allocation
that still does not fit raises torch.OutOfMemoryError in that worker: the step
fails and the engine stops with the error in its log. It is never silent, and
it happens at a chosen figure below the card instead of wherever a native
allocation outside the allocator would have failed. A worker whose reserved
memory already exceeds its limit at the end of warm-up refuses to start.

Two workers on one card (contract.Seat.shared): the driver's figure holds both.
Every worker waits until all have ended their warm-up, and the MiB left under
the limit are divided by the seats' shares, so that both together stay under it.

How near a server comes to its limit is said while it still runs (``Watch``): once
what the warm-up left in free pieces, then a line after a prompt whenever the
allocator had to hold 8 MiB more than ever before, or gave its free blocks back
because the limit was reached. Without a limit nothing is said. The chats' own
pages (kv_pages.py) lie outside the allocator and were all mapped when the limit
was worked out: what is left here is left with every chat full.

Pure functions here; ``apply`` and ``Watch`` are the places that touch the device.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

KNOB = "VLLM_V41_CARD_LIMIT_MIB"
MIB = 1 << 20
RISE = 8  # MiB: less than this is not worth a line


@dataclass(frozen=True)
class CardMemory:
    """One card at the end of warm-up, in MiB (rounded down)."""

    total: int
    used: int
    reserved: int

    @property
    def outside(self) -> int:
        return self.used - self.reserved


@dataclass(frozen=True)
class Measured:
    card: CardMemory


@dataclass(frozen=True)
class Limited:
    card: CardMemory
    limit: int  # the card's used memory may reach this
    allocator_limit: int  # reserved + this worker's share of (limit - used)

    @property
    def fraction(self) -> float:
        return self.allocator_limit * MIB / (self.card.total * MIB)

    @property
    def headroom(self) -> int:
        return self.allocator_limit - self.card.reserved


def parse(text: str) -> int | None:
    """The knob's value: None (unset or empty) or a whole number of MiB."""
    if text == "":
        return None
    if not text.isdigit() or int(text) < 1:
        raise ValueError(f"{KNOB}={text!r}: expected a whole number of MiB, or unset")
    return int(text)


def card_memory(total_bytes: int, free_bytes: int, reserved_bytes: int) -> CardMemory:
    card = CardMemory(
        total=total_bytes // MIB,
        used=(total_bytes - free_bytes) // MIB,
        reserved=reserved_bytes // MIB,
    )
    if not 0 <= card.reserved <= card.used <= card.total:
        raise RuntimeError(
            f"{KNOB}: the card's figures do not add up (total {card.total}, used "
            f"{card.used}, allocator reserved {card.reserved} MiB)"
        )
    return card


def plan(
    card: CardMemory, limit: int | None, share: Fraction = Fraction(1)
) -> Measured | Limited:
    if limit is None:
        return Measured(card)
    if limit > card.total:
        raise ValueError(
            f"{KNOB}={limit}: above the card's {card.total} MiB; unset it for no limit"
        )
    allocator_limit = card.reserved + int((limit - card.used) * share)
    if allocator_limit <= card.reserved:
        raise RuntimeError(
            f"{KNOB}={limit}: at the end of warm-up the card already holds "
            f"{card.used} MiB ({card.reserved} in the allocator, {card.outside} "
            f"outside it); the allocator's limit would be {allocator_limit} MiB. "
            "This worker does not start."
        )
    return Limited(card, limit, allocator_limit)


def line(rank: str, result: Measured | Limited) -> str:
    card = result.card
    base = (
        f"V4.1 card memory after warm-up ({rank}): used {card.used} of {card.total} "
        f"MiB, allocator reserved {card.reserved}, outside the allocator {card.outside}"
    )
    if isinstance(result, Measured):
        return base + f"; no limit ({KNOB} unset)"
    return base + (
        f"; {KNOB}={result.limit}: allocator limit {result.allocator_limit} MiB "
        f"(headroom {result.headroom}); beyond it an allocation fails with "
        "torch.OutOfMemoryError"
    )


@dataclass(frozen=True)
class FreePieces:
    """What the allocator holds and nothing uses, in bytes."""

    sizes: tuple[int, ...]  # a prompt may take these
    graphs: int  # inside the graphs' own pools, where no prompt can

    def __str__(self) -> str:
        return (
            f"{sum(self.sizes) // MIB} MiB lie in {len(self.sizes)} free pieces, the "
            f"largest {max(self.sizes, default=0) / MIB:.1f} MiB; {self.graphs // MIB} "
            "MiB more are free in the graphs' own pools"
        )


def free_pieces(segments: Iterable[Mapping[str, Any]]) -> FreePieces:
    """From torch.cuda.memory_snapshot()."""
    sizes: list[int] = []
    graphs = 0
    for segment in segments:
        free = [b["size"] for b in segment["blocks"] if b["state"] == "inactive"]
        if tuple(segment["segment_pool_id"]) == (0, 0):
            sizes += free
        else:
            graphs += sum(free)
    return FreePieces(tuple(sizes), graphs)


class Watch:
    """One worker's allocator against its limit, from the end of warm-up on."""

    def __init__(self, device, limited: Limited) -> None:
        import torch

        from vllm.logger import init_logger

        self._device, self._limit = device, limited.allocator_limit
        self._log = init_logger(__name__)
        self._stats = torch.cuda.memory_stats
        # Loading held more for a moment than the server does.
        torch.cuda.reset_peak_memory_stats(device)
        self._said = limited.card.reserved
        self._before = self._stats(device)["num_alloc_retries"]
        self._refused = 0
        began = time.perf_counter()
        pieces = free_pieces(torch.cuda.memory_snapshot())
        self._log.info(
            "V4.1 card memory: %s (read in %.1f ms)",
            pieces,
            (time.perf_counter() - began) * 1e3,
        )

    def after_prompt(self, rows: int) -> None:
        stats = self._stats(self._device)
        held = stats["reserved_bytes.all.peak"] // MIB
        refused = stats["num_alloc_retries"] - self._before
        if held < self._said + RISE and refused == self._refused:
            return
        self._log.info(
            "V4.1 card memory: the allocator held at most %d of its %d MiB (%d left), "
            "after a prompt of %d rows; in use at most %d MiB, limit reached and free "
            "blocks given back %d times",
            held,
            self._limit,
            self._limit - held,
            rows,
            stats["allocated_bytes.all.peak"] // MIB,
            refused,
        )
        self._said, self._refused = held, refused


def apply_checks(share: Fraction, wait_for_all: Callable[[], None] | None) -> None:
    if share < 1 and wait_for_all is None:
        raise ValueError(f"{KNOB}: a shared card needs a barrier over all workers")


def apply(
    device,
    rank: str,
    share: Fraction = Fraction(1),
    wait_for_all: Callable[[], None] | None = None,
) -> Measured | Limited:
    """End of warm-up on one worker: measure, log, and set the limit if asked.

    On a shared card ``wait_for_all`` returns when every worker is here; none
    leaves before all have measured."""
    import torch

    from vllm.logger import init_logger

    apply_checks(share, wait_for_all)
    torch.cuda.synchronize(device)
    if wait_for_all is not None:
        wait_for_all()
    free, total = torch.cuda.mem_get_info(device)
    result = plan(
        card_memory(total, free, torch.cuda.memory_reserved(device)),
        parse(os.environ.get(KNOB, "")),
        share,
    )
    if wait_for_all is not None:
        wait_for_all()
    if isinstance(result, Limited):
        torch.cuda.set_per_process_memory_fraction(result.fraction, device)
    text = line(rank, result)
    if share < 1:
        text += f"; the card is shared, {share} of what is left is this worker's"
    init_logger(__name__).info(text)
    return result
