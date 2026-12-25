# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_HANDOFF_RELEASE: where a long forward returns cached allocator
segments (the residual of the prefill's PP hand-off).

Production (model.py) calls ``torch.accelerator.empty_cache()`` at the entry
of every forward of >= VLLM_V41_EMPTY_CACHE_TOKENS (2048) tokens so that
driver-free VRAM stays >= 1 GB. Releasing a cached segment waits for the
whole device (allocator event sync + cudaFree). On a PP stage that sends to a
next stage, the previous chunk's hand-off (FP32 hidden [N, 4, 5120] + pre) is
still in flight then, because the worker lets an eager step's send overlap
the next step (gpu_worker._pp_send_overlaps_next_step, 1Cat #1294): the
release waits for it. Measured on V100s (NCCL_P2P_LEVEL=NVL): 310.6 ms median per later 8,188-token chunk on stage 0,
< 10 ms on a prompt's first chunk.

Values:
  entry (default, also unset/empty): production, release at forward entry;
  exit  on a stage that sends to a next PP stage, release at the forward's
        exit instead, before the worker enqueues this forward's send. The
        previous send has then run beside this forward's compute; the release
        waits only for this forward's own GPU tail. Every long forward still
        releases exactly once. A stage that does not send (the last) keeps
        production behaviour.
Anything else refuses at import (the server does not start).

A mode that skips releases was tried and is not offered: it made a decode
round 1.03 ms longer.
Values only move a release; no tensor value changes.
"""

from __future__ import annotations

import enum
import os


class Mode(enum.Enum):
    ENTRY = "entry"
    EXIT = "exit"


class Point(enum.Enum):
    ENTRY = "entry"
    EXIT = "exit"


class Action(enum.Enum):
    RELEASE = "release"
    KEEP = "keep"


KNOB = "VLLM_V41_HANDOFF_RELEASE"
ACTIVE_LINE = (
    "VLLM_V41_HANDOFF_RELEASE=exit active: a PP stage that sends releases cached "
    "allocator segments at forward exit (the previous chunk's hand-off overlaps "
    "this forward)"
)


def parse(text: str) -> Mode:
    if text == "":
        return Mode.ENTRY
    try:
        return Mode(text)
    except ValueError:
        raise ValueError(
            f"{KNOB}={text!r}: expected 'entry' (production) or 'exit'"
        ) from None


def decide(mode: Mode, point: Point, sends: bool) -> Action:
    """Pure: one RELEASE per forward, at ENTRY unless mode EXIT on a sender."""
    release_at = Point.EXIT if (mode is Mode.EXIT and sends) else Point.ENTRY
    return Action.RELEASE if point is release_at else Action.KEEP


MODE = parse(os.environ.get(KNOB, ""))
_announced = False


def _empty_cache() -> None:
    import torch

    torch.accelerator.empty_cache()


def _log_active(line: str) -> None:
    from vllm.logger import init_logger

    init_logger(__name__).info(line)


def _apply(point: Point, sends: bool) -> None:
    global _announced
    if MODE is Mode.EXIT and not _announced:
        _log_active(ACTIVE_LINE)
        _announced = True
    if decide(MODE, point, sends) is Action.RELEASE:
        _empty_cache()


def release_entry(tokens: int, sends: bool) -> None:
    """Forward entry of a long forward (tokens >= VLLM_V41_EMPTY_CACHE_TOKENS)."""
    del tokens
    _apply(Point.ENTRY, sends)


def release_exit(tokens: int, sends: bool) -> None:
    """Forward exit of the same forward, before its hand-off is returned."""
    del tokens
    _apply(Point.EXIT, sends)
