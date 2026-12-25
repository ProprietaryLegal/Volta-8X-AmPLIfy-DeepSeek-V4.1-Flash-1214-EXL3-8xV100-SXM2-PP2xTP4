# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_KEYS_SHARE: decode attention keys shared
across the layers of one indexer group.

In decode (<= 8 rows) attend_paged_latents gathers, for every attention layer,
each row's 128 window keys (from that layer's ring) and its 512 selected
compressed keys (unpacked from the store's selected-row buffer). The selected
rows, the top-k, the positions and the valid flags change only where an
indexer layer refilled the selected-row buffer (store.fill_selected), so the
compressed part of the gathered keys is the same bytes for every following
layer of that group. With the switch on, the gather writes into one
persistent buffer per store: the first call after a fill runs the production
gather over all keys (window + compressed); the following calls with the same
top-k tensor, the same row count and no fill in between run the same
production gather kernel over the window keys only (grid n x WINDOW) and
leave the compressed keys as the first call wrote them.

Typed states (per store):
  Stale       - no gather since the last fill (or never): full gather.
  Valid(own)  - a full gather ran after fill generation g for the top-k tensor
                `own` and n rows. Reuse requires the same generation, tensor,
                row count and storage layout.
Transitions: fill_selected -> generation + 1 (every Valid becomes Stale);
full gather -> Valid(g, topk, n, layout). Anything else that does not match -> full.

Graph safety: the decisions are host-side and made while Python runs (eager
or capture); a captured graph replays the kernel sequence of its capture, in
which every indexer layer's fill is followed by a full gather. The buffers
are allocated with the store (never inside a capture).
"""

from __future__ import annotations

import os
import weakref
from dataclasses import dataclass, field
from enum import Enum, auto

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)
ACTIVE = "V4.1 decode keys share: VLLM_V41_KEYS_SHARE=1 active"

_VALUE = os.environ.get("VLLM_V41_KEYS_SHARE", "0")
if _VALUE not in ("0", "1"):
    raise ValueError(f"VLLM_V41_KEYS_SHARE requires 0 or 1, got {_VALUE!r}")
ENABLED = _VALUE == "1"

WIDTH = 640  # 128 window keys + 512 selected compressed keys
WINDOW = 128


class Layout(Enum):
    ROW = auto()
    TILE16 = auto()


@dataclass
class _Valid:
    generation: int
    topk: weakref.ref
    rows: int
    layout: Layout


@dataclass
class KeysShare:
    keys: torch.Tensor  # [rows, WIDTH, 512] fp16
    unused: torch.Tensor  # [rows, WIDTH] bool
    generation: int = 0
    state: _Valid | None = None  # None = Stale
    # Counters for activation proofs (host side, per decision).
    full: int = 0
    window_only: int = 0
    log: list = field(default_factory=list)

    def filled(self) -> None:
        """store.fill_selected ran: the compressed keys are stale."""
        self.generation += 1
        self.state = None

    def plan(
        self, topk: torch.Tensor, rows: int, width: int, window: int, *,
        layout: Layout = Layout.ROW,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """(keys, unused, grid keys) for one decode gather of `rows` rows."""
        if width != WIDTH or window != WINDOW:
            raise ValueError(f"VLLM_V41_KEYS_SHARE: width {width} window {window}")
        if not 1 <= rows <= self.keys.shape[0]:
            raise ValueError(f"VLLM_V41_KEYS_SHARE: {rows} decode rows")
        if layout is Layout.TILE16 and rows != 6:
            raise ValueError("Tiled decode keys require six rows")
        s = self.state
        if (
            s is not None
            and s.generation == self.generation
            and s.rows == rows
            and s.layout is layout
            and s.topk() is topk
        ):
            self.window_only += 1
            grid = window
        else:
            self.state = _Valid(self.generation, weakref.ref(topk), rows, layout)
            self.full += 1
            grid = width
        return self.keys[:rows], self.unused[:rows], grid


def buffers(rows: int, device) -> KeysShare | None:
    """The store's buffers when the switch is on, else None."""
    if not ENABLED:
        return None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("VLLM_V41_KEYS_SHARE buffers must not be allocated in a capture")
    logger.info("%s (window-only gathers inside an indexer group, %d rows)", ACTIVE, rows)
    return KeysShare(
        keys=torch.zeros(rows, WIDTH, 512, dtype=torch.float16, device=device),
        unused=torch.ones(rows, WIDTH, dtype=torch.bool, device=device),
    )


def plan(store, topk, rows, width, window, *, layout: Layout = Layout.ROW):
    share = getattr(store, "keys_share", None)
    if share is None:
        raise RuntimeError(
            "VLLM_V41_KEYS_SHARE=1 but the packed KV store has no keys_share buffers"
        )
    return share.plan(topk, rows, width, window, layout=layout)
