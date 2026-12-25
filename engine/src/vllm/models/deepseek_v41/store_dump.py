# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_STORE_DUMP: the test-only dump hook of the store's state check.

Imported only when ``VLLM_V41_STORE_DUMP`` names a directory (and the store
is on; ``v41_multi_seq.store_config`` refuses the dump without it): never
in production. Each process appends one JSON line per event to
``<directory>/dump-<process>.jsonl`` (``sched`` for the scheduler,
``s<stage>r<rank>`` for a worker) with a sha256 per piece:

- ``save``: right after a Save's copies at the prompt end P, hashing the
  slot's live state (not the copies);
- ``start``: in add_request, after any restore and restore_prefix, before
  the first forward, for every request that starts at computed tokens > 0.

Piece names (``piece_name``): ``tokens`` (scheduler), ``host.L<s>``,
``hot.L<s>``, ``index.L<s>``, ``ring.L<layer>``, ``page.<layer>.b<block>``
(logical block index: the page of positions [16 b, 16 b + 16)), and
``diag.*`` (diagnostics, never deciding). No token ids, no text. The hook
synchronizes the device and copies to the host: never use it for timing.
"""

from __future__ import annotations

import enum
import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path

import torch


class DumpKind(enum.Enum):
    SAVE = "save"
    START = "start"


def sha256_of(value: bytes | torch.Tensor) -> str:
    """sha256 of raw bytes, or of a tensor's bytes in memory order (it is
    copied to the host first)."""
    if isinstance(value, torch.Tensor):
        data = value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    else:
        data = bytes(value)
    return hashlib.sha256(data).hexdigest()


def piece_name(kind: str, layer: int | str, block: int | None = None) -> str:
    if kind == "page":
        if block is None:
            raise ValueError("a page piece needs its logical block index")
        return f"page.{layer}.b{block}"
    if kind not in ("host", "hot", "index", "ring"):
        raise ValueError(f"unknown dump piece kind {kind!r}")
    return f"{kind}.L{layer}"


class DumpWriter:
    """One process's dump file; one writer per file."""

    def __init__(self, directory: Path, process: str) -> None:
        if not directory.is_dir():
            raise ValueError(f"VLLM_V41_STORE_DUMP={directory} is not a directory")
        self.path = directory / f"dump-{process}.jsonl"
        self.process = process

    def event(
        self,
        kind: DumpKind,
        request: str,
        slot: int,
        at: int,
        prompt_end: int,
        pieces: Mapping[str, bytes | torch.Tensor],
    ) -> None:
        if any(isinstance(v, torch.Tensor) and v.is_cuda for v in pieces.values()):
            torch.cuda.synchronize()
        record = {
            "event": kind.value,
            "process": self.process,
            "request": request,
            "slot": slot,
            "at": at,
            "prompt_end": prompt_end,
            "pieces": {name: sha256_of(value) for name, value in sorted(pieces.items())},
        }
        line = json.dumps(record, sort_keys=True) + "\n"
        with open(self.path, "a") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


def slot_pieces(
    sources,
    state,
    prompt_end: int,
    pages: Mapping[str, list[tuple[int, int]]],
    page_tensors: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """The deciding pieces of one slot's state for [0, P): host, hot and
    index rows [0, P / r) per source, every ring, and each page named by
    its logical block (``pages``: layer -> [(logical block, physical id)])."""
    out: dict[str, torch.Tensor] = {}
    for source, ratio in sources:
        rows = prompt_end // ratio
        out[piece_name("host", source)] = state.host[source][:rows]
        out[piece_name("hot", source)] = state.hot[source][:rows]
        out[piece_name("index", source)] = state.index[source][:rows]
    for layer, ring in zip(state.ring_layers, state.rings):
        out[piece_name("ring", layer)] = ring
    for name, blocks in pages.items():
        for logical, physical in blocks:
            out[piece_name("page", name, logical)] = page_tensors[name][physical]
    return out
