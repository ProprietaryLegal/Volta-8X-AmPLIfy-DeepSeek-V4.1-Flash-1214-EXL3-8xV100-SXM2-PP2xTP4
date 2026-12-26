# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_LOAD_AHEAD: the same experts on the card, sooner.

Without the switch one thread does a layer's work in a row: read 1.7 GB, SHA-256, copy into id order, copy again,
upload in parts, permute 768 matrices one by one through 64-bit index tables. With it a second thread maps and checks
the next layer's files while this layer goes to the card, the records go up as they lie in the file, and the card
permutes all matrices of a part at once. The permutation is qpn_prepack's: both read _fragment_tables.
"""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from vllm.model_executor.layers.fused_moe.experts.expert_pack576 import FileKey, Layout, PackedFile, PackedPack
from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import QpnFragmentOrder, _fragment_tables

# Records on the card at once. A record is 4.7 MB; a part's largest moment is about four times its records.
PART = 16


def permute(codes: torch.Tensor, scales: torch.Tensor, order: QpnFragmentOrder) -> tuple[torch.Tensor, torch.Tensor]:
    """qpn_prepack(codes[e], scales[e], 32, order) for every e at once, in the shapes given: [E, N, K/2] and [E, N, K/32]."""
    e, n, k2 = codes.shape
    if n % 32 or k2 % 32 or scales.shape != (e, n, k2 // 16):
        raise ValueError(f"no MXFP4 fragments in codes {tuple(codes.shape)} with scales {tuple(scales.shape)}")
    column, k, scale_column = _fragment_tables(order, codes.device)
    if not (torch.equal(column, column[:, :1].expand_as(column)) and torch.equal(k, k[:1].expand_as(k))):
        raise ValueError(f"fragment order {order.name}: a lane reads more than one column; only qpn_prepack knows it")
    tiles, groups = n // 32, k2 // 8
    lanes = codes.view(e, tiles, 32, groups, 8).index_select(2, column[:, 0])
    # Nibbles in the order the lane holds them: code k lies in byte k // 2, in its high half when k is odd.
    nibbles = torch.stack((lanes & 0xF, lanes >> 4), -1).view(e, tiles, 32, groups, 16).index_select(4, k[0])
    packed = (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).transpose(2, 3)
    by_lane = scales.view(e, tiles, 32, k2 // 16).index_select(2, scale_column).transpose(2, 3)
    return packed.reshape(e, n, k2), by_lane.reshape(e, n, k2 // 16)


@dataclass(frozen=True)
class CheckedFile:
    """One pack file: its records as they lie on the drive, and the expert id of each. Its digest was right."""

    ids: tuple[int, ...]
    records: np.ndarray  # [len(ids), record_bytes] uint8, a read-only map of the file


def read_checked(pack: PackedPack, row: PackedFile) -> CheckedFile:
    path = pack.root / row.key.name
    if path.stat().st_size != row.bytes_after:
        raise ValueError(f"packed size mismatch: {path}")
    if not row.ids:
        # An empty file cannot be mapped; its digest is that of no bytes.
        data = np.empty(0, np.uint8)
    else:
        data = np.memmap(path, np.uint8, mode="r")
    if hashlib.sha256(data).hexdigest() != row.sha256_after:
        raise ValueError(f"packed digest mismatch: {path}")
    return CheckedFile(row.ids, data.reshape(len(row.ids), Layout.PACKED.record_bytes))


def upload(records: np.ndarray, device: torch.device) -> torch.Tensor:
    """The records on ``device``, always a copy: the caller changes scales in place and the map is read-only."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        return torch.from_numpy(records).to(device, copy=True)


class PackAhead:
    """The layers of one stage on one rank, in order, the next one read and checked while the last goes to the card."""

    def __init__(self, pack: PackedPack, layers: Sequence[int], rank: int):
        self._pack, self._rank = pack, rank
        self._left = list(layers)
        self._thread = ThreadPoolExecutor(1, "v41-pack-ahead")
        self._next: Future[tuple[CheckedFile, ...]] | None = None
        self._ask()

    def _read(self, layer: int) -> tuple[CheckedFile, ...]:
        return tuple(read_checked(self._pack, self._pack.files[FileKey(layer, self._rank, tier)]) for tier in ("hot", "cold"))

    def _ask(self) -> None:
        self._next = self._thread.submit(self._read, self._left[0]) if self._left else None

    def take(self, layer: int) -> tuple[CheckedFile, ...]:
        """The files of ``layer``, which must be the next in the order given."""
        if self._next is None or self._left[0] != layer:
            raise ValueError(f"layer {layer} asked for, the order left is {self._left}")
        ready = self._next
        self._left.pop(0)
        self._ask()
        return ready.result()

    def __enter__(self) -> PackAhead:
        return self

    def __exit__(self, *exc) -> None:
        self._thread.shutdown(wait=True, cancel_futures=True)
