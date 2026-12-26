# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_INDEX_PACKED: a prompt step's index scores from the keys as they are stored.

A key is 68 bytes: 128 codes of four bits and four exponents. Every prompt step
first unpacked all of a layer's keys into an FP16 copy of 256 bytes a key, 128
MiB at 524,288 keys, and the push of VLLM_V41_INDEX_PUSH read that copy once
for every eight rows. Here the push reads the stored keys and makes the same
FP16 numbers in registers (index_packed.cu), so there is no copy, and a quarter
of the bytes are read. Same numbers, same order of sums: the same bits.

Rows that make no four quarters go to the engine's own sum as before; score()
makes their partials with the same kernel. Under 8,192 keys the copy stays.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Final

import torch
from torch import Tensor

from vllm.logger import init_logger

if TYPE_CHECKING:
    from .v41_index_push import IndexPush

logger = init_logger(__name__)

KNOB: Final = "VLLM_V41_INDEX_PACKED"
KEY_BYTES: Final = 68
MIN_KEYS: Final = 8192
MAX_KEYS: Final = 524288
LINE: Final = 64  # the kernel stores whole lines of 64 scores
PIECE: Final = 128  # rows of score() at a time, so that its padded scores stay small
_LIBRARY: Final = Path(__file__).with_name("v41pf25_pack.so")


class IndexPacked:
    def __init__(self, library: Path = _LIBRARY) -> None:
        lib, p, i = ct.CDLL(str(library)), ct.c_void_p, ct.c_int
        self._push, self._partial = lib.v41pf25_packed_push, lib.v41pf25_packed_partial
        self._push.argtypes = [p, i, ct.c_uint32, p, p, p, i, i, i, p]
        self._partial.argtypes = [p, i, p, p, p, i, i, i, p]

    def takes(self, keys: Tensor, width: int) -> bool:
        """keys: the store's own rows; width: how many of them the step looks at."""
        return (
            keys.dtype == torch.uint8
            and keys.ndim == 2
            and keys.shape[1] == KEY_BYTES
            and keys.is_contiguous()
            and MIN_KEYS <= width <= min(MAX_KEYS, len(keys))
        )

    def push(self, to: IndexPush, call: int, q: Tensor, weights: Tensor, keys: Tensor, live: int) -> None:
        """As the pushes of VLLM_V41_INDEX_PUSH and _LONG: this card's partial scores into the four boxes."""
        rows, width = q.shape[0], keys.shape[0]
        stream = torch.cuda.current_stream(q.device).cuda_stream
        code = self._push(to.boxes, to.rank, call, q.data_ptr(), weights.data_ptr(), keys.data_ptr(), rows, width, live, stream)
        if code:
            raise RuntimeError(f"{KNOB}: scores of {rows} rows, {width} keys failed with CUDA {code}")

    def score(self, out: Tensor, q: Tensor, weights: Tensor, keys: Tensor, live: int) -> None:
        """index_fuse's scorer: out FP16 [rows, keys], this card's partial scores."""
        rows, width = out.shape
        stride = -(-width // LINE) * LINE
        stream = torch.cuda.current_stream(q.device).cuda_stream
        for a in range(0, rows, PIECE):
            mine = out[a : a + PIECE]
            n = len(mine)
            whole = mine if stride == width else torch.empty(n, stride, dtype=torch.float16, device=q.device)
            code = self._partial(whole.data_ptr(), stride, q[a:].data_ptr(), weights[a:].data_ptr(), keys.data_ptr(), n, width, live, stream)
            if code:
                raise RuntimeError(f"{KNOB}: partial scores of {n} rows, {width} keys failed with CUDA {code}")
            if whole is not mine:
                mine.copy_(whole[:, :width])


def attach(push: IndexPush) -> None:
    """After the boxes are made."""
    from vllm.models.deepseek_v41 import index_fuse

    if index_fuse.fuse_order(os.getenv(index_fuse.KNOB)) != index_fuse.ORDERS["ilp4"]:
        raise ValueError(f"{KNOB} needs {index_fuse.KNOB}=ilp4, the order in which its kernel adds the heads")
    expected = _LIBRARY.with_suffix(".sha256").read_text().split()[0]
    if hashlib.sha256(_LIBRARY.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"{KNOB} library digest mismatch at {_LIBRARY}")
    if push.box_bytes(_LIBRARY) != push.box_bytes():
        raise RuntimeError(f"{KNOB}: the two libraries do not agree on the box")
    push.packed = IndexPacked()
    logger.info("%s=1 active (rank %d)", KNOB, push.rank)
