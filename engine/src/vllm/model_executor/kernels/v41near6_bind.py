# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_NEAR6: the attention of a layer that picks no keys (V4.1's layers 0 and 1), for a round's six rows, from what wq_b and
wkv wrote (kernels/v41near6/near6.cu).

The bytes of seven launches: astra_rope's preparation, the insert into the KV manager's pages (layer 0), the gather of the rows' 128
window keys, cuBLAS, the soft-max, cuBLAS, and astra_rope's turn back with the insert into the ring (layer 1). No work space.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from vllm.logger import init_logger

logger = init_logger(__name__)
ROWS, HEADS, DIM, RING, EPS = 6, 16, 512, 256, 1e-20


class Pages(NamedTuple):
    """The window keys of a stage's first layer, where the KV manager keeps them."""

    cache: Tensor  # FP16 [pages, positions a page, 512]; a page's rows lie together, the pages may lie apart
    table: Tensor  # int32 [1, runs of positions]: the page of each run, -1: none


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.near6.argtypes, lib.near6.restype = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_int, ct.c_void_p], ct.c_int
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41near6.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41near6 digest mismatch at {path}")
    return load(path)


@cache
def _witness(where: str) -> None:
    logger.info("VLLM_V41_NEAR6=1 captured on SM70: the attention over the window alone, its keys in the %s", where)


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def near6(
    q: Tensor, low: Tensor, norm: Tensor, positions: Tensor, valid: Tensor, angles: Tensor, before: Tensor | Pages, sink: Tensor,
    lib: ct.CDLL | None = None, stream: Callable[[], int | None] = _stream, stamps: Tensor | None = None,
) -> Tensor:  # fmt: skip
    """FP16 [6, 16, 512], turned back and rounded, as wo_a reads it. `before`: the window keys of earlier positions, a ring [256, 512]
    or the pages; the launch puts the rows' own in. `stamps`: only for a build with -DSTAMPS."""
    lib, on = lib or library(), q.device
    f16, f32 = torch.float16, torch.float32
    out = torch.empty(ROWS, HEADS, DIM, dtype=f16, device=on)
    wanted = [
        (q, (ROWS, HEADS, DIM), f16, 16), (low, (ROWS, DIM), f16, 16), (norm, (DIM,), f32, 16), (positions, (ROWS,), torch.int64, 8),
        (valid, (ROWS,), torch.bool, 1), (sink, (HEADS,), f32, 4), (angles, (ROWS, 64), f32, 16),
        *([] if stamps is None else [(stamps, (48, 8, 2), torch.int64, 8)]),
    ]  # fmt: skip
    if isinstance(before, Pages):
        keys, table = before
        run, apart = keys.shape[1], keys.stride(0) // DIM
        if keys.ndim != 3 or run & run - 1 or keys.stride() != (apart * DIM, DIM, 1) or apart < run:
            raise ValueError(f"v41near6: pages of a power of two of positions with whole rows, got {tuple(keys.shape)} with strides {keys.stride()}")
        if table.ndim != 2:
            raise ValueError(f"v41near6: one chat's page table, got {tuple(table.shape)}")
        wanted.append((table, (1, table.shape[1]), torch.int32, 4))
        rows = keys[:1, 0]
    else:
        keys, table, run, apart, rows = before, None, RING, RING, before
    wanted.append((rows, (1, DIM) if table is not None else (RING, DIM), f16, 16))
    for t, shape, dtype, align in wanted:
        if t.shape != shape or t.dtype != dtype or t.device != on or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41near6 needs aligned contiguous {shape} {dtype} on {on}, got {tuple(t.shape)} {t.dtype} on {t.device}")
    at = [q, low, norm, keys, positions, valid, sink, angles, out, table, *([] if stamps is None else [stamps])]
    places = (ct.c_void_p * len(at))(*(None if t is None else t.data_ptr() for t in at))
    if code := lib.near6(places, run.bit_length() - 1, apart, stream()):
        raise RuntimeError(f"v41near6 failed with CUDA {code}")
    if on.type == "cuda" and torch.cuda.is_current_stream_capturing():
        _witness("ring" if table is None else "KV manager's pages")
    return out
