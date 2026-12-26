# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_KEYS6: what a layer that owns keys stores of a round's six rows, in two launches (kernels/v41keys6/keys6.cu).

The bytes of the compressor (two FP32 multiplies, the pairs and their unfinished rest), the index key, both norms and
turns, and both packed inserts, which are eighteen launches. A layer of one key for two tokens keeps its two projections a
second time, as the BF16 values they are: 10 MiB.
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
ROWS, DEEP, WIDE, KEY, TURN, COMPRESSED_ROW, INDEX_ROW = 6, 5120, 512, 128, 64, 288, 68
F16, F32, U8, I64 = torch.float16, torch.float32, torch.uint8, torch.int64
_P, _I = ct.c_void_p, ct.c_int


class _Multiply(ct.Structure):
    _fields_ = [(name, _P) for name in ("x", "pack", "one", "work")]


class _Store(ct.Structure):
    _fields_ = [
        *((name, _P) for name in (
            "work", "positions", "valid", "angles", "norm", "key_norm", "wk", "partial", "candidates", "metadata", "position",
            "index", "hot", "host", "compact", "turned",
        )),
        ("ring", _I), ("ratio", _I),
    ]  # fmt: skip


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.keys6.argtypes = [ct.POINTER(_Multiply), ct.POINTER(_Store), _P]
    lib.keys6_work_clear.argtypes = [_P]
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41keys6.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41keys6 digest mismatch at {path}")
    return load(path)


@cache
def _witness() -> None:
    logger.info("VLLM_V41_KEYS6=1 captured on SM70: a source layer's rows and keys in two launches")


def pack_pair(wkv: Tensor, wgate: Tensor) -> Tensor:
    """Both FP32 [512, 5120] as BF16 in keys6_multiply's reading order: [64 blocks][2][8][2][320 threads][8]."""
    both = torch.cat((wkv, wgate)).cpu()
    if both.shape != (2 * WIDE, DEEP) or both.dtype != F32:
        raise ValueError(f"VLLM_V41_KEYS6 needs two FP32 projections of {WIDE} x {DEEP}, got {tuple(both.shape)} {both.dtype}")
    narrow = both.to(torch.bfloat16)
    if not torch.equal(narrow.float().view(torch.int32), both.view(torch.int32)):
        raise ValueError("VLLM_V41_KEYS6 needs a compressor whose FP32 weights are BF16 values")
    # block, thread of eight, output; half of K, split, round, chain, place
    return narrow.view(64, 8, 2, 2, 10, 8, 4, 8).permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous()


def pack_key(wk: Tensor) -> Tensor:
    """FP16 [128, 512] as FP32 in keys6_store's: [8 blocks][4 warps][16][32 lanes][4]."""
    if wk.shape != (KEY, WIDE) or wk.dtype != F16:
        raise ValueError(f"VLLM_V41_KEYS6 needs FP16 key weights of {KEY} x {WIDE}, got {tuple(wk.shape)} {wk.dtype}")
    return wk.float().view(8, 4, 4, 2, 16, 16).permute(0, 1, 4, 3, 5, 2).contiguous()


class Unfinished(NamedTuple):
    """V41C2State's tensors of the slot in use: the pair a round may leave open."""

    partial: Tensor
    candidates: Tensor
    metadata: Tensor
    position: Tensor


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


class Keys6:
    """One source layer. ``wgate`` None: a layer of one key a token."""

    def __init__(
        self, lib: ct.CDLL, wkv: Tensor, wgate: Tensor | None, norm: Tensor, wk: Tensor, key_norm: Tensor, work: Tensor,
        stream: Callable[[], int | None] = _stream,
    ) -> None:  # fmt: skip
        self.lib, self.on, self.ratio, self.stream = lib, wkv.device, 1 if wgate is None else 2, stream
        self.one = wkv if wgate is None else None
        self.pack = None if wgate is None else pack_pair(wkv, wgate).to(self.on)
        self.norm, self.wk, self.key_norm, self.work = norm, pack_key(wk), key_norm, work

    def _at(self, t: Tensor, shape: tuple[int, ...], dtype: torch.dtype, align: int = 16) -> int:
        if t.shape != shape or t.dtype != dtype or t.device != self.on or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41keys6 needs aligned contiguous {shape} {dtype} on {self.on}, got {tuple(t.shape)} {t.dtype} on {t.device}")
        return t.data_ptr()

    def __call__(
        self, x: Tensor, positions: Tensor, valid: Tensor, angles: Tensor, open_pair: Unfinished | None, index: Tensor, hot: Tensor,
        host: Tensor | None,
    ) -> tuple[Tensor, Tensor]:  # fmt: skip
        """angles: the step's rows of this layer's base, then the row of the position before the first (StepRope.fill).
        host: only on the card that writes it. Returns the turned FP16 rows [6, 512] and keys [6, 128]."""
        if (open_pair is None) != (self.ratio == 1):
            raise ValueError("v41keys6: an unfinished pair belongs to a layer of one key for two tokens")
        at, places = self._at, index.shape[0]
        compact = torch.empty(ROWS, WIDE, dtype=F16, device=self.on)
        turned = torch.empty(ROWS, KEY, dtype=F16, device=self.on)
        multiply = _Multiply(
            x=at(x, (ROWS, DEEP), F16), work=at(self.work, (self.lib.keys6_work_bytes(),), U8),
            pack=None if self.pack is None else self.pack.data_ptr(), one=None if self.one is None else at(self.one, (WIDE, DEEP), F16),
        )  # fmt: skip
        store = _Store(
            work=multiply.work, positions=at(positions, (ROWS,), I64, 8), valid=at(valid, (ROWS,), torch.bool, 1),
            angles=at(angles, (ROWS + 1, TURN), F32, 4), norm=at(self.norm, (WIDE,), F32), key_norm=at(self.key_norm, (KEY,), F32, 4),
            wk=self.wk.data_ptr(), index=at(index, (places, INDEX_ROW), U8, 4), hot=at(hot, (hot.shape[0], COMPRESSED_ROW), U8),
            host=None if host is None else at(host, (places, COMPRESSED_ROW), U8),
            compact=at(compact, (ROWS, WIDE), F16, 8), turned=at(turned, (ROWS, KEY), F16, 2), ring=hot.shape[0], ratio=self.ratio,
        )  # fmt: skip
        if open_pair is not None:
            store.partial, store.candidates = at(open_pair.partial, (2, WIDE), F32), at(open_pair.candidates, (ROWS + 1, 2, WIDE), F32)
            store.metadata, store.position = at(open_pair.metadata, (3,), I64, 8), at(open_pair.position, (1,), I64, 8)
        if code := self.lib.keys6(ct.byref(multiply), ct.byref(store), self.stream()):
            raise RuntimeError(f"v41keys6 failed with CUDA {code}")
        if self.on.type == "cuda" and torch.cuda.is_current_stream_capturing():
            _witness()
        return compact, turned


def new_work(lib: ct.CDLL, on: torch.device) -> Tensor:
    """What the two launches hand each other; its counters start at zero. One for a card: launches of a stream follow each other."""
    return torch.zeros(lib.keys6_work_bytes(), dtype=U8, device=on)
