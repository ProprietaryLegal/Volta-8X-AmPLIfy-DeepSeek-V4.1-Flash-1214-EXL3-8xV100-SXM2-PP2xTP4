# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_DOWN_Q5: the shared expert's second matrix as its file has it (Q5_K), on the card in place of the loader's FP16 copy.

A round's six rows are multiplied straight from the codes by kernels/v41downq/downq.cu, with cuBLAS's bytes. For every other number of rows the
FP16 matrix is written out into one buffer that all layers share (kernels/v41downq/whole.cu) and multiplied by the call the server has always made.
2.6 MB a layer and card for 5.9.

With VLLM_V41_DOWN_WIDE the six rows go to kernels/v41downw/downw.cu: 18 chains a sum in place of cuBLAS's one, so an output's last bit may differ.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger

# The loader leaves each layer's Q5_K bytes [5120, 1584] here, as its file holds them; six_rows.prepare takes them away.
sources: dict[int, np.ndarray] = {}
logger = init_logger(__name__)
ROWS, WIDTH, HIDDEN = 6, 576, 5120
GROUPS, TILES, TILE = WIDTH // 32, HIDDEN // 32, 32
BLOCK = 176  # bytes of a Q5_K block of 256 weights: two FP16, 12 bytes of scales, 32 of fifth bits, 128 of codes
WORDS = 7 * TILES * GROUPS * TILE  # of 4 bytes, for one layer on one card
MOST_STEP = 0.25  # step x 2^130 is a finite FP32 number
# lane l of a tile holds this column
COLUMN = np.array([8 * ((lane >> 2) & 3) + (lane & 3) + (lane >> 4) * 4 for lane in range(TILE)])


class Planes(NamedTuple):
    """One layer's matrix on one card."""

    low: Tensor  # int32 [160, 18, 32, 4]
    scale: Tensor  # FP32 [160, 18, 32, 2]
    top: Tensor  # int32 [160, 18, 32]

    def to(self, device: torch.device) -> Planes:
        return self.within(torch.empty(WORDS, dtype=torch.int32, device=device))

    def within(self, words: Tensor) -> Planes:
        """A copy whose planes lie one behind the other in ``words``, int32 [WORDS]."""
        placed = Planes(*(part.view(t.dtype).view(t.shape) for part, t in zip(words.split([t.numel() for t in self]), self, strict=True)))
        for to, t in zip(placed, self, strict=True):
            to.copy_(t)
        return placed


def groups(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A Q5_K tensor's bytes [rows, blocks * 176] as codes uint8 [rows, groups, 32], steps and offsets FP32 [rows, groups]."""
    blocks = raw.reshape(len(raw), -1, BLOCK)
    d, least = (blocks[..., at : at + 2].copy().view(np.float16).astype(np.float32) for at in (0, 2))
    scales = blocks[..., 4:16].astype(np.uint32)
    first, second, third = scales[..., :4], scales[..., 4:8], scales[..., 8:]
    step = np.concatenate([first & 63, third & 15 | first >> 2 & 48], -1).astype(np.float32) * d
    offset = np.concatenate([second & 63, third >> 4 | second >> 2 & 48], -1).astype(np.float32) * least
    codes = blocks[..., 48:].reshape(*blocks.shape[:2], 4, 32)
    codes = np.concatenate([codes & 15, codes >> 4], -1)  # [rows, blocks, 4, 64]
    high = blocks[..., 16:48, None] >> np.arange(8, dtype=np.uint8) & 1  # [rows, blocks, 32 bytes, 8]: byte j, bit i is weight 32 i + j
    codes |= (np.moveaxis(high, -1, -2).reshape(*codes.shape) << 4).astype(np.uint8)
    return codes.reshape(len(raw), -1, 32), step.reshape(len(raw), -1), -offset.reshape(len(raw), -1)


def pack(raw: np.ndarray, card: int) -> Planes:
    """The planes of card ``card``'s 576 places of a Q5_K tensor [5120, 2304]."""
    if raw.shape != (HIDDEN, 4 * WIDTH // 256 * BLOCK) or raw.dtype != np.uint8 or not 0 <= card < 4:
        raise ValueError(f"VLLM_V41_DOWN_Q5 takes the Q5_K bytes of [5120, 2304], got {raw.dtype} {raw.shape} for card {card}")
    codes, step, offset = (t[:, GROUPS * card : GROUPS * (card + 1)] for t in groups(raw))
    if not np.abs(step).max() < MOST_STEP:
        raise ValueError(f"VLLM_V41_DOWN_Q5: a step of {np.abs(step).max()}, the kernel takes less than {MOST_STEP}")
    c = codes.astype(np.uint32)
    words = [sum(c[..., 6 * w + s] << (2 + 5 * s) for s in range(6)) for w in range(5)]
    for w, (code, shift, bits) in enumerate(((30, 0, 3), (30, 2, 3), (30, 4, 1), (31, 1, 3), (31, 3, 3))):
        words[w] = words[w] | (c[..., code] >> shift & bits)
    words[2] = words[2] | (c[..., 31] & 1) << 1
    order = (np.arange(TILES)[:, None] * TILE + COLUMN).reshape(-1)  # the column of [tile, lane]

    def laid(t: np.ndarray) -> Tensor:  # [column, group, ...] as [tile, group, lane, ...]
        return torch.from_numpy(np.moveaxis(t[order].reshape(TILES, TILE, *t.shape[1:]), 1, 2).copy())

    # numpy has no FP32 power beyond 2^127, a FP64 product does
    scaled = np.stack([(step.astype(np.float64) * 2.0**130).astype(np.float32), offset], -1)
    return Planes(laid(np.stack(words[:4], -1).astype(np.uint32).view(np.int32)), laid(scaled), laid(words[4].astype(np.uint32).view(np.int32)))


class Matrix(NamedTuple):
    """down_proj of one layer without its FP16 weights."""

    planes: Planes
    room: Tensor  # FP16 [5120, 576], all layers' own: a step's launches come one after another

    def __call__(self, x: Tensor, out: Tensor | None = None) -> Tensor:
        """``out``: where a prompt's output goes, if not into a tensor of its own (exl3_8r/in_place.py)."""
        if out is not None:
            if out.shape != (len(x), HIDDEN) or out.dtype != x.dtype or not out.is_contiguous():
                raise ValueError(f"v41downq: {out.dtype} {tuple(out.shape)} is no place for the output of {len(x)} rows")
            return torch.mm(x, whole(self.planes, self.room).t(), out=out)
        if len(x) == ROWS:
            return down(x, self.planes)
        return torch.nn.functional.linear(x, whole(self.planes, self.room))


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.downq_run.argtypes, lib.downq_run.restype = [ct.c_void_p] * 6, ct.c_int
    lib.downq_whole.argtypes, lib.downq_whole.restype = [ct.c_void_p] * 5, ct.c_int
    return lib


def load_wide(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.downq_run.argtypes, lib.downq_run.restype = [ct.c_void_p] * 6, ct.c_int
    return lib


def _checked(name: str) -> Path:
    path = Path(__file__).with_name(name)
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"{path.stem} digest mismatch at {path}")
    return path


@cache
def library() -> ct.CDLL:
    return load(_checked("v41downq.so"))


@cache
def wide() -> ct.CDLL:
    return load_wide(_checked("v41downw.so"))


def _stream(device: torch.device) -> int:
    return torch.cuda.current_stream(device).cuda_stream


def whole(planes: Planes, into: Tensor, lib: ct.CDLL | None = None) -> Tensor:
    """The FP16 matrix [5120, 576] written out into ``into``."""
    if into.shape != (HIDDEN, WIDTH) or into.dtype != torch.float16 or not into.is_contiguous():
        raise ValueError(f"v41downq writes FP16 [5120, 576], got {into.dtype} {tuple(into.shape)}")
    if code := (lib or library()).downq_whole(*(t.data_ptr() for t in planes), into.data_ptr(), _stream(into.device)):
        raise RuntimeError(f"v41downq: launch failed with {code}")
    return into


def down(x: Tensor, planes: Planes, lib: ct.CDLL | None = None) -> Tensor:
    """``x`` FP16 [6, 576] times the matrix turned over: the bytes of F.linear with the FP16 matrix, or with VLLM_V41_DOWN_WIDE the sum of 18 chains."""
    if x.shape != (ROWS, WIDTH) or x.dtype != torch.float16 or not x.is_contiguous():
        raise ValueError(f"v41downq takes FP16 [6, 576], got {x.dtype} {tuple(x.shape)}")
    out = x.new_empty((ROWS, HIDDEN))
    many = lib is None and envs.VLLM_V41_DOWN_WIDE
    lib = lib or (wide() if many else library())
    if code := lib.downq_run(x.data_ptr(), *(t.data_ptr() for t in planes), out.data_ptr(), _stream(x.device)):
        raise RuntimeError(f"v41downq: launch failed with {code}")
    if torch.cuda.is_current_stream_capturing():
        logger.info_once("VLLM_V41_DOWN_Q5=1 captured on SM70: the shared expert's second multiply from its codes")
        if many:
            logger.info_once("VLLM_V41_DOWN_WIDE=1 captured on SM70: that multiply's sums in 18 chains")
    return out
