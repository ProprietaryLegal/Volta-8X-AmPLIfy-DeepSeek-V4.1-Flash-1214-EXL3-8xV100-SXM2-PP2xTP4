# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_LATE6: the settle of a target layer's half for a round's six rows, in 10 KB of program (kernels/v41late6/settle.cu).

The bytes of v41slims' settle6 but for the next half's coefficients. Those a block of the next launch makes: choose6 after the
attention, turn6 after the experts, both from this library, which take what `settle6` returns. No card memory of its own.

VLLM_V41_UNIT6: the same three kernels in v41unit6.so, whose choose6 is kernels/v41unit6/choose6.cu; its work space is 46 KB for 18.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)
ROWS, WIDTH, CHUNKS, MIX = 6, 5120, 20, 24
WAIT_NS = 60_000_000_000  # for the other cards; without them the launch would never end
Wanted = tuple[Tensor, tuple[int, ...], torch.dtype, int]


class Half(NamedTuple):
    """What the next half of the layer has of its own."""

    collapse: Tensor  # FP32 [6, 4]
    norm: Tensor  # FP32 [5120]
    fn: Tensor  # FP32 [24, 20480]
    scale: Tensor  # FP32 [3]
    base: Tensor  # FP32 [24]


class Mix(NamedTuple):
    """The coefficients after the next half."""

    pre: Tensor  # FP32 [6, 4]
    post: Tensor  # FP32 [6, 4]
    comb: Tensor  # FP32 [6, 4, 4]


class Late(NamedTuple):
    """A settle's coefficients that are still to be made, by one block of the launch that is given this."""

    sums: Tensor  # FP32 [6, 20, 26], the settle's partial sums; the next settle writes over them
    scale: Tensor
    base: Tensor
    mix: Mix


def places(late: Late | None, wanted: list[Wanted]) -> list[int | None]:
    """The six more places of a launch that can take one, and what is asked of them, added to `wanted`."""
    if late is None:
        return [None] * 6
    f32 = torch.float32
    mine = [(late.sums, (ROWS, CHUNKS, MIX + 2), f32, 16), (late.scale, (3,), f32, 4), (late.base, (MIX,), f32, 4),
            (late.mix.pre, (ROWS, 4), f32, 4), (late.mix.post, (ROWS, 4), f32, 4), (late.mix.comb, (ROWS, 4, 4), f32, 4)]  # fmt: skip
    wanted += mine
    return [t.data_ptr() for t, *_ in mine]


def load(path: Path) -> ct.CDLL:
    from vllm.model_executor.kernels import v41turn6_bind

    lib = v41turn6_bind.load(path)
    lib.choose6.argtypes, lib.choose6.restype = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_void_p], ct.c_int
    lib.choose6_work.argtypes, lib.choose6_work.restype = [], ct.c_int
    lib.settle6.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p), ct.c_uint64, ct.c_void_p]
    lib.settle6.restype = ct.c_int
    return lib


@cache
def library() -> ct.CDLL:
    name = "v41unit6" if envs.VLLM_V41_UNIT6 else "v41late6"
    path = Path(__file__).with_name(f"{name}.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"{name} digest mismatch at {path}")
    return load(path)


@cache
def _witness(half: str) -> None:
    logger.info("VLLM_V41_LATE6=1 captured on SM70: the half after the %s, its coefficients beside the next launch", half)


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def settle6(
    peers: Sequence[int], rank: int, x: Tensor | None, routed: Tensor | None, residual: Tensor, post: Tensor, comb: Tensor, half: Half, sums: Tensor, arrived: Tensor,
    lib: ct.CDLL | None = None, stream: Callable[[], int | None] = _stream, wait: int = WAIT_NS,
) -> tuple[Tensor, Late]:  # fmt: skip
    """x: the attention's projection, or the shared expert beside `routed`, the routed experts' sum. None: the launch before has sent this card's part.
    FP16 [6, 5120], the next half's input; and what the next launch still has to make."""
    lib, on = lib or library(), residual.device
    f16, f32 = torch.float16, torch.float32
    if x is None and routed is not None:
        raise ValueError("v41late6: a part that is sent already has no routes")
    if len(peers) != 4 or len(set(peers)) != 4 or not 0 <= rank < 4 or any(not p or p % 16 for p in peers):
        raise ValueError("v41late6: four different aligned mailboxes and a rank of four")
    out = torch.empty(ROWS, WIDTH, dtype=f16, device=on)
    mix = Mix(*(torch.empty(ROWS, *shape, dtype=f32, device=on) for shape in ((4,), (4,), (4, 4))))
    late = Late(sums, half.scale, half.base, mix)
    wanted: list[Wanted] = [
        (residual, (ROWS, 4, WIDTH), f32, 16), (post, (ROWS, 4), f32, 16), (comb, (ROWS, 4, 4), f32, 16), (half.fn, (MIX, 4 * WIDTH), f32, 16),
        (half.collapse, (ROWS, 4), f32, 16), (half.norm, (WIDTH,), f32, 16), (out, (ROWS, WIDTH), f16, 16), (sums, (ROWS, CHUNKS, MIX + 2), f32, 16),
        (arrived, (ROWS // 2,), torch.int32, 4),
    ]  # fmt: skip
    given = [t for t in (x, routed) if t is not None]
    checked = [*((t, (ROWS, WIDTH), f16, 16) for t in given), *wanted]
    places(late, checked)
    for t, shape, dtype, align in checked:
        if t.shape != shape or t.dtype != dtype or t.device != on or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41late6 needs aligned contiguous {shape} {dtype} on {on}, got {tuple(t.shape)} {t.dtype} on {t.device}")
    at = [None if t is None else t.data_ptr() for t in (x, routed)] + [t.data_ptr() for t, *_ in wanted]
    if code := lib.settle6(rank, (ct.c_void_p * 4)(*peers), (ct.c_void_p * len(at))(*at), wait, stream()):
        raise RuntimeError(f"v41late6 failed with CUDA {code}")
    if on.type == "cuda" and torch.cuda.is_current_stream_capturing():
        _witness("experts, sent before it" if x is None else "attention" if routed is None else "experts")
    return out, late
