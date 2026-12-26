# SPDX-License-Identifier: Apache-2.0
"""A target layer's halves for the six rows of a round, in one launch of little program (v41slims.so).

After the experts it stands for v41dk23's settle6, after the attention for v41_push_hc6 and v41astra's
hc6_finish: the same bytes, one program of 24 KB where there were three of 80. EXL3's experts add a row's
routes themselves, before any rounding: then the finished sum comes in place of the 36 rows and their weights.
With VLLM_V41_EXL3_SEND6 their last launch has also sent this card's part (exl3_8r/send6.py): then x is None, and the
launch, from v41slims_sent.so, only receives.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from vllm.logger import init_logger

logger = init_logger(__name__)
ROWS, TOP, WIDTH, CHUNKS, MIX = 6, 6, 5120, 20, 24


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.slim_settle6.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p), ct.c_void_p]
    lib.slim_settle6.restype = ct.c_int
    return lib


@cache
def _library() -> ct.CDLL:
    from vllm.model_executor.layers.fused_moe.experts.exl3_8r import decode

    # One program for both halves of a layer, so that a unit keeps one.
    path = Path(__file__).with_name("v41slims_sent.so" if decode.sends() else "v41slims.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41slims digest mismatch at {path}")
    return load(path)


@cache
def _witness(half: str) -> None:
    logger.info("VLLM_V41_SLIM_SETTLE6=1 captured on SM70: the half after the %s", half)


def settle6(
    peers: Sequence[int], rank: int, x: Tensor | None, routes: tuple[Tensor, Tensor] | Tensor | None, residual: Tensor, post: Tensor, comb: Tensor,
    fn: Tensor, collapse: Tensor, norm: Tensor, scale: Tensor, base: Tensor, out: Tensor, pre: Tensor, post_next: Tensor,
    comb_next: Tensor, sums: Tensor, arrived: Tensor,
) -> None:  # fmt: skip
    """x: the attention's projection, or the shared expert beside `routes`: a round's 36 routed rows and their weights, or their sum [6, 5120].
    None: the launch before this one has sent this card's part."""
    from vllm.model_executor.layers.fused_moe.experts.exl3_8r import decode

    device = residual.device
    if x is None and (routes is not None or not decode.sends()):
        raise ValueError("v41slims: a part that is sent already needs VLLM_V41_EXL3_SEND6 and no routes")
    f16, f32 = torch.float16, torch.float32
    if not residual.is_cuda or torch.cuda.get_device_capability(device) != (7, 0):
        raise ValueError("v41slims requires SM70")
    if len(peers) != 4 or len(set(peers)) != 4 or not 0 <= rank < 4 or any(not p or p % 16 for p in peers):
        raise ValueError("v41slims: four different aligned mailboxes and a rank of four")
    routed, weights = (routes, None) if routes is None or isinstance(routes, Tensor) else routes
    wanted = (
        (x, (ROWS, WIDTH), f16), (routed, (ROWS if weights is None else ROWS * TOP, WIDTH), f16), (weights, (ROWS, TOP), f32), (residual, (ROWS, 4, WIDTH), f32),
        (post, (ROWS, 4), f32), (comb, (ROWS, 4, 4), f32), (fn, (MIX, 4 * WIDTH), f32), (collapse, (ROWS, 4), f32), (norm, (WIDTH,), f32),
        (scale, (3,), f32), (base, (MIX,), f32), (out, (ROWS, WIDTH), f16), (pre, (ROWS, 4), f32), (post_next, (ROWS, 4), f32),
        (comb_next, (ROWS, 4, 4), f32), (sums, (ROWS, CHUNKS, MIX + 2), f32), (arrived, (ROWS // 2,), torch.int32),
    )  # fmt: skip
    for t, shape, dtype in wanted:
        if t is None:
            continue
        if t.shape != shape or t.dtype != dtype or t.device != device or not t.is_contiguous() or t.data_ptr() % 16:
            raise ValueError(f"v41slims requires aligned contiguous {shape} {dtype} on {device}, got {tuple(t.shape)} {t.dtype}")
    with torch.cuda.device(device):
        places = (ct.c_void_p * len(wanted))(*(None if t is None else t.data_ptr() for t, *_ in wanted))
        rc = _library().slim_settle6(rank, (ct.c_void_p * 4)(*peers), places, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"v41slims CUDA error {rc}")
        if torch.cuda.is_current_stream_capturing():
            _witness("experts, sent before it" if x is None else "attention" if routed is None else "experts" if weights is not None else "experts, their sum")
