# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_WINDOW_LANE and VLLM_V41_JOINED_SWIGLU: two parts of a prompt step in one launch each (v41winlane.so).

``attend``: the attention of layers 0 and 1. They pick no keys, so ATTN_LANE leaves them out, and a query has its 128 window
keys alone. Layer 0 reads them from the KV manager's pages, 64 rows a pass, four launches a pass; layer 1 from its ring, in
twelve launches. Here a block has one query: it turns it, multiplies it with the keys, makes the soft-max in shared memory,
multiplies the values, turns the answer back and rounds it. Same additions in the same order, so the same bits.

A last pass of 1 to 17 rows is another matter: there cuBLAS takes kernels that add in another order (measured). Those rows
keep today's way.

``swiglu``: the shared expert's SwiGLU on gate and up as their one multiply leaves them, side by side, without two copies.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path
from typing import Final

import torch
from torch import Tensor

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor import kernels
from vllm.models.deepseek_v41 import attention_ops as ops
from vllm.models.deepseek_v41 import prefill_fused_attn as fused
from vllm.models.deepseek_v41.astra_rope import inverse_qdq
from vllm.models.deepseek_v41.attn_fuse import FUSE_ATTN_PREP
from vllm.models.deepseek_v41.step_rope import STEP_COLS, STEP_ROWS, turn

logger = init_logger(__name__)

KNOB: Final = "VLLM_V41_WINDOW_LANE"
JOINED: Final = "VLLM_V41_JOINED_SWIGLU"
ON: Final[bool] = envs.VLLM_V41_WINDOW_LANE
JOINED_ON: Final[bool] = envs.VLLM_V41_JOINED_SWIGLU
MIN_ROWS: Final = fused.PASS
MAX_ROWS: Final = STEP_ROWS
OTHER_ORDER: Final = 17  # a last pass of up to so many rows is added in another order
HEADS, WINDOW, RING, INNER = 16, 128, ops.WINDOW_RING, 576
_LIBRARY: Final = Path(kernels.__file__).with_name("v41winlane.so")


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.v41winlane_attend.argtypes = [ct.c_void_p] * 9 + [ct.c_int] * 4 + [ct.c_void_p]
    lib.v41winlane_swiglu.argtypes = [ct.c_void_p] * 2 + [ct.c_int, ct.c_void_p]
    return lib


@cache
def _library() -> ct.CDLL:
    if hashlib.sha256(_LIBRARY.read_bytes()).hexdigest() != _LIBRARY.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"{KNOB}: {_LIBRARY} is not the library its .sha256 names")
    return load(_LIBRARY)


@cache
def _witness(knob: str) -> None:
    logger.info("%s=1 ran", knob)


def prepare() -> None:
    """At boot: the settings whose bytes ``attend`` makes, and the library."""
    needs = {
        "VLLM_V41_STEP_ROPE=1": envs.VLLM_V41_STEP_ROPE,
        "VLLM_V41_FUSE_ATTN_PREP=1": FUSE_ATTN_PREP,
        f"{fused.KNOB}=1": fused.ENABLED,
        "VLLM_V41_PREFILL_FUSED_MODE=3": fused.MODE == 3,
        "VLLM_V41_ATTN_FUSED=1": ops._ATTN_FUSED,
        "VLLM_V41_FUSED_SPARSE=0": not ops._FUSED_SPARSE,
    }
    missing = [name for name, there in needs.items() if ON and not there]
    if missing:
        raise ValueError(f"{KNOB} needs {', '.join(missing)}")
    _library()


def _given(knob: str, *wanted: tuple[Tensor, tuple[int, ...], torch.dtype, int]) -> None:
    device = wanted[0][0].device
    for t, shape, dtype, align in wanted:
        if t.shape != shape or t.dtype != dtype or t.device != device or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"{knob} needs {shape} {dtype} in one piece on {device}, got {tuple(t.shape)} {t.dtype} on {t.device}")


def _launched(knob: str, rows: int, code: int) -> None:
    if code:
        raise RuntimeError(f"{knob}: {rows} rows failed with CUDA {code}")
    _witness(knob)


def attend(
    query: Tensor, positions: Tensor, valid: Tensor, sink: Tensor, angles: Tensor, *,
    ring: tuple[Tensor, Tensor] | None = None, pages: tuple[Tensor, Tensor, int] | None = None,
) -> Tensor:  # fmt: skip
    """``query`` FP16 [rows, 16, 512], not turned yet: the attention's rounded answer, written over it. The keys: ``ring``, the
    layer's ring and this step's rows; or ``pages``, its paged cache with this step's rows in it, the table, a page's positions."""
    tokens, f16, f32 = len(query), torch.float16, torch.float32
    if (ring is None) == (pages is None):
        raise ValueError(f"{KNOB} reads a ring or a paged cache")
    _given(
        KNOB, (query, (tokens, HEADS, 512), f16, 16), (angles, (len(angles), STEP_COLS), f32, 16), (positions, (tokens,), torch.int64, 8),
        (valid, (tokens,), torch.bool, 1), (sink, (HEADS,), f32, 4),
    )  # fmt: skip
    if not MIN_ROWS <= tokens <= min(MAX_ROWS, len(angles)):
        raise ValueError(f"{KNOB} cannot take {tokens} rows and {len(angles)} rows of angles")
    if ring is not None:
        before, values = ring
        _given(KNOB, (query, query.shape, f16, 16), (before, (RING, 512), f16, 16), (values, (tokens, 512), f16, 16))
        table, page, apart = None, 0, 0
    else:
        before, table, page = pages
        ops._validate_cache(before, table, page, 1)
        apart, rest = divmod(before.stride(0), 512)
        if before.shape[2] != 512 or rest or apart < page or before.data_ptr() % 16 or table.stride(1) != 1:
            raise ValueError(f"{KNOB} cannot read pages {tuple(before.shape)}, {before.stride()} apart")
        values = None
    last = tokens % fused.PASS
    rows = tokens - last if last <= OTHER_ORDER else tokens
    places = (None if t is None else t.data_ptr() for t in (query, angles, before, values, table, positions, valid, sink, query))
    stream = torch.cuda.current_stream(query.device).cuda_stream
    _launched(KNOB, tokens, _library().v41winlane_attend(*places, rows, tokens, page, apart, stream))
    if rows < tokens:
        turn(query[rows:], angles[rows:tokens])
        if ring is not None:
            fused._production_pass(rows, query, positions, valid, sink, before, values, WINDOW, 1, None, None, query)
        else:
            query[rows:] = ops.attend_paged_latents(
                query[rows:], positions[rows:], valid[rows:], before, table, sink, window_block=page
            )
        inverse_qdq(query[rows:], positions[rows:], angles, 2, inplace=True, angles=angles[rows:tokens])
    return query


def swiglu(both: Tensor) -> Tensor:
    """activations.swiglu(gate, up) of FP16 rows [gate 576 | up 576]."""
    rows = len(both)
    _given(JOINED, (both, (rows, 2 * INNER), torch.float16, 8))
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"{JOINED} cannot take {rows} rows")
    out = both.new_empty((rows, INNER))
    _launched(JOINED, rows, _library().v41winlane_swiglu(both.data_ptr(), out.data_ptr(), rows, torch.cuda.current_stream(both.device).cuda_stream))
    return out
