# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ATTN_LANE: the packed attention of a prompt chunk or a turn, two launches a slice (v41pf25_attn.so).

Between the query projection and the output projection today's way has sixteen launches on a chunk: the queries' turn,
the ids of their keys, scores, soft-max and values of four slices, and the turn back with its rounding; a turn's last
rows have their keys gathered as FP16 first. Its scores and values unpack every key into shared memory, read it back
from there and hand each chain of additions on from warp to warp. Here a lane owns a key, unpacks it in registers and
feeds the tensor cores from them, and a chain stays in one warp. The first launch turns the queries as it loads them,
the second makes the soft-max, turns its sums back and rounds them. Same additions in the same order, so the same bits.

One row left over by the passes of 64 is another matter: for a single row cuBLAS takes a kernel that adds in another
order. That row keeps today's way.

The answer is written over the query: a slice's queries are read by its first launch only, its answers written by its
second.

The switch's value is a slice's length in 1,024 rows. Measured at 4,092 rows on one V100 at 200 W: without the switch 4.36 ms and
63 MB of scratch, 1: 2.94 ms and 42 MB, 2: 2.81 ms and 84 MB, 4: 2.72 ms and 168 MB. About 900 rows: 1.16 and 0.62 ms.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Final

import torch
from torch import Tensor

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor import kernels
from vllm.models.deepseek_v41 import prefill_fused_attn as fused
from vllm.models.deepseek_v41.astra_rope import inverse_qdq
from vllm.models.deepseek_v41.attn_fuse import FUSE_ATTN_PREP
from vllm.models.deepseek_v41.step_rope import STEP_COLS, STEP_ROWS, turn

if TYPE_CHECKING:
    from vllm.models.deepseek_v41.kv_store import V41PackedKV

logger = init_logger(__name__)

KNOB: Final = "VLLM_V41_ATTN_LANE"
MIN_ROWS: Final = fused.MIN_TOKENS  # under it a step takes another way today, too
MAX_ROWS: Final = STEP_ROWS
SLICE: Final = 1024 * (envs.VLLM_V41_ATTN_LANE or 1)  # queries of a launch; their scores take 40 KB each
HEADS, WINDOW, PICKED, RING, PACKED = 16, 128, 512, 256, 288
_LIBRARY: Final = Path(kernels.__file__).with_name("v41pf25_attn.so")


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.v41pf25_attend.argtypes = [ct.c_void_p] * 11 + [ct.c_int] * 5 + [ct.c_void_p]
    lib.v41pf25_attend.restype = ct.c_int
    return lib


@cache
def _library() -> ct.CDLL:
    if hashlib.sha256(_LIBRARY.read_bytes()).hexdigest() != _LIBRARY.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"{KNOB}: {_LIBRARY} is not the library its .sha256 names")
    return load(_LIBRARY)


@cache
def _witness() -> None:
    logger.info("%s=%d ran", KNOB, envs.VLLM_V41_ATTN_LANE)


def prepare() -> None:
    """At boot: the settings whose bytes it makes, and its library."""
    needs = {
        "VLLM_V41_STEP_ROPE=1": envs.VLLM_V41_STEP_ROPE,
        "VLLM_V41_FUSE_ATTN_PREP=1": FUSE_ATTN_PREP,
        f"{fused.KNOB}=1": fused.ENABLED,
        "VLLM_V41_PREFILL_FUSED_MODE=3": fused.MODE == 3,
    }
    missing = [name for name, there in needs.items() if not there]
    if missing:
        raise ValueError(f"{KNOB} needs {', '.join(missing)}")
    _library()


def attend(
    query: Tensor, positions: Tensor, valid: Tensor, sink: Tensor, angles: Tensor, *,
    ring: Tensor, values: Tensor, ratio: int, topk: Tensor, packed: tuple[V41PackedKV, int],
) -> Tensor:  # fmt: skip
    """query FP16 [rows, 16, 512], not turned yet: the attention's rounded answer, written over it."""
    store, source = packed
    fused.check_store(store, source)
    tokens, hot = len(query), store.hot[source]
    f16, f32 = torch.float16, torch.float32
    wanted = (
        (query, (tokens, HEADS, 512), f16, 16), (angles, (len(angles), STEP_COLS), f32, 16), (ring, (RING, 512), f16, 16), (values, (tokens, 512), f16, 16),
        (hot, (store.hot_rows[source], PACKED), torch.uint8, 16), (positions, (tokens,), torch.int64, 8), (valid, (tokens,), torch.bool, 1),
        (topk, (tokens, PICKED), torch.int32, 4), (sink, (HEADS,), f32, 4),
    )  # fmt: skip
    for t, shape, dtype, align in wanted:
        if t.shape != shape or t.dtype != dtype or t.device != query.device or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"{KNOB} needs {shape} {dtype} in one piece on {query.device}, got {tuple(t.shape)} {t.dtype} on {t.device}")
    if not MIN_ROWS <= tokens <= min(MAX_ROWS, len(angles)) or ratio not in (1, 2) or len(hot) & (len(hot) - 1):
        raise ValueError(f"{KNOB} cannot take {tokens} rows, {len(angles)} rows of angles, ratio {ratio}, {len(hot)} packed rows")
    rows = tokens - (tokens % fused.PASS == 1)
    scores = torch.empty((min(rows, SLICE), HEADS, WINDOW + PICKED), dtype=f32, device=query.device)
    places = (t.data_ptr() for t in (query, angles, ring, values, hot, positions, valid, topk, sink, scores, query))
    code = _library().v41pf25_attend(*places, rows, tokens, len(hot), ratio, SLICE, torch.cuda.current_stream(query.device).cuda_stream)
    if code:
        raise RuntimeError(f"{KNOB}: {tokens} rows failed with CUDA {code}")
    if rows < tokens:
        turn(query[rows:], angles[rows:tokens])
        fused._production_pass(rows, query, positions, valid, sink, ring, values, WINDOW, ratio, topk, packed, query)
        query[rows:] = inverse_qdq(query[rows:], positions[rows:], angles, 2, angles=angles[rows:tokens]).view(1, HEADS, 512)
    _witness()
    return query
