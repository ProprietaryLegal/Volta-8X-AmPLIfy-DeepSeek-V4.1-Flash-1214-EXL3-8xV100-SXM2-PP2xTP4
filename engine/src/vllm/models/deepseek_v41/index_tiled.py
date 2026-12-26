# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_INDEX_TILED: register-tiled decode index scorer (v41idx.so).

Replaces torch.ops.v41k.index_scores_decode (the decode branch of
attention_ops.select_packed_positions) with v41idx.index_scores_tiled:

  - a persistent grid (<= 2 CTAs per SM) over the live 64-key blocks only,
    instead of capacity / 32 CTAs that mostly read positions and exit
    (25.6 / 48.9 us per call at short context);
  - each thread owns one token x all heads x 4 keys, so a shared-memory load
    feeds 8-16 FMAs instead of 0.5 (497 / 1061 us per call at 300K keys).

Numerics: BITWISE. Every (row, key) dot product is the reference's single
fmaf chain over d = 0..127 on the same values (keys rounded to fp16 first),
and the relu / fp16 weight product / head-sum epilogue is the reference's.

  VLLM_V41_INDEX_TILED=0  off (default): this module is never imported.
  VLLM_V41_INDEX_TILED=1  on: decode index scores come from v41idx.so.
  VLLM_V41_INDEX_TILED_LIB  the .so; default benchmarks/deepseek_v41/v41idx/
                        build/v41idx.so beside VLLM_V41K_LIB's v41k directory.

Fail fast: with the knob on, the library loads at import (a missing .so
raises OSError at boot) and a call the kernel does not take (heads other than
4 or 8, more than 64 rows) raises; nothing falls back silently. The knobs are
read with os.getenv so envs.py stays untouched.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from .kv_store import V41IndexBank

logger = init_logger(__name__)

_KNOB = os.getenv("VLLM_V41_INDEX_TILED", "0")
if _KNOB not in ("0", "1"):
    raise ValueError(f"VLLM_V41_INDEX_TILED must be 0 or 1, got {_KNOB!r}")
HEADS = (4, 8)
MAX_ROWS = 64
_STATE: dict = {"active": False}


def library_path() -> str:
    explicit = os.getenv("VLLM_V41_INDEX_TILED_LIB")
    if explicit:
        return explicit
    v41k = os.getenv("VLLM_V41K_LIB")
    if v41k:
        # .../benchmarks/deepseek_v41/<v41k dir>/build/v41k.so -> .../deepseek_v41
        root = os.path.dirname(os.path.dirname(os.path.dirname(v41k)))
    else:
        root = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "..",
            "..",
            "benchmarks",
            "deepseek_v41",
        )
    return os.path.join(root, "v41idx", "build", "v41idx.so")


def load() -> str:
    path = library_path()
    torch.ops.load_library(path)  # raises OSError when the .so is missing
    if not hasattr(torch.ops.v41idx, "index_scores_tiled"):
        raise RuntimeError(f"VLLM_V41_INDEX_TILED=1: {path} has no v41idx ops")
    logger.info("V4.1 indexer: v41idx library loaded from %s", path)
    return path


if _KNOB == "1":
    LIBRARY = load()


def scores(out, q, w, keys, positions, heads, ratio):
    """out[t, n] for n < (positions[T - 1] + 1) // ratio, bitwise as
    torch.ops.v41k.index_scores_decode(out, q, w, keys, positions, heads,
    ratio)."""
    if heads not in HEADS or out.shape[0] * heads > MAX_ROWS:
        raise ValueError(
            "VLLM_V41_INDEX_TILED=1: the tiled scorer takes 4 or 8 index heads "
            f"per rank and at most {MAX_ROWS} rows; got heads={heads}, "
            f"tokens={out.shape[0]}"
        )
    if _TC:
        _tc_scores(out, q, w, keys, positions, heads, ratio)
        return
    if not _STATE["active"]:
        _STATE["active"] = True
        logger.info(
            "V4.1 indexer: v41idx tiled decode scorer active (heads %d)", heads
        )
    torch.ops.v41idx.index_scores_tiled(out, q, w, keys, positions, heads, ratio)


# --- VLLM_V41_INDEX_TC: the decode index scores from the tensor cores (v41idx3.so), bitwise the scores above ---
#
#   VLLM_V41_INDEX_TC=0   off (default): nothing below runs; v41idx3.so is not looked for, not loaded.
#   VLLM_V41_INDEX_TC=1   on (needs VLLM_V41_INDEX_TILED=1 and eight index heads per rank): `scores` calls
#                         torch.ops.v41idx3.index_scores_tc. Its dot products are four-product tensor-core adds; a
#                         guard in the kernel passes a (token, key) cell only where neither that add nor the serving
#                         chain can round (then both are the real sum), and recomputes by the serving chain every
#                         head it does not pass. The proof, host tests and the one-card run (2,048 generated cases and a
#                         127,677-token read's own operands bitwise) belong to the source of v41idx3.
#   VLLM_V41_INDEX_TC_LIB the .so; default v41idx3/build/v41idx3.so beside v41idx's folder.
#   VLLM_V41_INDEX_TC_STATS  seconds between two readings of the kernel's counters (default 30; 0: at every eager
#                         indexer call). The kernel counts in card memory: calls, cells written, cells its first
#                         look did not pass, heads recomputed by the serving chain. A decode step is a graph replay
#                         and runs no Python, so the counters are READ where Python runs: at an eager indexer call
#                         (a prompt step of any request; never inside a graph capture). One line a reading,
#                         only when a counter moved. Nothing is read when the worker stops: the counts of the last
#                         decode steps show at the next request's first prompt step.
#   VLLM_V41_TC_BEHIND=1  the reading does not wait for the card (off by default). A reading makes the host wait until
#                         the card has done all that was launched. In a turn the second board's host launches while the first board still
#                         computes; the first index search of a turn, 30 s after the last reading, held it until Y's rows
#                         were there: 292 ms, and then the card waited for the host (measured).
#                         With the switch the card writes the counters to host memory in its own time, and a later
#                         indexer call prints them.
_SCORE6 = envs.VLLM_V41_SCORE6
_TC_KNOB = "VLLM_V41_INDEX_TC"
_TC_VALUE = os.getenv(_TC_KNOB, "0")
if _TC_VALUE not in ("0", "1"):
    raise ValueError(f"{_TC_KNOB} must be 0 or 1, got {_TC_VALUE!r}")
_TC = _TC_VALUE == "1"
_TC_BEHIND = envs.VLLM_V41_TC_BEHIND
_TC_STATE: dict = {"counters": None, "read_at": 0.0, "last": None}


@dataclass(frozen=True)
class _Written:
    """The counters as they stood behind the card's work at one moment, on their way to host memory."""

    values: torch.Tensor
    done: torch.cuda.Event | None  # None: they were never on a card

    @classmethod
    def ask(cls, counters: torch.Tensor) -> _Written:
        values = torch.empty_like(counters, device="cpu", pin_memory=counters.is_cuda)
        values.copy_(counters, non_blocking=True)
        return cls(values, torch.cuda.current_stream().record_event() if counters.is_cuda else None)

    def arrived(self) -> bool:
        return self.done is None or self.done.query()


_written: _Written | None = None


def tc_library_path() -> str:
    explicit = os.getenv("VLLM_V41_INDEX_TC_LIB")
    if explicit:
        return explicit
    # .../deepseek_v41/v41idx/build/v41idx.so -> .../deepseek_v41/v41idx3/build/v41idx3.so
    root = os.path.dirname(os.path.dirname(os.path.dirname(library_path())))
    return os.path.join(root, "v41idx3", "build", "v41idx3.so")


def tc_stats_seconds() -> float:
    value = os.getenv("VLLM_V41_INDEX_TC_STATS", "30")
    if not value.isdecimal():
        raise ValueError(f"VLLM_V41_INDEX_TC_STATS must be a number of seconds, got {value!r}")
    return float(value)


def tc_report(force: bool = False) -> None:
    """Read the kernel's counters and print them if one moved. Called where Python runs in the indexer (an eager
    call); does nothing inside a graph capture, before the scorer's first call, or sooner than the interval."""
    counters = _TC_STATE["counters"]
    if counters is None:
        return
    if counters.is_cuda and torch.cuda.is_current_stream_capturing():
        return
    if _TC_BEHIND and not force:
        _tc_report_behind(counters)
        return
    now = time.monotonic()
    if not force and now - _TC_STATE["read_at"] < _TC_SECONDS:
        return
    _TC_STATE["read_at"] = now
    _tc_print(counters.tolist())


def _tc_report_behind(counters: torch.Tensor) -> None:
    global _written
    if _written is not None:
        if not _written.arrived():
            return
        logger.info_once("VLLM_V41_TC_BEHIND=1 ran: counters read without waiting for the card", scope="process", key="VLLM_V41_TC_BEHIND")
        values, _written = _written.values.tolist(), None
        _tc_print(values)
    now = time.monotonic()
    if now - _TC_STATE["read_at"] >= _TC_SECONDS:
        _TC_STATE["read_at"] = now
        _written = _Written.ask(counters)


def _tc_print(values: list[int]) -> None:
    if values != _TC_STATE["last"]:
        _TC_STATE["last"] = values
        logger.info(
            "V4.1 indexer: v41idx3 counters: %d calls, %d cells, %d cells over the first look's limit, %d heads "
            "recomputed by the serving chain.",
            values[2], values[3], values[0], values[1],
        )


def _tc_counters(out: torch.Tensor, heads: int) -> torch.Tensor:
    if heads != 8:
        raise ValueError(f"{_TC_KNOB}=1: the tensor-core scorer takes eight index heads per rank; got {heads}")
    counters = _TC_STATE["counters"]
    if counters is None:
        if out.is_cuda and torch.cuda.is_current_stream_capturing():
            # The counters must not come from a graph's own memory pool: a replay would write over them.
            raise RuntimeError(f"{_TC_KNOB}=1: the scorer's first call is inside a graph capture")
        counters = torch.zeros(4, dtype=torch.int64, device=out.device)
        _TC_STATE["counters"] = counters
        _TC_STATE["read_at"] = time.monotonic()
        logger.info(
            "V4.1 indexer: v41idx3 tensor-core decode scorer active (heads %d); its counters are read at eager "
            "indexer calls, at most every %d s.",
            heads, int(_TC_SECONDS),
        )
    elif counters.device != out.device:
        raise RuntimeError(f"{_TC_KNOB}=1: one worker, one card: the counters are on {counters.device}, this call on {out.device}")
    else:
        tc_report()
    return counters


def push6(
    bank: V41IndexBank,
    q: torch.Tensor,
    w: torch.Tensor,
    keys: torch.Tensor,
    positions: torch.Tensor,
    ratio: int,
) -> torch.Tensor:
    """Six-row TP4 partials and live results in this store's IPC bank."""
    counts = _tc_counters(bank.result6, q.shape[1])
    torch.ops.v41decode.score_push6(
        bank.own, *bank.pointers, bank.rank, bank.epochs, bank.width,
        q.reshape(48, 128).contiguous(), w.reshape(48).contiguous(),
        keys, positions.long(), ratio, counts,
    )
    if torch.cuda.is_current_stream_capturing():
        logger.info_once("V4.1 graph captured SCORE_PUSH6", scope="process")
    return bank.result6[:, : keys.shape[0]]


def own6(
    bank: V41IndexBank,
    q: torch.Tensor,
    w: torch.Tensor,
    keys: torch.Tensor,
    positions: torch.Tensor,
    valid: torch.Tensor,
    ratio: int,
) -> torch.Tensor:
    """VLLM_V41_INDEX_OWN6: push6 and the choice of the best 512 places, each card a quarter of the places. [6, 512]."""
    from vllm.model_executor.kernels.v41index_bind import TOP, search6

    if bank.own6 is None:
        raise RuntimeError("VLLM_V41_INDEX_OWN6: this store has no mailbox")
    out = torch.empty(6, TOP, dtype=torch.int32, device=q.device)
    search6(
        bank.own6, bank.rank, bank.width, q.reshape(48, 128).contiguous(), w.reshape(48).contiguous(),
        keys, positions.long(), valid, ratio, _tc_counters(out, q.shape[1]), out,
        seek=envs.VLLM_V41_SEEK6, best=envs.VLLM_V41_BEST6,
    )  # fmt: skip
    return out


def _tc_scores(out, q, w, keys, positions, heads, ratio) -> None:
    counters = _tc_counters(out, heads)
    if (
        _SCORE6
        and out.shape[0] == 6
        and 0 < keys.shape[0] <= 524289
        and keys.shape[0] <= out.shape[1] <= 524296
        and ratio in (1, 2)
    ):
        from vllm.model_executor.kernels import v41astra

        v41astra.load()
        torch.ops.v41astra.score6(out, q, w, keys, positions, ratio, counters)
        return
    torch.ops.v41idx3.index_scores_tc(out, q, w, keys, positions, heads, ratio, 0, counters)


if _TC:
    if _KNOB != "1":
        raise ValueError(f"{_TC_KNOB}=1 needs VLLM_V41_INDEX_TILED=1")
    _TC_SECONDS = tc_stats_seconds()
    _TC_LIBRARY = tc_library_path()
    torch.ops.load_library(_TC_LIBRARY)  # raises OSError when the .so is missing
    if not hasattr(torch.ops.v41idx3, "index_scores_tc"):
        raise RuntimeError(f"{_TC_KNOB}=1: {_TC_LIBRARY} has no v41idx3 ops")
    logger.info("V4.1 indexer: v41idx3 library loaded from %s", _TC_LIBRARY)
