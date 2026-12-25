# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bound Engram's gather materializations without changing its full-row GEMM.

Adapted from squibloads, 1CatAI/1Cat-vLLM issue #1342 (2026-11-02),
model.py:210 at the issue's cited main 4d57473db. The gather copies bits and
the gate has independent row programs. Explicitly release each projection
before the next gather: assignment alone keeps the prior block live while
the next right-hand side allocates its two materializations.
"""

from __future__ import annotations

import torch
from torch._subclasses.fake_tensor import FakeTensor

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.model_executor.layers.deepseek_v41_engram import apply_engram_gate

logger = init_logger(__name__)
_logged_split = False


def gather_and_gate(
    local: torch.Tensor,
    residual: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    block_rows: int,
) -> torch.Tensor:
    """One full-row projection, then gather and gate contiguous row blocks.

    Zero selects the reference path. Negative configuration is an error,
    never a silent reference selection. Callers retain the local projection
    until every row has been consumed on the current stream.
    """
    global _logged_split
    if block_rows < 0:
        raise ValueError("Engram gather block rows must be nonnegative")
    rows = residual.shape[0]
    if local.shape[0] != rows:
        raise ValueError("Engram local projection and residual row counts differ")
    if block_rows == 0 or rows <= block_rows:
        projected = tensor_model_parallel_all_gather(local, dim=-1)
        return apply_engram_gate(
            residual, projected, q_weight, k_weight, valid_tokens, inplace=True
        )
    for start in range(0, rows, block_rows):
        end = min(start + block_rows, rows)
        projected = tensor_model_parallel_all_gather(local[start:end], dim=-1)
        apply_engram_gate(
            residual[start:end],
            projected,
            q_weight,
            k_weight,
            None if valid_tokens is None else valid_tokens[start:end],
            inplace=True,
        )
        if (
            not _logged_split
            and not torch.compiler.is_compiling()
            and not isinstance(local, FakeTensor)
        ):
            logger.info("V4.1 N1 Engram row-block gather executed")
            _logged_split = True
        del projected
    return residual
