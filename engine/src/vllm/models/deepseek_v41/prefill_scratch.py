# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reuse completed attention output through its subsequent transform phases.

Lifetime design reference: lxe/dsx 60e9870b74509825f2f8de088306d82260f0fd87,
nvidia/src/gpumodel/prefill.rs:329-365 (MIT). No DSX code is copied.
The existing in-place kernels retain their original operations and rounding.
"""

import torch
from torch._subclasses.fake_tensor import FakeTensor

import vllm.envs as envs
from vllm.logger import init_logger

from .quant_rope import apply_rope, attention_qdq

logger = init_logger(__name__)
_logged_reuse = False
_POST_REGISTER = envs.VLLM_V41_ATTN_POST_PREFILL


def reuse_attention_output(
    output: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
    groups: int,
    angles: torch.Tensor | None = None,
) -> torch.Tensor:
    """Consume fresh target attention scratch; caller must own its last use."""
    global _logged_reuse
    if output.ndim != 3 or output.shape[1] * output.shape[2] != groups * 4096:
        raise ValueError("Target prefill attention output has invalid group geometry")
    if _POST_REGISTER and output.shape[0] > 8 and groups == 2:
        from .astra_rope import inverse_qdq

        result = inverse_qdq(
            output, positions, table, groups, inplace=True, angles=angles
        )
    else:
        rotated = apply_rope(output, positions, table, inverse=True, inplace=True)
        result = attention_qdq(rotated.reshape(output.shape[0], groups, 4096), inplace=True)
    if (
        not _logged_reuse
        and not torch.compiler.is_compiling()
        and not isinstance(output, FakeTensor)
    ):
        logger.info("V4.1 N2 attention scratch reuse executed")
        _logged_reuse = True
    return result
