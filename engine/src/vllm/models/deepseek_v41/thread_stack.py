# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_THREAD_STACK: what a card keeps for the stacks of its threads.

A CUDA context holds a stack for every thread its card can run, 163,840 on a V100, and starts at
1,024 bytes each: 160 MiB, half of what a bare context takes. Of the
31,000 programs a worker could launch none is unknown to its compiler, and none of those that serve
asks for more than 168 bytes, but for NCCL's own, which ask for up to 832
(read from the programs themselves). With the switch a worker starts at the bytes
given. CUDA raises the limit by itself, for good, when a program is launched that needs more; the
line at the end of warm-up says where it stands.

So a number under NCCL's is taken only where no step runs an NCCL program. Else the first one, in
the middle of serving, would take the memory back after the card's limit was worked out without it.

A stack holds nothing between two programs: no value changes.
"""

from __future__ import annotations

import ctypes

import torch

from vllm import envs
from vllm.logger import init_logger

KNOB = "VLLM_V41_THREAD_STACK"
OWN = 1024  # CUDA's own start
NCCL = 832  # what the largest program of NCCL 2.27.5 asks for
_STACK = 0  # CU_LIMIT_STACK_SIZE

logger = init_logger(__name__)


def _cuda(name: str, *arguments: object) -> None:
    if status := getattr(ctypes.CDLL("libcuda.so.1"), name)(*arguments):
        raise RuntimeError(f"{KNOB}: {name} failed with CUDA {status}")


def limit() -> int:
    """Bytes of stack a thread of the current context."""
    value = ctypes.c_size_t()
    _cuda("cuCtxGetLimit", ctypes.byref(value), _STACK)
    return value.value


def _wanted() -> int | None:
    """The bytes asked for, None where the switch is not set; refused where they could not last."""
    wanted = envs.VLLM_V41_THREAD_STACK
    if wanted is None:
        return None
    if not 0 <= wanted <= OWN:
        raise ValueError(f"{KNOB}={wanted}: expected 0 to {OWN} bytes")
    if wanted < NCCL and not (envs.VLLM_V41_BOARD == "1" and envs.VLLM_V41_PP_NO_NCCL):
        raise ValueError(
            f"{KNOB}={wanted}: NCCL's programs ask for up to {NCCL} bytes a thread; fewer only with "
            "VLLM_V41_BOARD=1 and VLLM_V41_PP_NO_NCCL=1, where no step runs one"
        )
    return wanted


def lower(device: torch.device) -> None:
    """Once a worker, right after it has chosen its card. Waits for what runs on it."""
    wanted = _wanted()
    if wanted is None:
        return
    torch.cuda.synchronize(device)  # makes the context, if nothing has yet
    free = torch.cuda.mem_get_info(device)[0]
    _cuda("cuCtxSetLimit", _STACK, ctypes.c_size_t(wanted))
    given = (torch.cuda.mem_get_info(device)[0] - free) >> 20
    logger.info("%s=%d active: stacks of %d bytes a thread, %d MiB given back", KNOB, wanted, limit(), given)


def tell(rank: str) -> None:
    """End of warm-up: whether a program has raised it."""
    if envs.VLLM_V41_THREAD_STACK is not None:
        logger.info("%s: %d bytes a thread after warm-up (%s)", KNOB, limit(), rank)
