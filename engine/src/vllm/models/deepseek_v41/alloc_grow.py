# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_ALLOC_GROW: a prompt's working memory from one stretch that grows.

Without a release at every chunk (VLLM_V41_EMPTY_CACHE_TOKENS=8192, 7 % of a
long read) PyTorch keeps every piece of card memory it once asked the driver
for. A later request that fits none of them asks for one more, and a card of
the first stage rose by 652 MiB in one read that no chat and
no kernel needed. In an expandable segment free neighbours join up and the
stretch grows by pages, so that memory stays near what a chunk really uses.

Turned on at the end of warm-up and not from the start: memory of this kind
cannot be shared between processes the way the four cards' buffers are, and
NCCL and the graphs rely on the buffers of captured collectives lying in one
piece. All of those exist by then and keep their addresses. Whatever is made
after this call must not be shared or captured.

VLLM_V41_LOAD_GROW: the weights as well. PyTorch gives a tensor of 10 MiB or
more a piece of its own, rounded up to 2 MiB, and packs smaller ones into
pieces of 20 MiB: after loading, some 250 MiB of a card lay idle between the
weights, in holes too small for any prompt. In a stretch
they lie end to end. The setting is taken back when loading ends, for the
buffers of the reasons above. A weight that another card opens must leave the
stretch first (``leave_stretch``); one that does not is refused by CUDA when it
is shared, so a forgotten one ends the launch.

VLLM_V41_SLOT_GRAPHS_SHARE (v41_multi_seq) uses ``claim_workspace``.

Only addresses differ, no value does.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

import torch

from vllm import envs
from vllm.logger import init_logger

KNOB = "VLLM_V41_ALLOC_GROW"
SETTING = "expandable_segments:True"
LOAD_KNOB = "VLLM_V41_LOAD_GROW"
PIECES = "expandable_segments:False"  # PyTorch's own way

_loading = False


def refuse_other_settings(environ: Mapping[str, str]) -> None:
    """A setting made at run time puts every one it leaves out back to its default."""
    for name in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        if environ.get(name):
            raise ValueError(f"{KNOB}=1 takes over PyTorch's allocator settings: unset {name}")


def apply(device: torch.device, rank: str) -> bool:
    """End of warm-up on one worker, before the card limit is measured."""
    if not envs.VLLM_V41_ALLOC_GROW:
        return False
    refuse_other_settings(os.environ)
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_reserved(device)
    torch.cuda.empty_cache()
    after = torch.cuda.memory_reserved(device)
    torch._C._accelerator_setAllocatorSettings(SETTING)
    init_logger(__name__).info(
        "%s=1 active (%s): %d MiB of free pieces given back, %d MiB stay; a prompt's memory now grows in one stretch",
        KNOB,
        rank,
        (before - after) >> 20,
        after >> 20,
    )
    return True


@contextmanager
def loading(device: torch.device, rank: str) -> Iterator[None]:
    """Around everything that puts weights on the card."""
    global _loading
    if not envs.VLLM_V41_ALLOC_GROW:
        # What is left free in the stretch is of use only to memory that may lie there.
        raise ValueError(f"{LOAD_KNOB}=1 requires {KNOB}=1")
    refuse_other_settings(os.environ)
    torch._C._accelerator_setAllocatorSettings(SETTING)
    _loading = True
    try:
        yield
    finally:
        _loading = False
        torch._C._accelerator_setAllocatorSettings(PIECES)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    held, used = torch.cuda.memory_reserved(device), torch.cuda.memory_allocated(device)
    init_logger(__name__).info(
        "%s=1 active (%s): the weights lie in one stretch, %d MiB held, %d MiB used", LOAD_KNOB, rank, held >> 20, used >> 20
    )


def claim_workspace(stream: torch.cuda.Stream) -> int:
    """Lets cuBLAS take its workspace for ``stream``, on which nothing has multiplied yet, and
    returns by how much the card's memory grew. PyTorch asks for 8.1 MiB and would take a piece
    of 20 for them; it takes this free one instead, the smallest that keeps its own size. The
    workspace itself stays as large as it is: cuBLAS chooses its programs by it."""
    device = stream.device
    before = torch.cuda.memory_reserved(device)
    with torch.cuda.stream(stream):
        piece = torch.empty(10 << 20, dtype=torch.uint8, device=device)
        del piece
        one = torch.ones((8, 8), device=device)
        torch.mm(one, one)
    return torch.cuda.memory_reserved(device) - before


def leave_stretch(parameter: torch.Tensor) -> None:
    """Moves a weight, once, to where another process can open it: outside the stretch."""
    if not envs.VLLM_V41_LOAD_GROW or getattr(parameter, "_v41_in_one_piece", False):
        return
    torch._C._accelerator_setAllocatorSettings(PIECES)
    try:
        parameter.data = parameter.data.clone()
    finally:
        if _loading:
            torch._C._accelerator_setAllocatorSettings(SETTING)
    parameter._v41_in_one_piece = True
    torch.cuda.synchronize()  # another card may read it as soon as it knows where it lies
