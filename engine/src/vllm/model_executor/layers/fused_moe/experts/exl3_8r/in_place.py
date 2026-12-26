# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_EXL3_SUM_IN_PLACE: a prompt's shared experts are added into the routed ones' output, not into a third tensor.

``all_reduce_sum2`` sums both parts and the four cards at once where the engine's own small sum takes them. A larger step is summed on
the card first, ``a + b``, while both parts are still held: 36 MiB more at 3,675 rows, and there the first board ran out of memory. The routed experts' output is a tensor of their own that nobody reads again. FP16 addition is the same in
either order, and the sum over the cards is the one it was, so every word stays.

VLLM_V41_EXL3_SHARED_LAST: of such a step the shared experts run behind the routed ones, not before them, and their output lies at the
beginning of the experts' scratch, which nobody uses between the routed experts' last launch and the next layer's first. So neither the
routed experts' buffers nor the sum find a second tensor of the step's size: at 4,092 rows 40 MiB less at both moments. The launches are
the same ones in another order; the two kinds do not read each other's output.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)
SWITCH = "VLLM_V41_EXL3_SUM_IN_PLACE"
LAST = "VLLM_V41_EXL3_SHARED_LAST"


def _enabled(switch: str = SWITCH) -> bool:
    if (value := os.environ.get(switch, "0")) not in ("0", "1"):
        raise ValueError(f"{switch} must be 0 or 1, got {value!r}")
    return value == "1"


ON = _enabled()
SHARED_LAST = _enabled(LAST)
if SHARED_LAST and not ON:
    raise ValueError(f"{LAST}=1 requires {SWITCH}=1: its output lies in the scratch only until the sum")
_place: torch.Tensor | None = None


def takes(method: object, shared: torch.Tensor, routed: torch.Tensor) -> bool:
    """Whether ``routed`` may take ``shared``: an EXL3 layer's prompt step that ``all_reduce_sum2`` would sum on this card first."""
    if not ON or getattr(method, "exl3_moe", None) is None or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
        return False
    from vllm.distributed import get_tp_group

    small = get_tp_group().device_communicator.ca_comm
    return small is None or not small.should_custom_ar(shared)


def shared_last(method: object, x: torch.Tensor) -> bool:
    """Whether the shared experts of a step with these inputs wait for the routed ones: where the sum that follows is made in place."""
    return SHARED_LAST and takes(method, x, x)


@contextmanager
def scratch(method: object, x: torch.Tensor) -> Iterator[None]:
    """Around the shared experts, behind the routed ones: their output, as large as ``x``, has its place in the scratch."""
    global _place
    whole = method.exl3_moe.scratch
    if x.dtype != torch.float16 or x.ndim != 2 or x.nbytes > whole.numel():
        raise ValueError(f"{LAST}: an output like {x.dtype} {tuple(x.shape)} does not fit the scratch of {whole.numel()} bytes")
    _place = whole[: x.nbytes].view(torch.float16).view(x.shape)
    try:
        yield
    finally:
        _place = None


def place(shape: tuple[int, int]) -> torch.Tensor | None:
    """For whoever makes the shared experts' output: where it goes, or None for a tensor of its own."""
    if _place is None:
        return None
    if tuple(_place.shape) != shape:
        raise RuntimeError(f"{LAST}: the place is {tuple(_place.shape)}, the output {shape}")
    logger.info_once("%s=1: a prompt's shared experts run behind the routed ones, into the scratch", LAST)
    return _place
