# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ONE_SPLIT: every launch of a worker that shares its card gets the same split of the on-chip memory.

An SM70 unit divides 128 KB between a kernel's shared memory and its first-level cache, and the driver picks the split a
launch. Two programs on one card, each with a kernel that waits for other cards, can stop each other for good if a launch
that needs another split must wait until the card is empty. One call a worker, before its first launch, asks for the
largest shared part for every launch that names no wish of its own; the wishes this engine names are the largest too.
"""

import ctypes as ct

import torch

from vllm.logger import init_logger
from vllm.models.deepseek_v41.contract import worker_seats

logger = init_logger(__name__)
PREFER_SHARED = 1  # CU_FUNC_CACHE_PREFER_SHARED


def prefer_shared(device: torch.device, driver: ct.CDLL | None = None) -> None:
    """Set it on the current context, read it back, or raise. Nothing may have been launched by this worker yet."""
    driver = driver or ct.CDLL("libcuda.so.1")
    torch.cuda.synchronize(device)  # the card's context exists from here on, and it is the current one
    got = ct.c_int(-1)
    for name, argument in (("cuCtxSetCacheConfig", PREFER_SHARED), ("cuCtxGetCacheConfig", ct.byref(got))):
        if rc := getattr(driver, name)(argument):
            raise RuntimeError(f"VLLM_V41_ONE_SPLIT: {name} returned {rc}")
    if got.value != PREFER_SHARED:
        raise RuntimeError(f"VLLM_V41_ONE_SPLIT: the context answers {got.value}, asked for {PREFER_SHARED}")


def one_split(device: torch.device, rank: int, parallel) -> None:
    """For the worker of this rank: the call if another worker sits on its card, nothing if it is alone there."""
    seats = worker_seats(parallel.pipeline_parallel_size, parallel.tensor_parallel_size)
    if parallel.data_parallel_size != 1 or not any(seat.shared for seat in seats):
        raise ValueError("VLLM_V41_ONE_SPLIT is for a V4.1 layout whose stages share cards")
    if seats[rank].shared:
        prefer_shared(device)
        logger.info("VLLM_V41_ONE_SPLIT: rank %d shares its card, largest shared part for every launch", rank)
