# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_WORKER_CORE: each worker's main thread, the one that launches the kernels, stays on a processor core of its own.

Worker k gets the first hardware thread of the k-th core the server may use. The core's second thread, and every moment the worker
does not need its own, stay free for the engine, the front end and the workers' other threads, which run wherever Linux puts them.
A machine with fewer cores than workers is refused when the workers start: two launching threads would share a core.

The place is taken when the warm-up is over. A thread started later by the main thread would inherit its one core, so a pool that
starts its thread at its first job takes ``anywhere`` as its initializer.
"""

import os
from pathlib import Path

from vllm.logger import init_logger

logger = init_logger(__name__)

SWITCH = "VLLM_V41_WORKER_CORE"
TOPOLOGY = Path("/sys/devices/system/cpu")
# Where this process's threads may run, once its main thread has its core.
_free: set[int] | None = None


def _threads(text: str) -> set[int]:
    """The kernel's list form: "0,12" or "0-1"."""
    found: set[int] = set()
    for part in text.strip().split(","):
        first, _, last = part.partition("-")
        found.update(range(int(first), int(last or first) + 1))
    return found


def cores(allowed: set[int]) -> list[int]:
    """The first allowed hardware thread of every core, in order."""
    return sorted(
        {
            min(
                allowed
                & _threads(
                    (TOPOLOGY / f"cpu{cpu}/topology/thread_siblings_list").read_text()
                )
            )
            for cpu in allowed
        }
    )


def core_of(rank: int, workers: int) -> int:
    places = cores(os.sched_getaffinity(0))
    if workers > len(places):
        raise ValueError(
            f"{SWITCH}=1 needs a core for each worker: {workers} workers, "
            f"{len(places)} cores"
        )
    return places[rank]


def settle(rank: int, workers: int) -> None:
    """Called by the worker's main thread. Its other threads are not moved."""
    global _free
    if _free is not None:
        raise RuntimeError(f"{SWITCH}: this worker has its core already")
    place = core_of(rank, workers)
    _free = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {place})
    logger.info(
        "%s: worker %d of %d launches from hardware thread %d; its other threads run on %d",
        SWITCH, rank, workers, place, len(_free),
    )  # fmt: skip


def anywhere() -> None:
    """For a thread that starts late: not on the main thread's core alone."""
    if _free is not None:
        os.sched_setaffinity(0, _free)
