# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_INDEX_PUSH: a prompt chunk's index scores go to the card that needs them.

With VLLM_V41_INDEX_ROWS each of the four cards picks the keys of a quarter of
a block's rows, yet the sum of the four cards' scores still brought every card
all rows. Here the scorer writes each row's partial scores into the inbox of
the card that picks that row's keys, and that card adds the four partials in
the order today's sum uses (v41pf23_index.cu), so its rows hold the same bits.

One block's room is enough: between two blocks the four cards gather the keys
they picked, and no card can finish that before all four have added theirs.
"check" also runs today's sum on every block and stops at the first other bit.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Final

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from .v41_index_long import IndexLong
    from .v41_index_packed import IndexPacked
    from .v41_index_place import IndexPlace

logger = init_logger(__name__)

KNOB: Final = "VLLM_V41_INDEX_PUSH"
WAIT_SECONDS: Final = 120
MIN_ROWS: Final = 256
MAX_ROWS: Final = 1024
MIN_KEYS: Final = 8192
MAX_KEYS: Final = 131072  # exclusive
_CLOCK_HZ: Final = 1_530_000_000
_LIBRARY: Final = Path(__file__).with_name("v41pf23_index.so")


class IndexPush:
    """One card's side; the four boxes live as long as the process."""

    def __init__(self, rank: int, boxes: list[int], largest_sum: int, check: bool, library: Path = _LIBRARY, variant: int = 1) -> None:
        lib, p, i = ct.CDLL(str(library)), ct.c_void_p, ct.c_int
        self._push, self._take = lib.v41pf23_push, lib.v41pf23_take
        self._push.argtypes = [p, i, ct.c_uint32, p, p, p, i, i, i, i, p]
        self._take.argtypes = [p, i, ct.c_uint32, p, i, i, i, ct.c_int64, p, p]
        self.rank, self.largest_sum, self.check, self.variant = rank, largest_sum, check, variant
        self.boxes = (p * 4)(*boxes)
        # Named device: the model is built inside a cuda device context, where a tensor is born on the card and cannot be pinned.
        self.status = torch.zeros(1, dtype=torch.int32, device="cpu").pin_memory()
        self.call = 0
        self.long: IndexLong | None = None  # VLLM_V41_INDEX_LONG: past MAX_KEYS
        self.packed: IndexPacked | None = None  # VLLM_V41_INDEX_PACKED: keys as uint8 [keys, 68]
        self.place: IndexPlace | None = None  # VLLM_V41_INDEX_PLACE: each card scores a quarter of the keys

    @staticmethod
    def box_bytes(library: Path = _LIBRARY) -> int:
        lib = ct.CDLL(str(library))
        lib.v41pf23_box_bytes.restype = ct.c_int64
        return lib.v41pf23_box_bytes()

    def takes(self, rows: int, width: int, tile: int) -> bool:
        return (
            MIN_ROWS <= rows <= MAX_ROWS
            and rows % 4 == 0
            and MIN_KEYS <= width < MAX_KEYS
            and width % 2 == 0
            and rows * width <= (32 << 20)
            and tile % 4 == 0
            # today's tiles go through the engine's own sum only below this size
            and min(tile, rows) * width * 2 < self.largest_sum
        )

    def next_call(self) -> int:
        late = int(self.status[0])
        if late:
            raise RuntimeError(f"{KNOB}: a card waited over {WAIT_SECONDS} s in block {late}")
        self.call += 1
        return self.call

    def own_scores(self, q: Tensor, weights: Tensor, keys: Tensor, live: int, tile: int) -> Tensor:
        """The finished scores [rows / 4, keys] of this card's quarter of the block."""
        rows, width = q.shape[0], keys.shape[0]
        self.next_call()
        stream = torch.cuda.current_stream(q.device).cuda_stream
        if keys.dtype == torch.uint8:
            self.packed.push(self, self.call, q, weights, keys, live)
        elif code := self._push(
            self.boxes, self.rank, self.call, q.data_ptr(), weights.data_ptr(), keys.data_ptr(), rows, width, live, self.variant, stream
        ):
            raise RuntimeError(f"{KNOB}: scores of {rows} rows, {width} keys failed with CUDA {code}")
        out = torch.empty(rows // 4, width, dtype=torch.float16, device=q.device)
        self.take(out, rows, width, tile)
        return out

    def take(self, out: Tensor, rows: int, width: int, tile: int) -> None:
        """out [rows / 4, width]: the sums of what the four cards have pushed in this call."""
        code = self._take(
            self.boxes[self.rank], self.rank, self.call, out.data_ptr(), rows, width, tile,
            WAIT_SECONDS * _CLOCK_HZ, self.status.data_ptr(), torch.cuda.current_stream(out.device).cuda_stream,
        )
        if code:
            raise RuntimeError(f"{KNOB}: sum of {rows} rows, {width} keys failed with CUDA {code}")

    def compare(self, mine: Tensor, today: Callable[[], Tensor]) -> None:
        """VLLM_V41_INDEX_PUSH=check: today's sum of the same block, every word."""
        want = today()[self.rank * len(mine) : (self.rank + 1) * len(mine)]
        wrong = int((mine.view(torch.int16) != want.contiguous().view(torch.int16)).sum())
        if wrong:
            raise RuntimeError(f"{KNOB}=check: {wrong} of {mine.numel()} scores differ from today's sum")
        if self.call % 64 == 1:
            logger.info("%s=check: block %d compared, 0 words differ", KNOB, self.call)


_ACTIVE: IndexPush | None = None


def active() -> IndexPush | None:
    return _ACTIVE


def start(group, device: torch.device) -> None:
    """Make the boxes. Collective: the packed store of every card of a stage calls it once, at start."""
    global _ACTIVE
    if envs.VLLM_V41_INDEX_PUSH == "0":
        if envs.VLLM_V41_INDEX_LONG != "0":
            raise ValueError("VLLM_V41_INDEX_LONG needs VLLM_V41_INDEX_PUSH")
        if envs.VLLM_V41_INDEX_TWO:
            raise ValueError("VLLM_V41_INDEX_TWO needs VLLM_V41_INDEX_PUSH")
        if envs.VLLM_V41_INDEX_PACKED:
            raise ValueError("VLLM_V41_INDEX_PACKED needs VLLM_V41_INDEX_PUSH")
        if envs.VLLM_V41_INDEX_PLACE != "0":
            raise ValueError("VLLM_V41_INDEX_PLACE needs VLLM_V41_INDEX_PUSH")
        return
    if envs.VLLM_V41_INDEX_TWO and envs.VLLM_V41_INDEX_LONG == "0":
        raise ValueError("VLLM_V41_INDEX_TWO needs VLLM_V41_INDEX_LONG, whose blocks and take it uses")
    if _ACTIVE is not None:
        return
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
    from vllm.model_executor.layers.quantization.gguf_shared_prefill import _DeviceView

    ca = getattr(group.device_communicator, "ca_comm", None)
    if group.world_size != 4 or ca is None or ca.disabled or not ca.fully_connected:
        raise RuntimeError(f"{KNOB} needs TP4 and a fully connected custom all-reduce")
    if not envs.VLLM_V41_INDEX_ROWS or envs.VLLM_V41_INDEX_OVERLAP == "1":
        raise ValueError(f"{KNOB} needs VLLM_V41_INDEX_ROWS=1 and VLLM_V41_INDEX_OVERLAP=0")
    if torch.cuda.get_device_capability(device) != (7, 0):
        raise RuntimeError(f"{KNOB} requires sm_70")
    expected = _LIBRARY.with_suffix(".sha256").read_text().split()[0]
    if hashlib.sha256(_LIBRARY.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"{KNOB} library digest mismatch at {_LIBRARY}")
    size = IndexPush.box_bytes()
    boxes = [int(b) for b in CustomAllreduce.create_shared_buffer(size, group.cpu_group)]
    torch.as_tensor(_DeviceView(boxes[group.rank_in_group], (size,), "|u1"), device=device).zero_()
    torch.accelerator.synchronize(device)
    group.barrier()  # nobody writes into a box that is still being cleared
    _ACTIVE = IndexPush(
        group.rank_in_group, boxes, ca.capabilities.dispatch_max_size, check=envs.VLLM_V41_INDEX_PUSH == "check"
    )
    logger.info("%s=%s active (rank %d, box %d MiB)", KNOB, envs.VLLM_V41_INDEX_PUSH, group.rank_in_group, size >> 20)
    if envs.VLLM_V41_INDEX_LONG != "0":
        from .v41_index_long import attach

        attach(_ACTIVE, group, check=envs.VLLM_V41_INDEX_LONG == "check", two=envs.VLLM_V41_INDEX_TWO)
    if envs.VLLM_V41_INDEX_PACKED:
        from .v41_index_packed import attach as attach_packed

        attach_packed(_ACTIVE)
    if envs.VLLM_V41_INDEX_PLACE != "0":
        from .v41_index_place import attach as attach_place

        attach_place(_ACTIVE, check=envs.VLLM_V41_INDEX_PLACE == "check")
