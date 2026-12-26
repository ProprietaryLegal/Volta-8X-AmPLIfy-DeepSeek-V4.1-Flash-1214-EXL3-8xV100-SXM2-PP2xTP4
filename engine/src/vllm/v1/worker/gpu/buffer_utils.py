# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Protocol

import numpy as np
import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import is_uva_available
from vllm.utils.torch_utils import (
    PIN_MEMORY,
    async_tensor_h2d,
    get_accelerator_view_from_cpu_tensor,
)

logger = init_logger(__name__)

# How many buffers a UVA buffer pool starts with. It should cover the engine
# batches in flight; a pool that needs more gains them.
_DEFAULT_MAX_CONCURRENCY = 2


def set_default_max_concurrency(n: int) -> None:
    global _DEFAULT_MAX_CONCURRENCY
    _DEFAULT_MAX_CONCURRENCY = max(2, n)


def async_copy_to_gpu(
    x: torch.Tensor | np.ndarray,
    out: torch.Tensor | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    assert x.is_cpu

    if out is None:
        assert device is not None
        out = torch.empty_like(x, device=device)

    # Copy directly to GPU — explicit pin_memory() causes sporadic stalls
    # under high concurrency due to CUDA driver contention. The driver
    # handles the transfer efficiently without manual pinning.
    return out.copy_(x, non_blocking=True)


class CardMark(Protocol):
    """A place in a card's queue of work (``torch.cuda.Event``)."""

    def query(self) -> bool:
        """The card has passed it."""
        ...


class UvaBuffer:
    def __init__(self, size: int | Sequence[int], dtype: torch.dtype):
        if not is_uva_available():
            raise RuntimeError("UVA is not available")
        self.cpu = torch.zeros(size, dtype=dtype, device="cpu", pin_memory=True)
        self.np = self.cpu.numpy()
        self.uva = get_accelerator_view_from_cpu_tensor(self.cpu)

    def mark(self) -> CardMark:
        """Behind everything launched so far on the current stream."""
        mark = torch.cuda.Event()
        mark.record()
        return mark


@dataclass(frozen=True)
class _InUse:
    """A buffer kernels were given to read, until the card has passed ``until``."""

    buffer: UvaBuffer
    until: CardMark


class UvaBufferPool:
    """Host buffers that kernels read in place. The host writes the next one
    while the card may not have run the kernels of the ones before, so a
    buffer is written again only when the card has passed them. Every buffer
    is in one of three states:

    - free: in ``_free``; the host may write it;
    - handed out: ``_handed_out``, the last one written; kernels that read it
      may still be launched;
    - in use: in ``_in_use``, oldest first; no further kernel gets it, and it
      is free again when the card reaches the mark behind the last one that did.

    With none free the pool gains a buffer. The kernels are launched on the
    stream that is current when their buffer is retired."""

    def __init__(
        self,
        size: int | Sequence[int],
        dtype: torch.dtype,
        max_concurrency: int | None = None,
    ):
        if max_concurrency is None:
            max_concurrency = _DEFAULT_MAX_CONCURRENCY
        self.size = size
        self.dtype = dtype
        # How many buffers there are. The first number is only a start.
        self.max_concurrency = max_concurrency

        self._free = deque(UvaBuffer(size, dtype) for _ in range(max_concurrency))
        self._handed_out: UvaBuffer | None = None
        self._in_use: deque[_InUse] = deque()

    def retire(self) -> None:
        """Every kernel that reads the last buffer has been launched."""
        if self._handed_out is not None:
            self._in_use.append(_InUse(self._handed_out, self._handed_out.mark()))
            self._handed_out = None

    def _take(self) -> UvaBuffer:
        # A mark that cannot be asked raises: a buffer is never reused on a guess.
        while self._in_use and self._in_use[0].until.query():
            self._free.append(self._in_use.popleft().buffer)
        if self._free:
            return self._free.popleft()
        buffer = UvaBuffer(self.size, self.dtype)
        self.max_concurrency += 1
        logger.info(
            "host buffer pool %s %s grew to %d buffers (%.3f MiB): the card had "
            "not read the others yet",
            self.size,
            self.dtype,
            self.max_concurrency,
            self.max_concurrency * buffer.cpu.numel() * buffer.cpu.itemsize / 2**20,
        )
        return buffer

    def copy_to_uva(self, x: torch.Tensor | np.ndarray | list) -> torch.Tensor:
        self.retire()
        buf = self._take()
        # CPU-to-CPU copy
        dst = buf.cpu if isinstance(x, torch.Tensor) else buf.np
        n = len(x)
        dst[:n] = x
        self._handed_out = buf
        return buf.uva[:n]

    def holding(self, x: np.ndarray) -> torch.Tensor | None:
        """The buffer handed out last, if it holds these very bytes already.
        It is not retired, so nobody writes it and further kernels may read it."""
        buf = self._handed_out
        if buf is None or buf.np[: len(x)].tobytes() != x.tobytes():
            return None
        return buf.uva[: len(x)]

    def copy_to_gpu(
        self,
        x: torch.Tensor | np.ndarray,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        uva = self.copy_to_uva(x)
        # CPU-to-GPU copy
        return uva.clone() if out is None else out.copy_(uva, non_blocking=True)


class UvaBackedTensor:
    def __init__(
        self,
        size: int | Sequence[int],
        dtype: torch.dtype,
        max_concurrency: int | None = None,
    ):
        self.dtype = dtype

        # Source of truth
        self.cpu = torch.zeros(size, dtype=dtype, device="cpu", pin_memory=False)
        self.np = self.cpu.numpy()

        # Buffers for concurrency
        self.pool = UvaBufferPool(size, dtype, max_concurrency)
        self.keep, self.kept = envs.VLLM_V41_SAME_BUFFER, False
        self.gpu = self.pool.copy_to_uva(self.np)

    def copy_to_uva(self, n: int | None = None) -> torch.Tensor:
        source = self.np[:n] if n is not None else self.np
        held = self.pool.holding(source) if self.keep else None
        if held is not None:
            if not self.kept:
                self.kept = True
                logger.info_once(
                    "VLLM_V41_SAME_BUFFER ran: a table that did not change keeps its host buffer"
                )
            self.gpu = held
            return held
        # CPU-to-CPU copy
        self.gpu = self.pool.copy_to_uva(source)
        return self.gpu


class StagedWriteTensor:
    def __init__(
        self,
        size: int | Sequence[int],
        dtype: torch.dtype,
        device: torch.device,
        max_concurrency: int | None = None,
        uva_instead_of_gpu: bool = False,
    ):
        if max_concurrency is None:
            max_concurrency = _DEFAULT_MAX_CONCURRENCY
        supported_dtypes = [torch.int32, torch.int64, torch.float32]
        if dtype not in supported_dtypes:
            raise ValueError(
                f"Unsupported dtype {dtype}: should be one of {supported_dtypes}"
            )
        self.num_rows = size if isinstance(size, int) else size[0]
        self.dtype = dtype
        self.device = device
        self.max_concurrency = max_concurrency

        if not uva_instead_of_gpu:
            # Create a GPU tensor (default)
            self.gpu = torch.zeros(size, dtype=dtype, device=device)
        else:
            # For a large but not-frequently-accessed tensor, we can use UVA instead of
            # GPU to save GPU memory
            self._uva_buf = UvaBuffer(size, dtype)
            self.gpu = self._uva_buf.uva

        self._staged_write_indices: list[int] = []
        self._staged_write_starts: list[int] = []
        self._staged_write_contents: list[int | float] = []
        self._staged_write_cu_lens: list[int] = []
        self._staged_write_arrays: list[np.ndarray] = []

        new_buffer = partial(UvaBufferPool, max_concurrency=max_concurrency)

        self.write_indices = new_buffer(self.num_rows, dtype=torch.int32)
        self.write_starts = new_buffer(self.num_rows, dtype=torch.int32)
        self.write_cu_lens = new_buffer(self.num_rows, dtype=torch.int32)

    def get_cpu_view(self) -> torch.Tensor:
        """Return the host view when this tensor is backed by mapped memory."""
        if not hasattr(self, "_uva_buf"):
            raise RuntimeError("This StagedWriteTensor is not UVA-backed")
        return self._uva_buf.cpu

    def stage_write(
        self, index: int, start: int, x: Iterable[int] | Iterable[float]
    ) -> None:
        assert index >= 0
        assert start >= 0
        if isinstance(x, np.ndarray):
            self._stage_array(index, start, x)
            return
        if not x:
            return
        self._staged_write_indices.append(index)
        self._staged_write_starts.append(start)
        self._staged_write_contents.extend(x)
        self._staged_write_cu_lens.append(len(self._staged_write_contents))

    def _stage_array(self, index: int, start: int, x: np.ndarray) -> None:
        """A row's contents as one array (VLLM_V41_TOKEN_I32). Between two
        apply_write calls a tensor takes arrays or lists, never both."""
        if self._staged_write_contents:
            raise RuntimeError("StagedWriteTensor: an array after list contents")
        if torch.from_numpy(x[:0].copy()).dtype != self.dtype or x.ndim != 1:
            raise ValueError(f"StagedWriteTensor: {x.dtype} {x.shape} for {self.dtype}")
        if len(x) == 0:
            return
        self._staged_write_indices.append(index)
        self._staged_write_starts.append(start)
        self._staged_write_arrays.append(x)
        done = self._staged_write_cu_lens[-1] if self._staged_write_cu_lens else 0
        self._staged_write_cu_lens.append(done + len(x))

    def stage_write_elem(self, index: int, x: int) -> None:
        assert index >= 0
        self._staged_write_indices.append(index)
        self._staged_write_starts.append(0)
        self._staged_write_contents.append(x)
        self._staged_write_cu_lens.append(len(self._staged_write_contents))

    def apply_write(self) -> None:
        n = len(self._staged_write_indices)
        if n == 0:
            return

        indices_uva = self.write_indices.copy_to_uva(self._staged_write_indices)
        starts_uva = self.write_starts.copy_to_uva(self._staged_write_starts)
        cu_lens_uva = self.write_cu_lens.copy_to_uva(self._staged_write_cu_lens)

        # Special handling for write_contents
        if self._staged_write_arrays:
            if self._staged_write_contents:
                raise RuntimeError("StagedWriteTensor: list contents after an array")
            pinned = torch.empty(self._staged_write_cu_lens[-1], dtype=self.dtype, pin_memory=PIN_MEMORY)
            np.concatenate(self._staged_write_arrays, out=pinned.numpy())
            write_contents = pinned.to(device=self.device, non_blocking=True)
        else:
            write_contents = async_tensor_h2d(
                self._staged_write_contents, self.dtype, self.device
            )

        # Write diffs to the GPU buffer
        _apply_write_kernel[(n,)](
            self.gpu,
            self.gpu.stride(0),
            indices_uva,
            starts_uva,
            write_contents,
            cu_lens_uva,
            BLOCK_SIZE=1024,
        )
        # That kernel was the only one to read them.
        for pool in (self.write_indices, self.write_starts, self.write_cu_lens):
            pool.retire()
        # Clear the staged writes
        self.clear_staged_writes()

    def clear_staged_writes(self) -> None:
        self._staged_write_indices.clear()
        self._staged_write_starts.clear()
        self._staged_write_contents.clear()
        self._staged_write_cu_lens.clear()
        self._staged_write_arrays.clear()


@triton.jit
def _apply_write_kernel(
    output_ptr,
    output_stride,
    write_indices_ptr,
    write_starts_ptr,
    write_contents_ptr,
    write_cu_lens_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    row_idx = tl.load(write_indices_ptr + pid)
    start_idx = tl.load(write_starts_ptr + pid)

    cu_start = tl.load(write_cu_lens_ptr + pid - 1) if pid > 0 else 0
    cu_end = tl.load(write_cu_lens_ptr + pid)
    content_len = cu_end - cu_start

    for i in range(0, content_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < content_len
        content = tl.load(write_contents_ptr + cu_start + block, mask=mask)
        tl.store(
            output_ptr + row_idx * output_stride + start_idx + block, content, mask=mask
        )
