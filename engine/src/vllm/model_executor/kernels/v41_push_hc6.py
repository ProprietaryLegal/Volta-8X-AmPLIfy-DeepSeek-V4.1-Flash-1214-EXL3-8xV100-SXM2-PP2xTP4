# SPDX-License-Identifier: Apache-2.0
"""Capture one SM70 TP4 push and the 1214 six-row HC partials together.

The communicator owns the IPC memory. Only the target model's six-row
graph uses it. Eager warmup, the drafter and stage exits keep their
ordinary reductions. No state is shared with the ordinary push epochs.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from pathlib import Path
from typing import Final

import torch
from torch import Tensor

import vllm.envs as envs
from vllm.model_executor.kernels import v41astra

ROWS: Final = 6
WIDTH: Final = 5120
EXTRA_BYTES: Final = 256 + 2 * 4 * ROWS * WIDTH * 2
ABI: Final = 1
Mix = tuple[Tensor, Tensor, Tensor]
Projection = Tensor | tuple[Tensor, Tensor | None]


def _checked(
    t: Tensor, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> int:
    if (
        t.shape != shape
        or t.dtype != dtype
        or t.device != device
        or not t.is_contiguous()
        or t.data_ptr() % 16
    ):
        raise ValueError(
            f"PUSH_HC6 needs aligned {shape} {dtype} on {device}, "
            f"got {tuple(t.shape)} {t.dtype} stride {t.stride()} on {t.device}"
        )
    return t.data_ptr()


class PushHC6:
    """View of the four IPC suffixes, held for the life of the communicator."""

    def __init__(self, rank: int, buffers: list[int], offset: int) -> None:
        if not (
            len(buffers) == 4
            and len(set(buffers)) == 4
            and 0 <= rank < 4
            and offset % 16 == 0
            and all(p and p % 16 == 0 for p in buffers)
        ):
            raise ValueError("PUSH_HC6 requires four aligned IPC buffers")
        if not (
            envs.VLLM_V41_HC6_PARTS
            and envs.VLLM_V41_HC6_FINISH
            and envs.VLLM_V41_HC_FUSED == "1"
        ):
            raise ValueError("PUSH_HC6 requires HC_FUSED, HC6_PARTS and HC6_FINISH")
        path = Path(__file__).with_name("v41_push_hc6_sm70.so")
        expected = path.with_suffix(".sha256").read_text().split()[0]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"PUSH_HC6 library digest mismatch at {path}")
        self.rank = rank
        self.peers = tuple(p + offset for p in buffers)
        self.device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_capability(self.device) != (7, 0):
            raise RuntimeError("PUSH_HC6 requires sm_70")
        library = ct.CDLL(str(path))
        init = library.v41_hc6_init
        init.argtypes = [ct.c_void_p, ct.c_size_t]
        init.restype = ct.c_int
        code = init(self.peers[rank], EXTRA_BYTES)
        if code:
            raise RuntimeError(f"PUSH_HC6 initialization failed with CUDA {code}")
        self.launch = library.v41_hc6_push
        self.launch.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 17
        self.launch.restype = ct.c_int
        self.announced = False

    def transition(
        self,
        residual: Tensor,
        projection: Projection,
        post: Tensor,
        comb: Tensor,
        collapse: Tensor,
        norm: Tensor,
        fn: Tensor,
        scale: Tensor,
        base: Tensor,
    ) -> tuple[Tensor, Mix]:
        if isinstance(projection, tuple):
            routed, shared = projection
            if shared is None:
                raise ValueError("PUSH_HC6 requires separate shared and routed outputs")
            x, other = shared, routed
        else:
            x, other = projection, None
        device = self.device
        sample_shape = (ROWS, WIDTH)
        if not torch.cuda.is_current_stream_capturing():
            raise RuntimeError("PUSH_HC6 outside target graph capture")
        v41astra.load()
        y = torch.empty_like(x)
        cbuf = torch.empty(sample_shape, dtype=torch.float32, device=device)
        dots = torch.empty((ROWS, 20, 24), dtype=torch.float32, device=device)
        sq = torch.empty((ROWS, 20), dtype=torch.float32, device=device)
        csq = torch.empty_like(sq)
        code = self.launch(
            ABI,
            self.rank,
            *self.peers,
            _checked(x, sample_shape, torch.float16, device),
            None
            if other is None
            else _checked(other, sample_shape, torch.float16, device),
            _checked(residual, (ROWS, 4, WIDTH), torch.float32, device),
            _checked(post, (ROWS, 4), torch.float32, device),
            _checked(comb, (ROWS, 4, 4), torch.float32, device),
            _checked(fn, (24, 4 * WIDTH), torch.float32, device),
            _checked(collapse, (ROWS, 4), torch.float32, device),
            y.data_ptr(),
            cbuf.data_ptr(),
            dots.data_ptr(),
            sq.data_ptr(),
            csq.data_ptr(),
            torch.cuda.current_stream(device).cuda_stream,
        )
        if code:
            raise RuntimeError(f"PUSH_HC6 launch failed with CUDA {code}")
        if not self.announced:
            print(f"VLLM_V41_PUSH_HC6=1 captured rank {self.rank}", flush=True)
            self.announced = True
        result = torch.empty_like(y)
        pre = torch.empty_like(collapse)
        post_next = torch.empty_like(post)
        comb_next = torch.empty_like(comb)
        torch.ops.v41astra.hc6_finish(
            residual,
            y,
            post,
            comb,
            dots,
            sq,
            csq,
            cbuf,
            norm,
            result,
            scale,
            base,
            pre,
            post_next,
            comb_next,
        )
        return result, (pre, post_next, comb_next)


def owner() -> PushHC6:
    from vllm.distributed import get_tp_group

    communicator = get_tp_group().device_communicator.ca_comm
    state = getattr(communicator, "push_hc6", None)
    if not isinstance(state, PushHC6) or communicator.disabled:
        raise RuntimeError("PUSH_HC6 requires a live SM70 four-card push communicator")
    return state
