# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_EXL3_SEND6: a round's experts end in one launch that sums them and sends the sum to the other cards.

Served, three launches stand between the experts' products and the numbers on their way: EXL3's sum of a row's routes,
the native routes' sum added to it, and the first step of settle6, which adds the shared expert and writes to the four
mailboxes. exl3_send.so does the three in one, with their sums in their order: the same bytes in the mailboxes. The
settle6 that follows only receives (v41slims_sent.so). Experts that lie in four parts have a launch of their own for it
(exl3_split_send.so, VLLM_V41_EXL3_SPLIT_SEND).
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from . import decode, held, parts
from .mixed import Mixed, NativeExperts, WholeNative
from .parts import Parts
from .runtime import Experts, Workspace, check

ROWS, TOP, H = 6, 6, 5120


def _library(work: Workspace) -> ctypes.CDLL:
    library = decode.select(work.lib, ROWS)
    p, i = ctypes.c_void_p, ctypes.c_int
    library.exl3_products.argtypes = [p] * 9 + [i, i]
    library.exl3_send.argtypes = [p, ctypes.POINTER(p), i, p, p, p, p, i, p, p, p]
    library.exl3_products.restype = library.exl3_send.restype = i
    return library


def products(exl3: Experts | Parts, x: Tensor, ids: Tensor, weights: Tensor) -> None:
    """``exl3.forward`` but for its last launch: the scratch keeps every route's row."""
    work = exl3.workspace
    check(x, ids, weights, work.device)
    stream = torch.cuda.current_stream(work.device).cuda_stream
    given = (x.data_ptr(), ids.data_ptr(), work.scratch.data_ptr())
    if isinstance(exl3, Parts):
        status = parts.sending(work.lib).exl3_split_products(stream, *exl3.bank, *given)
    else:
        bank = (t.data_ptr() for t in (exl3.tr, exl3.scales, exl3.off, exl3.bits, exl3.local))
        status = held.entry(_library(work), "exl3_products", exl3.scales)(stream, *bank, *given, work.capacity, len(x))
    if status:
        raise RuntimeError(f"{decode.SEND}: the products' launch failed with status {status}")


@dataclass(frozen=True, slots=True)
class Unsent:
    """A layer's routes, multiplied and joined on the caller's stream, not yet summed."""

    work: Workspace
    exl3: Experts | Parts | None
    native: NativeExperts | None
    ids: Tensor
    weights: Tensor

    def send(self, boxes: Sequence[int], rank: int, shared: Tensor) -> None:
        """Its settle6, with x None, has to be the next launch on these mailboxes."""
        if len(set(boxes)) != 4 or not all(boxes) or any(b % 16 for b in boxes) or not 0 <= rank < 4:
            raise ValueError(f"{decode.SEND}: four different aligned mailboxes and a rank of four")
        if shared.shape != (ROWS, H) or shared.dtype != torch.float16 or shared.device != self.work.device or not shared.is_contiguous() or shared.data_ptr() % 16:
            raise ValueError(f"{decode.SEND}: the shared expert's rows are {tuple(shared.shape)} {shared.dtype} on {shared.device}")
        bank: tuple[int | None, ...] = (None, None) if self.exl3 is None else (self.work.scratch.data_ptr(), self.exl3.scales.data_ptr())
        native = (None, None, 0) if self.native is None else (self.native.work.wide.data_ptr(), self.native.set.slot, self.native.set.count)
        stream = torch.cuda.current_stream(self.work.device).cuda_stream
        if isinstance(self.exl3, Parts):
            send, bank = parts.sending(self.work.lib).exl3_split_send, (*bank, len(self.exl3.blocks))
        elif self.exl3 is None:
            send = _library(self.work).exl3_send
        else:
            send = held.entry(_library(self.work), "exl3_send", self.exl3.scales)
        status = send(
            stream, (ctypes.c_void_p * 4)(*boxes), rank, *bank, *native, self.ids.data_ptr(), self.weights.data_ptr(), shared.data_ptr()
        )
        if status:
            raise RuntimeError(f"{decode.SEND}: the sum's launch failed with status {status}")


def takes(moe: Experts | Parts | Mixed | WholeNative) -> bool:
    """Whether this layer leaves its sum to the launch that sends it. One whose EXL3 experts lie in four parts does so only with
    VLLM_V41_EXL3_SPLIT_SEND; without it the layer sums for itself and its settle6 sends. All four cards of a board have a layer in the same form,
    so they choose alike."""
    return decode.sends() and (decode.sends_parts() or not isinstance(moe.exl3 if isinstance(moe, Mixed) else moe, Parts))


def start(moe: Experts | Parts | Mixed | WholeNative, x: Tensor, ids: Tensor, weights: Tensor) -> Unsent:
    """``moe.forward`` of a round's six rows but for the sums."""
    if len(x) != ROWS:
        raise ValueError(f"{decode.SEND} takes a round's six rows, got {len(x)}")
    if isinstance(moe, (Experts, Parts)):
        products(moe, x, ids, weights)
        return Unsent(moe.workspace, moe, None, ids, weights)
    if isinstance(moe, Mixed):
        moe.multiply(x, ids, lambda: products(moe.exl3, x, ids, weights))
        return Unsent(moe.exl3.workspace, moe.exl3, moe.native, ids, weights)
    check(x, ids, weights, moe.native.work.device)
    moe.native.rows(x, ids, *moe.native.work.buffers(len(x)))
    return Unsent(moe.native.work.work, None, moe.native, ids, weights)
