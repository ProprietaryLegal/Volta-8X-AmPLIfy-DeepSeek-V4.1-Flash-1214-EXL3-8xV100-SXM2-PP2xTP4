# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_PROMPT_KEYS: the drafter's keys of a prompt's last rows, by the one matrix a round's keys already use.

Before the first guesses the drafter needs the keys of the 128 rows behind them. They came from the model's two
projections in FP8, through a kernel whose few blocks walk 15,360 inputs one after the other: 3.96 ms for the first 128
rows and 6.2 ms for the 192 before them (a turn of about 900 rows), where the weights are read in a
tenth of one. VLLM_V41_TAIL6 has the two projections merged in one matrix a draft layer. Here that matrix is unpacked to
FP16 for the moment (45 MiB), cuBLAS multiplies the three taps by it, and one launch does the rest
(kernels/v41keys/keys.cu). Every card makes every row; nothing passes between the cards.

Then nothing reads the FP8 projections any more, and ``build`` gives their 82 MiB a card back.

Only the drafter's guesses depend on it, and the target checks each guess (tail6.py says what that means).
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

import torch
from torch import Tensor, nn

from vllm.logger import init_logger
from vllm.models.deepseek_v41 import draft_gemv, fixed_blas, multi_rows
from vllm.models.deepseek_v41.tail6 import KEY, LAYERS, TAPS, WIDTH, Tail6, _at, _stream

logger = init_logger(__name__)
KNOB: Final = "VLLM_V41_PROMPT_KEYS"
MOST_ROWS: Final = 4096
TRIAL_ROWS: Final = 320  # what a prompt's end keeps on the servers so far (draft_context.keep_rows)
OUTPUTS: Final = LAYERS * KEY
_LIBRARY: Final = Path(__file__).parents[2] / "model_executor" / "kernels" / "v41keys.so"
_P, _I, _L = ct.c_void_p, ct.c_int, ct.c_int64
Multiply = Callable[[Tensor, Tensor, Tensor], None]  # x [rows, k], w [n, k], both FP16; out [rows, n] FP32


class _Unpack(ct.Structure):
    _fields_ = [("code", _P), ("out", _P)]


class _Finish(ct.Structure):
    _fields_ = [
        ("sums", _P * TAPS), ("unit", _P), ("norm", _P * LAYERS), ("positions", _P), ("slot", _P * LAYERS), ("rope", _P),
        ("cache", _P * LAYERS), ("stride", _L * LAYERS), ("length", _L), ("block", _I * LAYERS), ("rows", _I), ("wide", _I),
    ]  # fmt: skip


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    for name, kind in (("unpack", _Unpack), ("finish", _Finish)):
        getattr(lib, f"keys_{name}").argtypes = [ct.POINTER(kind), _P]
    return lib


class PromptKeys:
    """One card's side, over the matrices and tables ``tail`` holds."""

    def __init__(self, lib: ct.CDLL, tail: Tail6, multiply: Multiply = fixed_blas.sums, stream: Callable[[], int | None] = _stream) -> None:
        self.lib, self.tail, self.multiply, self.stream = lib, tail, multiply, stream

    def _launch(self, name: str, args: ct.Structure) -> None:
        code = getattr(self.lib, f"keys_{name}")(ct.byref(args), self.stream())
        if code:
            raise RuntimeError(f"{KNOB}: {name} failed with CUDA {code}")

    def matrix(self) -> Tensor:
        """[TAPS, OUTPUTS, WIDTH] FP16: the merged codes as whole numbers."""
        out = torch.empty(TAPS, OUTPUTS, WIDTH, dtype=torch.float16, device=self.tail.device)
        self._launch("unpack", _Unpack(self.tail.code, out.data_ptr()))
        return out

    def store(self, taps: Sequence[Tensor], positions: Tensor, slots: Sequence[Tensor] | None, caches: Sequence[Tensor]) -> None:
        """The keys of these rows, each in its slot; a negative slot: no key. ``slots`` None: a trial run, which writes nothing."""
        n, on, tail = positions.numel(), self.tail.device, self.tail
        if not 0 < n <= MOST_ROWS or len(taps) != TAPS or (slots is not None and not len(slots) == LAYERS == len(caches)):
            raise ValueError(f"{KNOB}: {n} rows, {len(taps)} taps, {len(caches)} caches")
        for cache in caches if slots is not None else ():
            if cache.ndim != 3 or cache.shape[2] != KEY or cache.stride(1) != KEY or cache.dtype != torch.float16 or cache.device != on:
                raise ValueError(f"{KNOB}: a draft cache of {tuple(cache.shape)} {cache.dtype} on {cache.device}")
        for tap in taps:
            _at(tap, (n, WIDTH), torch.float16, on, 16)
        matrix, sums = self.matrix(), torch.empty(TAPS, n, OUTPUTS, dtype=torch.float32, device=on)
        for tap, w, out in zip(taps, matrix, sums):
            self.multiply(tap, w, out)
        args = _Finish(
            sums=(_P * TAPS)(*(s.data_ptr() for s in sums)), unit=tail.unit, norm=tail.norm, positions=_at(positions, (n,), (torch.int32, torch.int64), on),
            rope=tail.turns, length=tail.length, rows=n, wide=positions.dtype == torch.int64,
        )  # fmt: skip
        if slots is not None:
            args.slot = (_P * LAYERS)(*(_at(s, (n,), torch.int64, on) for s in slots))
            args.cache = (_P * LAYERS)(*(c.data_ptr() for c in caches))
            args.stride, args.block = (_L * LAYERS)(*(c.stride(0) for c in caches)), (_I * LAYERS)(*(c.shape[1] for c in caches))
        self._launch("finish", args)

    def trial(self, rows: int) -> None:
        """A run without slots, at start: the same launches and the same memory, no key."""
        on = self.tail.device
        self.store([torch.zeros(rows, WIDTH, dtype=torch.float16, device=on)] * TAPS, torch.zeros(rows, dtype=torch.int32, device=on), None, [])


def _let_go(linear: nn.Module) -> int:
    """Whoever multiplies by this matrix from now on finds no weight."""
    if draft_gemv.GEMV2:
        draft_gemv.drop_counters(linear.weight)
    freed = linear.weight.numel() + linear.weight_scale_inv.numel()
    del linear.weight, linear.weight_scale_inv
    return freed


def build(model: nn.Module, library: Path = _LIBRARY) -> PromptKeys:
    """Once per worker of the last stage, behind tail6.build; the drafter's chain has its own form of wkv."""
    if model.tail is None or model.chain is None:
        raise ValueError(f"{KNOB} needs VLLM_V41_TAIL6 and VLLM_V41_DRAFT_CHAIN")
    if multi_rows.ENABLED:  # a group's rows still go through the two projections
        raise ValueError(f"{KNOB} does not go with VLLM_V41_MULTI_ROWS")
    if hashlib.sha256(library.read_bytes()).hexdigest() != library.with_suffix(".sha256").read_text().split()[0]:
        raise RuntimeError(f"{KNOB} library digest mismatch at {library}")
    keys = PromptKeys(load(library), model.tail)
    freed = sum(_let_go(m) for m in (model.main_proj, *(layer.attn.wkv for layer in model.layers)))
    torch.cuda.empty_cache()
    logger.info("%s=1 active: a prompt's keys from the round's matrix, %d MiB of FP8 projections given back", KNOB, freed >> 20)
    return keys
