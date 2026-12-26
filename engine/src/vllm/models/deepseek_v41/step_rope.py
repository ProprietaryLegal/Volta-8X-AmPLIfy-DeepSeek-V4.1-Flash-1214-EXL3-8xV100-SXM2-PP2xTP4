# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_STEP_ROPE: a step's rotation angles are computed once, not once a layer.

Past the 16,384 positions of rope_table every rotation computed cos and sin of
its angle in place: in every layer, for every head. From an angle of 105,615 on
(position 105,615 at frequency 1) the V100's cos and sin reduce their argument
the long way, about four times the time. One launch at the start of a step now
writes them for each of the step's rows, by quant_rope._rotate's instructions
on the same FP32 product, so each layer rotates by the same bits as before.

Layout, relied on by other kernels: FP32 [2][STEP_ROWS][64]. First the base
(0: rope_table(), 1: rope_table(compressed=True)), then the ROW of the step,
then cos of the 32 frequencies followed by their sin, as in rope_table.
"""

from typing import Final

import torch

from vllm.triton_utils import tl, triton

STEP_ROWS: Final = 4096
STEP_COLS: Final = 64


@triton.jit
def _row_angles(table, position, LENGTH):
    i = tl.arange(0, 32)
    if position < LENGTH:
        c = tl.load(table + position * 64 + i)
        s = tl.load(table + position * 64 + 32 + i)
    else:
        angle = position.to(tl.float32) * tl.load(table + LENGTH * 64 + i)
        c, s = tl.cos(angle), tl.sin(angle)
    return c, s


@triton.jit
def _step_angles(positions, window, compressed, out, LENGTH, ROWS: tl.constexpr):
    token, base = tl.program_id(0), tl.program_id(1)
    position = tl.load(positions + token).to(tl.int64)
    if base == 0:
        c, s = _row_angles(window, position, LENGTH)
    else:
        c, s = _row_angles(compressed, position, LENGTH)
    to = out + (base * ROWS + token) * 64 + tl.arange(0, 32)
    tl.store(to, c)
    tl.store(to + 32, s)


@triton.jit
def _step_angles_before(positions, window, compressed, out, LENGTH, ROWS: tl.constexpr):
    # _step_angles for the six rows of a round, and in row 6 the position before its first: where the round
    # finishes a pair that the one before it began, the key of both turns by the first of the two.
    token, base = tl.program_id(0), tl.program_id(1)
    position = tl.load(positions + token % 6).to(tl.int64)
    if token == 6:
        position = tl.maximum(position - 1, 0)
    if base == 0:
        c, s = _row_angles(window, position, LENGTH)
    else:
        c, s = _row_angles(compressed, position, LENGTH)
    to = out + (base * ROWS + token) * 64 + tl.arange(0, 32)
    tl.store(to, c)
    tl.store(to + 32, s)


@triton.jit
def _turn(x, angles, HEADS: tl.constexpr, D: tl.constexpr):
    # quant_rope._rotate without its copy of the columns that do not turn: one
    # program turns the last 64 columns of all heads of a row in place.
    token = tl.program_id(0)
    i = tl.arange(0, 32)
    c = tl.load(angles + token * 64 + i)[None, :]
    s = tl.load(angles + token * 64 + 32 + i)[None, :]
    head = tl.arange(0, HEADS)[:, None]
    at = x + (token * HEADS + head) * D + D - 64 + 2 * i[None, :]
    a = tl.load(at).to(tl.float32)
    b = tl.load(at + 1).to(tl.float32)
    tl.store(at, a * c - b * s)
    tl.store(at + 1, a * s + b * c)


class StepRope:
    """The rows of the step in flight. The address holds for the process's life.

    ``before``: a step of six rows also writes row 6, the position before its first (VLLM_V41_KEYS6)."""

    def __init__(self, device: torch.device, before: bool = False, into: torch.Tensor | None = None) -> None:
        self.before = before
        if into is None:
            into = torch.zeros(2, STEP_ROWS, STEP_COLS, dtype=torch.float32, device=device)
        elif into.shape != (2, STEP_ROWS, STEP_COLS) or into.dtype != torch.float32 or into.device != device:
            raise ValueError(f"VLLM_V41_STEP_ROPE cannot write its rows into {tuple(into.shape)} {into.dtype}")
        self.angles = into

    def fill(self, positions: torch.Tensor, window: torch.Tensor, compressed: torch.Tensor) -> torch.Tensor:
        rows = positions.numel()
        if not (
            1 <= rows <= STEP_ROWS
            and positions.ndim == 1
            and positions.is_contiguous()
            and positions.dtype in (torch.int32, torch.int64)
            and positions.device == self.angles.device
        ):
            raise ValueError(f"VLLM_V41_STEP_ROPE takes 1 to {STEP_ROWS} contiguous positions, got {positions.shape}")
        for table in (window, compressed):
            if table.shape != window.shape or table.shape[1] != STEP_COLS or table.dtype != torch.float32:
                raise ValueError("VLLM_V41_STEP_ROPE takes the two FP32 rope tables")
        write, launches = (_step_angles_before, 7) if self.before and rows == 6 else (_step_angles, rows)
        write[(launches, 2)](
            positions, window, compressed, self.angles, window.shape[0] - 1,
            ROWS=STEP_ROWS, num_warps=1, enable_fp_fusion=False,
        )
        return self.angles


def turn(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """apply_rope(x, positions, table) in place, row r of x by row r of angles."""
    rows, heads, width = x.shape if x.ndim == 3 else (x.shape[0], 1, x.shape[-1])
    if not (
        x.dtype == torch.float16
        and x.is_cuda
        and x.is_contiguous()
        and width in (128, 512)
        and heads & (heads - 1) == 0
        and angles.ndim == 2
        and angles.shape[0] >= rows
        and angles.shape[1] == STEP_COLS
        and angles.dtype == torch.float32
        and angles.is_contiguous()
        and angles.device == x.device
    ):
        raise ValueError(f"VLLM_V41_STEP_ROPE cannot turn {tuple(x.shape)} by {tuple(angles.shape)}")
    _turn[(rows,)](x, angles, HEADS=heads, D=width, num_warps=4 if heads > 1 else 1, enable_fp_fusion=False)
    return x
