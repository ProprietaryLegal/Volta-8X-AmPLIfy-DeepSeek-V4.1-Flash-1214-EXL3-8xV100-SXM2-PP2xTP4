# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_GUESS6=<file>: the drafter's five guesses without reading its whole output head.

Today every round of the drafter reads the head whole (124 MB a card) for five rows, then the
Markov table once a guess. Here a coarse head of 768 directions at four bits a weight (12 MB a
card) ranks the words, and only the leaders, four of every 752 words and guess, get their base
score from the head's own rows. kernels/v41guess6/guess6.cu has the two launches.

What a guess is drawn from stays whole and written down: the score of every word, exact for the
leaders and rough for the rest, in the check's own ``score``. The check (max_coupling.py,
block_check.py) keeps a guess by that law, so the written text keeps the target's law whatever
the coarse head says. For a greedy request the target's own choice decides, as before.

The file holds the directions and the table for the whole vocabulary. They were found from the
head's own rows and the drafter's states on public texts (the directions that carry the scores'
spread over both), and judged on texts they had not seen: 2,265 places that decide, the
greedy guess is the text's word in 77.13 % against 77.26, the chance of the text's word 0.7459
against 0.7464. ``mark`` tells the head they were made from: each word's row against one fixed line of numbers.
It is compared at the load with the rows in the card's planes, so a file for another head, or
planes in another order, end the load.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import torch
from torch import Tensor

from vllm.logger import init_logger
from vllm.model_executor.kernels import v41guess6_bind as g6
from vllm.models.deepseek_v41.live_rows import DEAD

logger = init_logger(__name__)
NAME: Final = "VLLM_V41_GUESS6"
STEPS: Final = g6.HIDDEN // 32  # of 32 inputs, one uint4 of the head's planes each
FRESH: Final = 1 << 40  # five.cu's kFresh: on the place of a guess whose noise carries the round's start


def _need(name: str, t: Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> int:
    if tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous():
        raise ValueError(f"{NAME}: {name} must be contiguous {shape} {dtype}, got {tuple(t.shape)} {t.dtype}")
    return t.data_ptr()


def blocks_for(count: int) -> int:
    return -(-count // g6.PLACES)


def lane_columns(device: torch.device) -> Tensor:
    """Which of a tile's 32 words a lane holds in the head's planes."""
    lane = torch.arange(32, device=device)
    return (lane & 3) + 4 * (lane >> 4) + 8 * ((lane >> 2) & 3)


def dealt(codes: Tensor) -> Tensor:
    """[n, 24, 4] words of the coarse table in the kernel's order: [blocks, 24 warps, 24 steps, 32 lanes, 4]; word v is place v // blocks of block v % blocks."""
    n, steps = codes.shape[:2]
    blocks = blocks_for(n)
    table = torch.zeros((blocks * g6.WIDE, steps, 4), dtype=torch.int32, device=codes.device)
    word = torch.arange(n, device=codes.device)
    table[word % blocks * g6.WIDE + word // blocks] = codes
    return table.view(blocks, g6.WIDE // 32, 32, steps, 4).transpose(2, 3).contiguous()


def rows_against(line: Tensor, head: Tensor, high: Tensor, step: Tensor, count: int) -> Tensor:
    """[count] each word's row in the head's planes (q5_K as gguf_dmv13_dense.pack lays it) times one line of 5120 numbers."""
    tiles = count // 32
    codes = head.view(torch.int32).view(tiles, STEPS, 32, 4)
    fifth = high.view(torch.int32).view(tiles, STEPS // 4, 32, 4).transpose(2, 3).reshape(tiles, STEPS, 32)
    scales = step.view(torch.float16).view(tiles, STEPS // 4, 32, 4, 2).transpose(2, 3).reshape(tiles, STEPS, 32, 2)
    low = 4 * torch.arange(4, device=head.device)
    shift = torch.stack((low, low + 16), 1).flatten()  # inputs 8 c + 0..7 in word c
    places = torch.arange(4, device=head.device)
    bit = torch.stack((places, places + 16), 1).flatten() + 4 * places[:, None]  # [4, 8]
    out = torch.empty((tiles, 32), dtype=torch.float32, device=head.device)
    column = lane_columns(head.device)
    for a in range(0, tiles, 64):
        part = slice(a, a + 64)
        four = (codes[part][..., None] >> shift) & 15
        five = four | ((fifth[part][..., None, None] >> bit) & 1) << 4
        s = scales[part].float()
        weight = (five.flatten(-2).float() * s[..., :1] + s[..., 1:]).half().float()  # [tiles, 160, 32 lanes, 32]
        out[part][:, column] = torch.einsum("tslk,sk->tl", weight, line.view(STEPS, 32))
    return out.flatten()


class Guess6:
    """On one card of four. ``picks``: the engine's DraftTokens; ``check``: its MaxCoupling or BlockCheck, whose ``score`` and ``drawn`` the guesses go to."""

    def __init__(self, picks, check, planes: Sequence[Tensor], norm: Tensor, held: dict[str, Tensor], boxes: Sequence[int], library: ct.CDLL) -> None:
        """``planes``: the head's low bits, fifth bits and scales. ``held``: the file's tensors, whole."""
        if len(boxes) != g6.CARDS or len(set(boxes)) != g6.CARDS or any(not b or b % 16 for b in boxes):
            raise ValueError(f"{NAME} needs four aligned shared buffers")
        self.picks, self.check, self.boxes, self.library = picks, check, boxes, library
        device, self.count = picks.weight.device, len(picks.weight)
        self.device, vocab = device, len(picks.embed)
        if self.count % 32 or vocab != g6.CARDS * self.count:
            raise ValueError(f"{NAME}: a card with {self.count} of {vocab} words")
        for plane, wide in zip(planes, (STEPS * 16, STEPS * 4, STEPS * 4), strict=True):
            if plane.numel() * plane.element_size() != self.count * wide or plane.data_ptr() % 16 or not plane.is_contiguous():
                raise ValueError(f"{NAME}: the head's planes are not {self.count} words of five bits")
        self.planes, self.norm = planes, norm.detach().float().contiguous()
        _need("the drafter's last norm", self.norm, (g6.HIDDEN,), torch.float32)
        shapes = {
            "down": ((g6.HIDDEN, g6.DIRECTIONS), torch.int8), "unit": ((g6.DIRECTIONS,), torch.float32), "column": ((g6.HIDDEN,), torch.float32),
            "size": ((vocab,), torch.float32), "codes": ((vocab, g6.DIRECTIONS // 32, 4), torch.int32), "mark": ((vocab,), torch.float32),
        }  # fmt: skip
        if held.keys() != shapes.keys() or any((tuple(held[k].shape), held[k].dtype) != want for k, want in shapes.items()):
            raise ValueError(f"{NAME}: the file does not hold a coarse head for {vocab} words")
        mine = slice(picks.start, picks.start + self.count)
        line = torch.sin(torch.arange(g6.HIDDEN, dtype=torch.float64) * 1.7 + 0.3).float().to(device)
        away = (rows_against(line, *planes, self.count) - held["mark"][mine].to(device)).abs().amax()
        if not float(away) < 1e-2:
            raise ValueError(f"{NAME}: the file was made from another head, or the planes are laid otherwise ({float(away):.3g} apart)")
        down = held["down"].to(device).T.contiguous()  # a direction's 5120 bytes in line
        self.unit = held["unit"].to(device).contiguous()
        half = 0.5 * (down.float() * self.unit[:, None]).sum(0)
        self.shift_of = torch.stack((self.norm * held["column"].to(device), self.norm * half), 1).contiguous()
        self.down, self.table = down, dealt(held["codes"][mine].to(device))
        self.size = held["size"][mine].to(device).contiguous()
        new = lambda *shape, dtype=torch.int32: torch.zeros(shape, dtype=dtype, device=device)  # noqa: E731
        self.best, self.arrived, self.flag, self.no_slot = new(blocks_for(self.count), 2), new(1), new(2), new(1)
        with torch.cuda.device(device if device.type == "cuda" else -1):  # the launch's room in shared memory is allowed card by card
            if code := library.guess6_open(boxes[picks.rank]):
                raise RuntimeError(f"{NAME}: mailbox, CUDA error {code}")

    def _stream(self) -> int | None:
        return torch.cuda.current_stream(self.device).cuda_stream if self.device.type == "cuda" else None

    def __call__(self, hidden: Tensor, anchor: Tensor, temperature: Tensor | None = None, key: Tensor | None = None, positions: Tensor | None = None) -> Tensor:
        """The drafter's five last rows, before its norm, to the round's five guesses, the same on every card."""
        p, n = self.picks, g6.ROWS
        sampled = temperature is not None
        if not sampled:
            temperature, key, positions = p.greedy, p.no_key, p.no_positions
        hidden, anchor = hidden.float().contiguous(), anchor.reshape(-1)[:1].to(torch.int64)
        new = lambda *shape, dtype: torch.empty(shape, dtype=dtype, device=hidden.device)  # noqa: E731
        x, y = new(n, g6.HIDDEN, dtype=torch.float16), new(n, g6.DIRECTIONS, dtype=torch.float16)
        shift, tokens = new(n, 2, dtype=torch.float32), new(n, dtype=torch.int64)
        look = g6.Look(
            hidden=_need("hidden", hidden, (n, g6.HIDDEN), torch.float32), norm=self.norm.data_ptr(), down=self.down.data_ptr(), unit=self.unit.data_ptr(),
            shift_of=self.shift_of.data_ptr(), x=x.data_ptr(), y=y.data_ptr(), shift=shift.data_ptr(),
        )  # fmt: skip
        if p.trust is not None:
            look.trust_of, look.trust = p.trust_hidden.data_ptr(), p.trust.data_ptr()
        if code := self.library.guess6_look(look, self._stream()):
            raise RuntimeError(f"{NAME}: look, CUDA error {code}")
        a = g6.Guess(
            box=(ct.c_void_p * 4)(*self.boxes), rank=p.rank, start=p.start, count=self.count, vocab=len(p.embed), dead=DEAD, scale=1.0, keyed=1.0,
            y=y.data_ptr(), shift=shift.data_ptr(), x=x.data_ptr(), table=self.table.data_ptr(), size=self.size.data_ptr(),
            head=self.planes[0].data_ptr(), high=self.planes[1].data_ptr(), step=self.planes[2].data_ptr(),
            code=p.code.data_ptr(), row=p.row.data_ptr(), embed=p.embed.data_ptr(), token=p.table.data_ptr(), anchor=anchor.data_ptr(),
            key=_need("key", key, (1,), torch.int64), positions=_need("positions", positions, (n,), torch.int64),
            temperature=_need("temperature", temperature, (1,), torch.float32), slot=self.no_slot.data_ptr(), best=self.best.data_ptr(),
            arrived=self.arrived.data_ptr(), flag=self.flag.data_ptr(), tokens=tokens.data_ptr(),
        )  # fmt: skip
        if sampled:
            c = self.check
            keyed = getattr(c, "keyed", None)  # block_check.py's second draft temperature; max_coupling.py has one, and keys every guess by its place
            a.scale, a.keyed, a.fresh = c.scale, c.scale if keyed is None else keyed, 0 if keyed is None else FRESH
            a.pitch, a.slot, a.score, a.drawn = c.pitch, c.slot.data_ptr(), c.score.data_ptr(), c.drawn.data_ptr()
        if p.trust is not None:
            a.trust, a.trust_embed, a.row_cost = p.trust.data_ptr(), p.trust_embed.data_ptr(), p.row_cost.data_ptr()
        if code := self.library.guess6_draw(a, self._stream()):
            raise RuntimeError(f"{NAME}: draw, CUDA error {code}")
        return tokens


def read(path: Path) -> dict[str, Tensor]:
    """The file, whose digest stands beside it (<name>.sha256)."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().split()[0]:
        raise RuntimeError(f"{NAME}: digest mismatch at {path}")
    return torch.load(path, weights_only=True, mmap=True)


def build(path: str, picks, check, lm_head, norm: Tensor) -> Guess6:
    """Once per last-stage worker, after the picks and the check (their builds checked group, cards and direct access)."""
    from vllm.distributed import get_tp_group
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
    from vllm.model_executor.layers.quantization import gguf_dmv13_dense as dense

    projection = getattr(lm_head, "_v41_dmv13_projection", None)
    if projection is None or projection.formats != [dense.Q5K]:
        raise ValueError(f"{NAME} needs the head in the planes of five bits (dense_tm.attach_lm_head)")
    group = get_tp_group()
    boxes = CustomAllreduce.create_shared_buffer(g6.MAIL_BYTES, group=group.cpu_group)
    planes = (projection.codes[0], projection.high[0], projection.scale[0])
    guess = Guess6(picks, check, planes, norm, read(Path(path)), boxes, g6.library())
    group.barrier()  # nobody may write into a box before its owner has emptied it
    held = sum(t.numel() * t.element_size() for t in (guess.table, guess.down, guess.size, guess.shift_of))
    logger.info("%s=%s active: the drafter's norm, head and five guesses in two launches, %.1f MiB, rank %d", NAME, path, held / 2**20, picks.rank)
    return guess
