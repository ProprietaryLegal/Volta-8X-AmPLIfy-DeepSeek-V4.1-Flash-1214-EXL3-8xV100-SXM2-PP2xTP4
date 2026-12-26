# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_TURN_GATE: the FP32 multiplies of a turn, each card its own quarter of the rows, by cuBLAS's own programs.

The router (5,120 to 384 experts) and the two projections of a two-to-one compressor (5,120 to 512) keep FP32 sums. Every
card computed them for all rows of a turn: cuBLAS changes its order of adding with the number of rows, so a quarter alone
came out in other last bits. But it knows few orders, and two row counts of one order give a row the same bytes. So a card
multiplies its own rows together with as many neighbours (every card has them all) as bring the count to one of the whole's
order, or by the numbered program that has this order at every count. In a whole chunk a quarter alone has it (what
VLLM_V41_GATE_ROWS rests on). RECIPES: measured on a V100-SXM2, every word of all four quarters equal at each count that is named; a count
that is not named keeps the whole on every card, because no recipe takes under 0.6 of its time.

cuBLAS chooses by its version, the card and the size of its workspace too. So a server asks it again at every count named
before it takes a request (``check``), and does not start on another answer.

VLLM_V41_TURN_GATE_NEAR: a card multiplies its quarter alone instead, by cuBLAS's own choice for that many rows: no neighbours,
no slower program, no count without a recipe. The same FP32 products in another order of adding, so last bits differ from the
whole's. Only at the counts of a turn where the error against exact sums is no larger than the whole's (measured at
every 19th count, routers of three layers and the compressor of one: 0.33 to 0.57 of it over all of 100 to 1,535 rows).

VLLM_V41_TURN_GATE_LEAN: the same words with fewer launches around the exchange. The router writes its rows' experts straight
into what travels, and one copy puts all that arrived in line, not one for each result.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor

from vllm.logger import init_logger
from vllm.models.deepseek_v41 import fixed_blas

logger = init_logger(__name__)

KNOB: Final = "VLLM_V41_TURN_GATE"
WIDTH: Final = 5120
ROUTER: Final = 384
COMPRESSOR: Final = 512
CARDS: Final = 4
LEAST: Final = 266  # rows of a step; below it a quarter's norms and packed multiplies are not the whole's either
MOST: Final = 4092  # a whole chunk
NEAR: Final = "VLLM_V41_TURN_GATE_NEAR"
LEAN: Final = "VLLM_V41_TURN_GATE_LEAN"
# By outputs. Below, a turn waits for its processor, not for its card (at 494 rows the card is the slower one,
# under about 300 by inference no more), and the exchange costs the processor 170 to 240 us a layer more than the whole multiply does
# (measured on a loaded machine). In the gaps the whole's order of adding is the better one (the quarter's error 1.01 to 1.46 of it),
# and RECIPES has them all.
NEAR_ROWS: Final[dict[int, tuple[range, ...]]] = {
    ROUTER: (range(337, 513), range(697, 1536)),
    COMPRESSOR: (range(337, 385), range(449, 513), range(697, 1536)),
}


@dataclass(frozen=True)
class Rows:
    """cuBLAS's own choice, on the card's rows and neighbours: ``least`` rows, or the quarter where that is more."""

    least: int


@dataclass(frozen=True)
class Program:
    """The numbered cuBLAS program, on the card's rows alone."""

    number: int


Recipe = Rows | Program

# By outputs: (first count, last count, recipe), in line.
RECIPES: Final[dict[int, tuple[tuple[int, int, Recipe], ...]]] = {
    ROUTER: (
        (337, 443, Rows(257)), (449, 512, Program(1)), (513, 576, Rows(257)), (577, 640, Rows(145)),
        (641, 696, Rows(257)), (790, 800, Program(1)), (812, 988, Program(1)), (989, 1024, Rows(449)),
        (1281, 1344, Rows(449)), (1436, 1536, Rows(697)), (1549, 1696, Rows(1025)), (1697, 2048, Rows(449)),
        (2049, 2112, Program(1)), (2177, 3008, Rows(790)), (3009, 3040, Rows(1025)), (3041, 3072, Rows(790)),
        (3073, 3296, Rows(1025)), (3297, 3305, Rows(825)), (3306, 3392, Rows(1025)), (3393, 4092, Rows(849)),
    ),
    COMPRESSOR: (  # a whole chunk's is split by VLLM_V41_C2_ROWS
        (351, 384, Program(1)), (385, 448, Rows(257)), (449, 512, Program(1)), (513, 576, Rows(257)),
        (577, 640, Rows(193)), (641, 696, Rows(257)), (697, 768, Rows(321)), (939, 1024, Rows(321)),
        (1281, 1536, Rows(321)), (1537, 1600, Rows(449)), (1665, 2048, Rows(449)), (2049, 2240, Rows(697)),
        (2241, 2272, Rows(769)), (2273, 2304, Rows(697)), (2305, 2528, Rows(769)), (2529, 2544, Rows(697)),
        (2545, 2560, Rows(769)), (2561, 3072, Rows(697)), (3073, 3200, Rows(1025)), (3201, 3520, Rows(939)),
        (3521, 3552, Rows(881)), (3553, 3584, Rows(939)), (3585, 3616, Rows(897)), (3617, 3648, Rows(939)),
        (3649, 3680, Rows(913)), (3681, 3712, Rows(939)), (3713, 3744, Rows(929)), (3745, 3776, Rows(939)),
        (3777, 3808, Rows(1153)), (3809, 4091, Rows(953)),
    ),
}


def recipe(rows: int, outputs: int) -> Recipe | None:
    """How a quarter of ``rows`` rows gets the whole's bytes, or None where every card computes the whole."""
    if not LEAST <= rows <= MOST:
        return None
    spans = RECIPES[outputs]
    i = bisect_right(spans, rows, key=lambda s: s[0]) - 1
    return spans[i][2] if i >= 0 and rows <= spans[i][1] else None


def near(rows: int, outputs: int) -> Rows | None:
    """The quarter alone."""
    return Rows(0) if any(rows in span for span in NEAR_ROWS[outputs]) else None


@dataclass(frozen=True)
class Product:
    """Rows of FP16 times ``weight`` [outputs, 5120]. ``today`` is the multiply that serves for the whole."""

    weight: Tensor
    today: Callable[[Tensor], Tensor]


def multiply(x: Tensor, part: slice, products: tuple[Product, ...], how: Recipe) -> list[Tensor]:
    """The rows ``part`` of each product of all of ``x``, with the bytes they have there."""
    match how:
        case Program(number):
            rows = x[part].float()
            return [fixed_blas.single(rows, p.weight.float(), number) for p in products]
        case Rows(least):
            count = max((len(x) + CARDS - 1) // CARDS, least)
            first = min(part.start, len(x) - count)
            window = x[first : first + count]
            return [p.today(window)[part.start - first : part.stop - first] for p in products]


@torch.no_grad()
def check(product: Product, card: int) -> int:
    """How many counts were asked. Each of the four cards asks a quarter of the counts of RECIPES, on rows of its own
    making (the order hangs on the shape, not on the values): one quarter by its recipe against the whole, every word."""
    outputs = len(product.weight)
    named = [m for m in range(LEAST, MOST + 1) if recipe(m, outputs) is not None][card::CARDS]
    if not named:
        raise RuntimeError(f"{KNOB}: no recipe was measured for {outputs} outputs")
    on = product.weight.device
    x = torch.randn(MOST, WIDTH, device=on, generator=torch.Generator(on).manual_seed(card)).half()
    other, blind = [], []
    for i, m in enumerate(named):
        width, turn = (m + CARDS - 1) // CARDS, i % CARDS
        part = slice(turn * width, min((turn + 1) * width, m))
        whole = product.today(x[:m])[part].view(torch.int32)
        (own,) = multiply(x[:m], part, (product,), recipe(m, outputs))
        other.append((own.view(torch.int32) != whole).any())
        if i % 64 == 0:  # the quarter without a recipe: were it always right, the test would see no order at all
            blind.append((product.today(x[part]).view(torch.int32) != whole).any())
    if not torch.stack(blind).any():
        raise RuntimeError(f"{KNOB}: the check cannot tell cuBLAS's orders apart for {outputs} outputs")
    wrong = [m for m, differs in zip(named, torch.stack(other).tolist(), strict=True) if differs]
    if wrong:
        raise RuntimeError(
            f"{KNOB}: this card's cuBLAS adds {outputs} outputs in another order than RECIPES says at {len(wrong)} of "
            f"{len(named)} row counts, from {wrong[:8]}: switch it off, or measure RECIPES again"
        )
    return len(named)


def side_by_side(count: int, rows: int, columns: int, dtype: torch.dtype, device: torch.device) -> Tensor:
    """What a card sends: ``count`` results of its ``rows`` rows, each in line, so that one gather carries all."""
    return torch.empty((count, rows, columns), dtype=dtype, device=device)


def whole(arrived: Tensor, count: int, tokens: int, once: bool = False) -> list[Tensor]:
    """The four cards' buffers of ``side_by_side``, one behind the other, as ``count`` results of all ``tokens`` rows.
    ``once``: all results by one copy, in one buffer, not a copy each."""
    _, width, columns = arrived.shape
    cards = arrived.view(CARDS, count, width, columns)
    if once:
        logger.info_once("%s=1 ran: a turn's results by one copy", LEAN, scope="process", key=LEAN)
        return [result[:tokens] for result in cards.transpose(0, 1).reshape(count, CARDS * width, columns)]
    return [cards[:, i].reshape(CARDS * width, columns)[:tokens] for i in range(count)]
