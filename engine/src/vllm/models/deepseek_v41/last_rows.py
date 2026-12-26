# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_LAST_ROWS: near a prompt's end the layers behind the last KV source run fewer rows.

Layers 21 to 39 keep nothing of a prompt row but its window key, 256 rows a layer, and the
head reads one row. prefill_skip.py leaves these layers out of the chunks that end 3,072 rows or
more before the prompt's end. The chunks behind that ran whole. Here a layer takes n rows and
gives the last k of them. The rows it does not give leave their window keys in its ring, where
the windows of the rows it does give look for them. Layer 20 first stores all of its rows, as ever.

"cone": a layer gives the rows whose output anything reads later. Behind the prompt every ring
must hold 256 good rows (a later turn may start 124 rows before the last one read, and reads 127
before its start; so do the drafter's taps). A row of a layer reads 127 rows before it, so layer L
gives 256 + 127 * (38 - L), and layer 39 the row that is sampled. Each of them has the inputs it
always had. The number of rows in a kernel's call is another one, and a card's sums may round
otherwise for that. A count is rounded up, and before the prompt's last chunk the rows gained by
that may look at window rows that were never made: nothing reads what comes of them.

A number N from 128 up: layers 20 to 39 give the prompt's last N rows and layers 21 to 39 see
no row before them, which is how the model's makers and the common engines serve it. The window
rows before the first one are dead (never read), not zero. 32 rows more are run, because a chat
resumes 16 to 31 rows before the prompt's end and must find 127 good rows before its start: a hit
ends at a multiple of 16, and with a drafter the cache gives back one block less than it holds
(SpeculativeConfig.use_eagle_kv_cache).

The scheduler and every worker keep where a slot's good window rows begin (RingTrack.lo) by the
functions below, from the same integers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from vllm import envs

KNOB: Final = "VLLM_V41_LAST_ROWS"
FIRST: Final = 20  # the last KV source: it stores every row, whatever it gives
LAYERS: Final = 40
RING: Final = 256  # rows of a layer's window ring
REACH: Final = 127  # rows before its own that a row's window reads
GRAIN: Final = 32  # a prefix hit starts the next turn less than this before the prompt's end
PASS: Final = 64  # rows of one attention pass; a count is a multiple of it
CARDS: Final = 4
FUSED: Final = 17  # rows from which the prompt attention runs, which alone can leave window rows out


@dataclass(frozen=True)
class Cone:
    """Every row that something reads later, no other."""

    def need(self, layer: int) -> int:
        """Rows before the prompt's end whose output of this layer is read."""
        return 1 if layer == LAYERS - 1 else RING + REACH * (LAYERS - 2 - layer)

    def good_from(self, lo: int, start: int, rows: int, prompt_len: int) -> int:
        """RingTrack.lo behind a prompt chunk or a round: from which position on the
        rings of all layers are good. What an unfinished prompt left is not."""
        return max(lo, prompt_len - RING)


@dataclass(frozen=True)
class Replay:
    """The last rows of the prompt alone, in every layer behind the source."""

    rows: int

    def __post_init__(self) -> None:
        if self.rows < REACH + 1:
            raise ValueError(f"{KNOB}: {self.rows} rows; a window has {REACH + 1}")

    def need(self, layer: int) -> int:
        return self.rows + GRAIN

    def good_from(self, lo: int, start: int, rows: int, prompt_len: int) -> int:
        if start >= prompt_len:
            return lo
        kept = gives(self, FIRST, start, rows, prompt_len)
        return lo if kept == rows else max(lo, start + rows - kept)


Rule = Cone | Replay


def parse(text: str) -> Rule | None:
    """0: off. cone, or a number of rows from 128."""
    if text == "0":
        return None
    if text == "cone":
        return Cone()
    if not text.isascii() or not text.isdigit():
        raise ValueError(f"{KNOB} takes 0, cone or a number of rows from {REACH + 1}, got {text!r}")
    return Replay(int(text))


def rule() -> Rule | None:
    return parse(envs.VLLM_V41_LAST_ROWS)


def gives(rule: Rule, layer: int, start: int, rows: int, prompt_len: int) -> int:
    """How many of a prompt chunk's rows [start, start + rows) the layer gives: its last ones."""
    if not FIRST <= layer < LAYERS or start < 0 or rows <= 0:
        raise ValueError(f"{KNOB}: layer {layer}, {rows} rows from {start}")
    behind = prompt_len - (start + rows)  # below 0 where a request is read again with its answer
    wanted = rule.need(layer) - behind
    if wanted <= 0:
        return 0
    return min(rows, -(-wanted // PASS) * PASS)


def by_links(rule: Rule) -> bool:
    """Whether rows that stay divided behind a cut go from card to card, over links of their own (74 MiB a card). A number cuts
    once a chunk: its rows go to every card by the group's gather, and a card keeps its quarter."""
    return isinstance(rule, Cone)


@dataclass(frozen=True)
class Cut:
    """One prompt chunk: the rows each layer from FIRST on gives, the first position a window may read, and by_links of the rule."""

    rows: int
    given: tuple[int, ...]
    floor: int = 0
    links: bool = False

    def __post_init__(self) -> None:
        if len(self.given) != LAYERS - FIRST or not all(
            0 <= k <= n for n, k in zip((self.rows, *self.given), self.given)
        ):
            raise ValueError(f"{KNOB}: a chunk of {self.rows} rows cannot give {self.given}")

    @property
    def skips(self) -> bool:
        """No layer behind the source has a row to run (prefill_skip.py's chunk)."""
        return self.given[0] == 0

    def of(self, layer: int) -> int:
        return self.given[layer - FIRST] if layer >= FIRST else self.rows


def plan(rule: Rule, start: int, rows: int, prompt_len: int, lo: int) -> Cut | None:
    """This chunk's cut; None where every layer runs every row and may read what lies before it.
    ``lo``: RingTrack.lo before the chunk."""
    if start >= prompt_len:
        return None  # a round of the answer
    given = tuple(gives(rule, i, start, rows, prompt_len) for i in range(FIRST, LAYERS))
    first = start + rows - given[0]  # the first position layer 21 runs
    floor = 0
    if isinstance(rule, Replay) and given[0]:
        good = max(lo, first) if given[0] < rows else lo
        if good > max(0, first - REACH):
            if given[0] < FUSED:
                raise RuntimeError(
                    f"{KNOB}={rule.rows}: a chunk of {rows} rows at {start} would read window rows "
                    f"before {good}, and so short a step cannot leave them out"
                )
            floor = good
    if not floor and (given[-1] == rows or rows < FUSED):
        return None  # so short a step (it may be a captured graph's) runs whole
    return Cut(rows, given, floor, by_links(rule))


# -- the residual's rows, held in quarters by the four cards ---------------------------------
Span = tuple[int, int]


def held(rows: int, rank: int) -> Span:
    """A card's quarter of a chunk (model._PrefillRows)."""
    width = (rows + CARDS - 1) // CARDS
    return min(rank * width, rows), min(rank * width + width, rows)


def wanted(rows: int, keep: int, rank: int, split: bool) -> Span:
    """The rows it goes on with: a quarter of the last ``keep``, or all of them."""
    lead = rows - keep
    if not split:
        return lead, rows
    first, last = held(keep, rank)
    return lead + first, lead + last


def common(a: Span, b: Span) -> Span | None:
    first, last = max(a[0], b[0]), min(a[1], b[1])
    return (first, last) if first < last else None


def most(rows: int, keep: int, split: bool) -> int:
    """The most rows that go from any card to any other: every card knows it, also one that sends none."""
    pairs = ((held(rows, a), wanted(rows, keep, b, split)) for a in range(CARDS) for b in range(CARDS) if a != b)
    return max(last - first for first, last in (common(*pair) or (0, 0) for pair in pairs))
