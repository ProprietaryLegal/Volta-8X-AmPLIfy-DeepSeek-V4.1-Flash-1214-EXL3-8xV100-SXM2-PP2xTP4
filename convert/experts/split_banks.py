#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Split banks (exl3_8r/split.py: every expert in four parts, one a card), from banks that hold whole experts. CPU only.

split_banks.py make WHOLE OUT --layers N ...: WHOLE is a folder of the kit's pack_1214.py or of lift_banks.py; other layers may be missing from it. OUT is new, or has other layers of the same plan.
split_banks.py check WHOLE OUT --layers N ...: the four parts of every matrix, joined again, are the whole one, word for word.
split_banks.py index WHOLE OUT --board p|y: OUT/index-p.json or index-y.json, last of all: p the second stage's layers, y the first's; a server takes them from here (VLLM_V41_EXL3_SPLIT and _BANKS).
split_banks.py expect WHOLE OUT TRELLIS.py REPLAY --layers N ... [--rounds 8]: OUT/expect/Lnn.safetensors, what each card must add to the sum:
  first [rounds] (first row in REPLAY/Lnn-4096.safetensors, real public rows), card.0 to card.3 [rounds, 6, 5120] float32. Computed from WHOLE by exllamav3's reference decoder and oracle.py's arithmetic, so it knows nothing of split.py but which
  blocks a card has. Then, for every eighth expert, the same from the parts in OUT: the two must agree within 1e-5, or the parts are not what
  the format says. A minute for ten experts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2] / "engine/src"
sys.path[:0] = [str(ROOT / "vllm/model_executor/layers/fused_moe/experts"), str(Path(__file__).resolve().parent)]
from exl3_8r import config, pack, split  # noqa: E402
from lift_banks import record  # noqa: E402

TRELLIS = "072b5233f0e1ec39615a70416a865ca3fbf3043669aa7dc9c5597cd132e8d45d"  # exllamav3 01194eba, as oracle.py
AGREE = 1e-5


class Whole:
    """A layer's banks of whole experts."""

    def __init__(self, root: Path, layer: int) -> None:
        self.root, self.layer, self.plan = root, layer, pack.read_plan(root)
        self.plan_sha = pack.digest(root / pack.PLAN)
        cards = config.ownership(json.loads((root / "index.json").read_bytes()))[layer]
        self.banks = [pack.read_bank(root, layer, r, self.plan[layer], ids) for r, ids in enumerate(cards)]
        self.card = {e: r for r, ids in enumerate(cards) for e in ids if self.banks[r]["local"][e] >= 0}
        self.gone = frozenset(range(pack.EXPERTS)) - set(self.card)
        receipts = [pack.bank_path(root, layer, r).with_suffix(".sha256").read_text().strip() for r in range(pack.RANKS)]
        self.source = hashlib.sha256(" ".join(receipts).encode()).hexdigest()

    @property
    def bits(self) -> pack.Layer:
        return self.plan[self.layer]

    def record(self, e: int, j: int) -> split.Record:
        found = record(self.banks[self.card[e]], e, j)
        return found.strips, found.scales

    def parts(self, out: Path) -> list[pack.Bank]:
        return [split.read(out, self.layer, r, self.bits, self.plan_sha, self.gone) for r in range(pack.RANKS)]


def make(whole: Whole, out: Path) -> None:
    for rank in range(pack.RANKS):
        bank = split.empty(whole.bits, rank, whole.gone)
        for e in whole.card:
            for j in range(3):
                split.put(bank, e, rank, j, whole.record(e, j))
        split.write(out, whole.layer, rank, bank, whole.plan_sha, whole.source)
        size, scales = (sum(v.nbytes for v in b.values()) for b in (bank, {"scales": bank["scales"]}))
        print(f"L{whole.layer} card {rank}: {len(whole.card)} experts, {int(bank['blocks'].sum())} blocks, {size / 2**20:.1f} MiB, of it scales {scales / 2**20:.1f}", flush=True)


def check(whole: Whole, out: Path) -> None:
    parts = whole.parts(out)
    for e in whole.card:
        for j in range(3):
            strips, scales = whole.record(e, j)
            got = [split.at(bank, e, j) for bank in parts]
            inputs = [g[1] for g in got]
            outputs = [g[2] for g in got]
            cut, same = (inputs, outputs) if j == 2 else (outputs, inputs)
            left, right = np.split(scales, [strips.shape[1] * 16])
            joined, kept = (left, right) if j == 2 else (right, left)
            if not np.array_equal(np.concatenate([g[0] for g in got], int(j == 2)), strips):
                raise ValueError(f"L{whole.layer} expert {e} {pack.PROJECTIONS[j]}: the parts are not the whole")
            if not np.array_equal(np.concatenate(cut), joined) or not all(np.array_equal(s, kept) for s in same):
                raise ValueError(f"L{whole.layer} expert {e} {pack.PROJECTIONS[j]}: wrong scales")
    print(f"L{whole.layer} check: {3 * len(whole.card)} matrices, joined from four parts, are the whole ones", flush=True)


class Reference:
    """oracle.py's arithmetic with exllamav3's decoder; a matrix is strips and two scales, whole or a part."""

    def __init__(self, trellis: Path, rounds: bool = True) -> None:
        """``rounds``: what a matrix multiplies is rounded to half precision, as the kernels do."""
        if pack.digest(trellis) != TRELLIS:
            raise ValueError("need exllamav3 01194eba trellis.py")
        found = runpy.run_path(str(trellis))
        self.rounds, self.dequant, self.had = rounds, found["dequant_rotated"], found["sylvester"](128).float() / 128**0.5

    def turned(self, strips: pack.Array) -> torch.Tensor:
        """[inputs, outputs], between the two transforms."""
        width = strips.shape[-1] // 16
        tiles = strips.transpose(1, 0, 2, 3).reshape(strips.shape[1], -1, strips.shape[-1])
        pieces = [self.dequant(tiles[:, i : i + 4], width, "mul1") for i in range(0, tiles.shape[1], 4)]  # whole, it leaves the caches: five times the time
        return torch.from_numpy(np.concatenate(pieces, 1)).float()

    def rotate(self, t: torch.Tensor) -> torch.Tensor:
        return (t.reshape(-1, 128) @ self.had).reshape(t.shape)

    def linear(self, t: torch.Tensor, turned: torch.Tensor, suh: pack.Array, svh: pack.Array) -> torch.Tensor:
        left, right = (torch.from_numpy(v.copy()).float() for v in (suh, svh))
        inputs = self.rotate(t * left)
        return self.rotate((inputs.half().float() if self.rounds else inputs) @ turned) * right

    def hidden(self, x: torch.Tensor, gate: tuple, up: tuple) -> torch.Tensor:
        return torch.nn.functional.silu(self.linear(x, *gate).clamp(max=10)) * self.linear(x, *up).clamp(-10, 10)


def expect(whole: Whole, out: Path, trellis: Path, replay: Path, rounds: int) -> None:
    # The parts are compared without the rounding to half: two orders of one float32 sum may fall on two sides of a half's edge, and one such
    # value moves a row by up to 3e-5 (seen at 3 bits), which says nothing about the parts.
    reference, exact = Reference(trellis), Reference(trellis, rounds=False)
    rows = load_file(replay)
    first = torch.linspace(0, len(rows["x"]) - 6, rounds).long()
    at = first[:, None] + torch.arange(6)
    x, ids, weights = rows["x"][at].flatten(0, 1).float(), rows["ids"][at].flatten(0, 1).long(), rows["weights"][at].flatten(0, 1)
    want = torch.zeros(pack.RANKS, len(x), pack.H)
    parts, worst, began = whole.parts(out), 0.0, time.monotonic()
    met = [e for e in ids.unique().tolist() if e in whole.card]
    for i, e in enumerate(met):
        here, slot = (ids == e).nonzero(as_tuple=True)
        share = weights[here, slot][:, None]
        gate, up, down = ((reference.turned(strips), *np.split(scales, [strips.shape[1] * 16])) for strips, scales in (whole.record(e, j) for j in range(3)))
        act, plain = reference.hidden(x[here], gate, up), exact.hidden(x[here], gate, up)
        for rank in range(pack.RANKS):
            part = split.blocks(e, rank)
            others = torch.ones(pack.INTER, dtype=torch.bool)
            others[part.start * split.BLOCK : part.stop * split.BLOCK] = False  # a card has a part of down's inputs, as if the rest were zero
            want[rank, here] += share * reference.linear(act.masked_fill(others, 0), *down)
            if i % 8:
                continue
            g, u, d = ((exact.turned(strips), suh, svh) for strips, suh, svh in (split.at(parts[rank], e, j) for j in range(3)))
            wanted, got = exact.linear(plain.masked_fill(others, 0), *down), exact.linear(exact.hidden(x[here], g, u), *d)
            worst = max(worst, float(((got - wanted).norm(dim=1) / wanted.norm(dim=1)).max()))
    if not worst <= AGREE:
        raise ValueError(f"L{whole.layer}: the parts give another sum than the whole experts, relative L2 {worst:.2g}")
    if not want.isfinite().all():
        raise ArithmeticError(f"L{whole.layer}: not finite")
    path = out / "expect" / f"L{whole.layer:02d}.safetensors"
    path.parent.mkdir(exist_ok=True)
    made = {"whole": whole.source, "replay": pack.digest(replay), "parts": hashlib.sha256(" ".join(pack.digest(pack.bank_path(out, whole.layer, r)) for r in range(4)).encode()).hexdigest()}
    shape = (rounds, 6, pack.H)
    save_file({"first": first, **{f"card.{r}": want[r].reshape(shape).contiguous() for r in range(4)}}, path, metadata=made)
    print(f"L{whole.layer} expect: {rounds} rounds, {len(met)} experts met; parts of every eighth against whole relative L2 {worst:.1e} at most; {time.monotonic() - began:.0f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("make", "check", "index", "expect"))
    parser.add_argument("whole", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("trellis", type=Path, nargs="?")
    parser.add_argument("replay", type=Path, nargs="?")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--layers", type=int, nargs="+")
    which.add_argument("--board", choices=tuple(split.BOARDS), help="all layers of a board")
    parser.add_argument("--rounds", type=int, default=8)
    a = parser.parse_args()
    if (a.what == "expect") != (a.replay is not None):
        parser.error("TRELLIS.py and REPLAY belong to expect, and only to it")
    if a.what == "index" and a.board is None:
        parser.error("an index is a whole board's: --board")
    layers = a.layers or split.BOARDS[a.board]
    if a.what == "make":
        a.out.mkdir(mode=0o700, exist_ok=True)
        plan = (a.whole / pack.PLAN).read_bytes()
        if not (a.out / pack.PLAN).exists():
            (a.out / pack.PLAN).write_bytes(plan)
        if (a.out / pack.PLAN).read_bytes() != plan:
            raise ValueError(f"{a.out} follows another plan than {a.whole}")
    if a.what == "index":
        made = pack.read_lifted(a.whole)
        split.write_index(a.out, a.board, {n: frozenset() if made is None else made.left_out[n] for n in layers})
        print(f"{a.out}: board {a.board}, {len(split.parse(a.out, a.whole, a.board).left_out)} layers", flush=True)
        return
    for n in layers:
        whole = Whole(a.whole, n)
        if a.what == "make":
            make(whole, a.out)
        elif a.what == "check":
            check(whole, a.out)
        else:
            expect(whole, a.out, a.trellis, a.replay / f"L{n:02d}-4096.safetensors", a.rounds)


if __name__ == "__main__":
    main()
