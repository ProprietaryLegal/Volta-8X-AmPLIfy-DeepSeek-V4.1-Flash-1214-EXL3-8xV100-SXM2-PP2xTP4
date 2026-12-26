#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""lift_banks.py forms   BANKS DONOR FORMS                                     the list that takes everything DONOR holds
lift_banks.py account BANKS FORMS [--cards FILE] [--native FILE]              MiB a card before and after; writes nothing
lift_banks.py make    BANKS FORMS DONOR OUT [--after SET] [--cards FILE] [--workers N] [--layers N ...]     new banks in OUT
lift_banks.py check   BANKS FORMS DONOR OUT [--cards FILE] [--workers N] [--layers N ...]     OUT through the loader's own reader, record by record,
                      after every file has been read back from the drive itself, past the page cache, and has the digest it was written with

New EXL3 banks from the packed ones (BANKS, made by pack_1214.py of the kit): some experts with another encoding's records in place of ours,
at the widths ours have or at 3 bits for our 2, some left out. The rest keep their records byte for byte. No card, no network.
FORMS  {"format": "exl3-forms-v1", "banks_sha256": of BANKS/index.json, "layers": [40 strings of 384 characters]}; at place E, expert E:
       .  stays
       o  all three matrices come from the donor at the widths ours have, so the bank stays as large as it is
       3  every matrix under 3 bits comes from the donor   d  the third matrix (w2) alone does
       A to G  all three come from the donor at 2/2 2/3 3/3 3/4 4/4 4/5 5/5 (w1 and w3 / w2), whatever ours have: narrower or wider
       n  in no bank, because it is held natively. With "." instead, one set of banks serves every native list: the loader takes them out itself
       A layer that is native as a whole stays in the banks, where the loader never reads it.
DONOR  a folder with MANIFEST.sha256 and the L<nn>.safetensors it names, or a folder of such folders (pieces; one without a MANIFEST is not
       ready and is not read). Experts in our pack's names and shapes (w1 and w3 cut in two halves of the output columns), each matrix at the
       width its form asks for. An expert may lie in two pieces at other widths: its form says which is taken. A donor's matrix must be the
       same matrix as ours, up to what both encodings lose: two blocks of 128 x 128 weights of each are decoded and compared, so a swapped
       expert, another block order or a shifted record stop the build.
OUT    a run that was stopped is gone on with by the same command: a layer is finished when L<nn>.made.json is there, which names what it was
       made from, its files' digests and, for each expert, its form, where its record comes from and the digest of the record as it lies in the
       bank. A finished layer is kept if it was made from the same things, else made again. index.json is written last; without it the loader
       refuses OUT, and with it this tool does. make --layers makes those layers alone, and short of all of them no index.json: for the
       layers whose records are complete while others are still encoded. The run without --layers keeps them.
--after   a finished set: a layer that would come out the same is hard-linked from there. Deleting that set later does no harm.
--cards   {"cards": [40][4] lists of 96 experts}: another deal over a board's four cards. All 384 once a layer, native ones included.
--native  the index for VLLM_V41_EXL3_NATIVE, for its share of the memory; it must name every n of FORMS.
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import mmap
import os
import shutil
import signal
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import TypeAlias, TypeVar

import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2] / "engine/src"
sys.path.insert(0, str(ROOT / "vllm/model_executor/layers/fused_moe/experts"))
from exl3_8r import config, native_bank, pack  # noqa: E402

FORMAT, STAY, LIFT, DOWN, SAME, NATIVE = "exl3-forms-v1", ".", "3", "d", "o", "n"
AT = {"A": pack.Bits(2, 2), "B": pack.Bits(2, 3), "C": pack.Bits(3, 3), "D": pack.Bits(3, 4), "E": pack.Bits(4, 4), "F": pack.Bits(4, 5), "G": pack.Bits(5, 5)}
DONOR_BITS = 3
# Squared distance of two encodings of one matrix over the square of ours, on a block. Measured where ours has 2 bits and the other 3: the same
# matrix 0.09 to 0.36, another expert's, or up for gate, 1.88 to 2.29.
APART = 1.0
FREE = 60 * 10**9  # bytes that stay free on OUT's drive
MIB = 2**20
T = TypeVar("T")
Files: TypeAlias = dict[int, tuple[tuple[Path, str], ...]]  # a donor's files of each layer, with their digests


@dataclass(frozen=True, slots=True)
class Record:
    """One matrix of one expert, as a kernel finds it in a bank."""

    width: int
    strips: pack.Array  # [output columns / 32, inputs / 16, 2 tiles, 16 x width]
    scales: pack.Array  # inputs, then outputs


@dataclass(frozen=True, slots=True)
class Job:
    """What is to be made. Plain data: it goes to the worker processes."""

    banks: Path
    out: Path
    forms: tuple[str, ...]
    old_plan: pack.Plan
    old_cards: pack.Assignment
    plan: pack.Plan
    cards: pack.Assignment
    plan_sha: str
    donor: Files
    after: Path | None = None

    def left_out(self, layer: int) -> frozenset[int]:
        return left_out(self.forms[layer])


def left_out(forms: str) -> frozenset[int]:
    gone = frozenset(e for e, form in enumerate(forms) if form == NATIVE)
    return frozenset() if len(gone) == pack.EXPERTS else gone


def from_donor(form: str, bits: pack.Bits) -> tuple[bool, bool, bool]:
    """Which of w1, w3, w2 (the banks' order) come from the donor."""
    if form in (STAY, NATIVE):
        return False, False, False
    if form == SAME or form in AT:
        return True, True, True
    gate, down = bits.gate < DONOR_BITS and form == LIFT, bits.down < DONOR_BITS
    if form not in (LIFT, DOWN) or not (gate or down):
        raise ValueError(f"form {form!r} on widths {bits.gate}/{bits.down}")
    return gate, gate, down


def lifted(form: str, bits: pack.Bits) -> pack.Bits:
    if form == SAME:
        return bits
    if form in AT:
        return AT[form]
    gate, _, down = from_donor(form, bits)
    return pack.Bits(DONOR_BITS if gate else bits.gate, DONOR_BITS if down else bits.down)


def read_forms(path: Path, banks: Path, plan: pack.Plan) -> tuple[tuple[str, ...], pack.Plan]:
    """The forms and the widths they give."""
    data = json.loads(path.read_bytes())
    if data["format"] != FORMAT or data["banks_sha256"] != pack.digest(banks / "index.json"):
        raise ValueError(f"{path}: not an {FORMAT} list for {banks}")
    forms = tuple(data["layers"])
    if len(forms) != pack.LAYERS or any(not isinstance(f, str) or len(f) != pack.EXPERTS for f in forms):
        raise ValueError(f"{path}: needs {pack.LAYERS} strings of {pack.EXPERTS} forms")
    new = []
    for layer, (row, widths) in enumerate(zip(forms, plan, strict=True)):
        try:
            new.append(tuple(lifted(f, b) for f, b in zip(row, widths, strict=True)))
        except ValueError as e:
            raise ValueError(f"{path}: L{layer}: {e}") from e
    return forms, tuple(new)


def forms_of(donor: Files, plan: pack.Plan) -> tuple[str, ...]:
    """For each expert the donor holds, the form its widths ask for; the others stay. All three matrices from it where it holds all three:
    half of one encoding and half of another is something nobody has measured."""
    out = []
    for layer in range(pack.LAYERS):
        row = [STAY] * pack.EXPERTS
        seen = set[int]()
        for path, _ in donor.get(layer, ()):
            found = held(path, layer)
            if twice := sorted(seen & found.keys()):
                raise ValueError(f"L{layer}: experts {twice[:5]} lie in more than one piece, at other widths; a list of forms must say which is meant")
            seen |= found.keys()
            for e, widths in found.items():
                row[e] = next((form for form in (SAME, *AT, LIFT, DOWN) if gives(form, plan[layer][e], widths)), "")
                if not row[e]:
                    raise ValueError(f"{path}: expert {e} has widths {widths}, ours {plan[layer][e]}: no form takes it")
        out.append("".join(row))
    return tuple(out)


def held(path: Path, layer: int) -> dict[int, dict[str, int]]:
    """The experts of a donor's file and the widths of their matrices."""
    found: dict[int, dict[str, int]] = {}
    with safe_open(path, framework="numpy") as f:
        for key in f.keys():  # noqa: SIM118
            if key.endswith(".trellis"):
                head, e, w, _ = key.rsplit(".", 3)
                if head != f"layers.{layer}.ffn.experts":
                    raise ValueError(f"{path}: {key} is not of layer {layer}")
                found.setdefault(int(e), {})[w] = f.get_slice(key).get_shape()[-1] // 16
    return found


def gives(form: str, bits: pack.Bits, widths: dict[str, int]) -> bool:
    if form == LIFT and min(bits.gate, bits.down) >= DONOR_BITS or form == DOWN and bits.down >= DONOR_BITS:
        return False
    new = lifted(form, bits)
    return all(widths.get(w) == width for w, take, width in zip(pack.PROJECTIONS, from_donor(form, bits), (new.gate, new.gate, new.down), strict=True) if take)


def new_plan(banks: Path, plan: pack.Plan) -> bytes:
    data = json.loads((banks / pack.PLAN).read_bytes())
    for layer, widths in enumerate(plan):
        data["layers"][str(layer)] = {"k": "".join(str(b.gate) for b in widths), "k_down": "".join(str(b.down) for b in widths)}
    pairs = Counter(f"{b.gate}/{b.down}" for widths in plan for b in widths)
    data["summary"] = {"made_by": "tools/exl3_8card/lift_banks.py", "hist_2d": dict(sorted(pairs.items()))}
    out = (json.dumps(data, sort_keys=True) + "\n").encode()
    if pack.parse_plan(json.loads(out)) != plan:
        raise ValueError("the new plan does not read back")
    return out


def donor_files(donor: Path) -> Files:
    """What the donor's manifests name, layer by layer."""
    pieces = [donor] if (donor / "MANIFEST.sha256").exists() else sorted(p.parent for p in donor.glob("*/MANIFEST.sha256"))
    if not pieces:
        raise FileNotFoundError(f"{donor}: no MANIFEST.sha256, neither here nor in a folder of it")
    names, out = {f"L{n:02d}.safetensors": n for n in range(pack.LAYERS)}, dict[int, tuple[tuple[Path, str], ...]]()
    for piece in pieces:
        rows = [line.split() for line in (piece / "MANIFEST.sha256").read_text().splitlines()]
        if len({name for _, name in rows}) != len(rows) or any(name not in names or not pack.is_sha256(sha) for sha, name in rows):
            raise ValueError(f"{piece}/MANIFEST.sha256: needs one digest for each L<nn>.safetensors and nothing else")
        for sha, name in rows:
            out[names[name]] = (*out.get(names[name], ()), (piece / name, sha))
    for layer, files in out.items():
        count = Counter((e, *sorted(widths.items())) for path, _ in files for e, widths in held(path, layer).items())
        if twice := sorted({one[0] for one, n in count.items() if n > 1}):
            raise ValueError(f"L{layer}: experts {twice[:5]} lie in more than one piece of {donor}")
    return out


def record(bank: pack.Bank, e: int, j: int) -> Record:
    place = int(bank["local"][e])
    if place < 0:
        raise ValueError(f"expert {e} is not in this bank")
    width, start = int(bank["bits"][int(j == 2), place]), int(bank["off"][j, place]) * 2
    inputs, outputs = (pack.INTER, pack.H) if j == 2 else (pack.H, pack.INTER)
    shape = (outputs // 32, inputs // 16, 2, 16 * width)
    return Record(width, bank["tr"][start : start + int(np.prod(shape))].reshape(shape), bank["scales"][j, place])


def called(path: Path) -> str:
    return f"{path.parent.name}/{path.name}"


class Donor:
    """The records of one layer. ``forms`` and ``bits`` (ours) choose where an expert lies at two widths."""

    def __init__(self, files: Files, layer: int, forms: str, bits: pack.Layer) -> None:
        self.layer, self.home = layer, dict[int, tuple[str, safe_open]]()
        for path, sha256 in files.get(layer, ()):
            pack.verify(path, sha256)
            opened = safe_open(path, framework="numpy")
            self.home |= {e: (called(path), opened) for e, widths in held(path, layer).items() if e not in self.home or gives(forms[e], bits[e], widths)}

    def came_from(self, e: int) -> str:
        return self.home[e][0]

    def fields(self, e: int, j: int, width: int) -> dict[str, pack.Array]:
        if e not in self.home:
            raise ValueError(f"L{self.layer} expert {e}: no file of the donor holds it")
        prefix, file = f"layers.{self.layer}.ffn.experts.{e}.{pack.PROJECTIONS[j]}.", self.home[e][1]
        found = {field: file.get_tensor(prefix + field) for field in pack.FIELDS}
        for field, value in found.items():
            pack.check_tensor(prefix + field, value, width)
        return found

    def record(self, e: int, j: int, width: int) -> Record:
        found = self.fields(e, j, width)
        return Record(width, pack.in_strips(pack.PROJECTIONS[j], found["trellis"]), np.concatenate((found["suh"], found["svh"])))


@lru_cache(maxsize=1)
def sylvester() -> pack.Array:
    h = np.ones((1, 1), np.float32)
    while len(h) < 128:
        h = np.block([[h, h], [h, -h]])
    return h / np.float32(np.sqrt(128.0))


def block(found: Record, row: int, column: int) -> pack.Array:
    """Weights [128 inputs, 128 outputs] of the matrix, from input 128 row and output 128 column on."""
    inputs = found.strips.shape[1] * 16
    tiles = found.strips[4 * column : 4 * column + 4, 8 * row : 8 * row + 8]
    turned = np.concatenate([pack.inspect_strip(strip, found.width) for strip in tiles], 1).astype(np.float32)
    left, right = found.scales[128 * row :][:128], found.scales[inputs + 128 * column :][:128]
    return sylvester() @ turned @ sylvester() * left.astype(np.float32)[:, None] * right.astype(np.float32)


def distance(ours: Record, other: Record, seed: int) -> float:
    """The larger of two blocks' distances, one from each half of the output columns; which blocks depends on the seed."""
    columns, rows = ours.strips.shape[0] // 4, ours.strips.shape[1] // 8
    found = []
    for half in (0, 1):
        at = seed * 7 % rows, half * (columns // 2) + seed * 5 % (columns // 2)
        a, b = block(ours, *at), block(other, *at)
        found.append(float(((a - b) ** 2).sum() / (a**2).sum()))
    return max(found)


class Old:
    """A layer's packed banks, whole."""

    def __init__(self, job: Job, layer: int) -> None:
        cards = job.old_cards[layer]
        self.banks = [pack.read_bank(job.banks, layer, r, job.old_plan[layer], ids) for r, ids in enumerate(cards)]
        self.card = {e: r for r, ids in enumerate(cards) for e in ids}

    def record(self, e: int, j: int) -> Record:
        return record(self.banks[self.card[e]], e, j)


def build(job: Job, layer: int, rank: int, old: Old, donor: Donor | None) -> tuple[pack.Bank, list[float]]:
    """The bank, and how far each donor's matrix is from ours."""
    ids = job.cards[layer][rank]
    meta, length = pack.layout(job.plan[layer], ids, job.left_out(layer))
    bank = {**meta, "tr": np.empty(length, np.int16), "scales": np.zeros((3, pack.LOCAL, pack.H + pack.INTER), np.float16)}
    apart = []
    for e in ids:
        if meta["local"][e] < 0:
            continue
        for j, lift in enumerate(from_donor(job.forms[layer][e], job.old_plan[layer][e])):
            to, source = record(bank, e, j), old.record(e, j)
            if lift:
                assert donor is not None
                ours, source = source, donor.record(e, j, to.width)
                apart.append(distance(ours, source, e + 131 * j))
                if not apart[-1] < APART:
                    raise ValueError(f"L{layer} expert {e} {pack.PROJECTIONS[j]}: the donor's matrix is not ours, distance {apart[-1]:.2f}")
            if to.width != source.width:
                raise ValueError(f"L{layer} expert {e}: width {source.width} where the plan has {to.width}")
            to.strips[:], to.scales[:] = source.strips, source.scales
    return bank, apart


def donor_of(job: Job, layer: int) -> Donor | None:
    return Donor(job.donor, layer, job.forms[layer], job.old_plan[layer]) if donor_forms(job, layer) else None


def made_from(job: Job, layer: int) -> dict[str, object]:
    """All that decides a layer's four files."""
    return {
        "banks": [pack.bank_path(job.banks, layer, r).with_suffix(".sha256").read_text().strip() for r in range(pack.RANKS)],
        "plan": job.plan_sha,
        "cards": [list(ids) for ids in job.cards[layer]],
        "forms": job.forms[layer],
        "donor": [[called(path), sha] for path, sha in job.donor.get(layer, ())] if donor_forms(job, layer) else [],
    }


def donor_forms(job: Job, layer: int) -> bool:
    return any(any(from_donor(f, b)) for f, b in zip(job.forms[layer], job.old_plan[layer], strict=True))


def mark(root: Path, layer: int) -> Path:
    return root / f"L{layer:02d}.made.json"


def finished(job: Job, layer: int, root: Path | None) -> dict[str, list[str]] | None:
    """What stands in a layer's mark, if ``root`` holds this very layer."""
    if root is None or not mark(root, layer).exists():
        return None
    found = json.loads(mark(root, layer).read_bytes())
    return found if found["made_from"] == made_from(job, layer) else None


def record_sha256(bank: pack.Bank, e: int) -> str:
    """Of the expert's three records, w1, w3, w2, each its words in the bank's order and then its scales."""
    found = hashlib.sha256()
    for j in range(3):
        one = record(bank, e, j)
        found.update(np.ascontiguousarray(one.strips))
        found.update(one.scales.tobytes())
    return found.hexdigest()


def make_layer(job: Job, layer: int) -> tuple[int, str, list[float]]:
    """Makes the layer, or keeps it, or links it. Returns what was done, and how far each donor's matrix is from ours."""
    for root, what in ((job.out, "kept"), (job.after, "linked")):
        if (done := finished(job, layer, root)) is None or root is None:
            continue
        for r, sha256 in enumerate(done["sha256"]):
            pack.verify(pack.bank_path(root, layer, r), sha256)
        if root != job.out:
            clear(job.out, layer)
            for path in files_of(root, layer):
                os.link(path, job.out / path.name)
        return layer, what, []
    clear(job.out, layer)
    old, donor = Old(job, layer), donor_of(job, layer)
    digests, apart, experts = [], [], [["n", "", ""] for _ in range(pack.EXPERTS)]
    for rank in range(pack.RANKS):
        bank, found = build(job, layer, rank, old, donor)
        digests.append(pack.write_bank(job.out, layer, rank, bank, job.plan_sha))
        apart += found
        for e in job.cards[layer][rank]:
            if bank["local"][e] >= 0:
                form = job.forms[layer][e]
                experts[e] = [form, donor.came_from(e) if donor and any(from_donor(form, job.old_plan[layer][e])) else "packed", record_sha256(bank, e)]
    text = {"made_from": made_from(job, layer), "sha256": digests, "experts": experts}
    unfinished = mark(job.out, layer).with_suffix(".tmp")
    unfinished.write_text(json.dumps(text, separators=(",", ":")) + "\n")
    unfinished.replace(mark(job.out, layer))
    return layer, "made", apart


def files_of(root: Path, layer: int) -> list[Path]:
    """The mark last."""
    banks = [pack.bank_path(root, layer, r) for r in range(pack.RANKS)]
    return [*banks, *(p.with_suffix(".sha256") for p in banks), mark(root, layer)]


def drive_sha256(path: Path) -> str:
    """Of what the drive holds, not the page cache: a drive with media errors can give other bytes than were written."""
    found, buffer = hashlib.sha256(), mmap.mmap(-1, 16 * MIB)  # O_DIRECT needs an aligned buffer
    handle = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        os.fsync(handle)
        left = os.fstat(handle).st_size
        while left:
            if not (count := os.readv(handle, [buffer])):
                raise OSError(f"{path}: the drive ends {left} bytes early")
            found.update(memoryview(buffer)[:count])
            left -= count
    finally:
        os.close(handle)
    return found.hexdigest()


def from_drive(paths: list[Path], digests: list[str]) -> None:
    for path, wanted in zip(paths, digests, strict=True):
        if (found := drive_sha256(path)) != wanted:
            raise OSError(f"{path}: the drive gives SHA256 {found}, written was {wanted}. Nothing is written again: look at the drive")


def clear(out: Path, layer: int) -> None:
    """What a stopped run left of a layer in the folder it was making, the mark first."""
    for path in reversed(files_of(out, layer)):
        path.unlink(missing_ok=True)


def tiles_of(j: int, trellis: pack.Array) -> Iterator[tuple[int, int, pack.Array]]:
    """Strip, place in it and tiles, by counting through the checkpoint's columns: not the way the banks are written."""
    if j < 2:
        trellis = np.concatenate(list(trellis), 1)
    for column in range(trellis.shape[1]):
        yield column // 2, column % 2, trellis[:, column]


def check_layer(job: Job, layer: int) -> tuple[int, Counter[str]]:
    """OUT's banks as the loader reads them, against the packed banks and the donor's own tensors."""
    old, donor, count = Old(job, layer), donor_of(job, layer), Counter[str]()
    listed = finished(job, layer, job.out)
    if listed is None:
        raise ValueError(f"{mark(job.out, layer)}: this layer was made from something else")
    index, files = json.loads((job.out / "index.json").read_bytes()), files_of(job.out, layer)
    if pack.digest(mark(job.out, layer)) != index["experts_sha256"][layer]:
        raise ValueError(f"{mark(job.out, layer)}: SHA256 differs from index.json")
    receipts = [pack.digest(path) for path in files[pack.RANKS : -1]]
    from_drive(files, [*index["sha256"][layer], *receipts, index["experts_sha256"][layer]])
    for rank, ids in enumerate(job.cards[layer]):
        bank = pack.read_bank(job.out, layer, rank, job.plan[layer], ids)
        for e in ids:
            if e in job.left_out(layer):
                if bank["local"][e] != -1:
                    raise ValueError(f"L{layer} expert {e} should be in no bank")
                if listed["experts"][e] != ["n", "", ""]:
                    raise ValueError(f"L{layer} expert {e}: the list of sources gives it a record")
                count["left out"] += 1
                continue
            for j, lift in enumerate(from_donor(job.forms[layer][e], job.old_plan[layer][e])):
                found, what = record(bank, e, j), f"L{layer} expert {e} {pack.PROJECTIONS[j]}"
                if lift:
                    assert donor is not None
                    wanted = donor.fields(e, j, found.width)
                    same = all(np.array_equal(found.strips[s, :, t], tiles) for s, t, tiles in tiles_of(j, wanted["trellis"]))
                    scales = np.concatenate((wanted["suh"], wanted["svh"]))
                    count["matrices of the donor"] += 1
                else:
                    ours = old.record(e, j)
                    same, scales = np.array_equal(found.strips, ours.strips), ours.scales
                    count["matrices as they were"] += 1
                if not same or found.scales.tobytes() != scales.tobytes():
                    raise ValueError(f"{what} differs from {'the donor' if lift else 'the packed banks'}")
            form = job.forms[layer][e]
            source = donor.came_from(e) if donor and any(from_donor(form, job.old_plan[layer][e])) else "packed"
            if listed["experts"][e] != [form, source, record_sha256(bank, e)]:
                raise ValueError(f"L{layer} expert {e}: the list of sources says {listed['experts'][e]}")
    return layer, count


def on_card(plan: pack.Plan, cards: pack.Assignment, native: dict[int, frozenset[int]]) -> pack.Array:
    """[layers, cards] MiB of routed experts, as the loader lays them down: the trellis and the native records in steps of 2 MiB,
    and the scales at the kernels' full stride. ``native``: experts that come from their native records."""
    out = np.zeros((pack.LAYERS, pack.RANKS))
    for layer, ranks in enumerate(cards):
        gone = native.get(layer, frozenset())
        out[layer] += -(-len(gone) * native_bank.RECORD // (2 * MIB)) * 2
        for rank, ids in enumerate(ranks):
            if len(gone) < pack.EXPERTS:
                words = pack.layout(plan[layer], ids, gone)[1] * 2
                out[layer, rank] += -(-words // (2 * MIB)) * 2 + 3 * pack.LOCAL * (pack.H + pack.INTER) * 2 / MIB
    return out


def account(old: pack.Array, new: pack.Array) -> None:
    half = pack.LAYERS // 2
    for own, board in ((slice(0, half), "first"), (slice(half, None), "second")):
        a, b = old[own].sum(0), new[own].sum(0)
        print(f"the {board} stage, MiB of routed experts on each of its four cards")
        for name, row in (("before", a), ("after", b), ("more", b - a)):
            print(f"  {name:<7}" + " ".join(f"{v:>9.1f}" for v in row) + f"   fullest {row.max():.1f}, mean {row.mean():.1f}")


def native_ids(path: Path, cards: pack.Assignment) -> dict[int, frozenset[int]]:
    return {layer: frozenset(row.ids) for layer, row in native_bank.parse(path, cards).layers.items()}


def run(job: Job, layers: list[int], workers: int, work: Callable[[Job, int], T]) -> Iterator[T]:
    with ProcessPoolExecutor(workers, initializer=die_with_the_run) as pool:
        left = iter(layers)  # handed out one by one: after the first error no other layer is begun
        running = {pool.submit(work, job, layer) for layer in islice(left, workers)}
        while running:
            done, running = wait(running, return_when=FIRST_COMPLETED)
            for one in done:
                yield one.result()
            running |= {pool.submit(work, job, layer) for layer in islice(left, len(done))}


def die_with_the_run() -> None:
    """A worker whose run was killed would wait for ever for more work and keep OUT's lock (prctl, PR_SET_PDEATHSIG)."""
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL):
        raise OSError(ctypes.get_errno(), "prctl")


def make(job: Job, plan: bytes, workers: int, sources: dict[str, str], layers: list[int]) -> None:
    job.out.mkdir(mode=0o700, exist_ok=True)
    if (job.out / "index.json").exists():
        raise FileExistsError(f"{job.out} is finished; a new set needs a new folder")
    with (job.out / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # the workers hold it too, so nobody goes on beside one that outlived its run
        _make(job, plan, workers, sources, layers)


def _make(job: Job, plan: bytes, workers: int, sources: dict[str, str], layers: list[int]) -> None:
    size = {n: sum(pack.layout(job.plan[n], ids, job.left_out(n))[1] * 2 + 5_000_000 for ids in job.cards[n]) for n in layers}
    need = sum(size[n] for n in layers if finished(job, n, job.out) is None and finished(job, n, job.after) is None)
    if (free := shutil.disk_usage(job.out).free) < need + FREE:
        raise OSError(f"{job.out}: {need / 1e9:.1f} GB to write, {free / 1e9:.1f} free, {FREE / 1e9:.0f} must stay free")
    did, apart, began = Counter[str](), 0, time.monotonic()
    for layer, what, found in run(job, layers, workers, make_layer):
        did[what] += 1
        apart += len(found)
        far = f", {len(found)} matrices of the donor, distance from ours {np.median(found):.3f}, at most {max(found):.3f}" if found else ""
        print(f"L{layer:02d} {what}{far}; {time.monotonic() - began:.0f} s", flush=True)
    if len(layers) < pack.LAYERS:
        print(f"MADE {len(layers)} layers of {pack.LAYERS}, {need / 1e9:.1f} GB written now, {dict(did)}; no index.json, no loader takes {job.out} yet")
        return
    marks = [json.loads(mark(job.out, n).read_bytes()) for n in layers]
    (job.out / pack.PLAN).write_bytes(plan)
    index = {
        "format": pack.LIFTED,
        "plan": job.plan_sha,
        "assignment": job.cards,
        "left_out": [sorted(job.left_out(n)) for n in layers],
        "sha256": [m["sha256"] for m in marks],
        "made_from": sources,
        "experts_sha256": [pack.digest(mark(job.out, n)) for n in layers],
    }
    unfinished = job.out / "index.tmp"
    unfinished.write_text(json.dumps(index, sort_keys=True, separators=(",", ":")) + "\n")
    unfinished.replace(job.out / "index.json")
    pack.read_plan(job.out)
    came = Counter(source for m in marks for _, source, _ in m["experts"])
    print(f"MADE {pack.LAYERS * pack.RANKS} banks, {sum(size.values()) / 1e9:.1f} GB, {need / 1e9:.1f} of them written now; layers {dict(did)}; index {pack.digest(job.out / 'index.json')}")
    print("experts by source", dict(sorted((k or "left out", n) for k, n in came.items())))


def write_forms(banks: Path, donor: Path, out: Path) -> None:
    os.umask(0o077)
    forms = forms_of(donor_files(donor), pack.read_plan(banks))
    with out.open("x") as f:
        json.dump({"format": FORMAT, "banks_sha256": pack.digest(banks / "index.json"), "layers": forms}, f)
    print(f"{out}: forms {dict(sorted(Counter(''.join(forms)).items()))}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("forms", "account", "make", "check"))
    p.add_argument("banks", type=Path)
    p.add_argument("forms", type=Path)
    p.add_argument("donor", type=Path, nargs="?")
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--cards", type=Path)
    p.add_argument("--native", type=Path)
    p.add_argument("--after", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--layers", type=int, nargs="+")
    a = p.parse_args()
    layers = sorted(set(a.layers or range(pack.LAYERS)))
    if not set(layers) <= set(range(pack.LAYERS)):
        p.error(f"--layers {a.layers}: the model has {pack.LAYERS}")
    if a.what == "forms":
        write_forms(a.banks, a.forms, a.donor)
        return
    if (a.what == "account") != (a.donor is None) or (a.donor is None) != (a.out is None):
        p.error("account needs BANKS FORMS; make and check need BANKS FORMS DONOR OUT")
    os.umask(0o077)
    old_plan = pack.read_plan(a.banks)
    if pack.read_lifted(a.banks) is not None:
        raise ValueError(f"{a.banks}: these banks are already lifted; start from the packed ones")
    old_cards = config.ownership(json.loads((a.banks / "index.json").read_bytes()))
    cards = old_cards if a.cards is None else config.owners(json.loads(a.cards.read_bytes())["cards"])
    forms, plan = read_forms(a.forms, a.banks, old_plan)
    if a.what == "account":
        listed = {layer: frozenset(e for e, f in enumerate(row) if f == NATIVE) for layer, row in enumerate(forms) if NATIVE in row}
        native = listed if a.native is None else native_ids(a.native, cards)
        if any(ids - native.get(layer, frozenset()) for layer, ids in listed.items()):
            raise ValueError(f"{a.native} does not name every native expert of {a.forms}")
        print("forms", dict(sorted(Counter("".join(forms)).items())), "native", sum(map(len, native.values())))
        account(on_card(old_plan, old_cards, {}), on_card(plan, cards, native))
        return
    text = new_plan(a.banks, plan)
    files = donor_files(a.donor)
    job = Job(a.banks, a.out, forms, old_plan, old_cards, plan, cards, hashlib.sha256(text).hexdigest(), files, a.after)
    if a.what == "make":
        sources = {"banks": pack.digest(a.banks / "index.json"), "forms": pack.digest(a.forms)}
        for path in sorted({path.parent / "MANIFEST.sha256" for of_layer in files.values() for path, _ in of_layer}):
            sources[f"donor {path.parent.name}"] = pack.digest(path)
        print("donor", ", ".join(k[6:] for k in sources if k.startswith("donor ")), flush=True)
        make(job, text, a.workers, sources, layers)
        return
    if pack.read_plan(a.out) != plan or config.ownership(json.loads((a.out / "index.json").read_bytes())) != cards:
        raise ValueError(f"{a.out}: not the banks of these forms and cards")
    whole = [a.out / "index.json", a.out / pack.PLAN]
    from_drive(whole, [pack.digest(path) for path in whole])
    total = Counter[str]()
    for layer, count in run(job, layers, a.workers, check_layer):
        total += count
        print(f"L{layer:02d} right, read back from the drive", dict(count), flush=True)
    print("PASS", dict(total))


if __name__ == "__main__":
    main()
