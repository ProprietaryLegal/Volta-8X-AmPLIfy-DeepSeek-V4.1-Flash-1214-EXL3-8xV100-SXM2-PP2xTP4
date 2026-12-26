# SPDX-License-Identifier: Apache-2.0
"""Banks in which every EXL3 expert lies in four parts, one on each card, instead of whole on one.

VLLM_V41_EXL3_SPLIT=p, y or yp: the boards whose layers lie in parts; VLLM_V41_EXL3_SPLIT_BANKS=<folder>: where the parts are.

An expert is cut along its hidden width: 2,304 = 18 blocks of 128, the length of EXL3's transform. A card has five of them or four, computes
their part of gate and up from the whole input, and with it a part of down's sum over the whole output. The four-card sum joins the parts, as it
joins whole experts today. Every word of a record stays as it is and lies on one card; only the two long scales lie on all four.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from safetensors import safe_open
from safetensors.numpy import save_file

from .pack import EXPERTS, INTER, LAYERS, PLAN, RANKS, Array, Bank, H, Layer, bank_path, digest, verify

SPLIT = "exl3-8r-v3"
BLOCK = 128
MOST = 5  # blocks of an expert on one card
PITCH = H + MOST * BLOCK  # half floats of one matrix's scales: gate and up 5,120 inputs then outputs, down 640 inputs then outputs
assert INTER == 18 * BLOCK
SWITCH, FOLDER = "VLLM_V41_EXL3_SPLIT", "VLLM_V41_EXL3_SPLIT_BANKS"
# A board's layers. The form goes with the layer, not with the card: a prompt tail's copies of Y's last layers on P are as they are on Y.
BOARDS: Mapping[str, range] = {"y": range(20), "p": range(20, LAYERS)}
Record: TypeAlias = tuple[Array, Array]  # strips [output columns / 32, inputs / 16, 2 tiles, 16 x width], scales: inputs, then outputs


@dataclass(frozen=True, slots=True)
class SplitBanks:
    """The layers whose EXL3 experts lie in parts; every other layer has its whole banks."""

    root: Path
    plan: str  # digest of the plan they follow, the whole banks' own
    left_out: Mapping[int, frozenset[int]]  # a layer: its experts that lie in no bank, since they are held natively


def receipts(root: Path, layer: int) -> list[str]:
    return [bank_path(root, layer, rank).with_suffix(".sha256").read_text().strip() for rank in range(RANKS)]


def chosen(value: str) -> str:
    """The boards the switch names, each a key of BOARDS; none when it is off."""
    if value not in ("", "0", *BOARDS, "yp"):
        raise ValueError(f"{SWITCH} must be 0, p, y or yp, got {value!r}")
    return value.strip("0")


def index_path(root: Path, board: str) -> Path:
    return root / f"index-{board}.json"


def write_index(root: Path, board: str, left_out: Mapping[int, frozenset[int]]) -> None:
    """Last of all: a board without it is not finished. Each has its own, so that one can serve while the other is made."""
    if sorted(left_out) != list(BOARDS[board]):
        raise ValueError(f"board {board} has layers {BOARDS[board]}, got {sorted(left_out)}")
    path = index_path(root, board)
    if path.exists():
        raise FileExistsError(path)
    gone = {str(layer): sorted(left_out[layer]) for layer in sorted(left_out)}
    found = {layer: receipts(root, int(layer)) for layer in gone}
    path.write_text(json.dumps({"format": SPLIT, "plan": digest(root / PLAN), "left_out": gone, "sha256": found}) + "\n")


def parse(root: Path, whole: Path, boards: str) -> SplitBanks:
    """``whole``: the folder of whole banks that the other layers come from. Both must follow one plan."""
    plan = digest(whole / PLAN)
    left_out: dict[int, frozenset[int]] = {}
    for board in boards:
        path = index_path(root, board)
        data = json.loads(path.read_bytes())
        if data["format"] != SPLIT or data["plan"] != plan:
            raise ValueError(f"{path}: not split banks of the plan of {whole}")
        found = {int(name): frozenset(ids) for name, ids in data["left_out"].items()}
        if sorted(found) != list(BOARDS[board]) or any(type(e) is not int or not 0 <= e < EXPERTS for ids in found.values() for e in ids):
            raise ValueError(f"{path}: not the layers of board {board}, or no such experts")
        if data["sha256"] != {str(layer): receipts(root, layer) for layer in found}:
            raise ValueError(f"{path}: other files than those it names")
        left_out |= found
    return SplitBanks(root, plan, left_out)


def blocks(expert: int, rank: int) -> range:
    """The blocks of the hidden width that ``rank`` has: five on cards 0 and 1 for an even expert, on 2 and 3 for an odd one."""
    if not 0 <= expert < EXPERTS or not 0 <= rank < RANKS:
        raise ValueError(f"no part {rank} of expert {expert}")
    sizes = (4, 4, 5, 5) if expert % 2 else (5, 5, 4, 4)
    first = sum(sizes[:rank])
    return range(first, first + sizes[rank])


def layout(bits: Layer, rank: int, gone: frozenset[int] = frozenset()) -> tuple[Bank, int]:
    """Everything of a bank but its words and scales, and the number of int16 words. ``gone``: experts that no bank holds."""
    held = [e for e in range(EXPERTS) if e not in gone]
    if not held:
        raise ValueError("no EXL3 expert left")
    local: NDArray[np.int32] = np.full(EXPERTS, -1, np.int32)
    local[held] = np.arange(len(held))
    parts: NDArray[np.int32] = np.array([len(blocks(e, rank)) for e in held], np.int32)
    widths: NDArray[np.int32] = np.array([(bits[e].gate, bits[e].down) for e in held], np.int32).T.copy()
    lengths = widths[[0, 0, 1]].astype(np.int64) * parts * (H * BLOCK // 32)  # uint32 words
    off = (lengths.cumsum() - lengths.ravel()).reshape(3, len(held))
    return {"local": local, "blocks": parts, "bits": widths, "off": off}, int(lengths.sum()) * 2


def cut(record: Record, j: int, part: range) -> Record:
    """One card's part of matrix ``j`` (0 gate, 1 up, 2 down): whole strips of gate and up, a stretch of every strip of down."""
    strips, scales = record
    inputs = strips.shape[1] * 16
    here = slice(part.start * BLOCK, part.stop * BLOCK)
    if j == 2:
        return strips[:, here.start // 16 : here.stop // 16], np.concatenate((scales[:inputs][here], scales[inputs:]))
    return strips[here.start // 32 : here.stop // 32], np.concatenate((scales[:inputs], scales[inputs:][here]))


def at(bank: Bank, expert: int, j: int) -> tuple[Array, Array, Array]:
    """Views of a matrix's part in its bank: strips, input scales, output scales."""
    place = int(bank["local"][expert])
    if place < 0:
        raise ValueError(f"expert {expert} is not in this bank")
    hidden = int(bank["blocks"][place]) * BLOCK
    inputs, outputs = (hidden, H) if j == 2 else (H, hidden)
    shape = (outputs // 32, inputs // 16, 2, 16 * int(bank["bits"][int(j == 2), place]))
    start = int(bank["off"][j, place]) * 2
    scales = bank["scales"][j, place]
    out = MOST * BLOCK if j == 2 else H
    return bank["tr"][start : start + int(np.prod(shape))].reshape(shape), scales[:inputs], scales[out : out + outputs]


def put(bank: Bank, expert: int, rank: int, j: int, record: Record) -> None:
    """``record``: the whole matrix."""
    strips, scales = cut(record, j, blocks(expert, rank))
    to, left, right = at(bank, expert, j)
    if to.shape != strips.shape or len(scales) != len(left) + len(right):
        raise ValueError(f"expert {expert} matrix {j}: part {strips.shape} where the plan has {to.shape}")
    to[:], left[:], right[:] = strips, scales[: len(left)], scales[len(left) :]


def empty(bits: Layer, rank: int, gone: frozenset[int] = frozenset()) -> Bank:
    meta, length = layout(bits, rank, gone)
    return {**meta, "tr": np.empty(length, np.int16), "scales": np.zeros((3, len(meta["blocks"]), PITCH), np.float16)}


def write(root: Path, layer: int, rank: int, bank: Bank, plan: str, source: str) -> str:
    """``plan``: digest of the plan these widths follow; ``source``: digests of the whole banks. Returns the file's own digest."""
    path = bank_path(root, layer, rank)
    if path.exists():
        raise FileExistsError(path)
    save_file(bank, path, metadata={"format": SPLIT, "plan": plan, "key": path.name, "source": source})
    found = digest(path)
    path.with_suffix(".sha256").write_text(found + "\n")
    return found


def read(root: Path, layer: int, rank: int, bits: Layer, plan: str, gone: frozenset[int] = frozenset()) -> Bank:
    path = bank_path(root, layer, rank)
    verify(path, path.with_suffix(".sha256").read_text().strip())
    meta, length = layout(bits, rank, gone)
    with safe_open(path, framework="numpy") as f:
        said = f.metadata() or {}
        if (said.get("format"), said.get("plan"), said.get("key")) != (SPLIT, plan, path.name) or set(f.keys()) != {*meta, "tr", "scales"}:
            raise ValueError(f"{path}: not a split bank of this plan")
        bank = {key: f.get_tensor(key) for key in f.keys()}  # noqa: SIM118
    for key, expected in meta.items():
        if bank[key].dtype != expected.dtype or not np.array_equal(bank[key], expected):
            raise ValueError(f"{path}: invalid {key} for this card and plan")
    for key, shape, dtype in (("tr", (length,), "int16"), ("scales", (3, len(meta["blocks"]), PITCH), "float16")):
        if bank[key].shape != shape or bank[key].dtype != dtype:
            raise ValueError(f"{path}: {key} expected shape {shape} {dtype}")
    if not np.isfinite(bank["scales"]).all():
        raise ValueError(f"{path}: non-finite scales")
    return bank


def without(bank: Bank, bits: Layer, rank: int, gone: frozenset[int]) -> Bank:
    """The bank as if ``gone`` had never been in it: ``bits`` and ``rank`` are those it was read with."""
    local = bank["local"]
    kept = np.flatnonzero(local >= 0)
    left = np.array([e for e in kept.tolist() if e not in gone], np.int64)
    if len(left) == len(kept):
        return bank
    meta, length = layout(bits, rank, frozenset(range(EXPERTS)) - frozenset(left.tolist()))
    old, out = local[left], np.empty(length, np.int16)
    sizes = meta["bits"][[0, 0, 1]].astype(np.int64) * meta["blocks"] * (H * BLOCK // 16)
    for j in range(3):
        for to, start, size in zip(meta["off"][j] * 2, bank["off"][j, old] * 2, sizes[j], strict=True):
            out[to : to + size] = bank["tr"][start : start + size]
    return {**meta, "tr": out, "scales": bank["scales"].take(old, 1)}  # by index alone numpy would lay them out in another order
