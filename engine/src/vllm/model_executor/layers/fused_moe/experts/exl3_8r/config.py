# SPDX-License-Identifier: Apache-2.0
"""Parse the explicit opt-in and reject conflicting bank and pipeline layouts."""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from . import decode, native_bank, pack, split

KEYS = ("exl3_8r_packs", "exl3_8r_library")
NATIVE = "VLLM_V41_EXL3_NATIVE"


@dataclass(frozen=True, slots=True)
class Config:
    root: Path
    library: Path
    plan: pack.Plan
    assignment: pack.Assignment
    native: native_bank.NativeBank | None
    split: split.SplitBanks | None


def owners(raw: object) -> pack.Assignment:
    """[layers][4 cards][96 experts]: every expert on one card."""
    if not isinstance(raw, list) or len(raw) != pack.LAYERS:
        raise ValueError(f"EXL3 ownership needs {pack.LAYERS} layers")
    result = []
    for layer, ranks in enumerate(raw):
        if (
            not isinstance(ranks, list)
            or len(ranks) != 4
            or any(not isinstance(r, list) or len(r) != 96 for r in ranks)
        ):
            raise ValueError(f"EXL3 ownership L{layer} needs 4 x 96 experts")
        ids = [e for r in ranks for e in r]
        if any(type(e) is not int for e in ids) or sorted(ids) != list(range(384)):
            raise ValueError(f"EXL3 ownership L{layer} must cover 0..383 once")
        result.append(tuple(tuple(r) for r in ranks))
    return tuple(result)


def ownership(data: Mapping[str, object]) -> pack.Assignment:
    """``data``: index.json. An expert that lifted banks leave out still has its place here."""
    if data["format"] == pack.PACKED:
        known = data["plan"] == pack.PLAN_SHA
    else:
        known = data["format"] == pack.LIFTED  # pack.read_plan compares its plan's digest
    if not known:
        raise ValueError("EXL3 index has wrong format or plan")
    return owners(data["assignment"])


def check_left_out(root: Path, native: native_bank.NativeBank | None) -> None:
    """An expert that lies in no bank must come from its native record; the native index may name more of them."""
    if (made := pack.read_lifted(root)) is None:
        return
    for layer, gone in enumerate(made.left_out):
        row = None if native is None else native.layers.get(layer)
        if missing := gone - set(() if row is None else row.ids):
            raise ValueError(f"{root}: {len(missing)} experts of L{layer} lie in no bank and {NATIVE} does not name them")


def split_banks(boards: str, folder: str, root: Path, native: native_bank.NativeBank | None) -> split.SplitBanks:
    if decode.one_launch():
        raise ValueError(f"{split.SWITCH} has no form of VLLM_V41_EXL3_ONE's launch")
    if not Path(folder).is_absolute():
        raise ValueError(f"{split.SWITCH}={boards} needs an absolute {split.FOLDER}, got {folder!r}")
    found = split.parse(Path(folder).resolve(strict=True), root, boards)
    for layer, gone in found.left_out.items():
        row = None if native is None else native.layers.get(layer)
        if missing := gone - set(() if row is None else row.ids):
            raise ValueError(f"{found.root}: {len(missing)} experts of L{layer} lie in no part and {NATIVE} does not name them")
    return found


def parse(enabled: bool, extra: Mapping[str, object]) -> Config | None:
    chosen, folder = (os.environ.get(key, "") for key in (NATIVE, split.FOLDER))
    parts = split.chosen(os.environ.get(split.SWITCH, ""))
    if decode.sends_parts() and not parts:
        raise ValueError(f"{decode.SPLIT_SEND}=1 needs {split.SWITCH}")
    # Only the libraries that send have a form of four rows: a board in four parts would keep the other one and nobody would say so.
    if decode.rows4() and parts and not decode.sends_parts():
        raise ValueError(f"{decode.ROWS4}=1 with {split.SWITCH} needs {decode.SPLIT_SEND}=1")
    if not enabled:
        if parts:
            raise ValueError(f"{split.SWITCH} requires VLLM_V41_EXL3=1")
        if chosen:
            raise ValueError(f"{NATIVE} requires VLLM_V41_EXL3=1")
        if any(k in extra for k in KEYS):
            raise ValueError("EXL3 packs require VLLM_V41_EXL3=1")
        return None
    if any(k.startswith("nvfp4_8r_") for k in extra):
        raise ValueError("cannot mix EXL3 and NVFP4-8R routed weights")
    # Its kernel adds up the routes itself; EXL3's kernels hand on the finished sum.
    if os.environ.get("VLLM_V41_FFN_SUM", "0") == "1":
        raise ValueError("VLLM_V41_FFN_SUM needs the native NVFP4 experts, not EXL3")
    # The launch that only receives is that kernel's; without it nothing would be sent and nobody would say so.
    if os.environ.get("VLLM_V41_EXL3_SEND6", "0") == "1" and os.environ.get("VLLM_V41_SLIM_SETTLE6", "0") != "1":
        raise ValueError("VLLM_V41_EXL3_SEND6=1 needs VLLM_V41_SLIM_SETTLE6=1")
    paths = []
    for key in KEYS:
        value = extra.get(key)
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(f"VLLM_V41_EXL3=1 needs absolute {key}")
        paths.append(Path(value).resolve(strict=True))
    root, library = paths
    if not library.is_file():
        raise ValueError(f"expected EXL3 shared library at {library}")
    index = json.loads((root / "index.json").read_bytes())
    assignment = ownership(index)
    if chosen and not Path(chosen).is_absolute():
        raise ValueError(f"{NATIVE} needs an absolute path, got {chosen!r}")
    native = native_bank.parse(Path(chosen).resolve(strict=True), assignment) if chosen else None
    check_left_out(root, native)
    return Config(root, library, pack.read_plan(root), assignment, native, split_banks(parts, folder, root, native) if parts else None)
