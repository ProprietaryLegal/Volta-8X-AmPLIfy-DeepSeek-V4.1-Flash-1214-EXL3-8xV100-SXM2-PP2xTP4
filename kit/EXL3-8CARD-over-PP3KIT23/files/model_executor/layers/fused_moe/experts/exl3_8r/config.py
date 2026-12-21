# SPDX-License-Identifier: Apache-2.0
"""Parse the explicit opt-in and reject conflicting bank and pipeline layouts."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from . import pack

KEYS = ("exl3_8r_packs", "exl3_8r_library")


@dataclass(frozen=True, slots=True)
class Config:
    root: Path
    library: Path
    plan: pack.Plan
    assignment: pack.Assignment


def ownership(data: Mapping[str, object]) -> pack.Assignment:
    raw = data["assignment"]
    if data["format"] != "exl3-8r-v1" or data["plan"] != pack.PLAN_SHA:
        raise ValueError("EXL3 index has wrong format or plan")
    if not isinstance(raw, list) or len(raw) != 40:
        raise ValueError("EXL3 ownership needs 40 layers")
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


def parse(enabled: bool, extra: Mapping[str, object]) -> Config | None:
    if not enabled:
        if any(k in extra for k in KEYS):
            raise ValueError("EXL3 packs require VLLM_V41_EXL3=1")
        return None
    if any(k.startswith("nvfp4_8r_") for k in extra):
        raise ValueError("cannot mix EXL3 and NVFP4-8R routed weights")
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
    return Config(root, library, pack.read_plan(root), ownership(index))
