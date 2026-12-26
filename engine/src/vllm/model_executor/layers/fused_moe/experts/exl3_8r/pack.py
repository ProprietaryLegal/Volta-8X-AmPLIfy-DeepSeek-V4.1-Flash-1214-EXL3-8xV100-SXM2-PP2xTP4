# SPDX-License-Identifier: Apache-2.0
"""Avifenesh 1214 TP2 rank blocks -> resident whole experts for PP2 x TP4."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray
from safetensors import safe_open
from safetensors.numpy import save_file

PLAN = "exl3_moe_plan.json"
PLAN_SHA = "955d3dc3cf8198102efc77da4791250e496251b8ac751aba203bcfef780facd6"
MANIFEST_SHA = "1c76a8ea456e531308477bd3e879cc77c573908fd5cd0bc600ceac07456e3bf2"
H, INTER, LOCAL = 5120, 2304, 96
LAYERS, EXPERTS, RANKS = 40, 384, 4
PACKED, LIFTED = "exl3-8r-v1", "exl3-8r-v2"  # whole banks, and banks without the experts that run in the official format
PROJECTIONS = ("w1", "w3", "w2")
FIELDS = ("trellis", "suh", "svh", "mul1")
Array: TypeAlias = NDArray[np.generic]
Bank: TypeAlias = dict[str, Array]
Assignment: TypeAlias = tuple[tuple[tuple[int, ...], ...], ...]


class Reader(Protocol):
    def keys(self) -> list[str]: ...
    def get_tensor(self, key: str) -> Array: ...


@dataclass(frozen=True, slots=True)
class Bits:
    gate: int
    down: int

    def __post_init__(self) -> None:
        if self.gate not in range(2, 6) or self.down not in range(2, 6):
            raise ValueError(f"unsupported EXL3 width {self}")

    @property
    def units(self) -> int:
        return self.gate * 2 + self.down


Layer: TypeAlias = tuple[Bits, ...]
Plan: TypeAlias = tuple[Layer, ...]


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path: Path, expected: str) -> None:
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"{path}: SHA256 {actual}, expected {expected}")


def parse_plan(data: Mapping[str, object]) -> Plan:
    required = dict(
        format="exl3_moe_plan",
        version=1,
        base_model="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        codebook="mul1",
        num_layers=LAYERS,
        num_experts=384,
        hidden_size=H,
        moe_intermediate_size=INTER,
    )
    for name, wanted in required.items():
        if data.get(name) != wanted:
            raise ValueError(f"{PLAN} needs {name}={wanted}, got {data.get(name)}")
    layers = data["layers"]
    if not isinstance(layers, dict) or set(layers) != {str(i) for i in range(LAYERS)}:
        raise ValueError(f"{PLAN} needs exactly layers 0..{LAYERS - 1}")
    out = []
    for i in range(LAYERS):
        layer = layers[str(i)]
        if not isinstance(layer, dict) or "k" not in layer:
            raise ValueError(f"{PLAN} layer {i} missing k")
        k = layer["k"]
        d = layer.get("k_down", k)
        for field, widths in (("k", k), ("k_down", d)):
            if (
                not isinstance(widths, str)
                or len(widths) != 384
                or set(widths) - set("2345")
            ):
                raise ValueError(f"{PLAN} layer {i} {field}: need 384 widths in 2..5")
        assert isinstance(d, str) and isinstance(k, str)
        out.append(tuple(Bits(int(a), int(b)) for a, b in zip(k, d, strict=True)))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class Lifted:
    """What index.json says of banks that lift_banks.py made from the packed ones: other widths, some experts in no bank."""

    plan: str  # sha256 of their own plan
    left_out: tuple[frozenset[int], ...]  # a layer: experts that lie in no bank, since they are held natively
    sha256: tuple[tuple[str, ...], ...]  # a layer: of its four files


def is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and not set(value) - set("0123456789abcdef")


def read_lifted(root: Path) -> Lifted | None:
    """None: a checkpoint, or banks of pack_1214.py."""
    index = root / "index.json"
    if not index.exists():
        return None
    data = json.loads(index.read_bytes())
    if data["format"] == PACKED:
        return None
    if data["format"] != LIFTED:
        raise ValueError(f"{index}: unknown format {data['format']!r}")
    gone, digests = data["left_out"], data["sha256"]
    if not is_sha256(data["plan"]) or len(gone) != LAYERS or len(digests) != LAYERS:
        raise ValueError(f"{index}: needs a plan digest and {LAYERS} layers")
    for layer in range(LAYERS):
        ids = gone[layer]
        if any(type(e) is not int or not 0 <= e < EXPERTS for e in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"{index}: L{layer} leaves out no such experts")
        if len(digests[layer]) != RANKS or not all(map(is_sha256, digests[layer])):
            raise ValueError(f"{index}: L{layer} needs {RANKS} digests")
    return Lifted(data["plan"], tuple(map(frozenset, gone)), tuple(map(tuple, digests)))


def read_plan(source: Path) -> Plan:
    data = (source / PLAN).read_bytes()
    plan = parse_plan(json.loads(data))
    made = read_lifted(source)
    if hashlib.sha256(data).hexdigest() != (PLAN_SHA if made is None else made.plan):
        whose = "Avifenesh 982bd4a31a" if made is None else f"{source / 'index.json'}"
        raise ValueError(f"{source / PLAN}: SHA256 differs from {whose}")
    return plan


def checked_layer(root: Path, layer: int) -> Path:
    manifest = root / "MANIFEST.sha256"
    verify(manifest, MANIFEST_SHA)
    hashes = {
        name: sha
        for sha, name in (
            line.split(maxsplit=1) for line in manifest.read_text().splitlines()
        )
    }
    path = root / f"model-exl3-L{layer:02d}.safetensors"
    verify(path, hashes[path.name])
    return path


def teacher(path: Path) -> NDArray[np.float64]:
    with np.load(path, allow_pickle=False) as data:
        phases = data["phases"].tolist()
        if phases.count("teacher") != 1:
            raise ValueError(f"{path}: need one teacher phase")
        counts = data["counts"][phases.index("teacher")].astype(np.float64)
    if (
        counts.shape != (40, 384)
        or not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts.sum(1) <= 0).any()
    ):
        raise ValueError(
            f"{path}: need finite nonnegative teacher counts [40,384] per layer"
        )
    return counts


def place(plan: Plan, counts: NDArray[np.float64]) -> Assignment:
    """Descending size quartets. Match large records to light cards.

    Equal-byte records can freely swap ranks. Match high traffic to low
    cumulative traffic within each quartet's equal-size runs.
    """
    output = []
    for layer, bits in enumerate(plan):
        if layer % 20 == 0:
            size = [0] * 4
        load = [0.0] * 4
        ranks: list[list[int]] = [[], [], [], []]
        order = sorted(range(384), key=lambda e: (-bits[e].units, -counts[layer, e]))
        for i in range(0, 384, 4):
            cards = sorted(range(4), key=lambda r: (size[r], load[r]))
            group = order[i : i + 4]
            for units in sorted({bits[e].units for e in group}, reverse=True):
                experts = [e for e in group if bits[e].units == units]
                chosen, cards = cards[: len(experts)], cards[len(experts) :]
                for rank, expert in zip(
                    sorted(chosen, key=load.__getitem__), experts, strict=True
                ):
                    size[rank] += units
                    load[rank] += counts[layer, expert] * units
                    ranks[rank].append(expert)
        output.append(tuple(tuple(ids) for ids in ranks))
    return tuple(output)


def require_keys(keys: set[str], layer: int) -> None:
    expected = {
        f"layers.{layer}.ffn.experts.{e}.{w}.{field}"
        for e in range(384)
        for w in PROJECTIONS
        for field in FIELDS
    }
    actual = {name for name in keys if ".ffn.experts." in name}
    if expected != actual:
        raise ValueError(
            f"L{layer} missing {sorted(expected - actual)[:5]}, "
            f"unexpected {sorted(actual - expected)[:5]}"
        )


def check_tensor(key: str, value: Array, bits: int) -> None:
    _, w, field = key.rsplit(".", 2)
    if bits not in range(2, 6):
        raise ValueError(f"{key}: unsupported width {bits}")
    rows, cols = (INTER, H) if w == "w2" else (H, INTER)
    trellis = (INTER // 16, H // 16) if w == "w2" else (2, H // 16, INTER // 32)
    shapes: dict[str, tuple[str, tuple[int, ...]]] = {
        "suh": ("float16", (rows,)),
        "svh": ("float16", (cols,)),
        "mul1": ("int32", ()),
        "trellis": ("int16", (*trellis, 16 * bits)),
    }
    dtype, shape = shapes[field]
    if value.shape != shape or value.dtype != dtype:
        raise ValueError(
            f"{key}: shape {value.shape} {value.dtype}, "
            f"expected {shape} {dtype} at width {bits}"
        )
    if field == "mul1" and int(value.item()) & 0xFFFFFFFF != 0x83DCD12D:
        raise ValueError(f"{key}: wrong mul1 marker {value.item()}")
    if field in ("suh", "svh") and not np.isfinite(value).all():
        raise ValueError(f"{key}: non-finite scale")


def validate_layer(f: Reader, layer: int, bits: Layer) -> None:
    require_keys(set(f.keys()), layer)
    for expert, b in enumerate(bits):
        for w in PROJECTIONS:
            for field in FIELDS:
                key = f"layers.{layer}.ffn.experts.{expert}.{w}.{field}"
                check_tensor(key, f.get_tensor(key), b.down if w == "w2" else b.gate)


def layout(
    bits: Layer, ids: tuple[int, ...], gone: frozenset[int] = frozenset()
) -> tuple[Bank, int]:
    """``gone``: experts of this card that its bank does not hold. The others close ranks; the kernels' strides stay
    those of 96, and places after the last hold width 2 and offset 0, as native_bank.without leaves them."""
    if len(set(ids)) != LOCAL or len(ids) != LOCAL or min(ids) < 0 or max(ids) >= EXPERTS:
        raise ValueError("expected 96 distinct expert IDs in 0..383")
    held = [e for e in ids if e not in gone]
    if not held:
        raise ValueError("no EXL3 expert left on this card")
    n = len(held)
    local: NDArray[np.int32] = np.full(EXPERTS, -1, dtype=np.int32)
    local[held] = np.arange(n)
    widths: NDArray[np.int32] = np.full((2, LOCAL), 2, dtype=np.int32)
    widths[:, :n] = np.array([(bits[e].gate, bits[e].down) for e in held]).T
    # Offsets are relative to each layer, in uint32 words.
    lengths = widths[[0, 0, 1], :n].astype(np.int64) * (H * INTER // 32)
    off: NDArray[np.int64] = np.zeros((3, LOCAL), dtype=np.int64)
    off[:, :n] = (lengths.cumsum() - lengths.ravel()).reshape(3, n)
    return {"local": local, "bits": widths, "off": off}, int(lengths.sum()) * 2


def in_strips(w: str, trellis: Array) -> Array:
    """A matrix of the checkpoint in the kernels' order: strips of 32 output columns, consecutive, each along its inputs."""
    k = trellis.shape[-1]
    if w == "w2":
        return trellis.reshape(INTER // 16, H // 32, 2, k).transpose(1, 0, 2, 3)
    # Rank-blocked gate/up. Keep the two 1,152-column runs consecutive.
    runs = trellis.reshape(2, H // 16, INTER // 64, 2, k).transpose(0, 2, 1, 3, 4)
    return runs.reshape(INTER // 32, H // 16, 2, k)


def assemble(f: Reader, layer: int, bits: Layer, ids: tuple[int, ...]) -> Bank:
    require_keys(set(f.keys()), layer)
    bank, length = layout(bits, ids)
    tr: NDArray[np.int16] = np.empty(length, dtype=np.int16)
    scales: NDArray[np.float16] = np.empty((3, LOCAL, H + INTER), dtype=np.float16)
    for j, w in enumerate(PROJECTIONS):
        for i, e in enumerate(ids):
            prefix = f"layers.{layer}.ffn.experts.{e}.{w}."
            k = bits[e].down if w == "w2" else bits[e].gate
            values = {field: f.get_tensor(prefix + field) for field in FIELDS}
            for field, t in values.items():
                check_tensor(prefix + field, t, k)
            u = values["suh"]
            scales[j, i, : u.size] = u
            scales[j, i, u.size :] = values["svh"]
            a = in_strips(w, values["trellis"])
            start = int(bank["off"][j, i]) * 2
            tr[start : start + a.size].reshape(a.shape)[:] = a
    return {**bank, "tr": tr, "scales": scales}


def bank_path(root: Path, layer: int, rank: int) -> Path:
    return root / f"L{layer:02d}-tp{rank}.safetensors"


def write_bank(root: Path, layer: int, rank: int, bank: Bank, plan: str) -> str:
    """``plan``: the digest of the plan these widths follow. Returns the file's own."""
    path = bank_path(root, layer, rank)
    receipt = path.with_suffix(".sha256")
    if path.exists() or receipt.exists():
        raise FileExistsError(path)
    root.mkdir(exist_ok=True, parents=True)
    save_file(bank, path, metadata={"plan": plan, "key": path.name})
    found = digest(path)
    with receipt.open("x") as f:
        print(found, file=f)
    return found


def read_bank(
    root: Path, layer: int, rank: int, bits: Layer, ids: tuple[int, ...]
) -> Bank:
    path, made = bank_path(root, layer, rank), read_lifted(root)
    receipt = path.with_suffix(".sha256").read_text().strip()
    if made is not None and receipt != made.sha256[layer][rank]:
        raise ValueError(f"{path}: its receipt is not the digest in index.json")
    verify(path, receipt)
    plan, gone = (PLAN_SHA, frozenset[int]()) if made is None else (made.plan, made.left_out[layer])
    meta, length = layout(bits, ids, gone)
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != {"plan": plan, "key": path.name} or set(f.keys()) != {
            *meta,
            "tr",
            "scales",
        }:
            raise ValueError(f"{path}: wrong EXL3 bank or missing fields")
        bank = {key: f.get_tensor(key) for key in f.keys()}  # noqa: SIM118
    for key, expected in meta.items():
        if bank[key].dtype != expected.dtype or not np.array_equal(bank[key], expected):
            raise ValueError(f"{path}: invalid {key} for this rank / plan")
    for key, shape, dtype in (
        ("tr", (length,), "int16"),
        ("scales", (3, LOCAL, H + INTER), "float16"),
    ):
        if bank[key].shape != shape or bank[key].dtype != dtype:
            raise ValueError(f"{path}: {key} expected shape {shape} {dtype}")
    if not np.isfinite(bank["scales"]).all():
        raise ValueError(f"{path}: non-finite scales")
    return bank


@lru_cache(maxsize=1)
def _mul1() -> NDArray[np.float16]:
    products = np.arange(65536, dtype=np.uint32) * np.uint32(0x83DCD12D)
    byte_sum = products.view(np.uint8).reshape(-1, 4).sum(axis=1)
    inv, bias = (
        np.array([0x1EEE, 0xC931], dtype=np.uint16).view(np.float16).astype(np.float32)
    )
    return ((1024 + byte_sum.astype(np.float32)) * inv + bias).astype(np.float16)


def inspect_strip(strip: Array, bits: int) -> NDArray[np.float16]:
    """Host inspection of a packed pair of tiles, independent of Torch."""
    words = np.ascontiguousarray(strip).view(np.uint32)
    end: NDArray[np.int64] = np.arange(1, 257) * bits
    pos: NDArray[np.int64] = (end - 1) // 32
    pair = (words[..., pos - 1].astype(np.uint64) << 32) | words[..., pos]
    states = (pair >> ((-end) % 32).astype(np.uint64)) & 65535
    # 8 column pairs, four thread positions, two column halves,
    # two row halves and two adjacent rows per fragment.
    vals = _mul1()[states].reshape(-1, 2, 8, 4, 2, 2, 2)
    return cast(
        NDArray[np.float16], vals.transpose(0, 5, 3, 6, 1, 4, 2).reshape(-1, 32)
    )
