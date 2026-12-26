# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_TWICE=<folder>: a think-twice add-on for DeepSeek-V4.1-Flash, read and checked.

An add-on (public form ``sushi-dsv41-loop-v1``) holds, for the CORE layers that run again
and the CODA layers behind them, a small correction at seven places of a layer; for every
further pass a MIXER, which makes the pass's entry from the state that entered the core the
first time (the anchor) and the state that left it; and a stop rule. This file reads the
folder into types that carry every fact the engine needs, and has the mathematics between
two passes. It knows no board and no stage: who runs which layer asks
``AddOn.corrections[layer]`` for that layer's share on this card.

A round that thinks twice, for each of its rows:

    pass 0       the core as the plain model runs it, no correction:       S0
    pass 1, 2    the core again from ``enter(anchor, S of the pass before)``
                 with the corrections and with windows of its own:          S1, S2
    then once    the coda from ``choose(...)``: a row outside thinking goes on from S0
                 untouched and without corrections, every other row from its last
                 pass, pushed away from the pass before it, with corrections

A correction adds ``(x A) B`` to what a projection gives, with A of 24 columns. The file's
scale of 2 is multiplied into B before B is rounded:

    wq_a, wkv      every card has the whole projection: the whole correction
    wq_b, w1, w3   a card has a quarter of the columns: a quarter of B's columns
    wo_b, w2       a card reads a quarter of the input and its sum with the other three
                   is the projection: a quarter of A's rows, added before that sum
"""

from __future__ import annotations

import enum
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, NamedTuple

import torch
from torch import Tensor

from vllm.v1.core.sched.v41_twice import THINKING_ENDS

FORMAT: Final = "sushi-dsv41-loop-v1"
HIDDEN: Final = 5120
STREAMS: Final = 4
CARDS: Final = 4


class AddOnError(ValueError):
    """The folder is not an add-on this engine can run as its makers meant it."""


class Split(enum.Enum):
    WHOLE = "whole"
    COLUMNS = "columns"
    ROWS = "rows"


class Site(enum.Enum):
    """A corrected place: the add-on's name, input and output width, and how a card holds it."""

    QUERY_LOW = ("attn.linears.wq_a", 5120, 1280, Split.WHOLE)
    QUERY_HIGH = ("attn.linears.wq_b", 1280, 32768, Split.COLUMNS)
    WINDOW = ("attn.linears.wkv", 5120, 512, Split.WHOLE)
    OUT = ("attn.linears.wo_b", 8192, 5120, Split.ROWS)
    SHARED_GATE = ("ffn.shared_experts.w1", 5120, 2304, Split.COLUMNS)
    SHARED_UP = ("ffn.shared_experts.w3", 5120, 2304, Split.COLUMNS)
    SHARED_DOWN = ("ffn.shared_experts.w2", 2304, 5120, Split.ROWS)

    def __init__(self, tensor: str, width_in: int, width_out: int, split: Split) -> None:
        self.tensor, self.width_in, self.width_out, self.split = tensor, width_in, width_out, split


class Correction(NamedTuple):
    """One place's share on one card: add ``(x @ a) @ b``."""

    a: Tensor
    b: Tensor

    def reference(self, x: Tensor) -> Tensor:
        """The slow form, in FP32, that ``add_to`` is compared with."""
        return (x.float() @ self.a.float()) @ self.b.float()

    def add_to(self, y: Tensor, x: Tensor, on: Tensor | None = None) -> Tensor:
        """``y`` with the correction, in y's type; two launches, three with ``on``, a factor
        of 1 or 0 for each row."""
        low = x.to(self.a.dtype) @ self.a
        if on is not None:
            low = low * on
        return torch.addmm(y, low, self.b)


LayerCorrections = Mapping[Site, Correction]

# Places that read the same input. On a card their A lie turned over, one behind the other, as one launch reads them.
TOGETHER: Final = (
    (Site.QUERY_LOW, Site.WINDOW), (Site.QUERY_HIGH,), (Site.OUT,), (Site.SHARED_GATE, Site.SHARED_UP), (Site.SHARED_DOWN,),
)  # fmt: skip


def on_card(places: LayerCorrections, device: torch.device) -> LayerCorrections:
    made = {}
    for sites in TOGETHER:
        down = torch.cat([places[site].a.T for site in sites]).contiguous().to(device)
        for site, a in zip(sites, down.split(places[sites[0]].a.shape[1]), strict=True):
            made[site] = Correction(a.T, places[site].b.to(device))
    return made


def joined(turned: Sequence[Tensor]) -> Tensor:
    """The one stretch that these A are views of (on_card)."""
    first = turned[0].T
    whole = first.as_strided((len(turned) * first.shape[0], first.shape[1]), (first.shape[1], 1))
    for i, a in enumerate(turned):
        if a.T.data_ptr() != whole[i * first.shape[0]].data_ptr():
            raise ValueError("these corrections do not lie together")
    return whole


@dataclass(frozen=True)
class Mixer:
    """The entry of one further pass; the gates already hold what the pass number adds."""

    a: Tensor  # [2 * 5120, 128]
    b: Tensor  # [128, 5120]
    mix: Tensor  # [4, 5120], gm
    blend: Tensor  # [4, 5120], tanh(gs)

    def to(self, device: torch.device) -> Mixer:
        return Mixer(*(t.to(device) for t in (self.a, self.b, self.mix, self.blend)))


@dataclass(frozen=True)
class StopRule:
    """Reads a pass's state behind the core: a row whose value reaches the threshold keeps
    this pass's state."""

    weight: Tensor  # [5120]
    streams: Tensor  # [4], as they are multiplied
    bias: float
    first_pass: int  # the first pass it is asked after: 0 is the plain one

    def to(self, device: torch.device) -> StopRule:
        return StopRule(self.weight.to(device), self.streams.to(device), self.bias, self.first_pass)

    def value(self, state: Tensor) -> Tensor:
        """[rows], between 0 and 1."""
        one = (state.float() * self.streams[:, None]).sum(1)
        return torch.sigmoid(unit(one) @ self.weight + self.bias)


@dataclass(frozen=True)
class How:
    """VLLM_V41_TWICE_HOW: how many passes, how far a row is pushed away from the pass
    before, and the stop rule's threshold (0: no stop rule)."""

    passes: int = 2
    push: float = 0.3
    stop: float = 0.0

    @staticmethod
    def parse(text: str) -> How:
        """``passes=3 push=0.3 stop=0.5``; what is not named keeps its default."""
        kinds = {"passes": int, "push": float, "stop": float}
        given: dict[str, Any] = {}
        for word in text.split():
            name, equals, value = word.partition("=")
            if not equals or name not in kinds or name in given:
                raise AddOnError(f"VLLM_V41_TWICE_HOW: {word!r} (known: passes=2 push=0.3 stop=0)")
            given[name] = kinds[name](value)
        how = How(**given)
        if how.passes not in (2, 3) or not 0 <= how.push <= 2 or not 0 <= how.stop < 1:
            raise AddOnError(f"VLLM_V41_TWICE_HOW: {how}")
        return how


@dataclass(frozen=True)
class AddOn:
    folder: Path
    core: range
    coda: range
    how: How
    corrections: Mapping[int, LayerCorrections]
    mixers: tuple[Mixer, ...]  # of pass 1, 2 for the number of passes asked for
    stop: StopRule | None  # None: not asked for

    def to(self, device: torch.device, layers: range) -> AddOn:
        """On a card, with the corrections of the layers that run there."""
        return replace(
            self,
            corrections={i: on_card(places, device) for i, places in self.corrections.items() if i in layers},
            mixers=tuple(m.to(device) for m in self.mixers),
            stop=self.stop and self.stop.to(device),
        )

    def nbytes(self) -> int:
        sites = sum(c.a.nbytes + c.b.nbytes for layer in self.corrections.values() for c in layer.values())
        return sites + sum(t.nbytes for m in self.mixers for t in (m.a, m.b, m.mix, m.blend))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def _tensors(path: Path, expected: str) -> dict[str, Tensor]:
    from safetensors.torch import load_file

    if (found := _sha256(path)) != expected:
        raise AddOnError(f"{path}: sha256 {found[:12]}..., loop.json names {expected[:12]}...")
    tensors = load_file(str(path))
    for name, tensor in tensors.items():
        if not tensor.isfinite().all():
            raise AddOnError(f"{path}: {name} holds a number that is not finite")
    return tensors


def _take(tensors: dict[str, Tensor], path: Path, name: str, shape: tuple[int, ...]) -> Tensor:
    tensor = tensors.pop(name, None)
    if tensor is None or tuple(tensor.shape) != shape or tensor.dtype not in (torch.float32, torch.bfloat16):
        found = None if tensor is None else (tuple(tensor.shape), tensor.dtype)
        raise AddOnError(f"{path}: {name} should be {shape} in FP32 or BF16, found {found}")
    return tensor.float()


def share(site: Site, a: Tensor, b: Tensor, rank: int) -> tuple[Tensor, Tensor]:
    """The card's part of a correction, as its projection is dealt out."""
    if not 0 <= rank < CARDS:
        raise ValueError(f"card {rank} of {CARDS}")
    if site.split is Split.COLUMNS:
        width = site.width_out // CARDS
        return a, b[:, rank * width : (rank + 1) * width].contiguous()
    if site.split is Split.ROWS:
        width = site.width_in // CARDS
        return a[rank * width : (rank + 1) * width].contiguous(), b
    return a, b


def read(folder: str | Path, how: How, rank: int, dtype: torch.dtype = torch.float16) -> AddOn:
    """The add-on for ``how.passes`` passes in all, this card's share, still on the CPU."""
    root = Path(folder)
    spec_path = root / "loop.json"
    if not spec_path.is_file():
        raise AddOnError(f"{root} has no loop.json")
    spec = json.loads(spec_path.read_text())
    expected = {
        "format": FORMAT, "hidden": HIDDEN, "hc_mult": STREAMS, "control": False, "delta_rms_match": False,
        "zero_gates": {"p1": False, "p2": False},
    }
    wrong = {k: spec.get(k) for k, v in expected.items() if spec.get(k) != v}
    if wrong:
        raise AddOnError(f"{spec_path}: this engine cannot run {wrong}")
    if not 2 <= how.passes <= spec["passes"]:
        raise AddOnError(f"{spec_path}: made for 2 to {spec['passes']} passes, asked for {how.passes}")
    core = range(*spec["core"])
    coda = range(spec["coda"][0], spec["coda"][-1] + 1)
    if list(coda) != spec["coda"] or core.stop != coda.start or not core:
        raise AddOnError(f"{spec_path}: core {spec['core']} and coda {spec['coda']} do not follow each other")
    rank_a, scale = int(spec["lora_rank"]), float(spec["lora_scale"])
    corrections: dict[int, LayerCorrections] = {}
    for part, layers in (("core", core), ("coda", coda)):
        path = root / part / "adapter.safetensors"
        said = spec["adapters"][part]
        if said["layers"] != list(layers):
            raise AddOnError(f"{spec_path}: {part} corrections for layers {said['layers']}")
        found = _tensors(path, said["adapter_sha256"])
        for layer in layers:
            of_layer = {}
            for site in Site:
                name = f"blocks.{layer}.{site.tensor}"
                a = _take(found, path, name + ".lora_a", (site.width_in, rank_a))
                b = _take(found, path, name + ".lora_b", (rank_a, site.width_out))
                a, b = share(site, a, b, rank)
                of_layer[site] = Correction(a.to(dtype), (scale * b).to(dtype))
            corrections[layer] = of_layer
        if found:
            raise AddOnError(f"{path}: unknown tensors {sorted(found)[:4]}")
    stop = _stop_rule(root, spec, core) if how.stop else None
    return AddOn(root, core, coda, how, corrections, _mixers(root, spec, how.passes), stop)


def _mixers(root: Path, spec: dict, passes: int) -> tuple[Mixer, ...]:
    path, entry_rank = root / "entry.safetensors", int(spec["entry_rank"])
    found = _tensors(path, spec["entry_sha256"])
    horizon = bool(spec.get("horizon_cond", False))
    mixers = []
    for number in range(1, spec["passes"]):
        a = _take(found, path, f"entry.p{number}.a", (2 * HIDDEN, entry_rank))
        b = _take(found, path, f"entry.p{number}.b", (entry_rank, HIDDEN))
        mix = _take(found, path, f"entry.p{number}.gm", (STREAMS, HIDDEN))
        blend = _take(found, path, f"entry.p{number}.gs", (STREAMS, HIDDEN))
        for left in range(spec["passes"] - number) if horizon else ():
            more_mix = _take(found, path, f"entry.horizon.p{number}_r{left}.gm", (STREAMS, 1))
            more_blend = _take(found, path, f"entry.horizon.p{number}_r{left}.gs", (STREAMS, 1))
            if left == passes - 1 - number:
                mix, blend = mix + more_mix, blend + more_blend
        if number < passes:
            mixers.append(Mixer(a, b, mix, blend.tanh()))
    if found:
        raise AddOnError(f"{path}: unknown tensors {sorted(found)[:4]}")
    return tuple(mixers)


def _stop_rule(root: Path, spec: dict, core: range) -> StopRule:
    """0xMagnus names the file in loop.json and weighs the streams by their softmax, asked
    after the plain pass already; sliderforthewin has a settings file beside it."""
    path, settings = root / "halt_head.safetensors", root / "halt_head.json"
    said = spec.get("halt_head")
    if said is not None and (root / said["file"] != path or said["layer"] != core.stop - 1):
        raise AddOnError(f"{root}: a stop rule in {said['file']} on layer {said['layer']}")
    how = {"collapse": "learned", "stream_softmax": True, "unit_rms": True, "min_depth": 1}
    if settings.is_file():
        how |= {k: v for k, v in json.loads(settings.read_text()).items() if k != "tau"}
    if how["collapse"] != "learned" or how["unit_rms"] is not True or set(how) != {
        "collapse", "stream_softmax", "unit_rms", "min_depth"
    }:
        raise AddOnError(f"{settings}: this engine cannot run {how}")
    if not path.is_file():
        raise AddOnError(f"{root}: a stop rule is asked for and {path.name} is not there")
    found = _tensors(path, _sha256(path) if said is None else said["sha256"])
    streams = _take(found, path, "stream_w", (STREAMS,))
    rule = StopRule(
        _take(found, path, "w_halt", (HIDDEN,)),
        streams.softmax(0) if how["stream_softmax"] else streams,
        float(_take(found, path, "b_halt", (1,))),
        int(how["min_depth"]) - 1,
    )
    if found:
        raise AddOnError(f"{path}: unknown tensors {sorted(found)[:4]}")
    return rule


# -- between two passes, FP32, for every row and every stream -----------------
EPS: Final = 1e-6  # the makers' own; every size below is sqrt(mean square + EPS)


def size(x: Tensor) -> Tensor:
    return (x.square().mean(-1, keepdim=True) + EPS).sqrt()


def unit(x: Tensor) -> Tensor:
    return x / size(x)


def enter(anchor: Tensor, before: Tensor, mixer: Mixer) -> Tensor:
    """The entry of a further pass, FP32 [rows, 4, 5120]: ``anchor`` entered the core the
    first time, ``before`` is what the pass before left behind the core's last layer."""
    unit_s, unit_a = unit(before), unit(anchor)
    alike = unit_s * (size(anchor) / size(unit_s))
    low = torch.cat((unit_s, unit_a), -1) @ mixer.a
    return anchor + mixer.blend * (alike - anchor) + mixer.mix * (low @ mixer.b)


def pushed(last: Tensor, before: Tensor, push: float) -> Tensor:
    """``last`` moved on from the pass before it, each stream brought back to its size."""
    far = last + push * (last - before)
    return far * (size(last) / size(far))


class Chosen(NamedTuple):
    hidden: Tensor  # [rows, 4, 5120]
    pre: Tensor  # [rows, 4]
    on: Tensor  # [rows, 1], FP16: 1 for a row that thought twice


def choose(states: Sequence[Tensor], pres: Sequence[Tensor], on: Tensor, addon: AddOn) -> Chosen:
    """What the coda starts from. ``states[p]`` and ``pres[p]`` are pass p's; ``on`` [rows]
    is true for the rows inside thinking. Every other row is pass 0's to the bit."""
    depth = on.long() * (len(states) - 1)
    if addon.stop is not None:
        for number in range(len(states) - 2, addon.stop.first_pass - 1, -1):
            ends = addon.stop.value(states[number]) >= addon.how.stop
            depth = torch.where(on & ends, number, depth)
    hidden, pre = states[0], pres[0]
    for number in range(1, len(states)):
        row = depth == number
        moved = pushed(states[number], states[number - 1], addon.how.push)
        hidden = torch.where(row[:, None, None], moved, hidden)
        pre = torch.where(row[:, None], pres[number], pre)
    return Chosen(hidden, pre, (depth > 0).half()[:, None])


def inside(tokens: Tensor) -> Tensor:
    """Which rows of a round think, where the chat thinks up to its first token: no end mark
    up to and with the row's own token. The end mark's row writes the answer's first word."""
    ends = torch.zeros_like(tokens, dtype=torch.bool)
    for mark in THINKING_ENDS:
        ends = ends | (tokens == mark)
    return ends.long().cumsum(0) == 0
