#!/usr/bin/env python3
"""encode.py CHECKPOINT ROWS LIST OUT: routed experts of DeepSeek-V4.1-Flash-1214 in EXL3, from DeepSeek's own 4-bit values. This is how our 7,204 were made.

CHECKPOINT  a folder with model.safetensors.index.json of deepseek-ai/DeepSeek-V4.1-Flash-1214 and the files it names for the layers in LIST
ROWS        folders (with commas between) of Lnn-<kind>.fit.safetensors: what the experts of layer nn are given while the model reads text of one kind.
            x [n, 5120] FP16, ids [n, 6] int32 the experts a row goes to, weights [n, 6] float32 how much each counts. Lnn-<kind>.judge.safetensors: the
            same of other documents, on which nothing is fitted. README.md says how ours were made
LIST        JSON: [[layer, expert, bits of w1 and w3, bits of w2], ...], widths 2 to 5
OUT         OUT/Lnn/Eeee.safetensors, the record, and Eeee.json, its error by kind. What is there is not made again
Needs one NVIDIA card with 6 GB free and exllamav3 1.7.4 with torch. About 1.6 s a matrix on an RTX 3090.
"""
import argparse
import json
import mmap
import struct
from pathlib import Path

import torch
from exllamav3.modules.mlp import gated_act_slopes
from exllamav3.modules.quant.exl3_lib import quantize
from safetensors.torch import load_file, save_file

import exl3

D = "cuda:0"
MATRICES = ("w1", "w3", "w2")  # gate, up, down
WIDTH, HIDDEN = 5120, 2304
MUL1 = torch.tensor(-2082680531, dtype=torch.int32)  # the format's mark for the rule "mul1"
torch.set_grad_enabled(False)


class Checkpoint:
    """The official experts of one layer."""

    def __init__(self, root: Path, layer: int) -> None:
        self.prefix = f"layers.{layer}.ffn.experts."
        where = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        names = {file for key, file in where.items() if key.startswith(self.prefix)}
        if len(names) != 1:
            raise ValueError(f"layer {layer}: its experts lie in {len(names)} files, not in one")
        file = (root / names.pop()).open("rb")
        n = struct.unpack("<Q", file.read(8))[0]
        self.head, self.base = json.loads(file.read(n)), 8 + n
        self.map = mmap.mmap(file.fileno(), 0, prot=mmap.PROT_READ)

    def raw(self, name: str) -> torch.Tensor:
        h = self.head[self.prefix + name]
        a, b = h["data_offsets"]
        return torch.frombuffer(bytearray(self.map[self.base + a : self.base + b]), dtype=torch.uint8).reshape(h["shape"]).to(D)

    def expert(self, e: int) -> dict[str, torch.Tensor]:
        """Each matrix [inputs, outputs]."""
        values, out = torch.tensor(exl3.E2M1, dtype=torch.float32, device=D), {}
        for m in MATRICES:
            codes = self.raw(f"{e}.{m}.weight")
            w = torch.empty((codes.shape[0], 2 * codes.shape[1]), device=D)
            w[:, 0::2], w[:, 1::2] = values[(codes & 15).long()], values[(codes >> 4).long()]
            out[m] = (w * torch.exp2(self.raw(f"{e}.{m}.scale").float() - 127).repeat_interleave(32, 1)).T.contiguous()
        return out


def hidden(x: torch.Tensor, w: dict[str, torch.Tensor]) -> torch.Tensor:
    """What an expert's third matrix is given; the limits are the model's."""
    return torch.nn.functional.silu((x @ w["w1"]).clamp(max=10)) * (x @ w["w3"]).clamp(-10, 10)


def gram(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((x.shape[1],) * 2, device=D)
    for a in range(0, len(x), 4096):
        b = x[a : a + 4096].float()
        out.addmm_((b * weights[a : a + 4096, None]).T, b)
    return out


class Layer:
    """The rows of one layer, and what all its experts share: every kind of text counts by its weight, whatever its number of rows."""

    def __init__(self, folders: list[Path], layer: int, heavier: dict[str, float], flat: int) -> None:
        found: dict[str, list[dict[str, torch.Tensor]]] = {}
        self.judge: dict[str, dict[str, torch.Tensor]] = {}
        for i, folder in enumerate(folders):
            for f in sorted(folder.glob(f"L{layer:02d}-*.fit.safetensors")):
                found.setdefault(f.name.split("-", 1)[1].split(".")[0], []).append(load_file(f))
            for f in sorted(folder.glob(f"L{layer:02d}-*.judge.safetensors")):
                self.judge[f.name.split("-", 1)[1].split(".")[0] + (str(i + 1) if i else "")] = load_file(f)
        self.fit = {k: v[0] if len(v) == 1 else {t: torch.cat([d[t] for d in v]) for t in ("x", "ids", "weights")} for k, v in found.items()}
        if not self.fit or set(heavier) - set(self.fit):
            raise ValueError(f"layer {layer}: rows of the kinds {sorted(self.fit)}")
        share = {k: heavier.get(k, 1.0) for k in self.fit}
        total = sum(share.values())
        self.share = {k: v / total for k, v in share.items()}
        self.gram = torch.zeros((WIDTH, WIDTH), device=D)
        parts = []
        for k, d in self.fit.items():
            one = torch.zeros((WIDTH, WIDTH), device=D)
            for a in range(0, len(d["x"]), 8192):
                b = d["x"][a : a + 8192].to(D).float()
                one.addmm_(b.T, b, alpha=self.share[k] / len(d["x"]))
            self.gram += one
            n = min(len(d["x"]), flat // len(self.fit))  # for the third matrix, whose input differs from expert to expert
            parts.append((d["x"][torch.linspace(0, len(d["x"]) - 1, n).long()], torch.full((n,), self.share[k] / n)))
        self.x, self.weights = (torch.cat(v).to(D) for v in zip(*parts))

    @staticmethod
    def own(side: dict[str, dict[str, torch.Tensor]], e: int, most: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """The rows that go to expert ``e``, by kind, with their routing weights."""
        out = {}
        for k, d in side.items():
            hit = d["ids"] == e
            i = hit.any(1).nonzero().flatten()
            if len(i) > most:
                i = i[torch.linspace(0, len(i) - 1, most).long()]
            if len(i):
                out[k] = d["x"][i].to(D).float(), (d["weights"][i] * hit[i]).sum(1).to(D).float()
        return out


def quantized(jobs: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor | None]], bits: int, damping: float) -> dict[str, dict[str, torch.Tensor]]:
    """jobs: name, matrix, the inputs' products, how much each output counts."""
    args = [{"seed": n, "K": bits, "devices": [0], "device_ratios": None, "apply_out_scales": None, "mul1": True, "scaled_hessian": True, "sigma_reg": damping,
             "key": name, **({} if slope is None else {"out_sensitivity": slope})} for n, (name, _, _, slope) in enumerate(jobs)]
    # one and the same dict for matrices with one input: the quantizer finishes it in place, once
    data = {id(h): {"H": h, "count": 1, "finalized": False, "num_total": 1 << 20, "inf_nan": None, "first_key": "k", "device": D} for _, _, h, _ in jobs}
    made = quantize.quantize_exl3_batch([w.clone() for _, w, _, _ in jobs], [data[id(h)] for _, _, h, _ in jobs], args)
    return {name: {k: out[k].cpu() for k in ("trellis", "suh", "svh")} for (name, *_), (_, out) in zip(jobs, made)}


def encode(layer: Layer, w: dict[str, torch.Tensor], e: int, gate: int, down: int, own: float, damping: float) -> dict[str, dict[str, torch.Tensor]]:
    second = torch.zeros((HIDDEN, HIDDEN), device=D)
    for a in range(0, len(layer.x), 8192):
        h = hidden(layer.x[a : a + 8192].float(), w)
        second.addmm_((h * layer.weights[a : a + 8192, None]).T, h)
    first, slopes = layer.gram, {}
    if rows := layer.own(layer.fit, e, 8192):
        x, g = (torch.cat([v[i] for v in rows.values()]) for i in (0, 1))
        weight = torch.cat([v[1].square() / (len(layer.fit[k]["x"]) / layer.share[k]) for k, v in rows.items()])
        weight /= weight.sum()
        first, second = (1 - own) * first + own * gram(x, weight), (1 - own) * second + own * gram(hidden(x, w), weight)
        size = w["w2"].square().sum(1).double()
        for m, v in zip(("w3", "w1"), gated_act_slopes("silu", x @ w["w1"], x @ w["w3"], 10.0)):
            slopes[m] = ((v * g[:, None]).double().square().mean(0) * size).float().cpu()
    else:
        first = first.clone()
    return {**quantized([(m, w[m], first, slopes.get(m)) for m in ("w1", "w3")], gate, damping), **quantized([("w2", w["w2"], second, None)], down, damping)}


def error(layer: Layer, e: int, w: dict[str, torch.Tensor], made: dict[str, dict[str, torch.Tensor]]) -> dict[str, list[float]]:
    """By kind, on the documents nothing was fitted to: squared error over squared output, and the number of rows. Read back by exl3.py, not by the encoder."""
    new = {m: torch.from_numpy(exl3.matrix(*(made[m][k].numpy() for k in ("trellis", "suh", "svh")))).float().to(D) for m in MATRICES}
    out = {}
    for k, (x, _) in layer.own(layer.judge, e, 4096).items():
        right = hidden(x, w) @ w["w2"]
        out[k] = [float((hidden(x, new) @ new["w2"] - right).square().sum(1).double().sum() / right.square().sum(1).double().sum()), len(x)]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("rows", type=lambda v: [Path(f) for f in v.split(",")])
    p.add_argument("list", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--own", type=float, default=0.25, help="how much an expert's own rows count against all rows")
    p.add_argument("--damping", type=float, default=0.3, help="the quantizer's sigma_reg")
    p.add_argument("--heavier", default="reasoning=2,tools=2", help="kinds that count more than once")
    p.add_argument("--flat", type=int, default=32768, help="rows of all kinds for the third matrix")
    a = p.parse_args()
    heavier = {k: float(v) for k, v in (w.split("=") for w in a.heavier.split(",") if w)}
    wanted = [tuple(map(int, row)) for row in json.loads(a.list.read_text())]
    for n in sorted({row[0] for row in wanted}):
        folder = a.out / f"L{n:02d}"
        todo = [row for row in wanted if row[0] == n and not (folder / f"E{row[1]:03d}.json").exists()]
        if not todo:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        official, layer = Checkpoint(a.checkpoint, n), Layer(a.rows, n, heavier, a.flat)
        for _, e, gate, down in todo:
            w = official.expert(e)
            made, tensors = encode(layer, w, e, gate, down, a.own, a.damping), {}
            for m in MATRICES:
                name, trellis = f"layers.{n}.ffn.experts.{e}.{m}.", made[m]["trellis"].contiguous()
                tensors[name + "trellis"] = trellis if m == "w2" else torch.stack(torch.chunk(trellis, 2, 1)).contiguous()
                tensors |= {name + k: made[m][k].contiguous() for k in ("suh", "svh")} | {name + "mul1": MUL1.clone()}
            save_file(tensors, folder / f"E{e:03d}.part")
            (folder / f"E{e:03d}.part").replace(folder / f"E{e:03d}.safetensors")
            (folder / f"E{e:03d}.json").write_text(json.dumps({"layer": n, "expert": e, "bits": [gate, down], "error": error(layer, e, w, made)}) + "\n")
            print(f"layer {n} expert {e} at {gate}/{down}", flush=True)


if __name__ == "__main__":
    main()
