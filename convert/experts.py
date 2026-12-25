#!/usr/bin/env python3
"""experts.py CHECKPOINT OUT --pack ENGINE/.../exl3_8r/pack.py [--workers N] [--layers 0,1]: the routed experts, as the engine's kernels read them.

Avifenesh's EXL3 weights are cut for two cards; here a card holds 96 whole experts of every layer. pack.py, the engine's own reader, checks each
layer against the publisher's list of sha256, reorders the bits so that a group of threads reads one strip in a row, and changes none of them.

Which card holds which expert is decided here, by placement(): cards of a stage get the same number of bytes, and experts that are asked for
often are spread. How often is estimated from the public weights alone: the first 4,096 rows of the embedding go through each layer's router.
That is not real text. Another count moves experts between cards, which changes the speed a little and the last digits of some sums.

Files: OUT/index.json (the placement, equal to the sha256 in config/converted.sha256), the publisher's plan, and OUT/L<layer>-tp<card>.safetensors
with its sha256 beside it, equal to config/experts.sha256; the engine compares it when it loads. A finished file is not made again.
"""
import argparse
import hashlib
import importlib.util
import json
import signal
import sys
import time
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor, as_completed
from pathlib import Path
from types import ModuleType

import numpy as np
from checkpoint import Checkpoint, pinned, sha256
from safetensors import SafetensorError

LAYERS, EXPERTS, RANKS, TOP, ROWS = 40, 384, 4, 6, 4096


def packer(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("exl3_pack", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def bf16(ck: Checkpoint, name: str, rows: int | None = None) -> np.ndarray:
    raw, dtype, shape = ck.raw(name)
    if dtype != "BF16":
        raise ValueError(f"{name}: {dtype}, not BF16")
    if rows is not None:
        raw, shape = raw[: rows * shape[1] * 2], (rows, *shape[1:])
    return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32).reshape(shape)


def counts(ck: Checkpoint) -> np.ndarray:
    """[layers, experts]: how many of the rows each layer's router sends to each expert. In FP64, so that every machine finds the same."""
    rows, out = bf16(ck, "embed.weight", ROWS).astype(np.float64), np.zeros((LAYERS, EXPERTS), np.int64)
    rows /= np.sqrt(np.square(rows).mean(1, keepdims=True) + 1e-20)
    for layer in range(LAYERS):
        stem = f"layers.{layer}.ffn"
        gate, norm = bf16(ck, stem + ".gate.weight"), bf16(ck, stem + "_norm.weight")
        raw, dtype, _ = ck.raw(stem + ".gate.bias")
        if dtype != "F32" or gate.shape[0] != EXPERTS:
            raise ValueError(f"{stem}: the router is {gate.shape}, its bias {dtype}")
        x = (rows * norm).astype(np.float16).astype(np.float64)  # the engine's rows are FP16
        scores = np.sqrt(np.logaddexp(0, x @ gate.T.astype(np.float64))) + raw.view("<f4")
        out[layer] = np.bincount(np.argpartition(-scores, TOP - 1, axis=1)[:, :TOP].ravel(), minlength=EXPERTS)
    return out


def placement(ck: Checkpoint, pack: ModuleType, plan: tuple) -> tuple[tuple, str]:
    """The experts of every card, and the text of index.json that tells the engine."""
    asked = counts(ck)
    assignment = pack.place(plan, asked.astype(np.float64))
    index = {"plan": pack.PLAN_SHA, "teacher": hashlib.sha256(asked.astype("<i8").tobytes()).hexdigest(), "format": "exl3-8r-v1", "assignment": assignment}
    return assignment, json.dumps(index, sort_keys=True, separators=(",", ":")) + "\n"


def one_layer(checkpoint: Path, out: Path, pack_path: Path, layer: int, ranks: tuple) -> tuple[int, float]:
    from safetensors import safe_open
    started, pack = time.monotonic(), packer(pack_path)
    plan = pack.read_plan(out)
    with safe_open(pack.checked_layer(checkpoint, layer), framework="numpy") as reader:
        for rank, ids in enumerate(ranks):
            if done(pack, out, layer, rank):
                continue
            path = pack.bank_path(out, layer, rank)
            path.unlink(missing_ok=True)
            path.with_suffix(".sha256").unlink(missing_ok=True)
            pack.write_bank(out, layer, rank, pack.assemble(reader, layer, plan[layer], ids))
            if not done(pack, out, layer, rank):
                turn_header(path)
            if not done(pack, out, layer, rank):
                raise ValueError(f"{path.name} differs from config/experts.sha256")
    return layer, time.monotonic() - started


def turn_header(path: Path) -> None:
    """safetensors writes the two entries of a file's __metadata__ in a random order; config/experts.sha256 knows one. Put them the other way round."""
    with path.open("r+b") as f:
        head = f.read(int.from_bytes(f.read(8), "little"))
        entries = json.loads(head)["__metadata__"]
        one, other = (json.dumps(dict(e), separators=(",", ":")).encode() for e in (entries.items(), reversed(entries.items())))
        f.seek(8)
        f.write(head.replace(one, other, 1))
    path.with_suffix(".sha256").write_text(sha256(path) + "\n")


def done(pack: ModuleType, out: Path, layer: int, rank: int) -> bool:
    """The digest is written after the file, so a file with the pinned digest beside it is whole and the right one."""
    path = pack.bank_path(out, layer, rank)
    receipt = path.with_suffix(".sha256")
    return path.is_file() and receipt.is_file() and receipt.read_text().strip() == pinned("experts.sha256")[path.name]


def main() -> None:
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl-C ends it at once; else Python works through the whole list first. A half file is made again
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--layers", help="only these: for a trial")
    a = p.parse_args()
    pack = packer(a.pack)
    plan = pack.read_plan(a.checkpoint)
    assignment, text = placement(Checkpoint(a.checkpoint), pack, plan)
    want, got = pinned("converted.sha256")["index.json"], hashlib.sha256(text.encode()).hexdigest()
    if got != want:
        sys.exit(f"experts.py: the placement has the sha256 {got}, not the {want} of config/converted.sha256")
    a.out.mkdir(parents=True, exist_ok=True)
    for left in a.out.glob(".tmp??????"):  # safetensors writes into such a file first and leaves it when it is stopped
        left.unlink()
    (a.out / pack.PLAN).write_bytes((a.checkpoint / pack.PLAN).read_bytes())
    layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(LAYERS))
    todo = [n for n in layers if not all(done(pack, a.out, n, r) for r in range(RANKS))]
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(one_layer, a.checkpoint, a.out, a.pack, n, assignment[n]) for n in todo]
        for ready, job in enumerate(as_completed(jobs), len(layers) - len(todo) + 1):
            try:
                layer, seconds = job.result()
            except BrokenExecutor:
                sys.exit("experts.py: Linux ended one of the processes, most likely for lack of memory. Free some and start scripts/convert.sh again; finished files are kept")
            except (OSError, ValueError, SafetensorError) as error:
                pool.shutdown(cancel_futures=True)
                sys.exit(f"experts.py: {error}")
            print(f"layer {layer}: {seconds:.0f} s, {ready} of {len(layers)}", flush=True)
    if a.layers:
        return
    (a.out / "index.json").write_text(text)  # last: the engine starts from it
    print(f"experts: {LAYERS * RANKS} files, equal to config/experts.sha256")


if __name__ == "__main__":
    main()
