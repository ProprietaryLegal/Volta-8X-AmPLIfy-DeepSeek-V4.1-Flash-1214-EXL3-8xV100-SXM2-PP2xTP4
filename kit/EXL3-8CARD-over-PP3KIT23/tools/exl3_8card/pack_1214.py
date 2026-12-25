# SPDX-License-Identifier: Apache-2.0
"""Pack Avifenesh 982bd4a31a. Never creates a partial bank in the source."""

import argparse
import json
import sys
from pathlib import Path

from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vllm/model_executor/layers/fused_moe/experts"))
from exl3_8r import pack  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", choices=range(40))
    parser.add_argument("--ranks", type=int, nargs="+", choices=range(4))
    parser.add_argument(
        "--verify", action="store_true", help="read and verify existing files"
    )
    args = parser.parse_args()
    dest = args.destination.resolve()
    if dest.is_relative_to(args.source.resolve()):
        raise ValueError("destination must be outside the source checkpoint")
    plan = pack.read_plan(args.source)
    counts = pack.teacher(args.teacher)
    assignment = pack.place(plan, counts)
    manifest = {
        "plan": pack.PLAN_SHA,
        "teacher": pack.digest(args.teacher),
        "format": "exl3-8r-v1",
        "assignment": assignment,
    }
    spec = json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
    index = dest / "index.json"
    if not args.verify and not index.exists():
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / pack.PLAN).open("xb") as f:
            f.write((args.source / pack.PLAN).read_bytes())
        with index.open("x") as f:
            f.write(spec)
    if index.read_text() != spec or pack.read_plan(dest) != plan:
        raise ValueError(f"{dest} differs from requested plan or teacher tally")
    for layer in args.layers or range(40):
        ranks = args.ranks or range(4)
        if args.verify:
            for rank in ranks:
                pack.read_bank(dest, layer, rank, plan[layer], assignment[layer][rank])
                print(f"verified L{layer:02d} TP{rank}", flush=True)
        else:
            path = pack.checked_layer(args.source, layer)
            with safe_open(path, framework="numpy") as reader:
                pack.require_keys(set(reader.keys()), layer)
                for rank in ranks:
                    ids = assignment[layer][rank]
                    bank = pack.assemble(reader, layer, plan[layer], ids)
                    pack.write_bank(dest, layer, rank, bank)
                    print(f"wrote L{layer:02d} TP{rank} {len(ids)} experts", flush=True)
                    del bank


if __name__ == "__main__":
    main()
