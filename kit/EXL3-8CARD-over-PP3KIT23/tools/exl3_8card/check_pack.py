# SPDX-License-Identifier: Apache-2.0
"""CPU acceptance on publisher files. Requires exllamav3's independent reference."""

import argparse
import hashlib
import json
import runpy
import sys
from collections import Counter
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.typing import NDArray
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vllm/model_executor/layers/fused_moe/experts"))
from exl3_8r import pack  # noqa: E402


def rejected(call: Callable[[], object], message: str) -> None:
    try:
        call()
    except ValueError as exc:
        if message not in str(exc):
            raise
        print("Planted fault rejected", exc)
        return
    raise AssertionError(f"planted fault survived: {message}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("tally", type=Path)
    parser.add_argument("--layers", nargs="+", type=int, required=True)
    parser.add_argument("--roundtrip", type=Path)
    args = parser.parse_args()
    ref = args.oracle / "tests/testlib/trellis.py"
    assert hashlib.sha256(ref.read_bytes()).hexdigest() == (
        "072b5233f0e1ec39615a70416a865ca3fbf3043669aa7dc9c5597cd132e8d45d"
    )
    decode = runpy.run_path(str(ref))["dequant_rotated"]
    contract = runpy.run_path(str(ROOT / "vllm/models/deepseek_v41/contract.py"))
    cfg = SimpleNamespace(
        **json.loads((args.source / "config.json").read_text())["text_config"]
    )
    contract["validate_runtime_geometry"](cfg)
    stages = contract["stage_plans"](cfg, (0, 20))
    assert [(p.first, p.stop) for p in stages] == [(0, 20), (20, 40)]
    raw = json.loads((args.source / "exl3_moe_plan.json").read_text())
    plan = pack.read_plan(args.source)
    counts = pack.teacher(args.tally)
    assignment = pack.place(plan, counts)
    raw["layers"]["0"]["k"] = "6" + raw["layers"]["0"]["k"][1:]
    rejected(lambda: pack.parse_plan(raw), "width")
    totals: NDArray[np.int64] = np.zeros((2, 4), dtype=np.int64)
    hist: Counter[str] = Counter()
    for layer, ranks in enumerate(assignment):
        assert len(ranks) == 4 and all(len(r) == 96 for r in ranks)
        assert sorted(e for r in ranks for e in r) == list(range(384))
        for rank, ids in enumerate(ranks):
            for e in ids:
                b = plan[layer][e]
                hist[f"{b.gate}/{b.down}"] += 1
                totals[layer // 20, rank] += (b.gate * 2 + b.down) * 1474560 + 44544
                if layer >= 37:
                    assert b.gate == b.down
    assert hist == raw["summary"]["hist_2d"]
    np.testing.assert_array_equal(
        totals.sum(axis=1), [int(25300.1953125 * 4194304), int(20132.578125 * 4194304)]
    )
    assert np.ptp(totals, axis=1).max() <= 9 * 1474560
    print("Expert bytes per rank", totals.tolist(), hist, flush=True)
    for layer in args.layers:
        source = pack.checked_layer(args.source, layer)
        with safe_open(source, framework="numpy") as f:
            pack.validate_layer(f, layer, plan[layer])
            for rank, ids in enumerate(assignment[layer]):
                bank = pack.assemble(f, layer, plan[layer], ids)
                assert bank["tr"].nbytes + bank["scales"].nbytes == sum(
                    (plan[layer][e].gate * 2 + plan[layer][e].down) * 1474560 + 44544
                    for e in ids
                )
                if args.roundtrip and rank == 0 and layer == args.layers[0]:
                    pack.write_bank(args.roundtrip, layer, rank, bank)
                    check = pack.read_bank(
                        args.roundtrip, layer, rank, plan[layer], ids
                    )
                    for name in bank:
                        assert np.array_equal(check[name], bank[name])
                    del check
                    path = pack.bank_path(args.roundtrip, layer, rank)
                    with path.open("r+b") as stream:
                        stream.seek(-1, 2)
                        bit = stream.read(1)[0]
                        stream.seek(-1, 2)
                        stream.write(bytes([bit ^ 1]))
                    rejected(
                        partial(
                            pack.read_bank,
                            args.roundtrip,
                            layer,
                            rank,
                            plan[layer],
                            ids,
                        ),
                        "SHA256",
                    )
                local = bank["local"]
                assert np.all(local[list(ids)] == np.arange(96))
                assert (local < 0).sum() == 288
                seen = set()
                for i, e in enumerate(ids):
                    b = plan[layer][e]
                    for j, w in enumerate(("w1", "w3", "w2")):
                        prefix = f"layers.{layer}.ffn.experts.{e}.{w}."
                        src = f.get_tensor(prefix + "trellis")
                        bits = b.down if j == 2 else b.gate
                        assert bank["bits"][int(j == 2), i] == bits
                        if j < 2:
                            src = np.concatenate([src[0], src[1]], axis=1)
                        start = int(bank["off"][j, i]) * 2
                        flat = bank["tr"][start : start + src.size]
                        # Recover consecutive output column pairs from each strip.
                        tk, tn, words = src.shape
                        strips = flat.reshape(tn // 2, tk, 2, words)
                        assert np.array_equal(
                            strips[:, :, 0], src[:, ::2].swapaxes(0, 1)
                        )
                        assert np.array_equal(
                            strips[:, :, 1], src[:, 1::2].swapaxes(0, 1)
                        )
                        expected = np.concatenate(
                            [f.get_tensor(prefix + name) for name in ("suh", "svh")]
                        )
                        assert np.array_equal(bank["scales"][j, i], expected)
                        if (bits, j) not in seen:
                            seen.add((bits, j))
                            for tile in (0, tn // 4 - 1, tn // 4, tn // 2 - 1):
                                oracle = decode(
                                    src[::31, 2 * tile : 2 * tile + 2], bits, "mul1"
                                )
                                got = pack.inspect_strip(strips[tile, ::31], bits)
                                np.testing.assert_array_equal(
                                    got.view("u2"), oracle.view("u2")
                                )
                print(
                    f"L{layer:02d} TP{rank} 96 experts, decoded {sorted(seen)}",
                    flush=True,
                )
                del bank, flat, strips
            prefix = f"layers.{layer}.ffn.experts.0.w1."
            t = f.get_tensor(prefix + "trellis")
            bits = plan[layer][0].gate
            rejected(
                partial(pack.check_tensor, prefix + "trellis", t[0], bits), "shape"
            )
            m = f.get_tensor(prefix + "mul1")
            rejected(partial(pack.check_tensor, prefix + "mul1", ~m, bits), "mul1")
            rejected(
                partial(pack.require_keys, set(f.keys()) - {prefix + "svh"}, layer),
                "svh",
            )


if __name__ == "__main__":
    main()
