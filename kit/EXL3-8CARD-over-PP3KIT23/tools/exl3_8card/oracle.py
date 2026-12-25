# SPDX-License-Identifier: Apache-2.0
"""Make CPU expectations using only the original tensors and exllamav3."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import torch
from routes import inputs
from safetensors import safe_open
from safetensors.torch import save_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("exllamav3", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("layer", type=int)
    parser.add_argument("rank", type=int)
    args = parser.parse_args()
    ref = args.exllamav3 / "tests/testlib/trellis.py"
    if hashlib.sha256(ref.read_bytes()).hexdigest() != (
        "072b5233f0e1ec39615a70416a865ca3fbf3043669aa7dc9c5597cd132e8d45d"
    ):
        raise ValueError("need exllamav3 01194eba trellis.py")
    oracle = runpy.run_path(str(ref))
    layer = args.layer
    path = args.source / f"model-exl3-L{layer:02d}.safetensors"
    hashes = {
        s.split()[1]: s.split()[0]
        for s in (args.source / "MANIFEST.sha256").read_text().splitlines()
    }
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[path.name]:
            raise ValueError(f"incomplete layer {layer}")
    plan = json.loads((args.source / "exl3_moe_plan.json").read_text())["layers"][
        str(layer)
    ]
    ids = json.loads(args.index.read_text())["assignment"][layer][args.rank]
    # Stress all six hits local, all nonlocal, and exactly one local, in addition
    # to running the actual (unrestricted) router output in the timing test.
    pairs = [(plan["k"][e], plan.get("k_down", plan["k"])[e]) for e in ids]
    picked = [ids[pairs.index(pair)] for pair in sorted(set(pairs), reverse=True)][:6]
    picked.extend([e for e in ids if e not in picked][: 6 - len(picked)])
    other = [e for e in range(384) if e not in ids][:6]
    print(layer, args.rank, picked, [pairs[ids.index(e)] for e in picked], flush=True)
    x, routed, weights = inputs(args.source, layer, 4096)
    had = oracle["sylvester"](128).float() / 128**0.5

    def rotate(a: torch.Tensor) -> torch.Tensor:
        return (a.reshape(-1, 128) @ had).reshape(a.shape)

    result = torch.zeros_like(x, dtype=torch.float32)
    single = torch.empty_like(result)
    with safe_open(path, framework="pt") as f:

        def linear(a: torch.Tensor, e: int, projection: int) -> torch.Tensor:
            key = f"layers.{layer}.ffn.experts.{e}.w{projection}."
            tr = f.get_tensor(key + "trellis")
            if projection != 2:
                tr = torch.cat((tr[0], tr[1]), 1)
            u, v = (f.get_tensor(key + name).float() for name in ("suh", "svh"))
            inner = torch.from_numpy(
                oracle["dequant_rotated"](tr, tr.size(2) // 16, "mul1")
            )
            a_rot = rotate(a.float() * u).half()
            return rotate(a_rot.float() @ inner.float()) * v

        for j, e in enumerate(picked):
            gate = linear(x, e, 1).clamp(max=10)
            up = linear(x, e, 3).clamp(-10, 10)
            down = linear(torch.nn.functional.silu(gate) * up, e, 2)
            result += weights[:, j : j + 1] * down
            if j == 0:
                single.copy_(result)
            print(f"expert {e} done", flush=True)
    if not torch.isfinite(result).all() or result.abs().max() == 0:
        raise ArithmeticError("invalid oracle output")
    save_file(
        dict(
            x=x,
            routed=routed,
            weights=weights,
            expected=result,
            single=single,
            local=torch.tensor(picked, dtype=torch.int32),
            remote=torch.tensor(other, dtype=torch.int32),
        ),
        args.output,
        metadata={
            "layer": str(layer),
            "rank": str(args.rank),
            "index": hashlib.sha256(args.index.read_bytes()).hexdigest(),
        },
    )


if __name__ == "__main__":
    main()
