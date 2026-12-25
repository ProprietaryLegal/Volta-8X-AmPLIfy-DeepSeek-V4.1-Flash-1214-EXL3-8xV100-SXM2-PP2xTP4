# SPDX-License-Identifier: Apache-2.0
"""Exercise the real 1214 gates on normalized embedding rows, for kernel tests.

These measurements do not represent traffic through the full transformer.
Our own banks were placed with a private routing tally. This script writes a
file of the same form from the public weights alone, for use with pack_1214.py.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


def inputs(root: Path, layer: int, rows: int) -> tuple[torch.Tensor, ...]:
    with safe_open(root / "model-00002-of-00046.safetensors", framework="pt") as f:
        x = f.get_slice("embed.weight")[:rows].float()
    with safe_open(
        root / f"model-{layer + 3:05}-of-00046.safetensors", framework="pt"
    ) as f:
        prefix = f"layers.{layer}.ffn"
        scale = f.get_tensor(prefix + "_norm.weight").float()
        w = f.get_tensor(prefix + ".gate.weight").float()
        bias = f.get_tensor(prefix + ".gate.bias")
    x = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-20) * scale).half()
    scores = torch.nn.functional.softplus(x.float() @ w.T).sqrt()
    ids = torch.topk(scores + bias, 6).indices
    prob = scores.gather(1, ids)
    return x, ids.int(), prob * (1.5 / prob.sum(1, keepdim=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tally = []
    for layer_id in range(40):
        _, routes, _ = inputs(args.source, layer_id, 4096)
        tally.append(routes.flatten().bincount(minlength=384).numpy())
    np.savez(
        args.output,
        phases=["teacher"],
        counts=np.array([tally]),
        provenance="1214 embedding gate probe only",
    )
