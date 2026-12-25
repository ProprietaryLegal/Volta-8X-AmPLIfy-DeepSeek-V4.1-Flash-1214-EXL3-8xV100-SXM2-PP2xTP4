# SPDX-License-Identifier: Apache-2.0
"""Verify the installed prompt path against the unchanged EXL3 CUDA ABI.

Use public, contiguous, 4096-row replay files from the PP2 build. Run the
original library and this library under memcheck before invoking this check.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vllm/model_executor/layers/fused_moe/experts"))
from exl3_8r import config, pack, prefill, runtime  # noqa: E402

SIZES = (1, 6, 7, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025, 4092, 4096)
Inputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def original(exp: runtime.Experts, inputs: Inputs) -> torch.Tensor:
    """Bypass Python dispatch and poison both buffers before the base call."""
    exp.scratch.fill_(255)
    out = torch.full_like(inputs[0], float("nan"))
    tensors = (
        exp.tr,
        exp.scales,
        exp.off,
        exp.bits,
        exp.local,
        *inputs,
        out,
        exp.scratch,
    )
    status = exp.workspace.lib.exl3_run(
        torch.cuda.current_stream().cuda_stream,
        *(t.data_ptr() for t in tensors),
        exp.workspace.capacity,
        len(out),
    )
    if status:
        raise RuntimeError(f"base launch returned {status}")
    return out


def equal(expected: torch.Tensor, result: torch.Tensor) -> None:
    if not torch.isfinite(expected).all() or not torch.isfinite(result).all():
        raise ArithmeticError("non-finite EXL3 output")
    if not torch.equal(expected.view(torch.int16), result.view(torch.int16)):
        raise ArithmeticError("EXL3 changed output bytes")


def verify(exp: runtime.Experts, inputs: Inputs, enabled: bool) -> None:
    expected = original(exp, inputs)
    exp.scratch.fill_(255)
    equal(expected, exp.forward(*inputs))
    if enabled and len(expected) > 6:
        dest = torch.full_like(expected, float("nan"))
        exp.scratch.fill_(255)
        prefill.run_into(exp, *inputs, dest)
        equal(expected, dest)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = exp.forward(*inputs)
    for _ in range(2):
        for tensor in inputs:
            tensor.copy_(tensor.flip(0))
        expected = expected.flip(0)
        exp.scratch.fill_(255)
        out.fill_(float("nan"))
        graph.replay()
        equal(expected, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("banks", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--layers", nargs="+", type=int, required=True)
    parser.add_argument("--ranks", nargs="+", type=int, required=True)
    parser.add_argument("--enabled", action="store_true")
    args = parser.parse_args()
    if args.enabled != prefill.ENABLED:
        raise ValueError("check switch and requested mode disagree")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("requires one visible SM70 device")
    root = args.banks
    plan = pack.read_plan(root)
    assignment = config.ownership(json.loads((root / "index.json").read_bytes()))
    widths: set[tuple[int, int]] = set()
    new_stream: Callable[[], torch.cuda.Stream] = torch.cuda.Stream
    with torch.cuda.stream(new_stream()):
        workspace = runtime.Workspace(args.library, torch.device("cuda", 0), 1024)
        if workspace.scratch.numel() != 256 * 2**20:
            raise ValueError("unexpected allocation")
        for layer in args.layers:
            src = load_file(args.replay / f"L{layer:02d}-4096.safetensors")
            x, ids, weights = (src[k].cuda() for k in ("x", "ids", "weights"))
            if len(x) != 4096:
                raise ValueError("need a complete replay chunk")
            for rank in args.ranks:
                owners = assignment[layer][rank]
                bank = pack.read_bank(root, layer, rank, plan[layer], owners)
                exp = runtime.Experts.upload(workspace, bank)
                for e in set(src["ids"].flatten().tolist()).intersection(owners):
                    b = plan[layer][e]
                    widths.add((b.gate, b.down))
                for n in SIZES:
                    verify(exp, (x[:n], ids[:n], weights[:n]), args.enabled)
                print("PASS", layer, rank, SIZES, flush=True)
                del exp, bank
    torch.cuda.synchronize()
    print("covered width pairs", sorted(widths), "enabled", args.enabled)


if __name__ == "__main__":
    main()
