# SPDX-License-Identifier: Apache-2.0
"""Independent correctness and timing checks. CPU prepares reference before GPU use."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vllm/model_executor/layers/fused_moe/experts"))
from exl3_8r import pack, runtime  # noqa: E402


def compare(result: torch.Tensor, expected: torch.Tensor) -> None:
    actual = result.cpu().float()
    if not torch.isfinite(actual).all():
        raise ArithmeticError("nonfinite answer after scratch poison")
    diff = (actual - expected).abs()
    rel = diff.norm(dim=1) / expected.norm(dim=1).clamp_min(1e-30)
    peak = diff.amax(1) / expected.abs().amax(1).clamp_min(1e-30)
    if not ((rel <= 0.003) & (peak <= 0.005)).all():
        raise AssertionError(
            f"relative L2={rel.max().item()}, peak={peak.max().item()}"
        )
    print(
        "rows",
        len(result),
        "relative L2",
        rel.max().item(),
        "peak",
        peak.max().item(),
        flush=True,
    )


def graph_test(
    expert: runtime.Experts, data: dict[str, torch.Tensor], rows: int, timing: bool
) -> None:
    x = data["x"][:rows].cuda()
    prob = data["weights"][:rows].cuda()
    ids = data["local"].repeat(rows, 1).cuda()
    remote = data["remote"].repeat(rows, 1).cuda()
    one = remote.clone()
    one[:, 0] = ids[:, 0]
    expert.scratch.fill_(255)
    result = expert.forward(x, ids, prob)
    compare(result, data["expected"][:rows])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = expert.forward(x, ids, prob)
    for _ in range(3):
        ids.copy_(remote)
        expert.scratch.fill_(255)
        graph.replay()
        assert torch.count_nonzero(out).item() == 0
        ids.copy_(one)
        expert.scratch.fill_(255)
        graph.replay()
        compare(out, data["single"][:rows])
        ids.copy_(data["local"].repeat(rows, 1))
        expert.scratch.fill_(255)
        graph.replay()
        assert torch.equal(out.view(torch.int16), result.view(torch.int16))
    if timing:
        for _ in range(10):
            graph.replay()
        samples = []
        for _ in range(9):
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(50):
                graph.replay()
            b.record()
            b.synchronize()
            samples.append(a.elapsed_time(b) * 1000 / 50)
        print(
            "MEASURED V100 saturated six local experts",
            rows,
            "rows us",
            statistics.median(samples),
            samples,
        )


def mixed_test(
    expert: runtime.Experts, data: dict[str, torch.Tensor], rows: int
) -> None:
    # Permute each row's six (id, weight) pairs together. Mix full, empty,
    # and one-hit rows in the same group, including across subpiece boundaries.
    row = torch.arange(rows)
    order = (row[:, None] + torch.arange(6)) % 6
    ids = data["local"].repeat(rows, 1)
    partial = (row % 7) < 2
    empty = (row % 5) == 0
    ids[partial, 1:] = data["remote"][1:]
    ids[empty] = data["remote"]
    expected = data["expected"][:rows].clone()
    expected[partial] = data["single"][:rows][partial]
    expected[empty] = 0
    args = (
        data["x"][:rows].cuda(),
        ids.gather(1, order).cuda(),
        data["weights"][:rows].gather(1, order).cuda(),
    )
    expert.scratch.fill_(255)
    compare(expert.forward(*args), expected)
    # On unrestricted router IDs, compare the same real rows in two
    # different group orders, independently of the arithmetic oracle above.
    real = (args[0], data["routed"][:rows].int().cuda(), data["weights"][:rows].cuda())
    first = expert.forward(*real)
    expert.scratch.fill_(255)
    reverse = expert.forward(*(t.flip(0) for t in real)).flip(0)
    assert torch.isfinite(first).all() and torch.equal(
        first.view(torch.int16), reverse.view(torch.int16)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("banks", type=Path)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument(
        "--small", action="store_true", help="six-hit decode and short prompt only"
    )
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("INCONCLUSIVE: need one visible GPU")
    arch = torch.cuda.get_device_capability()
    if args.timing and arch != (7, 0):
        raise RuntimeError("timing requires a Volta V100")
    print(torch.cuda.get_device_name(), arch, flush=True)
    with safe_open(args.oracle, framework="pt") as f:
        meta = f.metadata()
    layer, rank = int(meta["layer"]), int(meta["rank"])
    index = (args.banks / "index.json").read_bytes()
    if hashlib.sha256(index).hexdigest() != meta["index"]:
        raise ValueError("wrong oracle for this rank layout")
    ids = tuple(json.loads(index)["assignment"][layer][rank])
    bits = pack.read_plan(args.banks)[layer]
    bank = pack.read_bank(args.banks, layer, rank, bits, ids)
    data = load_file(args.oracle)
    if args.small:
        bank = runtime.subset(bank, data["local"].tolist())
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        expert = runtime.Experts.from_cpu(
            args.library, bank, torch.device("cuda", 0), 33 if args.small else 1024
        )
        for rows in range(1, 7):
            graph_test(expert, data, rows, args.timing)
        for rows in (
            [7, 33]
            if args.small
            else [7, 31, 32, 33, 1023, 1024, 1025, 4092, 4096, 137]
        ):
            expert.scratch.fill_(255)
            got = expert.forward(
                data["x"][:rows].cuda(),
                data["local"].repeat(rows, 1).cuda(),
                data["weights"][:rows].cuda(),
            )
            compare(got, data["expected"][:rows])
            mixed_test(expert, data, rows)
        # A real planted computational failure must reach the numeric checker.
        expert.scales.zero_()
        bad = expert.forward(
            data["x"][:6].cuda(),
            data["local"].repeat(6, 1).cuda(),
            data["weights"][:6].cuda(),
        )
        try:
            compare(bad, data["expected"][:6])
        except AssertionError as exc:
            print("planted zero-scale fault detected", exc)
        else:
            raise AssertionError("missed zero-scale fault")
        torch.cuda.synchronize()
        processes = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        own = [
            int(mem)
            for pid, mem in (r.split(",") for r in processes.splitlines())
            if int(pid) == os.getpid()
        ]
        if len(own) != 1:
            raise RuntimeError("INCONCLUSIVE: CUDA process memory unavailable")
        print("process MiB with CUDA context at end", own[0])
        print(
            "peak allocated bytes",
            torch.cuda.max_memory_allocated(),
            "reserved",
            torch.cuda.max_memory_reserved(),
        )


if __name__ == "__main__":
    main()
