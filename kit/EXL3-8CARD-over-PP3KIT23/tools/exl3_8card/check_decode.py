# SPDX-License-Identifier: Apache-2.0
"""Check the 1–6 row EXL3 dispatch against the original library on an oracle bank.

Use the same library, banks and oracle arguments as check_cuda.py. Keep the
candidate library next to the original. Run separately for each stage.
With --windows, compare the state-window kernel to the enabled decode kernel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vllm/model_executor/layers/fused_moe/experts"))
from exl3_8r import decode, pack, runtime  # noqa: E402

SWITCH = "VLLM_V41_EXL3_DECODE"
WINDOWS = "VLLM_V41_EXL3_WINDOWS"
Inputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def outputs(
    expert: runtime.Experts, args: Inputs, remote: torch.Tensor
) -> torch.Tensor:
    x, local, p = args
    ids = local.clone()
    expert.scratch.fill_(255)
    eager = expert.forward(x, ids, p)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = expert.forward(x, ids, p)
    result = []
    for routes in (local, remote, local.flip(1), local):
        ids.copy_(routes)
        expert.scratch.fill_(255)
        out.fill_(float("nan"))
        graph.replay()
        assert torch.isfinite(out).all()
        result.append(out.view(torch.int16).clone())
    assert not result[1].count_nonzero()
    assert torch.equal(eager.view(torch.int16), result[0])
    assert torch.equal(result[0], result[-1])
    return torch.stack(result)


def check(
    library: Path, bank: pack.Bank, data: dict[str, torch.Tensor], windows: bool
) -> None:
    switch = WINDOWS if windows else SWITCH
    candidate = "exl3_windows.so" if windows else "exl3_decode.so"
    os.environ[WINDOWS] = "0"
    device = torch.device("cuda", 0)
    x = data["x"][:7].cuda()
    p = data["weights"][:7].cuda()
    local = data["local"].repeat(7, 1).cuda()
    remote = data["remote"].repeat(7, 1).cuda()
    with TemporaryDirectory() as directory:
        # A directory containing only the reference libraries exercises rollback
        # and makes silently ignoring the enabled switch a test failure.
        bare = Path(directory) / library.name
        shutil.copyfile(library, bare)
        if windows:
            shutil.copyfile(
                library.with_name("exl3_decode.so"), bare.with_name("exl3_decode.so")
            )
        ref = runtime.Experts.from_cpu(bare, bank, device, 24)
        os.environ[SWITCH] = "1"
        os.environ[switch] = "1"
        ref.forward(x, local, p)
        for rows in (1, 6):
            try:
                ref.forward(x[:rows], local[:rows], p[:rows])
            except FileNotFoundError as exc:
                assert candidate in str(exc)
            else:
                raise AssertionError("enabled decode accepted a missing library")
        expert = runtime.Experts.from_cpu(library, bank, device, 24)
        for rows in range(1, 8):
            inp = x[:rows], local[:rows], p[:rows]
            os.environ[switch] = "0"
            expected = outputs(ref, inp, remote[:rows])
            for mode in ("1", "0"):
                os.environ[switch] = mode
                name = library.name
                if rows <= 6:
                    if mode == "1":
                        name = candidate
                    elif windows:
                        name = "exl3_decode.so"
                selected = decode.select(expert.workspace.lib, rows)
                assert Path(selected._name).name == name
                actual = outputs(expert, inp, remote[:rows])
                assert torch.equal(actual, expected), (rows, mode)
            print("equal on and off, rows", rows, flush=True)
        if windows:
            for parent, child in (("0", "1"), ("1", "")):
                os.environ[SWITCH] = parent
                os.environ[WINDOWS] = child
                try:
                    decode.select(expert.workspace.lib, 6)
                except ValueError as exc:
                    assert WINDOWS in str(exc)
                else:
                    raise AssertionError("invalid state-window configuration accepted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("banks", type=Path)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("--windows", action="store_true")
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1
    assert torch.cuda.get_device_capability() == (7, 0)
    with safe_open(args.oracle, framework="pt") as f:
        meta = f.metadata()
    index = (args.banks / "index.json").read_bytes()
    assert hashlib.sha256(index).hexdigest() == meta["index"]
    layer, rank = int(meta["layer"]), int(meta["rank"])
    ids = tuple(json.loads(index)["assignment"][layer][rank])
    bits = pack.read_plan(args.banks)[layer]
    bank = pack.read_bank(args.banks, layer, rank, bits, ids)
    data = load_file(args.oracle)
    with torch.cuda.stream(torch.cuda.Stream()):
        check(
            args.library,
            runtime.subset(bank, data["local"].tolist()),
            data,
            args.windows,
        )
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
