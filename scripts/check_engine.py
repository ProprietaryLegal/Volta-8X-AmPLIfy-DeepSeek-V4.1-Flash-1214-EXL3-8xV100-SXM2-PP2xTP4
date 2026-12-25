"""check_engine.py LIBRARIES.toml SITE BENCH: the installed engine imports and every kernel library loads. No card is used."""
import ctypes
import importlib
import sys
import tomllib
from pathlib import Path

import torch

table, site, bench = map(Path, sys.argv[1:])
import vllm  # noqa: E402

if not Path(vllm.__file__).is_relative_to(site):
    sys.exit(f"check_engine.py: vllm comes from {vllm.__file__}, not from {site}")
for name in ("vllm._C", "vllm.models.deepseek_v41.model", "vllm.models.deepseek_v41.store_io", "vllm.v1.worker.gpu.model_runner",
             "vllm.model_executor.layers.fused_moe.experts.exl3_8r.attach", "vllm.v1.core.sched.scheduler", "vllm.entrypoints.openai.api_server"):
    importlib.import_module(name)
libraries = tomllib.loads(table.read_text())["library"]
for name, row in libraries.items():
    path = bench / row["to"].removeprefix("bench/") if row["to"].startswith("bench/") else site / row["to"]
    if not path.is_file():
        sys.exit(f"check_engine.py: {name}: {path} was not built")
    ctypes.CDLL(str(path))
print(f"torch {torch.__version__}, the engine and {len(libraries)} kernel libraries load")
