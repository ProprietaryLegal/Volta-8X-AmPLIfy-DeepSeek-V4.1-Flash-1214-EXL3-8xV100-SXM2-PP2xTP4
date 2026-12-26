#!/usr/bin/env python3
"""records.py ENCODED FOLDER: what encode.py wrote, one file an expert, as one file a layer with their checksums (MANIFEST.sha256, written last): the DONOR of lift_banks.py."""
import hashlib
import sys
from pathlib import Path

from safetensors.numpy import load_file, save_file

encoded, folder = map(Path, sys.argv[1:])
folder.mkdir()
lines = []
for layer in sorted(p for p in encoded.glob("L??") if any(p.glob("E*.json"))):
    tensors, experts = {}, sorted(layer.glob("E*.json"))
    for done in experts:
        tensors |= load_file(done.with_suffix(".safetensors"))
    if len(tensors) != 12 * len(experts):
        sys.exit(f"{layer}: {len(tensors)} tensors of {len(experts)} experts")
    path = folder / f"{layer.name}.safetensors"
    save_file(tensors, path)
    lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    print(f"{path.name}: {len(experts)} experts")
(folder / "MANIFEST.sha256").write_text("".join(lines))
