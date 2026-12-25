#!/usr/bin/env python3
"""engram.py CHECKPOINT OUT.json: the two Engram tables (layers 1 and 14) as rows of 144 bytes, which the engine reads from the drive while it serves.

A row is 128 bytes of MXFP4 codes, its 8 scales and 8 zero bytes: copied, not converted. OUT.bin is 110.6 GB and must have the sha256 in
config/converted.sha256; OUT.json, which says where each table starts, is written last. Stopped halfway, it goes on where it was: it reads
what is there for the checksum and adds the rest.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from checkpoint import Checkpoint, pinned

ROW, CHUNK = 144, 1 << 20


def main() -> None:
    ck, manifest = Checkpoint(Path(sys.argv[1])), Path(sys.argv[2])
    binary = manifest.with_suffix(".bin")
    part, digest, tables, offset = binary.with_suffix(".bin.part"), hashlib.sha256(), [], 0
    done = part.stat().st_size // ROW if part.exists() else 0
    with part.open("r+b" if done else "wb") as f:
        for a in range(0, done, CHUNK):
            digest.update(f.read((min(done, a + CHUNK) - a) * ROW))
        f.truncate(done * ROW)
        f.seek(done * ROW)
        if done:
            print(f"{done} rows are there already", flush=True)
        for layer in (1, 14):
            codes, ctype, _ = ck.raw(f"layers.{layer}.engram.embed.weight")
            scales, stype, _ = ck.raw(f"layers.{layer}.engram.embed.scale")
            rows = scales.size // 8
            if ctype != "U8" or stype != "F8_E8M0" or codes.size != rows * 128:
                sys.exit(f"engram.py: layer {layer}: unexpected tensors {ctype} {stype}")
            codes, scales = codes.reshape(rows, 128), scales.reshape(rows, 8)
            for a in range(min(rows, max(0, done - offset // ROW)), rows, CHUNK):
                b = min(rows, a + CHUNK)
                block = np.zeros((b - a, ROW), np.uint8)
                block[:, :128], block[:, 128:136] = codes[a:b], scales[a:b]
                if (block[:, 128:136] == 255).any():
                    sys.exit(f"engram.py: layer {layer}: a scale near row {a} is not a number")
                f.write(block)
                digest.update(block)
                if a // CHUNK % 64 == 0 or b == rows:
                    print(f"layer {layer}: row {b} of {rows}", flush=True)
            tables.append({"layer": layer, "offset": offset, "rows": rows})
            offset += rows * ROW
        f.flush()
        os.fsync(f.fileno())
    if digest.hexdigest() != pinned("converted.sha256")["engram.bin"]:
        part.rename(binary.with_suffix(".bin.bad"))
        sys.exit(f"engram.py: sha256 {digest.hexdigest()} is not the one in config/converted.sha256; the file is now {binary.with_suffix('.bin.bad')}. Delete it and start again")
    part.rename(binary)
    manifest.write_text(json.dumps({"format": "nvfp4-8r-engram-mxfp4-144-v1", "file": binary.name, "row_bytes": ROW, "tables": tables}, indent=1) + "\n")
    print("engram: equal to config/converted.sha256")


try:
    main()
except OSError as error:  # a full drive, a missing file, no network
    sys.exit(f"engram.py: {error}; start scripts/convert.sh again")
