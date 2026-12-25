"""Read tensors of a safetensors checkpoint as raw bytes, without loading a shard."""
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

# The value of every FP8 E4M3 byte (the two NaN codes are refused where the bytes are read).
E4M3 = np.array([((b & 7) / 512 if (b & 120) == 0 else (1 + (b & 7) / 8) * 2.0 ** (((b >> 3) & 15) - 7))
                 * (-1 if b & 128 else 1) for b in range(256)], np.float32)


class Checkpoint:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.index: dict[str, str] = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
        self.headers: dict[str, tuple[int, dict]] = {}

    def header(self, shard: str) -> tuple[int, dict]:
        if shard not in self.headers:
            with (self.root / shard).open("rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.headers[shard] = (8 + n, json.loads(f.read(n)))
        return self.headers[shard]

    def raw(self, name: str) -> tuple[np.ndarray, str, tuple[int, ...]]:
        """The tensor's bytes, its type and its shape."""
        shard = self.index[name]
        base, header = self.header(shard)
        begin, end = header[name]["data_offsets"]
        data = np.memmap(self.root / shard, np.uint8, "r", base + begin, (end - begin,))
        return data, header[name]["dtype"], tuple(header[name]["shape"])


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pinned(name: str) -> dict[str, str]:
    """config/NAME: the sha256 of every file as this build served it, by file name."""
    lines = (Path(__file__).resolve().parents[1] / "config" / name).read_text().splitlines()
    return {n: d for d, n in (line.split() for line in lines if line and not line.startswith("#"))}
