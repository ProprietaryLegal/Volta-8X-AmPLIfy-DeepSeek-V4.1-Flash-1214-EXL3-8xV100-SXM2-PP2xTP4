#!/usr/bin/env python3
"""template.py OUT: the parts of the published GGUF set named in config/template.txt, as files of full size with holes.

Fetched by byte range from Hugging Face and checked against their sha256. A reader of GGUF files sees whole files; the weights in them read as
zeros, and the conversion never reads them.
"""
import hashlib
import http.client
import sys
import urllib.request
from pathlib import Path

LIST = Path(__file__).resolve().parents[1] / "config/template.txt"
SOURCE = "https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/resolve/ad1e899190574bee6c66d0112afc00a945737869/"


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for line in LIST.read_text().splitlines():
        if line.startswith("#"):
            continue
        name, *numbers, digest = line.split()
        size, offset, length = map(int, numbers)
        ask = urllib.request.Request(SOURCE + name, headers={"Range": f"bytes={offset}-{offset + length - 1}"})
        with urllib.request.urlopen(ask, timeout=60) as answer:
            if answer.status != 206:
                sys.exit(f"template.py: {name}: the server sent no byte range (status {answer.status})")
            data = answer.read()
        if hashlib.sha256(data).hexdigest() != digest:
            sys.exit(f"template.py: {name}: bytes {offset} to {offset + length} are not the published ones")
        path = out / name
        if not path.exists():
            path.touch()
        with path.open("r+b") as f:
            f.truncate(size)
            f.seek(offset)
            f.write(data)
    print("template: 8 parts, 6 MB, checked")


try:
    main()
except (OSError, http.client.HTTPException) as error:  # a full drive, a missing file, no network
    sys.exit(f"template.py: {error}; start scripts/convert.sh again")
