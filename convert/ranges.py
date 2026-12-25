#!/usr/bin/env python3
"""ranges.py CHECKPOINT: the parts of the checkpoint's files that config/weight-ranges.txt names, as files of full size with holes.

Files 3 to 42 of the checkpoint hold one layer each, 7.8 GB, of which 0.2 GB are not routed experts. This build has its experts from elsewhere,
so only the rest is fetched, by byte range from Hugging Face, and checked against its sha256. The conversion reads the files like whole ones and
never touches the holes. A file with NAME.ok beside it was checked and is not fetched again. Needs nothing but Python.
"""
import hashlib
import signal
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LIST = Path(__file__).resolve().parents[1] / "config/weight-ranges.txt"
SOURCE = "https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4/resolve/cfb4d6faf18e4cd5738649c5b4e941d691ef8f79/"


def fetch(root: Path, name: str, size: int, parts: list[tuple[int, int, str]]) -> str:
    if (root / (name + ".ok")).exists() and (root / name).exists() and (root / name).stat().st_size == size:
        return f"there     {name}"
    part = root / (name + ".part")
    with part.open("wb") as f:
        f.truncate(size)
        for offset, length, want in parts:
            ask = urllib.request.Request(SOURCE + name, headers={"Range": f"bytes={offset}-{offset + length - 1}"})
            digest, got = hashlib.sha256(), 0
            f.seek(offset)
            with urllib.request.urlopen(ask, timeout=60) as answer:
                if answer.status != 206:
                    raise ValueError(f"{name}: the server sent no byte range (status {answer.status})")
                while block := answer.read(1 << 20):
                    f.write(block)
                    digest.update(block)
                    got += len(block)
            if got != length:
                raise ValueError(f"{name}: the download stopped after {got} of {length} bytes; start again")
            if digest.hexdigest() != want:
                raise ValueError(f"{name}: bytes {offset} to {offset + length} are not the published ones; start again")
    part.rename(root / name)
    (root / (name + ".ok")).touch()
    return f"checked   {name}, {sum(n for _, n, _ in parts) // 1000000} MB of {size // 1000000}"


def main() -> None:
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl-C ends it at once; else Python works through the whole list first. A half file is made again
    root, files = Path(sys.argv[1]), {}
    for line in LIST.read_text().splitlines():
        if not line.startswith("#"):
            name, size, offset, length, digest = line.split()
            files.setdefault((name, int(size)), []).append((int(offset), int(length), digest))
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(fetch, root, name, size, parts) for (name, size), parts in files.items()]
        bad = 0
        for job in jobs:
            try:
                print(job.result(), flush=True)
            except (OSError, ValueError) as error:
                print(f"ranges.py: {error}", file=sys.stderr)
                bad = 1
    sys.exit(bad)


main()
