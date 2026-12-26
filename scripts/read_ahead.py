# SPDX-License-Identifier: Apache-2.0
"""read_ahead.py PID: the experts' files from the drive into memory, six at a time, before the server's eight processes ask for them.

start.sh starts this beside the server. It says one line, what it reads or why not, and ends with process PID, its parent. A cold drive gives the
eight processes alone 0.3 to 0.6 GB/s, six readers of whole files 1.4 to 2.3 (measured on our machine). Standard library only.
"""

from __future__ import annotations

import ctypes
import json
import mmap
import os
import signal
import sys
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RANKS, EXPERTS, BOARD = 4, 384, 20  # cards of a board; experts and layers of the model's two halves
READERS, ROOM = 6, 1.3  # files at a time; memory that must be available, for one byte of them
PIECE, LOOK, PAGE = 4 << 20, 1 << 20, mmap.PAGESIZE  # what is read at once; how much of it is looked at to know whether it lies in memory
LIBC = ctypes.CDLL(None, use_errno=True)


def files(env: Mapping[str, str]) -> list[Path]:
    """Every bank the workers will open, in the order in which the two boards' workers ask."""
    banks = Path(env["EXL3_BANKS"])
    folder = dict.fromkeys(range(len(json.loads((banks / "index.json").read_bytes())["assignment"])), banks)
    for board in env.get("VLLM_V41_EXL3_SPLIT", "").strip("0"):
        parts = Path(env["VLLM_V41_EXL3_SPLIT_BANKS"])
        folder |= dict.fromkeys(map(int, json.loads((parts / f"index-{board}.json").read_bytes())["sha256"]), parts)
    if native := env.get("VLLM_V41_EXL3_NATIVE"):  # a layer whose experts are all native opens no bank
        rows = json.loads(Path(native).read_bytes())["layers"]
        folder = {layer: root for layer, root in folder.items() if len(rows.get(str(layer), {"ids": ()})["ids"]) < EXPERTS}
    return [folder[n] / f"L{n:02d}-tp{rank}.safetensors" for n in sorted(folder, key=lambda n: (n % BOARD, n)) for rank in range(RANKS)]


def absent(path: Path) -> list[tuple[int, int]]:
    """The pieces (place, bytes) of a file that do not lie in memory, by the first part of each; nothing is read for it."""
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        with mmap.mmap(f.fileno(), size, access=mmap.ACCESS_COPY) as room:  # only a mapping one may write to tells its address
            first = ctypes.c_char.from_buffer(room)
            start, found = ctypes.addressof(first), []
            for at in range(0, size, PIECE):
                pages = (min(LOOK, size - at) + PAGE - 1) // PAGE
                here = (ctypes.c_ubyte * pages)()
                if LIBC.mincore(ctypes.c_void_p(start + at), ctypes.c_size_t(pages * PAGE), here):
                    raise OSError(ctypes.get_errno(), "mincore", str(path))
                if bytes(here).count(0):
                    found.append((at, min(PIECE, size - at)))
            del first
    return found


def read(path: Path, pieces: list[tuple[int, int]]) -> None:
    room = memoryview(bytearray(PIECE))
    with path.open("rb", buffering=0) as f:
        for at, size in pieces:
            os.preadv(f.fileno(), [room[:size]], at)


def available(meminfo: Path = Path("/proc/meminfo")) -> int:
    (line,) = (line for line in meminfo.read_text().splitlines() if line.startswith("MemAvailable:"))
    return int(line.split()[1]) * 1024


def ahead(paths: list[Path], memory: int) -> Iterator[str]:
    """Says what it will do, then does it."""
    total = sum(p.stat().st_size for p in paths)
    if memory < ROOM * total:
        yield f"nothing: {total / 1e9:.1f} GB of experts want {ROOM * total / 1e9:.1f} GB of memory, {memory / 1e9:.1f} are available"
        return
    todo = [(path, pieces) for path in paths if (pieces := absent(path))]
    if not todo:
        yield f"nothing: all {total / 1e9:.1f} GB of experts lie in memory"
        return
    yield f"{sum(size for _, pieces in todo for _, size in pieces) / 1e9:.1f} of {total / 1e9:.1f} GB of experts, {READERS} files at a time"
    with ThreadPoolExecutor(READERS) as readers:
        list(readers.map(read, *zip(*todo, strict=True)))


def main() -> None:
    LIBC.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: nothing of this outlives the launch, however that ends
    if os.getppid() != int(sys.argv[1]):
        return  # it ended before the line above
    try:
        for said in ahead(files(os.environ), available()):
            print("read ahead:", said, flush=True)
    except (OSError, ValueError) as error:  # the engine names what is wrong with a bank; this only comes too early to help
        print("read ahead: nothing more:", error, flush=True)


if __name__ == "__main__":
    main()
