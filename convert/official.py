#!/usr/bin/env python3
"""official.py LIST MODEL_DIR | --bytes LIST [MODEL_DIR]: the experts that run in the model's own 4-bit format, into MODEL_DIR/official.

config/official-experts.json names them for every layer, with a sha256 for each card's quarter. They lie on the page of our twelve-card build, which
runs all experts in this format: one file a layer and card, 384 experts one after the other, 1.8 GB. Only the bytes of the named experts are
fetched, into files of the same size with holes, and checked. A file with NAME.ok beside it was checked for this list and is not fetched again.
--bytes says how many bytes they are, with MODEL_DIR how many are still to come. At the end MODEL_DIR/official-experts.json tells the engine what is there. Needs nothing but Python.
"""
import hashlib
import http.client
import json
import signal
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PAGE = "https://huggingface.co/ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1214-NVFP4-12xV100-SXM2-PP3xTP4/resolve/{revision}/experts/"
EXPERTS, LAYERS, CARDS = 384, 40, 4
RECORD = 4_700_160  # one card's quarter of an expert


def name_of(layer: int, card: int) -> str:
    return f"L{layer:02d}-r{card}-hot.bin"


def runs(ids: list[int]) -> list[tuple[int, int]]:
    """Neighbours together: (first expert, how many)."""
    out: list[tuple[int, int]] = []
    for e in ids:
        if out and sum(out[-1]) == e:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((e, 1))
    return out


def where(url: str) -> tuple[str, str, int]:
    """Host, path and size of the file behind the page's redirect, so that all its parts come over one connection."""
    for _ in range(5):
        at = urllib.parse.urlsplit(url)
        connection = http.client.HTTPSConnection(at.netloc, timeout=60)
        connection.request("GET", at.path + ("?" + at.query if at.query else ""), headers={"Range": "bytes=0-0", "Host": at.netloc})
        answer = connection.getresponse()
        answer.read()
        connection.close()
        if answer.status == 206:
            return at.netloc, at.path + ("?" + at.query if at.query else ""), int(answer.getheader("Content-Range", "/0").rsplit("/", 1)[1])
        if answer.status not in (301, 302, 303, 307, 308):
            raise ValueError(f"{url.partition('?')[0]}: status {answer.status}")
        url = urllib.parse.urljoin(url, answer.getheader("Location", ""))
    raise ValueError("too many redirects")


def there(root: Path, name: str, want: str) -> bool:
    done = root / (name + ".ok")
    return done.is_file() and done.read_text().strip() == want and (root / name).is_file() and (root / name).stat().st_size == EXPERTS * RECORD


def fetch(root: Path, page: str, layer: int, card: int, ids: list[int], want: str) -> str:
    name = name_of(layer, card)
    done = root / (name + ".ok")
    if there(root, name, want):
        return f"there     {name}"
    done.unlink(missing_ok=True)
    host, path, size = where(page + name)
    if size != EXPERTS * RECORD:
        raise ValueError(f"{name} has {size} bytes on the page, not {EXPERTS * RECORD}")
    part, digest = root / (name + ".part"), hashlib.sha256()
    connection = http.client.HTTPSConnection(host, timeout=60)
    with part.open("wb") as f:
        f.truncate(size)
        for first, count in runs(ids):
            f.seek(first * RECORD)
            connection.request("GET", path, headers={"Range": f"bytes={first * RECORD}-{(first + count) * RECORD - 1}"})
            answer, got = connection.getresponse(), 0
            if answer.status != 206:
                raise ValueError(f"{name}: the server sent no byte range (status {answer.status}); start again")
            while block := answer.read(1 << 20):
                f.write(block)
                digest.update(block)
                got += len(block)
            if got != count * RECORD:
                raise ValueError(f"{name}: the download stopped after {got} of {count * RECORD} bytes; start again")
    connection.close()
    if digest.hexdigest() != want:
        raise ValueError(f"{name}: these are not the published experts; start again")
    part.rename(root / name)
    done.write_text(want + "\n")
    return f"checked   {name}, {len(ids)} experts, {len(ids) * RECORD // 1000000} MB"


def main() -> None:
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl-C ends it at once; a half file is made again
    if sys.argv[1] == "--bytes":
        root = Path(sys.argv[3]) / "official" if len(sys.argv) > 3 else None
        print(sum(len(row["ids"]) * RECORD for layer, row in json.loads(Path(sys.argv[2]).read_text())["layers"].items() for card in range(CARDS)
                  if root is None or not there(root, name_of(int(layer), card), row["sha256"][card])))
        return
    chosen, model = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]).resolve()
    root = model / "official"
    root.mkdir(parents=True, exist_ok=True)
    page = PAGE.format(revision=chosen["revision"])
    bad = 0
    with ThreadPoolExecutor(8) as pool:
        jobs = [pool.submit(fetch, root, page, int(layer), card, row["ids"], row["sha256"][card]) for layer, row in chosen["layers"].items() for card in range(CARDS)]
        for job in jobs:
            try:
                print(job.result(), flush=True)
            except (OSError, http.client.HTTPException, ValueError) as error:
                print(f"official.py: {error}", file=sys.stderr)
                bad = 1
    if bad:
        sys.exit(1)
    manifest = json.dumps({"format": "nvfp4-8r-mxfp4-v3-packed576", "record_bytes_after": RECORD, "files": [
        {"name": name_of(layer, card), "expert_ids": list(range(EXPERTS))} for layer in range(LAYERS) for card in range(CARDS)]}).encode()
    (root / "manifest.json").write_bytes(manifest)
    (model / "official-experts.json").write_text(json.dumps({
        "format": "exl3-native-v1", "packs": str(root), "manifest_sha256": hashlib.sha256(manifest).hexdigest(), "layers": chosen["layers"]}) + "\n")


main()
