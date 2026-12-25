# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_STORE on disk: files, manifests, the check, the boot scan and the
fingerprint.

``VLLM_V41_STORE_DIR`` is the ROOT. A boot reads and writes only its record
set, ``ROOT/set-<hash of its fingerprint and layout>``,
which the engine core opens and locks (``open_record_set``); nothing of
another set is read, refused or deleted. Layout of a set::

    SET.json                                     what the set is (never rewritten)
    LOCK                                         held by the server that uses the set
    pinned/ and conversations/, each:
      entries/<entry>.json                         entry manifest (scheduler)
      entries/<entry>.tokens                       token ids [0, P), int32 LE (scheduler)
      chunks/<chunk>/s<stage>r<rank>.<piece>.bin   one piece (that worker)
      chunks/<chunk>/s<stage>r<rank>.json          that worker's piece manifest

Every file has one writer, is written to a temporary name in its directory,
flushed, fsynced and renamed, and is never rewritten. A worker writes its
piece manifest last. The scheduler checks an entry before it admits a hit
that reads any DISK piece; the first failure refuses the entry with one
``Refusal`` reason. A chunk that left RAM is checked only once every
worker's piece manifest of it is on disk: until then
a request continuing its entry reads cold (``store_writing``), unless a
worker's failure record of the chunk is in this run's directory under
``/dev/shm/v41-store-failures``, which refuses the entry with
``write_failed``. No retry, no partial restore. Imported only with the
store on. Logs name entries, files, positions and byte counts only.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import stat
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from vllm.logger import init_logger
from vllm.v1.core.sched.v41_multi_seq import (
    PREFIX_LOG_KNOB,
    STORE_BUDGET_KNOBS,
    STORE_DIR_KNOB,
    STORE_DUMP_KNOB,
    STORE_KNOB,
)
from vllm.v1.core.sched.v41_store import (
    CHUNK,
    Candidate,
    Conversation,
    EntryKind,
    KeptOp,
    PinConflict,
    Pinned,
    PinKey,
    PinRefused,
    PinResult,
    Pool,
    parse_pin_key,
    pin_reply,
    pool_of,
    Chunk,
    ChunkId,
    Entry,
    EntryId,
    Geometry,
    HostPiece,
    IndexPiece,
    NoEntry,
    PagePiece,
    Piece,
    Position,
    Refusal,
    RestoreOp,
    RingPiece,
    SaveOp,
    SkipSaveOp,
    StepOp,
    StoreConfig,
    StoreRoot,
    StoreHit,
    StoreIndex,
    StoreLookup,
    StoreRefused,
    StoreWriting,
    Tier,
    TooShort,
    ChunkSpan,
    HeadSpan,
    Span,
    head_pages,
    piece_bytes,
    source_ratio,
    span_bytes,
    span_pieces,
    store_flag,
    token_bytes,
    tokens_bytes,
    writer_ranks,
)

logger = init_logger(__name__)

FORMAT = 1
# Switches that do not change the saved bits.
FINGERPRINT_EXCLUDED = frozenset(
    {
        "VLLM_V41_PP_CONTROL_AHEAD",
        "VLLM_V41_PP_HOSTGAP_TIMING",
        "VLLM_V41_KV_PAGES",
        "VLLM_V41_KV_DIRECT_SCRATCH",
        "VLLM_V41_STORE_LRU",
        "VLLM_V41_STORE_EMPTY_ROWS",
        "VLLM_V41_STORE_VERIFY4",
        STORE_KNOB,
        STORE_DIR_KNOB,
        *STORE_BUDGET_KNOBS,
        STORE_DUMP_KNOB,
        PREFIX_LOG_KNOB,
    }
)
_READ_BLOCK = 1 << 22


# --- layout and atomic writes -------------------------------------------------
@dataclass(frozen=True)
class Layout:
    root: Path

    @property
    def entries(self) -> Path:
        return self.root / "entries"

    @property
    def chunks(self) -> Path:
        return self.root / "chunks"

    def entry_manifest(self, entry: str) -> Path:
        return self.entries / f"{entry}.json"

    def token_file(self, entry: str) -> Path:
        return self.entries / f"{entry}.tokens"

    def chunk_dir(self, chunk: str) -> Path:
        return self.chunks / chunk

    def piece_path(self, chunk: str, piece: Piece) -> Path:
        return self.chunk_dir(chunk) / piece_file_name(piece)

    def piece_manifest(self, chunk: str, stage: int, rank: int) -> Path:
        return self.chunk_dir(chunk) / f"s{stage}r{rank}.json"


def piece_file_name(piece: Piece) -> str:
    if isinstance(piece, HostPiece):
        return f"s{piece.stage}r0.host.L{piece.source}.bin"
    if isinstance(piece, IndexPiece):
        return f"s{piece.stage}r{piece.rank}.index.L{piece.source}.bin"
    if isinstance(piece, RingPiece):
        return f"s{piece.stage}r{piece.rank}.ring.L{piece.layer}.bin"
    return f"s{piece.stage}r{piece.rank}.pages.{piece.layer}.bin"


PRIVATE_DIR, PRIVATE_FILE = 0o700, 0o600  # set by the store itself


def make_private_dirs(directory: Path) -> None:
    """``directory`` and its missing parents, each with mode 700 whatever the
    umask. A folder that exists is left as it is (the store changes no mode
    it did not create); several workers may make the same folder at once."""
    missing = []
    at = directory
    while not at.exists():
        missing.append(at)
        at = at.parent
    for folder in reversed(missing):
        try:
            os.mkdir(folder, PRIVATE_DIR)
        except FileExistsError:
            continue  # another worker made it, the same way
        os.chmod(folder, PRIVATE_DIR)


def atomic_write(path: Path, data: bytes | Iterable[bytes]) -> str:
    """Write to a temporary name in the same directory, flush, fsync, rename,
    fsync the directory; the file has mode 600 whatever the umask. Returns
    the sha256 of the bytes written. On any OS error the temporary file is
    removed and the error propagates."""
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    digest = hashlib.sha256()
    parts = [data] if isinstance(data, (bytes, bytearray, memoryview)) else data
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, PRIVATE_FILE)
        with os.fdopen(fd, "wb") as f:
            os.fchmod(f.fileno(), PRIVATE_FILE)
            for part in parts:
                f.write(part)
                digest.update(part)
            f.flush()
            os.fsync(f.fileno())
        os.rename(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(_READ_BLOCK):
            digest.update(block)
    return digest.hexdigest()


# --- pieces per worker ------------------------------------------------------------
def worker_pieces(geometry: Geometry, stage: int, rank: int, *, head: bool) -> tuple[Piece, ...]:
    """The pieces worker (stage, rank) writes for a chunk or a head: rank 0
    writes the stage's host rows; each writer rank its per-card pieces."""
    return tuple(p for p in span_pieces(geometry, stage, head=head) if p.rank == rank)


def manifest_writers(geometry: Geometry) -> tuple[tuple[int, int], ...]:
    """(stage, rank) of every worker that writes a piece manifest per chunk."""
    ranks = writer_ranks(geometry)
    return tuple((s, r) for s in range(len(geometry.stages)) for r in ranks)


def piece_rows(geometry: Geometry, piece: Piece, span: Span) -> tuple[int, int]:
    """The row range (host, index), ring rows or block range (pages) a piece covers."""
    if isinstance(piece, (HostPiece, IndexPiece)):
        ratio = source_ratio(geometry, piece.stage, piece.source)
        return span.start // ratio, span.end // ratio
    if isinstance(piece, RingPiece):
        return 0, 256
    assert isinstance(span, HeadSpan)
    pages = head_pages(geometry, span)
    return pages.start, pages.stop


def _piece_kind(piece: Piece) -> str:
    return type(piece).__name__.removesuffix("Piece").lower()


def write_piece_files(
    layout: Layout,
    geometry: Geometry,
    chunk: Chunk,
    span: Span,
    stage: int,
    rank: int,
    pieces: Mapping[Piece, Iterable[bytes] | bytes],
) -> None:
    """One worker's files for one chunk: every piece it owns, then its piece
    manifest last. The worker's writer thread calls this; a failed write
    raises (the caller logs it) and leaves no manifest."""
    if (chunk.start, chunk.end) != (span.start, span.end):
        raise ValueError(f"V4.1 store: chunk {chunk.id} is not the span {span}")
    head = isinstance(span, HeadSpan)
    expected = worker_pieces(geometry, stage, rank, head=head)
    if set(pieces) != set(expected):
        raise ValueError(
            f"V4.1 store: worker s{stage}r{rank} chunk {chunk.id} got pieces "
            f"{sorted(map(piece_file_name, pieces))}, expected "
            f"{sorted(map(piece_file_name, expected))}"
        )
    directory = layout.chunk_dir(chunk.id)
    make_private_dirs(directory)
    listed = []
    for piece in expected:
        path = layout.piece_path(chunk.id, piece)
        sha = atomic_write(path, pieces[piece])
        size = path.stat().st_size
        want = piece_bytes(geometry, piece, span)
        if size != want:
            raise ValueError(
                f"V4.1 store: {path} has {size} bytes, the formula gives {want}"
            )
        listed.append(
            {
                "file": path.name,
                "kind": _piece_kind(piece),
                "layer": piece.source if isinstance(piece, (HostPiece, IndexPiece))
                else piece.layer,
                "range": list(piece_rows(geometry, piece, span)),
                "bytes": size,
                "sha256": sha,
            }
        )
    manifest = {
        "format": FORMAT,
        "chunk": chunk.id,
        "stage": stage,
        "rank": rank,
        "start": chunk.start,
        "end": chunk.end,
        "head": head,
        "forward_start": span.forward_start if head else None,
        "pieces": listed,
    }
    atomic_write(
        layout.piece_manifest(chunk.id, stage, rank),
        json.dumps(manifest, sort_keys=True).encode(),
    )


def delete_worker_files(layout: Layout, geometry: Geometry, chunk: str, stage: int,
                        rank: int) -> None:
    """A worker deletes its own files of a dropped chunk (piece manifest
    first), then removes the chunk directory if it is now empty."""
    directory = layout.chunk_dir(chunk)
    manifest = layout.piece_manifest(chunk, stage, rank)
    if manifest.exists():
        manifest.unlink()
    prefix = f"s{stage}r{rank}."
    if directory.is_dir():
        for path in directory.iterdir():
            if path.name.startswith(prefix) or path.name.startswith(f".{prefix}"):
                path.unlink()
    remove_empty_dir(directory)


def remove_empty_dir(directory: Path) -> None:
    """rmdir if empty; another worker's files may remain (it removes the
    directory after its own), or another worker removed it first."""
    try:
        directory.rmdir()
    except FileNotFoundError:
        return
    except OSError as e:
        if e.errno != errno.ENOTEMPTY:
            raise


# --- fingerprint ----------------------------------------------------------------
def fingerprint(inputs: Mapping) -> str:
    """sha256 over the canonical JSON of the inputs."""
    text = json.dumps(inputs, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _dir_sizes(path: str | None) -> dict[str, int] | None:
    if path is None:
        return None
    root = Path(path)
    if root.is_file():
        return {root.name: root.stat().st_size}
    if not root.is_dir():
        raise ValueError(f"{STORE_KNOB}: model path {path!r} is not a local file or directory")
    return {
        str(p.relative_to(root)): p.stat().st_size
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def exl3_files(
    banks: Path, library: Path, environ: Mapping[str, str] = os.environ
) -> dict[str, str]:
    """Bind the store to the bank hashes verified by read_bank on each rank."""
    files = {
        f"exl3/{path.name}": file_sha256(path)
        for path in (banks / "index.json", banks / "exl3_moe_plan.json", library)
    }
    for switch, name in (
        ("VLLM_V41_EXL3_DECODE", "exl3_decode.so"),
        ("VLLM_V41_EXL3_PREFILL", "exl3_prefill.so"),
        ("VLLM_V41_EXL3_WINDOWS", "exl3_windows.so"),
        ("VLLM_V41_SHARED_PREFILL", "v41_shared4k.so"),
    ):
        value = environ.get(switch, "0")
        if value not in ("0", "1"):
            raise ValueError(f"{switch} must be 0 or 1, got {value!r}")
        if value == "1":
            path = library.with_name(name)
            files[f"exl3/{path.name}"] = file_sha256(path)
    for layer in range(40):
        for rank in range(4):
            stem = f"L{layer:02d}-tp{rank}"
            digest = (banks / f"{stem}.sha256").read_text().strip()
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"Invalid EXL3 bank digest for {stem}")
            files[f"exl3/{stem}"] = digest
    return files


def fingerprint_inputs(
    vllm_config, tier_digests: Mapping[str, str], environ: Mapping[str, str] = os.environ
) -> dict:
    """What decides the bits of the saved state: the config hash, the model and draft model files
    with their sizes, every VLLM_* switch but the store's own and the prefix
    log, the sha256 of the expert tally, tier map and packs manifest files
    the loader config names, and the tier digests the loader printed
    (``tier_digests``: (stage, rank) label -> digest; empty without tiers)."""
    from vllm.model_executor.layers.fused_moe.experts import nvfp4_8r_tiers

    model_config = vllm_config.model_config
    speculative = vllm_config.speculative_config
    draft = getattr(speculative, "model", None) if speculative is not None else None
    extra = dict(vllm_config.load_config.model_loader_extra_config or {})
    files = {}
    for key in ("nvfp4_8r_tally", nvfp4_8r_tiers.TIER_MAP_KEY):
        if extra.get(key):
            files[key] = file_sha256(Path(extra[key]))
    if extra.get("exl3_8r_packs"):
        library = Path(extra["exl3_8r_library"])
        # Shared prefill resolves its library from the engine directory.
        if environ.get("VLLM_V41_SHARED_PREFILL") == "1" and (
            library.parent.resolve() != Path(__file__).resolve().parents[4]
        ):
            raise ValueError("Shared prefill requires the EXL3 library in the engine root")
        files.update(exl3_files(Path(extra["exl3_8r_packs"]), library, environ))
    if extra.get("nvfp4_8r_packs"):
        files["nvfp4_8r_packs/manifest.json"] = file_sha256(
            Path(extra["nvfp4_8r_packs"]) / "manifest.json"
        )
    return {
        "format": FORMAT,
        "config_hash": vllm_config.compute_hash(),
        "model": {"path": model_config.model, "files": _dir_sizes(model_config.model)},
        "draft_model": {"path": draft, "files": _dir_sizes(draft) if draft else None},
        "env": {
            k: v
            for k, v in sorted(environ.items())
            if k.startswith("VLLM_") and k not in FINGERPRINT_EXCLUDED
        },
        "expert_files": files,
        "tier_digests": dict(sorted(tier_digests.items())),
    }


# --- entry manifests ----------------------------------------------------------------
def geometry_json(geometry: Geometry) -> dict:
    return {
        "stages": [
            {
                "start": s.start,
                "end": s.end,
                "sources": [list(x) for x in s.sources],
                "ring_layers": list(s.ring_layers),
                "page_layers": list(s.page_layers),
            }
            for s in geometry.stages
        ],
        "tp": geometry.tp,
        "block_size": geometry.block_size,
        "grain": geometry.grain,
        "window": geometry.window,
        "per_card": geometry.per_card.value,
        "chunk": geometry.chunk,
    }


# --- record sets ---------------------------------------------
SET_PREFIX = "set-"
SET_FILE = "SET.json"
LOCK_FILE = "LOCK"


def record_set_name(fingerprint_value: str, geometry: Geometry) -> str:
    """The folder under the root of the records one fingerprint and layout wrote."""
    text = json.dumps({"fingerprint": fingerprint_value, "geometry": geometry_json(geometry)},
                      sort_keys=True, separators=(",", ":"))
    return SET_PREFIX + hashlib.sha256(text.encode()).hexdigest()[:32]


@dataclass(frozen=True)
class OtherFolders:
    """What else is under the root: not read, not deleted by this boot."""

    folders: int
    record_sets: int
    bytes: int


def other_folders(root: Path, name: str) -> OtherFolders:
    folders = record_sets = nbytes = 0
    for child in sorted(root.iterdir()):
        if child.name == name:
            continue
        folders += 1
        record_sets += child.name.startswith(SET_PREFIX) and (child / SET_FILE).is_file()
        nbytes += (sum(f.stat().st_size for f in child.rglob("*") if f.is_file())
                   if child.is_dir() else child.stat().st_size)
    return OtherFolders(folders, record_sets, nbytes)


class RecordSet:
    """An open record set: its folder, with the exclusive lock on its LOCK
    file held until ``close`` (a server: for its lifetime)."""

    def __init__(self, root: Path, name: str, lock: int, others: OtherFolders) -> None:
        self.root = root
        self.name = name
        self.directory = root / name
        self.others = others
        self._lock: int | None = lock

    def close(self) -> None:
        """Release the lock (the engine's shutdown; a test's restart)."""
        if self._lock is not None:
            os.close(self._lock)
            self._lock = None


def open_record_set(
    root: Path, fingerprint_value: str, geometry: Geometry, inputs: Mapping
) -> RecordSet:
    """Once per boot, in the engine core, before the scan: make or find the
    boot's set under ``root``, lock it, and write or check its SET.json.
    A set another server holds, or a SET.json that names another fingerprint
    or layout, stops the boot; nothing is deleted."""
    name = record_set_name(fingerprint_value, geometry)
    directory = root / name
    # The records hold the text of conversations. A root or a set that
    # the group or others can reach stops the boot; the store changes no mode
    # of a folder it did not just create.
    if not root.is_dir():
        raise ValueError(f"{STORE_KNOB}: the store root {root} is not an existing directory")
    for folder in (root, directory):
        if folder.exists() and stat.S_IMODE(folder.stat().st_mode) & 0o077:
            raise ValueError(
                f"{STORE_KNOB}: {folder} has mode {stat.S_IMODE(folder.stat().st_mode):o}: the "
                f"store's folders must be private. Run `chmod 700 {folder}` (nothing was "
                "changed or deleted)"
            )
    make_private_dirs(directory)
    lock = os.open(directory / LOCK_FILE, os.O_RDWR | os.O_CREAT, PRIVATE_FILE)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(
                f"{STORE_KNOB}: record set {name} under {root} is in use by another server "
                f"(its {LOCK_FILE} is held)"
            ) from None
        path = directory / SET_FILE
        os.fchmod(lock, PRIVATE_FILE)
        if path.exists():
            made = json.loads(path.read_bytes())
            if (made.get("fingerprint") != fingerprint_value
                    or made.get("geometry") != geometry_json(geometry)):
                raise ValueError(
                    f"{STORE_KNOB}: {path} names another fingerprint or layout than this "
                    "boot's; nothing is deleted"
                )
        else:
            atomic_write(path, json.dumps({
                "format": FORMAT, "set": name, "fingerprint": fingerprint_value,
                "geometry": geometry_json(geometry), "inputs": inputs,
                "made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }, sort_keys=True, indent=1).encode())
        return RecordSet(root, name, lock, other_folders(root, name))
    except BaseException:
        os.close(lock)
        raise


class ForeignRecord(RuntimeError):
    """An entry manifest inside the boot's folder names another format,
    fingerprint, layout or entry: it was put there by hand. The boot stops;
    nothing is deleted."""


@dataclass(frozen=True)
class StoreDirs:
    """``pinned/`` and ``conversations/`` under a record set's folder,
    with the same layout. A chunk's files stay in the folder of the entry
    that made it (``Chunk.folder``)."""

    root: Path

    def of(self, pool: Pool) -> Layout:
        return Layout(self.root / pool.folder)


def kind_json(kind: EntryKind) -> dict:
    return {"pinned": kind.key} if isinstance(kind, Pinned) else {"conversation": True}


def write_entry(
    dirs: StoreDirs,
    fingerprint_value: str,
    geometry: Geometry,
    entry: Entry,
    chunks: Sequence[Chunk],
    head: Chunk,
    tokens: bytes,
) -> None:
    """The scheduler's files of one entry, in its pool's folder: the token
    file, then the manifest. The pin key is written only inside the manifest."""
    if len(tokens) != token_bytes(entry.prompt_end):
        raise ValueError(f"V4.1 store: {len(tokens)} token bytes for P {entry.prompt_end}")
    layout = dirs.of(pool_of(entry.kind))
    make_private_dirs(layout.entries)
    sha = atomic_write(layout.token_file(entry.id), tokens)
    manifest = {
        "format": FORMAT,
        "fingerprint": fingerprint_value,
        "entry": entry.id,
        "kind": kind_json(entry.kind),
        "prompt_end": entry.prompt_end,
        "ring_lo": entry.ring_lo,
        "forward_start": entry.forward_start,
        "geometry": geometry_json(geometry),
        "tokens": {"bytes": len(tokens), "sha256": sha},
        "chunks": [{"id": c.id, "start": c.start, "end": c.end, "folder": c.folder.value}
                   for c in chunks],
        "head": {"id": head.id, "start": head.start, "end": head.end,
                 "folder": head.folder.value},
    }
    atomic_write(layout.entry_manifest(entry.id), json.dumps(manifest, sort_keys=True).encode())


def delete_entry_files(dirs: StoreDirs, entry: str) -> None:
    """Manifest first: an entry without a manifest is not an entry. Ids are
    unique across both folders."""
    for pool in Pool:
        layout = dirs.of(pool)
        for path in (layout.entry_manifest(entry), layout.token_file(entry)):
            if path.exists():
                path.unlink()


# --- the check ------------------------------------------------------------------
@dataclass(frozen=True)
class Passed:
    pass


@dataclass(frozen=True)
class Failed:
    file: str
    reason: Refusal
    chunk: ChunkId | None  # the damaged chunk, None for the entry's own files


CheckResult = Passed | Failed


@dataclass(frozen=True)
class EntryFiles:
    """A parsed entry manifest."""

    entry: Entry
    spans: dict[ChunkId, Span]
    folders: dict[ChunkId, Pool]
    token_bytes: int
    token_sha256: str


def _kind_of(raw) -> EntryKind:
    if raw == {"conversation": True}:
        return Conversation()
    if isinstance(raw, dict) and set(raw) == {"pinned"}:
        return Pinned(parse_pin_key(raw["pinned"]))
    raise ValueError("entry kind")


def read_entry_manifest(
    dirs: StoreDirs, pool: Pool, entry: str, fingerprint_value: str, geometry: Geometry
) -> EntryFiles | Failed:
    path = dirs.of(pool).entry_manifest(entry)
    try:
        raw = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return Failed(str(path), Refusal.MANIFEST, None)
    if not isinstance(raw, dict) or raw.get("format") != FORMAT:
        return Failed(str(path), Refusal.FORMAT, None)
    if raw.get("geometry") != geometry_json(geometry) or raw.get("entry") != entry:
        return Failed(str(path), Refusal.FORMAT, None)
    if raw.get("fingerprint") != fingerprint_value:
        return Failed(str(path), Refusal.FINGERPRINT, None)
    try:
        kind = _kind_of(raw["kind"])
        listed = [*raw["chunks"], raw["head"]]
        chunks = [(ChunkId(c["id"]), int(c["start"]), int(c["end"])) for c in raw["chunks"]]
        folders = {ChunkId(c["id"]): Pool(c["folder"]) for c in listed}
        head = raw["head"]
        prompt_end = int(raw["prompt_end"])
        spans: dict[ChunkId, Span] = {c: ChunkSpan(a, b) for c, a, b in chunks}
        spans[ChunkId(head["id"])] = HeadSpan(
            int(head["start"]), int(head["end"]), int(raw["forward_start"])
        )
        result = EntryFiles(
            entry=Entry(
                id=EntryId(entry),
                prompt_end=Position(prompt_end),
                ring_lo=Position(int(raw["ring_lo"])),
                chunks=tuple(c for c, _, _ in chunks),
                head=ChunkId(head["id"]),
                forward_start=Position(int(raw["forward_start"])),
                kind=kind,
            ),
            spans=spans,
            folders=folders,
            token_bytes=int(raw["tokens"]["bytes"]),
            token_sha256=str(raw["tokens"]["sha256"]),
        )
    except (KeyError, TypeError, ValueError):
        return Failed(str(path), Refusal.MANIFEST, None)
    if pool_of(kind) is not pool or (
        pool is Pool.PINNED and any(f is not Pool.PINNED for f in folders.values())
    ):
        return Failed(str(path), Refusal.FORMAT, None)
    # The spans must be the chunks the arithmetic gives for P.
    expected = [(k * geometry.chunk, (k + 1) * geometry.chunk)
                for k in range(prompt_end // geometry.chunk)]
    if [(spans[c].start, spans[c].end) for c in result.entry.chunks] != expected or (
        spans[result.entry.head] != result.entry.head_span(geometry.chunk)
    ):
        return Failed(str(path), Refusal.FORMAT, None)
    if result.token_bytes != token_bytes(prompt_end):
        return Failed(str(path), Refusal.TOKENS, None)
    return result


def check_tokens(layout: Layout, files: EntryFiles, *, full: bool) -> CheckResult:
    path = layout.token_file(files.entry.id)
    if not path.is_file() or path.stat().st_size != files.token_bytes:
        return Failed(str(path), Refusal.TOKENS, None)
    if full and file_sha256(path) != files.token_sha256:
        return Failed(str(path), Refusal.TOKENS, None)
    return Passed()


def check_chunk(
    layout: Layout, geometry: Geometry, chunk: ChunkId, span: Span, *, full: bool,
) -> CheckResult:
    """Every expected piece manifest exists and parses, lists exactly the
    expected pieces, each file exists with the listed size, the listed size
    is the formula's, and (``full``) the file's sha256 is the listed one."""
    head = isinstance(span, HeadSpan)
    for stage, rank in manifest_writers(geometry):
        mpath = layout.piece_manifest(chunk, stage, rank)
        if not mpath.is_file():
            return Failed(str(mpath), Refusal.PIECE_MISSING, chunk)
        try:
            raw = json.loads(mpath.read_bytes())
            listed = {p["file"]: (int(p["bytes"]), str(p["sha256"])) for p in raw["pieces"]}
        except (OSError, ValueError, KeyError, TypeError):
            return Failed(str(mpath), Refusal.MANIFEST, chunk)
        if raw.get("format") != FORMAT:
            return Failed(str(mpath), Refusal.FORMAT, chunk)
        for piece in worker_pieces(geometry, stage, rank, head=head):
            path = layout.piece_path(chunk, piece)
            if path.name not in listed or not path.is_file():
                return Failed(str(path), Refusal.PIECE_MISSING, chunk)
            size, sha = listed[path.name]
            if path.stat().st_size != size or size != piece_bytes(geometry, piece, span):
                return Failed(str(path), Refusal.PIECE_SIZE, chunk)
            if full and file_sha256(path) != sha:
                return Failed(str(path), Refusal.PIECE_SHA256, chunk)
    return Passed()


def chunk_written(layout: Layout, geometry: Geometry, chunk: ChunkId) -> bool:
    """Every worker's piece manifest of ``chunk`` is on disk (each worker writes
    its manifest last, after its piece files): the chunk's write has landed on
    every worker and the normal check may read its files."""
    return all(layout.piece_manifest(chunk, stage, rank).is_file()
               for stage, rank in manifest_writers(geometry))


def check_entry(
    dirs: StoreDirs,
    fingerprint_value: str,
    geometry: Geometry,
    pool: Pool,
    entry: str,
    chunks: Iterable[ChunkId] | None,
    *,
    full: bool = True,
    parallel: bool = False,
) -> CheckResult:
    """The check before a disk hit, for ``chunks`` (None:
    every chunk of the entry). The first failure ends it."""
    files = read_entry_manifest(dirs, pool, entry, fingerprint_value, geometry)
    if isinstance(files, Failed):
        return files
    layout = dirs.of(pool)
    result = check_tokens(layout, files, full=full)
    if isinstance(result, Failed):
        return result
    wanted = (*files.entry.chunks, files.entry.head) if chunks is None else tuple(chunks)
    return check_listed_chunks(dirs, geometry, layout.entry_manifest(entry), files.spans,
                               files.folders, wanted, full=full, parallel=parallel)


def check_listed_chunks(
    dirs: StoreDirs,
    geometry: Geometry,
    manifest: Path,
    spans: Mapping[ChunkId, Span],
    folders: Mapping[ChunkId, Pool],
    wanted: Iterable[ChunkId],
    *,
    full: bool,
    parallel: bool = False,
) -> CheckResult:
    """The chunk part of the check: each wanted chunk, at the span and in
    the folder the entry lists (from its manifest, or from the scheduler's
    record while the manifest is still queued)."""
    if parallel:
        # Read immutable pieces concurrently. map yields in manifest order,
        # so the scheduler refuses exactly the same first damaged chunk. Join
        # before returning: no reader may overlap the resulting deletion.
        def verify(c: ChunkId) -> CheckResult:
            if c not in spans:
                return Failed(str(manifest), Refusal.MANIFEST, None)
            return check_chunk(dirs.of(folders[c]), geometry, c, spans[c], full=full)

        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="v41-verify") as pool:
            for checked in pool.map(verify, wanted):
                if isinstance(checked, Failed):
                    return checked
        return Passed()
    for chunk in wanted:
        if chunk not in spans:
            return Failed(str(manifest), Refusal.MANIFEST, None)
        result = check_chunk(dirs.of(folders[chunk]), geometry, chunk, spans[chunk], full=full)
        if isinstance(result, Failed):
            return result
    return Passed()


# --- boot scan --------------------------------------------------------------------
@dataclass(frozen=True)
class Loaded:
    files: EntryFiles
    tokens: bytes


@dataclass(frozen=True)
class BootScan:
    loaded: tuple[Loaded, ...]  # pinned first, then conversations; oldest manifest first
    refused: tuple[tuple[str, Failed], ...]  # damaged entries; their entry files are deleted
    refused_bytes: int  # the bytes of those entry files
    orphans: tuple[ChunkId, ...]  # chunk directories no passing entry lists
    orphan_bytes: int  # the bytes in those directories (the workers delete them)


def boot_scan(dirs: StoreDirs, fingerprint_value: str, geometry: Geometry) -> BootScan:
    """Every entry manifest of both folders. Pinned entries get the full
    check (every piece's sha256: they may be loaded into RAM); conversation
    entries the cheap part (format, fingerprint, token file, piece manifests,
    file sizes; the full check runs at the hit). Temporary files left by a
    crash are removed; a damaged entry's files are deleted (no boot can load
    it, and the disk budgets count only what the index holds). An entry
    manifest of another format, fingerprint or layout raises ForeignRecord
    and nothing is deleted (other boots' records are in
    other sets, which no scan reads). Pinned entries load first, so a
    conversation that inherited pinned chunks finds them."""
    loaded, refused = [], []
    refused_bytes = 0
    listed: dict[Pool, set[str]] = {pool: set() for pool in Pool}
    for pool in (Pool.PINNED, Pool.CONVERSATION):
        layout = dirs.of(pool)
        make_private_dirs(layout.entries)
        make_private_dirs(layout.chunks)
        for path in layout.entries.iterdir():
            if path.name.startswith(".") and ".tmp" in path.name:
                path.unlink()
        manifests = sorted(
            (p for p in layout.entries.iterdir() if p.suffix == ".json"),
            key=lambda p: (p.stat().st_mtime_ns, p.name),
        )
        present = {item.files.entry.id for item in loaded}
        for path in manifests:
            entry = path.stem
            result = check_entry(dirs, fingerprint_value, geometry, pool, entry, None,
                                 full=pool is Pool.PINNED)
            files = read_entry_manifest(dirs, pool, entry, fingerprint_value, geometry)
            if isinstance(result, Passed) and isinstance(files, EntryFiles):
                tokens = layout.token_file(entry).read_bytes()
                if hashlib.sha256(tokens).hexdigest() != files.token_sha256:
                    result = Failed(str(layout.token_file(entry)), Refusal.TOKENS, None)
            if isinstance(result, Failed):
                if result.reason in (Refusal.FORMAT, Refusal.FINGERPRINT):
                    raise ForeignRecord(
                        f"{STORE_KNOB} boot: {result.file} is not a record of this boot "
                        f"({result.reason.value}): it names another format, fingerprint, "
                        "layout or entry. Nothing is deleted; move it out of the record set."
                    )
                refused.append((entry, result))
                refused_bytes += sum(
                    f.stat().st_size
                    for f in (layout.entry_manifest(entry), layout.token_file(entry))
                    if f.exists()
                )
                delete_entry_files(dirs, entry)
                continue
            assert isinstance(files, EntryFiles)
            loaded.append(Loaded(files, tokens))
            present.add(entry)
            for c, folder in files.folders.items():
                listed[folder].add(c)
        for path in layout.entries.iterdir():  # token files without a manifest
            if path.suffix == ".tokens" and not layout.entry_manifest(path.stem).exists():
                path.unlink()
    orphans = tuple(
        ChunkId(p.name)
        for pool in Pool
        for p in sorted(dirs.of(pool).chunks.iterdir())
        if p.name not in listed[pool]
    )
    orphan_bytes = sum(
        f.stat().st_size
        for pool in Pool
        for chunk in orphans
        for f in (dirs.of(pool).chunks / chunk).glob("*")
        if f.is_file()
    )
    return BootScan(tuple(loaded), tuple(refused), refused_bytes, orphans, orphan_bytes)


# --- the pinned boot load -------------------------------------------------
@dataclass(frozen=True)
class PinnedLoad:
    """One pinned chunk every worker loads into RAM at boot."""

    chunk: Chunk  # tier RAM, folder PINNED
    span: Span


# --- write failure records -------------------------
# A worker whose write of a chunk's files ends in error writes a record into
# this store run's directory in RAM; the scheduler reads it only when it looks
# up a chunk in the writing state, and refuses the entry as write_failed. One
# owner each: the engine core's boot makes the run directory (and clears every
# earlier run's: one store server per host); each worker writes and deletes
# only its own records (a deleting drop of the chunk); the scheduler only reads.
FAILURE_ROOT = Path("/dev/shm")
FAILURE_PARENT = "v41-store-failures"


@dataclass(frozen=True)
class WriteFailure:
    """One record: the chunk, the worker, the error's class and number (no
    text, tokens or key)."""

    chunk: ChunkId
    stage: int
    rank: int
    error: str  # the exception's class name
    errno: int | None  # OSError.errno; None when the error carried no number


class FailureRecords:
    """The run directory of the write failure records:
    FAILURE_ROOT/FAILURE_PARENT/<run id> (a random id, nothing else in the name)."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    @property
    def run_id(self) -> str:
        return self.directory.name

    @classmethod
    def boot(cls) -> "FailureRecords":
        """Once, in the engine core's store boot, before any request and before
        the workers are handed the path: every earlier run's directory is
        cleared and this run's is made, with a random run id."""
        import secrets
        import shutil

        parent = FAILURE_ROOT / FAILURE_PARENT
        if parent.exists():
            shutil.rmtree(parent)
        directory = parent / secrets.token_hex(8)
        directory.mkdir(parents=True)
        return cls(directory)

    def _path(self, chunk: ChunkId, stage: int, rank: int) -> Path:
        return self.directory / f"{chunk}.s{stage}r{rank}.json"

    def record(self, failure: WriteFailure) -> Path:
        """A worker's writer thread. An error here is not caught: the worker
        raises at its next step (the one case where the server stops)."""
        path = self._path(failure.chunk, failure.stage, failure.rank)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps({"chunk": failure.chunk, "stage": failure.stage,
                                   "rank": failure.rank, "error": failure.error,
                                   "errno": failure.errno}))
        os.replace(tmp, path)
        return path

    def find(self, chunks: Iterable[ChunkId]) -> tuple[WriteFailure, Path] | None:
        """The first record of any of ``chunks`` (the scheduler, at a lookup
        of chunks in the writing state)."""
        for chunk in chunks:
            for path in sorted(self.directory.glob(f"{chunk}.s*r*.json")):
                raw = json.loads(path.read_text())
                return WriteFailure(ChunkId(raw["chunk"]), int(raw["stage"]), int(raw["rank"]),
                                    str(raw["error"]), raw["errno"]), path
        return None

    def delete(self, chunk: ChunkId, stage: int, rank: int) -> None:
        """A worker's deleting drop of ``chunk``: its own record goes (most
        chunks have none)."""
        self._path(chunk, stage, rank).unlink(missing_ok=True)


@dataclass(frozen=True)
class BootPlan:
    """The boot's one decision: the scan, the pinned
    entries loaded into worker RAM, the chunks the workers load, this run's
    write failure records and the folder the records are in (both handed to
    every worker with its loads). ``record_set``: the open set of a boot from
    the switches; None for a scheduler-only test on a bare folder."""

    scan: BootScan
    pinned_in_ram: frozenset[EntryId]
    loads: tuple[PinnedLoad, ...]
    ram_bytes: int
    failures: FailureRecords
    directory: Path
    record_set: RecordSet | None


def plan_boot(config: StoreConfig, geometry: Geometry, fingerprint_value: str,
              record_set: RecordSet | None = None) -> BootPlan:
    """Scan both folders (pinned entries fully checked), then choose, oldest
    manifest first, the pinned entries whose new chunks fit the pinned RAM
    budget; a chunk shared by layered entries counts once."""
    if record_set is not None and record_set.directory != config.directory:
        raise ValueError(f"{STORE_KNOB}: the plan's folder {config.directory} is not the open "
                         f"record set {record_set.directory}")
    scan = boot_scan(StoreDirs(config.directory), fingerprint_value, geometry)
    chosen: list[EntryId] = []
    loads: list[PinnedLoad] = []
    seen: set[ChunkId] = set()
    used = 0
    for item in scan.loaded:
        entry = item.files.entry
        if not isinstance(entry.kind, Pinned):
            continue
        new = [c for c in (*entry.chunks, entry.head) if c not in seen]
        cost = sum(span_bytes(geometry, item.files.spans[c]) for c in new)
        if used + cost > config.budgets.pinned_ram:
            continue
        used += cost
        chosen.append(entry.id)
        for c in new:
            seen.add(c)
            span = item.files.spans[c]
            loads.append(PinnedLoad(Chunk(c, Position(span.start), Position(span.end),
                                          Tier.RAM, Pool.PINNED), span))
    return BootPlan(scan, frozenset(chosen), tuple(loads), used,
                    FailureRecords.boot(), config.directory, record_set)


_BOOT_PLAN: BootPlan | None = None


def set_boot_plan(plan: BootPlan) -> None:
    global _BOOT_PLAN
    _BOOT_PLAN = plan


def take_boot_plan() -> BootPlan:
    global _BOOT_PLAN
    if _BOOT_PLAN is None:
        raise RuntimeError(
            f"{STORE_KNOB}=1: the engine core did not prepare the store's boot (prepare_boot)"
        )
    plan, _BOOT_PLAN = _BOOT_PLAN, None
    return plan


def worker_load_pinned(worker, loads: tuple[PinnedLoad, ...], failures: Path, directory: Path):
    """Run in each worker by the engine core's collective_rpc: this run's
    write failure records directory and the folder of the boot's record set
    (the worker has none before this call), then load this worker's pieces
    of the planned pinned chunks into RAM (GPU side, thin)."""
    import time as _time

    from vllm.distributed import get_pp_group, get_tp_group

    runner = worker.model_runner
    store_worker = runner.v41_multi_seq._store_worker()
    store_worker.store.boot(FailureRecords(failures), StoreDirs(directory))
    began = _time.perf_counter()
    count, nbytes = store_worker.store.load_pinned(loads)
    stage, rank = get_pp_group().rank_in_group, get_tp_group().rank_in_group
    return f"s{stage}r{rank}", count, nbytes, _time.perf_counter() - began


# --- the dump hook (test only) -------------------------------------------------------
def open_dump(config: StoreConfig, process: str):
    """VLLM_V41_STORE_DUMP: the process's dump writer, or None; the hook's
    module is imported only when the switch names a directory."""
    return open_dump_dir(config.dump, process)


def open_dump_dir(directory: Path | None, process: str):
    if directory is None:
        return None
    from vllm.models.deepseek_v41.store_dump import DumpWriter

    return DumpWriter(directory, process)


# --- the scheduler's store: index + files -------------------------------------------
@dataclass(frozen=True)
class _Queued:
    """An entry whose token file and manifest are handed to the writer and
    not known to be written: its chunks' spans and folders, from the
    scheduler's own record (what the manifest will list)."""

    future: Future
    spans: dict[ChunkId, Span]
    folders: dict[ChunkId, Pool]


class SchedulerStore:
    """The scheduler process's store: the index (StoreIndex), the entry
    files it writes, the check before a disk hit, the boot scan.
    ``pinned_in_ram``: the pinned entries the boot plan loaded into worker
    RAM; every other loaded entry is DISK tier."""

    @classmethod
    def from_dir(cls, config: StoreConfig, geometry: Geometry, fingerprint_value: str,
                 num_slots: int) -> "SchedulerStore":
        """A scheduler-only boot (tests, the CPU drivers): plan and build at once."""
        return cls(config, geometry, fingerprint_value, num_slots,
                   plan_boot(config, geometry, fingerprint_value))

    def __init__(
        self,
        config: StoreConfig,
        geometry: Geometry,
        fingerprint_value: str,
        num_slots: int,
        boot: BootPlan,
    ) -> None:
        if geometry.chunk != CHUNK:
            raise ValueError(f"V4.1 store: chunk {geometry.chunk}")
        self.config = config
        self.geometry = geometry
        self.fingerprint = fingerprint_value
        if boot.directory != config.directory:
            raise RuntimeError(f"{STORE_KNOB}: the boot plan scanned {boot.directory}, the "
                               f"store is on {config.directory}")
        self.dirs = StoreDirs(config.directory)
        self.record_set = boot.record_set  # its lock is held until shutdown
        self.index = StoreIndex(geometry, config.budgets, num_slots)
        self._verify4 = store_flag("VLLM_V41_STORE_VERIFY4")
        self.dump = open_dump(config, "sched")  # test only
        self.saved_at: dict[EntryId, float] = {}
        self.hit_at: dict[EntryId, float] = {}
        self.counters = {"hits": 0, "refused": {}, "pins_refused": 0}
        self.failures = boot.failures
        # After the boot below, the entry files (token
        # file and manifest, and their deletion) belong to one writer thread,
        # in the order the scheduling thread hands them over; the scheduling
        # thread never waits for it. Both books are the scheduling thread's.
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v41-store-entries")
        self._jobs: list[Future] = []
        self._queued: dict[EntryId, _Queued] = {}
        scan = boot.scan
        pinned_in_ram = boot.pinned_in_ram
        for entry, failed in scan.refused:
            logger.warning(
                "%s boot: entry %s is damaged (%s, file %s); its files are deleted",
                STORE_KNOB, entry, failed.reason.value, failed.file,
            )
        loaded_ids = {item.files.entry.id for item in scan.loaded}
        if not pinned_in_ram <= loaded_ids:
            raise RuntimeError(
                f"{STORE_KNOB}: the boot plan loaded entries the scan did not pass: "
                f"{sorted(pinned_in_ram - loaded_ids)}"
            )
        for item in scan.loaded:
            files = item.files
            self.index.load(
                files.entry, item.tokens,
                {c: (s.start, s.end) for c, s in files.spans.items()},
                files.folders, ram=files.entry.id in pinned_in_ram,
            )
            self.saved_at[files.entry.id] = self.dirs.of(pool_of(files.entry.kind)).entry_manifest(
                files.entry.id).stat().st_mtime
        dropped = self.index.fit_disk_budget()
        for entry in self.index.take_dropped():
            delete_entry_files(self.dirs, entry)
        if scan.orphans:
            self.index.queue_drop(scan.orphans)
        b = config.budgets
        if self.record_set is None:
            where = f"folder {config.directory} (no record set: a scheduler-only boot)"
        else:
            others = self.record_set.others
            where = (
                f"record set {config.directory} under root {self.record_set.root} "
                f"({others.folders} other folders under the root, {others.record_sets} of "
                f"them record sets, {others.bytes} B: not read, not deleted)"
            )
        logger.info(
            "%s=1 active (scheduler): %s; budgets: pinned RAM %d B, conversation "
            "RAM %d B, pinned disk %d B, conversation disk %d B; boot scan: %d pinned and %d "
            "conversation entries loaded (%d pinned in RAM, %d B), %d damaged entries removed "
            "(%d B of entry files), %d over the conversation disk budget dropped, %d unlisted "
            "chunk directories to delete (%d B); write failure records %s (run %s).",
            STORE_KNOB, where, b.pinned_ram, b.conversation_ram, b.pinned_disk,
            b.conversation_disk, len(self.index.pins),
            len(self.index.entries) - len(self.index.pins), len(pinned_in_ram),
            self.index.ram[Pool.PINNED], len(scan.refused), scan.refused_bytes, len(dropped),
            len(scan.orphans), scan.orphan_bytes, self.failures.directory, self.failures.run_id,
        )
        if self.index.disk[Pool.PINNED] > b.pinned_disk:
            logger.warning(
                "%s boot: pinned entries hold %d B on disk, over %s=%d (none is dropped; "
                "new pins will be refused)", STORE_KNOB, self.index.disk[Pool.PINNED],
                "VLLM_V41_STORE_PINNED_DISK_BYTES", b.pinned_disk,
            )

    def _forget(self) -> None:
        """Dropped entries: their files are deleted by the writer, after any
        write of them still queued (one writer, in order); nothing waits."""
        for entry in self.index.take_dropped():
            self._queued.pop(entry, None)
            self._jobs.append(self._writer.submit(delete_entry_files, self.dirs, entry))
            self.saved_at.pop(entry, None)
            self.hit_at.pop(entry, None)

    def _reap(self) -> None:
        """Finished writer jobs leave the books. A job's exception is raised
        here, on the scheduling thread (an entry write's OSError is not one:
        the job logs it, as the workers log theirs)."""
        if not self._jobs:
            return
        done = [f for f in self._jobs if f.done()]
        if not done:
            return
        self._jobs = [f for f in self._jobs if f not in done]
        self._queued = {e: q for e, q in self._queued.items() if not q.future.done()}
        for f in done:
            error = f.exception()
            if error is not None:
                raise error

    def _write_entry(self, entry: Entry, chunks: list[Chunk], head: Chunk, tokens: bytes,
                     request_id: str, queued_at: float) -> None:
        """On the writer thread: one entry's token file, then its manifest."""
        began = time.perf_counter()
        try:
            write_entry(self.dirs, self.fingerprint, self.geometry, entry, chunks, head, tokens)
        except OSError as e:
            logger.error(
                "%s: scheduler could not write entry %s (%s: %s); it has no manifest: a disk "
                "hit on it reads cold, and a restart finds none of it",
                STORE_KNOB, entry.id, e.filename, e.strerror,
            )
            return
        logger.info(
            "%s entry write done: request %s entry %s prompt_end %d queued_ms %.3f "
            "write_entry_ms %.3f",
            STORE_KNOB, request_id, entry.id, entry.prompt_end, (began - queued_at) * 1e3,
            (time.perf_counter() - began) * 1e3,
        )

    def shutdown(self) -> None:
        """The engine's shutdown: every queued entry write and deletion is
        done when this returns; a writer job's exception is raised. The
        record set's lock is released."""
        try:
            self._writer.shutdown(wait=True)
            self._reap()
        finally:
            if self.record_set is not None:
                self.record_set.close()

    def lookup(
        self, tokens: Sequence[int], grain: int, holder: str
    ) -> tuple[StoreLookup, RestoreOp | None]:
        """The store's answer for request ``holder`` whose decision is cold
        today; a hit comes with the RestoreOp for its NewRequestData, and its
        chunks are held until ``release(holder)``."""
        self._reap()
        self.index.release(holder)
        found = self.index.lookup(tokens, grain)
        if isinstance(found, (NoEntry, TooShort)):
            return found, None
        assert isinstance(found, Candidate)
        disk = found.disk
        if found.writing:
            failed = self.failures.find(found.writing)
            if failed is not None:
                failure, path = failed
                # The entry leaves the index; the DropOp of its chunks has each
                # worker delete its own record.
                return self._refuse(found, str(path), Refusal.WRITE_FAILED, failure.chunk,
                                    f"chunk {failure.chunk} worker s{failure.stage}"
                                    f"r{failure.rank}: {failure.error} errno {failure.errno}"), None
            landed = tuple(
                c for c in found.writing
                if chunk_written(self.dirs.of(self.index.chunks[c].chunk.folder), self.geometry, c)
            )
            self.index.written(landed)
            pending = tuple(c for c in found.writing if c not in landed)
            if pending:
                logger.info(
                    "%s: entry %s has %d chunk%s still being written (%s); the request reads "
                    "cold, the entry stays", STORE_KNOB, found.entry, len(pending),
                    "" if len(pending) == 1 else "s", " ".join(pending),
                )
                return StoreWriting(found.entry, found.prompt_end, pending), None
            disk = (*disk, *landed)
        if disk:
            parallel = self._verify4 and len(disk) >= 4
            pool = pool_of(self.index.entries[found.entry].entry.kind)
            queued = self._queued.get(found.entry)
            if queued is not None:
                # Its token file and manifest are still queued: the record
                # is the entry; the chunks on disk are checked as listed.
                result = check_listed_chunks(
                    self.dirs, self.geometry, self.dirs.of(pool).entry_manifest(found.entry),
                    queued.spans, queued.folders, disk, full=True,
                    parallel=parallel,
                )
            else:
                result = check_entry(
                    self.dirs, self.fingerprint, self.geometry, pool, found.entry, disk,
                    parallel=parallel,
                )
            if isinstance(result, Failed):
                return self._refuse(found, result.file, result.reason, result.chunk, None), None
        restore = self.index.hit(found, holder)
        self.counters["hits"] += 1
        self.hit_at[found.entry] = time.time()
        return StoreHit(found.entry, found.prompt_end, found.at), restore

    def _refuse(self, found: Candidate, file: str, reason: Refusal, damaged: ChunkId | None,
                detail: str | None) -> StoreRefused:
        """The entry is refused (and, for a damaged chunk, every entry that
        lists it): typed, counted and logged; the request reads cold."""
        dropped = self.index.refuse(found.entry, damaged)
        self._forget()
        refused = self.counters["refused"]
        refused[reason.value] = refused.get(reason.value, 0) + 1
        logger.warning(
            "%s: entry %s refused (%s, file %s%s); the request reads cold; %d entr%s dropped",
            STORE_KNOB, found.entry, reason.value, file, "" if detail is None else f", {detail}",
            len(dropped), "y" if len(dropped) == 1 else "ies",
        )
        return StoreRefused(found.entry, found.prompt_end, file, reason)

    def release(self, holder: str) -> None:
        """The step that carried ``holder``'s RestoreOp came back (or the
        request will not start from it): its held chunks may go."""
        self.index.release(holder)

    def save(
        self, slot: int, tokens: Sequence[int], ring_lo: int,
        pinned_entries: frozenset[EntryId], request_id: str, forward_start: int,
        pin: PinKey | None = None,
    ) -> tuple[SaveOp | SkipSaveOp | KeptOp, PinResult | None]:
        """A prompt end: a conversation entry, or with ``pin`` a pinned one.
        The entry's files are handed to the writer. The line
        'entry write queued' gives the scheduling thread's part: hold_ms
        (wall), thread_ms (this thread's CPU time over the same span: less
        than hold_ms when the thread waited, for the GIL or a CPU), and the
        parts index_ms, forget_ms, submit_ms."""
        began = time.perf_counter()
        began_cpu = time.thread_time()
        self._reap()
        result: PinResult | None = None
        index_began = time.perf_counter()
        if pin is None:
            op = self.index.save(slot, tokens, ring_lo, pinned_entries, forward_start)
        else:
            op, result = self.index.pin(slot, tokens, ring_lo, pinned_entries,
                                        forward_start, pin)
        forget_began = time.perf_counter()
        self._forget()
        forget_ended = time.perf_counter()
        if result is not None:
            if isinstance(result, (PinRefused, PinConflict)):
                self.counters["pins_refused"] += 1
            logger.info("%s pin: request %s %s", STORE_KNOB, request_id,
                        " ".join(f"{k} {v}" for k, v in pin_reply(result).items()))
        if isinstance(op, SkipSaveOp):
            if pin is None:
                logger.info(
                    "%s: no entry for the prompt ending at %d in slot %d: %d B over %s=%d",
                    STORE_KNOB, op.prompt_end, slot, op.need, op.budget_name, op.budget,
                )
            return op, result
        if isinstance(op, KeptOp):
            return op, result
        record = self.index.entries[op.entry]
        dump_ms = "none"
        if self.dump is not None:
            from vllm.models.deepseek_v41.store_dump import DumpKind

            dump_began = time.perf_counter()
            self.dump.event(DumpKind.SAVE, request_id, slot, op.prompt_end, op.prompt_end,
                            {"tokens": tokens_bytes(tokens)})
            dump_ms = f"{(time.perf_counter() - dump_began) * 1e3:.3f}"
        submit_began = time.perf_counter()
        entry = record.entry
        chunks = [self.index.chunks[c].chunk for c in entry.chunks]
        spans: dict[ChunkId, Span] = {c.id: ChunkSpan(c.start, c.end) for c in chunks}
        spans[op.head.id] = HeadSpan(op.head.start, op.head.end, entry.forward_start)
        future = self._writer.submit(self._write_entry, entry, chunks, op.head, record.tokens,
                                     request_id, time.perf_counter())
        self._jobs.append(future)
        self._queued[op.entry] = _Queued(
            future, spans, {c.id: c.folder for c in (*chunks, op.head)})
        self.saved_at[op.entry] = time.time()
        ended_cpu = time.thread_time()
        ended = time.perf_counter()
        # The scheduling thread's part, before the step goes to the workers.
        logger.info(
            "%s entry write queued: request %s entry %s prompt_end %d hold_ms %.3f dump_ms %s "
            "thread_ms %.3f index_ms %.3f forget_ms %.3f submit_ms %.3f",
            STORE_KNOB, request_id, op.entry, op.prompt_end, (ended - began) * 1e3, dump_ms,
            (ended_cpu - began_cpu) * 1e3, (forget_began - index_began) * 1e3,
            (forget_ended - forget_began) * 1e3, (ended - submit_began) * 1e3,
        )
        return op, result

    def drop_pin(self, key: PinKey) -> EntryId | None:
        self._reap()
        entry = self.index.drop_pin(key)
        self._forget()
        if entry is not None:
            logger.info("%s pin: key %s dropped (entry %s)", STORE_KNOB, key, entry)
        return entry

    def listing(self) -> dict:
        """Every entry, and the pools' totals."""
        rows = self.index.listing()
        for row in rows:
            row["saved_at"] = self.saved_at.get(row["entry"])
            row["last_hit_at"] = self.hit_at.get(row["entry"])
        b = self.config.budgets
        return {
            "entries": rows,
            "pools": {
                pool.value: {"ram_bytes": self.index.ram[pool], "disk_bytes": self.index.disk[pool],
                             "ram_budget": b.ram(pool), "disk_budget": b.disk(pool)}
                for pool in Pool
            },
            "counters": {"hits": self.counters["hits"],
                         "refused": dict(self.counters["refused"]),
                         "pins_refused": self.counters["pins_refused"]},
        }

    def stats(self) -> dict:
        """For SchedulerStats (and /metrics): string keys, numbers only. Kit
        9Z: the entries by kind and tier are the index's kept counts (the
        same numbers listing() gives; listing() walked every entry and chunk
        on every scheduler step)."""
        entries = self.index.entry_counts()
        nbytes = {f"{pool.value}/{medium}": used[pool]
                  for medium, used in (("ram", self.index.ram), ("disk", self.index.disk))
                  for pool in Pool}
        return {"entries": entries, "bytes": nbytes, "hits": self.counters["hits"],
                "refused": dict(self.counters["refused"]),
                "pins_refused": self.counters["pins_refused"]}

    def take_ops(self) -> tuple[StepOp, ...]:
        return self.index.take_ops()

    def dump_start(self, request_id: str, slot: int, at: int, tokens: Sequence[int]) -> None:
        """VLLM_V41_STORE_DUMP: a request starts at ``at`` from the state of
        the prompt ``tokens`` (a store or snapshot hit)."""
        from vllm.models.deepseek_v41.store_dump import DumpKind

        self.dump.event(DumpKind.START, request_id, slot, at, len(tokens),
                        {"tokens": tokens_bytes(tokens)})


# --- boot from the engine's config -------------------------------------------
def draft_window_layers(vllm_config) -> tuple[str, ...]:
    """The drafter's paged window caches: dspark.py builds the DSpark model
    under the prefix ``dspark.model`` with three layers, each keeping
    ``layers.{i}.attn.window_cache``."""
    speculative = vllm_config.speculative_config
    if speculative is None or speculative.method != "dspark":
        return ()
    return tuple(f"dspark.model.layers.{i}.attn.window_cache" for i in range(3))


def geometry_for(text, starts, tp: int, groups, draft_layers) -> Geometry:
    """The store geometry for stages starting at layers ``starts``. Each stage's
    sources come from the engine's own stage plan (contract.stage_plans), which
    also refuses a layout the engine does not run."""
    import math

    from vllm.models.deepseek_v41.contract import stage_plans
    from vllm.v1.core.sched.v41_store import PerCard, build_stage_geometry

    plans = stage_plans(text, starts)
    windows = {
        (g.kv_cache_spec.block_size, getattr(g.kv_cache_spec, "sliding_window", None))
        for g in groups
        if any(name.endswith(".attn.window_cache") for name in g.layer_names)
    }
    if len(windows) != 1 or None in next(iter(windows)):
        raise ValueError(
            f"{STORE_KNOB}=1 needs the paged window caches in groups of one block "
            f"size and one sliding window, got {sorted(windows, key=str)}"
        )
    ((block_size, window),) = windows
    return build_stage_geometry(
        compress_ratios=tuple(text.compress_ratios),
        kv_sources=tuple(text.kv_source_layer_ids),
        num_layers=text.num_hidden_layers,
        stage_starts=tuple(starts),
        stage_sources=tuple(plan.store_sources for plan in plans),
        tp=tp,
        block_size=block_size,
        grain=math.lcm(*(g.kv_cache_spec.block_size for g in groups)),
        window=window,
        target_prefix="model",
        draft_window_layers=draft_layers,
        # Per rank: that the four ranks hold identical per-card bytes
        # is not shown (then PerCard.PER_STAGE would do).
        per_card=PerCard.PER_RANK,
    )


def geometry_from_config(vllm_config, kv_cache_config) -> Geometry:
    """The store geometry from the engine's config, the same in every process."""
    from vllm.distributed.utils import get_pp_indices

    text = vllm_config.model_config.hf_text_config
    pp = vllm_config.parallel_config.pipeline_parallel_size
    starts = tuple(get_pp_indices(text.num_hidden_layers, rank, pp)[0] for rank in range(pp))
    return geometry_for(
        text,
        starts,
        vllm_config.parallel_config.tensor_parallel_size,
        kv_cache_config.kv_cache_groups,
        draft_window_layers(vllm_config),
    )


# The workers' tier digests, handed over by the engine core before the
# scheduler is built (set_tier_digests); None: not handed over.
_TIER_DIGESTS: dict[str, str] | None = None


def worker_tier_digest(worker, stage: int | None = None, rank: int | None = None):
    """Run in each worker by the engine core's collective_rpc: its
    (stage, rank) label and the TierPlan digest its loader recorded."""
    from vllm.model_executor.layers.fused_moe.experts import nvfp4_8r_tiers

    if stage is None or rank is None:
        from vllm.distributed import get_pp_group, get_tp_group

        stage, rank = get_pp_group().rank_in_group, get_tp_group().rank_in_group
    return f"s{stage}r{rank}", nvfp4_8r_tiers.LOADED_DIGEST


def collect_tier_digests(reports) -> dict[str, str] | None:
    """Every worker's report: all digests (a tier plan) or none (no plan)."""
    have = [(label, d) for label, d in reports if d is not None]
    if not have:
        return None
    if len(have) != len(reports):
        raise ValueError(f"{STORE_KNOB}: tier digests from some workers only: {sorted(reports)}")
    return dict(sorted(have))


def set_tier_digests(digests: dict[str, str] | None) -> None:
    global _TIER_DIGESTS
    _TIER_DIGESTS = None if digests is None else dict(digests)


def scheduler_tier_digests(vllm_config) -> dict[str, str]:
    """The tier digests for the fingerprint: the
    workers' (engine core: collective_rpc after load, set_tier_digests). A
    boot whose loader config names a tier plan without them is refused, and
    digests without a named plan are a fault."""
    from vllm.model_executor.layers.fused_moe.experts import nvfp4_8r_tiers

    extra = dict(vllm_config.load_config.model_loader_extra_config or {})
    planned = [k for k in ("nvfp4_8r_tally", nvfp4_8r_tiers.TIER_MAP_KEY,
                           "nvfp4_8r_packs") if extra.get(k)]
    if planned and _TIER_DIGESTS is None:
        raise ValueError(
            f"{STORE_KNOB}=1 with an nvfp4_8r tier plan ({', '.join(planned)}): the "
            "workers' tier digests did not reach the scheduler, and the fingerprint "
            "must cover them"
        )
    if not planned and _TIER_DIGESTS:
        raise ValueError(f"{STORE_KNOB}: tier digests {_TIER_DIGESTS} but no tier plan named")
    return dict(_TIER_DIGESTS or {})


def scheduler_store(vllm_config, kv_cache_config, num_slots: int) -> SchedulerStore:
    """Scheduler._v41_init_multi_seq: the store, from the switches and the config."""
    from vllm.v1.core.sched.v41_multi_seq import store_config

    root = store_config()
    if root is None:
        raise ValueError(f"scheduler_store called with {STORE_KNOB} off")
    geometry = geometry_from_config(vllm_config, kv_cache_config)
    value = fingerprint(fingerprint_inputs(vllm_config, scheduler_tier_digests(vllm_config)))
    plan = take_boot_plan()
    record_set = plan.record_set
    if record_set is None or record_set.name != record_set_name(value, geometry):
        raise RuntimeError(
            f"{STORE_KNOB}: the scheduler's fingerprint and layout are not those of the "
            "record set the engine core opened"
        )
    return SchedulerStore(root.in_set(record_set.directory), geometry, value, num_slots, plan)


def prepare_boot(vllm_config, kv_cache_config) -> BootPlan:
    """The engine core, after the workers and before the scheduler: the boot's
    record set opened and locked under the root, then
    the scan and the pinned RAM plan, made once."""
    from vllm.v1.core.sched.v41_multi_seq import store_config

    root: StoreRoot | None = store_config()
    if root is None:
        raise ValueError(f"prepare_boot called with {STORE_KNOB} off")
    geometry = geometry_from_config(vllm_config, kv_cache_config)
    inputs = fingerprint_inputs(vllm_config, scheduler_tier_digests(vllm_config))
    value = fingerprint(inputs)
    record_set = open_record_set(root.directory, value, geometry, inputs)
    try:
        return plan_boot(root.in_set(record_set.directory), geometry, value, record_set)
    except BaseException:
        record_set.close()
        raise
