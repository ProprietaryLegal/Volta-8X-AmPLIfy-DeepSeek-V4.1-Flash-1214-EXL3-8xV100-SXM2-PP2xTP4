# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_STORE, worker side.

Each worker process (stage, rank) owns the bytes of its own pieces: in RAM,
and on disk the files it writes. It decides nothing: it runs the
scheduler's ops in step order (``SaveOp`` after the forward that ends a
prompt, ``RestoreOp`` in add_request, ``DropOp`` at the start of a step)
and checks them against its own arithmetic.

- Save: rings from the slot's host ring snapshot, index rows device to host
  and the saved pages (synchronous); on rank 0 the host rows on the save
  thread (host to host, rows the decode never writes); then each chunk's
  files on the writer thread, piece manifest last. A failed write is logged
  with the file and the OS error, leaves no manifest and writes this
  worker's failure record: once the chunk has left
  RAM, a request continuing its entry is refused with ``write_failed``;
  nothing retries.
- Restore: joins the slot's pending save and the chunks' jobs; rank 0 writes
  the host rows into the slot's arena (from RAM, or from the files checking
  size and sha256: a mismatch raises); a barrier
  on the stage's TP group; then every rank its index rows, the hot rows
  [0, P / r) from the host rows, its rings in place and its
  saved pages into the fresh block ids.
- Drop: frees the chunk's RAM; with deletion, deletes this worker's files, or,
  while the chunk's write is still pending, hands the deletion to the writer
  thread behind that write (no step waits for a
  write). A RAM -> DISK drop of a chunk still being written does not wait
  either: its RAM is released and the pending write
  stays with the writer thread, holding its own reference to the bytes,
  until it lands. ``write_waits`` (printed with the save line) stays 0.

Imported only with the store on. Plain tensor copies; the model state wires
it to the slot's tensors.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.models.deepseek_v41.kv_store import (
    copy_rows_in,
    copy_rows_out,
    fill_hot_from_host,
)
from vllm.models.deepseek_v41.slots import import_rings
from vllm.v1.core.sched.v41_store import (
    Chunk,
    ChunkId,
    ChunkSpan,
    DropOp,
    Geometry,
    HeadSpan,
    HostPiece,
    IndexPiece,
    PagePiece,
    PerCard,
    Piece,
    RestoreOp,
    RingPiece,
    SaveOp,
    Span,
    Tier,
    head_pages,
    piece_bytes,
    restored_blocks,
    source_ratio,
    store_flag,
)
from vllm.v1.core.sched.v41_store_files import (
    FailureRecords,
    StoreDirs,
    WriteFailure,
    delete_worker_files,
    piece_file_name,
    worker_pieces,
    write_piece_files,
)
from vllm.v1.worker import v41_worker_core

logger = init_logger(__name__)
_EMPTY_ROWS = store_flag("VLLM_V41_STORE_EMPTY_ROWS")


@dataclass(frozen=True)
class SlotState:
    """One slot's per-sequence tensors as this worker holds them (views)."""

    host: Mapping[int, torch.Tensor]  # source -> the slot's arena rows [rows, 288]
    hot: Mapping[int, torch.Tensor]  # source -> hot ring [hot_rows, 288]
    index: Mapping[int, torch.Tensor]  # source -> index keys [rows, 68]
    rings: Sequence[torch.Tensor]  # the slot's ring tensors, in ring_layers order
    ring_layers: Sequence[int]
    kv_caches: Mapping[str, torch.Tensor]  # page layer -> KV cache [blocks, block, 512]
    block_ids: Mapping[str, Sequence[int]]  # page layer -> the request's block ids


def spans_of(chunks: Sequence[Chunk], head: Chunk, forward_start: int) -> list[tuple[Chunk, Span]]:
    out: list[tuple[Chunk, Span]] = [(c, ChunkSpan(c.start, c.end)) for c in chunks]
    out.append((head, HeadSpan(head.start, head.end, forward_start)))
    return out


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


@dataclass(frozen=True)
class DraftCopy:
    """A drafter page piece of a save: its pages, copied once the drafter has written the
    saving forward's rows (``WorkerStore.copy_draft_pages``); the piece's RAM value and its
    file wait on ``future``."""

    piece: PagePiece
    cache: torch.Tensor
    index: torch.Tensor  # the saved blocks' ids in ``cache``
    future: Future


class PieceCheckError(RuntimeError):
    """A piece read at a restore does not match its manifest. The scheduler
    checked the same files just before: this is a fault, not a refusal."""


class WorkerStore:
    def __init__(
        self,
        geometry: Geometry,
        stage: int,
        rank: int,
        dirs: StoreDirs | None,
        barrier: Callable[[], None],
    ) -> None:
        self.geometry = geometry
        self.stage = stage
        self.rank = rank
        # The folder of the boot's record set. A server's
        # worker is built without one: the engine core's boot call hands it over.
        self._dirs = dirs
        self.barrier = barrier
        # chunk -> piece -> its bytes (a tensor, or the save thread's future)
        self.ram: dict[ChunkId, dict[Piece, torch.Tensor | Future]] = {}
        self.writes: dict[ChunkId, Future] = {}  # chunk -> its files' write job
        # Chunks dropped with deletion while their write was pending.
        # The writer thread owns their files: the deletion job queues behind the write on that
        # thread and deletes them once the write has landed (no step waits for it).
        self.retiring: dict[ChunkId, Future] = {}
        # Steps that waited for a pending write, and the wall time they waited. Printed with
        # every save line. No step waits
        # (a RAM -> DISK drop leaves a pending write to the writer thread), so both stay 0;
        # the line keeps them so that a test can check it.
        self.write_waits = 0
        self.write_wait_ms = 0.0
        self.slot_jobs: dict[int, list[Future]] = {}  # slot -> pending host copies
        # This run's write failure records (handed over by the
        # engine core's boot RPC, before any request).
        self.failures: FailureRecords | None = None
        # The last save's drafter pages, until the drafter has written (copy_draft_pages).
        self.draft_copies: list[DraftCopy] = []
        self._save_thread = ThreadPoolExecutor(
            1, thread_name_prefix="v41-store-save", initializer=v41_worker_core.anywhere
        )
        self._writer_thread = ThreadPoolExecutor(
            1, thread_name_prefix="v41-store-write", initializer=v41_worker_core.anywhere
        )
        # Timing line: steps started per slot (note_step, main thread), and the
        # host-row copy time of each save thread job.
        self.slot_steps: dict[int, int] = {}

    @property
    def dirs(self) -> StoreDirs:
        if self._dirs is None:
            raise RuntimeError(
                f"V4.1 store: worker s{self.stage}r{self.rank} has no record set yet (the "
                "engine core's boot call hands it over, before any request)"
            )
        return self._dirs

    def boot(self, failures: FailureRecords, dirs: StoreDirs | None = None) -> None:
        """The engine core's boot (worker_load_pinned): this run's failure
        records and, for a worker built without one, its record set's folder."""
        if self.failures is not None:
            raise RuntimeError("V4.1 store: the worker store was booted twice")
        if dirs is not None:
            if self._dirs is not None:
                raise RuntimeError(
                    f"V4.1 store: worker s{self.stage}r{self.rank} was given a record set twice"
                )
            self._dirs = dirs
        self.dirs  # raises without one
        self.failures = failures

    def note_step(self, slots) -> None:
        """A step starts that schedules requests in ``slots`` (StoreWorker.begin_step)."""
        for slot in slots:
            self.slot_steps[slot] = self.slot_steps.get(slot, 0) + 1
        self._reap()

    # -- save ---------------------------------------------------------------
    def save(self, op: SaveOp, slot: int, state: SlotState, ring_snapshot: torch.Tensor) -> None:
        """After the forward that ended the prompt at P in ``slot``. The pages of the
        stage's drafter layers are copied later, by ``copy_draft_pages``."""
        self._no_draft_pending("a save")
        layers = list(self.geometry.stages[self.stage].ring_layers)
        if list(state.ring_layers) != layers or ring_snapshot.shape[0] != len(layers):
            raise RuntimeError(
                f"V4.1 store: the slot's rings (layers {list(state.ring_layers)}, "
                f"snapshot {tuple(ring_snapshot.shape)}) are not the stage's {layers}"
            )
        began = time.perf_counter()
        steps = self.slot_steps.get(slot, 0)
        for chunk, span in spans_of(op.new, op.head, op.forward_start):
            if chunk.id in self.ram:
                raise RuntimeError(f"V4.1 store: chunk {chunk.id} saved twice")
            pieces: dict[Piece, torch.Tensor | Future] = {}
            copy_ms: list[float] = []
            for piece in worker_pieces(
                self.geometry, self.stage, self.rank, head=isinstance(span, HeadSpan)
            ):
                pieces[piece] = self._copy_out(piece, span, slot, state, ring_snapshot, layers,
                                               copy_ms)
            self.ram[chunk.id] = pieces
            self.writes[chunk.id] = self._writer_thread.submit(
                self._write, chunk, span, pieces, (slot, began, steps, copy_ms)
            )

    def _copy_out(self, piece, span, slot, state, ring_snapshot, layers, copy_ms):
        if isinstance(piece, HostPiece):
            ratio = source_ratio(self.geometry, piece.stage, piece.source)

            def timed(table, lo, hi):
                t0 = time.perf_counter()
                rows = copy_rows_out(table, lo, hi)
                copy_ms.append((time.perf_counter() - t0) * 1e3)
                return rows

            job = self._save_thread.submit(
                timed, state.host[piece.source], span.start // ratio, span.end // ratio
            )
            self.slot_jobs.setdefault(slot, []).append(job)
            return job
        if isinstance(piece, IndexPiece):
            ratio = source_ratio(self.geometry, piece.stage, piece.source)
            return copy_rows_out(state.index[piece.source], span.start // ratio, span.end // ratio)
        if isinstance(piece, RingPiece):
            return ring_snapshot[layers.index(piece.layer)].clone()
        pages = head_pages(self.geometry, span)
        ids = state.block_ids[piece.layer]
        if pages.stop > len(ids):
            raise RuntimeError(
                f"V4.1 store: {piece.layer} saves blocks {pages.start}-{pages.stop - 1}, "
                f"the request holds {len(ids)}"
            )
        cache = state.kv_caches[piece.layer]
        index = torch.tensor([ids[b] for b in pages], dtype=torch.long, device=cache.device)
        if piece.layer in self.geometry.stages[self.stage].draft_layers:
            # The drafter writes this forward's rows after it (the runner's sample_tokens).
            copy = DraftCopy(piece, cache, index, Future())
            self.draft_copies.append(copy)
            return copy.future
        return cache.index_select(0, index).to("cpu")

    def copy_draft_pages(self) -> int:
        """After the drafter wrote the saving forward's rows (StoreWorker.after_draft): the
        last save's drafter pages, which its RAM pieces and files then hold. Returns bytes."""
        if not self.draft_copies:
            raise RuntimeError("V4.1 store: no save waits for its drafter pages")
        data = [c.cache.index_select(0, c.index).to("cpu") for c in self.draft_copies]
        for copy, pages in zip(self.draft_copies, data):
            copy.future.set_result(pages)
        self.draft_copies = []
        return sum(d.numel() for d in data)

    def _no_draft_pending(self, what: str) -> None:
        if self.draft_copies:
            raise RuntimeError(
                f"V4.1 store: {what} while the drafter pages "
                f"{[c.piece.layer for c in self.draft_copies]} of a save are not copied"
            )

    def _write(self, chunk: Chunk, span: Span, pieces: Mapping[Piece, torch.Tensor | Future],
               timing: tuple) -> None:
        slot, began, steps, copy_ms = timing
        resolved = {p: _resolve(v) for p, v in pieces.items()}  # the host copies finish first
        t0 = time.perf_counter()
        data = {p: tensor_bytes(v) for p, v in resolved.items()}  # numpy tobytes: holds the GIL
        t1 = time.perf_counter()
        try:
            write_piece_files(self.dirs.of(chunk.folder), self.geometry, chunk, span,
                              self.stage, self.rank, data)
            t2 = time.perf_counter()
            logger.info(
                "VLLM_V41_STORE save timing: worker s%dr%d chunk %s slot %d host_copy_ms %.1f "
                "bytes_ms_gil %.1f write_hash_fsync_ms %.1f total_ms %.1f "
                "slot_steps_before_done %d",
                self.stage, self.rank, chunk.id, slot, sum(copy_ms), (t1 - t0) * 1e3,
                (t2 - t1) * 1e3, (t2 - began) * 1e3, self.slot_steps.get(slot, 0) - steps,
            )
        except OSError as e:
            # The scheduler learns of it from the failure record (a
            # record that cannot be written raises here, and the worker at its next step).
            if self.failures is None:
                raise RuntimeError(
                    f"V4.1 store: worker s{self.stage}r{self.rank}'s write of chunk {chunk.id} "
                    "failed before the boot handed over the failure records") from e
            record = self.failures.record(WriteFailure(chunk.id, self.stage, self.rank,
                                                       type(e).__name__, e.errno))
            logger.error(
                "VLLM_V41_STORE: worker s%dr%d could not write chunk %s (%s: %s); no "
                "piece manifest; failure record %s: a request continuing its entry is "
                "refused as write_failed",
                self.stage, self.rank, chunk.id, e.filename, e.strerror, record,
            )

    def load_pinned(self, loads) -> tuple[int, int]:
        """At boot: this worker's pieces of the planned pinned chunks into
        RAM, each checked against its manifest (a mismatch raises: the engine
        core checked the same files just before). Returns (chunks, bytes)."""
        count = nbytes = 0
        for load in loads:
            if load.chunk.id in self.ram:
                raise RuntimeError(f"V4.1 store: pinned chunk {load.chunk.id} loaded twice")
            head = isinstance(load.span, HeadSpan)
            pieces = {}
            for piece in worker_pieces(self.geometry, self.stage, self.rank, head=head):
                data = read_piece(self.dirs.of(load.chunk.folder), self.geometry, load.chunk,
                                  load.span, piece)
                pieces[piece] = data
                nbytes += data.numel()
            self.ram[load.chunk.id] = pieces
            count += 1
        return count, nbytes

    def join_slot(self, slot: int) -> None:
        """Before any request starts in ``slot``: the slot's pending host-row
        copies finish before anything rewrites the rows they read."""
        for job in self.slot_jobs.pop(slot, []):
            job.result()

    # -- restore ------------------------------------------------------------
    def restore(self, op: RestoreOp, slot: int, state: SlotState) -> None:
        """In add_request of a store hit, the slot bound; before restore_prefix."""
        self._no_draft_pending("a restore")
        self.join_slot(slot)
        spans = spans_of(op.chunks, op.head, op.forward_start)
        if self.rank == 0:
            for chunk, span in spans:
                for source, ratio in self.geometry.stages[self.stage].sources:
                    rows = self._piece(chunk, span, HostPiece(self.stage, source))
                    copy_rows_in(state.host[source], span.start // ratio,
                                 rows.view(-1, state.host[source].shape[1]))
        self.barrier()  # no rank reads the shared arena before rank 0 wrote it
        owner = 0 if self.geometry.per_card is PerCard.PER_STAGE else self.rank
        for chunk, span in spans:
            for source, ratio in self.geometry.stages[self.stage].sources:
                rows = self._piece(chunk, span, IndexPiece(self.stage, owner, source))
                copy_rows_in(state.index[source], span.start // ratio,
                             rows.view(-1, state.index[source].shape[1]))
        for source, ratio in self.geometry.stages[self.stage].sources:
            fill_hot_from_host(state.hot[source], state.host[source], op.prompt_end // ratio)
        head, head_span = spans[-1]
        layers = list(self.geometry.stages[self.stage].ring_layers)
        if list(state.ring_layers) != layers:
            raise RuntimeError(f"V4.1 store: slot rings {list(state.ring_layers)} vs {layers}")
        saved = [
            self._piece(head, head_span, RingPiece(self.stage, owner, layer)).view(
                state.rings[i].dtype
            ).view(state.rings[i].shape)
            for i, layer in enumerate(layers)
        ]
        import_rings(list(state.rings), saved)
        pages = head_pages(self.geometry, head_span)
        blocks = restored_blocks(op.at, self.geometry.block_size, self.geometry.window)
        if blocks.start < pages.start or blocks.stop > pages.stop:
            raise RuntimeError(
                f"V4.1 store: a start at {op.at} needs blocks {blocks.start}-"
                f"{blocks.stop - 1}, the entry saved {pages.start}-{pages.stop - 1}"
            )
        for name in self.geometry.stages[self.stage].page_layers:
            cache = state.kv_caches[name]
            data = self._piece(head, head_span, PagePiece(self.stage, owner, name))
            data = data.view(cache.dtype).view(len(pages), *cache.shape[1:])
            ids = state.block_ids[name]
            for b in blocks:
                cache[ids[b]].copy_(data[b - pages.start])

    def _piece(self, chunk: Chunk, span: Span, piece: Piece) -> torch.Tensor:
        """A piece's bytes as a uint8 tensor: from RAM (tier RAM) or from its
        file, checked against its manifest (tier DISK)."""
        if chunk.tier is Tier.RAM:
            held = self.ram.get(chunk.id)
            if held is None or piece not in held:
                if piece.rank != self.rank:
                    raise NotImplementedError(
                        "VLLM_V41_STORE: per-card pieces once per stage need "
                        "rank 0's RAM copy on every rank, which is not built: "
                        "a RAM restore reads only this rank's pieces"
                    )
                raise RuntimeError(
                    f"V4.1 store: chunk {chunk.id} is RAM tier but worker "
                    f"s{self.stage}r{self.rank} holds no {piece_file_name(piece)}"
                )
            return _resolve(held[piece]).view(torch.uint8).reshape(-1)
        return read_piece(self.dirs.of(chunk.folder), self.geometry, chunk, span, piece)

    # -- drop ---------------------------------------------------------------
    def drop(self, op: DropOp) -> None:
        """At the start of a step.

        With ``delete_files`` (no entry lists the chunk, no restore holds it) the
        step never waits for the writer: a chunk whose write is still pending goes
        to the writer thread, which owns its files until the write lands and then
        deletes them (the job queues behind the write on the same thread). Its RAM
        is released here; the pending write keeps its own reference to the bytes
        until it ends. Nothing reads the chunk meanwhile: the scheduler lists it
        nowhere, and a reader of the directory sees an unlisted chunk (no piece
        manifest until the write's last file; a boot scan deletes it as unlisted).

        Without ``delete_files`` (RAM -> DISK) the step never
        waits either: the chunk's RAM pieces are released here, and a pending write
        keeps its own reference to the bytes until it lands (worker RAM can stay
        above the budget meanwhile; that is accepted). The write stays in
        ``writes`` until it lands; an error in it other than the OSError it logs and
        records is raised at the worker's next step (``_reap``). The scheduler reads the
        chunk's files only once every worker's piece manifest is on disk; until
        then a request continuing its entry reads cold (store_writing)."""
        self._no_draft_pending("a drop")
        self._reap()
        for chunk in op.chunks:
            write = self.writes.get(chunk)
            pending = write is not None and not write.done()
            if pending and not op.delete_files:
                self.ram.pop(chunk, None)
                continue  # the writer thread owns it until it lands; it keeps its place in ``writes`` (_reap)
            self.writes.pop(chunk, None)
            if op.delete_files:
                self.ram.pop(chunk, None)
                if pending:
                    self.retiring[chunk] = self._writer_thread.submit(self._retire, chunk, write)
                    continue
                if write is not None:
                    write.result()  # done: its error (if any) is raised here
                self._delete_files(chunk)
                continue
            if write is not None:
                write.result()  # done: its error (if any) is raised here
            self.ram.pop(chunk, None)

    def _retire(self, chunk: ChunkId, write: Future) -> None:
        """Writer thread, queued behind ``write``: delete the dropped chunk's files."""
        write.result()  # landed (one writer thread, in order); its error is raised here
        self._delete_files(chunk)

    def _delete_files(self, chunk: ChunkId) -> None:
        from vllm.v1.core.sched.v41_store import Pool

        for pool in Pool:  # chunk ids are unique across both folders
            delete_worker_files(self.dirs.of(pool), self.geometry, chunk, self.stage, self.rank)
        # And this worker's failure record of the chunk, if any.
        if self.failures is None:
            raise RuntimeError("V4.1 store: a deleting drop before the boot handed over the "
                               "failure records")
        self.failures.delete(chunk, self.stage, self.rank)

    def _reap(self) -> None:
        """Main thread: writes and retire jobs that finished leave the books; an
        error in one is raised here (a write logs its OSError and writes the
        failure record; an error writing the record is raised here).

        Both books are in the order in which their jobs were handed to the one
        writer thread, which ends them in that order: behind the first that has
        not finished none has. So a step's cost does not grow with the jobs that
        wait (3,200 of them made every round about 6 ms longer)."""
        for jobs in (self.writes, self.retiring):
            while jobs:
                chunk, job = next(iter(jobs.items()))
                if not job.done():
                    break
                del jobs[chunk]
                job.result()

    def shutdown(self) -> None:
        """Join the save and writer threads (clean stop). A save whose drafter pages were
        never copied ends its write with an error, raised here."""
        for copy in self.draft_copies:
            copy.future.set_exception(RuntimeError(
                f"V4.1 store: shut down before the drafter pages {copy.piece.layer} of a "
                "save were copied"))
        self.draft_copies = []
        for write in list(self.writes.values()):
            write.result()
        for job in list(self.retiring.values()):
            job.result()
        self.retiring.clear()
        self._save_thread.shutdown(wait=True)
        self._writer_thread.shutdown(wait=True)


def _resolve(value: torch.Tensor | Future) -> torch.Tensor:
    return value.result() if isinstance(value, Future) else value


def read_piece(layout, geometry: Geometry, chunk: Chunk, span: Span,
               piece: Piece) -> torch.Tensor:
    """One piece from its file: the writer's manifest lists it, the file has
    the listed size, which is the formula's, and the listed sha256. Any
    mismatch raises PieceCheckError naming the file and the reason."""
    path = layout.piece_path(chunk.id, piece)
    manifest = layout.piece_manifest(chunk.id, piece.stage, piece.rank)
    try:
        listed = {p["file"]: p for p in json.loads(manifest.read_bytes())["pieces"]}
    except (OSError, ValueError, KeyError) as e:
        raise PieceCheckError(f"{manifest}: manifest ({e})") from e
    if path.name not in listed:
        raise PieceCheckError(f"{path}: piece_missing")
    data = path.read_bytes()
    want = piece_bytes(geometry, piece, span)
    if len(data) != listed[path.name]["bytes"] or len(data) != want:
        raise PieceCheckError(f"{path}: piece_size ({len(data)} B, formula {want} B)")
    if hashlib.sha256(data).hexdigest() != listed[path.name]["sha256"]:
        raise PieceCheckError(f"{path}: piece_sha256")
    # At a chunk boundary (or one extra token at half rate) the head
    # has no complete rows for this source. frombuffer rejects empty input.
    # The manifest, file, computed size and digest must still agree above.
    if _EMPTY_ROWS and want == 0:
        return torch.empty(0, dtype=torch.uint8, device="cpu")
    return torch.frombuffer(bytearray(data), dtype=torch.uint8)
