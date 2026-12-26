# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_STORE / VLLM_V41_STORE_DUMP: one worker process's wiring.

``StoreWorker`` sits between the MRV2 runner and ``store_io.WorkerStore``:

- ``begin_step`` (the MULTI_SEQ adapter, before any request is added):
  mirrors each request's block ids of the paged window caches' groups from
  the scheduler output (``RequestBlocks``; the runner's device block table
  is never read back), runs the step's DropOps, keeps its SaveOp or
  SkipSaveOp for the forward, and refuses a step that would zero a page a
  restore writes (``new_block_ids_to_zero`` is applied after add_requests).
- ``start`` (model state add_request): a RestoreOp starts the slot's ring
  track at H (``RingTrack.start_store``), checks H against this worker's
  grain, and restores the slot; ``started`` writes the dump's start event
  after restore_prefix.
- ``after_forward`` (model state ``_ring_forward``): a Save or SkipSave in
  exactly the steps whose forward ends a prompt on this worker, else
  RuntimeError; the dump's save event. With VLLM_V41_STORE_MARKS a MarkSaveOp
  comes with a forward that does not end the prompt (``_save_mark``).
- ``after_draft`` (the runner's sample_tokens, after speculator.propose): on
  the stage with the drafter's page layers, the drafter writes their rows of
  the forward only then, so a save's drafter pages are copied, and the dump's
  save event written, here; the next ``begin_step`` refuses a step that
  follows a prompt end whose after_draft never came.

It also runs with the store off and the dump on (to check rank identity with the
snapshot hit only). Created only when either switch is on.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import torch

from vllm.logger import init_logger
from vllm.models.deepseek_v41.store_io import SlotState, WorkerStore
from vllm.v1.core.sched.v41_multi_seq import (
    STORE_DUMP_KNOB,
    STORE_KNOB,
    WARMUP_REQUEST_PREFIX,
    RingTrack,
)
from vllm.v1.core.sched.v41_store import (
    DropOp,
    Geometry,
    HeadSpan,
    MarkRestoreOp,
    MarkSaveOp,
    RestoreOp,
    SaveOp,
    SkipSaveOp,
    head_pages,
    restored_blocks,
)

logger = init_logger(__name__)

PAGE_ROW_BYTES = 512 * 2  # cache.py V41LatentCache: one FP16 512-wide row


@dataclass(frozen=True)
class AwaitDraft:
    """A forward ended the prompt on a stage with drafter page layers: what waits for the
    drafter's writes of that forward (``StoreWorker.after_draft``)."""

    req_id: str
    slot: int
    prompt_end: int
    forward_start: int
    saved: bool  # the store saved: its drafter pages are copied then
    dump: bool  # the dump's save event is written then


class RequestBlocks:
    """Each running request's block ids, per mirrored KV cache group, as
    the runner's block table holds them (append-only rows, overwritten for
    a new or resumed request)."""

    def __init__(self, groups: Sequence[int]) -> None:
        self.groups = tuple(sorted(set(groups)))
        self.ids: dict[str, dict[int, list[int]]] = {}

    def step(self, output) -> None:
        gone = set(output.finished_req_ids) | set(output.preempted_req_ids or ())
        for req_id in gone:
            self.ids.pop(req_id, None)
        for new in output.scheduled_new_reqs:
            self.ids[new.req_id] = {g: list(new.block_ids[g]) for g in self.groups}
        cached = output.scheduled_cached_reqs
        for req_id, new_ids in zip(cached.req_ids, cached.new_block_ids):
            if new_ids is None:
                continue
            if req_id in cached.resumed_req_ids or req_id not in self.ids:
                self.ids[req_id] = {g: list(new_ids[g]) for g in self.groups}
            else:
                for g in self.groups:
                    self.ids[req_id][g].extend(new_ids[g])

    def of(self, req_id: str, group: int) -> list[int]:
        return self.ids[req_id][group]


class SlotsView(Protocol):
    """The slot tensors one worker holds (``ModelSlotsView`` on a GPU)."""

    def slot_state(self, slot: int, block_ids: Mapping[str, Sequence[int]]) -> SlotState: ...

    def ring_snapshot(self, slot: int) -> torch.Tensor: ...

    def rings_on_host(self, slot: int) -> torch.Tensor: ...

    def diagnostics(self, slot: int) -> Mapping[str, torch.Tensor]: ...


def page_view(cache: torch.Tensor, block_size: int, name: str) -> torch.Tensor:
    """A paged window cache as [num_blocks, block_size * 1024] bytes; refuses
    a layout whose block is not ``block_size`` FP16 rows of 512."""
    if not cache.is_contiguous() or cache.dim() < 2:
        raise RuntimeError(f"{STORE_KNOB}: {name} KV cache {tuple(cache.shape)} not paged")
    page = cache[0].numel() * cache.element_size()
    if page != block_size * PAGE_ROW_BYTES:
        raise RuntimeError(
            f"{STORE_KNOB}: {name} KV cache {tuple(cache.shape)} {cache.dtype}: a block "
            f"holds {page} B, expected {block_size} x {PAGE_ROW_BYTES}"
        )
    return cache.view(torch.uint8).view(cache.shape[0], page)


@dataclass
class StoreWorker:
    geometry: Geometry
    stage: int
    rank: int
    grain: int
    page_groups: Mapping[str, int]  # this stage's saved page layers -> KV cache group
    pages: Mapping[str, torch.Tensor]  # page layer -> [num_blocks, page bytes]
    slots: SlotsView
    store: WorkerStore | None
    dump: object | None  # store_dump.DumpWriter
    blocks: RequestBlocks = field(init=False)
    pending: SaveOp | SkipSaveOp | None = field(default=None, init=False)
    restores: dict[str, RestoreOp] = field(default_factory=dict, init=False)
    # This step came from the engine's warmup (warmup.py), not the scheduler:
    # no store ops, and its prompt ends save nothing.
    warmup: bool = field(default=False, init=False)
    awaiting: AwaitDraft | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.store is None and self.dump is None:
            raise ValueError("StoreWorker without the store or the dump")
        names = set(self.geometry.stages[self.stage].page_layers)
        if set(self.page_groups) != names or set(self.pages) != names:
            raise ValueError(
                f"{STORE_KNOB}: page layers {sorted(names)}, groups "
                f"{sorted(self.page_groups)}, caches {sorted(self.pages)}"
            )
        self.blocks = RequestBlocks(tuple(self.page_groups.values()))

    def _block_ids(self, req_id: str) -> dict[str, list[int]]:
        return {name: self.blocks.of(req_id, g) for name, g in self.page_groups.items()}

    # -- step start (adapter) ------------------------------------------------
    def begin_step(self, output) -> None:
        if self.awaiting is not None:
            wait = self.awaiting
            raise RuntimeError(
                f"{STORE_KNOB}: worker s{self.stage}r{self.rank}: the prompt end at "
                f"{wait.prompt_end} in slot {wait.slot} waits for the drafter's writes, and "
                "no after_draft came after its forward"
            )
        if self.pending is not None:
            raise RuntimeError(
                f"{STORE_KNOB}: worker s{self.stage}r{self.rank}: the previous step's "
                f"{type(self.pending).__name__} at {self.pending.prompt_end} found no "
                "forward that ended a prompt"
            )
        self.blocks.step(output)
        self.restores = {}
        self.warmup = self.store is not None and output.v41_store_ops is None
        if self.warmup:
            # With the store on every scheduler step carries a (possibly empty)
            # tuple of ops; only the engine's warmup steps carry none.
            cached = output.scheduled_cached_reqs
            ids = {
                *(n.req_id for n in output.scheduled_new_reqs), *cached.req_ids,
                *output.num_scheduled_tokens, *output.finished_req_ids,
            }
            foreign = sorted(i for i in ids if not i.startswith(WARMUP_REQUEST_PREFIX))
            if foreign:
                raise RuntimeError(
                    f"{STORE_KNOB}: a step without the store's ops for requests {foreign}"
                )
            return
        if self.store is not None:
            # Timing line: the slots this step schedules (decode steps of a slot whose save is
            # still being written are counted there).
            self.store.note_step(set((getattr(output, "v41_slots", None) or {}).values()))
        ops = output.v41_store_ops or ()
        if ops and self.store is None:
            raise RuntimeError(f"{STORE_KNOB}: store ops reached a worker with the store off")
        zero = set(output.new_block_ids_to_zero or ())
        for new in output.scheduled_new_reqs:
            op = new.v41_store_restore
            if op is None:
                continue
            if self.store is None:
                raise RuntimeError(f"{STORE_KNOB}: a RestoreOp with the store off")
            blocks = restored_blocks(op.at, self.geometry.block_size, self.geometry.window)
            ids = self._block_ids(new.req_id)
            hit = sorted({ids[name][b] for name in ids for b in blocks} & zero)
            if hit:
                raise RuntimeError(
                    f"{STORE_KNOB}: blocks {hit} that the restore of {new.req_id} writes "
                    "are zeroed after it in this step (new_block_ids_to_zero)"
                )
            self.restores[new.req_id] = op
        for op in ops:
            if isinstance(op, DropOp):
                self.store.drop(op)
            elif self.pending is not None:
                raise RuntimeError(f"{STORE_KNOB}: two saves in one step ({self.pending}, {op})")
            else:
                self.pending = op

    # -- request start (model state add_request) -------------------------------
    def start(self, slot: int, track: RingTrack, req_id: str) -> bool:
        """Every request start in ``slot``: the slot's pending save copies
        finish first (the new request may rewrite their rows). True when the
        request is a store hit and was restored here."""
        if self.store is not None:
            self.store.join_slot(slot)
        op = self.restores.get(req_id)
        if op is None:
            return False
        if isinstance(op, MarkRestoreOp):
            track.start_mark(op.at, op.ring_lo)
        elif op.at % self.grain:
            raise RuntimeError(f"{STORE_KNOB}: store start {op.at}, this worker's grain {self.grain}")
        else:
            track.start_store(op.at, op.ring_lo, op.prompt_end)
        assert self.store is not None
        began = time.perf_counter()
        self.store.restore(op, slot, self.slots.slot_state(slot, self._block_ids(req_id)))
        logger.info(
            "%s restore: worker s%dr%d request %s slot %d at %d prompt_end %d tiers %s ms %.3f",
            STORE_KNOB, self.stage, self.rank, req_id, slot, op.at, op.prompt_end,
            "".join("R" if c.tier.value == "ram" else "D" for c in (*op.chunks, op.head)),
            (time.perf_counter() - began) * 1e3,
        )
        return True

    def started(self, slot: int, track: RingTrack, req_id: str, at: int) -> None:
        """After restore_prefix of a request that starts at ``at`` > 0."""
        if self.dump is None:
            return
        op = self.restores.get(req_id)
        prompt_end = op.prompt_end if op is not None else max(at, track.snap_end)
        blocks = restored_blocks(at, self.geometry.block_size, self.geometry.window)
        self._dump("start", req_id, slot, at, prompt_end, blocks, self._block_ids(req_id))

    # -- after a forward (model state _ring_forward) ------------------------------
    def after_forward(
        self, slot: int, req_id: str, ended: bool, prompt_end: int, forward_start: int
    ) -> None:
        op, self.pending = self.pending, None
        saved = False
        if isinstance(op, MarkSaveOp):
            self._save_mark(op, slot, req_id, ended, forward_start)
            return
        if self.store is not None and not self.warmup:
            if ended != (op is not None):
                raise RuntimeError(
                    f"{STORE_KNOB}: worker s{self.stage}r{self.rank}: forward from "
                    f"{forward_start} {'ended' if ended else 'did not end'} the prompt at "
                    f"{prompt_end}, the step carried {type(op).__name__ if op else 'no save'}"
                )
            if op is not None:
                if (op.slot, op.prompt_end) != (slot, prompt_end) or (
                    isinstance(op, SaveOp) and op.forward_start != forward_start
                ):
                    raise RuntimeError(
                        f"{STORE_KNOB}: {type(op).__name__} slot {op.slot} at {op.prompt_end}; "
                        f"this worker: slot {slot}, prompt end {prompt_end}, forward from "
                        f"{forward_start}"
                    )
                if isinstance(op, SaveOp):
                    ids = self._block_ids(req_id)
                    began = time.perf_counter()
                    self.store.save(op, slot, self.slots.slot_state(slot, ids),
                                    self.slots.ring_snapshot(slot))
                    logger.info(
                        "%s save: worker s%dr%d request %s slot %d prompt_end %d new_chunks %d "
                        "inherited %d write_waits %d write_wait_ms %.1f sync_ms %.3f",
                        STORE_KNOB, self.stage, self.rank, req_id, slot, op.prompt_end,
                        len(op.new), len(op.inherited), self.store.write_waits,
                        self.store.write_wait_ms, (time.perf_counter() - began) * 1e3,
                    )
                    saved = True
        if not ended:
            return
        if self.geometry.stages[self.stage].draft_layers:
            if saved or self.dump is not None:
                self.awaiting = AwaitDraft(req_id, slot, prompt_end, forward_start, saved,
                                           self.dump is not None)
        elif self.dump is not None:
            self._dump_save(req_id, slot, prompt_end, forward_start)

    def _save_mark(
        self, op: MarkSaveOp, slot: int, req_id: str, ended: bool, forward_start: int
    ) -> None:
        """VLLM_V41_STORE_MARKS: a chunk of a cold read ended at the edge
        ``op.prompt_end``; the slot is saved as it stands, its live rings too."""
        if self.store is None or ended or (op.slot, op.forward_start) != (slot, forward_start):
            raise RuntimeError(
                f"{STORE_KNOB}: a mark of slot {op.slot} at {op.prompt_end}, forward from "
                f"{op.forward_start}; this worker: slot {slot}, forward from {forward_start}, "
                f"prompt {'ended' if ended else 'goes on'}"
            )
        ids = self._block_ids(req_id)
        began = time.perf_counter()
        self.store.save(op, slot, self.slots.slot_state(slot, ids), self.slots.rings_on_host(slot))
        logger.info(
            "%s mark: worker s%dr%d request %s slot %d at %d new_chunks %d inherited %d "
            "sync_ms %.3f", STORE_KNOB, self.stage, self.rank, req_id, slot, op.prompt_end,
            len(op.new), len(op.inherited), (time.perf_counter() - began) * 1e3,
        )
        if self.geometry.stages[self.stage].draft_layers:
            self.awaiting = AwaitDraft(req_id, slot, op.prompt_end, forward_start, True, False)

    # -- after the drafter (the runner's sample_tokens) -----------------------------
    def after_draft(self) -> None:
        """Every step on the stage with the drafter, after speculator.propose wrote the
        drafter's rows of this step's forward: a save's drafter pages, the dump's save event."""
        wait, self.awaiting = self.awaiting, None
        if wait is None:
            return
        if wait.saved:
            assert self.store is not None
            began = time.perf_counter()
            nbytes = self.store.copy_draft_pages()
            logger.info(
                "%s draft pages: worker s%dr%d request %s slot %d prompt_end %d bytes %d "
                "copy_ms %.3f",
                STORE_KNOB, self.stage, self.rank, wait.req_id, wait.slot, wait.prompt_end,
                nbytes, (time.perf_counter() - began) * 1e3,
            )
        if wait.dump:
            self._dump_save(wait.req_id, wait.slot, wait.prompt_end, wait.forward_start)

    def _dump_save(self, req_id, slot, prompt_end, forward_start) -> None:
        span = HeadSpan(0, prompt_end, forward_start)
        self._dump("save", req_id, slot, prompt_end, prompt_end,
                   head_pages(self.geometry, span), self._block_ids(req_id))

    def _dump(self, kind, req_id, slot, at, prompt_end, blocks: range, ids) -> None:
        from vllm.models.deepseek_v41.store_dump import DumpKind, slot_pieces

        began = time.perf_counter()  # the whole hook: gather, copy, hash, append, fsync
        state = self.slots.slot_state(slot, ids)
        pieces = slot_pieces(
            self.geometry.stages[self.stage].sources, state, prompt_end,
            {name: [(b, ids[name][b]) for b in blocks] for name in ids}, self.pages,
        )
        pieces.update(self.slots.diagnostics(slot))
        self.dump.event(DumpKind(kind), req_id, slot, at, prompt_end, pieces)
        logger.info(
            "%s dump: worker s%dr%d request %s slot %d event %s at %d prompt_end %d dump_ms %.3f",
            STORE_KNOB, self.stage, self.rank, req_id, slot, kind, at, prompt_end,
            (time.perf_counter() - began) * 1e3,
        )

    def shutdown(self) -> None:
        if self.store is not None:
            self.store.shutdown()


# --- the GPU side (thin; exercised only on a booted engine) ---------------------
class ModelSlotsView:
    """``SlotsView`` over the model's V41Slots and packed store (GPU only)."""

    def __init__(self, inner) -> None:
        self.slots = inner.v41_slots
        self.store = inner.layers[inner.start_layer].attn.shared.store
        if self.slots is None or self.store is None:
            raise RuntimeError(
                f"{STORE_KNOB} / {STORE_DUMP_KNOB} need VLLM_V41_MULTI_SEQ slots and packed KV"
            )
        self.inner = inner

    def slot_state(self, slot: int, block_ids: Mapping[str, Sequence[int]]) -> SlotState:
        from vllm.models.deepseek_v41.kv_pack import C_ROW

        fields = self.slots.store_fields(slot)
        host_cpu = fields["host_cpu"]
        store = self.store
        host = {
            s: host_cpu[store.offsets[s] : store.offsets[s] + store.rows[s] * C_ROW].view(
                store.rows[s], C_ROW
            )
            for s in store.sources
        }
        return SlotState(
            host=host,
            hot=fields["hot"],
            index=fields["index"],
            rings=self.slots.rings(slot),
            ring_layers=self.slots.ring_layers(),
            kv_caches=self._pages,
            block_ids=block_ids,
        )

    def ring_snapshot(self, slot: int) -> torch.Tensor:
        return self.slots.ring_snapshot(slot)

    def rings_on_host(self, slot: int) -> torch.Tensor:
        return self.slots.rings_on_host(slot)

    def diagnostics(self, slot: int) -> Mapping[str, torch.Tensor]:
        return {f"diag.{k}": v for k, v in self.slots.diag_values(slot).items()}

    _pages: Mapping[str, torch.Tensor] = {}


def make_store_worker(runner, inner) -> StoreWorker | None:
    """The MULTI_SEQ adapter's first step: a StoreWorker when the store or the
    dump is on, else None (nothing of the store imported). GPU only."""
    from vllm.distributed import get_pp_group, get_tensor_model_parallel_rank, get_tp_group
    from vllm.v1.core.sched.v41_multi_seq import store_config, store_dump_dir
    from vllm.v1.core.sched.v41_store_files import geometry_from_config, open_dump_dir

    config = store_config()
    dump_dir = store_dump_dir()
    if config is None and dump_dir is None:
        return None
    kv_config = runner.kv_cache_config
    geometry = geometry_from_config(runner.vllm_config, kv_config)
    stage = get_pp_group().rank_in_group
    rank = get_tensor_model_parallel_rank()
    context = runner.vllm_config.compilation_config.static_forward_context
    names = geometry.stages[stage].page_layers
    groups = {}
    for name in names:
        found = [g for g, group in enumerate(kv_config.kv_cache_groups) if name in group.layer_names]
        if len(found) != 1 or name not in context:
            raise RuntimeError(f"{STORE_KNOB}: page layer {name} not in this worker's KV cache config")
        groups[name] = found[0]
    pages = {n: page_view(context[n].kv_cache, geometry.block_size, n) for n in names}
    view = ModelSlotsView(inner)
    view._pages = pages
    store = None
    if config is not None:
        tp = get_tp_group()
        # No folder yet: the engine core's boot call hands the record set over
        # (v41_store_files.worker_load_pinned).
        store = WorkerStore(geometry, stage, rank, None, barrier=tp.barrier)
    dump = open_dump_dir(dump_dir, f"s{stage}r{rank}")
    grain = math.lcm(*(g.kv_cache_spec.block_size for g in kv_config.kv_cache_groups))
    worker = StoreWorker(geometry, stage, rank, grain, groups, pages, view, store, dump)
    _ACTIVE.append(worker)
    logger.info(
        "%s worker s%dr%d: store %s, dump %s, page layers %s (groups %s), grain %d",
        STORE_KNOB, stage, rank, "on" if store else "off", "on" if dump else "off",
        list(names), list(groups.values()), grain,
    )
    return worker


_ACTIVE: list[StoreWorker] = []


def shutdown_all() -> None:
    """shutdown.py: join every store's save and writer threads."""
    while _ACTIVE:
        _ACTIVE.pop().shutdown()
