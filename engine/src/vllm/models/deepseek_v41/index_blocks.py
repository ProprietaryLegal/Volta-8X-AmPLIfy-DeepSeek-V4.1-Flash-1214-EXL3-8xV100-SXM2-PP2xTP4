# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_INDEX_BLOCKS: the limit DeepSeek-V4.1 was trained with on the index search of its later layers.

Every index layer chooses, for each token, the 512 places of the conversation its attention reads. In the model's own
program (``select_candidate_blocks``; ``candidate_*`` in its configuration) only layers 2 to 20 choose among all places.
Layer 20 also ranks the blocks of eight neighbouring places by their best score, and layers 24, 28, 32 and 36 choose
inside the best 2,048 blocks and the newest one: 16,384 places, however long the conversation. This engine searched all
places there, which is the same thing up to 16,384 places and another choice beyond.

The kernels are kernels/v41blocks/v41blocks.cu. A pool is a list of block numbers for each token; its places, counted along the
list, are "slots". A later layer's search scores slots and then runs the served launches on 16,384 columns in place of the
whole conversation: a prompt's through the boxes of VLLM_V41_INDEX_PUSH, a round's through the mailboxes of
VLLM_V41_INDEX_OWN6. A step in which no token sees more than 16,384 places takes the ordinary way in every layer.

A pool lives as long as the forward whose layer 20 made it, beside the other things of that forward which its layers share (model.py,
_SharedAttention.pools): the forward empties the place at its start and its end, and a prompt chunk that waits between two layers
(VLLM_V41_READ_SLICES) takes it along. The later layers ask with the step's positions, so that of another step is an error. They may ask
more than once: what thinks twice (VLLM_V41_TWICE) runs layers 24 to 39 again, each time inside the one choice of layer 20, as its
makers' program does.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.model_executor.kernels.v41_index_push import IndexPush
    from vllm.models.deepseek_v41.contract import StagePlan

logger = init_logger(__name__)
KNOB: Final = "VLLM_V41_INDEX_BLOCKS"
SIZE: Final = 8  # places a block
BLOCKS: Final = 2048  # blocks a pool
SLOTS: Final = SIZE * BLOCKS
TOP: Final = 512
MOST: Final = 65536  # blocks a conversation: their numbers are 16 bits
ROUND: Final = 6
FEW: Final = 8  # a step of at most so many rows runs as a graph
PUSHED: Final = 1024  # rows at once
WORDS: Final = BLOCKS // 2  # int32 words of a list
SPARE: Final = WORDS + 1  # columns behind the 512 picks: the list, the slots
_LIBRARY: Final = Path(__file__).parents[2] / "model_executor" / "kernels" / "v41blocks.so"
_P, _I, _L = ct.c_void_p, ct.c_int, ct.c_int64


class _Table(ct.Structure):
    _fields_ = [("list", _P), ("slots", _P), ("list_stride", _I), ("slots_stride", _I)]


class _Seen(ct.Structure):
    _fields_ = [("newest", _P), ("valid", _P), ("places", _I)]


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    table, seen, four = ct.POINTER(_Table), ct.POINTER(_Seen), ct.POINTER(_P)
    lib.v41blocks_mailbox_bytes.argtypes, lib.v41blocks_mailbox_bytes.restype = [_I], _L
    lib.v41blocks_pick.argtypes = [_P, _L, seen, table, _I, _P]
    lib.v41blocks_pick6.argtypes = [four, _P, _I, _I, seen, table, _P, _P]
    lib.v41blocks_score6.argtypes = [four, _I, _I, four, table, _P]
    lib.v41blocks_push.argtypes = [four, _I, ct.c_uint32, _P, _P, _P, table, _I, _I, _P]
    lib.v41blocks_place.argtypes = [_P, table, _I, _P]
    lib.v41blocks_mask.argtypes = [_P, _L, seen, table, _I, _P]
    return lib


@dataclass(frozen=True)
class Pools:
    """The pools of a prompt chunk's rows, and at least 32 rows more that see nothing."""

    lists: Tensor  # [rows, 1,024] int32: 2,048 block numbers of 16 bits, ascending
    slots: Tensor  # [rows + PAD] int32: places in the row's pool

    PAD = 32

    def table(self, row: int) -> _Table:
        return _Table(self.lists.data_ptr() + row * 4 * WORDS, self.slots.data_ptr() + row * 4, BLOCKS, 1)

    def behind(self, lead: int) -> Pools:
        return Pools(self.lists[lead:], self.slots[lead:])


@dataclass(frozen=True)
class Everything:
    """No row of the chunk sees more than one pool holds."""

    def behind(self, lead: int) -> Everything:
        return self


@dataclass(frozen=True)
class Kept:
    """Up to eight rows: their pools lie in the tables that every graph knows."""


@dataclass(frozen=True)
class Step:
    """What layer 20 left for the later layers of the same step."""

    positions: int
    rows: int
    made: Pools | Everything | Kept


class Forward(Protocol):
    """model.py's _SharedAttention."""

    store: Any
    pools: Step | None


def _stream() -> Any:
    return torch.cuda.current_stream().cuda_stream


def _need(t: Tensor, shape: tuple[int, ...], dtype: torch.dtype, on: torch.device, align: int) -> int:
    if t.shape != shape or t.dtype != dtype or t.device != on or not t.is_contiguous() or t.data_ptr() % align:
        raise ValueError(f"{KNOB} needs contiguous {shape} {dtype} on {on}, got {tuple(t.shape)} {t.dtype} on {t.device}")
    return t.data_ptr()


class IndexBlocks:
    """One card's side. ``boxes``: the four cards' room for a round's block sizes; ``mailboxes``, ``width``: VLLM_V41_INDEX_OWN6's."""

    def __init__(
        self, lib: ct.CDLL, rank: int, boxes: Sequence[int], mailboxes: Sequence[int], width: int, push: IndexPush,
        gather: Callable[[Tensor, Tensor], Any], on: torch.device, forward: Forward, stream: Callable[[], Any] = _stream,
    ) -> None:  # fmt: skip
        self.lib, self.rank, self.push, self.gather, self.on, self.stream = lib, rank, push, gather, on, stream
        self.boxes, self.mailboxes, self.width = (_P * 4)(*boxes), (_P * 4)(*mailboxes), width
        self.lists = torch.zeros(FEW, WORDS, dtype=torch.int32, device=on)
        self.slots = torch.zeros(FEW, dtype=torch.int32, device=on)
        self.newest = torch.zeros(ROUND, dtype=torch.int64, device=on)  # slots - 1
        self.all = torch.ones(PUSHED // 4, dtype=torch.bool, device=on)
        self.forward = forward

    @staticmethod
    def box_bytes() -> int:
        return ROUND * MOST * 2

    def _run(self, name: str, *arguments: Any) -> None:
        if code := getattr(self.lib, f"v41blocks_{name}")(*arguments, self.stream()):
            raise RuntimeError(f"{KNOB}: {name} failed with CUDA {code}")

    def _kept(self) -> _Table:
        return _Table(self.lists.data_ptr(), self.slots.data_ptr(), BLOCKS, 1)

    def _seen(self, positions: Tensor, valid: Tensor, places: int) -> tuple[_Seen, tuple[Tensor, ...]]:
        """And the tensors that have to live until the launch."""
        newest = positions.long().contiguous()
        rows = len(positions)
        seen = _Seen(_need(newest, (rows,), torch.int64, self.on, 8), _need(valid, (rows,), torch.bool, self.on, 1), places)
        return seen, (newest, valid)

    # ---- layer 20 -------------------------------------------------------------------------------------------------------
    def choose_round(self, positions: Tensor, valid: Tensor, places: int) -> None:
        """Right after INDEX_OWN6's search of the same six rows: its sums lie in the mailboxes."""
        seen, _alive = self._seen(positions, valid, places)
        self._run("pick6", self.boxes, self.mailboxes[self.rank], self.width, self.rank, seen, self._kept(), self.newest.data_ptr())
        self._made(positions, Kept())

    def choose_few(self, scores: Tensor, positions: Tensor, valid: Tensor) -> None:
        """scores: the finished ones [rows, places], every card the same."""
        self._pick(scores, positions, valid, self._kept())
        self._made(positions, Kept())

    def choose_everything(self, positions: Tensor) -> None:
        self._made(positions, Everything())

    def picking(self, index_topk: Callable) -> Callable:
        """``index_topk`` for index_fuse.select with SPARE columns more: a row's 512 picks, then its list and its slots."""
        def both(out: Tensor, scores: Tensor, positions: Tensor, valid: Tensor, ratio: int, _k: int) -> None:
            top = torch.empty(len(out), TOP, dtype=torch.int32, device=out.device)
            index_topk(top, scores, positions, valid, ratio, TOP)
            out[:, :TOP] = top
            at, stride = out.data_ptr(), out.stride(0)
            self._pick(scores, positions, valid, _Table(at + 4 * TOP, at + 4 * (TOP + WORDS), 2 * stride, stride))

        return both

    def _pick(self, scores: Tensor, positions: Tensor, valid: Tensor, to: _Table) -> None:
        if scores.dtype != torch.float16 or scores.dim() != 2 or scores.stride(1) != 1 or len(scores) != len(positions):
            raise ValueError(f"{KNOB}: scores {tuple(scores.shape)} {scores.dtype} of {len(positions)} rows")
        seen, _alive = self._seen(positions, valid, scores.shape[1])
        self._run("pick", scores.data_ptr(), scores.stride(0), seen, to, len(scores))

    def choose_prompt(self, positions: Tensor, wide: Tensor) -> Tensor:
        """wide: index_fuse.select's result with SPARE columns. Keeps the pools and returns the picks."""
        rows = len(wide)
        slots = torch.zeros(rows + Pools.PAD, dtype=torch.int32, device=wide.device)
        slots[:rows] = wide[:, TOP + WORDS]
        self._made(positions, Pools(wide[:, TOP : TOP + WORDS].clone(), slots))
        return wide[:, :TOP].clone()

    def _made(self, positions: Tensor, made: Pools | Everything | Kept) -> None:
        self.forward.pools = Step(positions.data_ptr(), len(positions), made)

    # ---- layers 24, 28, 32 and 36 -----------------------------------------------------------------------------------------
    def made(self, positions: Tensor) -> Pools | Everything | Kept:
        """What layer 20 chose for this very step.

        A prompt chunk's later layer may run its last rows alone (VLLM_V41_LAST_ROWS): it gets theirs."""
        step, rows = self.forward.pools, len(positions)
        lead = 0 if step is None else step.rows - rows
        if step is None or not rows or lead < 0 or positions.data_ptr() != step.positions + lead * positions.element_size():
            raise RuntimeError(f"{KNOB}: layer 20 has not chosen for this step of {rows} rows")
        made = step.made
        if lead:
            if isinstance(made, Kept):
                raise RuntimeError(f"{KNOB}: a step of {step.rows} rows has lost {lead} on its way")
            made = made.behind(lead)
        return made

    def round(self, q: Tensor, w: Tensor, keys: Tensor, positions: Tensor, counts: Tensor) -> Tensor:
        """[6, 512]: the places of a round's rows. The same launches in the same order on all four cards."""
        from vllm.model_executor.kernels.v41index_bind import choose6

        if self.made(positions) != Kept():
            raise RuntimeError(f"{KNOB}: six rows without the pools of six rows")
        f16, places = torch.float16, len(keys)
        at = (_P * 4)(
            _need(q, (ROUND * 8, 128), f16, self.on, 8), _need(w, (ROUND * 8,), f16, self.on, 2),
            _need(keys, (places, 68), torch.uint8, self.on, 16), _need(counts, (4,), torch.int64, self.on, 8),
        )  # fmt: skip
        out = torch.empty(ROUND, TOP, dtype=torch.int32, device=self.on)
        # score6 and push read keys in whole 16 bytes, up to 12 behind a row's last place: the store's tables have a key more than a chat has places
        self._run("score6", self.mailboxes, self.width, self.rank, at, self._kept())
        choose6(self.mailboxes, self.rank, self.width, self.newest, self.all[:ROUND], SLOTS, out, best=envs.VLLM_V41_BEST6)
        self._run("place", out.data_ptr(), self._kept(), ROUND)
        return out

    def close(self, scores: Tensor, positions: Tensor, valid: Tensor) -> None:
        """The plain way: -inf in place of every finished score outside the rows' pools."""
        if self.made(positions) != Kept() or scores.dtype != torch.float16 or scores.stride(1) != 1:
            raise RuntimeError(f"{KNOB}: no pools for the scores {tuple(scores.shape)} {scores.dtype}")
        seen, _alive = self._seen(positions, valid, scores.shape[1])
        self._run("mask", scores.data_ptr(), scores.stride(0), seen, self._kept(), len(scores))

    def prompt(self, pools: Pools, q: Tensor, w: Tensor, keys: Tensor, index_topk: Callable) -> Tensor:
        """[rows, 512]: the places of a prompt chunk's rows. Every card scores all rows, each picks for a quarter."""
        count, f16 = len(q), torch.float16
        q, w = q.contiguous(), w.contiguous()
        at_q, at_w = _need(q, (count, 8, 128), f16, self.on, 8), _need(w, (count, 8), f16, self.on, 2)
        at_keys = _need(keys, (len(keys), 68), torch.uint8, self.on, 16)
        out = torch.empty(count, TOP, dtype=torch.int32, device=self.on)
        for first in range(0, count, PUSHED):
            real = min(PUSHED, count - first)
            rows = max(Pools.PAD, (real + 3) // 4 * 4)
            call = self.push.next_call()
            self._run("push", self.push.boxes, self.rank, call, at_q + first * 2048, at_w + first * 16, at_keys, pools.table(first), real, rows)
            own = rows // 4
            scores = torch.empty(own, SLOTS, dtype=f16, device=self.on)
            self.push.take(scores, rows, SLOTS, 4)  # tiles of four rows: the cards' parts in card order
            picked = torch.empty(4, own, TOP, dtype=torch.int32, device=self.on)
            mine, at = picked[self.rank], first + own * self.rank
            index_topk(mine, scores, pools.slots[at : at + own].long() - 1, self.all[:own], 1, TOP)
            self._run("place", mine.data_ptr(), pools.table(at), own)
            self.gather(picked, mine)  # and no card pushes again before all four have taken their sums
            out[first : first + real] = picked.view(rows, TOP)[:real]
        return out


@dataclass(frozen=True)
class Limit:
    """What an index layer has to do with the pools: layer 20 makes them, the later ones keep to them."""

    pools: IndexBlocks
    makes: bool


def layers(config: Any) -> tuple[int, tuple[int, ...]]:
    """The layer that chooses the blocks and those that keep to them, checked against what the kernels are built for."""
    source = config.candidate_source_layer_id
    later = tuple(i for i in config.index_source_layer_ids if i > source)
    built = (config.candidate_topk_blocks, config.candidate_block_size, config.index_topk) == (BLOCKS, SIZE, TOP)
    if not built or source not in config.index_source_layer_ids or not later or any(config.compress_ratios[i] != 1 for i in (source, *later)):
        raise ValueError(
            f"{KNOB}: built for {BLOCKS} blocks of {SIZE} and {TOP} places, one for each token; the model has {config.candidate_topk_blocks} of "
            f"{config.candidate_block_size}, {config.index_topk}, chosen at layer {source} for {later}"
        )
    return source, later


def limits(pools: IndexBlocks, source: int, later: Sequence[int]) -> dict[int, Limit]:
    return {source: Limit(pools, True)} | {i: Limit(pools, False) for i in later}


def start(config: Any, plan: StagePlan, forward: Forward, group: Any) -> dict[int, Limit]:
    """Each index layer of this stage that has to do with the pools. Collective over the stage's four cards; a stage without such layers takes nothing."""
    if not envs.VLLM_V41_INDEX_BLOCKS:
        return {}
    from vllm.distributed import get_pp_group
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
    from vllm.model_executor.kernels import v41_index_push, v41index_bind
    from vllm.model_executor.layers.quantization.gguf_shared_prefill import _DeviceView
    from vllm.models.deepseek_v41 import attention_ops, multi_rows
    from vllm.models.deepseek_v41.contract import require_one_split

    source, later = layers(config)
    here = [i for i in (source, *later) if plan.first <= i < plan.stop]
    if not here:
        return {}
    if here != [source, *later]:
        raise ValueError(f"{KNOB}: layers {plan.first} to {plan.stop - 1} have {here} of {[source, *later]}: the pools do not leave a card's stage")
    store = forward.store
    if store.max_len <= SLOTS:
        logger.info("%s=1: no conversation of at most %d tokens has more than one pool", KNOB, store.max_len)
        return {}
    if store.max_len > MOST * SIZE or store.max_len % SIZE:
        raise ValueError(f"{KNOB} takes contexts up to {MOST * SIZE} tokens in whole blocks of {SIZE}, not {store.max_len}")
    if multi_rows.ENABLED:
        raise ValueError(f"{KNOB} keeps the pools of one request a step: VLLM_V41_MULTI_ROWS must be off")
    bank, push, fuse = store.index_bank, v41_index_push.active(), attention_ops._INDEX_FUSE
    if bank is None or bank.own6 is None or push is None or fuse is None or fuse.name != "ilp4":
        raise ValueError(f"{KNOB} stands on VLLM_V41_INDEX_OWN6, VLLM_V41_INDEX_PUSH and VLLM_V41_INDEX_FUSE=ilp4")
    require_one_split(KNOB, get_pp_group().world_size, group.world_size)
    if hashlib.sha256(_LIBRARY.read_bytes()).hexdigest() != _LIBRARY.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"{KNOB} library digest mismatch at {_LIBRARY}")
    lib = load(_LIBRARY)
    if lib.v41blocks_mailbox_bytes(bank.width) != v41index_bind.box_bytes(bank.width):
        raise RuntimeError(f"{KNOB}: the two libraries do not agree on the mailbox of {bank.width} places")
    size, on = IndexBlocks.box_bytes(), store.device
    boxes = [int(p) for p in CustomAllreduce.create_shared_buffer(size, group.cpu_group)]
    torch.as_tensor(_DeviceView(boxes[group.rank_in_group], (size,), "|u1"), device=on).zero_()
    torch.accelerator.synchronize(on)
    group.barrier()  # nobody posts into a box that is still being cleared
    pools = IndexBlocks(lib, group.rank_in_group, boxes, bank.own6, bank.width, push, group.device_communicator.pynccl_comm.all_gather, on, forward)
    logger.info("%s=1: layers %s search %d places chosen at layer %d (rank %d, %d KiB)", KNOB, later, SLOTS, source, group.rank_in_group, size >> 10)
    return limits(pools, source, later)
