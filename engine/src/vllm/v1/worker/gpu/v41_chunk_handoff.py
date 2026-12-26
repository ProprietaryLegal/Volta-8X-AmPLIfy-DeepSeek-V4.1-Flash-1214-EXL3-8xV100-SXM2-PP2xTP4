# SPDX-License-Identifier: Apache-2.0
"""Prompt chunks between two boards, beside the rounds of the chats that write (VLLM_V41_READ_SLICES).

``LeanHandoff`` carries one step after another: a round behind a chunk waits until the chunk has left, and the next board takes both
in the order they were sent. With slices a round overtakes a chunk that waits, so chunks get hand-offs of their own: their own copy
stream and landing buffer (v41_bulk.py), their own numbers, their own header. Rounds never look at any of it.

One ``ChunkHandoff`` a lane and worker. The sending board calls ``send`` behind the chunk's last part. The receiving board calls
``expect`` in the engine step in which the board before runs that part, ``poll`` in every step after it, and ``take`` when the
engine starts the chunk there. Only ``take`` makes the board's stream wait, and only for bytes that are still on their way.

A card has few hardware queues, and two streams may share one: a landing that waits there for a chunk the board before still computes
would hold up the rounds behind it. So ``poll`` lets a chunk land only when its bytes begin to move, which the sender's copy stream
says in a word of its own. ``take`` lands at once: its board has nothing to do before the chunk.

The header (number, rows, digest of the schedule) lies in the host memory the two ends of a rail share, not in a message: a message
would be matched in the order of the calls, with the rounds' headers, and a look at one does not say whether it has come.
"""

from __future__ import annotations

import ctypes as ct
import time
from dataclasses import dataclass
from typing import Final

import torch

from vllm.logger import init_logger
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.v41_bulk import _ALIGN, _BETWEEN_CARDS, MOVING, BulkSend, BulkTake, Moved, _checked, slot_bytes
from vllm.v1.worker.gpu.v41_hop import WAIT_SECONDS, HostBlock
from vllm.v1.worker.gpu.v41_pp_handoff import (
    ForwardStep,
    LeanHandoff,
    Payload,
    SkippedPrompt,
    TensorField,
)

HEADERS: Final = 8
_FIRST: Final = 1024  # bytes into the block's first page, behind the two words of v41_bulk.py
_EACH: Final = 64
logger = init_logger(__name__)


class _Headers:
    """The last few headers of a rail. The number is written last and read first."""

    def __init__(self, block: HostBlock) -> None:
        self.block = block

    def _place(self, number: int) -> ct.Array[ct.c_int64]:
        return (ct.c_int64 * 3).from_address(self.block.view.data_ptr() + _FIRST + number % HEADERS * _EACH)

    @property
    def _read(self) -> ct.c_int64:
        """The last number the receiving host has read."""
        return ct.c_int64.from_address(self.block.view.data_ptr() + _FIRST + HEADERS * _EACH)

    def moves(self, number: int) -> bool:
        """The bytes of this chunk have begun to move."""
        return ct.c_uint32.from_address(self.block.view.data_ptr() + MOVING).value >= number

    def write(self, control: torch.Tensor) -> None:
        number, rows, digest = control.tolist()
        if number - self._read.value > HEADERS:
            raise RuntimeError(f"chunk {number} is sent, but the next board has only read the header of {self._read.value}")
        place = self._place(number)
        place[1], place[2] = rows, digest
        place[0] = number

    def read(self, number: int) -> torch.Tensor | None:
        place = self._place(number)
        if place[0] != number:
            return None
        header = torch.tensor((number, place[1], place[2]), dtype=torch.int64)
        self._read.value = number
        return header


class ChunkInput(IntermediateTensors):
    """A chunk's rows from the board before, in the order of the caller's stream. ``sender_stopped``: that board ran no layer behind
    the last KV source (as LeanIntermediateTensors has it: None where a header cannot say so)."""

    def __init__(self, tensors: dict[str, torch.Tensor], sender_stopped: bool | None) -> None:
        super().__init__(tensors)
        self.sender_stopped = sender_stopped


@dataclass(frozen=True)
class Nothing:
    pass


@dataclass(frozen=True)
class Expected:
    step: ForwardStep


@dataclass(frozen=True)
class Landing:
    step: ForwardStep
    payload: Payload


def _sizes(step: ForwardStep, fields: tuple[TensorField, ...], cards: int) -> list[int]:
    return [torch.Size(f.shape(step)).numel() * f.dtype.itemsize // cards for f in fields]


class ChunkHandoff:
    """One lane of chunks at one worker, both boundaries of its stage. Made in the same order by every worker."""

    def __init__(self, rounds: LeanHandoff, lane: str, max_rows: int, own_copy: bool) -> None:
        if not rounds.chunks_apart:
            raise ValueError("a chunk's own hand-off needs a LeanHandoff that leaves chunks to it")
        self.rounds, self.lane, self.max_rows = rounds, lane, max_rows
        pp, tp, me = rounds.pp, rounds.tp, rounds.pp.rank_in_group
        self.tp, self.device = tp, rounds.device
        most = ForwardStep(0, max_rows, 0)
        self.sent = self.taken = 0
        self.incoming: Nothing | Expected | Landing = Nothing()
        self.bulk_take: BulkTake | None = None
        self.bulk_send: BulkSend | None = None
        self.moved: Moved | None = None
        self.own: torch.Tensor | None = None
        if rounds.receive_schema:
            sizes = _sizes(most, rounds.receive_schema, tp.world_size)
            self.bulk_take = BulkTake(pp.cpu_group, pp.ranks[me - 1], sizes)
            self.headers_in = _Headers(self.bulk_take.lane.block)
        if rounds.send_schema:
            self.bulk_send = BulkSend(pp.cpu_group, pp.ranks[me + 1], announces=True)
            self.headers_out = _Headers(self.bulk_send.lane.block)
            if own_copy:
                room = slot_bytes(_sizes(most, rounds.send_schema, tp.world_size))
                self.own = torch.empty(room, dtype=torch.uint8, device=self.device)
        logger.info(
            "chunk hand-off of lane %s active (stage %d, TP rank %d, %d rows, landing %d MiB, own copy %d MiB)",
            lane, me, tp.rank_in_group, max_rows,
            0 if self.bulk_take is None else self.bulk_take.room >> 20,
            0 if self.own is None else self.own.numel() >> 20,
        )

    def _step(self, number: int, schedule: SchedulerOutput) -> ForwardStep:
        step = ForwardStep.from_schedule(number, schedule, self.max_rows)
        if step is None or step.rows <= 8:
            raise RuntimeError(f"lane {self.lane}: chunk {number} has {0 if step is None else step.rows} rows, needs more than 8")
        return step

    # --- the board that sends

    def send(self, schedule: SchedulerOutput, output: IntermediateTensors) -> None:
        """Right behind the chunk's last part, on its stream. Rounds launched after it never wait for the copy when the lane has a
        copy of its own; without one the board's stream waits until the chunk has left, so that its memory can be used again."""
        if self.bulk_send is None:
            raise RuntimeError(f"lane {self.lane}: this stage sends nothing")
        step = self._step(self.sent + 1, schedule)
        payload = Payload.MIRROR if isinstance(output, SkippedPrompt) else Payload.FULL
        shards = self.rounds.quarters(step, output.tensors)
        if payload is Payload.MIRROR:
            if not self.rounds.send_mirror:
                raise RuntimeError(f"lane {self.lane}: unexpected skipped hand-off")
            del shards["hidden"]
        going = tuple(shards.values())
        if self.own is not None:
            going = self._copy(going)
        self.headers_out.write(step.control(payload))
        self.moved = self.bulk_send(going)
        if self.own is None:
            self.moved.wait()
        self.sent = step.ordinal

    def _copy(self, shards: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        assert self.own is not None and self.bulk_send is not None
        if self.moved is not None:
            self.moved.wait()  # the chunk before has long left: it is on the next board, begun, before this one ends
        stream, copies, place = torch.cuda.current_stream().cuda_stream, [], 0
        for shard in shards:
            size = shard.numel() * shard.dtype.itemsize
            piece = self.own[place : place + size]
            _checked(self.bulk_send.lane.copy_call(piece.data_ptr(), shard.data_ptr(), size, _BETWEEN_CARDS, stream), "own copy")
            copies.append(piece)
            place += -(-size // _ALIGN) * _ALIGN
        return tuple(copies)

    # --- the board that receives

    def expect(self, schedule: SchedulerOutput) -> None:
        """The board before ends this chunk in the present engine step."""
        if self.bulk_take is None:
            raise RuntimeError(f"lane {self.lane}: this stage receives nothing")
        if not isinstance(self.incoming, Nothing):
            raise RuntimeError(f"lane {self.lane}: chunk {self.incoming.step.ordinal} has not begun and another one comes")
        self.incoming = Expected(self._step(self.taken + 1, schedule))
        self.poll()

    def poll(self) -> None:
        """Lets the bytes land once they move. Never waits, neither here nor, for long, on the lane's stream."""
        if isinstance(self.incoming, Expected) and self.headers_in.moves(self.incoming.step.ordinal):
            self._land_if_sent()

    def _land_if_sent(self) -> None:
        if isinstance(self.incoming, Expected):
            header = self.headers_in.read(self.incoming.step.ordinal)
            if header is not None:
                self._land(self.incoming.step, header)

    def _land(self, step: ForwardStep, header: torch.Tensor) -> None:
        assert self.bulk_take is not None
        payload = step.check_control(header, allow_mirror=self.rounds.receive_mirror)
        self.bulk_take.land(_sizes(step, self._fields(payload), self.tp.world_size))
        self.incoming = Landing(step, payload)

    def _fields(self, payload: Payload) -> tuple[TensorField, ...]:
        return self.rounds.receive_schema[1:] if payload is Payload.MIRROR else self.rounds.receive_schema

    def take(self, schedule: SchedulerOutput) -> ChunkInput:
        """The chunk's tensors, whole on every card of the board, in the order of the caller's stream."""
        assert self.bulk_take is not None
        until = time.monotonic() + WAIT_SECONDS
        while isinstance(self.incoming, Expected):
            self._land_if_sent()
            if time.monotonic() > until:
                raise RuntimeError(f"lane {self.lane}: no header for chunk {self.incoming.step.ordinal} in {WAIT_SECONDS} s")
            if isinstance(self.incoming, Expected):
                time.sleep(20e-6)
        if isinstance(self.incoming, Nothing):
            raise RuntimeError(f"lane {self.lane}: a chunk begins that was not expected")
        step, payload = self.incoming.step, self.incoming.payload
        if self._step(step.ordinal, schedule) != step:
            raise RuntimeError(f"lane {self.lane}: chunk {step.ordinal} landed, another one begins")
        fields = self._fields(payload)
        shards = [
            torch.empty(torch.Size(f.shape(step)).numel() // self.tp.world_size, dtype=f.dtype, device=self.device)
            for f in fields
        ]
        self.bulk_take.start(shards)
        self.incoming, self.taken = Nothing(), step.ordinal
        result = {
            f.name: self.tp.all_gather(shard, dim=0).reshape(f.shape(step))
            for f, shard in zip(fields, shards, strict=True)
        }
        if payload is Payload.MIRROR:
            # As in v41_pp_handoff.py: only the shape of the residual the stage before skipped.
            hidden = self.rounds.receive_schema[0].shape(step)
            result["hidden"] = result["pre"].unsqueeze(-1).expand(hidden)
            return ChunkInput(result, True)
        return ChunkInput(result, False if self.rounds.receive_mirror else None)

    def close(self) -> None:
        """Every chunk that was sent has left the card. (In the direct route a copy waits for the next board, which may be gone.)"""
        until = time.monotonic() + WAIT_SECONDS
        while self.moved is not None and not self.moved.is_completed():
            if time.monotonic() > until:
                raise RuntimeError(f"lane {self.lane}: chunk {self.sent} has not left the card in {WAIT_SECONDS} s")
            time.sleep(1e-3)
