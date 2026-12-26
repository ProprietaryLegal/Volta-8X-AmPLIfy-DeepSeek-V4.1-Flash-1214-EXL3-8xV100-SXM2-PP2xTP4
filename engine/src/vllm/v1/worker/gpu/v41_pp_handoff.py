# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-schema DeepSeek V4.1 activation transport over existing PP rails."""

import os
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from hashlib import blake2b
from math import prod
from time import perf_counter_ns

import torch
import torch.distributed as dist

from vllm import envs
from vllm.distributed.parallel_state import GroupCoordinator, Handle
from vllm.logger import init_logger
from vllm.models.deepseek_v41 import early_rows, hc_quarter, prompt_tail, prompt_tail_pp, read_half
from vllm.models.deepseek_v41.contract import (
    ENGRAM_ROW_WORDS,
    INDEX_KEY_WIDTH,
    KV_ROW_WIDTH,
    MID_PREFILL_SKIP_KNOB,
    StagePlan,
    mid_prefill_skip_requested,
    worker_seats,
)
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.gpu.v41_bulk import BulkSend, BulkTake, Moved, PartsOut, slot_bytes
from vllm.v1.worker.gpu.v41_early6 import SWITCH as EARLY6
from vllm.v1.worker.gpu.v41_early6 import Early6Send, Early6Take, Left, places
from vllm.v1.worker.gpu.v41_hop import HopSend, HopTake, HopTensors

SWITCH = "VLLM_V41_PP_LEAN_HANDOFF"
CONTROL_AHEAD = "VLLM_V41_PP_CONTROL_AHEAD"
HOSTGAP_TIMING = "VLLM_V41_PP_HOSTGAP_TIMING"
SKIP_RESIDUAL = "VLLM_V41_PP_SKIP_RESIDUAL"
GATHER6 = "VLLM_V41_PP_GATHER6"
HOP6 = "VLLM_V41_PP_HOP6"
HOP_STREAM_WAIT = "VLLM_V41_PP_HOP_STREAM_WAIT"
RUN_AHEAD = "VLLM_V41_PP_RUN_AHEAD"
BULK = "VLLM_V41_PP_BULK"
SIX_BULK = "VLLM_V41_PP_SIX_BULK"
NO_NCCL = "VLLM_V41_PP_NO_NCCL"
EARLY = early_rows.SWITCH
_EARLY_MARK = 0x5EA5_0F75_0EA1_1E57  # in the digest of a control whose rows come in parts
IN_PLACE = "VLLM_V41_PP_IN_PLACE"
OWN_QUARTER = "VLLM_V41_PP_OWN_QUARTER"
LET_GO = "VLLM_V41_PP_LET_GO"
TIMING_STEPS = 64
logger = init_logger(__name__)
_OUTPUT = ModelRunnerOutput | AsyncModelRunnerOutput | None
_RunModel = Callable[
    [SchedulerOutput, IntermediateTensors | None], IntermediateTensors | _OUTPUT
]


def lean_handoff_enabled(value: str | None) -> bool:
    if value in (None, "0"):
        return False
    if value == "1":
        return True
    raise ValueError(f"{SWITCH} must be 0, 1, or unset, got {value!r}")


@dataclass(frozen=True)
class HandoffOptions:
    control_ahead: bool = False
    timing: bool = False
    skip_residual: bool = False
    gather6: bool = False
    hop6: bool = False
    run_ahead: bool = False
    bulk: str = "0"
    six_bulk: bool = False
    early: str = "0"
    # Prompt steps over 8 rows travel by v41_chunk_handoff.py, beside the rounds.
    chunks_apart: bool = False
    own_quarter: bool = False
    # The copies that a prompt step sends go back once the copy engine has read them.
    let_go: bool = False
    # The pair of boards has no NCCL: hand-offs of 1 to 8 rows go by PP_BULK too.
    no_nccl: bool = False
    # Six rows leave inside the first stage's forward and arrive inside the second one's (v41_early6.py).
    early6: bool = False


def _requested(name: str) -> bool:
    value = os.environ.get(name, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {value!r}")
    return value == "1"


def handoff_options(lean_enabled: bool) -> HandoffOptions:
    ahead = envs.VLLM_V41_PP_CONTROL_AHEAD
    timing = envs.VLLM_V41_PP_HOSTGAP_TIMING
    skip = _requested(SKIP_RESIDUAL)
    gather6 = envs.VLLM_V41_PP_GATHER6
    hop6 = envs.VLLM_V41_PP_HOP6
    run_ahead = envs.VLLM_V41_PP_RUN_AHEAD
    bulk = envs.VLLM_V41_PP_BULK
    six_bulk = envs.VLLM_V41_PP_SIX_BULK
    early = envs.VLLM_V41_PP_EARLY
    own_quarter = envs.VLLM_V41_PP_OWN_QUARTER
    let_go = envs.VLLM_V41_PP_LET_GO
    no_nccl = envs.VLLM_V41_PP_NO_NCCL
    early6 = envs.VLLM_V41_PP_EARLY6
    for name, enabled in (
        (IN_PLACE, envs.VLLM_V41_PP_IN_PLACE),  # the runner's: it names the place
        (OWN_QUARTER, own_quarter),
        (LET_GO, let_go),
        (NO_NCCL, no_nccl),
        (SKIP_RESIDUAL, skip),
        (GATHER6, gather6),
        (HOP6, hop6),
        (RUN_AHEAD, run_ahead),
        (BULK, bulk != "0"),
        (SIX_BULK, six_bulk),
        (EARLY, early != "0"),
        (EARLY6, early6),
        (CONTROL_AHEAD, ahead),
        (HOSTGAP_TIMING, timing),
    ):
        if enabled and not lean_enabled:
            raise ValueError(f"{name} requires {SWITCH}=1")
    if skip and not mid_prefill_skip_requested():
        raise ValueError(f"{SKIP_RESIDUAL}=1 requires {MID_PREFILL_SKIP_KNOB}=1")
    if hop6 and gather6:
        raise ValueError(f"{HOP6}=1 replaces {GATHER6}: set one of them")
    if envs.VLLM_V41_PP_HOP_STREAM_WAIT and not hop6:
        raise ValueError(f"{HOP_STREAM_WAIT}=1 requires {HOP6}=1")
    if envs.VLLM_V41_PP_HOP_STREAM_WAIT and six_bulk:
        raise ValueError(f"{SIX_BULK}=1 leaves nothing to {HOP_STREAM_WAIT}: set one of them")
    if let_go and not (bulk == "1" and own_quarter):
        # A comparison (check) sends a second time by NCCL, and without copies of our own the model may still write what leaves.
        raise ValueError(f"{LET_GO}=1 requires {BULK}=1 and {OWN_QUARTER}=1, got {bulk} and {int(own_quarter)}")
    if no_nccl and (not hop6 or bulk != "1" or prompt_tail_pp.MODE):
        raise ValueError(
            f"{NO_NCCL}=1 leaves every hand-off to {HOP6}=1 and {BULK}=1, "
            f"got {int(hop6)} and {bulk}, {prompt_tail.KNOB} {prompt_tail_pp.MODE or 'off'}"
        )
    # Without the header ahead the second stage starts to listen when the first one's forward is over.
    if early != "0" and (bulk == "0" or not (ahead and run_ahead and envs.VLLM_V41_EDGE_ROWS)):
        raise ValueError(f"{EARLY}={early} requires {BULK}, {CONTROL_AHEAD}=1, {RUN_AHEAD}=1 and VLLM_V41_EDGE_ROWS=1")
    if early6:
        needs = {
            CONTROL_AHEAD: ahead, HOP6: hop6, IN_PLACE: envs.VLLM_V41_PP_IN_PLACE,
            "VLLM_V41_GRAPH_OUTPUT": envs.VLLM_V41_GRAPH_OUTPUT, "VLLM_V41_HC_FUSED": envs.VLLM_V41_HC_FUSED == "1",
        }
        if missing := [name for name, there in needs.items() if not there]:
            raise ValueError(f"{EARLY6}=1 requires {', '.join(f'{name}=1' for name in missing)}")
        if six_bulk:
            raise ValueError(f"{EARLY6}=1 leaves nothing to {SIX_BULK}: set one of them")
    return HandoffOptions(
        ahead, timing, skip, gather6, hop6, run_ahead, bulk, six_bulk, early,
        own_quarter=own_quarter, let_go=let_go, no_nccl=no_nccl, early6=early6,
    )


class SkippedPrompt(IntermediateTensors):
    """A stage actually stopped at its last KV source in this forward."""


class Payload(Enum):
    FULL = auto()
    MIRROR = auto()
    GATHER6 = auto()
    HOP6 = auto()
    TAIL = auto()
    EARLY = auto()
    EARLY6 = auto()
    QUARTER = auto()  # VLLM_V41_HC_QUARTER: each card's own rows of the residual
    CROSSED = auto()  # VLLM_V41_READ_HALF: a step of several chunks, whose forwards send each other everything


class HostPhaseBatch:
    """Local host elapsed times in ns, reported as numeric sums over a batch."""

    def __init__(self, stage: int, rail: int, ahead: bool, sending: bool) -> None:
        self.stage = stage
        self.rail = rail
        self.ahead = ahead
        self.sending = sending
        self.steps = 0
        self.totals = [0] * (3 if sending else 6)

    def add(self, durations: tuple[int, ...]) -> None:
        for i, elapsed in enumerate(durations):
            self.totals[i] += elapsed
        self.steps += 1
        if self.steps == TIMING_STEPS:
            fmt = (
                "control_submit=%d control_to_payload=%d payload_submit=%d"
                if self.sending
                else "control_submit=%d control_wait=%d validate=%d "
                "payload_submit=%d payload_wait=%d gather_submit=%d"
            )
            logger.info(
                "%s stage=%d rail=%d ahead=%d sending=%d rounds=%d sum_ns "
                + fmt,
                HOSTGAP_TIMING,
                self.stage,
                self.rail,
                self.ahead,
                self.sending,
                self.steps,
                *self.totals,
            )
            self.steps = 0
            self.totals = [0] * len(self.totals)


def _is_decode(schedule: SchedulerOutput) -> bool:
    cached = schedule.scheduled_cached_reqs
    return not schedule.scheduled_new_reqs and (
        len(cached.num_output_tokens) == len(schedule.num_scheduled_tokens)
        and all(count > 0 for count in cached.num_output_tokens)
    )


@dataclass(frozen=True)
class ForwardStep:
    ordinal: int
    rows: int
    schedule_digest: int

    @classmethod
    def from_schedule(
        cls, ordinal: int, schedule: SchedulerOutput, max_rows: int
    ) -> "ForwardStep | None":
        counts = schedule.num_scheduled_tokens
        rows = schedule.total_num_scheduled_tokens
        slots = schedule.v41_slots
        drafts = schedule.scheduled_spec_decode_tokens
        if (
            not 0 <= rows <= max_rows
            or rows != sum(counts.values())
            or any(count <= 0 for count in counts.values())
            or not drafts.keys() <= counts.keys()
            or (slots is not None and slots.keys() != counts.keys())
        ):
            raise RuntimeError(
                f"{SWITCH}: invalid scheduled row or request layout at step {ordinal}"
            )
        if rows == 0:
            return None

        # The workers share the same scheduler RPC. Check the ordered layout
        # as well as the ordinal, so equal-width requests cannot trade slots.
        # Token values never enter the control record or its digest.
        layout = tuple(
            (
                request,
                count,
                None if slots is None else slots[request],
                len(drafts.get(request, ())),
            )
            for request, count in counts.items()
        )
        digest = blake2b(repr(layout).encode(), digest_size=8).digest()
        return cls(ordinal, rows, int.from_bytes(digest, "little", signed=True))

    @property
    def crosses(self) -> bool:
        """VLLM_V41_READ_HALF: whether this is a step of several chunks. The row count says so to both stages."""
        return read_half.is_step(self.rows)

    def control(self, payload: Payload = Payload.FULL, number: int = 0) -> torch.Tensor:
        # Preserve the original three int64s for normal steps. The mirror
        # record must differ in both row count and digest so changing just
        # one cannot silently change which receives are posted.
        rows, digest = self.rows, self.schedule_digest
        if payload is Payload.TAIL:
            if rows != prompt_tail.ROWS or not prompt_tail_pp.MODE:
                raise RuntimeError("invalid prompt tail control")
            rows, digest = -rows, ~digest
        elif payload is Payload.EARLY:
            if not early_rows.carries(rows):
                raise RuntimeError(f"{EARLY}: {rows} rows do not go in parts")
            rows, digest = -rows, digest ^ _EARLY_MARK
        elif payload is Payload.MIRROR:
            if rows <= 8:
                raise RuntimeError(f"{SKIP_RESIDUAL}: cannot skip {rows} rows")
            rows, digest = -rows, ~digest
        elif payload in (Payload.GATHER6, Payload.HOP6):
            if rows != 6:
                raise RuntimeError(f"{payload.name}: expected six rows, got {rows}")
            rows, digest = -rows, ~digest
        elif payload is Payload.EARLY6:
            if rows != 6 or not 0 < number < 2**31:
                raise RuntimeError(f"{EARLY6}: {rows} rows as round {number}")
            rows, digest = -rows, ~digest ^ number
        elif payload is Payload.QUARTER:
            if not hc_quarter.divided(rows):
                raise RuntimeError(f"{hc_quarter.KNOB}: {rows} rows are not divided")
            rows, digest = -rows, ~digest
        elif payload is Payload.CROSSED:
            if not read_half.is_step(rows):
                raise RuntimeError(f"{read_half.KNOB}: {rows} rows are not a step of several chunks")
            rows, digest = -rows, ~digest
        return torch.tensor(
            (self.ordinal, rows, digest),
            dtype=torch.int64,
            device="cpu",
        )

    def check_number(self, control: torch.Tensor) -> int:
        """VLLM_V41_PP_EARLY6: which of the sender's rounds this step is. Another record gives a number out of bounds."""
        ordinal, rows, digest = control.tolist()
        number = digest ^ ~self.schedule_digest
        if (ordinal, rows) != (self.ordinal, -6) or self.rows != 6 or not 0 < number < 2**31:
            raise RuntimeError(
                f"{EARLY6}: step {self.ordinal} of {self.rows} rows was announced as step {ordinal} of {rows}, "
                "or with another schedule"
            )
        return number

    def check_control(
        self,
        control: torch.Tensor,
        *,
        allow_mirror: bool = False,
        gather6: bool = False,
        hop6: bool = False,
        early: bool = False,
    ) -> Payload:
        ordinal, rows, digest = control.tolist()
        payload = Payload.FULL
        if early:
            rows, digest, payload = -rows, digest ^ _EARLY_MARK, Payload.EARLY
        elif gather6 or hop6:
            payload = Payload.HOP6 if hop6 else Payload.GATHER6
            if rows != -6:
                raise RuntimeError(
                    f"{payload.name}: expected its control at {self.ordinal}"
                )
            rows, digest = -rows, ~digest
        elif hc_quarter.divided(self.rows):
            # The row count alone says so to both stages, and the sender must agree.
            payload = Payload.QUARTER
            if rows != -self.rows:
                raise RuntimeError(
                    f"{hc_quarter.KNOB}: expected the quarters of {self.rows} rows at "
                    f"step {self.ordinal}, the sender announced {rows}"
                )
            rows, digest = -rows, ~digest
        elif self.crosses:
            payload = Payload.CROSSED
            if rows != -self.rows:
                raise RuntimeError(
                    f"{read_half.KNOB}: expected {self.rows} rows at step {self.ordinal}, the sender announced {rows}"
                )
            rows, digest = -rows, ~digest
        elif prompt_tail_pp.MODE and rows == -prompt_tail.ROWS:
            rows, digest = -rows, ~digest
            payload = Payload.TAIL
        elif allow_mirror and rows < -8:
            rows, digest = -rows, ~digest
            payload = Payload.MIRROR
        if ordinal != self.ordinal:
            raise RuntimeError(
                f"{SWITCH}: sequence mismatch: expected {self.ordinal}, received {ordinal}"
            )
        if rows != self.rows:
            raise RuntimeError(
                f"{SWITCH}: rows mismatch at step {ordinal}: expected {self.rows}, received {rows}"
            )
        if digest != self.schedule_digest:
            raise RuntimeError(f"{SWITCH}: schedule mismatch at step {ordinal}")
        return payload


@dataclass(frozen=True)
class TensorField:
    name: str
    tail: tuple[int, ...]
    dtype: torch.dtype

    def shape(self, step: ForwardStep) -> tuple[int, ...]:
        return (step.rows, *self.tail)


@dataclass(frozen=True)
class SixRowGather:
    """One rank-major message per rail, then one field-major permutation.

    Keep each rank's original slice of each tensor. No assumption that
    another rank's copy is identical. The shared output allocation stays
    alive through its four contiguous views.
    """

    order: torch.Tensor
    sizes: tuple[int, ...]

    @classmethod
    def prepare(
        cls, schema: tuple[TensorField, ...], device: torch.device
    ) -> "SixRowGather":
        # Each field's four shards consist of whole 32-bit words.
        widths = tuple(6 * prod(f.tail) * f.dtype.itemsize for f in schema)
        if any(n % 16 for n in widths):
            raise ValueError(f"{GATHER6}: invalid TP4 shard alignment: {widths}")
        sizes = tuple(n // 4 for n in widths)
        ranks = torch.arange(sum(sizes), dtype=torch.int32).view(4, -1)
        parts = ranks.split([n // 4 for n in sizes], dim=1)
        return cls(torch.cat([t.flatten() for t in parts]).to(device), sizes)

    def unpack(
        self,
        step: ForwardStep,
        schema: tuple[TensorField, ...],
        gathered: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        fields = gathered.index_select(0, self.order).split(self.sizes)
        return {
            f.name: buf.view(f.dtype).view(f.shape(step))
            for f, buf in zip(schema, fields, strict=True)
        }


class BulkCheck:
    """VLLM_V41_PP_BULK=check: every hand-off also comes by NCCL, and every
    word of the two is compared before the forward may use it."""

    def __init__(self) -> None:
        self.compared = 0

    def __call__(
        self, step: ForwardStep, got: dict[str, torch.Tensor],
        want: dict[str, torch.Tensor],
    ) -> None:
        wrong = {
            name: int((t.view(torch.int32) ^ want[name].view(torch.int32))
                      .count_nonzero())
            for name, t in got.items()
        }
        self.compared += 1
        if any(wrong.values()):
            raise RuntimeError(
                f"{BULK}=check: words differ from NCCL at step {step.ordinal}, "
                f"{step.rows} rows: {wrong}"
            )
        logger.info(
            "%s=check: %d rows, %s, %d hand-offs compared so far, 0 words differ",
            BULK, step.rows, "+".join(got), self.compared,
        )


@dataclass(frozen=True)
class EarlyTake:
    """VLLM_V41_PP_EARLY: the receiving end of a hand-off in parts."""

    bulk: BulkTake
    rank: int
    width: int
    twice: bool

    def __call__(self, rows: int, ordinary: Callable[[], dict[str, torch.Tensor]]) -> early_rows.Arriving:
        fields = early_rows.stages(rows, self.rank, self.width)
        sizes = [[prod(shape) * dtype.itemsize for shape, dtype in group] for group in fields]
        parts = [
            early_rows.Part(event, [
                raw.view(dtype).view(shape) for raw, (shape, dtype) in zip(landed, group, strict=True)
            ])
            for (event, landed), group in zip(self.bulk.in_parts(sizes), fields, strict=True)
        ]

        def compare(own: torch.Tensor, pre: torch.Tensor) -> None:
            want = ordinary()
            wrong = [
                int((mine.view(torch.int32) ^ want[name].reshape(mine.shape).view(torch.int32)).count_nonzero())
                for name, mine in (("hidden", own), ("pre", pre))
            ]
            if any(wrong):
                raise RuntimeError(f"{EARLY}=check: {rows} rows, {wrong} words of the residual and of its weights differ")
            logger.info("%s=check: %d rows, 0 words differ from the ordinary hand-off", EARLY, rows)

        return early_rows.Arriving(rows, parts[0], parts[1:], self.bulk.release, compare if self.twice else None)


class MirrorOnly(dict[str, torch.Tensor]):
    """What a stage that stopped sent: its KV rows. The residual is only a shape."""


class InPlace(dict[str, torch.Tensor]):
    """A prompt chunk that lies in the runner's own input buffers already."""


@dataclass(frozen=True)
class PendingReceive:
    step: ForwardStep
    schema: tuple[TensorField, ...]
    device: torch.device
    pp: GroupCoordinator
    tp: GroupCoordinator
    control: torch.Tensor
    work: dist.Work
    timing: HostPhaseBatch | None
    control_submit_ns: int
    allow_mirror: bool = False
    gather6: SixRowGather | None = None
    hop: HopTake | None = None
    bulk: BulkTake | None = None
    bulk_check: BulkCheck | None = None
    early: EarlyTake | None = None
    early6: Early6Take | None = None

    @classmethod
    def post(
        cls,
        step: ForwardStep,
        schema: tuple[TensorField, ...],
        device: torch.device,
        pp: GroupCoordinator,
        tp: GroupCoordinator,
        timing: HostPhaseBatch | None,
        allow_mirror: bool = False,
        gather6: SixRowGather | None = None,
        hop: HopTake | None = None,
        bulk: BulkTake | None = None,
        bulk_check: BulkCheck | None = None,
        early: EarlyTake | None = None,
        early6: Early6Take | None = None,
    ) -> "PendingReceive":
        start = perf_counter_ns() if timing is not None else 0
        control = torch.empty(3, dtype=torch.int64, device="cpu")
        work = dist.irecv(
            control, src=pp.ranks[pp.rank_in_group - 1], group=pp.cpu_group
        )
        submit_ns = perf_counter_ns() - start if timing is not None else 0
        return cls(
            step,
            schema,
            device,
            pp,
            tp,
            control,
            work,
            timing,
            submit_ns,
            allow_mirror,
            gather6,
            hop,
            bulk,
            bulk_check,
            early,
            early6,
        )

    def _gather_into(
        self, shards: dict[str, torch.Tensor], place: dict[str, torch.Tensor]
    ) -> InPlace:
        """In the order of the caller's stream: behind what still reads the
        chunk before in these buffers, before this chunk's first kernel."""
        board = self.tp.device_communicator
        if board is None:
            raise RuntimeError(f"{IN_PLACE}: the board has no communicator")
        result = InPlace()
        for field in self.schema:
            rows = place[field.name][: self.step.rows]
            if (
                rows.shape != field.shape(self.step)
                or rows.dtype != field.dtype
                or not rows.is_contiguous()
            ):
                raise RuntimeError(
                    f"{IN_PLACE}: the input buffer of {field.name} is "
                    f"{tuple(rows.shape)} of {rows.dtype} at step {self.step.ordinal}"
                )
            board.all_gather_into(rows.view(-1), shards[field.name])
            result[field.name] = rows
        return result

    def complete(
        self, place: dict[str, torch.Tensor] | None = None
    ) -> dict[str, torch.Tensor] | prompt_tail_pp.Announced | early_rows.Arriving | read_half.Crossed:
        """The step's tensors. With ``place`` a prompt chunk's own are gathered
        straight into it (VLLM_V41_PP_IN_PLACE); every other step is as without."""
        timing = self.timing
        start = perf_counter_ns() if timing is not None else 0
        self.work.wait()
        checked_at = perf_counter_ns() if timing is not None else 0
        if self.early6 is not None:
            # The forward's own launch waits for the rows and writes them where the graphs read.
            self.early6.expect(self.step.check_number(self.control))
            return InPlace(places(place))
        payload = self.step.check_control(
            self.control,
            allow_mirror=self.allow_mirror,
            gather6=self.gather6 is not None,
            hop6=self.hop is not None,
            early=self.early is not None,
        )
        if self.early is not None:
            return self.early(self.step.rows, self._own_again)
        if self.hop is not None:
            taken = self.hop()
            return {field.name: getattr(taken, field.name) for field in self.schema}
        if payload is Payload.TAIL:
            # No speculative copy. The runner supplies the existing HC buffer
            # and the actual skip binding authorizes receipt of the wire.
            return prompt_tail_pp.Announced(self.bulk)
        if payload is Payload.CROSSED:
            return read_half.Crossed()
        if payload is Payload.QUARTER:
            return self._quarter()
        return self._take(payload, start, checked_at, place)

    def _own_again(self) -> dict[str, torch.Tensor]:
        """VLLM_V41_PP_EARLY=check: the ordinary hand-off of the same step, this card's own rows of it."""
        rows, rank = self.step.rows, self.tp.rank_in_group
        part = early_rows.own_rows(rows, rank)
        if not hc_quarter.divided(rows):
            return {name: t[part] for name, t in self._take(Payload.FULL, 0, 0, None).items()}
        # Beside the room: the residual made from the parts lies there.
        hidden = self.schema[0]
        own = self._quarter(torch.empty(
            (hc_quarter.width(rows), *hidden.tail), dtype=hidden.dtype, device=self.device
        ))
        return {"hidden": own["hidden"], "pre": own["pre"][part]}

    def _take(
        self, payload: Payload, start: int, checked_at: int, place: dict[str, torch.Tensor] | None
    ) -> dict[str, torch.Tensor]:
        timing = self.timing
        schema = self.schema[1:] if payload is Payload.MIRROR else self.schema
        payload_at = perf_counter_ns() if timing is not None else 0
        if self.gather6 is not None:
            order = self.gather6.order
            shards = {"packed": order.new_empty(order.numel() // 4)}
        else:
            shards = {
                field.name: torch.empty(
                    self.step.rows * prod(field.tail) // self.tp.world_size,
                    dtype=field.dtype,
                    device=self.device,
                )
                for field in schema
            }
        handles = self._fetch(shards)
        wait_at = perf_counter_ns() if timing is not None else 0
        for handle in handles:
            handle.wait()
        gather_at = perf_counter_ns() if timing is not None else 0
        if self.gather6 is not None:
            result = self.gather6.unpack(
                self.step, schema, self.tp.all_gather(shards["packed"], dim=0)
            )
        elif place is not None and payload is Payload.FULL and self.step.rows > 8:
            result = self._gather_into(shards, place)
        else:
            result = {
                field.name: self.tp.all_gather(shards[field.name], dim=0).reshape(
                    field.shape(self.step)
                )
                for field in schema
            }
        if payload is Payload.MIRROR:
            # The runner copies into its normal graph-stable input buffers.
            # Only shape and device are needed for the skipped residual.
            # Expand the transmitted NaN sentinel without a full allocation.
            # _handed_residual still rejects a non-skipping consumer.
            result["hidden"] = result["pre"].unsqueeze(-1).expand(
                self.schema[0].shape(self.step)
            )
            result = MirrorOnly(result)
        if timing is not None:
            timing.add((
                self.control_submit_ns,
                checked_at - start,
                payload_at - checked_at,
                wait_at - payload_at,
                gather_at - wait_at,
                perf_counter_ns() - gather_at,
            ))
        return result

    def _fetch(self, shards: dict[str, torch.Tensor]) -> list[Handle]:
        if self.bulk is None:
            return self.pp.irecv_tensor_dict_static(shards)
        self.bulk(tuple(shards.values()))
        if self.bulk_check is not None:
            twins = {name: torch.empty_like(t) for name, t in shards.items()}
            for handle in self.pp.irecv_tensor_dict_static(twins):
                handle.wait()
            self.bulk_check(self.step, shards, twins)
        return []

    def _quarter(self, place: torch.Tensor | None = None) -> hc_quarter.Received:
        """VLLM_V41_HC_QUARTER: the residual's own rows go straight to their room, behind
        what this stage did there before (the bytes arrive in the order of its stream).
        Only the small tensors are gathered. ``place``: another tensor than the room."""
        rows, rank = self.step.rows, self.tp.rank_in_group
        if place is None:
            place = hc_quarter.room().rows(hc_quarter.width(rows))
        shards = {"hidden": place.view(-1)}
        for field in self.schema[1:]:
            shards[field.name] = torch.empty(
                rows * prod(field.tail) // self.tp.world_size, dtype=field.dtype, device=self.device
            )
        for handle in self._fetch(shards):
            handle.wait()
        result = hc_quarter.Received(hidden=place[: hc_quarter.own_rows(rows, rank)])
        for field in self.schema[1:]:
            whole = self.tp.all_gather(shards[field.name], dim=0)
            result[field.name] = whole.reshape(field.shape(self.step))
        return result


class LeanIntermediateTensors(IntermediateTensors):
    """An incoming hand-off awaiting the consumer's actual forward row count."""

    def __init__(self, incoming: PendingReceive) -> None:
        super().__init__({})
        self._incoming: PendingReceive | None = incoming
        self.sender_stopped: bool | None = None

    @property
    def consumed(self) -> bool:
        return self._incoming is None

    def for_rows(
        self, rows: int, place: dict[str, torch.Tensor] | None = None
    ) -> dict[str, torch.Tensor] | prompt_tail_pp.Announced | early_rows.Arriving | read_half.Crossed:
        incoming = self._incoming
        if incoming is None:
            raise RuntimeError(f"{SWITCH}: hand-off receive was already consumed")
        if rows != incoming.step.rows:
            raise RuntimeError(
                f"{SWITCH}: runner rows mismatch at step {incoming.step.ordinal}: "
                f"scheduled {incoming.step.rows}, runner prepared {rows}"
            )
        tensors = incoming.complete(place)
        # Only a header that can say "stopped" says "not stopped".
        if incoming.allow_mirror:
            self.sender_stopped = isinstance(tensors, MirrorOnly)
        self._incoming = None
        if not isinstance(tensors, prompt_tail_pp.Announced | early_rows.Arriving | read_half.Crossed):
            self.tensors = tensors
        return tensors


@dataclass(frozen=True)
class PendingControl:
    buffer: torch.Tensor
    work: dist.Work
    submit_start_ns: int
    submit_end_ns: int


@dataclass(frozen=True)
class PendingSend:
    control: PendingControl
    shards: dict[str, torch.Tensor]
    payload_work: list[Handle]

    def wait(self) -> None:
        self.control.work.wait()
        for handle in self.payload_work:
            handle.wait()


@dataclass(frozen=True)
class PendingEarly:
    control: PendingControl
    kept: list[torch.Tensor]
    moved: Moved
    ordinary: PendingSend | None  # with the same control, which can be waited for once

    def wait(self) -> None:
        self.control.work.wait()
        for handle in (self.moved, *(() if self.ordinary is None else self.ordinary.payload_work)):
            handle.wait()


@dataclass(frozen=True)
class PendingTail:
    control: PendingControl
    send: prompt_tail.Pending

    def wait(self) -> None:
        self.control.work.wait()
        self.send.wait()


@dataclass(frozen=True)
class Ready:
    next_ordinal: int


@dataclass(frozen=True)
class Running:
    ordinal: int


@dataclass(frozen=True)
class Sending:
    next_ordinal: int
    send: PendingSend | PendingTail | PendingEarly
    can_overlap: bool


@dataclass(frozen=True)
class Failed:
    pass


@dataclass(frozen=True)
class Closed:
    pass


class LeanHandoff:
    """Owns one worker's forward PP traffic and pending send lifetime."""

    def __init__(
        self,
        pp: GroupCoordinator,
        tp: GroupCoordinator,
        stage: StagePlan,
        device: torch.device,
        hidden_size: int,
        max_rows: int,
        *,
        options: HandoffOptions = HandoffOptions(),
    ) -> None:
        cuts = {
            2: (((0, 20), (20, 40)),),
            3: (((0, 14), (14, 28), (28, 40)), ((0, 14), (14, 36), (36, 40))),
            5: (((0, 8), (8, 14), (14, 28), (28, 36), (36, 40)),),
        }
        if pp.world_size not in cuts:
            raise ValueError(
                f"{SWITCH}: PP group has {pp.world_size} stages, requires 2, 3 or 5"
            )
        if stage.stages != pp.world_size:
            raise ValueError(
                f"{SWITCH}: stage plan has {stage.stages} stages, "
                f"PP group requires {pp.world_size}"
            )
        if not 0 <= pp.rank_in_group < pp.world_size:
            raise ValueError(
                f"{SWITCH}: PP rank is {pp.rank_in_group}, "
                f"requires 0 through {pp.world_size - 1}"
            )
        if stage.rank != pp.rank_in_group:
            raise ValueError(
                f"{SWITCH}: stage plan rank is {stage.rank}, "
                f"PP group requires rank {pp.rank_in_group}"
            )
        cut = (stage.first, stage.stop)
        known = {layout[pp.rank_in_group] for layout in cuts[pp.world_size]}
        if cut not in known:
            raise ValueError(
                f"{SWITCH}: stage {stage.rank} cut is {cut}, "
                f"requires {' or '.join(map(str, sorted(known)))}"
            )
        if tp.world_size != 4:
            raise ValueError(
                f"{SWITCH}: TP group size is {tp.world_size}, requires 4"
            )
        if pp.use_cpu_custom_send_recv:
            raise ValueError(
                f"{SWITCH}: PP use_cpu_custom_send_recv is "
                f"{pp.use_cpu_custom_send_recv}, requires False"
            )
        if hidden_size <= 0:
            raise ValueError(
                f"{SWITCH}: model hidden width is {hidden_size}, requires at least 1"
            )
        if max_rows <= 0:
            raise ValueError(
                f"{SWITCH}: row budget is {max_rows}, requires at least 1"
            )
        fields = {
            "hidden": TensorField("hidden", (4, hidden_size), torch.float32),
            "pre": TensorField("pre", (4,), torch.float32),
            "kv_rows": TensorField("kv_rows", (KV_ROW_WIDTH,), torch.float16),
            "index_keys": TensorField("index_keys", (INDEX_KEY_WIDTH,), torch.float16),
            "engram_rows": TensorField("engram_rows", (ENGRAM_ROW_WORDS,), torch.int32),
        }
        self.receive_schema = tuple(fields[key] for key in stage.receives)
        self.send_schema = tuple(fields[key] for key in stage.sends)
        if options.skip_residual and stage.stages < 3:
            raise ValueError(f"{SKIP_RESIDUAL}=1 requires PP3 or PP5")
        # A stage that hands on the last KV source's rows stops there on a
        # skipped chunk, whether it owns that source or mirrors it.
        self.send_mirror = options.skip_residual and stage.export_source is not None
        self.receive_mirror = options.skip_residual and stage.mirror_source is not None
        self._mirror_witnessed = False
        if options.gather6 and stage.stages != 3:
            raise ValueError(f"{GATHER6}=1 requires PP3")
        self.send_gather6 = options.gather6 and stage.rank == 1
        self.recv_gather6 = (
            SixRowGather.prepare(self.receive_schema, device)
            if options.gather6 and stage.rank == 2
            else None
        )
        self.gather6_sent = False
        # Two workers on a card (V4.1 in five stages): a hand-off by NCCL took
        # some 48 ms there. None may be left to it: six-row rounds go by
        # PP_HOP6, every other row count by PP_BULK.
        shared = any(seat.shared for seat in worker_seats(pp.world_size, tp.world_size))
        if shared and not (options.hop6 and options.bulk != "0"):
            raise ValueError(
                f"two stages share a card: {HOP6}=1 and {BULK}=1 are required, "
                "NCCL is too slow between such stages"
            )
        if hc_quarter.ON:
            if stage.stages != 2 or options.chunks_apart or prompt_tail_pp.MODE:
                raise ValueError(
                    f"{hc_quarter.KNOB}=1 is for two stages, without {prompt_tail.KNOB} "
                    "and without chunks beside rounds"
                )
            hc_quarter.room()  # a worker without one stops here, not at its first chunk
            logger.info(
                "%s=1 active (stage %d, TP rank %d, steps of %d to %d rows)", hc_quarter.KNOB,
                stage.rank, tp.rank_in_group, hc_quarter.FEWEST, hc_quarter.MOST,
            )
        if options.six_bulk and not shared:
            raise ValueError(f"{SIX_BULK}=1 is for stages that share a card")
        # A six-row round by PP_BULK leaves no kernel waiting on a card the
        # other worker wants; the round's result still returns by PP_HOP6.
        self.six_bulk = options.six_bulk
        self.chunks_apart = options.chunks_apart
        if options.chunks_apart and not (options.hop6 and options.bulk == "1"):
            raise ValueError(
                f"prompt chunks beside rounds need {HOP6}=1 and {BULK}=1, "
                f"got {options.hop6} and {options.bulk}"
            )
        own_roads = shared or options.no_nccl
        self.bulk_rows = 1 if own_roads else 9  # the fewest rows that go by PP_BULK
        self.hop_take: HopTake | None = None
        self.hop_send: HopSend | None = None
        self.early6_take: Early6Take | None = None
        self.early6_send: Early6Send | None = None
        if options.early6:
            self._open_early6(pp, tp, stage, options, device)
        elif options.hop6:
            self._open_hops(pp, tp, stage)
        self.bulk_take: BulkTake | None = None
        self.bulk_send: BulkSend | None = None
        self.bulk_check = BulkCheck() if options.bulk == "check" else None
        if self.bulk_check is not None and prompt_tail_pp.MODE:
            raise ValueError(f"{BULK}=check does not cover {prompt_tail.KNOB}")
        if options.chunks_apart:
            if own_roads:
                self._open_bulk(pp, tp, stage, 8, options.bulk)
        elif options.bulk != "0":
            self._open_bulk(pp, tp, stage, max_rows, options.bulk)
        # VLLM_V41_PP_EARLY: how the model on the first stage hears that its next forward leaves in parts.
        self.bind_early: Callable[[early_rows.Departing | None], None] | None = None
        self._early = options.early
        self.early_take: EarlyTake | None = None
        if options.early != "0":
            self._open_early(tp, stage, hidden_size, options)
        for enabled, keys in (
            (self.send_mirror, stage.sends), (self.receive_mirror, stage.receives)
        ):
            if enabled and keys != ("hidden", "pre", "kv_rows", "index_keys"):
                raise ValueError(f"{SKIP_RESIDUAL}: wrong mirror schema {keys}")
        if self.send_mirror or self.receive_mirror:
            logger.info(
                "%s=1 active (stage %d, TP rank %d)",
                SKIP_RESIDUAL, stage.rank, tp.rank_in_group,
            )
        self.device = device
        self.pp = pp
        self.tp = tp
        self.max_rows = max_rows
        self.control_ahead = options.control_ahead
        self._control_ahead_witnessed = False
        self._receive_timing = (
            HostPhaseBatch(stage.rank, tp.rank_in_group, options.control_ahead, False)
            if options.timing and self.receive_schema else None
        )
        self._send_timing = (
            HostPhaseBatch(stage.rank, tp.rank_in_group, options.control_ahead, True)
            if options.timing and self.send_schema else None
        )
        self.own_quarter, self.let_go = options.own_quarter, options.let_go
        if options.own_quarter and self.send_schema:
            logger.info(
                "%s=1 active (stage %d, TP rank %d)",
                OWN_QUARTER, stage.rank, tp.rank_in_group,
            )
        if options.let_go and self.send_schema:
            logger.info("%s=1 active (stage %d, TP rank %d)", LET_GO, stage.rank, tp.rank_in_group)
        self.run_ahead = options.run_ahead
        # Between a prompt step's start and its forward: how its hand-off
        # leaves. After it: the output that left, and its send.
        self._leave: Callable[[IntermediateTensors], Sending] | None = None
        self._left: tuple[IntermediateTensors, Sending] | None = None
        # VLLM_V41_SHADOW: the hand-off of the round this empty step runs ahead.
        self._shadow: PendingSend | None = None
        if options.run_ahead:
            logger.info(
                "%s=1 active (stage %d, TP rank %d)",
                RUN_AHEAD, stage.rank, tp.rank_in_group,
            )
        # Retained until teardown if the model raises after posting its header.
        self._failed_control: PendingControl | None = None
        self._state: Ready | Running | Sending | Failed | Closed = Ready(0)
        logger.info(
            "%s=1 active (stage %d, TP rank %d)",
            SWITCH,
            pp.rank_in_group,
            tp.rank_in_group,
        )
        if options.control_ahead:
            logger.info(
                "%s=1 active (stage %d, TP rank %d)",
                CONTROL_AHEAD, stage.rank, tp.rank_in_group,
            )
        if options.timing:
            logger.info(
                "%s=1 active (stage %d, TP rank %d)",
                HOSTGAP_TIMING, stage.rank, tp.rank_in_group,
            )

    def _open_hops(
        self, pp: GroupCoordinator, tp: GroupCoordinator, stage: StagePlan
    ) -> None:
        """One hop to the stage before, one to the stage after, in stage order.

        Any number of stages: the ends of a hop find their route themselves.
        """
        me = pp.rank_in_group
        if self.receive_schema:
            names = tuple(field.name for field in self.receive_schema)
            mirror, engram = "kv_rows" in names, "engram_rows" in names
            expected = ("hidden", "pre")
            expected += ("kv_rows", "index_keys") * mirror + ("engram_rows",) * engram
            if names != expected:
                raise ValueError(f"{HOP6}: wrong receive schema {names}")
            seat = worker_seats(pp.world_size, tp.world_size)[
                me * tp.world_size + tp.rank_in_group
            ]
            stream_wait = envs.VLLM_V41_PP_HOP_STREAM_WAIT and seat.shared
            self.hop_take = HopTake(
                tp.rank_in_group, pp.cpu_group, tp.cpu_group, pp.ranks[me - 1],
                mirror, engram, stream_wait,
            )
            if stream_wait:
                logger.info(
                    "%s=1 active (stage %d, TP rank %d)",
                    HOP_STREAM_WAIT, me, tp.rank_in_group,
                )
        if self.send_schema:
            self.hop_send = HopSend(
                tp.rank_in_group, pp.cpu_group, pp.ranks[me + 1],
                "engram_rows" in stage.sends,
            )
        logger.info(
            "%s=1 active (stage %d, TP rank %d, takes %s, sends %s)",
            HOP6, me, tp.rank_in_group,
            *("nothing" if hop is None else "direct" if hop.direct else "by host"
              for hop in (self.hop_take, self.hop_send)),
        )

    def _open_early6(
        self, pp: GroupCoordinator, tp: GroupCoordinator, stage: StagePlan, options: HandoffOptions, device: torch.device
    ) -> None:
        """In place of the hops: one between the two stages. A round's result still returns by PP_HOP6."""
        if stage.stages != 2 or options.chunks_apart or {*stage.sends, *stage.receives} != {"hidden", "pre"}:
            raise ValueError(f"{EARLY6}=1 is for two stages that hand on the residual alone, without chunks beside rounds")
        me = pp.rank_in_group
        if self.send_schema:
            self.early6_send = Early6Send(tp.rank_in_group, pp.cpu_group, pp.ranks[me + 1], device)
        else:
            self.early6_take = Early6Take(tp.rank_in_group, pp.cpu_group, tp.cpu_group, pp.ranks[me - 1], device)
        logger.info("%s=1 active (stage %d, TP rank %d)", EARLY6, me, tp.rank_in_group)

    def _open_bulk(
        self, pp: GroupCoordinator, tp: GroupCoordinator, stage: StagePlan,
        max_rows: int, mode: str,
    ) -> None:
        """In stage order, like the hops. The landing buffer holds the largest
        hand-off of this boundary and is taken now, before anything counts the
        card's free memory."""
        me = pp.rank_in_group
        if self.receive_schema:
            most = [
                max_rows * prod(field.tail) * field.dtype.itemsize // tp.world_size
                for field in self.receive_schema
            ]
            if prompt_tail_pp.MODE:
                tail = prompt_tail.payload_bytes(prompt_tail_pp.MODE)
                most = max(most, [*tail], key=slot_bytes)
            self.bulk_take = BulkTake(pp.cpu_group, pp.ranks[me - 1], most)
        if self.send_schema:
            self.bulk_send = BulkSend(pp.cpu_group, pp.ranks[me + 1])
        logger.info(
            "%s=%s active (stage %d, TP rank %d, landing %d MiB, from the stage before %s, to the next %s)",
            BULK, mode, me, tp.rank_in_group,
            0 if self.bulk_take is None else self.bulk_take.room >> 20,
            *(
                "none" if end is None else "direct" if end.direct else "by the host"
                for end in (self.bulk_take, self.bulk_send)
            ),
        )

    def _open_early(
        self, tp: GroupCoordinator, stage: StagePlan, hidden_size: int, options: HandoffOptions
    ) -> None:
        if stage.stages != 2 or options.chunks_apart or {*stage.sends, *stage.receives} != {"hidden", "pre"}:
            raise ValueError(f"{EARLY}={options.early} is for two stages that hand on the residual alone")
        end = self.bulk_take or self.bulk_send
        assert end is not None
        fields = early_rows.stages(early_rows.MAX_ROWS, 0, hidden_size)
        most = sum(slot_bytes([prod(shape) * dtype.itemsize for shape, dtype in group]) for group in fields)
        if end.direct or most > end.room:
            raise ValueError(f"{EARLY}: {most} bytes, {BULK} holds {end.room} (direct: {end.direct})")
        self._early_width = hidden_size
        if self.bulk_take is not None:
            self.early_take = EarlyTake(self.bulk_take, tp.rank_in_group, hidden_size, options.early == "check")
        logger.info(
            "%s=%s active (stage %d, TP rank %d): steps of %d to %d rows, the outputs of the last %d half layers",
            EARLY, options.early, stage.rank, tp.rank_in_group,
            early_rows.MIN_ROWS, early_rows.MAX_ROWS, early_rows.OUTPUTS,
        )

    def _depart(self, rows: int) -> tuple[early_rows.Departing, PartsOut]:
        """Open a hand-off in parts, just before the forward that makes them."""
        assert self.bulk_send is not None
        if self.bind_early is None:
            raise RuntimeError(f"{EARLY}: no model is bound")
        rank = self.tp.rank_in_group
        fields = early_rows.stages(rows, rank, self._early_width)
        out = self.bulk_send.in_parts(
            [[prod(shape) * dtype.itemsize for shape, dtype in group] for group in fields]
        )
        return early_rows.Departing(rows, rank, self._early_width, out, self._early == "check"), out

    def _post_control(
        self, step: ForwardStep, timed: bool, payload: Payload = Payload.FULL, left: int | None = None
    ) -> PendingControl:
        """``left`` (VLLM_V41_PP_EARLY6): the round's number, if its forward is over already."""
        start = perf_counter_ns() if timed else 0
        number = 0
        if payload is Payload.EARLY6:
            assert self.early6_send is not None
            rounds = self.early6_send.rounds
            number = rounds.tell(rounds.coming() if left is None else left)
        control = step.control(payload, number)
        work = dist.isend(
            control,
            dst=self.pp.ranks[self.pp.rank_in_group + 1],
            group=self.pp.cpu_group,
        )
        return PendingControl(control, work, start, perf_counter_ns() if timed else 0)

    def quarters(
        self, step: ForwardStep, tensors: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """This card's quarter of each outgoing tensor, checked against the schema."""
        expected = tuple(field.name for field in self.send_schema)
        if tuple(tensors) != expected:
            raise RuntimeError(
                f"{SWITCH}: outgoing keys at step {step.ordinal} must be {expected}"
            )
        shards = {}
        for field in self.send_schema:
            tensor = tensors[field.name]
            shape = field.shape(step)
            quarter = field.name == "hidden" and hc_quarter.divided(step.rows)
            if quarter:
                own = hc_quarter.own_rows(step.rows, self.tp.rank_in_group)
                shape = (own, *field.tail)
            if field.name == "hidden" and tensor.ndim == len(shape):
                if tensor.shape[-1] != shape[-1]:
                    raise RuntimeError(
                        f"{SWITCH}: outgoing hidden at step {step.ordinal}: "
                        f"hand-off hidden width {shape[-1]}, "
                        f"model hidden width {tensor.shape[-1]}"
                    )
            if (
                tensor.shape != shape
                or tensor.dtype != field.dtype
                or tensor.device != self.device
                or not tensor.is_contiguous()
            ):
                raise RuntimeError(
                    f"{SWITCH}: outgoing {field.name} violates the tensor schema "
                    f"at step {step.ordinal}, rows {step.rows}"
                )
            if quarter:
                # A copy: the next chunk writes into the room before this one has left.
                padded = tensor.new_empty((hc_quarter.width(step.rows), *field.tail))
                padded[:own].copy_(tensor)
                padded[own:].zero_()  # the last card's, up to three rows
                shards[field.name] = padded.view(-1)
                continue
            shards[field.name] = tensor.view(self.tp.world_size, -1)[
                self.tp.rank_in_group
            ]
        return shards

    def _post_send(
        self,
        step: ForwardStep,
        tensors: dict[str, torch.Tensor],
        control: PendingControl | None,
        timing: HostPhaseBatch | None,
        payload: Payload = Payload.FULL,
    ) -> PendingSend:
        shards = self.quarters(step, tensors)
        if payload is Payload.HOP6:
            if self.hop_send is None:
                raise RuntimeError(f"{HOP6}: unexpected direct hand-off")
            if control is None:
                control = self._post_control(step, timing is not None, payload)
            # One launch on the caller's stream, after the forward that wrote
            # the tensors and before anything that can write them again.
            self.hop_send(HopTensors(**tensors))
            return PendingSend(control, dict(tensors), [])
        if payload is Payload.MIRROR:
            if not self.send_mirror or control is not None:
                raise RuntimeError(f"{SKIP_RESIDUAL}: unexpected skipped hand-off")
            del shards["hidden"]
        elif payload is Payload.GATHER6:
            if not self.send_gather6 or step.rows != 6:
                raise RuntimeError(f"{GATHER6}: unexpected packed hand-off")
            shards = {
                "packed": torch.cat([t.view(torch.int32) for t in shards.values()])
            }
        elif self.own_quarter and step.rows > 8:
            # Until the next chunk leaves, a send keeps what it sends, and a
            # view of a quarter keeps the whole tensor. The copy runs on the
            # caller's stream: behind the forward that wrote the tensors, and
            # before any kernel that is given their memory, since that memory
            # goes to this stream only. The send reads the copy.
            # The residual's quarter of VLLM_V41_HC_QUARTER is a copy already.
            copied = {"hidden"} if payload is Payload.QUARTER else set()
            shards = {k: v if k in copied else v.clone() for k, v in shards.items()}
        if control is None:
            control = self._post_control(step, timing is not None, payload)
        payload_at = perf_counter_ns() if timing is not None else 0
        payload_work: list[Handle] = []
        bulk = self.bulk_send if step.rows >= self.bulk_rows else None
        if bulk is not None:
            payload_work.append(bulk(tuple(shards.values())))
        if bulk is None or self.bulk_check is not None:
            payload_work += self.pp.isend_tensor_dict_static(shards)
        if payload is Payload.GATHER6 and not self.gather6_sent:
            self.gather6_sent = True
            logger.info(
                "%s=1 first packed transfer (step %d, TP rank %d)",
                GATHER6,
                step.ordinal,
                self.tp.rank_in_group,
            )
        if payload is Payload.MIRROR and not self._mirror_witnessed:
            self._mirror_witnessed = True
            logger.info(
                "%s=1 first mirror transfer (step %d, rows %d, TP rank %d)",
                SKIP_RESIDUAL, step.ordinal, step.rows, self.tp.rank_in_group,
            )
        if timing is not None:
            timing.add((
                control.submit_end_ns - control.submit_start_ns,
                payload_at - control.submit_end_ns,
                perf_counter_ns() - payload_at,
            ))
        if self.let_go and bulk is not None and step.rows > 8:
            # A whole chunk's quarter of the residual is 80 MiB, and the next chunk's highest moment comes while this send is kept.
            bulk.let_go(shards.values())
            shards = {}
        return PendingSend(control, shards, payload_work)

    def execute(
        self,
        schedule: SchedulerOutput,
        run_model: _RunModel,
        may_overlap_next: Callable[[int, bool], bool],
    ) -> _OUTPUT:
        previous = self._state
        if isinstance(previous, Failed):
            raise RuntimeError(f"{SWITCH}: hand-off has failed")
        if isinstance(previous, Closed):
            raise RuntimeError(f"{SWITCH}: hand-off is closed")
        if isinstance(previous, Running):
            raise RuntimeError(
                f"{SWITCH}: reentrant execution at step {previous.ordinal}"
            )

        ordinal = previous.next_ordinal
        self._state = Running(ordinal)
        control = None
        try:
            pending = previous if isinstance(previous, Sending) else None
            if pending is not None and not pending.can_overlap:
                pending.send.wait()
                pending = None

            step = ForwardStep.from_schedule(ordinal, schedule, read_half.most_rows(self.max_rows))
            if schedule.v41_begun:
                step = None  # VLLM_V41_SHADOW: run and handed on in the empty step before
            if self.chunks_apart and step is not None and step.rows > 8:
                raise RuntimeError(
                    f"{SWITCH}: {step.rows} rows at step {ordinal} belong to a chunk's hand-off"
                )
            next_ordinal = ordinal + 1
            timed = (
                step is not None
                and (self._send_timing is not None or self._receive_timing is not None)
                and _is_decode(schedule)
            )
            incoming = None
            gather6 = (
                (self.send_gather6 or self.recv_gather6 is not None)
                and step is not None
                and step.rows == 6
                and schedule.v41_concurrent
                and _is_decode(schedule)
            )
            hop6 = (
                (self.hop_send is not None or self.hop_take is not None)
                and not self.six_bulk
                and step is not None
                and step.rows == 6
                and _is_decode(schedule)
            )
            early = (
                self._early != "0"
                and step is not None
                and early_rows.carries(step.rows)
                and not _is_decode(schedule)
            )
            payload = Payload.GATHER6 if gather6 and self.send_gather6 else Payload.FULL
            if hop6 and self.hop_send is not None:
                payload = Payload.HOP6
            # Every six rows, a prompt's last ones too: it is the model's forward that sends them.
            if self.early6_send is not None and step is not None and step.rows == 6:
                payload = Payload.EARLY6
            quarter = step is not None and hc_quarter.divided(step.rows)
            if quarter and self.send_schema:
                payload = Payload.QUARTER
            crosses = step is not None and step.crosses
            if crosses and self.send_schema:
                payload = Payload.CROSSED
            whole = payload  # how an EARLY step leaves when it is also sent the ordinary way
            if early:
                payload = Payload.EARLY
            if step is not None and self.receive_schema:
                incoming = LeanIntermediateTensors(
                    PendingReceive.post(
                        step, self.receive_schema, self.device, self.pp, self.tp,
                        self._receive_timing if timed else None,
                        self.receive_mirror,
                        self.recv_gather6 if gather6 else None,
                        self.hop_take if hop6 else None,
                        *((self.bulk_take, self.bulk_check)
                          if step.rows >= self.bulk_rows else (None, None)),
                        self.early_take if early else None,
                        self.early6_take if step.rows == 6 else None,
                    )
                )
            send_timing = self._send_timing if timed else None
            # A stage that can omit the residual waits for its actual forward on
            # prompt-sized steps. Row count alone never authorizes omission.
            if (
                self.control_ahead
                and step is not None
                and self.send_schema
                and not (self.send_mirror and step.rows > 8)
                and not (prompt_tail_pp.MODE and step.rows == prompt_tail.ROWS)
            ):
                control = self._post_control(step, send_timing is not None, payload)

            departing = parts = None
            if early and self.send_schema:
                departing, parts = self._depart(step.rows)
                self.bind_early(departing)

            def leave(tensors: IntermediateTensors) -> Sending:
                if pending is not None:
                    pending.send.wait()
                overlap = may_overlap_next(step.rows, False)
                if isinstance(tensors, hc_quarter.OwnRows) != (
                    quarter and not isinstance(tensors, early_rows.Departed)
                ):
                    raise RuntimeError(
                        f"{hc_quarter.KNOB}: step {ordinal} of {step.rows} rows was announced as "
                        f"{payload.name} and left the model as {type(tensors).__name__}"
                    )
                if isinstance(tensors, read_half.Crossed) != crosses:
                    raise RuntimeError(
                        f"{read_half.KNOB}: step {ordinal} of {step.rows} rows left the model as {type(tensors).__name__}"
                    )
                if crosses:
                    header = control or self._post_control(step, False, payload)
                    return Sending(next_ordinal, PendingSend(header, {}, []), overlap)
                if departing is not None:
                    header = control or self._post_control(step, False, payload)
                    moved = parts.done()
                    ordinary = None
                    if departing.twice:
                        ordinary = self._post_send(step, tensors.tensors, header, None, whole)
                    elif not isinstance(tensors, early_rows.Departed):
                        raise RuntimeError(f"{EARLY}: step {ordinal} did not leave in parts")
                    if self.let_go:
                        assert self.bulk_send is not None
                        self.bulk_send.let_go(departing.kept)
                        departing.kept.clear()
                    return Sending(next_ordinal, PendingEarly(header, departing.kept, moved, ordinary), overlap)
                if (payload is Payload.EARLY6) != isinstance(tensors, Left):
                    raise RuntimeError(
                        f"{EARLY6}: step {ordinal} of {step.rows} rows was announced as {payload.name} "
                        f"and left the model as {type(tensors).__name__}"
                    )
                if isinstance(tensors, Left):
                    assert control is not None  # with the round's number, before the forward
                    if step.control(payload, tensors.rounds.last or 0).tolist() != control.buffer.tolist():
                        raise RuntimeError(f"{EARLY6}: step {ordinal} left as round {tensors.rounds.last}, not as announced")
                    return Sending(next_ordinal, PendingSend(control, {}, []), overlap)
                if isinstance(tensors, prompt_tail_pp.Outgoing):
                    if control is not None or self.pp.world_size != 2:
                        raise RuntimeError("unexpected PP2 prompt transport")
                    header = self._post_control(step, False, Payload.TAIL)
                    tail = tensors.link.submit(tensors.wire, self.bulk_send)
                    return Sending(next_ordinal, PendingTail(header, tail), overlap)
                form = Payload.MIRROR if isinstance(tensors, SkippedPrompt) else payload
                send = self._post_send(
                    step, tensors.tensors, control, send_timing, form
                )
                return Sending(next_ordinal, send, overlap)

            if (
                self.run_ahead
                and step is not None
                and step.rows > 8
                and self.send_schema
                and not _is_decode(schedule)
            ):
                self._leave = leave
            output = run_model(schedule, incoming)
            self._leave = None
            if departing is not None:
                self.bind_early(None)
            if incoming is not None and not incoming.consumed:
                raise RuntimeError(
                    f"{SWITCH}: step {ordinal} left its receive unconsumed"
                )
            # A sender has posted its early header. The last stage witnesses
            # the peer's header only after the receive was validated and consumed.
            if not self._control_ahead_witnessed and (
                control is not None or (self.control_ahead and incoming is not None)
            ):
                logger.info(
                    "%s=1 first transfer (stage %d, TP rank %d)",
                    CONTROL_AHEAD, self.pp.rank_in_group, self.tp.rank_in_group,
                )
                self._control_ahead_witnessed = True

            if step is not None and self.send_schema:
                if not isinstance(output, IntermediateTensors):
                    raise RuntimeError(
                        f"{SWITCH}: step {ordinal} produced no outgoing tensors"
                    )
                if self._left is None:
                    self._state = leave(output)
                    return None
                sent, self._state = self._left
                if sent is not output:
                    raise RuntimeError(
                        f"{RUN_AHEAD}: step {ordinal} returned not what it sent"
                    )
                self._left = None
                return None

            if isinstance(output, IntermediateTensors):
                raise RuntimeError(
                    f"{SWITCH}: step {ordinal} produced unexpected outgoing tensors"
                )
            shadow, self._shadow = self._shadow, None
            if shadow is not None:
                if pending is not None:
                    pending.send.wait()
                self._state = Sending(next_ordinal, shadow, may_overlap_next(6, False))
                return output
            self._state = (
                Ready(next_ordinal)
                if pending is None
                else Sending(next_ordinal, pending.send, pending.can_overlap)
            )
            return output
        except BaseException:
            self._failed_control = control
            self._state = Failed()
            raise

    # -- VLLM_V41_SHADOW (v41_shadow.py): inside an empty step --------------------
    def _shadow_step(self, round_before: SchedulerOutput) -> ForwardStep:
        """The round that runs ahead travels as this empty step's hand-off. It is
        announced as the round it follows: both boards were sent that one."""
        if not isinstance(self._state, Running) or self._shadow is not None:
            raise RuntimeError(f"{SWITCH}: a round run ahead in state {self._state}")
        step = ForwardStep.from_schedule(self._state.ordinal, round_before, self.max_rows)
        assert step is not None
        return step

    def shadow_send(self, round_before: SchedulerOutput, output: IntermediateTensors) -> None:
        """The first board, behind the forward."""
        step = self._shadow_step(round_before)
        if (self.early6_send is None) == isinstance(output, Left):
            raise RuntimeError(f"{EARLY6}: a round run ahead left the model as {type(output).__name__}")
        if isinstance(output, Left):
            assert output.rounds.last is not None
            self._shadow = PendingSend(
                self._post_control(step, False, Payload.EARLY6, output.rounds.last), {}, []
            )
        else:
            self._shadow = self._post_send(step, output.tensors, None, None, Payload.HOP6)

    def shadow_take(
        self, round_before: SchedulerOutput, wanted: bool, place: dict[str, torch.Tensor] | None = None
    ) -> dict[str, torch.Tensor] | None:
        """The last board, when it knows whether the round will be used. One that
        is not leaves its landing slot unread: the next hand-off has another.
        ``place``: the runner's input buffers, in which VLLM_V41_PP_EARLY6 makes the residual."""
        step, hop, early6 = self._shadow_step(round_before), self.hop_take, self.early6_take
        if hop is None and early6 is None:
            raise RuntimeError(f"{HOP6}: this stage takes no hand-off")
        incoming = PendingReceive.post(
            step, self.receive_schema, self.device, self.pp, self.tp, None, hop=hop, early6=early6
        )
        if wanted:
            tensors = incoming.complete(place)
            assert isinstance(tensors, dict)
            return tensors
        incoming.work.wait()
        if hop is None:
            step.check_number(incoming.control)  # a number that no graph is told of does no harm
            return None
        step.check_control(incoming.control, hop6=True)
        hop.turns.next()
        return None

    def forward_launched(self, output: IntermediateTensors) -> None:
        """The runner, right after an eager forward: a prompt step's hand-off
        leaves now, before the stage's own bookkeeping. Nothing after the
        forward writes what it sends.
        """
        leave, self._leave = self._leave, None
        if leave is not None:
            self._left = output, leave(output)

    def close(self) -> None:
        previous = self._state
        if isinstance(previous, Running):
            raise RuntimeError(f"{SWITCH}: cannot close during step {previous.ordinal}")
        self._state = Closed()
        if isinstance(previous, Sending):
            previous.send.wait()
