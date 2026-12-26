# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the PP3 (and five-stage) hand-off on 12 (20) CPU ranks, with the production coordinators.

The arithmetic pattern spans all four shards. It tests order, boundaries and
bit preservation independently of a model, including NaNs and signed zeros.
Model execution and device timings are separate checks.
"""

import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm import envs
from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.models.deepseek_v41.contract import stage_plans
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched import v41_multi_seq
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.v41_store_files import FINGERPRINT_EXCLUDED
from vllm.v1.worker.gpu import v41_bulk as bulk
from vllm.v1.worker.gpu import v41_hop
from vllm.v1.worker.gpu import v41_pp_handoff as wire

pytestmark = pytest.mark.cpu_test
SKIP = "VLLM_V41_PP_SKIP_RESIDUAL"
MID = "VLLM_V41_PP_MID_PREFILL_SKIP"
GATHER = "VLLM_V41_PP_GATHER6"
HOP = "VLLM_V41_PP_HOP6"
RUN = "VLLM_V41_PP_RUN_AHEAD"
CPU = torch.device("cpu")


PP2 = (0, 20)
PP3 = (0, 14, 28)
PP5 = (0, 8, 14, 28, 36)
CUT5 = "8,6,14,8,4"


def fields(
    rows: int, stamp: int, mirror: bool, engram: bool = False
) -> dict[str, torch.Tensor]:
    def words(n: int, dtype: torch.dtype) -> torch.Tensor:
        # Sign, fraction and exponent bits depend on the row and column.
        bits = torch.int32 if dtype == torch.float32 else torch.int16
        raw = torch.arange(rows * n, dtype=torch.int32)
        return raw.mul_(65537).add_(stamp).to(bits).view(dtype).view(rows, n)

    result = {
        "hidden": words(4 * 5120, torch.float32).view(rows, 4, 5120),
        "pre": words(4, torch.float32),
    }
    if mirror:
        result.update(
            kv_rows=words(512, torch.float16), index_keys=words(128, torch.float16)
        )
    if engram:
        result["engram_rows"] = words(864, torch.float32).view(torch.int32)
    return result


class CpuHop:
    """The two ends of a direct hand-off without cards: a quarter to the
    partner, the four quarters gathered on the receiving board. The kernels
    themselves are tested on the cards, against NCCL.
    """

    calls = 0
    direct = False

    def __init__(self, tp, peer: int, mirror: bool, engram: bool) -> None:
        self.tp, self.peer, self.mirror, self.engram = tp, peer, mirror, engram


class CpuSend(CpuHop):
    def __call__(self, tensors: wire.HopTensors) -> None:
        self.calls += 1
        sent = {k: v for k, v in vars(tensors).items() if v is not None}
        assert set(sent) == set(fields(6, 0, self.mirror, self.engram))
        for whole in sent.values():
            whole = whole.view(torch.uint8).reshape(4, -1)
            dist.send(whole[self.tp.rank_in_group].clone(), self.peer)


class CpuTake(CpuHop):
    def __call__(self) -> wire.HopTensors:
        self.calls += 1
        got = {k: v.clone() for k, v in fields(6, 0, self.mirror, self.engram).items()}
        for whole in got.values():
            parts = whole.view(torch.uint8).reshape(4, -1)
            mine = torch.empty_like(parts[0])
            dist.recv(mine, self.peer)
            dist.all_gather(list(parts), mine, group=self.tp.cpu_group)
        return wire.HopTensors(**got)


class CpuBulk:
    """The two ends of a copy-engine hand-off without cards, cut as on the
    cards. The order of the real one is tested in test_v41_bulk.py.
    """

    def __init__(self, peer: int, most: list[int] | None = None) -> None:
        self.peer, self.most, self.calls = peer, most, []
        self.room, self.direct = 0 if most is None else bulk.slot_bytes(most), False
        self.landing = torch.empty(self.room, dtype=torch.uint8)

    def __call__(self, tensors: tuple[torch.Tensor, ...]) -> object:
        whole = [t.view(torch.uint8) for t in tensors]
        sizes = [t.numel() for t in whole]
        self.calls.append(sizes)
        for part in bulk.cut(sizes):
            for p in part:
                span = whole[p.field][p.start : p.start + p.count]
                if self.most is None:
                    dist.send(span.clone(), self.peer)
                else:
                    assert p.place + p.count <= self.landing.numel()
                    dist.recv(self.landing[p.place : p.place + p.count], self.peer)
                    span.copy_(self.landing[p.place : p.place + p.count])
        return SimpleNamespace(wait=lambda: None)


def rail(
    rank: int, store: str, skip: bool, ahead: bool, gather: bool, hop: bool = False,
    run: bool = False, by_engine: str = "0", starts: tuple[int, ...] = PP3,
    six: bool = False, stream_wait: bool = False, no_nccl: bool = False,
) -> None:
    # Set here, not by the caller: the fork server keeps the environment of the
    # first test that started it, and hands it to every later one.
    os.environ[wire.HOP_STREAM_WAIT] = str(int(stream_wait))
    os.environ[wire.NO_NCCL] = str(int(no_nccl))
    torch.set_num_threads(1)
    world = 4 * len(starts)
    dist.init_process_group("gloo", init_method=store, world_size=world, rank=rank)
    pp = GroupCoordinator(
        [list(range(i, world, 4)) for i in range(4)], rank, "gloo", False
    )
    tp = GroupCoordinator(
        [list(range(i, i + 4)) for i in range(0, world, 4)], rank, "gloo", False
    )
    # The compiled all-gather wrapper is registered only for CUDA. Use the
    # same coordinator through its process-group backend on these CPU ranks.
    tp.use_custom_op_call = False
    tp.device_communicator = DeviceCommunicatorBase(
        tp.cpu_group, CPU, tp.device_group, tp.unique_name
    )
    config = SimpleNamespace(
        num_hidden_layers=40,
        hidden_size=5120,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        engram_layer_ids=[1, 14],
        compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
    )
    shared = starts == PP5
    if shared:
        os.environ["VLLM_V41_PP_DIAGNOSTIC_LAYOUT"] = "1"
        os.environ["VLLM_PP_LAYER_PARTITION"] = CUT5
    stage = stage_plans(config, starts)[pp.rank_in_group]
    takes, gives = stage.mirror_source is not None, stage.export_source is not None
    rows_in, rows_out = ("engram_rows" in keys for keys in (stage.receives, stage.sends))
    os.environ[SKIP] = str(int(skip))
    os.environ[GATHER] = str(int(gather))
    os.environ[HOP] = str(int(hop))
    os.environ[RUN] = str(int(run))
    os.environ[wire.BULK] = by_engine
    os.environ[wire.SIX_BULK] = str(int(six))
    os.environ[MID] = "1"
    os.environ[wire.CONTROL_AHEAD] = str(int(ahead))
    options = wire.handoff_options(True)
    last = stage.is_last
    arrived = dist.distributed_c10d._get_default_store()

    def launched(i: int, out: IntermediateTensors) -> IntermediateTensors:
        # As the runner calls it. A prompt step's hand-off must reach the next
        # stage while this one is still at its bookkeeping: wait for its word.
        if run:
            handoff.forward_launched(out)
            rows = out.tensors["pre"].shape[0]
            assert (handoff._left is not None) == (rows > 8)
            if rows > 8:
                arrived.wait([f"{i}/{rank + 4}"], timedelta(seconds=60))
        return out

    def hop_take(_r, _pp, _tp, peer, mirror, engram, stream_wait) -> CpuTake:
        # Only where another worker shares the card, and only when asked.
        asked = os.environ.get(wire.HOP_STREAM_WAIT, "0") == "1"
        assert stream_wait == (asked and shared and rank // 4 != 2)
        return CpuTake(tp, peer, mirror, engram)

    wire.HopTake = hop_take
    wire.HopSend = lambda _r, _pp, peer, engram: CpuSend(tp, peer, gives, engram)
    wire.BulkTake = lambda _pp, peer, most: CpuBulk(peer, most)
    wire.BulkSend = lambda _pp, peer: CpuBulk(peer)
    handoff = wire.LeanHandoff(pp, tp, stage, CPU, 5120, 4092, options=options)
    by_nccl: list[int] = []  # payloads that took the ordinary route between stages
    for name in ("isend_tensor_dict_static", "irecv_tensor_dict_static"):
        plain = getattr(pp, name)
        setattr(pp, name, lambda t, plain=plain: (by_nccl.append(len(t)), plain(t))[1])
    pattern = [
        (6, False),
        (0, False),
        (9, True),
        (9, False),
        (6, False),
        (1024, False),
        (4092, True),
        (6, False),
        (8, False),
        (1, False),
    ]
    prompt = len(pattern)  # a six-row step that is a prompt's end, not a round
    if no_nccl:
        pattern += [(6, False), (2, False), (7, False), (3, False), (5, False), (4, False)]

    def transfer(i: int, rows: int, stopped: bool) -> None:
        call = SchedulerOutput.make_empty()
        if rows:
            request = str(i % 4)
            call.v41_concurrent = i > 0
            call.scheduled_cached_reqs.req_ids = [request]
            call.scheduled_cached_reqs.num_output_tokens = [int(rows <= 6 and i != prompt)]
            call.num_scheduled_tokens = {request: rows}
            call.total_num_scheduled_tokens = rows
            call.v41_slots = {request: i % 4}

        def forward(
            schedule: SchedulerOutput, incoming: IntermediateTensors | None
        ) -> IntermediateTensors | None:
            assert schedule is call
            if not rows:
                assert incoming is None
                return None
            if stage.is_first:
                assert incoming is None
                return launched(i, IntermediateTensors(fields(rows, i, False, rows_out)))
            assert isinstance(incoming, wire.LeanIntermediateTensors)
            assert incoming.sender_stopped is None
            received = incoming.for_rows(rows)
            arrived.set(f"{i}/{rank}", "here")
            # Only the header of a stage that may stop says whether it did.
            says = stopped if takes and skip else None
            assert incoming.sender_stopped is says
            expected = fields(rows, i + stage.rank - 1, takes, rows_in)
            assert set(received) == set(expected)
            if takes and stopped:
                expected["pre"].fill_(float("nan"))
                if skip:
                    assert torch.isnan(received["hidden"]).all()
                    expected.pop("hidden")
            for key, x in expected.items():
                y = received[key]
                assert x.dtype == y.dtype and x.shape == y.shape
                assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))
            if last:
                return None
            sent = fields(rows, i + stage.rank, gives, rows_out)
            if gives and stopped:
                sent["pre"].fill_(float("nan"))
                if skip:
                    return launched(i, wire.SkippedPrompt(sent))
            return launched(i, IntermediateTensors(sent))

        handoff.execute(call, forward, lambda n, _: stage.is_first and n > 8)

    for i, (rows, stopped) in enumerate(pattern):
        transfer(i, rows, stopped)
        if stage.rank == 1:
            assert handoff.gather6_sent == (gather and i >= 4)
    ends = [handoff.hop_take, handoff.hop_send]
    if hop:
        # Every boundary, also the one that carries Engram rows.
        assert [e is not None for e in ends] == [stage.rank > 0, not last]
        assert [e.engram for e in ends if e] == [
            m for e, m in zip(ends, (rows_in, rows_out)) if e
        ]
        assert [e.mirror for e in ends if e] == [
            m for e, m in zip(ends, (takes, gives)) if e
        ]
        # Every six-row decode step went this way, and nothing else did.
        assert all(e.calls == (0 if six else 3) for e in ends if e)
    else:
        assert ends == [None, None]
    engines = [handoff.bulk_take, handoff.bulk_send]
    if by_engine == "0":
        assert engines == [None, None]
    else:
        assert [e is not None for e in engines] == [stage.rank > 0, not last]
        for end, second, engram in zip(
            engines, (takes, gives), (rows_in, rows_out), strict=True
        ):
            if end is None:
                continue
            # The four prompt steps went this way, and nothing else did; where
            # stages share cards or have no NCCL, every step without a hop. A
            # stage that stopped sends its KV rows and the witness only.
            want = []
            for i, (rows, stopped) in enumerate(pattern):
                small = (shared or no_nccl) and 0 < rows <= 8 and (rows != 6 or i == prompt)
                if rows > 8 or small or six and rows == 6:
                    sizes = [rows * 4 * 5120, rows * 4] + [rows * 256, rows * 64] * second
                    sizes += [rows * 864] * engram
                    want.append(sizes[1:] if second and skip and stopped else sizes)
            assert end.calls == want
        if engines[0] is not None:
            assert (handoff.bulk_check.compared == len(engines[0].calls)) if by_engine == "check" else handoff.bulk_check is None
    if (shared or no_nccl) and by_engine == "1":
        assert by_nccl == []  # NCCL is slow between processes that share cards
    elif by_engine == "1" and hop:
        assert by_nccl == [len(d) for d in (stage.receives, stage.sends) if d] * 2  # the steps of 8 rows and of 1
    handoff.close()
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize(
    ("skip", "ahead", "gather", "hop", "run", "by_engine"),
    [
        (False, True, False, False, False, "0"),
        (True, True, False, False, False, "0"),
        (True, False, False, False, False, "0"),
        (True, True, True, False, False, "0"),
        (True, False, True, False, False, "0"),
        (True, True, False, True, False, "0"),
        (True, False, False, True, False, "0"),
        (False, True, False, False, True, "0"),
        (True, True, False, True, True, "0"),
        (True, False, False, False, True, "0"),
        (True, True, False, True, True, "1"),
        (False, True, False, False, False, "1"),
        (True, False, False, True, True, "check"),
    ],
)
def test_pp3(
    tmp_path: Path, skip: bool, ahead: bool, gather: bool, hop: bool, run: bool,
    by_engine: str,
) -> None:
    mp.start_processes(
        rail,
        args=((tmp_path / "store").as_uri(), skip, ahead, gather, hop, run, by_engine),
        nprocs=12,
        start_method="forkserver",
    )


@pytest.mark.parametrize(
    ("skip", "ahead", "run", "by_engine", "six"),
    [
        (False, True, False, "check", False),
        (True, False, False, "1", False),
        (True, True, False, "1", False),
        (True, True, True, "1", False),
        (True, True, True, "1", True),
        (True, False, False, "check", True),
    ],
)
def test_five_stages(
    tmp_path: Path, skip: bool, ahead: bool,
    run: bool, by_engine: str, six: bool,
) -> None:
    waits = run and not six  # one of the six cases
    mp.start_processes(
        rail,
        args=((tmp_path / "store").as_uri(), skip, ahead, False, True, run, by_engine, PP5, six, waits),
        nprocs=20,
        start_method="forkserver",
    )


@pytest.mark.parametrize(
    ("starts", "run", "no_nccl"),
    [(PP2, True, True), (PP2, False, True), (PP2, True, False), (PP3, True, True)],
)
def test_no_nccl_between_boards(tmp_path: Path, starts: tuple[int, ...], run: bool, no_nccl: bool) -> None:
    mp.start_processes(
        rail,
        args=((tmp_path / "store").as_uri(), False, True, False, True, run, "1", starts, False, False, no_nccl),
        nprocs=4 * len(starts),
        start_method="forkserver",
    )


def test_no_nccl_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    name = wire.NO_NCCL
    for other, value in ((name, "0"), (HOP, "1"), (wire.BULK, "1"), (GATHER, "0")):
        monkeypatch.setenv(other, value)
    assert not wire.handoff_options(True).no_nccl
    monkeypatch.setenv(name, "2")
    with pytest.raises(ValueError, match=name):
        wire.handoff_options(True)
    monkeypatch.setenv(name, "1")
    assert wire.handoff_options(True).no_nccl
    with pytest.raises(ValueError, match=f"{name} requires"):
        wire.handoff_options(False)
    # "check" compares with NCCL's hand-off, and without a hop NCCL carries the rounds.
    for other, value in ((wire.BULK, "check"), (wire.BULK, "0"), (HOP, "0")):
        kept = os.environ[other]
        monkeypatch.setenv(other, value)
        with pytest.raises(ValueError, match=f"{name}=1 leaves every hand-off"):
            wire.handoff_options(True)
        monkeypatch.setenv(other, kept)
    monkeypatch.setattr(wire.prompt_tail_pp, "MODE", 2)
    with pytest.raises(ValueError, match="PROMPT_TAIL 2"):
        wire.handoff_options(True)
    assert name not in envs.compile_factors()
    assert name not in FINGERPRINT_EXCLUDED


@pytest.mark.parametrize(("hop", "by_engine"), [(False, "0"), (True, "0"), (False, "1")])
def test_shared_cards_refuse_nccl(
    monkeypatch: pytest.MonkeyPatch, hop: bool, by_engine: str
) -> None:
    """Two stages on a card: no hand-off may be left to NCCL, and the start says so."""
    monkeypatch.setenv("VLLM_V41_PP_DIAGNOSTIC_LAYOUT", "1")
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", CUT5)
    pp = SimpleNamespace(world_size=5, rank_in_group=0, use_cpu_custom_send_recv=False)
    stage = SimpleNamespace(
        stages=5, rank=0, first=0, stop=8, receives=(), export_source=None,
        mirror_source=None, sends=("hidden", "pre", "engram_rows"),
    )
    options = wire.HandoffOptions(hop6=hop, bulk=by_engine)
    with pytest.raises(ValueError, match=f"{HOP}=1 and {wire.BULK}=1"):
        wire.LeanHandoff(
            pp, SimpleNamespace(world_size=4, rank_in_group=0), stage, CPU, 5120, 4092,
            options=options,
        )


def test_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(GATHER, raising=False)
    monkeypatch.delenv(SKIP, raising=False)
    assert not wire.handoff_options(True).gather6
    monkeypatch.setenv(GATHER, "bad")
    with pytest.raises(ValueError, match=GATHER):
        wire.handoff_options(True)
    monkeypatch.setenv(GATHER, "1")
    with pytest.raises(ValueError, match=GATHER):
        wire.handoff_options(False)
    monkeypatch.delenv(GATHER)
    assert not wire.handoff_options(True).skip_residual
    monkeypatch.setenv(SKIP, "invalid")
    with pytest.raises(ValueError, match=SKIP):
        wire.handoff_options(True)
    monkeypatch.setenv(SKIP, "1")
    monkeypatch.setenv(MID, "0")
    with pytest.raises(ValueError, match=MID):
        wire.handoff_options(True)
    monkeypatch.setenv(MID, "1")
    with pytest.raises(ValueError, match=SKIP):
        wire.handoff_options(False)


def test_hop6_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(GATHER, raising=False)
    monkeypatch.delenv(HOP, raising=False)
    assert not wire.handoff_options(True).hop6
    monkeypatch.setenv(HOP, "2")
    with pytest.raises(ValueError, match=HOP):
        wire.handoff_options(True)
    monkeypatch.setenv(HOP, "1")
    assert wire.handoff_options(True).hop6
    with pytest.raises(ValueError, match=HOP):
        wire.handoff_options(False)
    monkeypatch.setenv(GATHER, "1")
    with pytest.raises(ValueError, match="replaces"):
        wire.handoff_options(True)
    assert HOP not in envs.compile_factors()
    assert HOP not in FINGERPRINT_EXCLUDED


def test_six_bulk_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    name = "VLLM_V41_PP_SIX_BULK"
    monkeypatch.delenv(name, raising=False)
    assert not wire.handoff_options(True).six_bulk
    monkeypatch.setenv(name, "2")
    with pytest.raises(ValueError, match=name):
        wire.handoff_options(True)
    monkeypatch.setenv(name, "1")
    assert wire.handoff_options(True).six_bulk
    with pytest.raises(ValueError, match=name):
        wire.handoff_options(False)
    assert name not in envs.compile_factors()
    assert name not in FINGERPRINT_EXCLUDED
    # One worker a card: refused, the hop is the faster road there.
    stage = SimpleNamespace(
        stages=3, rank=0, first=0, stop=14, receives=(), export_source=None,
        mirror_source=None, sends=("hidden", "pre"),
    )
    pp = SimpleNamespace(world_size=3, rank_in_group=0, use_cpu_custom_send_recv=False)
    with pytest.raises(ValueError, match=name):
        wire.LeanHandoff(
            pp, SimpleNamespace(world_size=4, rank_in_group=0), stage, CPU, 5120, 4092,
            options=wire.HandoffOptions(hop6=True, bulk="1", six_bulk=True),
        )


def test_stream_wait_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(HOP, "0")
    monkeypatch.setenv(wire.HOP_STREAM_WAIT, "1")
    with pytest.raises(ValueError, match="requires"):
        wire.handoff_options(True)
    monkeypatch.setenv(HOP, "1")
    assert wire.handoff_options(True).hop6
    monkeypatch.setenv(wire.SIX_BULK, "1")
    with pytest.raises(ValueError, match="one of them"):
        wire.handoff_options(True)
    monkeypatch.delenv(wire.SIX_BULK)
    assert wire.HOP_STREAM_WAIT not in envs.compile_factors()


def test_stream_wait_looks_at_the_flag_the_sender_raises() -> None:
    """A slot of v41lk23_hop.cu: 33 tiles of 4,096 bytes, 34 words of flags, 30 words of padding."""
    tiles, slot = 33, 33 * 4096 + 34 * 4 + 30 * 4
    assert v41_hop.slot_layout(tiles, slot)
    assert not v41_hop.slot_layout(tiles, slot + 128)
    take = object.__new__(v41_hop.HopTake)
    take.landing, take.lib = 1 << 40, SimpleNamespace(landing=slot, tiles=tiles)
    take.turns = v41_hop._Turns(torch.zeros(1, dtype=torch.int32), [])
    for number in range(1, 20):
        assert take.turns.next() == number
        assert take.flag(0) == (1 << 40) + number % 8 * slot + tiles * 4096


def test_run_ahead_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RUN, raising=False)
    assert not wire.handoff_options(True).run_ahead
    monkeypatch.setenv(RUN, "yes")
    with pytest.raises(ValueError, match=RUN):
        wire.handoff_options(True)
    monkeypatch.setenv(RUN, "1")
    assert wire.handoff_options(True).run_ahead
    with pytest.raises(ValueError, match=RUN):
        wire.handoff_options(False)
    assert RUN not in envs.compile_factors()


def test_peer_refusal() -> None:
    step = wire.ForwardStep(14, 4092, -17)
    header = step.control(wire.Payload.MIRROR)
    assert header.shape == (3,) and header.dtype == torch.int64
    with pytest.raises(RuntimeError, match="rows|payload"):
        step.check_control(header)
    assert step.check_control(header, allow_mirror=True) is wire.Payload.MIRROR
    for index in range(3):
        damaged = header.clone()
        damaged[index] ^= 1
        with pytest.raises(RuntimeError):
            step.check_control(damaged, allow_mirror=True)
    with pytest.raises(RuntimeError):
        wire.ForwardStep(14, 6, -17).control(wire.Payload.MIRROR)


@pytest.mark.parametrize("align", ["0", "1"])
@pytest.mark.parametrize("pack", ["0", "1"])
def test_concurrency_switches(
    monkeypatch: pytest.MonkeyPatch, align: str, pack: str
) -> None:
    bursts = "VLLM_V41_PP_ALIGN_BURSTS"
    monkeypatch.setenv(bursts, align)
    monkeypatch.setenv(GATHER, pack)
    assert envs.is_set(bursts) and envs.is_set(GATHER)
    assert v41_multi_seq.align_bursts_requested() == (align == "1")
    assert wire.handoff_options(True).gather6 == (pack == "1")
    # Both decisions are made outside the model graph. Continue to
    # fingerprint saved conversations under the complete switch set.
    assert {bursts, GATHER}.isdisjoint(envs.compile_factors())
    assert {bursts, GATHER}.isdisjoint(FINGERPRINT_EXCLUDED)


def test_hop6_peer_refusal() -> None:
    step = wire.ForwardStep(14, 6, -17)
    header = step.control(wire.Payload.HOP6)
    assert step.check_control(header, hop6=True) is wire.Payload.HOP6
    with pytest.raises(RuntimeError):
        step.check_control(header, allow_mirror=True)
    with pytest.raises(RuntimeError):
        step.check_control(step.control(), hop6=True)
    with pytest.raises(RuntimeError):
        wire.ForwardStep(14, 7, -17).control(wire.Payload.HOP6)


def test_gather6_peer_refusal() -> None:
    step = wire.ForwardStep(14, 6, -17)
    header = step.control(wire.Payload.GATHER6)
    assert step.check_control(header, gather6=True) is wire.Payload.GATHER6
    with pytest.raises(RuntimeError):
        step.check_control(header, allow_mirror=True)
    with pytest.raises(RuntimeError):
        step.check_control(step.control(), gather6=True)
    for index in range(3):
        damaged = header.clone()
        damaged[index] ^= 1
        with pytest.raises(RuntimeError):
            step.check_control(damaged, gather6=True)
    with pytest.raises(RuntimeError):
        wire.ForwardStep(14, 5, -17).control(wire.Payload.GATHER6)


def test_hop_route_follows_the_pci_tree() -> None:
    """Three boards of a host as sysfs shows them:
    X and Y below one root port, P below another. Every order of stages takes
    its routes from this, a card with itself goes through host memory.
    """
    from vllm.v1.worker.gpu.v41_hop import one_switch

    pex = "/sys/devices/pci0000:60/0000:60:03.1/0000:61:00.0/0000:62:00.0/"
    pex2 = pex.replace("62:00.0", "62:08.0")
    plx = "/sys/devices/pci0000:60/0000:60:01.1/0000:80:00.0/0000:81:08.0/"
    x = pex + "0000:63:00.0/0000:64:10.0/0000:65:00.0"
    y = pex2 + "0000:6a:00.0/0000:6b:18.0/0000:6c:00.0"
    p = plx + "0000:82:00.0/0000:83:00.0/0000:84:00.0"
    other_host_bridge = x.replace("pci0000:60/", "pci0000:40/")
    assert one_switch(x, y) and one_switch(y, x)
    for a, b in ((x, p), (p, x), (y, p), (p, y), (x, x), (x, other_host_bridge)):
        assert not one_switch(a, b)


def test_bulk_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(wire.BULK, raising=False)
    assert wire.handoff_options(True).bulk == "0"
    for value in ("1", "check"):
        monkeypatch.setenv(wire.BULK, value)
        assert wire.handoff_options(True).bulk == value
        with pytest.raises(ValueError, match=wire.BULK):
            wire.handoff_options(False)
    monkeypatch.setenv(wire.BULK, "yes")
    with pytest.raises(ValueError, match=wire.BULK):
        wire.handoff_options(True)


def test_bulk_check_names_the_tensor() -> None:
    step = wire.ForwardStep(3, 9, 0)
    check = wire.BulkCheck()
    nan = {"pre": torch.full((9, 4), float("nan"))}
    check(step, nan, {"pre": nan["pre"].clone()})
    other = nan["pre"].clone()
    other.view(torch.int32)[8, 3] ^= 1
    with pytest.raises(RuntimeError, match="step 3, 9 rows: {'pre': 1}"):
        check(step, nan, {"pre": other})
