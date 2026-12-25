# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the PP3 hand-off on 12 CPU ranks, with the production coordinators.

The arithmetic pattern spans all four shards. It tests order, boundaries and
bit preservation independently of a model, including NaNs and signed zeros.
Model execution and device timings are separate checks.
"""

import os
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
from vllm.v1.worker.gpu import v41_pp_handoff as wire

pytestmark = pytest.mark.cpu_test
SKIP = "VLLM_V41_PP_SKIP_RESIDUAL"
MID = "VLLM_V41_PP_MID_PREFILL_SKIP"
GATHER = "VLLM_V41_PP_GATHER6"
CPU = torch.device("cpu")


def fields(rows: int, stamp: int, mirror: bool) -> dict[str, torch.Tensor]:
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
    return result


def rail(rank: int, store: str, skip: bool, ahead: bool, gather: bool) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, world_size=12, rank=rank)
    pp = GroupCoordinator(
        [list(range(i, 12, 4)) for i in range(4)], rank, "gloo", False
    )
    tp = GroupCoordinator(
        [list(range(i, i + 4)) for i in (0, 4, 8)], rank, "gloo", False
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
    stage = stage_plans(config, (0, 14, 28))[pp.rank_in_group]
    os.environ[SKIP] = str(int(skip))
    os.environ[GATHER] = str(int(gather))
    os.environ[MID] = "1"
    os.environ[wire.CONTROL_AHEAD] = str(int(ahead))
    options = wire.handoff_options(True)
    handoff = wire.LeanHandoff(pp, tp, stage, CPU, 5120, 4092, options=options)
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

    def transfer(i: int, rows: int, stopped: bool) -> None:
        call = SchedulerOutput.make_empty()
        if rows:
            request = str(i % 4)
            call.v41_concurrent = i > 0
            call.scheduled_cached_reqs.req_ids = [request]
            call.scheduled_cached_reqs.num_output_tokens = [int(rows <= 6)]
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
                return IntermediateTensors(fields(rows, i, False))
            assert isinstance(incoming, wire.LeanIntermediateTensors)
            received = incoming.for_rows(rows)
            expected = fields(rows, i + 1 if stage.is_last else i, stage.is_last)
            assert set(received) == set(expected)
            if stage.is_last and stopped:
                expected["pre"].fill_(float("nan"))
                if skip:
                    assert torch.isnan(received["hidden"]).all()
                    expected.pop("hidden")
            for key, x in expected.items():
                y = received[key]
                assert x.dtype == y.dtype and x.shape == y.shape
                assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))
            if stage.is_last:
                return None
            sent = fields(rows, i + 1, True)
            if stopped:
                sent["pre"].fill_(float("nan"))
                if skip:
                    return wire.SkippedPrompt(sent)
            return IntermediateTensors(sent)

        handoff.execute(call, forward, lambda n, _: stage.is_first and n > 8)

    for i, (rows, stopped) in enumerate(pattern):
        transfer(i, rows, stopped)
        if stage.rank == 1:
            assert handoff.gather6_sent == (gather and i >= 4)
    handoff.close()
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize(
    ("skip", "ahead", "gather"),
    [
        (False, True, False),
        (True, True, False),
        (True, False, False),
        (True, True, True),
        (True, False, True),
    ],
)
def test_pp3(tmp_path: Path, skip: bool, ahead: bool, gather: bool) -> None:
    mp.start_processes(
        rail,
        args=((tmp_path / "store").as_uri(), skip, ahead, gather),
        nprocs=12,
        start_method="forkserver",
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
