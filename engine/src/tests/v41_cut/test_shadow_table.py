# SPDX-License-Identifier: Apache-2.0
"""The scheduler's tables (CutStats) by hand-computed cases, through the real Scheduler, and on
/metrics."""

import numpy as np
import pytest

from vllm.v1.core.sched.dspark_cut_stats import CutReport, CutStats
from vllm.v1.worker.gpu.spec_decode.dspark.cut import SHADOW_RULES, CutMode


def test_table_by_hand():
    s = CutStats(CutMode.SHADOW, 5)
    s.receive(CutReport(lengths={"a": (2, 3, 1, 5, 5, 4), "b": (0, 0, 0, 1, 1, 1)}))
    s.observe("a", 5, 4)  # cut at 2 would have lost 2 accepted drafts under fork@0.2
    s.observe("b", 5, 0)
    s.observe("c", 5, 3)  # no lengths: unpaired, shown on /metrics
    s.receive(CutReport(lengths={"a": (5, 2, 4, 1, 5, 3)}))
    s.observe("a", 3, 3)  # trimmed to 3 drafts: cut min(L, 3)
    s.observe("a", 5, 5)  # nothing pending any more: unpaired
    assert s.rounds == 3 and s.unpaired == 2
    t = np.array(s.tables)
    assert t[0, 2, 4] == 1 and t[1, 3, 4] == 1 and t[2, 1, 4] == 1 and t[5, 4, 4] == 1
    assert t[0, 0, 0] == 1 and t[3, 1, 0] == 1
    assert [int(t[c, L, 3]) for c, L in enumerate((3, 2, 3, 1, 3, 3))] == [1] * 6
    assert t.sum() == 3 * len(SHADOW_RULES)
    # rows dropped and drafts lost by fork@0.2, from the table alone
    dropped = sum((5 - L) * t[0, L, :].sum() for L in range(6))
    lost = sum(max(k - L, 0) * t[0, L, k] for L in range(6) for k in range(6))
    assert (dropped, lost) == (3 + 5 + 2, 2)
    snap = s.snapshot()
    assert snap["rules"][0] == "fork@0.2" and snap["rules"][3] == "product@0.2"
    assert snap["rounds"] == 3 and snap["unpaired"] == 2
    with pytest.raises(ValueError):
        s.receive(CutReport(lengths={"a": (1, 2)}))


def test_interleaved_requests_keep_their_lengths():
    """Two slots, one request per step: A's drafts of step n are verified at step n + 2."""
    s = CutStats(CutMode.SHADOW, 5)
    s.receive(CutReport(lengths={"A": (1,) * 6}))  # with B's output
    s.observe("B", 5, 2)  # B had no pending lengths (unpaired)
    s.receive(CutReport(lengths={"B": (3,) * 6}))  # with A's output
    s.observe("A", 5, 4)
    s.observe("B", 5, 1)
    t = np.array(s.tables)
    assert t[0, 1, 4] == 1 and t[0, 3, 1] == 1 and s.rounds == 2 and s.unpaired == 1


def test_on_mode_counts_wait_and_lengths():
    s = CutStats(CutMode.ON, 5)
    s.receive(CutReport(wait_s=0.002, wait_rounds=1))
    s.observe("a", 3, 2)
    s.receive(CutReport(wait_s=0.003, wait_rounds=1))
    snap = s.snapshot()
    assert snap["wait_rounds"] == 2 and snap["wait_s"] == pytest.approx(0.005)
    assert snap["on_lengths"] == [0, 0, 0, 1, 0, 0] and snap["rounds"] == 0


def test_scheduler_counts_shadow_rounds(monkeypatch):
    """Through the real Scheduler: the report rides on the output that verifies the drafts."""
    monkeypatch.setenv("VLLM_DSPARK_CUT_MODE", "shadow")
    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput

    scheduler = create_scheduler(num_speculative_tokens=5)
    assert scheduler.dspark_cut_stats is not None
    (request,) = create_requests(num_requests=1, num_tokens=16)
    rid = request.request_id
    scheduler.add_request(request)

    def output(sampled, report=None):
        return ModelRunnerOutput(req_ids=[rid], req_id_to_index={rid: 0},
                                 sampled_token_ids=[sampled], logprobs=None,
                                 prompt_logprobs_dict={}, pooler_output=[], dspark_cut=report)

    out = scheduler.schedule()
    scheduler.update_from_output(out, output([7]))  # prompt step; its drafts follow
    scheduler.update_draft_token_ids(DraftTokenIds([rid], [[-1] * 5]))
    out = scheduler.schedule()
    assert out.num_scheduled_tokens[rid] == 6
    lengths = (2, 3, 1, 5, 5, 4)
    scheduler.update_from_output(out, output([7, 8, 9, 10, 11], CutReport({rid: lengths})))
    t = np.array(scheduler.dspark_cut_stats.tables)
    assert scheduler.dspark_cut_stats.rounds == 1
    assert [int(t[c, L, 4]) for c, L in enumerate(lengths)] == [1] * 6


def test_metrics_gauges():
    from prometheus_client import REGISTRY, Gauge

    from vllm.v1.metrics.loggers import DSparkCutProm
    from vllm.v1.metrics.prometheus import unregister_vllm_metrics

    unregister_vllm_metrics()
    s = CutStats(CutMode.SHADOW, 5)
    prom = DSparkCutProm(Gauge, s.snapshot(), [0])
    s.receive(CutReport(lengths={"a": (2, 3, 1, 5, 5, 4)}))
    s.observe("a", 5, 4)
    prom.record(s.snapshot(), 0)
    get = REGISTRY.get_sample_value
    assert get("vllm:dspark_cut_rounds", {"engine": "0"}) == 1
    assert get("vllm:dspark_cut_table", {"engine": "0", "rule": "fork@0.3", "L": "3", "k": "4"}) == 1
    assert get("vllm:dspark_cut_table", {"engine": "0", "rule": "fork@0.3", "L": "4", "k": "4"}) == 0
    assert get("vllm:dspark_cut_wait_rounds", {"engine": "0"}) == 0
    unregister_vllm_metrics()


@pytest.mark.parametrize("mode", ["shadow", "on", None])
def test_metrics_present_from_boot(monkeypatch, mode):
    """The /metrics text the server's Prometheus logger writes right after it is built, before any
    step: every cut series at zero with the cut shadow or on, none with it off (
    a tool reading /metrics before the first round reads zeros, not "absent")."""
    from prometheus_client import REGISTRY, generate_latest

    from tests.v1.core.utils import create_scheduler
    from vllm.v1.metrics.loggers import PrometheusStatLogger
    from vllm.v1.metrics.prometheus import unregister_vllm_metrics

    if mode is None:
        monkeypatch.delenv("VLLM_DSPARK_CUT_MODE", raising=False)
    else:
        monkeypatch.setenv("VLLM_DSPARK_CUT_MODE", mode)
    vllm_config = create_scheduler(num_speculative_tokens=5).vllm_config
    PrometheusStatLogger(vllm_config, [0])
    text = generate_latest(REGISTRY).decode()
    lines = [x for x in text.splitlines() if x.startswith("vllm:dspark_cut")]
    unregister_vllm_metrics()
    if mode is None:
        assert lines == []
        return
    assert 'vllm:dspark_cut_rounds{engine="0"} 0.0' in lines
    assert 'vllm:dspark_cut_unpaired_rounds{engine="0"} 0.0' in lines
    assert 'vllm:dspark_cut_wait_rounds{engine="0"} 0.0' in lines
    table = [x for x in lines if x.startswith("vllm:dspark_cut_table{")]
    assert len(table) == len(SHADOW_RULES) * 6 * 6 and all(x.endswith(" 0.0") for x in table)
    assert 'vllm:dspark_cut_table{L="0",engine="0",k="0",rule="fork@0.2"} 0.0' in table
    verify = [x for x in lines if x.startswith("vllm:dspark_cut_verify_length{")]
    assert len(verify) == 6


def test_three_requests_in_one_step():
    """A multi-row group (several requests per step): one report, each request counted once with
    its own lengths."""
    s = CutStats(CutMode.SHADOW, 5)
    s.receive(CutReport(lengths={"a": (1,) * 6, "b": (2,) * 6, "c": (5,) * 6}))
    for rid, k in (("a", 0), ("b", 3), ("c", 5)):
        s.observe(rid, 5, k)
    t = np.array(s.tables)
    assert s.rounds == 3 and t[0, 1, 0] == 1 and t[0, 2, 3] == 1 and t[0, 5, 5] == 1
    assert t.sum() == 3 * len(SHADOW_RULES)
