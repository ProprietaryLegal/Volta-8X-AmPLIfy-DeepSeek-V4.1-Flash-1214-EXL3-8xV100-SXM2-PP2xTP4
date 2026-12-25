# SPDX-License-Identifier: Apache-2.0
"""A finished request leaves nothing in CutStats, through the real Scheduler.

The worker reports a request's lengths one round late: the proposal made in the step where the request stops is
reported with the NEXT step's output, after the scheduler has freed the request (forget). Before a fix that
report stayed in CutStats._pending for the life of the server. Either order must leave nothing: report then forget
(forget pops it), forget then report (the report must not re-create the entry). Rounds that were verified count
exactly as before (the tables tests in test_shadow_table.py are unchanged)."""

import numpy as np

from vllm.v1.core.sched.dspark_cut_stats import CutReport
from vllm.v1.request import RequestStatus

L_A, L_B, L_LAST = (2, 3, 1, 5, 5, 4), (0, 1, 2, 3, 4, 5), (5, 5, 5, 5, 5, 5)


def setup(monkeypatch, *max_tokens):
    monkeypatch.setenv("VLLM_DSPARK_CUT_MODE", "shadow")
    from tests.v1.core.utils import create_requests, create_scheduler

    scheduler = create_scheduler(num_speculative_tokens=5)
    reqs = []
    for i, m in enumerate(max_tokens):
        (r,) = create_requests(num_requests=1, num_tokens=16, max_tokens=m, req_ids=[f"r{i}"])
        scheduler.add_request(r)
        reqs.append(r.request_id)
    return scheduler, reqs


def output(ids, sampled, report=None):
    from vllm.v1.outputs import ModelRunnerOutput

    return ModelRunnerOutput(req_ids=list(ids), req_id_to_index={r: i for i, r in enumerate(ids)},
                             sampled_token_ids=[sampled[r] for r in ids], logprobs=None,
                             prompt_logprobs_dict={}, pooler_output=[], dspark_cut=report)


def drafts(scheduler, ids):
    from vllm.v1.outputs import DraftTokenIds

    scheduler.update_draft_token_ids(DraftTokenIds(list(ids), [[-1] * 5 for _ in ids]))


def test_report_after_the_request_stopped(monkeypatch):
    """A stops on its first verify (max_tokens 6 = the prompt step's token + 5); its last proposal's lengths
    arrive with B's next step."""
    scheduler, (a, b) = setup(monkeypatch, 6, 100)
    stats = scheduler.dspark_cut_stats
    out = scheduler.schedule()
    scheduler.update_from_output(out, output(out.num_scheduled_tokens, {a: [7], b: [7]}))
    drafts(scheduler, [a, b])
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {a: 6, b: 6}
    scheduler.update_from_output(out, output([a, b], {a: [7, 8, 9, 10, 11], b: [7, 8, 9, 10, 11]},
                                             CutReport({a: L_A, b: L_B})))
    assert scheduler.requests.get(a) is None and stats.rounds == 2  # A stopped and was freed
    drafts(scheduler, [b])
    out = scheduler.schedule()
    assert list(out.num_scheduled_tokens) == [b]
    scheduler.update_from_output(out, output([b], {b: [7, 8]}, CutReport({a: L_LAST, b: L_B})))
    assert stats._pending == {}, stats._pending
    assert stats.rounds == 3 and stats.unpaired == 0
    t = np.array(stats.tables)
    assert [int(t[c, L, 4]) for c, L in enumerate(L_A)] == [1] * 6  # A's verified round, as before
    assert [int(t[c, L, 1]) for c, L in enumerate(L_B)] == [1] * 6  # B's second round (one accepted)


def test_report_after_an_abort(monkeypatch):
    """The API server aborts A while its step runs (async scheduling, pipeline parallel): the step's output
    still carries A's lengths."""
    scheduler, (a, b) = setup(monkeypatch, 100, 100)
    stats = scheduler.dspark_cut_stats
    out = scheduler.schedule()
    scheduler.update_from_output(out, output(out.num_scheduled_tokens, {a: [7], b: [7]}))
    drafts(scheduler, [a, b])
    out = scheduler.schedule()
    scheduler.finish_requests(a, RequestStatus.FINISHED_ABORTED)
    scheduler.update_from_output(out, output([a, b], {a: [7, 8], b: [7, 8]}, CutReport({a: L_A, b: L_B})))
    assert stats._pending == {}, stats._pending
    assert stats.rounds == 1 and stats.unpaired == 0  # B's round; A's verify is skipped as finished


def test_report_then_abort(monkeypatch):
    """Lengths that wait for a later step's verify, then the request is aborted: forget drops them."""
    scheduler, (a,) = setup(monkeypatch, 100)
    stats = scheduler.dspark_cut_stats
    out = scheduler.schedule()
    scheduler.update_from_output(out, output([a], {a: [7]}, CutReport({a: L_A})))  # no verify in this step
    assert stats._pending == {a: L_A}
    scheduler.finish_requests(a, RequestStatus.FINISHED_ABORTED)
    assert stats._pending == {}
