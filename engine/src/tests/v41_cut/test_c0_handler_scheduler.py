# SPDX-License-Identifier: Apache-2.0
"""C0's CPU part: a round cut to L drafts is an ordinary round that proposed L drafts. The
handler hands the scheduler L placeholders per request, and the scheduler schedules L + 1
tokens (L = 0 included)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.outputs import DraftTokenIds
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler


def handler() -> DraftTokensHandler:
    h = object.__new__(DraftTokensHandler)  # no CUDA stream on CPU; unused without grammar
    h.req_ids, h.draft_tokens_np, h.num_draft_tokens = [], None, 0
    return h


def batch(n):
    return SimpleNamespace(req_ids=[f"r{i}" for i in range(n)], has_structured_output_reqs=False)


def test_per_request_lengths():
    h = handler()
    drafts = torch.zeros(3, 5, dtype=torch.int64)
    h.set_draft_tokens(batch(3), drafts, num_draft_tokens=np.array([3, 0, 5], dtype=np.int32))
    out = h.get_draft_tokens()
    assert out.req_ids == ["r0", "r1", "r2"]
    assert [len(x) for x in out.draft_token_ids] == [3, 0, 5]
    h.set_draft_tokens(batch(2), drafts[:2], num_draft_tokens=4)  # today's int path
    assert [len(x) for x in h.get_draft_tokens().draft_token_ids] == [4, 4]
    with pytest.raises(ValueError):
        h.set_draft_tokens(batch(2), drafts[:2], num_draft_tokens=np.array([1, 6]))
    with pytest.raises(ValueError):
        h.set_draft_tokens(batch(2), drafts[:2], num_draft_tokens=np.array([1, 2, 3]))


@pytest.mark.parametrize("length", [0, 1, 3, 5])
def test_scheduler_schedules_length_plus_one(length):
    from tests.v1.core.utils import create_requests, create_scheduler

    scheduler = create_scheduler(num_speculative_tokens=5)
    (request,) = create_requests(num_requests=1, num_tokens=16)
    scheduler.add_request(request)
    out = scheduler.schedule()  # the prompt
    assert out.num_scheduled_tokens[request.request_id] == 16
    from vllm.v1.outputs import ModelRunnerOutput

    scheduler.update_from_output(out, ModelRunnerOutput(
        req_ids=[request.request_id], req_id_to_index={request.request_id: 0},
        sampled_token_ids=[[7]], logprobs=None, prompt_logprobs_dict={}, pooler_output=[]))
    scheduler.update_draft_token_ids(DraftTokenIds([request.request_id], [[-1] * length]))
    out = scheduler.schedule()
    assert out.num_scheduled_tokens[request.request_id] == length + 1
    assert len(out.scheduled_spec_decode_tokens.get(request.request_id, [])) == length
