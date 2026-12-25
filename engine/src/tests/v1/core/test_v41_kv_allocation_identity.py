"""Allocation policy must not partition the conversation store."""

from pathlib import Path
from types import SimpleNamespace

from vllm.v1.core.sched.v41_store_files import fingerprint_inputs


def test_kv_allocation_switches_do_not_change_store_identity() -> None:
    # Use a real, small file for the path-size input. Only the env portion
    # varies here. The dtype and attention arithmetic still belong to it.
    config = SimpleNamespace(
        model_config=SimpleNamespace(model=__file__),
        speculative_config=None,
        load_config=SimpleNamespace(model_loader_extra_config={}),
        compute_hash=lambda: Path(__file__).stem,
    )
    env = {
        "VLLM_V41_ATTN_HOT_DECODE": "1",
        "VLLM_V41_KV_HOT_POSITIONS": "524288",
    }
    for pages in ("0", "1"):
        for scratch in ("0", "1"):
            switches = {
                **env,
                "VLLM_V41_KV_PAGES": pages,
                "VLLM_V41_KV_DIRECT_SCRATCH": scratch,
            }
            assert fingerprint_inputs(config, {}, switches)["env"] == env
