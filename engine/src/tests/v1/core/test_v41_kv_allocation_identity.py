"""What must and what must not give a record set of its own to the conversation store."""

import hashlib
import importlib.metadata
from pathlib import Path
from types import SimpleNamespace

from vllm.v1.core.sched import v41_store_files as files
from vllm.v1.core.sched.v41_store_files import engine_libraries, fingerprint, fingerprint_inputs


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


def test_a_library_built_again_is_another_store(tmp_path, monkeypatch) -> None:
    """Every library a worker can open is in the identity by its content, whether a list knows its name or not."""
    root, elsewhere = tmp_path / "engine", tmp_path / "elsewhere"
    built = {"exl3-sm70.so": b"a", "exl3_native.so": b"b", "lib/v41rings.so": b"c", "vllm/_C.abi3.so": b"d",
             "vllm/models/deepseek_v41/kernels/new6.so": b"e"}  # fmt: skip
    for name, data in {**built, "logs/x.so": b"x", "kernel-tests/y.so": b"y", "../elsewhere/v41k.so": b"f"}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    switches = {"VLLM_V41K_LIB": str(elsewhere / "v41k.so"), "VLLM_V41_MHC_LIB": str(root / "lib/v41rings.so"),
                "VLLM_V41_PREFILL_FUSED_SO": "", "OTHER_LIB": "/nowhere"}  # fmt: skip
    monkeypatch.setattr(files, "_once_sha256", files.file_sha256)  # one process plays many boots
    first = engine_libraries(root, switches)
    assert first == {k: hashlib.sha256(v).hexdigest() for k, v in {**built, "VLLM_V41K_LIB": b"f"}.items()}
    for path in [*(root / name for name in built), elsewhere / "v41k.so"]:
        was = path.read_bytes()
        path.write_bytes(was + b"!")
        assert fingerprint(engine_libraries(root, switches)) != fingerprint(first), path
        path.write_bytes(was)
    assert engine_libraries(root, switches) == first
    (elsewhere / "v41k.so").unlink()
    try:
        engine_libraries(root, switches)
    except FileNotFoundError as error:
        assert error.filename == str(elsewhere / "v41k.so")
    else:
        raise AssertionError("a library that is not there was accepted")


def test_what_decides_a_sum_is_in_the_identity_and_a_witness_is_not() -> None:
    config = SimpleNamespace(
        model_config=SimpleNamespace(model=__file__), speculative_config=None,
        load_config=SimpleNamespace(model_loader_extra_config={}), compute_hash=lambda: "",
    )  # fmt: skip
    sums = {"TM_GEMM_TUNE": "max_splits=1", "NCCL_BUFFSIZE": "8388608", "NCCL_P2P_LEVEL": "PXB",
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "97", "V41_CARD_CORES": "80", "VLLM_V41_LAST_ROWS": "cone",
            "VLLM_V41_STORE_MARKS": "1"}  # fmt: skip
    others = {"NCCL_DEBUG": "INFO", "NCCL_DEBUG_FILE": "/x", "VLLM_V41_FOUR_ALIKE": "/job", "VLLM_V41_ROUND_CLOCK": "/job",
              "VLLM_V41_STORE_DUMP": "/job", "VLLM_V41_STORE_DIR": "/x", "HOME": "/x"}  # fmt: skip
    seen = fingerprint_inputs(config, {}, sums | others)
    assert seen["env"] == sums
    assert seen["packages"]["torch"] == importlib.metadata.version("torch")
