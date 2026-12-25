#!/usr/bin/env python3
"""drafter.py CHECKPOINT OUT: the DSpark drafter as a model folder of its own. Its three shards are taken as they are, no weight is converted."""
import json
import os
import shutil
import sys
from pathlib import Path

from checkpoint import Checkpoint

TENSORS = 2401


def main() -> None:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    ck, original = Checkpoint(root), json.loads((root / "deepseek-config.json").read_bytes())
    if original["model_type"] != "deepseek_v41":
        sys.exit(f"drafter.py: this is a {original['model_type']} checkpoint, not DeepSeek V4.1")
    expected = {k: v for k, v in ck.index.items() if k.startswith("mtp.")}
    shards = sorted(set(expected.values()))
    actual, total = {}, 0
    for shard in shards:
        for name, record in ck.header(shard)[1].items():
            if name != "__metadata__":
                actual[name] = shard
                total += record["data_offsets"][1] - record["data_offsets"][0]
    if actual != expected or len(actual) != TENSORS:
        sys.exit("drafter.py: the drafter's shards do not hold the tensors the checkpoint's index names")
    config = dict(original["text_config"])
    config.update(
        architectures=["DSparkDeepseekV41ForCausalLM"], dtype="float16", num_hidden_layers=3,
        n_routed_experts=config["dspark_n_routed_experts"], num_experts_per_tok=config["dspark_num_experts_per_tok"],
        num_nextn_predict_layers=0, compress_ratios=[0, 0, 0], kv_source_layer_ids=[], index_source_layer_ids=[], engram_layer_ids=[],
        max_position_embeddings=16384, rope_scaling=None, rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        quantization_config=original["quantization_config"], bos_token_id=original["bos_token_id"],
        eos_token_id=original["eos_token_id"], pad_token_id=original["pad_token_id"])
    out.mkdir(parents=True, exist_ok=True)
    for shard in shards:
        source, target = (root / shard).resolve(), out / shard
        target.unlink(missing_ok=True)
        try:  # a second name for the same file: no space, and it outlives the checkpoint folder
            os.link(source, target)
        except OSError:  # another drive, or another mount of the same one
            shutil.copyfile(source, target)
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": actual}, indent=2) + "\n")
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"drafter: {len(actual)} tensors in {len(shards)} shards")


try:
    main()
except OSError as error:  # a full drive, a missing file, no network
    sys.exit(f"drafter.py: {error}; start scripts/convert.sh again")
