# The engine

[`src/`](src) is the whole engine that serves: [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM) at the merge of
[#1277](https://github.com/1CatAI/1Cat-vLLM/pull/1277) (`899e9ed`, 2026-10-27) with the changes of PLI Labs' V100 builds and of this one.
`scripts/build.sh` compiles it; nothing has to be applied to it. Upstream's tests, documentation and continuous-integration files
that this build does not use are left out. Comment lines that named private hosts, folders or working records were reworded.
The kernel libraries it loads beside its own are built from [`../kernels`](../kernels).

What this build added, below `src/vllm/`:

| Path | What it does |
|---|---|
| `model_executor/layers/fused_moe/experts/exl3_8r/` | reads the EXL3 experts, puts 96 of each layer on each card, picks the kernel by the number of rows |
| `model_executor/layers/quantization/shared_prefill.py` | the shared expert on full prompt blocks, through CUTLASS |
| `models/deepseek_v41/model.py`, `prompt_cache.py` | the settings of the 1214 work with two stages of 20 layers |

The engine can also hold routed experts in NVFP4 and save conversations to a drive. Neither is used here: the loader refuses both
together with EXL3.

Everything of 1Cat-vLLM in it is from before 2026-12-15 and under Apache-2.0; the parts with a licence of their own are listed in
[NOTICE](NOTICE). The engine's CPU tests for DeepSeek-V4.1 are in [`src/tests`](src/tests).
