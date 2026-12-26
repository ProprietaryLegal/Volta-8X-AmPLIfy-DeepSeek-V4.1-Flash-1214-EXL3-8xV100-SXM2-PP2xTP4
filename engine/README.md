# The engine

[`src/`](src) is the whole engine that serves: [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM) at the merge of
[#1277](https://github.com/1CatAI/1Cat-vLLM/pull/1277) (`899e9ed`, 2026-10-27) with the changes of PLI Labs' V100 builds and of this one.
`scripts/build.sh` compiles it; nothing has to be applied to it. Upstream's tests, documentation and continuous-integration files
that this build does not use are left out. Comment lines that named private hosts, folders or working records were reworded.
The kernel libraries it loads beside its own are built from [`../kernels`](../kernels).

Where this build's work is, below `src/vllm/`:

| Path | What it does |
|---|---|
| `model_executor/layers/fused_moe/experts/exl3_8r/` | reads both forms of experts, puts each on its cards, picks the kernel by the number of rows |
| `models/deepseek_v41/` | the model: attention, index search, hyper-connections, router, Engram, drafter, the hand-off between the boards; most switches of `config/engine.env` are read here |
| `v1/worker/gpu/`, `v1/spec_decode/` | the round: what runs ahead or beside, sampling and the drafts |
| `v1/core/sched/` | which request's block goes next, and the memory slots lend each other |

The engine can also run every expert in the model's own format, as our twelve-card build does, and save conversations to a drive. The
second is not used here: the loader refuses it together with EXL3.

What was taken over from 1Cat-vLLM and vLLM is under Apache-2.0; the parts with a licence of their own are listed in
[NOTICE](NOTICE). The engine's CPU tests for DeepSeek-V4.1 are in [`src/tests`](src/tests).
