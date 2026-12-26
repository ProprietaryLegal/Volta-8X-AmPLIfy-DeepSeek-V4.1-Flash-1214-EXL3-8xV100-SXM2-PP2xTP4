# EXL3-8CARD-over-PP3KIT23

**History; do not install it.** The commit it was cut against was never public, so the kit cannot be applied from what is published. The whole engine, with this change and every later one, is in
[`engine/src`](../../engine/src); [RUNNING.md](../../RUNNING.md) builds and starts it.

Resident EXL3 routed experts for DeepSeek-V4.1-Flash-1214 on two stages of four V100s, over a private engine commit with the
published kit `PP3KIT23-over-cut` (Volta 12X AmPLIfy, release `91bb283`).

| Path | What it is |
|---|---|
| `MANIFEST` | Path under `vllm/`, base sha256 or `NEW`, new sha256, for fifteen files |
| `files/` | Those files: eight new, seven changed |
| `csrc/` | The five CUDA sources. `build.sh OUTDIR CUTLASS_INCLUDE` builds them |
| `tools/exl3_8card/` | The packer and the kernel checks. They expect to sit in the engine at `tools/exl3_8card/` |
| `env/` | `base.env`, then `final.env` or `plain.env`; and the server profile |
| `apply_files.sh`, `rollback_files.sh` | Install into the source tree and the venv, and undo it |

| Switch | Default | Work changed |
|---|---|---|
| `VLLM_V41_EXL3` | 0 | Routed experts come from the EXL3 banks. Needs PP2 x TP4 in FP16 |
| `VLLM_V41_EXL3_DECODE` | 0 | One to six rows: five launches, four weights from one read |
| `VLLM_V41_EXL3_WINDOWS` | 0 | The same rows, with neighbouring threads sharing a word. Needs `EXL3_DECODE` |
| `VLLM_V41_EXL3_PREFILL` | 0 | 64 to 4,096 rows: grouped by expert, each decoded strip reused for up to 64 rows |
| `VLLM_V41_SHARED_PREFILL` | 0 | The shared expert's gate and up on 4,092 or 4,096 rows, through CUTLASS |

Each switch keeps the order of additions of the path it replaces. `model.py` and `prompt_cache.py` also learn the two-stage
layout for settings that kit 23 had only for three stages.

**Published copy.** The files equal the ones we ran, except that three labels in `model.py` carry kit 23's published name
and some comments were reworded. One size was removed from the list in `check_prefill.py`. After those edits we installed
and rolled back the kit on two engine trees and compiled the four EXL3 kernels for sm_70 with no register spill. We did not
run the published copy on the cards.

**Checking the kernels on one V100.** Make a reference on the CPU with `oracle.py` (it needs a checkout of
[exllamav3](https://github.com/turboderp-org/exllamav3) at `01194eba`), then run `check_cuda.py` and `check_decode.py`.
`check_prefill.py` needs captured layer inputs, which we do not publish.
