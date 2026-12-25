# Volta 8X AmPLIfy: DeepSeek-V4.1-Flash-1214 on eight V100-SXM2 32 GB cards, every routed expert in EXL3 on the cards (PP2 x TP4)

Built by **Nick Mermiges, Esq.**, founder of [PLI Labs](https://proprietarylegal.ai/labs.html) · [proprietarylegal.ai](https://proprietarylegal.ai)

DeepSeek-V4.1-Flash-1214 on eight Tesla V100 cards: two pipeline stages of four tensor-parallel cards, all 15,360 routed
experts in card memory at 2.8 bits a weight, four slots of 524,288 tokens each, DSpark speculative decoding, and vLLM's
OpenAI-compatible API. It writes at about 150 tokens a second and reads a 131,072-token prompt in about 29 seconds.

The engine is PLI Labs' copy of [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM), the SM70 fork of vLLM; its whole source
with every change of this build is in [`engine/src`](engine/src), the kernels are in [`kernels/`](kernels).

> Until 2026-12-25 this repository held **Volta sPLIt**, our build of November for DeepSeek-V4.1-Flash-1017. It is kept as a record on the branch
> [volta-split-1017](https://github.com/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4/tree/volta-split-1017).

## Run it

```sh
sudo apt-get update && sudo apt-get install -y git          # Ubuntu 24.04
git clone https://github.com/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4 volta-8x
cd volta-8x
sudo apt-get install -y $(cat config/apt-packages.txt)
scripts/install.sh                                          # check, compiler, engine, weights, conversion, start, smoke test
```

You need eight V100-SXM2 32 GB on two NVLink boards of four, an NVIDIA driver from 550 to 580 and about 670 GB of drive
([what it needs](#what-it-needs)). The scripts fetch the rest from its publishers, with fixed versions and checksums: NVIDIA's
compiler, the Python packages and the weights (318 GB). They build the engine and 20 kernel libraries and convert the weights.
Each step alone, the settings and what to do when something fails: [RUNNING.md](RUNNING.md).

**What was tested, 2026-12-25.** In an empty Ubuntu 24.04 container these scripts fetched the compiler and the Python packages and built the
engine and all 20 kernel libraries. The result loads, and every library holds the same code as the one we measured with. From the public weights
the programs in `convert/` made every model file: the 160 of the experts, the dense weights, the drafter and the Engram tables. The dense weights and
the Engram tables are equal to the files we measured with, and in the four layers of experts we compared no bit differed from ours. `scripts/weights.sh`
then checked the 53 whole files, and `scripts/convert.sh` ran from its first line to its last, with 38 of the 40 expert layers and the Engram tables
already converted. **Not run:** a start on real cards by these scripts, the 318 GB download in one go, and any machine but ours. The figures below are
from the same engine source, switches and weights, installed by hand, with the experts spread over the cards by a count of our own.

Routed experts: [Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw)
(MIT). Dense weights, Engram tables and drafter: [LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4)
(MIT). Both are made from [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).

## Speed

Our own eight cards, 2026-12-21, public text, greedy, one request unless stated. "Off" is this same EXL3 build with the
settings of this repository off; "on" is the build as it ships.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-dark.svg">
  <img alt="Seconds to the first token by prompt length, and writing speed, with the settings off and on" src="docs/img/speed-light.svg" width="880">
</picture>

**Reading a prompt cold**

| Prompt, tokens | First token, off | First token, on | Reading, on | Runs a setting |
|---|---:|---:|---:|---:|
| 61,440 | 25.4 s | 13.9 s | 4,434 tok/s | 1 |
| 94,208 | 38.8 s | 20.8 s | 4,533 tok/s | 1 |
| about 128K | 52.5 s | 28.1 s | 4,544 tok/s | 2 |
| 131,072 | 53.6 s | 28.8 s | 4,546 tok/s | 2 |
| about 252K | 106.4 s | 58.8 s | 4,287 tok/s | 1 |

**Continuing and writing** (two runs a setting; writing is every output token after the first)

| | Off | On |
|---|---:|---:|
| First token of a short follow-up on a 131,072-token chat (893 rows read) | 0.90 s | 0.66 s |
| First token on a 1,024-token prompt | 0.73 s | 0.52 s |
| Writing after 1,024 tokens | 114.4 tok/s | 150.3 tok/s |
| Writing after the follow-up | 87.3 tok/s | 116.0 tok/s |
| Writing after about 128K | 103.3 tok/s | 140.1 tok/s |

**Several at once** (one run)

| | Result |
|---|---|
| Four prompts of about 128K with answers of about 200 tokens | all four done in 122 s (214 s with the settings off) |
| Four slots filled at once, 524,280 tokens in and 8 out each | all four done in 528 s, reading 3,970 tok/s in sum |

A request's writing speed depends on its text, because the drafter guesses some text better than other text. Treat the
figures as bands of a few per cent.

**How sure we are.** We ran the two settings in both orders (on, off, off, on) with a rule fixed beforehand. The follow-up
(27 % shorter) and the three writing speeds (33 to 35 % faster on matched tokens at full clock) passed it. The cold reads
did not: both pairs show about 46 % less waiting, but one card started 5 C apart between runs against our limit of 4 C, so
we call them observed, not measured. The rule, every run and the exclusions: [docs/measurements.md](docs/measurements.md).

**Conditions.** 185 W a card, no clock ceiling. HBM2 clock 1,053 MHz on the first stage's four cards and stock 877 MHz on
the other four. During long reads the first stage is held to about 1,250 MHz by its power limit.

## Memory

| Card limit 32,494 MiB | First stage | Second stage |
|---|---:|---:|
| Layers | 0 to 19 | 20 to 39, the drafter and the head |
| Fullest card with all four slots full | 31,017 MiB | 27,639 MiB |
| Hottest card in that run | 65 C | 70 C |

## What it needs

- Eight V100-SXM2 32 GB cards as two NVLink boards of four. Tensor parallelism stays inside a board; the one pipeline
  hand-off goes over PCIe. Good cooling: we stop a run at 80 C, and a longer read in an earlier card order got there.
- PCIe ACS redirect cleared above the cards. On our host direct copies between cards behind two PCIe root ports lost words
  with no error, so we set `NCCL_P2P_LEVEL=PXB`. `scripts/check.sh` compares full messages between the cards of your machine.
- An NVIDIA driver from 550 to 580 (580 is the last series for the V100). The compiler (CUDA 12.8, 12.6 and 12.4) and the Python
  packages come with the scripts; Python 3.12 and gcc come from Ubuntu 24.04.
- 64 GiB of memory (we have not tried less than our machine's 1 TB) and drive space: 30 GB for the build, 318 GB for the
  downloaded weights until they are converted, 317 GB for the converted model, on NVMe.

## How it works

- **EXL3 on Volta.** EXL3 stores weights as paths through a trellis, so a kernel has to decode bits before it can
  multiply. Each card holds 96 whole experts a layer, repacked once so one group of threads streams one strip of a
  matrix. Decoding is done in integer arithmetic, and the product runs on Volta's FP16 tensor cores.
- **Writing.** Drafting makes the usual step six rows. The six-row kernel plans the routes beside the first transform,
  decodes four neighbouring weights from one read and loads the next tile during the current multiply. A later version
  also passes a shared word between threads instead of reading it twice.
- **Reading.** From 64 rows up, rows that go to the same expert are grouped and each decoded strip is reused for up to 64
  rows. The shared expert's full 4,092- and 4,096-row blocks go through an NVIDIA CUTLASS multiply.
- **Same answers.** Every kernel keeps the order of additions of the one it replaces. With the settings on or off, the
  build gives the same seven long answers and scores byte for byte: 28 of 28 across the four runs.
- **Memory lending.** A slot's unused space is lent to the prompt path and taken back before the slot needs it. In the
  four-slot test every loan was returned.

What each step gained, and what we tried and dropped: [docs/what-worked.md](docs/what-worked.md).

## Quality

The experts are a 2.8-bit compression of DeepSeek's weights. **We have run no benchmark set on this build, and its quality
against the original weights is not established.** What we checked: chat, a tool call and a fact found in a prompt of about
77,000 tokens through the live server; and 28 fresh reads that picked the same next token the build had picked while
writing. The scores in 21 of those (the later positions) differed by a mean KL of 0.0074, which missed our own line of
0.005; two uncertain words account for most of it, and we accepted it after reading all 21.

## Limits

- **A bare "Hi" often gets a broken answer.** Without a system prompt, 18 of 36 short greetings came back with stray line breaks or
  tags ("Hi" 9 of 12, "Hello" 9 of 12, "Good morning" 0 of 12). We counted them on 2026-12-24 on a later state of this engine with the
  same weights, not on the state of 2026-12-21 that is published here; it has no fix either, so expect the same. This is a fault of the
  1214 weights, not of the installation: others report it on other engines, [sglang #58929](https://github.com/sgl-project/sglang/pull/58929)
  and [vLLM #77409](https://github.com/vllm-project/vllm/pull/77409), both open on that day. A longer prompt is the way round it: our
  check marked none of 94 prompts of 20 tokens or more as broken and left two open. A one-line system prompt was not enough.
- Restoring a conversation from disk is off: after a restart the restored chat gave a different answer, and we have not
  found where it first differs. A chat continued from memory can also differ from a cold read of the same text.
- One request a step: prompts sent together share one reading speed.
- Hours of serving under load are not measured. A host reboot was not tested.
- The second board is mostly waiting during a long read (about 98 W a card against 160 W on the first), so reading has
  room left.

## Running it

[Run it](#run-it) above, [RUNNING.md](RUNNING.md) for every step. `make test` checks the scripts' lists, the kit's digests and the
figures on this page; `make check` scans for files that do not belong here. The first release published this build's changes as
a kit, [`kit/EXL3-8CARD-over-PP3KIT23`](kit/EXL3-8CARD-over-PP3KIT23/). It stays as history; nothing has to be applied any more.

## Related builds and research

[Volta 12X AmPLIfy](https://github.com/ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1214-NVFP4-12xV100-SXM2-PP3xTP4) ·
[Volta Max uPLIft](https://github.com/ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-NVFP4-8xV100-SXM2-PP2xTP4) ·
[Volta Full NVFP4](https://github.com/ProprietaryLegal/Volta-Full-NVFP4-DeepSeek-V4.1-Flash-8xV100) ·
[Volta sPLIt](https://github.com/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4/tree/volta-split-1017) ·
[volta-v100-research](https://github.com/ProprietaryLegal/volta-v100-research)

## Work with PLI Labs

[PLI Labs](https://proprietarylegal.ai/labs.html) is the open research arm of Proprietary Legal Intelligence, which builds
AI around an organization's own work product and runs it privately on hardware it owns. For private, on-prem LLM
serving of your own, from the hardware to the measured stack: [proprietarylegal.ai](https://proprietarylegal.ai).

## Licence and credits

Original documentation and code are Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)); engine files keep the licence of
1Cat-vLLM and vLLM. The EXL3 kernels derive from Rivet Philbot's Volta implementation. Thanks to DeepSeek, Avifenesh,
turboderp (exllamav3), 1CatAI, Dennis Vertzyas (v100-skinny), NVIDIA (CUTLASS) and the vLLM project. Every source:
[CREDITS.md](CREDITS.md).
