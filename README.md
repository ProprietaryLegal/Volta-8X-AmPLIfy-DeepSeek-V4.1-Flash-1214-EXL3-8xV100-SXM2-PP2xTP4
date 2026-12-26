# Volta 8X AmPLIfy: DeepSeek-V4.1-Flash-1214 on eight V100-SXM2 32 GB cards, every routed expert on the cards (PP2 x TP4)

Built by **Nick Mermiges, Esq.**, founder of [PLI Labs](https://proprietarylegal.ai/labs.html) · [proprietarylegal.ai](https://proprietarylegal.ai)

DeepSeek-V4.1-Flash-1214 on eight Tesla V100 cards: two pipeline stages of four tensor-parallel cards, all 15,360 routed
experts in card memory (7,449 in the model's own 4-bit format, 7,911 in EXL3 at 2.4 bits a weight on average), four slots of 524,288 tokens each, DSpark speculative decoding, and vLLM's
OpenAI-compatible API. It writes at about 240 tokens a second and reads a 128,000-token prompt in about 11 seconds.

[![Model on Hugging Face](https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-md.svg)](https://huggingface.co/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4)

**The model files are on Hugging Face: [Volta 8X AmPLIfy, a mixed EXL3 and 4-bit quantization](https://huggingface.co/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4).** The scripts here download them.

**The model files are still being uploaded.** Until this line is gone `scripts/model.sh` stops at the first file that is not there yet; started again later, it goes on.

The engine is PLI Labs' copy of [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM), the SM70 fork of vLLM; its whole source
with every change of this build is in [`engine/src`](engine/src), the kernels are in [`kernels/`](kernels).

> Until 2026-12-25 this repository held **Volta sPLIt**, our build of November for DeepSeek-V4.1-Flash-1017. It is kept as a record on the branch
> [volta-split-1017](https://github.com/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4/tree/volta-split-1017) and as the tag `volta-split-1017-final`.

## Run it

```sh
sudo apt-get update && sudo apt-get install -y git          # Ubuntu 24.04
git clone https://github.com/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4 volta-8x
cd volta-8x
sudo apt-get install -y $(cat config/apt-packages.txt)
scripts/install.sh                                          # check, compiler, engine, model, start, smoke test
```

You need eight V100-SXM2 32 GB on two NVLink boards of four, an NVIDIA driver from 550 to 580 and about 382 GB of drive
([what it needs](#what-it-needs)). The scripts fetch the rest from its publishers, with fixed versions and checksums: NVIDIA's
compiler, the Python packages and the model (352 GB, from
[this build's page](https://huggingface.co/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4) and
[that of our twelve-card build](https://huggingface.co/ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1214-NVFP4-12xV100-SXM2-PP3xTP4)).
They build the engine and 79 kernel libraries. Each step alone, the settings and what to do when something fails: [RUNNING.md](RUNNING.md).

If a kernel fails to build, gives wrong answers or runs slowly, see [LLM-README.md](LLM-README.md).

On 2026-12-26 we took these steps on our own eight cards, script by script: a clone of this repository, built with these scripts, then started with no card program made before and
the model files not in memory. It answered after 8 minutes 20 seconds, and the smoke test passed. The model files were on that machine already and were
compared with their checksums; downloading them was not part of the test.

## The quantization

DeepSeek's 4-bit experts do not fit eight cards of 32 GB, so we made a mix of our own and publish it as a model:

- **7,449 experts are the original ones**, in the format DeepSeek published them in.
- 7,204 are our own EXL3 encodings of the original weights, made with [exllamav3](https://github.com/turboderp-org/exllamav3) on public text, and 707 are from
  [Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) (MIT).
- Which expert got which form was decided by how often public text asks for it and how much error the smaller form adds.

How it was made and how close it is to the full model: [the model's page](https://huggingface.co/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4), [docs/quantization.md](docs/quantization.md) and [Quality](#quality) below. The programs, to make such
encodings for another kind of text: [`convert/experts`](convert/experts/). Dense weights, Engram tables and drafter come from
[LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4) (MIT). All of it is made from
[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).

## Speed

Our own eight cards, 2026-12-26, asked over HTTP, public text. Each figure is the mean of its runs. Lengths are rounded; speeds are computed from the exact ones.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-dark.svg">
  <img alt="Seconds to the first token by prompt length, and writing speed" src="docs/img/speed-light.svg" width="880">
</picture>

**Reading a prompt cold**

| Prompt, tokens | Second board helped with | First token | Reading |
|---:|---:|---:|---:|
| 1,024 | - | 0.29 s | 3,544 tok/s |
| 16,384 | 19 of 19 layers | 2.06 s | 7,962 tok/s |
| 61,440 | 19 of 19 layers | 5.75 s | 10,694 tok/s |
| 94,208 | 19 of 19 layers | 8.22 s | 11,459 tok/s |
| 94,208 | 12 of 19 layers | 9.23 s | 10,207 tok/s |
| 128,000 | 19 of 19 layers | 11.2 s | 11,457 tok/s |
| 128,000 | 6 of 19 layers | 13.4 s | 9,555 tok/s |
| 252,000 | 12 of 19 layers | 24.2 s | 10,392 tok/s |
| 252,000 | 6 of 19 layers | 26.9 s | 9,359 tok/s |
| 420,000 | 6 of 19 layers | 46.8 s | 8,989 tok/s |

A fresh prompt of 128,000 tokens takes about 11 s: 6 reads, 11.0 to 11.3 s. The second board helps the first to read a long prompt, in chat memory that no chat is
using. The server keeps finished chats ready to go on, so beside long ones there is room for fewer of the 19 layers, and the read takes longer: 13.4 s with room for 6. Prompts of 252,000 and 420,000 tokens were
measured only beside kept chats.

**A follow-up in a chat of 128,000 tokens**

| New tokens | First token |
|---:|---:|
| 900 | 0.33 s |
| 4,200 | 0.73 s |

**Writing, one chat**, tokens a second

| Tokens before the answer | | Prose | Law | Code | Reasoning |
|---:|---|---:|---:|---:|---:|
| 1,024 | greedy | 188 | 204 | 327 | 237 |
| 1,024 | temperature 1 | 179 | 215 | 316 | 248 |
| 61,440 | greedy | 181 | 208 | 314 | 266 |
| 61,440 | temperature 1 | 177 | 205 | 281 | 248 |
| 128,000 | greedy | 183 | 212 | 319 | 266 |
| 128,000 | temperature 1 | 178 | 212 | 313 | 258 |
| 252,000 | greedy | 173 | 200 | 292 | 256 |
| 252,000 | temperature 1 | 184 | 194 | 281 | 262 |

**Several chats at once**, 128,000 tokens each; they write law, greedy

| Chats | All prompts read after | Writing, each | Writing, in sum |
|---:|---:|---:|---:|
| 1 | 11.1 s | 207 tok/s | 207 tok/s |
| 2 | 25.7 s | 170 tok/s | 340 tok/s |
| 3 | 40.3 s | 114 tok/s | 343 tok/s |
| 4 | 55.0 s | 85 tok/s | 340 tok/s |

A request's writing speed depends on its text, because the drafter guesses some text better than other text. Every run, short chats too: [docs/measurements.md](docs/measurements.md).

**Conditions.** 230 W on the first four cards, 185 W on the other four, no core clock ceiling. Memory clock 1,053 MHz on all eight cards (stock is 877). While it read the 420,000-token
prompt the first stage ran at 1,276 MHz on average and the second at 1,488, of 1,530.

## Memory

| Card limit 32,290 MiB | First stage | Second stage |
|---|---:|---:|
| Layers | 0 to 19 | 20 to 39, the drafter and the head |
| Fullest card with four chats of 524,280 tokens | 32,263 MiB | 32,201 MiB |
| Hottest card in that run | 66 C | 42 C |

## What it needs

- Eight V100-SXM2 32 GB cards as two NVLink boards of four. Tensor parallelism stays inside a board; the one pipeline
  hand-off goes over PCIe. Good cooling: we stop a run at 80 C, and a longer read in an earlier card order got there.
- PCIe ACS redirect cleared above the cards. On our host direct copies between cards behind two PCIe root ports lost words
  with no error, so we set `NCCL_P2P_LEVEL=PXB`. `scripts/check.sh` compares full messages between the cards of your machine.
- An NVIDIA driver from 550 to 580 (580 is the last series for the V100). The compiler (CUDA 12.8, 12.6 and 12.4) and the Python
  packages come with the scripts; Python 3.12 and gcc come from Ubuntu 24.04.
- 64 GiB of memory (we have not tried less than our machine's 1 TB) and drive space: 30 GB for the build, 352 GB for the
  model, on NVMe.

## How it works

- **Two forms of experts.** The experts that matter most run in the model's own 4-bit format, each cut in
  quarters over the four cards of a stage; the others in EXL3, each also
  in four parts, one a card, so that no card waits for the one with the most work. A round runs both and adds them in one sum between the cards.
- **EXL3 on Volta.** EXL3 stores weights as paths through a trellis, so a kernel has to decode bits before it can multiply. The bits
  are repacked once so one group of threads streams one strip of a matrix. Decoding is done in integer arithmetic, and the product
  runs on Volta's FP16 tensor cores.
- **Writing.** Drafting makes the usual step six rows. For these six rows almost every part of a layer has a kernel of its own, and many
  parts that were separate launches are one. Programs are kept small, because a layer's programs together do not fit the card's
  instruction cache. The four cards add up their results by writing straight into each other's memory. A guess the drafter itself doubts
  is given up before the experts run, so they have fewer rows to do.
- **Reading.** A prompt goes through in blocks of 4,092 rows. Each card computes the quarter of the rows it needs next instead of all of them:
  norms, projections, index search, hyper-connections. Rows that go to the same expert are grouped, and each decoded strip is used for
  all of them. The boards hand blocks on with the copy engines while the next block is computed. While one long prompt is
  read alone, the second board also computes the attention of the first board's layers, which would otherwise be the slower half.
- **Same answers.** Almost every kernel keeps the order of additions of the one it replaces and was compared with it bit by bit, also
  against copies broken on purpose. Two shortcuts can change an answer, `VLLM_V41_LAST_ROWS` and `VLLM_V41_INDEX_BLOCKS`; what they cost was measured
  ([docs/what-worked.md](docs/what-worked.md)).
- **Memory lending.** A slot's unused space is lent to the prompt path and taken back before the slot needs it. In the
  four-slot test every loan was returned.

What each step gained, and what we tried and dropped: [docs/what-worked.md](docs/what-worked.md).

## Quality

7,449 of the 15,360 routed experts are the original ones; the other 7,911 are compressed to 2.4 bits a weight on average, the ones that matter more kept wider. We
compared the result with the same model with every expert in its original form.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/quality-dark.svg">
  <img alt="How often the quantized model and the full model choose the same next token, by kind of text" src="docs/img/quality-light.svg" width="880">
</picture>

| Text | Positions | Same first choice | Clear miss | KL divergence |
|---|---:|---:|---:|---:|
| Legal questions and answers | 14,328 | 95.9 % | 0.75 % | 0.026 |
| Statutes | 42,939 | 94.3 % | 1.45 % | 0.068 |
| Reasoning | 4,472 | 96.7 % | 0.02 % | 0.008 |
| Prose | 3,298 | 94.2 % | 1.18 % | 0.053 |
| Source code | 28,105 | 92.2 % | 3.34 % | 0.136 |
| One long text | 49,072 | 98.2 % | 0.37 % | 0.020 |
| **Mean of the kinds** | 142,214 | 95.2 % | 1.19 % | 0.052 |
| Worked solutions, thinking on | 26,344 | 96.0 % | 0.17 % | 0.015 |
| Worked solutions, thinking off | 24,577 | 96.7 % | 0.46 % | 0.019 |

**How to read it.** Both models read the same public text, 79 texts, and say at every position how likely each next token is. *Same first choice*: both put the same token first. *Clear miss*: the
full model was sure (its first token at least 2.7 times as likely as its second) and the quantized one chose another. *KL divergence*: how far the two sets of chances lie apart; 0 is the same.
On 5 texts (5,546 positions) the full model agrees with itself on 98.5 %, KL 0.013, when a few more words stand behind the text and its rows are therefore shared out otherwise.
The last two rows are 40 solutions in law, mathematics and code; they are not in the mean.

**One kind of text came out farther.** Compared with an earlier, unpublished version of this release, one of the eight rows, *One long text*, lies a little farther from the full model (+0.0022, 95 % interval +0.0006 to +0.0041), while for the mean of the
six kinds no difference could be shown (-0.0032, 95 % interval -0.0074 to +0.0003). By our own rule, written before the measurement, that one row would have held this version back; we publish it by a decision made afterwards (2026-12-26). On twelve long public texts, about a million tokens, the last speed-ups made the model's prediction of the next token slightly worse: by 0.0006 nat a token (95 % interval 0.0003 to 0.0009), a fifth of the limit we had set before we compared them.

**What the comparison does not show.** The full model is the same engine with every routed expert in DeepSeek's own 4-bit form, on twelve cards. It ran
without the two shortcuts that can change an answer here, `VLLM_V41_LAST_ROWS` and `VLLM_V41_INDEX_BLOCKS`; the second one works only in the long text. Attention, shared experts, Engram tables and drafter
are the same converted files in both, so what those conversions lose against DeepSeek's checkpoint is not in these figures. The texts are under 2,048 tokens, but one of about 50,000. It measures closeness, not
how good an answer is: no benchmark set was run.

How the experts were made and chosen: [docs/quantization.md](docs/quantization.md).

## Limits

- **Very short prompts.** The 1214 weights often answer a bare "Hi" with stray line breaks or tags, on other engines too
  ([sglang #58929](https://github.com/sgl-project/sglang/pull/58929), [vLLM #77409](https://github.com/vllm-project/vllm/pull/77409)).
  This build closes the 22 experts that belong to the begin-of-text token to every other token. Without that 18 of 36 greetings came
  back broken; with it none of 300. The switch is `VLLM_V41_NON_BOS_GUARD`.
- Saving conversations to disk is off, and the engine refuses it with EXL3 experts. A chat continued from memory can differ from a cold
  read of the same text.
- A chat goes on from its end. Asking the last question again, changing it, or going back to an earlier point reads the whole chat again (measured with a
  second question at the same place: all of about 21,000 tokens, against about 430 for the first). Up to three other chats in between did no harm.
- One request a step: prompts sent together share one reading speed.
- A long prompt can wait for a long time while other clients keep sending short prompts one after the other without a pause: each newcomer is read first. We saw
  it with two clients that never paused, in a simulation of the scheduler; it was not measured on the cards. It is the first thing to be repaired in the next version.
- Hours of serving under load are not measured. A host reboot was not tested.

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
