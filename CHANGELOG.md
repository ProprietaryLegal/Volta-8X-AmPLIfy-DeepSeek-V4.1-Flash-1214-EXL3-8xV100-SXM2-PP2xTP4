# Changelog

## 2026-12-26: 79 kernel libraries, half of the experts in the model's own format

- **Experts.** 7,449 of the 15,360 run in the format DeepSeek published them in. Of the other 7,911, in EXL3, 7,204 are our own encodings. The model
  files are new; `scripts/model.sh` fetches them ([RUNNING.md](RUNNING.md#the-weights)).
- **The quantization has a page.** [docs/quantization.md](docs/quantization.md), the model's page on Hugging Face, and the programs our own experts were encoded and packed with
  ([`convert/experts`](convert/experts/)).
- **Kernels.** 59 new libraries in [`kernels/`](kernels): the six rows of a writing round, prompt blocks, sums between the cards, the hand-off
  between the boards, the drafter.
- **Two shortcuts that can change an answer.** Past 16,384 tokens the later index layers search only the shortlist of layer 20, as the published model does
  (`VLLM_V41_INDEX_BLOCKS`), and near a prompt's end the last layers compute only the last rows (`VLLM_V41_LAST_ROWS=512`). What each does to the answers:
  [docs/what-worked.md](docs/what-worked.md).
- **Guesses.** The drafter ranks the words with a small table of its own (`coarse-head/` of the model, `VLLM_V41_GUESS6`) and reads exact scores for the leaders
  only. That changes how many guesses are kept, not the probabilities of the text.
- **Long reads.** While one long prompt is read alone, the second board computes the attention of the first board's layers (`VLLM_V41_READ_HALF`).
- **Sampled answers.** The five guesses of a round are judged together (`VLLM_V41_BLOCK_CHECK`), so that more of them stay. The text still follows the
  model's own distribution. Greedy answers do not go this way.
- **Long chats.** The web server keeps what it made of a chat's earlier messages and reads, checks and renders only the new ones (`VLLM_V41_KEPT_CHAT`,
  on `/v1/messages`).
- **Short prompts.** `VLLM_V41_NON_BOS_GUARD` ends the broken answers to a bare "Hi".
- **A stop while the model loads** now ends the server at once. Before, the engine swallowed it and the stop took ten minutes.
- `install.sh --convert` makes the dense weights, the drafter and the Engram tables; the experts are downloaded in every case.

- **Figures.** Speed and memory were measured anew: [docs/measurements.md](docs/measurements.md). Both now come from `docs/speed.json` by one program.

## 2026-12-25: the repository is complete and installs itself

The first release published this build's changes without the engine they belong to, so nobody could run it. Now it holds everything:

- [`engine/src`](engine/src), the whole engine; no kit has to be applied to anything.
- [`kernels/`](kernels), the source of all 20 kernel libraries with one table of flags and one program that builds them.
- [`convert/`](convert), from two public checkpoints to the files the server reads. Of the larger one only 123 GB of 429 are fetched.
- [`scripts/`](scripts) and [`config/`](config): check, compiler, build, download, conversion, start, stop, smoke test, and
  `install.sh` for all of them.
- [RUNNING.md](RUNNING.md) is written anew for the scripts.

No kernel or switch changed, so the published figures stand as they were measured. This form has not been run on the cards yet.

The build moved into the repository that held **Volta sPLIt**, our build of November for DeepSeek-V4.1-Flash-1017, which it replaces. That one is kept on the
branch [volta-split-1017](https://github.com/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4/tree/volta-split-1017).

## 2026-12-21: first release

DeepSeek-V4.1-Flash-1214 with EXL3 routed experts on eight V100s: the kit, the packer, five kernel sources, the settings and
the measurements of the same day.
