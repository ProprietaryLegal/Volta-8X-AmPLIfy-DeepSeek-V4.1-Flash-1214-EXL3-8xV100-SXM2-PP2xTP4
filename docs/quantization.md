# The quantization

DeepSeek-V4.1-Flash-1214 has 15,360 routed experts, 384 in each of 40 layers; they are nearly all of the model. DeepSeek publishes them in a 4-bit form (MXFP4, 4.25 bits a weight). In that form they
do not fit eight cards of 32 GB. So a part keeps it, and the others are encoded in [EXL3](https://github.com/turboderp-org/exllamav3), a denser format.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/experts-dark.svg">
  <img alt="How many of the 15,360 routed experts are kept in the original 4-bit form and how many are in EXL3 at each width" src="img/experts-light.svg" width="880">
</picture>

| Experts | Form | Where from |
|---:|---|---|
| 7,449 | the original 4-bit values, nothing rounded | [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), by way of [LibertAIDAI's pack](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4) |
| 7,204 | EXL3, 2 to 4 bits | encoded by us from the original values with exllamav3 1.7.4, fitted to public text |
| 707 | EXL3, 2 to 4 bits | [Avifenesh](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) |

- **Which expert gets which form.** We counted on public text how often an expert is asked for and how much it adds, and measured what each smaller form of it loses. The memory of each card went to the experts
  where it takes away the most harm. Legal text counted most, because that is what the machine is for.
- **What a width costs.** Against the same expert at 3 bits, 2 bits have 3.9 times the squared error and 4 bits a quarter of it (ten experts).
- **Our own encodings.** At the same widths their squared error is about 30 % lower than Avifenesh's, on text they were not fitted to: 0.63 to 0.66 of it on legal text, 0.73 on prose and source
  code, 0.77 on science, which we never fitted to, 0.96 on reasoning (2,000 experts of layers 0 to 19).

The programs, the settings and the list of texts: [`convert/experts`](../convert/experts/). Everything else in the model: [RUNNING.md](../RUNNING.md#the-weights).

## Quality against the full model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/quality-dark.svg">
  <img alt="How often the quantized model and the full model choose the same next token, by kind of text" src="img/quality-light.svg" width="880">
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
