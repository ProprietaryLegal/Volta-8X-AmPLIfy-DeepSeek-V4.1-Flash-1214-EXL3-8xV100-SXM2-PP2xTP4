# Measurements, 2026-12-21

Every figure is from this build on eight V100-SXM2 32 GB cards, 185 W a card, no clock ceiling, HBM2 at 1,053 MHz on the
first stage and 877 MHz on the second. All prompts are public text. Greedy, one request unless stated. "Off" is the same
EXL3 build with `env/plain.env`, "on" with `env/final.env`, both in the [kit](../kit/EXL3-8CARD-over-PP3KIT23/env). The numbers
behind the front page are in [`speed.json`](speed.json). Prompt lengths given as "about" are rounded; the speeds are those of the real length.

## The four runs

Four separate boots in the order on, off, off, on, with the same requests in the same order. All seven long reference
answers and their scores matched byte for byte in every boot (28 of 28).

**The rule, fixed before the data.** A gain counts as MEASURED when both pairs agree in sign and it exceeds the largest of
1.8 %, the spread between the two "off" runs and the spread between the two "on" runs. A read is excluded when a card
starts more than 4 C apart between runs, when gaps over 150 ms between sensor readings cover 15 % of it or more, or when a
thermal or power-brake counter moves. Writing is compared only on output tokens that all four boots produced while all
eight cards were at 1,530 MHz.

| What | Off | On | Change | The two pairs | Bar | Verdict |
|---|---:|---:|---:|---:|---:|---|
| First token of the follow-up | 0.903 s | 0.656 s | 27.35 % shorter | 29.42, 25.17 % | 4.59 % | MEASURED |
| Writing after 1,024 tokens, 379 matched tokens | 120.79 tok/s | 160.37 tok/s | 32.77 % faster | 32.67, 32.87 % | 1.80 % | MEASURED |
| Writing after the follow-up, 94 matched tokens | 94.19 tok/s | 126.95 tok/s | 34.79 % faster | 35.70, 33.88 % | 1.80 % | MEASURED |
| Writing after about 128K, 65 matched tokens | 85.66 tok/s | 115.92 tok/s | 35.32 % faster | 35.26, 35.39 % | 1.80 % | MEASURED |
| First token, 131,072 cold | 53.567 s | 28.832 s | 46.18 % shorter | 46.40, 45.95 % | 1.80 % | OBSERVED (start 5 C apart) |
| First token, about 128K cold | 52.499 s | 28.090 s | 46.49 % shorter | 46.72, 46.27 % | 1.80 % | OBSERVED (start 5 C apart) |

These writing rates differ from the front page's because they cover only the matched tokens. The front page counts every
token after the first.

## Each read

Board columns: mean core MHz / mean W a card / peak C.

| Run | Prompt | First token | First stage | Second stage | Share in sensor gaps |
|---|---|---:|---|---|---:|
| on 1 | 131,072 | 28.753 s | 1,252 / 160 / 57 | 1,517 / 98 / 58 | 1.32 % |
| off 1 | 131,072 | 53.648 s | 1,289 / 165 / 61 | 1,520 / 86 / 61 | 1.63 % |
| off 2 | 131,072 | 53.485 s | 1,292 / 164 / 60 | 1,520 / 87 / 60 | 0.30 % |
| on 2 | 131,072 | 28.911 s | 1,254 / 160 / 59 | 1,517 / 100 / 61 | 4.05 % |
| on 1 | about 128K | 28.065 s | 1,248 / 157 / 58 | 1,517 / 99 / 60 | 4.23 % |
| off 1 | about 128K | 52.675 s | 1,286 / 164 / 62 | 1,519 / 86 / 62 | 0.65 % |
| off 2 | about 128K | 52.322 s | 1,286 / 166 / 62 | 1,518 / 88 / 62 | 0.33 % |
| on 2 | about 128K | 28.114 s | 1,247 / 161 / 60 | 1,516 / 100 / 63 | 2.99 % |
| on 1 | follow-up | 0.651 s | 1,385 / 102 / 53 | 1,455 / 128 / 57 | 0 |
| off 1 | follow-up | 0.923 s | 1,419 / 106 / 56 | 1,462 / 116 / 61 | 0 |
| off 2 | follow-up | 0.882 s | 1,408 / 118 / 58 | 1,460 / 118 / 59 | 0 |
| on 2 | follow-up | 0.660 s | 1,385 / 103 / 56 | 1,461 / 116 / 60 | 0 |

The follow-up adds a short turn to the 131,072-token chat. The engine reuses 131,056 rows and reads 893.

## One run a setting

OBSERVED only: one pair cannot show how much a run varies.

| Request | Off | On |
|---|---:|---:|
| 61,440 cold, first token | 25.429 s (2,416 tok/s) | 13.856 s (4,434 tok/s) |
| 94,208 cold, first token | 38.831 s (2,426 tok/s) | 20.782 s (4,533 tok/s) |
| about 252K cold, first token | 106.418 s (2,367 tok/s) | 58.762 s (4,287 tok/s) |
| Four prompts of about 128K, last first token | 211.2 s | 120.2 s |
| The same four, all answers of about 200 tokens done | 214.2 s | 121.9 s |

A 4,096-row block of a long prompt is slower late in the prompt because the sparse attention index grows with it.

## Four full slots

Four different prompts of 524,280 tokens at once, 8 output tokens each, on the final settings. All four finished in
528.4 s; reading 3,970 tok/s in sum. MiB by card:

| Stage | Card 1 | Card 2 | Card 3 | Card 4 | Limit |
|---|---:|---:|---:|---:|---:|
| First | 31,017 | 31,007 | 31,013 | 31,011 | 32,494 |
| Second | 27,639 | 27,637 | 27,631 | 27,627 | 32,494 |

Each first-stage card lent 800 MiB of unused slot space to the prompt path during the read and had it back by the end.
Peak 70 C.

## Checks of the answers

- Two independent boots before any change gave the same 1,150 answer tokens and scores on seven long public questions.
  That capture is the reference. Every setting kept in the build reproduces it byte for byte.
- 28 fresh reads of a prompt plus part of its answer chose the same next token the build had chosen while writing, 28 of
  28. For the 21 later positions the mean KL between the two sets of scores was 0.0074. **That missed our line of 0.005.**
  Nineteen were under 0.012; the two largest, 0.058 and 0.054, fell where the winning word had only 33 % or 40 %
  probability. We accepted the reference after reading all 21.
- Through the live server: a chat, a tool call, retrieval from a prompt of about 77,000 tokens, and the seven answers.
- No benchmark set was run.
