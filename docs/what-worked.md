# What worked, and what did not

## After the first release, 2026-12-24 and 25

Each row was compared as below: off, on, on, off, in four separate boots, the same requests in the same order, 185 W a card. All four boots of
a row gave the same seven long answers with the same scores. "Within the bar" means no difference larger than 1.8 % or the spread between
like boots. The rows follow each other, with other small changes between them, so one row's "to" is not always the next row's start.

<!-- pairs -->
| Added | 131,072 tokens read | 900 new tokens in a long chat | A round after 1,024 tokens | A round after 132,000 |
|---|---:|---:|---:|---:|
| A first group of about 25 settings: attention and dense products of a six-row round in one small program each, a drafter that computes only the rows it reads, router and index sums sent straight to the card that needs them, norms on a card's own quarter, a rule that keeps more sampled guesses | 27.9 to 26.2 s | 0.65 to 0.55 s | 22.9 to 19.1 ms | 23.6 to 19.3 ms |
| An EXL3 prompt kernel that reads each strip from memory once for a whole group of threads; the step after the experts in one launch | 26.2 to 24.4 s | 0.55 to 0.51 s | within the bar | within the bar |
| The six-row EXL3 kernel in a much smaller program | within the bar | within the bar | 19.0 to 18.4 ms | 19.2 to 18.5 ms |
| Cached memory given back every 8,192 rows instead of every 2,048 | 24.4 to 22.6 s | within the bar | within the bar | within the bar |
| Blocks handed between the boards by the copy engines; the next block's inputs made while one computes; experts of a block chosen once | 22.5 to 19.6 s | within the bar | 17.6 to 17.2 ms | within the bar |
| The start of a round in one launch, quarters of the attention projections, turns cut at 512 rows | 19.6 to 18.9 s | 0.49 to 0.46 s | 17.2 to 16.9 ms | 17.0 to 16.6 ms |
| The two forms of experts side by side; a block's data stays in place between the boards; seven smaller steps | within the bar | within the bar | 17.5 to 17.1 ms | 17.7 to 17.2 ms |
| A quarter of the block on each card in attention and norms, half-precision products by cuBLAS, router kernels for six rows | 19.9 to 18.7 s | 0.42 to 0.38 s | 17.0 to 16.6 ms | 17.1 to 16.6 ms |
| Index search in two passes over packed keys, the rest of a six-row round in joined launches, sums without NCCL, a resting chat's memory lent out | 18.6 to 18.0 s | within the bar | 16.6 to 15.5 ms | 16.7 to 15.4 ms |
<!-- end of pairs -->

Two changes are not in the table because they change the answers: which experts run in the model's own format, and the guard for very short
prompts. Two more that change answers are in the list below: `VLLM_V41_LAST_ROWS` and `VLLM_V41_INDEX_BLOCKS`. A guess the drafter doubts gives up its experts (`VLLM_V41_LIVE_ROWS`): prose, sampled, 116.3 to 124.2 tok/s, 6.4 % less time.

The settings below came after the last of these comparisons. Each was measured by itself, on one card or on one board of four, and the whole
model has been measured only with all of them together. Their gains do not add up exactly.

| Added last | Switch | By itself |
|---|---|---|
| The next round prepared behind the running one: while the second board judges a round, the first already works on the next, with words copied from an earlier place in the same chat. If it guessed wrong how many words are kept, the right inputs are ready one launch later | `VLLM_V41_SHADOW` | ESTIMATE: writing 4.4 to 5.1 % faster |
| Guesses copied from an earlier place in the text | `VLLM_V41_COPY_GUESSES` | ESTIMATE: writing 0.7 to 0.9 % faster, most where a chat repeats what it read |
| Near a prompt's end the last layers compute only the rows that are still read | `VLLM_V41_LAST_ROWS=512` | ESTIMATE from measured layers: 44 ms less in a turn of 900 tokens. It changes answers. MEASURED in a replay with the original weights: the loss on a reply's words moves by +0.0005, as much as rounding alone; on running text by +0.0019, small but more than rounding. With 128 rows a reply's words moved by +0.0107, so 128 is out. MEASURED in this server: 160 of 160 questions about long texts right, none lost |
| Past 16,384 tokens, layers 24, 28, 32 and 36 search only the 2,048 blocks of eight places that layer 20 chose for the same token. This is the rule of the published model (`inference/model.py` and `config.json`); before, these layers searched the whole text | `VLLM_V41_INDEX_BLOCKS` | MEASURED on four cards at 252,000 tokens: a layer's search 102 to 37 us in a round, 12 to 1.9 ms in a turn of about 900 tokens. It changes answers in chats past 16,384 tokens, so the whole model was compared with and without it: loss +0.00034 a token there (limit set beforehand: 0.003), and 120 of 120 questions right both ways at 60,000, 130,000 and 250,000 tokens |
| A drafter layer's attention in one launch in place of seven | `VLLM_V41_DRAFT_ATTEND5` | MEASURED: three layers 1,020 to 869 us |
| Smaller programs for the drafter | `VLLM_V41_DRAFT_SLIM5` | MEASURED: three layers 785 to 704 us alone, 674 to 662 us beside the rows above and below |
| One launch in place of two between the halves of a drafter layer | `VLLM_V41_DRAFT_SETTLE5` | MEASURED: 64 and 80 us less a round, about 0.5 % |
| The end of a drafter layer's experts in one launch in place of three | `VLLM_V41_DRAFT_DOWN5` | MEASURED: three layers 870 to 853 us |
| The drafter's weights leave the card's second cache first, so that its programs stay there | none, always | MEASURED: three layers 656 to 633 us |
| The router of a round with one block on each of the card's 80 units | `VLLM_V41_UNIT6` | MEASURED: a whole layer 351.8 to 345.9 us |
| Experts of a round multiplied four rows at a time, without the machine steps for four empty ones | `VLLM_V41_EXL3_ROWS4`, `VLLM_V41_EXL3_NATIVE_ROWS4` | MEASURED: a layer's experts 185 to 182 us, and 182 to 177 us in a second form |
| A dense product of six rows in eight chains in place of four | `VLLM_V41_WIDE6` | MEASURED: 1.8 us less a layer |
| The shared expert's second product of a round in 18 chains in place of one | `VLLM_V41_DOWN_WIDE` | MEASURED: 347.9 to 345.4 us a layer, and about a third as many words off the exact sum |
| Queries of layers 24, 28, 32 and 36 made beside their index search | `VLLM_V41_HIGH_BESIDE` | MEASURED: 396.4 to 391.7 us a layer at 64,000 tokens. ESTIMATE: 19 to 29 us less a round |
| Each product of a round's attention in two sums | `VLLM_V41_TURN2` | MEASURED: 308.9 to 307.9 us a layer, and half the rounding error |
| Experts in the model's own format in one program when a turn is read | `VLLM_V41_EXL3_NATIVE_PROMPT` | MEASURED: a layer 1.57 to 1.46 ms at 900 tokens, 5.51 to 4.97 ms at 4,092. ESTIMATE: 3 to 4 ms less in a turn of 900 |
| The two forms of experts at once on two streams when a turn is read | `VLLM_V41_EXL3_PROMPT_BESIDE` | MEASURED: 0.10 to 0.19 ms less a layer |
| A card multiplies only its own quarter of a turn's router rows | `VLLM_V41_TURN_GATE_NEAR` | MEASURED: a layer's router 0.25 to 0.19 ms at 900 tokens, with half to two thirds of the rounding error. ESTIMATE: 4 to 5 ms less in such a turn |
| The exchange of those quarters in fewer launches | `VLLM_V41_TURN_GATE_LEAN` | MEASURED: 8 to 10 us less a router on the card, 40 to 90 on the host |
| A turn's dense products in smaller tiles, so that all 80 units of a card have work | `VLLM_V41_FEW_ROWS` | MEASURED: one of them 0.17 to 0.07 ms at 128 tokens, 0.23 to 0.16 at 465. ESTIMATE: 2.6 ms less in a turn of 465 |
| Turns from 266 tokens on share the residual among the four cards; before, only from 768 on | `VLLM_V41_QUARTER_FROM=266` | MEASURED: a layer's two transitions 0.62 to 0.38 ms at 494 tokens, 0.93 to 0.54 at 767, the same bytes |
| Engram rows copied out of a mapped file | `VLLM_V41_ENGRAM_MAPPED` | MEASURED: 245 to 40 us a table, on the host |
| The unpacked matrices of the drafter and of the shared expert no longer stay on the card after loading | `VLLM_V41_DOWN_Q5` | MEASURED with two smaller changes, one start before and one after: 117 MiB less in use on a card of the first board, 128 on the second; every answer the same |
| The experts' sum of a prompt chunk added into a buffer that is there already | `VLLM_V41_EXL3_SUM_IN_PLACE` | ESTIMATE from the sizes: 36 to 40 MiB less at a chunk's fullest moment; every answer the same, no gain in speed |
| The shared experts of a prompt chunk run after the routed ones and in their memory | `VLLM_V41_EXL3_SHARED_LAST` | ESTIMATE from the sizes: 40 MiB less for a chunk of 4,092 tokens; every answer the same |
| The first stage gives back what it sent of a prompt chunk as soon as the copy engine has read it | `VLLM_V41_PP_LET_GO` | ESTIMATE from the sizes: 80 MiB less on the first stage for a chunk of 4,092 tokens; every answer the same |
| The room for an unpacked dense matrix of a prompt chunk lasts for one multiply, not for the whole chunk | `VLLM_V41_CALL_ROOMS` | MEASURED, one start without and one with it: at the fullest moment 28 MiB less in use on a card of the first stage and 14 on the second, in prompts of up to about 9,000 and 18,000 tokens. We had expected 48 and 35; every answer the same |
| A prompt chunk's Engram numbers leave the card beside its first layer | `VLLM_V41_ENGRAM_ASK_BESIDE` | ESTIMATE: at most 7.6 ms of a chunk of 470 to 500 ms; every answer the same |
| A sampler table that did not change is not sent to the card again | `VLLM_V41_SAME_BUFFER` | MEASURED on one card: 320 -> 58 µs a step for these tables. A round gets shorter only where the second stage's launches come late; every answer the same |
| No small card program is compiled in the middle of an answer: the server makes them all before its first request, from a list of 245 that comes with the engine (`v41_forms_seed.jsonl`) | `VLLM_V41_FORMS` | MEASURED before it: turns of 128, 494 and about 900 tokens stood still for 1.1, 0.17 and 0.37 s, once for each new form |
| The side buffer of the experts in the model's own format laid into memory that is there already | `VLLM_V41_EXL3_SIDE_IN_SCRATCH` | ESTIMATE from the sizes: 27 MiB less for chunks of up to about 3,900 tokens, nothing at 4,092; every answer the same, no gain in speed |

Tried and closed: letting a launch wait for the slowest of the four cards in another way. No gain. Expert rows laid closer in
the card's memory (`VLLM_V41_EXL3_STRETCH`): it saved memory with the experts alone and cost 122 MiB on the first board in the whole server, so it is off.
Keeping the machine's processors out of their deep sleep while the server runs: no difference that we could show (MEASURED: under 0.1 % in a round and in a follow-up). It is not in the package.
The threads that start the cards' work have a core each (`VLLM_V41_WORKER_CORE`). Giving them the highest priority as well: nothing on a quiet machine, and
worse beside 24 computing programs (MEASURED: a round 15.3 to 19.5 ms, a follow-up 0.41 to 0.76 s). The priority is not in the package.

What we learned on the way:

- **A kernel alone and warm is not the kernel in its layer.** A layer's programs did not fit the instruction cache. Smaller programs
  were no faster in a loop of their own and clearly faster in the server.
- **A board waits for its slowest card.** Work that every card did in full, and then used a quarter of, was a large waste in
  reading a prompt.
- **A kernel that is out can come back.** A few things that lost in November won once the parts around them had changed.

## The first release, 2026-12-21

Each change below was tested alone or in a small group, off, on, on, off, in four separate boots, on 2026-12-21. The
percentages belong to different starting points: do not add them. "Bar" is the larger of 1.8 % and the spread between like
runs.

### In the build

| Change | Switch | Result |
|---|---|---|
| Six-row EXL3 kernel for writing | `VLLM_V41_EXL3_DECODE` | MEASURED: 116.6 to 142.6 tok/s after 1,024 tokens (+22.3 %), 88.7 to 106.9 after a long chat's follow-up (+20.5 %). Five launches a layer instead of six |
| Grouped 64-row EXL3 kernel for reading | `VLLM_V41_EXL3_PREFILL` | MEASURED: follow-up's first token 0.950 to 0.877 s (7.75 % shorter, bar 6.78 %). 131,072 cold: 54.5 to 41.1 s, INCONCLUSIVE under our sensor-gap rule |
| 57 settings built for our 1214 engine: attention, sparse index, projections, gates, Engram transfer, hand-off, slot memory | see `env/final.env` | MEASURED on writing: +7.7 % after 1,024 tokens, +11.0 % after the follow-up. 131,072 cold: 41.3 to 30.3 s, observed only |
| Six-row kernel, shared words; and a CUTLASS multiply for the shared expert on full blocks. Tested together | `VLLM_V41_EXL3_WINDOWS`, `VLLM_V41_SHARED_PREFILL` | Within the bar: writing 1.5 % faster (bar 1.8 %), 131,072 cold 29.7 to 28.9 s (2.5 % shorter, bar 4.5 %), follow-up 1.5 % longer (bar 1.8 %). Kept: exact, and no measurable loss |

The first two kernels were checked against the original on all 160 expert banks, with poisoned buffers, changed routes and
CUDA graph replay, and under compute-sanitizer's memory, race and synchronization tools. The CUTLASS multiply was checked on
all 320 gate and up matrices of the shared experts.

### Left out

| Tried | Why it is out |
|---|---|
| Three prompt chunks in flight for one request (`VLLM_V41_PP_TURN_CHUNKS=3`) | Changes rounding: none of the seven answers stayed the same |
| Releasing cached memory less often (8,192 rows instead of 2,048) | Left a card at 32,429 of 32,494 MiB in the same trial |
| Running layers 17 to 19 of full prompt blocks on the second board, which is mostly waiting during a read | Exact, and all 688 checks of the stored state matched, but no gain shown: one pair 1.2 s faster, the other 1.5 s slower. Costs about 3.8 GiB more on each second-stage card |
| Restoring conversations from disk | After a restart the answer changed. A continuation from memory already differs from a cold read, so this test cannot say whether the disk is at fault |
| A lookup table for decoding the trellis | 1,722 us against 240 us for integer arithmetic on one layer |

## Measuring on power-limited cards

At 185 W a V100 does not hold its top clock through a long read, so reads can only be compared by wall time from like
starting temperatures. Our first sensor script asked every question on every pass and left gaps of over 150 ms across
up to 36 % of a read. Asking two questions every pass and rotating the slow ones kept the four final runs under 5 %,
though one later trial still reached 24 %. Check what your
monitor misses before you trust a clock reading.
