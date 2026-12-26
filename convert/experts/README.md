# How our own experts were made

7,204 of the 7,911 EXL3 experts of this build are our own encodings of DeepSeek's weights. This folder has the programs and the list of texts. Nobody needs it to run
the server: `scripts/model.sh` downloads the finished files.

The steps: read public text and keep what each expert is given; encode; choose which expert gets which form; deal the experts over the cards.

## 1. What the experts are given

We ran the model on this build's own engine and saved, for every layer, the input of its experts, the six experts each row goes to and how much each of them counts. Two runs,
213 public documents of at most 4,000 tokens, each read alone. [`texts.tsv`](texts.tsv) names every source with its address, checksum and licence.

| Kind of text | Rows a layer to fit on | From |
|---|---:|---|
| Court opinions | 32,000 | Caselaw Access Project |
| Statutes, rules, regulations | 24,000 | Pile of Law |
| Court filings and contracts | 68,000 | Pile of Law: public dockets, SEC exhibits |
| Books and encyclopedia | 48,000 | Project Gutenberg, Wikipedia |
| Dialogue | 20,000 | Supreme Court arguments, congressional hearings, public chats |
| Source code | 16,000 | Go, Linux, PostgreSQL, TypeScript, Rust, Django, React |
| Conversations with tools, JSON | 67,923 | public answers of this model, public API descriptions |
| Reasoning | 143,096 | public answers of this model with their thinking |
| Together | 419,019 | |

Other documents of the same kinds were kept back to measure the error on. Six science articles (PLOS) were never used for fitting at all.

The files have one form, so rows from another engine do as well: `Lnn-<kind>.fit.safetensors` and `Lnn-<kind>.judge.safetensors` for layer nn, with `x` [n, 5120] FP16,
`ids` [n, 6] int32 and `weights` [n, 6] float32. Our two runs are 213 GB.

## 2. Encoding

[`encode.py`](encode.py) makes one expert after the other with the quantizer of [exllamav3](https://github.com/turboderp-org/exllamav3) 1.7.4, from DeepSeek's own 4-bit values:

- A quarter of the weight lies on the rows that really go to this expert, three quarters on all rows of the layer. Damping 0.3. Each kind of text counts the same, whatever its
  number of rows; reasoning and tools count double. The weights and the damping are the best of seven settings on 24 experts.
- The outputs of the first two matrices are weighted by how much the expert's result depends on them.
- Widths are 2 to 5 bits, one for the two matrices that read the input and one for the third.

It needs one NVIDIA card with 6 GB free, exllamav3 with its own PyTorch (not this build's), and the original checkpoint. Two RTX 3090 made 17 to 19 experts a minute.

```sh
echo '[[7, 13, 2, 2], [7, 15, 2, 3]]' > list.json            # layer, expert, bits of the first two matrices, bits of the third
python encode.py CHECKPOINT ROWS list.json ENCODED           # ENCODED/L07/E013.safetensors, and E013.json with its error by kind of text
python records.py ENCODED DONOR                              # one file a layer, with checksums
```

[`exl3.py`](exl3.py) is a second decoder, written from the format's description. `encode.py` measures the error with it, so a fault of the encoder cannot hide itself.

**What came out.** Squared error of an expert's output as a share of the output, on documents that were not fitted on, against the same experts at the same widths in
[Avifenesh's pack](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw), the only other one we use. Under 1 is closer to the original:

| 2,000 experts of layers 0 to 19 | |
|---|---:|
| Opinions, filings, statutes | 0.63, 0.66, 0.66 |
| Prose, dialogue, source code | 0.73, 0.66, 0.73 |
| Tools, reasoning | 0.87, 0.96 |
| Science, never fitted on | 0.77 |

We fitted to much legal text on purpose. For other work the same programs take other text.

**What a width costs.** Ten experts, each encoded at several widths; error against the same expert at 3 / 3 bits:

| Bits | 2 / 2 | 2 / 3 | 3 / 3 | 3 / 4 | 4 / 4 |
|---|---:|---:|---:|---:|---:|
| Error | 3.9 | 2.4 | 1 | 0.61 | 0.26 |

## 3. Which expert gets which form

An expert can stay in DeepSeek's own 4-bit form, which loses nothing, or take one of the widths above. For each we know the bytes and the error. We counted on public text how
often an expert is asked for and how much it adds to the layer's sum, multiplied, and gave the memory of each card to the experts where it takes away the most harm. Every card of
a stage gets the same bytes, and experts that are often asked for are spread over the four cards.

What came out is in this repository and with the model: [`config/official-experts.json`](../../config/official-experts.json), `exl3_moe_plan.json` (the bits of every expert) and `index.json`
(its card).

## 4. The files the cards read

[`lift_banks.py`](lift_banks.py) puts records in place of others in the packed files, one for each layer and card, and reorders the bits so that a kernel reads a strip of a matrix in a row. It
changes no bit. It begins from a whole pack in that form, which the kit's [`pack_1214.py`](../../kit/EXL3-8CARD-over-PP3KIT23/tools/exl3_8card/pack_1214.py) makes from Avifenesh's.
[`split_banks.py`](split_banks.py) cuts experts into four parts, one a card. Both need only a processor and this build's Python; their first lines say how to call them, and `check` in
each compares every record with its source. Two runs give the same tensors, but the few fields of a file's header may stand in another order, and then its checksum differs.

## What is not here

- **The program that saved the rows.** It hooks into our test driver and its machine. The form of its files is above.
- **The program that chose, and its counts.** It weighs the kinds of text for one use. Its result is published.
- **The rows themselves**, 213 GB made from texts of many licences.
