# Measurements, 2026-12-26

Every figure is from this build on eight V100-SXM2 32 GB cards: 230 W on the first four cards, 185 W on the other four, no core clock ceiling, memory clock 1,053 MHz on all eight cards (stock is 877). All text is
public: title 28 of the United States Code, and short tasks in prose, law, code and reasoning. The server was asked over HTTP with token ids, so turning text into tokens is not in the times. The settings
are those of [`config/`](../config), in 3 launches of the server. The numbers are in [`speed.json`](speed.json), from which `tools/make_pages.py` writes this page, the tables of the front page and the
picture. The figures of the first release are in [measurements-2026-12-21.md](measurements-2026-12-21.md).

"Mean (lowest to highest)" is over the runs of a cell. Lengths are rounded; speeds are computed from the exact ones. The last two columns say how the cards ran during that cell, first stage and second stage: watts and core clock are the mean of the
four cards, the heat is the hottest card's. Cells of under a second and a half have the heat only.

## Reading a prompt cold

| Prompt, tokens | Second board helped with, layers | First token, every run, s | Reading, tok/s | First stage | Second stage |
|---:|---:|---:|---:|---|---|
| 1,024 | - | 0.266 / 0.316 | 3,544 | 59 C | 40 C |
| 16,384 | 19 of 19 | 2.032 / 2.084 | 7,962 | 201 W, 1,347 MHz, 63 C | 111 W, 1,493 MHz, 41 C |
| 61,440 | 19 of 19 | 5.681 / 5.811 | 10,694 | 212 W, 1,307 MHz, 63 C | 133 W, 1,493 MHz, 43 C |
| 94,208 | 19 of 19 | 8.221 | 11,459 | 212 W, 1,314 MHz, 55 C | 135 W, 1,481 MHz, 44 C |
| 94,208 | 12 of 19 | 9.230 | 10,207 | 214 W, 1,283 MHz, 64 C | 106 W, 1,504 MHz, 41 C |
| 128,000 | 19 of 19 | 11.038 / 11.276 / 11.229 / 11.312 / 11.024 / 11.068 | 11,457 | 210 W, 1,306 MHz, 63 C | 141 W, 1,478 MHz, 47 C |
| 128,000 | 6 of 19 | 13.359 | 9,555 | 224 W, 1,268 MHz, 64 C | 73 W, 1,509 MHz, 39 C |
| 252,000 | 12 of 19 | 24.239 | 10,392 | 216 W, 1,291 MHz, 57 C | 111 W, 1,485 MHz, 44 C |
| 252,000 | 6 of 19 | 26.915 | 9,359 | 215 W, 1,271 MHz, 63 C | 85 W, 1,502 MHz, 38 C |
| 420,000 | 6 of 19 | 46.683 / 46.848 | 8,989 | 215 W, 1,276 MHz, 62 C | 85 W, 1,488 MHz, 40 C |

A fresh prompt of 128,000 tokens takes about 11 s: 6 reads, 11.0 to 11.3 s. The second board helps the first to read a long prompt, in chat memory that no chat is
using. The server keeps finished chats ready to go on, so beside long ones there is room for fewer of the 19 layers, and the read takes longer: 13.4 s with room for 6. Prompts of 252,000 and 420,000 tokens were
measured only beside kept chats.

The chat of the follow-ups below, 128,000 tokens, was read cold in 11.276 / 11.229 / 11.312 s.

## A follow-up in a chat of 128,000 tokens

The engine has most of the chat already and reads the new tokens and a few before them.

| New tokens | First token, every run, s | First stage | Second stage |
|---:|---:|---|---|
| 900 | 0.321 / 0.337 / 0.332 | 58 C | 44 C |
| 4,200 | 0.727 / 0.734 / 0.725 | 61 C | 43 C |

## Writing, one chat

Answers of up to 500 tokens, two prompts of each kind; reasoning is with thinking on. Every output token after the first piece counts. A round is one step of the model, which checks up to five guessed
tokens and adds one. From 61,440 tokens on, the answers of a row block are the turns of one chat, so it grows by some 4,000 tokens on the way.

| Tokens before | Temperature | Text | Tokens a second | A round, ms | Tokens a round | First stage | Second stage |
|---:|---:|---|---:|---:|---:|---|---|
| 1,024 | 0 | Prose | 187.7 (185.9 to 189.5) | 11.29 | 2.12 | 138 W, 1,530 MHz, 47 C | 140 W, 1,530 MHz, 43 C |
| 1,024 | 0 | Law | 203.5 (184.8 to 222.1) | 11.48 | 2.34 | 142 W, 1,530 MHz, 47 C | 145 W, 1,530 MHz, 43 C |
| 1,024 | 0 | Code | 326.8 (312.2 to 341.5) | 12.24 | 4.00 | 143 W, 1,530 MHz, 48 C | 147 W, 1,530 MHz, 43 C |
| 1,024 | 0 | Reasoning | 237.4 (223.9 to 250.9) | 11.69 | 2.78 | 147 W, 1,530 MHz, 47 C | 147 W, 1,530 MHz, 42 C |
| 1,024 | 0 | All four | 238.9 (184.8 to 341.5) | 11.67 | 2.81 | 142 W, 1,530 MHz, 48 C | 144 W, 1,530 MHz, 43 C |
| 1,024 | 1 | Prose | 179.1 (177.4 to 180.9) | 11.30 | 2.02 | 140 W, 1,530 MHz, 47 C | 143 W, 1,530 MHz, 44 C |
| 1,024 | 1 | Law | 215.0 (211.2 to 218.8) | 11.55 | 2.48 | 144 W, 1,530 MHz, 49 C | 147 W, 1,530 MHz, 44 C |
| 1,024 | 1 | Code | 315.8 (296.9 to 334.7) | 12.30 | 3.89 | 139 W, 1,530 MHz, 47 C | 141 W, 1,530 MHz, 44 C |
| 1,024 | 1 | Reasoning | 247.7 (240.2 to 255.2) | 11.73 | 2.90 | 146 W, 1,530 MHz, 47 C | 148 W, 1,530 MHz, 44 C |
| 1,024 | 1 | All four | 239.4 (177.4 to 334.7) | 11.72 | 2.82 | 143 W, 1,530 MHz, 49 C | 145 W, 1,530 MHz, 44 C |
| 61,440 | 0 | Prose | 181.1 (178.9 to 183.3) | 11.34 | 2.05 | 144 W, 1,530 MHz, 48 C | 144 W, 1,530 MHz, 45 C |
| 61,440 | 0 | Law | 208.5 (187.6 to 229.5) | 11.44 | 2.39 | 145 W, 1,530 MHz, 47 C | 145 W, 1,530 MHz, 45 C |
| 61,440 | 0 | Code | 313.9 (298.4 to 329.5) | 12.17 | 3.82 | 143 W, 1,530 MHz, 48 C | 153 W, 1,530 MHz, 45 C |
| 61,440 | 0 | Reasoning | 265.9 (234.1 to 297.8) | 11.72 | 3.12 | 148 W, 1,530 MHz, 49 C | 147 W, 1,530 MHz, 45 C |
| 61,440 | 0 | All four | 242.4 (178.9 to 329.5) | 11.67 | 2.85 | 145 W, 1,530 MHz, 49 C | 147 W, 1,530 MHz, 45 C |
| 61,440 | 1 | Prose | 177.0 (173.6 to 180.4) | 11.37 | 2.01 | 142 W, 1,530 MHz, 50 C | 146 W, 1,530 MHz, 46 C |
| 61,440 | 1 | Law | 205.0 (196.5 to 213.6) | 11.50 | 2.36 | 145 W, 1,530 MHz, 48 C | 144 W, 1,530 MHz, 46 C |
| 61,440 | 1 | Code | 281.2 (271.3 to 291.1) | 12.01 | 3.38 | 152 W, 1,530 MHz, 48 C | 152 W, 1,530 MHz, 46 C |
| 61,440 | 1 | Reasoning | 247.8 (229.4 to 266.2) | 11.78 | 2.92 | 145 W, 1,530 MHz, 48 C | 149 W, 1,530 MHz, 45 C |
| 61,440 | 1 | All four | 227.7 (173.6 to 291.1) | 11.67 | 2.67 | 145 W, 1,530 MHz, 50 C | 147 W, 1,530 MHz, 46 C |
| 128,000 | 0 | Prose | 183.0 (176.4 to 189.6) | 11.36 | 2.08 | 142 W, 1,530 MHz, 50 C | 145 W, 1,530 MHz, 46 C |
| 128,000 | 0 | Law | 211.7 (197.8 to 225.6) | 11.50 | 2.44 | 143 W, 1,530 MHz, 49 C | 144 W, 1,530 MHz, 46 C |
| 128,000 | 0 | Code | 318.7 (306.9 to 330.5) | 12.25 | 3.90 | 151 W, 1,530 MHz, 49 C | 154 W, 1,530 MHz, 47 C |
| 128,000 | 0 | Reasoning | 265.5 (243.2 to 287.7) | 11.76 | 3.12 | 152 W, 1,530 MHz, 50 C | 149 W, 1,529 MHz, 46 C |
| 128,000 | 0 | All four | 244.7 (176.4 to 330.5) | 11.72 | 2.89 | 146 W, 1,530 MHz, 50 C | 147 W, 1,530 MHz, 47 C |
| 128,000 | 1 | Prose | 178.1 (171.5 to 184.6) | 11.43 | 2.04 | 143 W, 1,530 MHz, 50 C | 147 W, 1,530 MHz, 47 C |
| 128,000 | 1 | Law | 211.8 (194.0 to 229.6) | 11.55 | 2.45 | 140 W, 1,530 MHz, 49 C | 144 W, 1,530 MHz, 47 C |
| 128,000 | 1 | Code | 313.0 (305.6 to 320.5) | 12.27 | 3.84 | 150 W, 1,530 MHz, 50 C | 149 W, 1,530 MHz, 47 C |
| 128,000 | 1 | Reasoning | 257.9 (232.8 to 283.0) | 11.80 | 3.05 | 146 W, 1,530 MHz, 50 C | 148 W, 1,530 MHz, 47 C |
| 128,000 | 1 | All four | 240.2 (171.5 to 320.5) | 11.76 | 2.84 | 144 W, 1,530 MHz, 50 C | 147 W, 1,530 MHz, 47 C |
| 252,000 | 0 | Prose | 173.0 (166.5 to 179.6) | 11.51 | 1.99 | 143 W, 1,530 MHz, 52 C | 145 W, 1,530 MHz, 46 C |
| 252,000 | 0 | Law | 199.5 (188.2 to 210.7) | 11.60 | 2.31 | 146 W, 1,530 MHz, 50 C | 145 W, 1,530 MHz, 46 C |
| 252,000 | 0 | Code | 291.9 (283.7 to 300.1) | 12.26 | 3.58 | 150 W, 1,530 MHz, 51 C | 148 W, 1,530 MHz, 47 C |
| 252,000 | 0 | Reasoning | 255.7 (219.3 to 292.2) | 11.86 | 3.03 | 147 W, 1,530 MHz, 51 C | 142 W, 1,528 MHz, 46 C |
| 252,000 | 0 | All four | 230.0 (166.5 to 300.1) | 11.81 | 2.73 | 146 W, 1,530 MHz, 52 C | 145 W, 1,530 MHz, 47 C |
| 252,000 | 1 | Prose | 184.3 (171.0 to 197.7) | 11.61 | 2.14 | 144 W, 1,530 MHz, 53 C | 146 W, 1,530 MHz, 46 C |
| 252,000 | 1 | Law | 194.5 (181.7 to 207.2) | 11.66 | 2.27 | 146 W, 1,530 MHz, 51 C | 147 W, 1,530 MHz, 46 C |
| 252,000 | 1 | Code | 281.4 (257.3 to 305.6) | 12.20 | 3.44 | 147 W, 1,530 MHz, 51 C | 149 W, 1,530 MHz, 46 C |
| 252,000 | 1 | Reasoning | 262.1 (236.8 to 287.4) | 11.87 | 3.11 | 155 W, 1,530 MHz, 52 C | 145 W, 1,529 MHz, 46 C |
| 252,000 | 1 | All four | 230.6 (171.0 to 305.6) | 11.84 | 2.74 | 147 W, 1,530 MHz, 53 C | 146 W, 1,530 MHz, 46 C |

## Several chats at once

All prompts are sent together and read cold; then all chats write law together, greedy. Two runs.

| Tokens each | Chats | First chat's first token, s | Last chat's first token, s | Reading in sum, tok/s | First stage | Second stage |
|---:|---:|---:|---:|---:|---|---|
| 1,024 | 1 | 0.27 / 0.27 | 0.27 / 0.27 | 3,851 / 3,798 | 57 C | 47 C |
| 1,024 | 2 | 0.29 / 0.27 | 0.45 / 0.43 | 4,541 / 4,741 | 59 C | 46 C |
| 1,024 | 3 | 0.27 / 0.27 | 0.74 / 0.75 | 4,145 / 4,103 | 59 C | 46 C |
| 1,024 | 4 | 0.27 / 0.30 | 1.05 / 1.43 | 3,915 / 2,868 | 56 C | 44 C |
| 128,000 | 1 | 11.02 / 11.07 | 11.02 / 11.07 | 11,579 / 11,533 | 203 W, 1,306 MHz, 63 C | 149 W, 1,476 MHz, 47 C |
| 128,000 | 2 | 15.30 / 15.33 | 25.65 / 25.68 | 9,947 / 9,943 | 209 W, 1,285 MHz, 64 C | 103 W, 1,483 MHz, 46 C |
| 128,000 | 3 | 15.74 / 15.81 | 40.21 / 40.30 | 9,519 / 9,497 | 216 W, 1,276 MHz, 64 C | 93 W, 1,475 MHz, 45 C |
| 128,000 | 4 | 16.18 / 16.34 | 54.86 / 55.09 | 9,303 / 9,263 | 217 W, 1,273 MHz, 63 C | 87 W, 1,471 MHz, 45 C |

"In sum" adds the chats' own speeds. "Over the whole time" is all their tokens divided by the time from the first chat's first token to the last chat's last.

| Tokens each | Chats | Output, tokens each | Each, tok/s | In sum, tok/s | Over the whole time, tok/s | First stage | Second stage |
|---:|---:|---:|---:|---:|---:|---|---|
| 1,024 | 1 | 768 | 204.4 / 198.0 | 204.4 / 198.0 | 204.4 / 198.0 | 139 W, 1,530 MHz, 54 C | 142 W, 1,530 MHz, 46 C |
| 1,024 | 2 | 768 | 175.0 / 173.6 | 349.9 / 347.2 | 343.9 / 331.2 | 200 W, 1,530 MHz, 59 C | 178 W, 1,455 MHz, 48 C |
| 1,024 | 3 | 768 | 118.0 / 114.9 | 353.9 / 344.6 | 334.4 / 331.8 | 200 W, 1,530 MHz, 59 C | 178 W, 1,458 MHz, 48 C |
| 1,024 | 4 | 768 | 86.1 / 89.7 | 344.6 / 358.6 | 331.4 / 336.6 | 199 W, 1,530 MHz, 59 C | 176 W, 1,450 MHz, 47 C |
| 128,000 | 1 | 768 | 206.9 / 206.5 | 206.9 / 206.5 | 206.9 / 206.5 | 145 W, 1,530 MHz, 56 C | 147 W, 1,530 MHz, 45 C |
| 128,000 | 2 | 768 | 171.0 / 168.6 | 342.0 / 337.1 | 329.6 / 322.3 | 200 W, 1,530 MHz, 61 C | 175 W, 1,455 MHz, 47 C |
| 128,000 | 3 | 768 | 117.5 / 111.2 | 352.4 / 333.6 | 333.0 / 322.4 | 199 W, 1,530 MHz, 61 C | 175 W, 1,455 MHz, 46 C |
| 128,000 | 4 | 768 | 83.2 / 86.9 | 332.7 / 347.5 | 314.1 / 331.9 | 203 W, 1,530 MHz, 60 C | 177 W, 1,458 MHz, 47 C |

## Four full chats

Four prompts of 524,280 tokens at once with 8 output tokens each, one launch: all done in 286.6 s, 7,319 tok/s in sum. Highest memory of each card, MiB:

| Stage | Card 1 | Card 2 | Card 3 | Card 4 | Hottest |
|---|---:|---:|---:|---:|---:|
| First | 32,263 | 32,263 | 32,235 | 32,235 | 66 C |
| Second | 32,083 | 32,019 | 32,201 | 32,003 | 42 C |
