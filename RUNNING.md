# Running it

Everything the server needs is in this repository or is fetched by its scripts from a public address, with a fixed version and a
checksum. Work in a folder of the clone; nothing is installed outside it except the Ubuntu packages.

```sh
sudo apt-get update && sudo apt-get install -y git
git clone https://github.com/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4 volta-8x
cd volta-8x
sudo apt-get install -y $(cat config/apt-packages.txt)
cp config/settings.env.example config/settings.env     # folders, port, cards: change what you need
scripts/install.sh                                     # every step below, one after the other, to an answering server
```

`install.sh` can be stopped at any time and started again; a finished step is not done twice. A download that breaks off now and then
can be left to itself: `until scripts/weights.sh; do sleep 60; done`. The same by hand:

| Step | What it does | Needs |
|---|---|---|
| `scripts/check.sh` | says what this machine has and what is missing: programs, driver, cards and their NVLink boards, memory, drive. Changes nothing | |
| `scripts/toolchain.sh` | NVIDIA's compiler, CUDA 12.8, 12.6 and 12.4, from NVIDIA's archives into the build folder. No root | 1.9 GB download |
| `scripts/build.sh` | the Python environment (every package by hash), the engine from [`engine/src`](engine/src), the 20 kernel libraries from [`kernels/`](kernels) | 6 GB download, 4 GB of memory for each of `JOBS` compilers, no card |
| `scripts/weights.sh` | the weights, every file and every part checked | 318 GB download |
| `scripts/convert.sh` | the files the server reads | 317 GB, no card |
| `scripts/start.sh` | starts the server and waits until it answers; if it was started before, only waits. Ctrl-C while it loads ends it | eight free cards |
| `scripts/smoke.sh` | six questions with known answers | |
| `scripts/stop.sh` | ends the server and waits until its processes are gone | |

Each script stops with one plain line if something it needs is missing.

**What was not run.** These scripts, with the converted experts they make, have not yet started a server on eight real cards.
The published figures are from the same engine source, switches and dense weights, installed by hand. The 318 GB were not downloaded in
one go.

## What you need

- **Eight Tesla V100-SXM2 with 32 GB** on two NVLink boards of four. PCIe cards, 16 GB cards and boards with missing links do
  not work; the check says which. Good cooling: we stop a run at 80 C.
- **Linux on x86_64**, Ubuntu 24.04 for the package names above.
- **An NVIDIA driver from 550 to 580**, with its proprietary kernel modules (Ubuntu: `nvidia-driver-580`); the open ones (`nvidia-driver-580-open`) do
  not know the V100. 580 is the last series that supports it. No CUDA has to be installed.
- **64 GiB of memory.** Our machine has 1 TB, and what the server does not use holds the Engram file in the page cache; less was
  not tried.
- **Drive space**: 30 GB for the build, 318 GB for the downloaded weights, 317 GB for the converted model. After the conversion the
  downloaded weights can be deleted. The converted model belongs on NVMe: the server reads its Engram table from there while it answers.

## Settings

[`config/settings.env`](config/settings.env.example) holds what differs from machine to machine: folders, address, port, the cards,
the memory limit of a card, the number of compilers. The two other files are the build itself and normally stay as they are:

- [`config/serve.yaml.in`](config/serve.yaml.in): two stages of four cards, 20 layers each, four requests at once, 524,288 tokens of
  context each, DSpark with five guesses, thinking on unless a request says `"chat_template_kwargs": {"thinking": false}`.
- [`config/engine.env`](config/engine.env): the engine's switches, those of the "on" columns in the [README](README.md). The five
  that belong to EXL3 are explained in the [kit's page](kit/EXL3-8CARD-over-PP3KIT23/README.md). Leave `VLLM_V41_STORE` and
  `VLLM_V41_MULTI_ROWS` off: the loader refuses EXL3 with either.

The server listens on `127.0.0.1:8000` and has no password. If you open it to a network, put something in front that asks for one.

## The cards

`scripts/cards.py` finds the two boards by their NVLink connections and prints the eight cards in stage order; `CARDS=` in the
settings overrides it. The first stage does most of the work in a long read, so name the board with the better cooling first.
The four cards of a stage add up their results over NVLink many times in every layer, in half precision, so their order is part of
the arithmetic; the script keeps the bus order.

Between the boards data goes over PCIe. Two things there can go wrong, and `scripts/check.sh` tries them once the engine is built:

- **Access control on PCIe bridges (ACS redirect) or an IOMMU** can make a direct copy between two cards hang. Switch them off in
  the BIOS or start Linux with `iommu=off`.
- **Direct copies between cards behind two different PCIe root ports** lost words on our machine, without any error. So
  `NCCL_P2P_LEVEL=PXB` in `config/engine.env` allows direct copies only below one switch and sends the rest through host memory.
  `NVL` is the careful setting: only NVLink is direct.

Power and clocks are yours to set. The published speeds were measured at 185 W a card, with the memory clock at 1,053 MHz on the
first stage's cards and at the stock 877 MHz on the second's.

## The weights

Two public checkpoints are read, and only the parts that are needed:

| From | What | Bytes |
|---|---|---:|
| [Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) at `982bd4a3` | the routed experts of the 40 layers | 194.8 GB |
| [LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4) at `cfb4d6fa`, whole files | embedding, head, drafter, Engram tables | 115.4 GB |
| the same, by byte range ([`convert/ranges.py`](convert/ranges.py)) | everything in the 40 layers that is not a routed expert | 7.7 GB of 313 |

`scripts/convert.sh` makes four things from them:

| File | How |
|---|---|
| `experts/` | [`convert/experts.py`](convert/experts.py): 160 files, one for each layer and card, 96 whole experts in each. The bits are put in another order and not changed |
| `engram.bin` | [`convert/engram.py`](convert/engram.py): codes and scales side by side in rows of 144 bytes, nothing rounded |
| `dense.gguf` | [`convert/dense.py`](convert/dense.py): Q8_0 and Q5_K by ggml's own quantizer, the rest exact |
| `drafter/` | [`convert/drafter.py`](convert/drafter.py): its shards as they are, with a configuration of their own |

`dense.gguf` and `engram.bin` must have the sha256 of the files we measured with. The names and shapes in `dense.gguf` and four small
integer tables come from a published GGUF of the model's sister release; the script reads 6 MB of it by byte range, no weight.

**Which card holds which expert** is not in the weights. `convert/experts.py` gives the cards of a stage the same number of bytes and
spreads the experts that are asked for often. It estimates how often from the public weights, by sending rows of the embedding
through each layer's router. Our own files used a private count that we do not publish, so your placement, and with it the last
digits of some sums and your speeds, can differ from ours.

## Before you trust it

Read a long prompt twice and compare the answers. Turn the settings off and compare again: they should match byte for byte. Off is
`cat kit/EXL3-8CARD-over-PP3KIT23/env/{base,plain}.env > config/engine.env` and a new start; `git checkout config/engine.env` puts them back. Fill all four slots once and watch the fullest card. Stop on a new Xid line in the
kernel log, an ECC error or 80 C.

## If something goes wrong

- `build/logs/` holds the log of each build step, `build/run/server.log` the server's.
- A start that ends with "out of memory" on a card: something else uses that card, or `CARD_LIMIT_MIB` is higher than your driver leaves free.
- A build that was stopped goes on where it was. After a `git pull`: `scripts/stop.sh`, then `scripts/install.sh`; it builds what changed.
  To start over, delete `build/venv` for the Python packages, `build/engine` and `build/wheel` for the engine, `build/kernels` for the kernel libraries, and run `scripts/build.sh`.
- "Hi" or "Hello" without a system prompt often gets a broken answer: that is the model, not your installation ([README, Limits](README.md#limits)).
  Test with a real question, or run `scripts/smoke.sh`.
- A kernel library is missing or was built for another torch: delete `build/venv/.kernels` and run `scripts/build.sh` again.

The kit of the first release has [its own page](kit/EXL3-8CARD-over-PP3KIT23/README.md), with the programs that check the EXL3 kernels
on one card.
