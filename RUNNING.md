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
can be left to itself: `until scripts/model.sh; do sleep 60; done`. The same by hand:

| Step | What it does | Needs |
|---|---|---|
| `scripts/check.sh` | says what this machine has and what is missing: programs, driver, cards and their NVLink boards, memory, drive. Once the engine is built it also tries the copies between the cards and says which switches of `config/engine.env` do not go together. Changes nothing | |
| `scripts/toolchain.sh` | NVIDIA's compiler, CUDA 12.8, 12.6 and 12.4, from NVIDIA's archives into the build folder. No root | 1.9 GB download |
| `scripts/build.sh` | the Python environment (every package by hash), the engine from [`engine/src`](engine/src), the 79 kernel libraries from [`kernels/`](kernels) | 6 GB download, 4 GB of memory for each of `JOBS` compilers, no card |
| `scripts/model.sh` | the model: the files of [this build's page](https://huggingface.co/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4), and from [the twelve-card build's](https://huggingface.co/ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1214-NVFP4-12xV100-SXM2-PP3xTP4) the experts in the model's own format, by byte range. Everything is checked | 352 GB download |
| `scripts/weights.sh`, only with `install.sh --convert` | the original weights without the experts, every file and every part checked | 123 GB download |
| `scripts/convert.sh`, only with `install.sh --convert` | the dense weights, the drafter and the Engram tables, made from the original weights; `model.sh` then fetches only the experts | no card |
| `scripts/start.sh` | starts the server and waits until it answers; if it was started before, only waits. Ctrl-C while it loads ends it | eight free cards |
| `scripts/smoke.sh` | six questions with known answers | |
| `scripts/stop.sh` | ends the server and waits until its processes are gone | |

Each script stops with one plain line if something it needs is missing.

**How long a start takes.** On our machine, on 2026-12-26, the very first start answered after 8 minutes 20 seconds: none of the model files was in memory, and the server made 444 small card
programs, which it keeps in `~/.triton/cache`. The second start answered after 6 minutes 37 seconds. It made no program again, but 79 of the 85 GB of expert files had to be read from the drive once more, because other
work had pushed them out of memory. A start with all files still in memory was not timed.

## What you need

- **Eight Tesla V100-SXM2 with 32 GB** on two NVLink boards of four. PCIe cards, 16 GB cards and boards with missing links do
  not work; the check says which. Good cooling: we stop a run at 80 C.
- **Linux on x86_64**, Ubuntu 24.04 for the package names above.
- **An NVIDIA driver from 550 to 580**, with its proprietary kernel modules (Ubuntu: `nvidia-driver-580`); the open ones (`nvidia-driver-580-open`) do
  not know the V100. 580 is the last series that supports it. No CUDA has to be installed.
- **64 GiB of memory.** Our machine has 1 TB, and what the server does not use holds the Engram file in the page cache; less was
  not tried.
- **Drive space**: 30 GB for the build, 352 GB for the model. `--convert` needs another 123 GB until the original
  weights are deleted. The model belongs on NVMe: the server reads its Engram table from there while it answers.

While the server loads, `scripts/start.sh` reads the files in `parts/` (85 GB) into memory, six at a time, if 1.3 times their size is
available; it says so in one line, and with less it leaves the reading to the server.

## Settings

[`config/settings.env`](config/settings.env.example) holds what differs from machine to machine: folders, address, port, the cards,
the memory limit of a card, the number of compilers. The two other files are the build itself and normally stay as they are:

- [`config/serve.yaml.in`](config/serve.yaml.in): two stages of four cards, 20 layers each, four requests at once, 524,288 tokens of
  context each, DSpark with five guesses, thinking on unless a request says `"chat_template_kwargs": {"thinking": false}`.
- [`config/engine.env`](config/engine.env): the engine's switches. Most name one kernel or one step; the settings were tested together.
  After a change run `scripts/check.sh --quick`: it names a switch that lacks another one.
  Leave `VLLM_V41_STORE` and `VLLM_V41_MULTI_ROWS` off: the loader refuses EXL3 with either.
- [`config/official-experts.json`](config/official-experts.json): the experts that run in the model's own format.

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

Power and clocks are yours to set. The published speeds were measured at 230 W on the first four cards, 185 W on the other four, with the memory clock at
1,053 MHz on all eight cards (stock is 877).

## The weights

| File in `MODEL_DIR` | What | Made with |
|---|---|---|
| `parts/`, `experts/` | 7,911 experts in EXL3, 160 files, one for each layer and card, in `parts/`: each expert in four parts, one a card. `experts/` has the two lists | [exllamav3](https://github.com/turboderp-org/exllamav3) and our packer: 7,204 encoded by us from the original weights, 707 taken from [Avifenesh](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) at `982bd4a3`. The packer puts the bits in another order and changes none |
| `official/` | 7,449 experts as DeepSeek published them, 160 files with holes where the others would be: a listing shows 289 GB, the drive holds 140 GB | [`convert/official.py`](convert/official.py) fetches their bytes from the page of our twelve-card build, which runs all experts in this form |
| `engram.bin` | the Engram tables: codes and scales side by side in rows of 144 bytes, nothing rounded | [`convert/engram.py`](convert/engram.py) |
| `dense.gguf` | the other weights of the 40 layers: Q8_0 and Q5_K by ggml's own quantizer, the rest exact | [`convert/dense.py`](convert/dense.py) |
| `coarse-head/` | a small table made from the drafter's own output head and public texts. It ranks the words of a guess, and only the leaders get their exact score from the head. It changes how many guesses are kept, not the probabilities of the text; 55 MB | [`convert/coarse_head.py`](convert/coarse_head.py), from the output head and from states of the drafter that you record yourself; the file's own states are not published, because they lie beside texts |
| `drafter/` | the drafter's shards as they are, with a configuration of their own | [`convert/drafter.py`](convert/drafter.py) |

Every file is compared with a sha256 of this repository when it is downloaded, and the engine checks the experts again at every start.

`engram.bin`, `dense.gguf` and `drafter/` can also be made on your machine: `scripts/install.sh --convert` downloads 123 GB of
[LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4) at `cfb4d6fa` and gives the same
bytes. The names and shapes in `dense.gguf` and four small integer tables come from a published GGUF of the model's sister release; the script
reads 6 MB of it by byte range, no weight. The experts are downloaded in every case; how ours were encoded, and with which programs: [`convert/experts`](convert/experts/).

Every card of a stage holds about a quarter of each expert. The cards of a stage get the same number of bytes, and experts that public text asks for
often are spread.

## Before you trust it

Read a long prompt twice and compare the answers: greedy, on an idle server, they should be the same. Fill all four slots once and watch the fullest card. Stop on a new Xid line in the
kernel log, an ECC error or 80 C.

## If something goes wrong

If a kernel fails to build, gives wrong answers or runs slowly, see [LLM-README.md](LLM-README.md).

- `build/logs/` holds the log of each build step, `build/run/server.log` the server's.
- A start that ends with "out of memory" on a card: something else uses that card, or `CARD_LIMIT_MIB` is higher than your driver leaves free.
- A build that was stopped goes on where it was. After a `git pull`: `scripts/stop.sh`, then `scripts/install.sh`; it builds what changed.
  If you have the model of before 2026-12-26, delete `experts/` in `MODEL_DIR` first; the other files stay.
  To start over, delete `build/venv` for the Python packages, `build/engine` and `build/wheel` for the engine, `build/kernels` for the kernel libraries, and run `scripts/build.sh`.
- A kernel library is missing or was built for another torch: delete `build/kernels` and run `scripts/build.sh` again.

The kit of the first release has [its own page](kit/EXL3-8CARD-over-PP3KIT23/README.md), with the programs that check the EXL3 kernels
on one card.
