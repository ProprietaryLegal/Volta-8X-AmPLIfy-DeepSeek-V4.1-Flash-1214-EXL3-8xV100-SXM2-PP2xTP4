# Running it

These are the steps we ran, with our host's own paths replaced: `<engine>` is the engine's source tree, `<models>` the
model files, `<banks>` the packed experts. Read [NOT-YET-PUBLISHED.md](NOT-YET-PUBLISHED.md) first: the published files
alone do not boot the whole build.

## 1. The engine

The base is the engine of PLI Labs' V100 builds at commit `f20d155`, with the published kit
[`PP3KIT23-over-cut`](https://github.com/ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1214-NVFP4-12xV100-SXM2-PP3xTP4/tree/main/kit/PP3KIT23-over-cut)
(release `b9adbb5`) over it. Then apply this kit to both the source tree and the venv, with nothing serving:

```sh
bash kit/EXL3-8CARD-over-PP3KIT23/apply_files.sh <engine>/vllm <venv>/lib/python3.12/site-packages/vllm <backup-dir>
```

It refuses unless every file it replaces has the sha256 in `MANIFEST`, saves the originals and checks the result.
`rollback_files.sh` with the same arguments puts them back. Copy the kit's `tools/exl3_8card/` to `<engine>/tools/`.

## 2. The experts

Download [Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw)
at revision `982bd4a31a`. The packer checks its plan and every layer by sha256 and writes 160 files, one per layer and
card position:

```sh
cd <engine>
python tools/exl3_8card/routes.py <download> counts.npz
python tools/exl3_8card/pack_1214.py <download> counts.npz <banks>
python tools/exl3_8card/pack_1214.py <download> counts.npz <banks> --verify
```

`counts.npz` only decides which card holds which expert, to even out the load. `routes.py` makes one from the public
weights. Our own banks used a private count that we do not publish, so your placement, and with it the last digits of some
sums and your speeds, can differ from ours.

## 3. The libraries

With CUDA 12.x (ours was 12.8):

```sh
bash kit/EXL3-8CARD-over-PP3KIT23/build.sh <engine> <cutlass>/include
```

`exl3_decode.so`, `exl3_prefill.so` and `exl3_windows.so` must sit beside `exl3-sm70.so`; `v41_shared4k.so` belongs in the
folder that contains `vllm/`. A switch that is on with its library missing stops with an error. The other engine libraries
come from kit 23's `lib/`.

To check the kernels on one V100, make a reference on the CPU with `oracle.py` (it needs a checkout of
[exllamav3](https://github.com/turboderp-org/exllamav3) at `01194eba`), then run `check_cuda.py` and `check_decode.py`.
`check_prefill.py` needs captured layer inputs, which we do not publish.

## 4. The settings

Load [`env/base.env`](kit/EXL3-8CARD-over-PP3KIT23/env/base.env), then
[`env/final.env`](kit/EXL3-8CARD-over-PP3KIT23/env/final.env), or `env/plain.env` for the "off" control. Clear any other
`VLLM_*` variable first. The profile is [`env/serve.yaml`](kit/EXL3-8CARD-over-PP3KIT23/env/serve.yaml): fill in the
three placeholders.

- The dense weights are 1214 as a Q5_K GGUF, the Engram table is MXFP4 and the drafter is FP8. We converted these with
  tools that are not published.
- `CUDA_VISIBLE_DEVICES` lists the first stage's board, then the second's. The rank order inside a board is part of the
  arithmetic, so keep it fixed.
- The first stage does most of the work in a long read. Give it the board with the better cooling.
- Leave `VLLM_V41_STORE` and `VLLM_V41_MULTI_ROWS` off: the loader refuses EXL3 with either.

## 5. Before you trust it

Read a long prompt twice and compare the answers. Turn the settings off and compare again: they should match byte for
byte. Fill all four slots once and watch the fullest card. Stop on a new Xid line, an ECC error or 80 C.

The server listens on loopback with no key. Put authentication in front of it before you open it to a network.
