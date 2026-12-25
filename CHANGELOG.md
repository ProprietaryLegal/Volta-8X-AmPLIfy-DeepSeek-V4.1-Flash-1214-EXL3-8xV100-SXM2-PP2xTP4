# Changelog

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
