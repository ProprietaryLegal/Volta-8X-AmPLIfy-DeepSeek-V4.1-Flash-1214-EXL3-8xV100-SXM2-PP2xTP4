# Contributing

Bug reports, measurements from other V100 hosts, corrections to our numbers or credits, and pull requests are welcome.

- **A bug:** give the output of `scripts/check.sh`, the commit you cloned, what you changed in `config/`, the lines of
  `build/run/server.log` (or of the log in `build/logs/`) around the failure, and your cards, clocks and power limit. Remove host names and anything from your prompts you would not post publicly.
- **A measurement:** give the prompt length, output length, number of runs, power limit and what else was running. Token
  counts and timings only, never prompt or generated text.
- **A change that affects serving** needs a before-and-after on V100s, or a clear statement that it has none yet.
- Change the engine in `engine/src` and kernels in `kernels/`, not in `kit/`. Keep the licence and headers on files you modify, and add new sources to [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE).

Contributions are licensed under Apache-2.0.
