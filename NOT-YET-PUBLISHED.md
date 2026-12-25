# Not published

Nothing here is needed to build, start or use the server: that is all in the repository ([RUNNING.md](RUNNING.md)). This page lists
what else we have around the build and why it is not here.

- **The count that placed our own experts**, and the files packed with it. The count comes from private use. `convert/experts.py` makes
  one from the public weights.
- **The test driver and the sensor script.** They name our machine's cards and folders. What they measured is in
  [docs/measurements.md](docs/measurements.md).
- **The captured inputs, answers and scores.** We do not publish generated text.
- **Compiled libraries.** `scripts/build.sh` builds them.
- **The version that runs three layers on the second board.** It showed no gain ([docs/what-worked.md](docs/what-worked.md)).
