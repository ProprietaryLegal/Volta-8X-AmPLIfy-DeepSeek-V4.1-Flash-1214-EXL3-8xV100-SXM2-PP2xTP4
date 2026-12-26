# Not published

Nothing here is needed to build, start or use the server: that is all in the repository ([RUNNING.md](RUNNING.md)). This page lists
what else we have around the build and why it is not here.

- **The program that saved what the experts are given, and those rows.** The encoder that used them is in [`convert/experts`](convert/experts/), with the list of texts. The program hooks into our
  test driver; the rows are 213 GB made from texts of many licences.
- **The counts from public text and the program that chose with them** which expert gets which form. It weighs the kinds of text for one use. What came out is in `config/official-experts.json` and in
  the experts' own index.
- **The test driver and the sensor script.** They name our machine's cards and folders. What they measured is in
  [docs/measurements.md](docs/measurements.md).
- **The captured inputs, answers and scores.** We do not publish generated text.
- **Compiled libraries.** `scripts/build.sh` builds them.
- **The version that runs three layers on the second board.** It showed no gain ([docs/what-worked.md](docs/what-worked.md)).
