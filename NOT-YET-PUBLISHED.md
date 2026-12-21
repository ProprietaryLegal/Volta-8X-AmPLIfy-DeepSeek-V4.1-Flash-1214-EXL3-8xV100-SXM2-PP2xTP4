# Not yet published

- **Parts of the engine this build needs.** Kit 23 of Volta 12X AmPLIfy withholds the conversation store's eight modules,
  among them `models/deepseek_v41/kv_store.py`, which also holds the four slots' memory. Without it the published files do
  not boot this build. [Its list](https://github.com/ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1214-NVFP4-12xV100-SXM2-PP3xTP4/blob/main/NOT-YET-PUBLISHED.md)
  gives the reasons.
- **One changed file of this build**, `v1/core/sched/v41_store_files.py`: it ties a stored conversation to the expert files.
  It is one of those eight modules, and the store is off here.
- **Compiled libraries.** Build them with `build.sh`.
- **Our packed experts and the count used to place them.** The count comes from private use. `routes.py` makes a public one.
- **The converters** for the dense weights, the Engram table and the drafter.
- **The launcher, the test driver and the sensor script.** They name our host's cards and folders.
- **The captured inputs, answers and scores.** We do not publish generated text.
- **The version that runs three layers on the second board.** It showed no gain
  ([docs/what-worked.md](docs/what-worked.md)).
