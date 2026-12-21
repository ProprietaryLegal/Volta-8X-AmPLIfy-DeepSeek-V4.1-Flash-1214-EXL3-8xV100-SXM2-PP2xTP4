# What worked, and what did not

Each change below was tested alone or in a small group, off, on, on, off, in four separate boots, on 2026-12-21. The
percentages belong to different starting points: do not add them. "Bar" is the larger of 1.8 % and the spread between like
runs.

## In the build

| Change | Switch | Result |
|---|---|---|
| Six-row EXL3 kernel for writing | `VLLM_V41_EXL3_DECODE` | MEASURED: 116.6 to 142.6 tok/s after 1,024 tokens (+22.3 %), 88.7 to 106.9 after a long chat's follow-up (+20.5 %). Five launches a layer instead of six |
| Grouped 64-row EXL3 kernel for reading | `VLLM_V41_EXL3_PREFILL` | MEASURED: follow-up's first token 0.950 to 0.877 s (7.75 % shorter, bar 6.78 %). 131,072 cold: 54.5 to 41.1 s, INCONCLUSIVE under our sensor-gap rule |
| 57 settings built for our 1214 engine: attention, sparse index, projections, gates, Engram transfer, hand-off, slot memory | see `env/final.env` | MEASURED on writing: +7.7 % after 1,024 tokens, +11.0 % after the follow-up. 131,072 cold: 41.3 to 30.3 s, observed only |
| Six-row kernel, shared words; and a CUTLASS multiply for the shared expert on full blocks. Tested together | `VLLM_V41_EXL3_WINDOWS`, `VLLM_V41_SHARED_PREFILL` | Within the bar: writing 1.5 % faster (bar 1.8 %), 131,072 cold 29.7 to 28.9 s (2.5 % shorter, bar 4.5 %), follow-up 1.5 % longer (bar 1.8 %). Kept: exact, and no measurable loss |

The first two kernels were checked against the original on all 160 expert banks, with poisoned buffers, changed routes and
CUDA graph replay, and under compute-sanitizer's memory, race and synchronization tools. The CUTLASS multiply was checked on
all 320 gate and up matrices of the shared experts.

## Left out

| Tried | Why it is out |
|---|---|
| Three prompt chunks in flight for one request (`VLLM_V41_PP_TURN_CHUNKS=3`) | Changes rounding: none of the seven answers stayed the same |
| Releasing cached memory less often (8,192 rows instead of 2,048) | Left a card at 32,429 of 32,494 MiB in the same trial |
| Running layers 17 to 19 of full prompt blocks on the second board, which is mostly waiting during a read | Exact, and all 688 checks of the stored state matched, but no gain shown: one pair 1.2 s faster, the other 1.5 s slower. Costs about 3.8 GiB more on each second-stage card |
| Restoring conversations from disk | After a restart the answer changed. A continuation from memory already differs from a cold read, so this test cannot say whether the disk is at fault |
| A lookup table for decoding the trellis | 1,722 us against 240 us for integer arithmetic on one layer |

## Measuring on power-limited cards

At 185 W a V100 does not hold its top clock through a long read, so reads can only be compared by wall time from like
starting temperatures. Our first sensor script asked every question on every pass and left gaps of over 150 ms across
up to 36 % of a read. Asking two questions every pass and rotating the slow ones kept the four final runs under 5 %,
though one later trial still reached 24 %. Check what your
monitor misses before you trust a clock reading.
