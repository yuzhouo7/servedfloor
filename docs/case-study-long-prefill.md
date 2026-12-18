# Case study: a 1M-token cold prefill on MI308X, and where servedfloor misses it

**Result.** For a cold 980,662-token DeepSeek-V4.1-Flash prompt on MI308X (TP4/EP4, 8K chunks), servedfloor 0.6.0 estimated 139.0 s of prefill steps against 112.8 s measured. That looked close because errors cancelled. It priced every layer at every row, although the engine runs half of them on 128 rows (`--replay`). It under-priced the indexer's scoring and left out top-k and the prefix-gather kernels, whose cost grows with position. Correcting the first error alone cut the estimate to 56.6 s. With measured tables for scoring, top-k and the gathers (`--indexer-tables`), the estimate is 84.6 s. The per-position slope is 0.770 against a measured 0.818 ms per 1K positions (6% low), on a run that was not used to build anything. Most of what remains does not grow with position: about 210 ms per 8K step, which this page does not attribute. GLM-5.3 at 971K is still 25% under its measurement, and without a trace that gap cannot be split.

*Estimates on this page are from servedfloor 0.7.0 unless a version is named; what 0.8.0 changes is in the [version note](#reproduce).*

## Setup

- One node, 4 of 8 AMD Instinct MI308X, DeepSeek-V4.1-Flash, TP4/EP4, a locally patched vLLM 0.34 ROCm build with SWA bounded replay and a fused decode kernel, chunked prefill at 8,192 tokens, one cold 980,662-token request with nothing cached. The kernel findings below hold for this build; another build may not run the same gathers.
- **Scenario.** The estimates use `dsv41`'s default `fp8_attention`. The fused kernel these runs enabled is a decode path; prefill steps run the projections as separate GEMMs. With `--scenario fp8_attention_mono` the slope is the same and the intercept 298 instead of 331 ms.
- **Profiled run.** Kineto traces of requests re-sent with 0, 262K, 524K, 786K and 946K tokens cached (each window holds that request's first two prefill steps), plus vLLM's per-step iteration log (`--enable-logging-iteration-details`). The layer counts of the gathers below come from this run.
- **Held-out run.** Another cold 980,662-token run with two arms on one image: the indexer unsplit, and a build that splits each chunk's indexer queries across the 4 ranks (`--prefill-q-split`). It has only iteration logs, and `servedfloor steps LOG` reads them. Nothing on this page was fitted to it.
- **Kernel tables.** Each kernel was timed alone on one GPU with random inputs, in the same image, through vLLM's 512 MiB logits budget where it applies ([bundled-data.md](bundled-data.md)).

The traces and logs are not bundled [measured, not bundled].

## How the estimate moved

`servedfloor steps` on the held-out arms. The measured values are a least-squares line of step time over position, over the 119 full 8K steps.

| | unsplit indexer: sum of steps | intercept | slope (ms / 1K pos) | split queries: sum | slope |
|---|---|---|---|---|---|
| measured | 112.8 s | 544 ms | 0.818 | 84.7 s | 0.333 |
| 0.6.0 (no switches) | 139.0 s | 586 ms | 1.181 | 87.0 s | 0.295 |
| `--replay` | 56.6 s | 333 ms | 0.287 | 43.9 s | 0.072 |
| `--replay --indexer-tables`, scoring table only | 74.1 s | 334 ms | 0.585 | 48.1 s | 0.141 |
| `--replay --indexer-tables`, with top-k and gathers | 84.6 s | 331 ms | 0.770 | 56.0 s | 0.276 |

The split-query column always adds `--prefill-q-split`; the 0.6.0 release had no such switch and charged every rank every query. In that column the 5 full-context layers score 128 replayed rows ÷ 4 ranks = 32 queries, fewer than any measured point, so with the tables they keep their formula (the run reports them as `off-table`). Priced from the table without the split, the slope would be 0.305. `steps` sums the log's 121 prefill steps; `prefill` prices 120 chunks, so it gives 56.5 and 84.5 s for the two `--replay` rows.

The 0.6.0 row's total is within 23% on the unsplit arm and within 3% on the split arm, yet its slope is 44% too high on one and 11% too low on the other. Totals alone would have hidden this. The slope over position separates the costs that grow with the prefix from the costs that do not.

## Per kernel, at 946K

The first 8K step of a request with 946,176 tokens cached, minus an 8K step at position 0, from the profiled run's trace (rank 0; measured figures as in the run's own analysis) and from the tables:

| kernel | calls per step | measured | estimate |
|---|---|---|---|
| indexer scoring (`fp8_mqa_logits`) | 95 | 561 ms | 544 ms |
| top-k (`top_k_per_row_prefill`) | 95 | 84 ms | 73 ms |
| compressed-K dequantise and gather | 38 that grow with the prefix (of 78) | 88 ms | 87 ms |
| indexer-K gather | 8 | 29 ms | 25 ms |

Scoring and top-k run 30 calls on each of the 3 half-context index layers (8,192 rows split by the logits budget) and one on each of the 5 replayed ones (128 rows).

In this build the gathers re-read the request's cached prefix in every step, once per layer, whatever the chunk size. In the trace, the 20 layers from L20 on each gather about the whole prefix (3.04 ms) and the 18 before them about half (1.52 ms). Of the 8 index layers, the 3 half-context ones gather half the indexer K (2.21 ms) and the other 5 all of it (4.42 ms). The model declares these counts (`prefill_gather`); the times come from the table. The compressed-K points stop at 262K tokens, so above that the time scales with tokens: 3.03 ms against 3.04 ms in the trace.

## What is still missed

- **Top-k, 13% low at 946K.** Most of it is in the 5 replayed layers: there top-k over 128 rows and the whole prefix takes 3.1 ms per call in the trace (one of the five 1.0 ms) against 0.81 ms in the table, for a reason not found. The 3 half-context layers are 4% low. The table uses normal-noise scores; on scores the scoring kernel produced from random inputs, the same call takes 4% longer at k = 512 and 12% longer at k = 2,048 (1,024 rows × 131K keys).
- **Indexer-K gather, 13–15% slower per call in the trace than in the table** (4.42 against 3.86 ms over the whole prefix).
- **The slope is still 6% and 17% low on the two arms** (0.770 against 0.818, 0.276 against 0.333), about 3 s over the prompt.
- **About 210 ms per 8K step that does not grow with position** (intercept 331 against 544 ms, on both arms). It is part of every step, so it adds about 25 s over 119 steps. It has not been split: the GEMM, MoE and attention kernels outside the index path have not been compared one by one with the trace, and host time between eager prefill steps is not modelled.
- **GLM-5.3, 971,000 tokens, TP8, with split queries: 174.2 s estimated against 233.5 s measured** (160.8 s before top-k and gathers). That run has neither a trace nor a step log, so the 25% gap is not attributed. The tables used are k = 2,048 top-k and an indexer-K gather on each of GLM's 21 index layers. Another GLM-5.3 trace shows one such gather per index layer and prefill step; that each covers the whole prefix is assumed.
- **Defaults.** The tables stay behind `--indexer-tables`. With them on, GLM-5.3 cold 128K moves from 2.05× to 1.54× under its measurement, but the throughput backtest's median error rises from 2.6% to 4.6%, because its band was fitted with them off ([CHANGELOG](../CHANGELOG.md)).

## Lessons

- **Check the slope, not just the total.** A long prefill's total mixes a per-step constant with a per-position slope. Two arms that differ in one mechanism, here query splitting, show which parts of the estimate move. The split changed both the measured and the estimated slope by 0.49 ms per 1K positions, so the missing cost was not in the split.
- **Measure the missing kernels instead of fitting constants.** One constant fitted to the profiled run would have closed its gap and taught nothing about another run. The top-k and gather points were timed in isolation, and the result was checked against arms that never touched them.
- **A per-step gather turns a cheap kernel into a long-context cost.** Each call is under 5 ms, but the calls run every step, once per layer, over the prefix. At 946K they take 117 ms per 8K step, more than top-k does.

## Reproduce

```bash
servedfloor prefill --model dsv41 --device mi308x --tp 4 --ep 4 --new 980662 --chunk 8192 --replay --indexer-tables
servedfloor prefill --model glm53 --device mi308x --tp 8 --new 971000 --chunk 8192 --prefill-q-split --indexer-tables
servedfloor steps ITERATION_LOG --model dsv41 --device mi308x --tp 4 --ep 4 --replay --indexer-tables
```

*Version note:* the table above records `0.7.0` numbers (when the `steps` logs were evaluated and engine all-reduce above 64 MiB was clamped to the 64 MiB point). With linear last-segment extrapolation above 64 MiB, `dsv41 --replay` gives 57.8 s (was 56.5 s), the two `prefill` commands above give 85.8 s (was 84.5 s) and 177.9 s (was 174.2 s; 24% under 233.5 s, was 25%), and under `--indexer-tables` GLM-5.3 cold 128K moves from 1.99× to 1.50× while the throughput backtest median moves from 2.7% to 4.0% (37/40 inside `[0.85P, 1.15P]`, was 2.6% to 4.6%).
