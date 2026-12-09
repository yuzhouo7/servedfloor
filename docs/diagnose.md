# Reading a serving trace: `diagnose` and `diff`

`servedfloor diagnose` reads torch-profiler (Kineto) traces of a running engine, one file per GPU rank, and compares what the kernels took with the roofline and the minimum kernel duration of a device profile. `servedfloor diff` does the same for a baseline and a candidate trace. Both are stdlib only and run anywhere the trace files are.

## 1. Capture

Profile a short window of steady decode (all requests decoding, none arriving), on every rank, with the engine's own torch profiler. In vLLM that is the built-in profiler: enable it at startup and call the `start_profile` / `stop_profile` endpoints around the window; the option names differ between vLLM releases, so follow the profiling page of your version. A few dozen steps are enough.

Use only the kernel durations of a profiled window, never its wall or step time: with the profiler attached, a graph-mode TP8 engine on MI308X ran at about 3% of its normal steps per second. Take the unprofiled step time from the engine's iteration counter instead (see [validation.md](validation.md#how-each-number-was-measured)).

## 2. Layout

Pass a directory or the files themselves. Recognised names: `*rank*.pt.trace.json[.gz]` in the directory, or `rank<N>/*.pt.trace.json[.gz]` one level down. The rank number is taken from the name.

## 3. Run

```bash
servedfloor diagnose traces/ --model glm53 --device mi308x --tp 8 --batch 8 --ctx 8192 --rows 6 --json report.json
servedfloor diff traces-before/ traces-after/ --model glm53 --device mi308x --tp 8 --batch 8 --ctx 8192 --rows 6
```

Give the same layout (`--tp`, `--ep`, `--batch`, `--ctx`, `--rows`, measured routing with `--expert-touch` / `--rank-touch`) as the traced run, so the roofline per class matches what the engine did.

What it does:

- Splits each rank's timeline into decode steps (graph replays of the target and draft passes, or eager bursts when there are no graphs) and drops prefill chunks and any step that overlaps one.
- Removes rank skew: a rank that waits inside a collective for a slower rank is charged the fastest rank's time for that collective (`min_rank`), and the same for host gaps and for kernels with a fused all-reduce whose arrival time differs strongly across ranks.
- Classifies kernels (`gemm`, `moe`, `attention`, `comm`, `other`) by name and ranks kernel families by milliseconds above max(roofline time, minimum kernel duration), with a generic hint per family.
- Per class: roofline efficiency (`roofline_eff_pct`), achieved bandwidth (`achieved_gbps`), and a gap waterfall from the de-skewed step down to the irreducible floor (the roofline bound plus the de-skewed collective time), with the launch-floor and cross-rank-skew shares as separate buckets.
- `--pmc FILE` adds a rocprofv3 counter summary (JSON, JSONL or CSV) per kernel family.

`diff` aligns the two traces the same way and reports the time saved per class and per kernel family, marked `WIN`, `REGRESSION`, `ELIMINATED` (gone in the candidate) or `NEW`. When host gaps and in-graph bubbles are more than half of either de-skewed step, the profiler has usually stalled graph replay: `diff` says so and withholds `% gain` and "gap closed", which would be shares of the stall; the per-class `delta ms` still holds ([case study](case-study-glm53-mi308x.md#the-profiler-lesson)). The kernel-delta list includes launches inside draft graphs, which the waterfall books under `draft`.

## 4. Numbers to take back into a model spec

- **Kernel counts.** The `calls` per class per step in `report.json` are what `[kernels]` `small_per_layer`, `small_per_draft_layer` and `small_per_step` and the kv-group `kernels` should reproduce. Divide the per-step small-kernel count by the layer count; then run `servedfloor check` on a validation case built from the same run and compare `calls model` with `calls meas`. Counts calibrated this way are not independent evidence for that run.
- **Marginal read rate.** Over many steps of one run with measured routing, regress the unprofiled step time on the bytes the busiest rank reads (for MoE: distinct experts touched times bytes per expert). The slope is a read rate the serving kernels achieve; add it as an `hbm` extra record ([measurement-records.md](measurement-records.md#extra-records-from-serving---extra)). Say in its `what` which run it came from, and do not then use that run as an independent validation case.
