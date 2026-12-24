# Reading a serving trace: `diagnose`, `diff` and the profiled window

`servedfloor diagnose` reads torch-profiler (Kineto) traces of a running engine, one file per GPU rank, and compares what the kernels took with the roofline and the minimum kernel duration of a device profile. `servedfloor diff` does the same for a baseline and a candidate trace. Both are stdlib only and run anywhere the trace files are.

## 1. Capture

Profile a short window of steady decode (all requests decoding, none arriving), on every rank, with the engine's own torch profiler. In vLLM that is the built-in profiler: enable it at startup and call the `start_profile` / `stop_profile` endpoints around the window. The option names differ between vLLM releases, so follow the profiling page of your version. A few dozen steps are enough.

Use only the kernel durations of a profiled window, never its wall or step time: with the profiler attached, a graph-mode TP8 engine on MI308X ran at about 3% of its normal steps per second. Take the unprofiled step time from the engine's iteration counter: `servedfloor window judge` ([section 5](#5-what-the-profiled-window-cost-window-judge)) reads it from the windows either side of the profiled one. [validation.md](validation.md#how-each-number-was-measured) lists how the bundled cases did it.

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
- Removes rank skew: aligns multi-rank collective calls by epoch (`baseTimeNanoseconds`) and 1-call boundary offsets, taking per-call monotonic all-rank wire overlap (`min(end) - max(start)`) instead of a rank-sum minimum (handling rotating slow ranks and fused-sync kernels). Target and draft collectives are separated so `wire_comm_ms` holds target collectives, `draft_wire_comm_ms` reports draft collectives separately, and `sum(cls_meas) == deskewed_kernel_ms`.
- Classifies kernels (`gemm`, `moe`, `attention`, `comm`, `other`) by name and ranks kernel families by milliseconds above max(roofline time, minimum kernel duration), with a generic hint per family (matched against full untruncated kernel names). Model specs may declare `[[diagnose_rules]]` (auto-loaded by `--model`), and `--rules FILE` (same TOML `[[rule]]` format as `rocprof --rules`) takes precedence over both model-bundled and built-in rules.
- Reports multi-stream concurrency: `multi_stream_overlap_ms`, `deskewed_critical_path_ms` (wall-clock interval union across streams), per-stream busy/overlap shares, and `high_overlap_classes` when auxiliary streams overlap ≥25% with the main stream.
- Supports `--include-memops` (include `gpu_memcpy`/`gpu_memset`), `--phase prefill` (analyse prefill chunks instead of decode), fractional `--rows` (≥1.0), and `--tokens T` for adaptive speculative verification.
- Recognises fused multi-pass speculative draft graphs (`model_reference.draft_graphs_fused`): when an engine captures several autoregressive draft passes into fewer graphs and the measured draft kernel call count aligns with the model, `draft` and `step` useful TFLOP/s are computed rather than withheld as `draft_pass_mismatch`.
- Sets `step_summary.skew_dominated` when cross-rank skew exceeds half the de-skewed step or rank kernel sums diverge by more than 2×, warning that collective timings may still reflect arrival jitter and pointing to `servedfloor arrival`. Pass `--unprofiled-ms` to flag `profiler_amplified` when profiled step time exceeds 1.5× the unprofiled step (withholding distorted wire AR).
- Compares the model floor with each class duration (`roofline_eff_pct`) and divides model bytes by that duration (`achieved_gbps`). Both are estimates. Measuring HBM traffic or matrix-unit activity requires hardware counters. Without measured routing, the MoE byte estimate assumes uniform routing.
- Flags a duration below its model floor with `below_model_floor`. The signed difference remains available. The affected roofline and read ratios, step roofline ratios and gap waterfall are null. Check the shape, expert counts and kernel classes before interpreting the gap. In a trace without graphs the draft pass cannot be separated, so its zero is not flagged. For a family with an inconsistent floor the ranking uses only the launch floor. The legacy `implied_moe_touch_ratio` is null because timing alone cannot determine how many experts were touched.
- Sets `step_summary.profiler_dominated` when host gaps and in-graph bubbles exceed half the step. In that case the report withholds step and draft ratios and the gap waterfall. Both rankings omit collectives because they include waiting. Their durations remain in `all_kernels` and the class tables.
- `--pmc FILE` adds a rocprofv3 counter summary (JSON, JSONL or CSV) per kernel family.

`diff` aligns the two traces the same way and reports the time saved per class and per kernel family, marked `WIN`, `REGRESSION`, `ELIMINATED` (gone in the candidate) or `NEW`. When either trace is `profiler_dominated`, `profiler_amplified`, `skew_dominated`, or has a component-sum mismatch >1%, `diff` sets `withheld=true` and withholds untrusted `% gain` and "gap closed" attribution shares (the per-class `delta ms` still holds; [case study](case-study-glm53-mi308x.md#the-profiler-lesson)). The kernel-delta list includes launches inside draft graphs, which the waterfall books under `draft`.

### Useful TFLOP/s per rank

With both a model and a device, `diagnose` prints estimated useful TFLOP/s for each kernel class and the full step. The numerator counts the model's matrix products and attention work for one rank, including speculative computation. A multiply-add counts as two FLOPs. The denominator is the corresponding de-skewed time, including any sorting, reduction or other auxiliary kernels in the class. A main kernel on its own can have a higher rate.

The JSON entries `classes[].compute` and `step_summary.compute` include `flops_per_rank`, `flops_by_format`, `useful_tflops`, two reference rates and the percentage of each reached. Precision follows the model's `compute_format` and attention group settings. During decode, exact `bmm_ops` replacements take their declared precision: GLM's two BF16 absorbed MLA products replace the FP8 KV projection without changing the total FLOP count. The W_UV product is GEMM work; a kernel that fuses it into attention puts its time in the attention class, so that class then carries work the model books under GEMM.

A mixed reference uses total FLOPs divided by the sum of each format's FLOPs divided by its peak. These are model assumptions. A trace alone cannot verify the instruction mix or measure hardware occupancy. The class roofline floors, `decode` and its bounds keep the model's `compute_format` for these products: the precision change applies to the TFLOP/s references only.

- `measured_peak_tflops` uses the device profile's best GEMM measurements by format. `pct_of_measured_peak` compares useful work with those measurements.
- `board_peak_tflops` and `pct_of_board_peak` use a separate dense theoretical limit. An explicit device or measurement `info` field such as `"board_peak_tflops": {"bf16": 232.6528, "fp8": 465.3056}` takes precedence. Missing formats have no percentage. For AMD Instinct MI308X with 80 CUs, absent an explicit field, the report estimates these limits using the [1.42 GHz maximum clock](bundled-data.md) and [AMD's CDNA 3 dense operations per CU per cycle](https://rocm.docs.amd.com/en/docs-6.2.4/conceptual/gpu-arch/mi300.html), 2048 for BF16 and 4096 for FP8. The calculation assumes all CUs issue matrix instructions at that clock. It changes neither the measured profile nor the roofline. See `model_reference.board_peak_source`.

An observed percentage above 100% of a measured GEMM reference sets `above_measured_reference` and retains the rate. A new kernel can beat a benchmark. Without a theoretical figure, treat the flag as a prompt to check the work and timing assumptions.

A missing or inconsistent sample gives a null rate and a `withheld_reason`. This includes rates above the modeled theoretical peak, draft kernels inseparable from the target and profiler-dominated step or draft times. A class below the estimated memory time may still show its compute rate: top-k fixes useful expert work while the number of distinct experts controls the weight read estimate. A low percentage alone cannot establish how much faster a bandwidth-limited workload can run.

### A prefill burst against the estimate

`--phase prefill` with `--model` and `--new N` (the prompt tokens each burst prefills; add `--cached` and `--chunk` when they are not 0 and 8,192) compares the burst with `servedfloor prefill` for the same tokens, class by class, summed over its chunks:

```bash
servedfloor diagnose traces/ --phase prefill --model qwen3-32b --device mynode.json --tp 4 --new 8192 --unprofiled-ms 1840
```

It also prints the rate the small kernels (norms, activation functions, KV-cache writes) moved the spec's `[activations]` bytes at, when that is more than 10% off the rate the estimate used. `servedfloor-collect` cannot measure this rate, because it belongs to the engine's own fused kernels, so a freshly collected profile prices those bytes at the read rate and its prefill estimates run low. Put the printed `activation` record in a file and rebuild the profile with `servedfloor device --extra`. In the [second blind test](../examples/prereg/qwen3-32b-mi308x/results/) this was about half of the 4–6% by which prefill was under-estimated.

### "Below model floor"

A class faster than its floor withholds the roofline ratios. The report now says which of two things it is. If every such class implies a read rate at most 15% above the profile's, the profile's rate is only a measured rate that this kernel beats (common with a collected profile, whose read rate is the stream micro-benchmark), and the model is not contradicted. Further above, but within the board's rate, it cannot tell that from missing kernels and says so. Beyond the board's rate the shapes, routing or kernel classes do not match the trace.

## 3b. Multi-rank collective arrival skew: `arrival`

When `diagnose` flags `skew_dominated`, or when investigating collective time in prefill or decode traces, `servedfloor arrival` aligns matching collective barriers across ranks (by `hipGraphLaunch` / `cudaGraphLaunch` correlation in graph mode, or by overlapping collective intervals in eager mode):

```bash
servedfloor arrival traces/ --top 10 --json arrival.json
servedfloor arrival traces/ --ar-pattern "cross_device_reduce" --unprofiled-ms 45.0 --strict
```

For each aligned collective site it splits collective duration into:

- **arrival spread (wait)**: `max(start) - min(start)` across ranks — how long early ranks waited for the last rank to reach the barrier;
- **all-rank wire overlap**: `min(end) - max(start)` — collective execution while all ranks are inside the barrier;
- **barrier end spread**: `max(end) - min(end)` — coherence check (sites exceeding `--max-end-spread-us`, default 1,000 µs, or failing overlap/signature checks are rejected or fail under `--strict`);
- **host launch vs in-graph compute skew** (graph mode): compares `GraphLaunch` CPU submission timestamps, first-kernel GPU starts, and first-kernel-to-AR / inter-AR GPU durations across ranks, reporting `skew_split` (`host_submit_skew` vs `device_arrival_skew` and `host_skew_absorbed`).

All timings describe *instrumented* intervals; pass `--unprofiled-ms` to compare per-step instrumented duration (normalised by `steps_in_span`) and flag profiler-amplified skew (>1.2× unprofiled step).

## 4. Numbers to take back into a model spec

- **Kernel counts.** The `calls` per class per step in `report.json` are what `[kernels]` `small_per_layer`, `small_per_draft_layer` and `small_per_step` and the kv-group `kernels` should reproduce. Divide the per-step small-kernel count by the layer count; then run `servedfloor check` on a validation case built from the same run and compare `calls model` with `calls meas`. Counts calibrated this way are not independent evidence for that run.
- **Marginal read rate.** Over many steps of one run with measured routing, regress the unprofiled step time on the bytes the busiest rank reads (for MoE: distinct experts touched times bytes per expert). The slope is a read rate the serving kernels achieve; add it as an `hbm` extra record ([measurement-records.md](measurement-records.md#extra-records-from-serving---extra)). Say in its `what` which run it came from, and do not then use that run as an independent validation case.

## 5. What the profiled window cost: `window judge`

A profiler can change how an engine executes. When an engine replays captured GPU graphs, attaching a kernel tracer can make the graph replay node by node. Dividing such a window's wall time by its steps is then wrong by more than an order of magnitude. A profiled window gives two kinds of number:

- **kernel durations and call counts**: usable even from a perturbed window;
- **wall time, step time, steps per second**: usable only if the window ran like its unprofiled neighbours.

`window judge` decides the second. Whenever both neighbours have a step rate it reports their unprofiled step time (`unprofiled_step_ms`), the one to put next to the kernel durations.

```bash
servedfloor window sample --url http://127.0.0.1:8000/metrics --seconds 320 --out samples.jsonl &   # start before the load settles
# ... start the profiler, wait, stop it; note the four epoch times ...
servedfloor window judge samples.jsonl --t0 <start> --t1 <stop> --guard-t0 <start sent> --guard-t1 <stop returned> --json window.json
```

`window sample` appends one row per second: the engine's iteration counter, generated tokens, running and waiting requests. The metric names default to vLLM's; `--steps-metric` and the others name another engine's. `window judge` exits 0 when the window is usable and 1 when it is not.

The rule:

- The *before* neighbour is the `--window-s` seconds (default 20) ending at the start guard, the *after* neighbour the same length starting at the stop guard. The guards are when the start-profile request was *sent* and when the stop-profile request *returned*. A profiler can stall the engine for seconds while it starts or flushes its traces. Without the guards that stall lands in a neighbour, which then is no reference.
- `NO_STEP_RATE`: a neighbour or the window has no step rate, or a neighbour's samples do not cover it (they span less than 90% of `--window-s` minus one sampling period, and never less than half of it). One good neighbour does not stand in for a missing one.
- `NEIGHBOURS_DIFFER`: the slower neighbour is more than `--max-slowdown` (default 5%) below the faster one. The load was not steady, so there is no reference.
- `SLOWDOWN`: the window is more than `--max-slowdown` below *either* neighbour. The mean of the two is reported but not used for the verdict: a window can be within the bound of the mean and outside it against one side.
- `LOAD_NOT_STEADY`: some window had fewer running requests than `--min-running`, or the engine exports no running-requests metric. For such an engine pass `--min-running 0`, which skips this check.
- `PREFILL_CONTAMINATION`: prompt-token counters increased inside the judged windows (including across mid-window counter resets), indicating mixed prefill steps contaminated a pure-decode capture. Pass `--allow-mixed` when intentionally judging a mixed prefill/decode window.
- `QUEUEING_DETECTED`: waiting-request count exceeded `--max-waiting` (default 0) in a window.

The yardstick is steps per second, not tokens per second. With speculative decoding the tokens accepted per step drift between adjacent windows of the same run while the step rate holds, so a token rate would flag windows that ran normally and pass ones that did not.

## 6. rocprofv3 kernel traces: `rocprof` and `export`

`diagnose` reads Kineto traces. When what you have is `rocprofv3 --kernel-trace --output-format json` output (one file per process), `servedfloor rocprof` sums kernel time and calls by class and `servedfloor export` turns that summary into the two inputs that otherwise have to be assembled by hand:

```bash
servedfloor rocprof traces/ --expect-ranks 8 --json summary.json
servedfloor export extra summary.json --what "node1, engine X, 8K decode" --ranks 8 --collective-bytes 65536 --out extra.jsonl
servedfloor device --records node1/records.jsonl --name node1 --extra extra.jsonl --out node1.json
servedfloor export case summary.json --window window.json --model my-model.toml --tp 8 --batch 8 --ctx 8192 \
    --engine vLLM --engine-version 0.34 --out case.json
servedfloor check --device node1.json case.json
```

- **Classes.** Kernels are classified as `diagnose` classifies them, plus `memcpy` for runtime copies and fills. `--rules FILE` (TOML, `[[rule]]` tables with `class` and `pattern`) names the kernels of your stack; its rules are tried first and may add classes. Profilers often report C++-mangled names (`_ZN...`): write patterns on identifiers, never on `name<`.
- **Collective waits.** Ranks of one engine do not open their trace windows at the same instant, and a traced rank runs slower than one that is not traced yet. The faster rank then spins inside a collective waiting for the slower one, and its trace shows collective calls orders of magnitude longer than the work they do. `rocprof` stratifies collective calls by `(kernel, payload_bucket)`, detects scale-free bimodal wait outliers per stratum, and checks cross-rank concurrent overlap so legitimate long (>1 ms) collectives are preserved while waited calls are counted as one baseline call with excess reported as `comm_wait_ms`.
- **`export extra`** writes [extra records](measurement-records.md#extra-records-from-serving---extra). `kernel_min` is the smallest per-class mean kernel duration (median over ranks; classes with fewer than `--min-calls` calls on a rank, and `comm` / `memcpy`, are skipped). `collective` is the median un-waited collective call. The message size is not in a kernel trace: give it with `--collective-bytes` (for a tensor-parallel all-reduce of hidden states: batch rows × hidden size × bytes per element), or no collective record is written.
- **`export case`** writes a [validation case](validation-case.md). It divides per-rank class totals by the number of engine steps inside the profiled window. That count comes from the window's own step rate times `t0..t1` (or `--steps`), so `t0..t1` must be the period the tracer collected. `export case` warns when the traces span more than 20% longer or shorter, and when the window holds fewer than 20 steps, where one partial step moves every count past `COUNT_DRIFT`'s 10%. The *step time* comes from the neighbours (or `--step-ms`). A verdict with `NO_STEP_RATE`, `NEIGHBOURS_DIFFER` or `LOAD_NOT_STEADY` has no reference and is refused; a `SLOWDOWN` of the window itself does not affect the step time. `--engine` and `--engine-version` record the stack, so `check` can note a model whose counts were calibrated on another. Classes outside `check`'s own are mapped to `other`. Classes whose model counts you then calibrate from this case are not independent evidence for it.
- A kernel-trace summary sums a whole trace file. It does not split decode from prefill or target from draft passes as `diagnose` does, so draft-pass kernels are booked under their own classes, not `draft`. Profile a window of steady decode. For a model with draft passes (`--rows` > 1) `check` then shows `draft` with the model's calls and none measured, and the draft kernels inflate the other classes, so most classes are flagged `COUNT_DRIFT` with nothing wrong in the stack. Compare such a case with `diagnose`, or read only the target-model classes with care.

## 6b. Step times without a profiler: `steps`

vLLM logs one line per engine step with `--enable-logging-iteration-details` (`Iteration(N): … context tokens, … generation requests, … generation tokens, iteration elapsed time: … ms`). Nothing is profiled, so these times are the engine's own. `servedfloor steps LOG` sorts the steps into pure decode, prefill and mixed (prefill and decode rows in one step). For the steps that carry context tokens it fits a line of step time over position, the context tokens of the steps before. It reports the intercept and the slope (ms per 1K positions) over the full chunks.

The position is the sum of the context tokens of every earlier step in the log, so it is right for one long prompt prefilled chunk by chunk from an empty cache; `steps` flags multi-prompt boundaries when prompt sequences reset or interleave, and supports pure-decode batch bucketing (with `--ctx` to compare decode buckets against `decode` estimates) as well as `--replay` divergence warnings when `--replay` is enabled on a model without `[prefill_replay]`.

With `--model`, every such step is also estimated at its own chunk, position and decode rows (generation tokens ÷ generation requests), with the `prefill` switches (`--prefill-q-split`, `--replay`, `--indexer-tables`). The same line and the median step in each tenth of the positions are then printed beside the measured ones:

```bash
servedfloor steps iter.log --model dsv41 --device mi308x --tp 4 --ep 4 --replay --indexer-tables
```

On a cold 980,662-token DeepSeek-V4.1-Flash prompt (a locally patched vLLM 0.34 ROCm build, MI308X, a log that is not bundled), the measured slope is 0.818 ms per 1K positions and the estimate's 0.770. The same run with the indexer's queries split across ranks measured 0.333; the estimate with `--prefill-q-split` gives 0.276. The split moves both by 0.49. See the [case study](case-study-long-prefill.md) for what the estimate still misses.

## 7. What was observed about the profilers

Observed with vLLM 0.33 and 0.34 ROCm builds on AMD Instinct MI308X, tensor-parallel over eight GPUs. Check them on your stack.

- Inside both a rocprofv3 kernel-trace window and a torch-profiler window the engine ran at about 3% of its normal steps per second. The kernel durations recorded in those windows were still usable ([case study](case-study-glm53-mi308x.md#the-profiler-lesson)).
- `rocprofv3 --attach` could not attach to the running engine: PyTorch loads the rocprofiler SDK at start-up, and attachment is only enabled when no SDK tool is already active.
- rocprofv3 loaded at launch with `--collection-period` had no measurable cost outside the collection window. Pass `--disable-signal-handlers true` and give the engine's workers time to shut down, or the trace files are not written.
- The torch profiler (GPU activity only) perturbed the window about as much, and stopping it stalled the engine for several seconds, which is why `window judge` takes guard bounds.
