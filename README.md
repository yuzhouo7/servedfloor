# servedfloor

[![ci](https://github.com/yuzhouo7/servedfloor/actions/workflows/ci.yml/badge.svg)](https://github.com/yuzhouo7/servedfloor/actions/workflows/ci.yml)

servedfloor estimates how long one decode or prefill step of a served LLM should take on a given GPU, and shows class by class where a measured step is slower. It is for people tuning an inference engine or its kernels who need to know which milliseconds are worth chasing.

It prices a step per GPU rank twice:

- **Roofline bound**: bytes the step must read ÷ measured bandwidth, or FLOPs ÷ measured peak.
- **Kernel-level estimate**: every kernel priced from measured times, launches included.

`servedfloor check` lines both up with a profiled step, class by class. Bytes come from the checkpoint's safetensors headers, in the formats the engine serves. Measured profiles of an AMD Instinct MI308X node and one NVIDIA A30 are bundled, and `servedfloor-collect` measures your own GPU on ROCm or CUDA.

It is not a serving simulator. `servedfloor throughput`, calibrated with a few measured decode steps and one time to first token on your stack, turns the estimate into closed-loop output tok/s for a fixed-shape workload. For open-loop arrivals, queueing or variable lengths use a simulator such as [Vidur](https://github.com/microsoft/vidur).

## Install and run

```bash
git clone https://github.com/yuzhouo7/servedfloor && cd servedfloor && pip install .
servedfloor check --device mi308x examples/validation/glm53-hot8k-b1-census.json
```

`pip install servedfloor` installs the commands with the bundled device profiles and model specs; the example cases come with a clone. Pure Python standard library (≥ 3.11), no GPU needed except for the collector. The output of this command is read [below](#reading-a-check).

## How well it is validated

- **Step estimates**: 15 bundled cases, in the figure below. [Validation](https://github.com/yuzhouo7/servedfloor/blob/main/docs/validation.md) says which are independent.
- **Throughput backtest**: 40 closed-loop cells on one MI308X node type, 38 of them GLM-5.3, with the ratios measured on that same stack. Median error 2.6%, max 13.2%. 27 cells come from sessions that supplied no calibration. The ±15% band was set from these 40 cells.
- **Without full calibration**: calibrated from decode steps alone the median error is 20%, and uncalibrated the estimate runs 8–49% above the measured rate. In runs not bundled here, ratios carried to a differently tuned stack came out 21–29% low.
- **Throughput on another node**: 20 GLM-5.3 cells (8K in / 1K out, C1–C8, with and without MTP) were predicted from 8 calibration cases measured on another node. The predictions were registered in a private repository before the run and published afterwards. All 20 landed inside the band: median error 5.2%, max 17.4%, every prediction above its measurement. One cell measured 14.8% below its prediction, 0.2% inside the band ([results](examples/independent/glm53-mi308x-8k1k/), [details](https://github.com/yuzhouo7/servedfloor/blob/main/docs/throughput.md)).
- **Step estimates, publicly pre-registered twice**:
  - A30, a model not measured before (Qwen3-1.7B): 21 of 22 claims held. Decode at B16 came out 22% above the estimate against a 20% line ([results](examples/prereg/qwen3-a30/results/)).
  - An MI308X stack nothing had been measured on (Qwen3-4B, vLLM 0.34 ROCm): 16 of 19 held. Decode at B1 came out 24% below the estimate because the engine switched GEMM kernels at small batch, and prefill at 2,048 tokens 15% below ([results](examples/prereg/qwen3-4b-mi308x/results/)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/yuzhouo7/servedfloor/main/docs/img/validation-dark.png">
  <img alt="Kernel-level estimate and roofline bound as a fraction of the measured step, 15 validation cases" src="https://raw.githubusercontent.com/yuzhouo7/servedfloor/main/docs/img/validation.png">
</picture>

## Reading a check

The command above prints:

```text
GLM-5.3 TP8 MTP5, hot 8K, B1, vLLM 0.33 ROCm: kernel-class census (profiled-window kernel durations) vs unprofiled verify round
  roofline 3.98 ms | kernel est 26.24 ms | measured kernels 35.32 ms | measured step 33.84 ms | measured/model 1.29 | roofline gap 8.50
  class      calls model calls meas    est ms  meas ms meas/model
  attention          219        265      2.13     3.59       1.68  COUNT_DRIFT
  comm               156        158      1.46     2.16       1.47  
  draft              216        239      2.80     5.00       1.79  COUNT_DRIFT
  gemm               514        514     11.04     8.47       0.77  BELOW_ESTIMATE
  moe                 75         75      6.83    11.05       1.62  
  other              849        849      1.97     5.05       2.56  
  BELOW_ESTIMATE: measured below 90% of the estimate: bytes, routing or ceiling overstated for that class
  COUNT_DRIFT: measured calls per step differ from the model's by more than 10%: the declared kernel structure (fusions, kernels per layer, which class a kernel lands in) does not match this measurement
```

The kernel classes come from a profiled window and the step from unprofiled client timing (median chunk gap), so the two totals are separate measurements: summed kernel time (35.3 ms) can exceed the step (33.8 ms). Each class ratio compares kernel time with kernel estimate.

- **The total hides errors of both signs.** The step is 1.29× the estimate. GEMMs run faster than their cold micro-benchmarks (0.77×, warm in a graph). Routed MoE (1.62×, +4.2 ms), small kernels (2.56×, +3.1 ms), the draft passes (1.79×, +2.2 ms) and attention (1.68×, +1.5 ms) run slower; those four are where the next milliseconds are. Inside attention the MLA kernels are within 11% of their estimate, but the sparse indexer's logits and top-k take 71 µs a layer against 22 µs in the micro-benchmark (3.2×), most of it top-k (1.3 ms in 42 calls).
- **What not to chase.** All-reduce is 2.2 ms of a 33.8 ms step, so a faster collective library cannot buy much here. The roofline bound (4.0 ms) is 8.5× away at the fitted 4,924 GB/s read below (5.4× at the 3,124 GB/s stream micro-benchmark, 9.2× at the 5,325 GB/s board figure). At B1 this step is bound by kernel count and per-kernel efficiency, not bandwidth.
- **Not an independent test.** This model's kernel counts were calibrated from this same trace, and the MI308X MoE and attention tables were measured at its shapes. Two classes still miss on calls (`COUNT_DRIFT`): attention measures 46 index-metadata kernels a step (0.25 ms) that the model has no kernel for, and the draft passes launch 23 more kernels than declared. The read bandwidth (4,924 GB/s) is a marginal rate fitted to serving decode, not what every kernel reaches (the stream micro-benchmark reads 3,124 GB/s). [Validation](https://github.com/yuzhouo7/servedfloor/blob/main/docs/validation.md) says which rows are independent.

A worked case of the same reading, end to end: [one ROCm optimisation of this model](https://github.com/yuzhouo7/servedfloor/blob/main/docs/case-study-glm53-mi308x.md). It covers what was left alone, what the kernel replacements saved per class (decode step 34.1 → 22.4 ms at concurrency 1, 48.5 → 39.1 ms at 8), and where servedfloor's own estimate for the tuned stack was 24% (B1) and 21% (B8) high.

## Commands

| Command | What it does |
|---|---|
| `servedfloor decode` / `prefill` | Roofline bound and kernel-level estimate for a decode step or chunked prefill, e.g. `servedfloor decode --model glm53 --device mi308x --tp 8 --rows 6 --batch 1 8 --ctx 8192` |
| `servedfloor throughput` | Closed-loop output tok/s, E2E and TPOT interval for C requests of fixed input/output length, calibrated from measured steps on your stack ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/throughput.md)) |
| `servedfloor check` / `validate` | Both numbers next to one measured step or every bundled case, class by class (`validate` reproduces the figure from a clone; the cases are not in the wheel) |
| `servedfloor diagnose` / `diff` | Where a profiled serving step loses time against the roofline, and what an optimisation saved ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/diagnose.md)) |
| `servedfloor steps` | Decode, prefill and mixed step times and their slope over position from an engine's iteration log, beside the estimate ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/diagnose.md#6b-step-times-without-a-profiler-steps)) |
| `servedfloor window judge`, `rocprof`, `export` | Whether a profiled window ran like its unprofiled neighbours (steps/s), and a rocprofv3 kernel trace turned into a `check` case and `device --extra` records ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/diagnose.md#5-what-the-profiled-window-cost-window-judge)) |
| `servedfloor-collect` | Measure a GPU node: read bandwidth, GEMMs, MoE, attention, minimum kernel time, all-reduce ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/collect.md)) |
| `servedfloor selfcheck`, `kernel`, `device`, `inventory` | Interpolation error, per-kernel binding, profile building, safetensors byte inventory |

`servedfloor <command> --help` lists the options.

## Your own GPU and model

1. `servedfloor-collect --out node1 --name mynode [--model <spec> --tp 8] --graph-replay` inside the container you serve from, on an idle node; then `servedfloor selfcheck --device node1/mynode.json`.
2. For a new model: `servedfloor inventory` at a pinned revision, then a model TOML ([format](https://github.com/yuzhouo7/servedfloor/blob/main/docs/model-spec.md)).
3. Before trusting an estimate, `servedfloor check` it against one measured step.

## Documentation

[Method and limitations](https://github.com/yuzhouo7/servedfloor/blob/main/docs/method.md) · [Validation](https://github.com/yuzhouo7/servedfloor/blob/main/docs/validation.md) · [Throughput](https://github.com/yuzhouo7/servedfloor/blob/main/docs/throughput.md) · [Collector](https://github.com/yuzhouo7/servedfloor/blob/main/docs/collect.md) · [Trace diagnosis](https://github.com/yuzhouo7/servedfloor/blob/main/docs/diagnose.md) · [Case study: GLM-5.3 on MI308X, stock vs tuned](https://github.com/yuzhouo7/servedfloor/blob/main/docs/case-study-glm53-mi308x.md) · [Case study: a 1M-token cold prefill and its misses](https://github.com/yuzhouo7/servedfloor/blob/main/docs/case-study-long-prefill.md) · [Model TOML](https://github.com/yuzhouo7/servedfloor/blob/main/docs/model-spec.md) · [Bundled data](https://github.com/yuzhouo7/servedfloor/blob/main/docs/bundled-data.md) · [Measurement records](https://github.com/yuzhouo7/servedfloor/blob/main/docs/measurement-records.md) · [Related work](https://github.com/yuzhouo7/servedfloor/blob/main/docs/related-work.md)

## Status

0.7.0, alpha: the model TOML, device-profile and validation-case formats may still change. See the [changelog](https://github.com/yuzhouo7/servedfloor/blob/main/CHANGELOG.md). Apache-2.0.
