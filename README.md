# servedfloor

[![ci](https://github.com/yuzhouo7/servedfloor/actions/workflows/ci.yml/badge.svg)](https://github.com/yuzhouo7/servedfloor/actions/workflows/ci.yml)

servedfloor estimates how long one decode or prefill step of a served LLM should take on a given GPU, and shows class by class where a measured step is slower. It prices a step per GPU rank twice:

- **Roofline bound**: bytes the step must read ÷ measured bandwidth, or FLOPs ÷ measured peak.
- **Kernel-level estimate**: every kernel priced from measured times, launches included.

Bytes come from the checkpoint's safetensors headers, in the formats the engine serves. Measured profiles of an AMD Instinct MI308X node and one NVIDIA A30 are bundled, and `servedfloor-collect` measures your own GPU on ROCm or CUDA.

It is not a serving simulator. `servedfloor throughput`, calibrated with a few measured decode steps and one time to first token on your stack, gives closed-loop output tok/s for a fixed-shape workload. For open-loop arrivals, queueing or variable lengths use a simulator such as [Vidur](https://github.com/microsoft/vidur).

## Install and run

```bash
git clone https://github.com/yuzhouo7/servedfloor && cd servedfloor && pip install .
servedfloor check --device mi308x examples/validation/glm53-hot8k-b1-census.json
```

`pip install servedfloor` installs the commands, device profiles and model specs; the example cases come with a clone. Pure Python standard library (≥ 3.11), no GPU needed except for the collector.

## How well it is validated

- **Step estimates**: 15 bundled cases, in the figure below. [Validation](https://github.com/yuzhouo7/servedfloor/blob/main/docs/validation.md) says which are independent.
- **Throughput backtest**: 40 closed-loop cells on one MI308X node type, 38 of them GLM-5.3, ratios measured on that same stack. Median error 2.6%, max 13.2%. The ±15% band was set from these cells.
- **Less calibration**: from decode steps alone the median error is 20%; uncalibrated, the estimate runs 8–49% above the measured rate. Ratios carried to a differently tuned stack came out 21–29% low (runs not bundled).
- **Throughput on another node**: 20 GLM-5.3 cells (8K in / 1K out, C1–C8, with and without MTP), predicted from 8 calibration cases measured on a different node, registered in a private repository before the run and published afterwards. All 20 landed inside the band: median error 5.2%, max 17.4%, every prediction high ([results](https://github.com/yuzhouo7/servedfloor/tree/main/examples/independent/glm53-mi308x-8k1k/), [details](https://github.com/yuzhouo7/servedfloor/blob/main/docs/throughput.md)).
- **Step estimates, publicly pre-registered twice**:
  - A30, a model not measured before (Qwen3-1.7B): 21 of 22 claims held. Decode at B16 came out 22% above the estimate against a 20% line ([results](https://github.com/yuzhouo7/servedfloor/tree/main/examples/prereg/qwen3-a30/results/)).
  - An MI308X stack nothing had been measured on (Qwen3-4B, vLLM 0.34 ROCm): 16 of 19 held by the registered scorer; two of those passes are artefacts of a scorer defect ([results](https://github.com/yuzhouo7/servedfloor/tree/main/examples/prereg/qwen3-4b-mi308x/results/)). Decode at B1 came out 24% below the estimate (the engine switched GEMM kernels at small batch), prefill at 2,048 tokens 15% below.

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

Kernel classes come from a profiled window and the step from unprofiled client timing, so summed kernel time (35.3 ms) can exceed the step (33.8 ms).

- **Read the classes, not the total.** The step is 1.29× the estimate. GEMMs run at 0.77× (warm in a graph; the tables are cold micro-benchmarks), while routed MoE (1.62×), small kernels (2.56×), the draft passes (1.79×) and attention (1.68×) run slower. Those four are where the next milliseconds are.
- **What not to chase.** All-reduce is 2.2 ms of a 33.8 ms step. The roofline bound is 8.5× away: at B1 this step is bound by kernel count and per-kernel efficiency, not bandwidth.
- **Not an independent test.** This model's kernel counts were calibrated from this same trace, and the MI308X MoE and attention tables were measured at its shapes. [Validation](https://github.com/yuzhouo7/servedfloor/blob/main/docs/validation.md#reading-the-class-table) breaks the classes down and says which rows are independent.

A worked case: [one ROCm optimisation of this model](https://github.com/yuzhouo7/servedfloor/blob/main/docs/case-study-glm53-mi308x.md), decode step 34.1 → 22.4 ms at concurrency 1 and 48.5 → 39.1 ms at 8. servedfloor's own estimate for the tuned stack was 24% (B1) and 21% (B8) high.

## Commands

| Command | What it does |
|---|---|
| `servedfloor decode` / `prefill` | Roofline bound and kernel-level estimate, e.g. `servedfloor decode --model glm53 --device mi308x --tp 8 --rows 6 --batch 1 8 --ctx 8192` |
| `servedfloor throughput` | Closed-loop output tok/s, E2E and TPOT interval, calibrated from measured steps ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/throughput.md)) |
| `servedfloor check` / `validate` | Both numbers next to one measured step, or every bundled case (needs a clone; the cases are not in the wheel) |
| `servedfloor diagnose` / `diff` | Where a profiled step loses time against the roofline, and what an optimisation saved ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/diagnose.md)) |
| `servedfloor steps` | Step times from an engine's iteration log, beside the estimate ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/diagnose.md#6b-step-times-without-a-profiler-steps)) |
| `servedfloor window judge`, `rocprof`, `export` | Whether a profiled window ran like its unprofiled neighbours; a rocprofv3 trace as a `check` case and device records ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/diagnose.md#5-what-the-profiled-window-cost-window-judge)) |
| `servedfloor-collect` | Measure a GPU node ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/collect.md)) |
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
