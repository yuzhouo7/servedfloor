# servedfloor

[![ci](https://github.com/yuzhouo7/servedfloor/actions/workflows/ci.yml/badge.svg)](https://github.com/yuzhouo7/servedfloor/actions/workflows/ci.yml)

How far is one LLM decode or prefill step from the hardware? servedfloor gives two numbers per step and GPU rank: a **roofline bound** (bytes the step must read ÷ measured bandwidth, or FLOPs ÷ measured peak) and a **kernel-level estimate** (every kernel priced from measured times, launches included). Bytes come from the checkpoint's safetensors headers in the formats the engine actually serves. It ships one measured AMD Instinct MI308X profile and a collector that measures your own GPU on ROCm or CUDA.

![Kernel-level estimate and roofline bound as a fraction of the measured step, 15 validation cases](https://raw.githubusercontent.com/yuzhouo7/servedfloor/main/docs/img/validation.png)

```bash
pip install git+https://github.com/yuzhouo7/servedfloor
servedfloor decode --model glm53 --device mi308x --tp 8 --rows 6 --batch 1 8 --ctx 8192
```

It does not predict tokens per second and does not simulate scheduling, queueing or prefill interference; for serving-level throughput use a simulator such as [Vidur](https://github.com/microsoft/vidur). Pure Python standard library (≥ 3.11), no GPU needed except for the collector.

## Commands

| Command | What it does |
|---|---|
| `servedfloor decode` / `prefill` | Roofline bound and kernel-level estimate for a decode step or chunked prefill |
| `servedfloor validate` / `check` | Both numbers next to measured steps, class by class (`validate` reproduces the figure above from a clone; the cases are not in the wheel) |
| `servedfloor diagnose` / `diff` | Where a profiled serving step loses time against the roofline, and what an optimisation saved ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/diagnose.md)) |
| `servedfloor-collect` | Measure a GPU node: read bandwidth, GEMMs, MoE, attention, minimum kernel time, all-reduce ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/collect.md)) |
| `servedfloor selfcheck`, `kernel`, `device`, `inventory` | Interpolation error, per-kernel binding, profile building, safetensors byte inventory |

`servedfloor <command> --help` lists the options.

## Your own GPU and model

1. `servedfloor-collect --out node1 --name mynode [--model <spec> --tp 8] --graph-replay` inside the container you serve from, on an idle node; then `servedfloor selfcheck --device node1/mynode.json`.
2. For a new model: `servedfloor inventory` at a pinned revision, then a model TOML ([format](https://github.com/yuzhouo7/servedfloor/blob/main/docs/model-spec.md)).
3. Before trusting an estimate, `servedfloor check` it against one measured step.

## Documentation

[Method and limitations](https://github.com/yuzhouo7/servedfloor/blob/main/docs/method.md) · [Validation](https://github.com/yuzhouo7/servedfloor/blob/main/docs/validation.md) · [Collector](https://github.com/yuzhouo7/servedfloor/blob/main/docs/collect.md) · [Trace diagnosis](https://github.com/yuzhouo7/servedfloor/blob/main/docs/diagnose.md) · [Model TOML](https://github.com/yuzhouo7/servedfloor/blob/main/docs/model-spec.md) · [Bundled data](https://github.com/yuzhouo7/servedfloor/blob/main/docs/bundled-data.md) · [Measurement records](https://github.com/yuzhouo7/servedfloor/blob/main/docs/measurement-records.md) · [Related work](https://github.com/yuzhouo7/servedfloor/blob/main/docs/related-work.md)

## Status

0.1.0, alpha: the model TOML, device-profile and validation-case formats may still change. See the [changelog](https://github.com/yuzhouo7/servedfloor/blob/main/CHANGELOG.md). Apache-2.0.
