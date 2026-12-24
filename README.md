# servedfloor

[![ci](https://github.com/yuzhouo7/servedfloor/actions/workflows/ci.yml/badge.svg)](https://github.com/yuzhouo7/servedfloor/actions/workflows/ci.yml)

servedfloor estimates how long one decode or prefill step of a served LLM should take on a GPU it has measurements of, and shows class by class where a measured step is slower. It is a measurement and diagnosis kit for those stacks, not a general predictor for any GPU, model or engine. It prices a step per GPU rank twice:

- **Roofline bound**: max(bytes ÷ measured read bandwidth, FLOPs ÷ measured peak) over weights and KV cache only. It excludes collectives (all-reduce, reported separately as `+AR`) and activation traffic, so it is a looser lower bound than a full-step bound. On MI308X the default read rate, 4,924 GB/s, is a marginal rate fitted to a serving trace: 92.5% of the 5,325 GB/s board figure and 1.58× the 3,124 GB/s stream micro-benchmark. Only the board figure (`--board`) makes the bandwidth term a hard bound (the FLOPs term uses a measured peak); a lower rate such as the stream figure (`--stream`) moves the line up, not to safer ground, since the rate fitted to the engine's trace is already higher. `check` prints all three.
- **Kernel-level estimate**: a lookup-table and calibration estimate (not first principles): each kernel is priced from measured tables (with nearest-shape utilisation borrowing and a per-shape fitted launch time `t0`) or analytical floors, plus all-reduce and declared per-layer small-kernel counts.

Bytes come from the checkpoint's safetensors headers, in the formats the engine serves. Measured profiles of an AMD Instinct MI308X node and one NVIDIA A30 are bundled, and `servedfloor-collect` measures your own GPU on ROCm or CUDA.

It is not a serving simulator. `servedfloor throughput`, calibrated with a few measured decode steps and one time to first token on your stack, gives closed-loop output tok/s for a fixed-shape workload. For open-loop arrivals, queueing or variable lengths use a simulator such as [Vidur](https://github.com/microsoft/vidur).

## At a glance

<!-- BEGIN GEN:at-a-glance -->
| Bundled measurements | Models and engine | Bundled measured rows |
|---|---|---|
| AMD Instinct MI308X, one 8-GPU node | GLM-5.3 TP8 and DeepSeek-V4.1-Flash TP4/EP4, vLLM 0.33–0.34 ROCm; Qwen3-4B TP1 and Qwen3-32B TP4 only in pre-registrations | 10 step rows, 40 closed-loop throughput cells |
| NVIDIA A30 | Qwen3-4B TP1, vLLM 0.16 CUDA; Qwen3-1.7B only in one pre-registration | 6 step rows |

Any other GPU, model or engine starts from `servedfloor-collect` and a model TOML, and is unvalidated until `servedfloor check` compares it with a measured step.

- **Pre-registered cells outside the bundled data** (a new model, device or context, nothing fitted to them): the 15 step cells missed by a median `14.6%` (A30 `5.6%`, MI308X `16.5%`; 6/15 within 10%, 0/6 on MI308X). Those are the estimates frozen on 2026-12-09. 0.9.0 changed the A30 and MI308X tables after seeing these results.
- **Second blind test, on a node measured first** ([Qwen3-32B TP4 on MI308X](https://github.com/yuzhouo7/servedfloor/tree/main/examples/prereg/qwen3-32b-mi308x/results/), a model never run before): with `servedfloor-collect` run on the node at the model's shapes, 20 of 20 cells are within 15%, median `3.1%`, against `19.3%` for the best of four baselines registered with it. From the bundled tables alone it is 16 of 20, median `6.3%`, with short prefills measured up to `42%` below the estimate. This release prices those cells as they were frozen. It is one dense model without speculative decoding.
- **Against one-line baselines** fitted on the 16 rows bundled at the time ([table](https://github.com/yuzhouo7/servedfloor/blob/main/docs/validation.md#against-one-line-baselines)): on the pooled median one wins, a least-squares `a + b × roofline` per device and phase (`12.2%` against the estimate's `14.6%`), but 9 of the 15 cells are A30 and it misses MI308X by `72.6%`. Per device none wins: the best on A30 misses by `8.6%` against `5.6%`, the best on MI308X, where every row bundled then was a large MoE model, by `28.2%` against `16.5%`. On both A30 prefill cells every baseline fitted on A30 rows is closer than the estimate.
- **Calibrated throughput on another node of the same stack:** 20/20 cells inside ±15%, but all 20 high (median `+5.2%`).
- **Use it** to find which kernel class holds a step's next milliseconds and to check a stack against its own measurements. **Not for** capacity planning under open-loop arrivals, queueing or SLOs, or for a GPU, model or engine with no measurements here.
<!-- END GEN:at-a-glance -->

## Install and run

```bash
git clone https://github.com/yuzhouo7/servedfloor && cd servedfloor && pip install -e .
servedfloor check --device mi308x examples/validation/glm53-hot8k-b1-census.json
servedfloor validate --cases examples/validation
```

(Non-editable `pip install .` also works from the clone root: `servedfloor validate` resolves `--cases`, `$SERVEDFLOOR_CASES`, `./examples/validation`, then the package directory.) `pip install servedfloor` installs the commands, device profiles and model specs; the example cases come with a clone. Pure Python standard library (≥ 3.11), no GPU needed except for the collector.

## How well it is validated

<!-- BEGIN GEN:evidence-cards -->
**Takeaway:** on a node measured at the model's own shapes, step estimates missed a frozen blind test by a median **`3.1%`** (max `7.7%`, 20 cells); from the bundled tables alone, zero-shot, they miss by `6.3%` there and **`14.6%`** on the earlier pre-registrations (max `35.1%`); calibrated closed-loop throughput runs roughly **5% high** on another node (median `+5.2%`, max `+17.4%`, 20/20 high).

| Evidence tier | Dataset | Headline cell error | Key caveat |
|---|---|---|---|
| **1. In-sample bundled** *(not predictive evidence)* | **16 step rows** (16 plotted) / **40 throughput cells** (9 arms, 7 sessions; 38 GLM-5.3 + 2 DSV4.1) | **LOSO (6 GLM-5.3 sessions, 38 cells):** median `3.1%`, max `14.2%`, bias `+2.3%`, 32/38 in train-only asym band.<br>**In-sample (40 cells):** median `3.2%`, p90 `10.3%`, max `14.8%`, bias `+3.2%` (mean `+3.6%`, 33/40 positive), 40/40 inside ±15%. | **Not predictive evidence:** the ±15% band was fitted on these 40 cells, includes 3 known C9 outliers (up to `+14.8%`), 11 cells share the prefill-calibration session, all GLM-5.3 LOSO folds still share the same 3 external decode stepfit cases, and LOSO fits `k_pf` as the median over other sessions' cold throughput cells plus the shipped cold-TTFT case when its session is not held out (5 of 6 folds), not from that one case alone; 2 DeepSeek-V4.1-Flash cells skipped (1 session only). ([LOSO](https://github.com/yuzhouo7/servedfloor/blob/main/docs/throughput.md#leave-one-session-out-loso) · [backtest](https://github.com/yuzhouo7/servedfloor/blob/main/docs/throughput.md#backtest)) |
| **2. Prospective public** *(zero-shot step, pre-registered)* | **15 cells** across 2 public pre-registrations:<br>• [A30](https://github.com/yuzhouo7/servedfloor/tree/main/examples/prereg/qwen3-a30/results/) (Qwen3-1.7B + 4B 8K/15K): **9 cells**<br>• [MI308X](https://github.com/yuzhouo7/servedfloor/tree/main/examples/prereg/qwen3-4b-mi308x/results/) (Qwen3-4B, vLLM 0.34 ROCm): **6 cells** | **Combined (`\|meas/est − 1\|`):** median **`14.6%`**, max **`35.1%`**, ≤10%: **6/15**, >20%: **5/15**.<br>• **A30:** median `5.6%`, max `35.1%`, ≤10%: 6/9, >20%: 3/9.<br>• **MI308X:** median `16.5%`, max `24.3%`, ≤10%: 0/6, >20%: 2/6.<br>**Best one-line baseline** per slice: pooled `12.2%`, A30 `8.6%`, MI308X `28.2%` ([baselines](https://github.com/yuzhouo7/servedfloor/blob/main/docs/validation.md#against-one-line-baselines)). | Unseen model/stack; A30 decode B16 missed (`+22.4%`) and prefill hit `+26.7%`/`+35.1%`; MI308X B1 switched to `wvSplitK` (`−24.3%`) and 0/6 landed ≤10%. ([table](https://github.com/yuzhouo7/servedfloor/blob/main/docs/validation.md#pre-registered-step-estimates)) |
| **2b. Prospective public, node measured first** *(pre-registered, measurement code frozen too)* | [**20 cells**](https://github.com/yuzhouo7/servedfloor/tree/main/examples/prereg/qwen3-32b-mi308x/results/): Qwen3-32B TP4 on MI308X, decode B1–B32 at 2K–16K context, prefill 1K–16K. The model had never been run; `servedfloor-collect` had measured its shapes on the node | **Collect tier (`\|meas/est − 1\|`):** median **`3.1%`**, max `7.7%`, ≤15%: **20/20**.<br>**Zero-shot tier:** median `6.3%`, max `41.6%`, ≤15%: 16/20.<br>**Best pre-registered baseline:** `19.3%`. | One dense model, one node, one engine build, no speculative decoding. All 5 prefills run slower than estimated (`+3.6%` to `+6.2%`). ([table](https://github.com/yuzhouo7/servedfloor/blob/main/docs/validation.md#second-blind-test)) |
| **3. Node-transfer throughput** *(calibrated, private pre-reg)* | [**20 GLM-5.3 cells**](https://github.com/yuzhouo7/servedfloor/tree/main/examples/independent/glm53-mi308x-8k1k/) (8K/1K, C1–C8, MTP + no-spec, two boots on `node2`, calibrated from 4 cases/boot on `node1`) | **Raw (`P/M − 1`):** median **`+5.2%`**, max **`+17.4%`**, **20/20 all high** (MTP `+7.2%` at assumed yield 3.4 / `+5.9%` at measured yield; no-spec `+4.4%`).<br>Equiv. `M/P − 1`: median `−4.9%`, min `−14.8%`. | Same 8K/1K shape as 11 backtest cells; registered in a private repo before running. 20/20 inside `[0.85P, 1.15P]` (equiv. `P/M − 1` in `−13.04%` to `+17.65%`); tightest cell (`nospec cold8k-c6`) is `0.40` tok/s (`0.18%` of `P`) inside the edge. |

- *Claim-count footnote:* the earlier “21 of 22” (A30) and “16 of 19” (MI308X) tallies mix claim types — **15 of the 41 claims** (9/22 A30, 6/19 MI308X) are directional `measured ≥ roofline` assertions, 15 are two-sided total-time checks (12/15 passed, several with wide bands), and 11 are trace checks (10/11 passed). Use the cell errors above as the headline.
- *Less calibration & negative transfer:* decode-only calibration median `|error|` is `18.9%` (`−2.3%` to `+36.2%`); uncalibrated runs `0.70–0.98×` measured/estimate (median `|error|` `24.2%`). Applying stock GLM-5.3 ratios to the tuned-path `node2` MTP cells runs `−31.6%` to `−12.2%` (median `−19.4%`); see [negative results](https://github.com/yuzhouo7/servedfloor/blob/main/docs/negative-results.md) for reproducible and unbundled failures.

<details><summary>Per-fold LOSO table (6 GLM-5.3 sessions + 1 skipped)</summary>

| Held-out session | Arms | n | `k_pf` (donors) | Train-only asym band | Raw med / max `\|err\|` | Raw bias | In train asym band | Train-bias-adj med / bias |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `glm53-8k1k` | 2 | 11 | 1.581 (9) | `[0.87P, 1.03P]` | 2.9% / 6.2% | +2.7% | 10/11 | 2.0% / −0.3% |
| `glm53-c7-c10` | 1 | 12 | 1.586 (10) | `[0.91P, 1.03P]` | 6.1% / 14.2% | +6.1% | 9/12 | 4.5% / +4.0% |
| `glm53-c8-fixed-yield` | 2 | 6 | 1.618 (12) | `[0.88P, 1.04P]` | 1.9% / 3.8% | −0.4% | 4/6 | 3.1% / −3.1% |
| `glm53-c8-node1` | 1 | 3 | 1.612 (13) | `[0.88P, 1.04P]` | 4.0% / 8.7% | +4.0% | 3/3 | 2.7% / +1.9% |
| `glm53-c8-node2` | 1 | 3 | 1.612 (13) | `[0.88P, 1.04P]` | 1.4% / 8.6% | +0.6% | 3/3 | 3.4% / −1.4% |
| `glm53-c8-node3` | 1 | 3 | 1.612 (13) | `[0.88P, 1.04P]` | 1.8% / 7.8% | +1.8% | 3/3 | 3.2% / −0.3% |
| **LOSO overall (6 folds)** | **8** | **38** | — | — | **3.1% / 14.2%** | **+2.3%** | **32/38** | **3.1% / −0.3%** |
| `dsv41-c8` *(skipped)* | 1 | 2 | — | — | — | — | — | only 1 session for DeepSeek-V4.1-Flash (fp8_attention_mono); no cross-session prefill-ratio donor |
| *Reference: in-sample GLM-5.3* | *8* | *38* | *1.568 (1)* | *`[0.85P, 1.15P]`* | *3.2% / 14.8%* | *+3.2%* | *38/38* | *—* |

</details>
<!-- END GEN:evidence-cards -->

From a clone or unpacked sdist, `make repro` (or `python3 examples/reproduce.py && python3 scripts/gen_docs.py --check`) re-verifies the 20 independent cells, all 15 timing cells of the first two pre-registrations and the 20 of the third from raw logs, the bundled validation suite, leave-one-session-out cross-validation, and doc/constant drift offline (see [REPRODUCING.md](https://github.com/yuzhouo7/servedfloor/blob/main/REPRODUCING.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/yuzhouo7/servedfloor/main/docs/img/validation-dark.png">
  <img alt="Kernel-level estimate and roofline bound as a fraction of the measured step, 16 validation rows" src="https://raw.githubusercontent.com/yuzhouo7/servedfloor/main/docs/img/validation.png">
</picture>

## Reading a check

The command above prints:

<!-- BEGIN GEN:reading-a-check -->
```text
GLM-5.3 TP8 MTP5, hot 8K, B1, vLLM 0.33 ROCm: kernel-class census (profiled-window kernel durations) vs unprofiled verify round
  roofline 3.98 ms | kernel est 26.27 ms | measured kernels 35.32 ms | measured step 33.84 ms | measured/model 1.29 | roofline gap 8.50 (+AR 5.52 ms, gap 6.13)
  roofline by read rate: stream 3124 GB/s -> 6.27 ms, gap 5.39 | fitted 4924 GB/s -> 3.98 ms, gap 8.50 | board 5325 GB/s -> 3.68 ms, gap 9.19
  class      calls model calls meas    est ms  meas ms meas/model
  attention          219        265      2.17     3.59       1.66  COUNT_DRIFT
  comm               156        158      1.46     2.16       1.47  
  draft              216        239      2.80     5.00       1.79  COUNT_DRIFT
  gemm               514        514     11.04     8.47       0.77  BELOW_ESTIMATE
  moe                 75         75      6.83    11.05       1.62  
  other              849        849      1.97     5.05       2.56  
  BELOW_ESTIMATE: measured below 90% of the estimate: bytes, routing or ceiling overstated for that class
  COUNT_DRIFT: measured calls per step differ from the model's by more than 10%: the declared kernel structure (fusions, kernels per layer, which class a kernel lands in) does not match this measurement
  gemm shares: measured 100%, nearest-shape 0%, analytical 0% | cancellation 1.57x
  warning: measured target routing supplied without draft routing; draft MoE uses uniform routing
```
<!-- END GEN:reading-a-check -->

Kernel classes come from a profiled window and the step from unprofiled client timing, so summed kernel time (35.3 ms) can exceed the step (33.8 ms).

- **Read the classes, not the total.** The step is 1.29× the estimate. GEMMs run at 0.77× (warm in a graph; the tables are cold micro-benchmarks), while routed MoE (1.62×), small kernels (2.56×), the draft passes (1.79×) and attention (1.66×) run slower. Those four are where the next milliseconds are.
- **What not to chase.** All-reduce is 2.2 ms of a 33.8 ms step. The memory/compute roofline (3.98 ms) is 8.5× away, adding the 1.54 ms all-reduce makes it 5.52 ms (6.1×); across all three read-rate references the roofline gap is **stream 5.4×** (3,124 GB/s, 6.27 ms; 4.3× with AR) / **fitted 8.5×** (4,924 GB/s, 3.98 ms) / **board 9.2×** (5,325 GB/s, 3.68 ms; 6.5× with AR). At B1 this step is bound by kernel count and per-kernel efficiency, not bandwidth.
- **Not an independent test.** This model's kernel counts were calibrated from this same trace, and the MI308X MoE, BMM, indexer and MLA tables were measured at its shapes (for per-row sparse MLA, `(B, 6)` flattens to `(6B, 1)` matching vLLM's `qseqlen=1` ASM kernel). [Validation](https://github.com/yuzhouo7/servedfloor/blob/main/docs/validation.md#reading-the-class-table) breaks the classes down and says which rows are independent.

A worked case: [one ROCm optimisation of this model](https://github.com/yuzhouo7/servedfloor/blob/main/docs/case-study-glm53-mi308x.md), decode step 34.1 → 22.4 ms at concurrency 1 and 48.5 → 39.1 ms at 8. servedfloor's own estimate for the tuned stack was 24% (B1) and 21% (B8) high.

## Commands

| Command | What it does |
|---|---|
| `servedfloor decode` / `prefill` | Roofline bound and kernel-level estimate, e.g. `servedfloor decode --model glm53 --device mi308x --tp 8 --rows 6 --batch 1 8 --ctx 8192` |
| `servedfloor throughput` | Closed-loop output tok/s, E2E and TPOT interval, calibrated from measured steps ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/throughput.md)) |
| `servedfloor ceiling` | A measured tok/s as a share of the board's and the measured hardware limits for the same workload ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/throughput.md#against-the-hardware-servedfloor-ceiling)) |
| `servedfloor check` / `validate` | Both numbers next to one measured step, or every bundled case (run from a clone root after `pip install .`, set `SERVEDFLOOR_CASES`, or pass `--cases`; add `--loso` for leave-one-session-out CV) |
| `servedfloor diagnose` / `diff` | Where a profiled step loses time against the roofline, multi-stream overlap / critical path, profiler-amplification gating (`--unprofiled-ms`), and what an optimisation saved; supports `--rules`, `--phase prefill`, and model-bundled rules ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/diagnose.md)) |
| `servedfloor arrival` | Multi-rank collective arrival skew vs all-rank wire overlap, host launch lag vs in-graph compute skew (prefill or decode) ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/diagnose.md#3b-multi-rank-collective-arrival-skew-arrival)) |
| `servedfloor steps` | Step times from an engine's iteration log (prefill curve, decode bucketing, multi-prompt detection), beside the estimate ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/diagnose.md#6b-step-times-without-a-profiler-steps)) |
| `servedfloor window judge`, `rocprof`, `export` | Whether a profiled window ran like its unprofiled neighbours (incl. prefill/queueing contamination); a rocprofv3 trace as a `check` case and device records ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/diagnose.md#5-what-the-profiled-window-cost-window-judge)) |
| `servedfloor-collect` | Measure a GPU node ([guide](https://github.com/yuzhouo7/servedfloor/blob/main/docs/collect.md)) |
| `servedfloor selfcheck`, `kernel`, `device`, `inventory` | Interpolation error, per-kernel binding, profile building, safetensors byte inventory |

`servedfloor <command> --help` lists the options.

## Your own GPU and model

1. `servedfloor-collect --out node1 --name mynode [--model <spec> --tp 8] --graph-replay` inside the container you serve from, on an idle node; then `servedfloor selfcheck --device node1/mynode.json`.
2. For a new model: `servedfloor inventory` at a pinned revision, then a model TOML ([format](https://github.com/yuzhouo7/servedfloor/blob/main/docs/model-spec.md)).
3. Before trusting an estimate, `servedfloor check` it against one measured step.

## Documentation

[Method and limitations](https://github.com/yuzhouo7/servedfloor/blob/main/docs/method.md) · [Validation](https://github.com/yuzhouo7/servedfloor/blob/main/docs/validation.md) · [Throughput](https://github.com/yuzhouo7/servedfloor/blob/main/docs/throughput.md) · [Negative results](https://github.com/yuzhouo7/servedfloor/blob/main/docs/negative-results.md) · [Dev vs. sealed eval](https://github.com/yuzhouo7/servedfloor/blob/main/docs/sealed-eval.md) · [Pre-registration template](https://github.com/yuzhouo7/servedfloor/blob/main/docs/prereg-template.md) · [Reproducing](https://github.com/yuzhouo7/servedfloor/blob/main/REPRODUCING.md) · [Collector](https://github.com/yuzhouo7/servedfloor/blob/main/docs/collect.md) · [Trace diagnosis](https://github.com/yuzhouo7/servedfloor/blob/main/docs/diagnose.md) · [Case study: GLM-5.3 on MI308X, stock vs tuned](https://github.com/yuzhouo7/servedfloor/blob/main/docs/case-study-glm53-mi308x.md) · [Case study: a 1M-token cold prefill and its misses](https://github.com/yuzhouo7/servedfloor/blob/main/docs/case-study-long-prefill.md) · [Model TOML](https://github.com/yuzhouo7/servedfloor/blob/main/docs/model-spec.md) · [Bundled data](https://github.com/yuzhouo7/servedfloor/blob/main/docs/bundled-data.md) · [Measurement records](https://github.com/yuzhouo7/servedfloor/blob/main/docs/measurement-records.md) · [Related work](https://github.com/yuzhouo7/servedfloor/blob/main/docs/related-work.md)

## Status

0.10.1, alpha: the model TOML, device-profile and validation-case formats may still change. See the [changelog](https://github.com/yuzhouo7/servedfloor/blob/main/CHANGELOG.md). Apache-2.0.
