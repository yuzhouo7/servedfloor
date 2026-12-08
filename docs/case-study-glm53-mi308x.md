# Case study: one ROCm optimisation of GLM-5.3 decode on MI308X

**Result.** On one 8x MI308X node, replacing the MoE, FP8 GEMM, indexer top-k and MLA query kernels of a stock vLLM ROCm stack cut the unprofiled decode step (one verify round, client median chunk gap) from 34.11 to 22.41 ms at concurrency 1 (-34.3%) and from 48.53 to 39.09 ms at concurrency 8 (-19.4%). Kernel durations from profiled windows place 8.10 ms of the 11.70 ms C1 saving (69%) and 7.92 ms of the 9.44 ms C8 saving (84%) in four kernel classes; the rest is in draft, communication and host time, which these windows cannot measure. Two things were left alone on purpose: the all-reduce library and the bytes read per token. servedfloor's own estimate for the tuned stack, fixed before the traces were taken, came out 33% high, and its flags name the classes that changed.

This page is the measurement record behind those sentences, including where the tool was wrong.

## Setup

- One node, 8x AMD Instinct MI308X. GLM-5.3 with FP8 block-scale weights and FP8 KV cache, TP8, MTP speculative decoding with 5 draft tokens (6 rows per request in the target pass), a vLLM 0.34 pre-release ROCm build, graph-mode decode, chunked prefill 8192.
- Two stacks in the same container image on the same node, measured back to back on the same day. **stock** is the image's defaults (AITER kernels as shipped). **tuned** is a kernel configuration plus a set of kernel replacements, listed [below](#what-changed-and-what-it-saved).
- Workload: `vllm bench serve` with random prompts, 8192 input tokens, 1024 output tokens, EOS ignored. C8 is 64 requests at concurrency 8, C1 is 6 requests at concurrency 1. The engine's `/metrics` were snapshotted before and after each run.
- A decode step is one verify round. Each streamed chunk is one verify round, so the step time is the client's median inter-chunk gap, taken without a profiler.

## What was saved (unprofiled)

| | stock run 1 | stock run 2 | tuned | stock mean → tuned |
|---|---|---|---|---|
| C1 decode step (chunk gap p50) | 34.12 ms | 34.09 ms | 22.41 ms | 34.11 → 22.41, -34.3% |
| C8 decode step (chunk gap p50) | 48.42 ms | 48.63 ms | 39.09 ms | 48.53 → 39.09, -19.4% |
| C1 engine time per step incl. prefill | 37.11 ms | 36.89 ms | 24.15 ms | 37.00 → 24.15, -34.7% |
| C8 engine time per step incl. prefill | 63.31 ms | 63.75 ms | 51.91 ms | 63.53 → 51.91, -18.3% |
| C1 output tok/s | 56.5 | 53.4 | 67.0 | +22% |
| C8 output tok/s | 153.5 | 158.0 | 201.0 | +29% |
| C1 tokens per step (1 + accepted/drafts) | 2.10 | 1.98 | 1.62 | |
| C8 tokens per step | 1.32 | 1.38 | 1.40 | |

"Engine time per step incl. prefill" is run duration divided by engine steps. Step time repeats within 1% across the two stock runs; tok/s moved 3–6% between them because draft acceptance moved. At C1 the stock runs happened to accept more drafts than the tuned run, so tok/s understates the step saving there. Step time is the number to read.

## What not to optimise, and why

**The all-reduce library.** A trace of this engine puts collectives at the top. `servedfloor diagnose` on the stock trace slices ranks an all-reduce kernel first at both batch sizes (`aiter::allreduce_fusion_kernel_1stage` at B1, `aiter::lamportAllReduceTwoShotWaveSplit` at B8). Three measurements say that is waiting, not wire time:

- In the bundled unprofiled-window census of the stock path ([`examples/validation/glm53-hot8k-b1-census.json`](../examples/validation/glm53-hot8k-b1-census.json), B1), `comm` is 2.16 ms of a 33.84 ms step (6%).
- An isolated in-graph all-reduce of the decode message (TP8, 73.7 KB) takes 8.6 µs on this node [measured, not bundled].
- Swapping in an alternative custom all-reduce together with a matching MoE-sorting kernel made end-to-end decode 3.3–9.2% slower [measured, not bundled].

Most of what a trace books as `comm` is a rank waiting inside a collective for the slowest rank. `diagnose` separates wire all-reduce from that skew; on the traces of this case study even the separated figure is unusable, for the reason in [the profiler lesson](#the-profiler-lesson).

**Bandwidth, and bytes per token.** The roofline bound is far below the measured step at B1: 4.00 ms against 33.84 ms in the bundled census (8.45×, at the fitted 4,924 GB/s read; 5.4× at the 3,124 GB/s stream micro-benchmark), and 4.63 ms against 34.11 ms in this case study's stock B1 case (7.36×). A step that far above its byte bound is not waiting for memory. Batch says the same: on the stock stack, eight concurrent requests take a 48.53 ms step against 34.11 ms for one, so most of the B1 step is a cost paid once per step, not per request. The bundled unprofiled step-rate cases for the earlier vLLM 0.33 stock path have the same shape (32.7, 38.6 and 51.1 ms at B1, B4, B8; `servedfloor validate`). Decode here is bound by per-kernel cost and kernel count, so the tuned stack went after kernel efficiency in MoE, GEMM and the indexer, and did not try to move fewer bytes.

With the two `comm` kernels set aside, the top entries in the stock B1 `diagnose` ranking are the kernels the tuned stack replaced: the fused-MoE kernel (10.69 ms per step at B1, hint "grouped MoE GEMM"), `ck::kernel_gemm_xdl_cshuffle_v3` (5.42 ms, hint "FP8 GEMM, default kernel (try tuned or pre-shuffled block-scale kernels)") and `vllm::topKPerRowDecode` (1.21 ms, hint "indexer top-k").

## What changed and what it saved

What the traces show changed between stock and tuned (`servedfloor diff`):

| Area | stock kernel | tuned kernel |
|---|---|---|
| MoE | fused-MoE assembly kernel `aiter::fmoe_bf16_*blockscaleFp8*` | `ck::kernel_moe_gemm` plus a separate MoE-sorting kernel |
| FP8 block-scale GEMMs | `ck::kernel_gemm_xdl_cshuffle_v3` and some hipBLASLt `Cijk_*` kernels | Triton block-scale GEMMs on pre-shuffled weights (`_gemm_a8w8_blockscale_preshuffle_*`) plus a split-K reduce kernel |
| Sparse-attention indexer | `vllm::topKPerRowDecode` | a faster top-k kernel (`topk_per_row_decode_*`) |
| MLA query path | (none) | fused quantise kernels added: `_fused_wuv_fp8_quant_1x128_col_kernel`, `_fused_wuk_rope_quant_pad16_kernel` |

The tuned stack also restructures the draft (MTP) loop. Its effect is not measurable in these windows.

Kernel classes, de-skewed ms per pure-decode step, kernel durations only, mean over the full profiled window (stock 112 and 103 steps, tuned 100 and 101):

| class | C1 stock | C1 tuned | delta | C8 stock | C8 tuned | delta |
|---|---|---|---|---|---|---|
| moe | 11.01 | 5.79 | -5.22 | 17.94 | 14.07 | -3.88 |
| gemm | 8.00 | 5.39 | -2.61 | 10.52 | 7.76 | -2.76 |
| attention | 3.33 | 1.98 | -1.35 | 6.32 | 4.73 | -1.59 |
| other | 3.89 | 4.96 | +1.07 | 6.24 | 6.54 | +0.30 |
| four classes | 26.23 | 18.13 | -8.10 | 41.01 | 33.09 | -7.92 |

- MoE is the largest single saving at both batch sizes, GEMM the second.
- **A saving elsewhere has a small-kernel cost.** `other` grew by 1.07 ms at C1 (calls per step 645 → 700). The B1 slice shows where: the two fused quantise kernels are new launches in `other` (+0.76 and +0.49 ms). The class table shows this cost; a total would not.
- **One replacement crosses classes.** The classifier books the old top-k kernel under `attention` (1.21 ms per step in the B1 slice) and the new one under `other` (0.53 ms). So part of the `attention` saving and part of the `other` growth are the same kernel moving class; the four-class sum is unaffected.
- Measured against the unprofiled chunk gap, the four classes account for 8.10 of 11.70 ms at C1 (69%) and 7.92 of 9.44 ms at C8 (84%). The remainder is in draft, communication and host time.

## The profiler lesson

On this node the torch profiler (Kineto, CUDA activities only) slowed graph replay for both stacks to 1.4–2.5% of the unprofiled step rate (profiled-window steps/s over neighbouring unprofiled windows: stock 0.021 and 0.025, tuned 0.016 and 0.014). The host-side graph launch took about 50–330 ms instead of about 0.3 ms. On another node of the same type, on an earlier date, the stock stack ran at 97% of its unprofiled rate under the same profiler configuration, so the stall depends on the node and driver stack, not on the tuned kernels.

Kernel durations are timed on the GPU and stay usable. Anything that contains waiting does not: collectives (they absorb cross-rank skew), the draft loop, host gaps and in-graph bubbles. Here is `servedfloor diff` on the B1 trace slices:

```text
servedfloor diff: base (8r, 14 steps) -> cand (8r, 13 steps)
  de-skewed step: 1928.88 -> 1930.67 ms (+1.79 ms, -0.09%) | roofline+AR 6.19 ms | gap closed -0.1%
  model: GLM-5.3 on mi308x TP8/EP1 B=1 rows=6 ctx=8192

per-component ablation waterfall (de-skewed ms/step):
  component          base ms   cand ms  delta ms   % gain
  moe                  10.98      5.77     -5.21  -291.0%
  gemm                  7.99      5.39     -2.60  -145.3%
  attention             3.30      1.98     -1.32   -73.6%
  comm                 22.78     21.88     -0.91   -50.8%
  other                 3.93      4.97     +1.05   +58.5%
  draft                29.59     72.68    +43.09 +2408.6%
  host_gap             68.89     15.88    -53.01 -2963.3%
  in_graph_bubble    1795.75   1862.97    +67.22 +3757.4%
```

Read on these traces:

- **Use** the `base ms`, `cand ms` and `delta ms` columns of `moe`, `gemm`, `attention` and `other`, and the kernel-delta list for kernels of those classes.
- **Ignore** the `comm`, `draft`, `host_gap` and `in_graph_bubble` lines and the "de-skewed step" total (1,929 ms where the unprofiled step is 34 ms). They are profiler artefacts.
- **Ignore** the `% gain` column and "gap closed": both are relative to that total.
- **Ignore** `comm` kernels in the kernel-delta list and in the `diagnose` ranking, for the same reason.

This is the rule already in [method.md](method.md#assumptions-and-limitations) and [diagnose.md](diagnose.md#1-capture): never use a profiled window's wall or step time. This case adds that the size of the stall varies by node, and that it reaches every line that includes a wait, not only the total.

## Checking servedfloor on this case

The four files in [`examples/case-study/`](../examples/case-study/) are `servedfloor check` cases built from the windows above: the unprofiled step, and the four kernel classes from the profiled window. `comm` and `draft` are left out on purpose, so their measured columns read 0.00.

| case | roofline | kernel est | measured step | measured/model | flagged `BELOW_ESTIMATE` (measured ÷ estimate) |
|---|---|---|---|---|---|
| stock B1 | 4.63 ms | 30.72 ms | 34.11 ms | 1.11 | gemm 0.72, attention 0.84 |
| stock B8 | 17.19 ms | 49.99 ms | 48.53 ms | 0.97 | gemm 0.86, moe 0.75 |
| tuned B1 | 4.63 ms | 29.79 ms | 22.41 ms | 0.75 | moe 0.68, gemm 0.52, attention 0.50 |
| tuned B8 | 17.19 ms | 49.10 ms | 39.09 ms | 0.80 | moe 0.58, gemm 0.67 |

- **Stock: warm in-graph GEMMs beat cold micro-benchmarks.** The stock total is within 11% of the estimate at both batch sizes, but GEMMs in the graph run at 0.72× (B1) and 0.86× (B8) of an estimate built from cold micro-benchmarks. The bundled census shows the same on an earlier build (0.77×). The estimate is not a bound, and for in-graph GEMMs it has been high each time.
- **Tuned: the out-of-sample result.** The `rocm_tuned` scenario's kernel counts and tables were fixed before these traces were taken. Its estimate is 29.79 ms against a measured 22.41 ms at B1: 33% high. The model does not know the new kernels. The flags fall on `moe`, `gemm` and `attention` and not on `other`, which are the classes whose kernels were replaced, and they say which tables to re-measure with `servedfloor-collect`. So the tool located the classes that changed, and its absolute number for the tuned stack is wrong until those tables are re-measured.
- **Stock B8 `moe` at 0.75 is a routing effect.** The case files carry no measured routing, so expert bytes are priced for uniform routing, which overstates them (`diagnose` prints the same note for the stock B8 slice: measured MoE is 0.74× the uniform estimate).
- Call counts differ too: the scenarios count one MoE kernel per layer (75 per step), while this build launches two to five per layer (150 to 375 measured, sorting and GEMM kernels counted separately), so both scenarios undercount MoE launches.

## Reproduce

The `check` cases are in the repository. The trace slices are a release asset, `servedfloor-case-study-traces.tar` (13.9 MB, sha256 `f1ea8ab88b33210741d8a6e6560d4e65c7d20de3e6aa221f9099cc477513be5e`), attached to the [v0.1.3 release](https://github.com/yuzhouo7/servedfloor/releases/tag/v0.1.3). It unpacks to `case-study-traces/glm53-mi308x-{stock,tuned}-{b1,c8}/rank{0..7}.pt.trace.json.gz`, with kernel and graph-launch events only.

```bash
curl -LO https://github.com/yuzhouo7/servedfloor/releases/download/v0.1.3/servedfloor-case-study-traces.tar
sha256sum servedfloor-case-study-traces.tar && tar xf servedfloor-case-study-traces.tar

servedfloor check --device mi308x examples/case-study/*.json

servedfloor diff --model glm53 --scenario rocm_stock --cand-scenario rocm_tuned --device mi308x --tp 8 --batch 1 --rows 6 --ctx 8192 case-study-traces/glm53-mi308x-stock-b1 case-study-traces/glm53-mi308x-tuned-b1

servedfloor diagnose --model glm53 --scenario rocm_stock --device mi308x --tp 8 --batch 1 --rows 6 --ctx 8192 case-study-traces/glm53-mi308x-stock-b1
```

For C8, use `--batch 8` and the `-c8` folders. Each slice is 40 s of one window (11–14 pure-decode steps), so its class numbers differ slightly from the full-window table: the slice deltas are moe -5.21, gemm -2.60, attention -1.32, other +1.05 at B1 and moe -4.03, gemm -2.74, attention -1.58, other +0.33 at C8. The largest difference in a class value is tuned C8 `moe`, 13.83 ms in the slice against 14.07 ms over the full window.

## Limitations

- One node, one day, one model, one context length. The stock stack was run twice and the tuned stack once.
- Random prompts give very low MTP acceptance: 1.3–2.1 tokens per step here, where real traffic on this model typically gives 3.3–5.5. The tok/s rows depend on acceptance and do not transfer to real traffic.
- The profiled windows were stalled by the profiler. Only kernel durations of four classes are used; the draft loop, collectives and host time are not measured, and 31% (C1) and 16% (C8) of the step saving is therefore not attributed to a class. The restructured draft loop sits in that remainder.
- The class table and the step times are separate measurements: classes from profiled windows, steps from unprofiled runs.
- The two all-reduce measurements marked [measured, not bundled] have no data in this repository. The bundled `mi308x` profile has its own in-graph all-reduce record ([bundled-data.md](bundled-data.md)).
- The case files use uniform routing. The tuned estimate has not been re-measured; this page reports it as it was.
