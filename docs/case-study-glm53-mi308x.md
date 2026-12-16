# Case study: one ROCm optimisation of GLM-5.3 decode on MI308X

**Result.** On one 8x MI308X node, replacing the MoE, FP8 GEMM and indexer top-k kernels of a stock vLLM ROCm stack and fusing the absorbed-MLA query projections with their quantise steps cut the unprofiled decode step (one verify round, client median chunk gap) from 34.11 to 22.41 ms at concurrency 1 (-34.3%) and from 48.53 to 39.09 ms at concurrency 8 (-19.4%). Kernel durations from profiled windows place 8.11 ms of the 11.70 ms C1 saving (69%) and 7.93 ms of the 9.44 ms C8 saving (84%) in four kernel classes; the rest is in draft, communication and host time, which these windows cannot measure. Two things were left alone on purpose: the all-reduce library and the bytes read per token. servedfloor's own estimate for the tuned stack, from a scenario written for an earlier tuned build, came out 24% (B1) and 21% (B8) high; measured-to-model fell in every kernel class.

This page is the measurement record behind those sentences, including where the tool was wrong.

## Setup

- One node, 8x AMD Instinct MI308X. GLM-5.3 with FP8 block-scale weights and FP8 KV cache, TP8, MTP speculative decoding with 5 draft tokens (6 rows per request in the target pass), a vLLM 0.34 pre-release ROCm build, graph-mode decode, chunked prefill 8192.
- Two stacks in the same container image on the same node, measured back to back on the same day. **stock** is the image's defaults (AITER kernels as shipped). **tuned** is a kernel configuration plus a set of kernel replacements, listed [below](#what-changed-and-what-it-saved). Some of the tuned kernels are not public; this page reports what they changed, not how to obtain them.
- Workload: `vllm bench serve` with random prompts, 8192 input tokens, 1024 output tokens, EOS ignored. C8 is 64 requests at concurrency 8, C1 is 6 requests at concurrency 1; in steady decode C8 runs batch 8 (B8) and C1 batch 1 (B1), and the `check` cases use the B names. The engine's `/metrics` were snapshotted before and after each run.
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

"Engine time per step incl. prefill" is run duration divided by engine steps. Step time repeats within 1% across the two stock runs; tok/s moved 3–6% between them because draft acceptance moved. At C1 the tuned run accepted fewer drafts (1.62 tokens per step against 2.10 and 1.98, over 6 requests); this page cannot tell noise from an effect of the tuned stack. At C8 acceptance is about equal (1.40 against 1.32 and 1.38). Step time does not depend on acceptance and is the number to read.

## What not to optimise, and why

**The all-reduce library.** A trace of this engine puts collectives at the top. Up to 0.6.0, `servedfloor diagnose` on the stock trace slices ranked an all-reduce kernel first at both batch sizes (`aiter::allreduce_fusion_kernel_1stage` at B1, `aiter::lamportAllReduceTwoShotWaveSplit` at B8). Two measurements say that is mostly waiting, not wire time, and a third is consistent with it:

- In the bundled census of the earlier vLLM 0.33 stock path ([`examples/validation/glm53-hot8k-b1-census.json`](../examples/validation/glm53-hot8k-b1-census.json), B1; classes from a profiled window with the collective tail trimmed, step unprofiled), `comm` is 2.16 ms of a 33.84 ms step (6%). Collective kernels in a profiled window absorb waiting, so if anything this overstates wire time.
- An isolated in-graph all-reduce of the decode message (TP8, 73.7 KB) takes 8.6 µs on this node [measured, not bundled].
- Consistent but confounded: swapping in an alternative custom all-reduce together with a matching MoE-sorting kernel made end-to-end decode 3.3–9.2% slower [measured, not bundled]. It shows that one alternative lost, not that none could win.

Most of what a trace books as `comm` is a rank waiting inside a collective for the slowest rank. `diagnose` separates wire all-reduce from that skew; on the traces of this case study even the separated figure is unusable, for the reason in [the profiler lesson](#the-profiler-lesson).

**Bandwidth, and bytes per token.** The roofline bound is far below the measured step at B1: 4.0 ms against 33.84 ms in the bundled census (8.50×, at the fitted 4,924 GB/s read; 5.4× at the 3,124 GB/s stream micro-benchmark), and 4.61 ms against 34.11 ms in this case study's stock B1 case (7.40×). A step that far above its byte bound is not waiting for memory. Batch says the same: on the stock stack, eight concurrent requests take a 48.53 ms step against 34.11 ms for one, so most of the B1 step is a cost paid once per step, not per request. The bundled unprofiled step-rate cases for the earlier vLLM 0.33 stock path have the same shape (32.7, 38.6 and 51.1 ms at B1, B4, B8; `servedfloor validate`). At B1, decode here is bound by per-kernel cost and kernel count, so the tuned stack went after kernel efficiency in MoE, GEMM and the indexer, and did not try to move fewer bytes. At B8 the roofline gap is only 2.9× and uniform routing overstates the MoE byte bound, so this page makes no bandwidth claim there.

With the two `comm` kernels set aside, the top entries in the stock B1 `diagnose` ranking are the kernels the tuned stack replaced: the fused-MoE kernel (10.69 ms per step at B1, hint "grouped MoE GEMM"), `ck::kernel_gemm_xdl_cshuffle_v3` (5.42 ms, hint "FP8 GEMM, default kernel (try tuned or pre-shuffled block-scale kernels)") and `vllm::topKPerRowDecode` (1.21 ms, hint "indexer top-k").

## What changed and what it saved

The main changes the traces show between stock and tuned (`servedfloor diff`; not exhaustive, the sampler and some elementwise kernels changed too):

| Area | stock kernel | tuned kernel |
|---|---|---|
| MoE | fused-MoE assembly kernel `aiter::fmoe_bf16_*blockscaleFp8*` | `ck::kernel_moe_gemm` plus a separate MoE-sorting kernel |
| FP8 block-scale GEMMs | `ck::kernel_gemm_xdl_cshuffle_v3` and some hipBLASLt `Cijk_*` kernels | Triton block-scale GEMMs on pre-shuffled weights (`_gemm_a8w8_blockscale_preshuffle_*`) plus a split-K reduce kernel |
| Sparse-attention indexer | `vllm::topKPerRowDecode` | faster top-k kernels (`topk_per_row_decode_*` at B1, `radix_topk_one_block_decode_*` at B8) |
| MLA query path | hipBLASLt batched GEMMs (`Cijk_*`) for the absorbed W_UK and W_UV projections | the same products fused with RoPE and FP8 quantise: `_fused_wuk_rope_quant_pad16_kernel`, `_fused_wuv_fp8_quant_1x128_col_kernel` |

The tuned stack also restructures the draft (MTP) loop. Its effect is not measurable in these windows.

Kernel classes, de-skewed ms per pure-decode step, kernel durations only, mean over the full profiled window (stock 112 and 103 steps, tuned 100 and 101):

| class | C1 stock | C1 tuned | delta | C8 stock | C8 tuned | delta |
|---|---|---|---|---|---|---|
| moe | 11.01 | 5.79 | -5.22 | 17.94 | 14.07 | -3.88 |
| gemm | 8.00 | 6.58 | -1.42 | 10.52 | 9.11 | -1.40 |
| attention | 3.33 | 2.43 | -0.90 | 6.32 | 5.13 | -1.19 |
| other | 3.89 | 3.32 | -0.57 | 6.24 | 4.77 | -1.47 |
| four classes | 26.23 | 18.12 | -8.11 | 41.01 | 33.08 | -7.93 |

- MoE is the largest saving at both batch sizes. No class grew.
- **Corrected in 0.3.0.** Up to 0.2.1 this table read `gemm` -2.61 / -2.76, `attention` -1.35 / -1.59 and `other` +1.07 / +0.30, and said the tuned stack paid a small-kernel cost in `other`. That was the classifier, not the stack. It booked the two fused W_UK / W_UV kernels under `other`, although they replace a pair of hipBLASLt batched GEMMs (about 1,225 calls each in the stock B1 slice, none in the tuned one), and it did not recognise the new top-k kernels as the indexer's. `diagnose` now books them under `gemm` and `attention`. The four-class sums moved by 0.01 ms.

## The profiler lesson

On this node the torch profiler (Kineto, CUDA activities only) slowed graph replay for both stacks to 1.4–2.5% of the unprofiled step rate (profiled-window steps/s over neighbouring unprofiled windows: stock 0.021 and 0.025, tuned 0.016 and 0.014). The host-side graph launch took about 50–330 ms instead of about 0.3 ms. On another node of the same type, on an earlier date, the stock stack ran at 97% of its unprofiled rate under the same profiler configuration, so the tuned kernels are not the cause; which difference between the two nodes, builds or dates is, was not isolated.

Kernel durations are timed on the GPU. Whether they stay usable when the GPU sits idle most of the time (a lower clock would lengthen every kernel) was checked two ways:

- **Inside a graph replay the stall is a few long pauses, not slow kernels.** More than 99% of graph kernels start back to back; 0.4% start after a pause of more than 1 ms. The first kernel after a pause runs 1.19–1.37× the median of the same kernel started back to back, the kernels after it are back within a few percent by the second or third, and the extra time is at most 0.7% of any class, against class changes of 13–47% ([`examples/case-study/idle_check.py`](../examples/case-study/idle_check.py) on the slices).
- **The stock B1 classes are no higher than in a window that did not stall.** The bundled census was profiled at 97% of its unprofiled rate (earlier vLLM 0.33 build, another node): `moe` 11.01 against 11.05 ms, `gemm` 8.00 against 8.47 ms, `attention` 3.33 against 3.57 ms.

A clock lowered evenly for the whole window would pass the first check; the second argues against it, across builds. Anything that contains waiting is not usable: collectives (they absorb cross-rank skew), the draft loop, host gaps and in-graph bubbles. Here is `servedfloor diff` on the B1 trace slices:

```text
servedfloor diff: base (8r, 14 steps) -> cand (8r, 13 steps)
  de-skewed step: 1928.88 -> 1930.67 ms (+1.79 ms, speedup withheld)
  note: host gaps and in-graph bubbles are 97% (base) and 97% (cand) of the de-skewed step, usually a profiler stalling graph replay. Compare kernel durations only. Collectives include waiting and are excluded from the kernel ranking.
  model: GLM-5.3 on mi308x TP8/EP1 B=1 rows=6 ctx=8192

per-component ablation waterfall (de-skewed ms/step):
  component          base ms   cand ms  delta ms   % gain
  moe                  10.98      5.77     -5.21        -
  gemm                  7.99      6.58     -1.41        -
  attention             3.30      2.43     -0.87        -
  comm                 22.78     21.88     -0.91        -
  other                 3.93      3.34     -0.58        -
  draft                29.59     72.68    +43.09        -
  host_gap             68.89     15.88    -53.01        -
  in_graph_bubble    1795.75   1862.97    +67.22        -
```

Read on these traces:

- **Use** the `base ms`, `cand ms` and `delta ms` columns of `moe`, `gemm`, `attention` and `other`, and the kernel-delta list for kernels of those classes.
- **Ignore** the `comm`, `draft`, `host_gap` and `in_graph_bubble` lines and the "de-skewed step" total (1,929 ms where the unprofiled step is 34 ms). They are profiler artefacts.
- From 0.2.0 `diff` detects this (host gaps and in-graph bubbles over half the step) and withholds `% gain` and "gap closed", which are relative to that total; 0.1.x printed them with meaningless signs.
- `comm` kernels are left out of the kernel-delta list and the `diagnose` ranking on stalled traces like these, for the same reason. Up to 0.6.0 both listed them.
- The kernel-delta list also counts launches inside the draft graphs, which the waterfall books under `draft`, so the rows of one class do not add up to that class's line: with `--top 1000` the B1 `other` rows sum to -0.34 ms against -0.58 ms in the waterfall.

This is the rule already in [method.md](method.md#assumptions-and-limitations) and [diagnose.md](diagnose.md#1-capture): never use a profiled window's wall or step time. This case adds that the size of the stall varies by node, and that it reaches every line that includes a wait, not only the total.

## Checking servedfloor on this case

The four files in [`examples/case-study/`](../examples/case-study/) are `servedfloor check` cases built from the windows above: the unprofiled step, and the four kernel classes from the profiled window. `comm` and `draft` are left out on purpose, so their measured columns read 0.00.

| case | roofline | kernel est | measured step | measured/model | flagged `BELOW_ESTIMATE` (measured ÷ estimate) |
|---|---|---|---|---|---|
| stock B1 | 4.61 ms | 28.78 ms | 34.11 ms | 1.19 | gemm 0.72 |
| stock B8 | 16.99 ms | 48.02 ms | 48.53 ms | 1.01 | gemm 0.86, moe 0.75 |
| tuned B1 | 4.61 ms | 27.84 ms | 22.41 ms | 0.81 | moe 0.68, gemm 0.64 |
| tuned B8 | 16.99 ms | 47.13 ms | 39.09 ms | 0.83 | moe 0.58, gemm 0.79 |

- **Stock: warm in-graph GEMMs beat cold micro-benchmarks.** The stock total is 1.01–1.19× the estimate, but GEMMs in the graph run at 0.72× (B1) and 0.86× (B8) of an estimate built from cold micro-benchmarks. The bundled census shows the same on an earlier build (0.77×). The estimate is not a bound, and for in-graph GEMMs it has been high each time.
- **Tuned: the out-of-sample result.** The `rocm_tuned` scenario is unchanged since v0.1.0 and describes an earlier tuned build, not this one; the model does not know the new kernels. Its estimate is 24% high at B1 (27.84 ms against a measured 22.41 ms) and 21% high at B8 (47.13 against 39.09 ms). What does locate the change is the shift in measured ÷ estimate from stock to tuned: at B1 `moe` 1.30 → 0.68, `gemm` 0.72 → 0.64, `attention` 1.56 → 1.14; at B8 `moe` 0.75 → 0.58, `gemm` 0.86 → 0.79, `attention` 1.88 → 1.52. `other` fell as well (1.35 → 1.21 at B1, 2.17 → 1.73 at B8): the kernels added to it are fewer than those that left it. The `BELOW_ESTIMATE` flag alone does not single the changed classes out, because stock already flags `gemm`; compare the two runs. The absolute number for the tuned stack stays wrong until those tables are re-measured with `servedfloor-collect`.
- **`other` is 1.21–2.17× the estimate in all four cases.** The declared small-kernel counts in both scenarios are too low for this build.
- **Stock B8 `moe` at 0.75 is a routing effect.** The case files carry no measured routing, so expert bytes are priced for uniform routing, which overstates them (on the stock B8 slice `diagnose` gives 17.85 ms measured against a uniform estimate of 24.05 ms, 0.74×).
- Call counts differ too: the scenarios count one MoE kernel per layer (75 per step), while this build launches two to five per layer (150 to 375 measured, sorting and GEMM kernels counted separately), so both scenarios undercount MoE launches.

## Reproduce

The `check` cases are in the repository. The trace slices are a release asset, `servedfloor-case-study-traces.tar` (13.9 MB, sha256 `f1ea8ab88b33210741d8a6e6560d4e65c7d20de3e6aa221f9099cc477513be5e`), attached to the [v0.1.3 release](https://github.com/yuzhouo7/servedfloor/releases/tag/v0.1.3). It unpacks to `case-study-traces/glm53-mi308x-{stock,tuned}-{b1,c8}/rank{0..7}.pt.trace.json.gz`, with kernel and graph-launch events only.

```bash
curl -LO https://github.com/yuzhouo7/servedfloor/releases/download/v0.1.3/servedfloor-case-study-traces.tar
sha256sum servedfloor-case-study-traces.tar && tar xf servedfloor-case-study-traces.tar

servedfloor check --device mi308x examples/case-study/*.json

servedfloor diff --model glm53 --scenario rocm_stock --cand-scenario rocm_tuned --device mi308x --tp 8 --batch 1 --rows 6 --ctx 8192 case-study-traces/glm53-mi308x-stock-b1 case-study-traces/glm53-mi308x-tuned-b1

servedfloor diagnose --model glm53 --scenario rocm_stock --device mi308x --tp 8 --batch 1 --rows 6 --ctx 8192 case-study-traces/glm53-mi308x-stock-b1

python3 examples/case-study/idle_check.py case-study-traces/glm53-mi308x-*
```

For C8, use `--batch 8` and the `-c8` folders. Each slice is 40 s of one window (11–14 pure-decode steps), so its class numbers differ slightly from the full-window table: the slice deltas are moe -5.21, gemm -1.41, attention -0.87, other -0.58 at B1 and moe -4.03, gemm -1.38, attention -1.18, other -1.44 at C8. The largest difference in a class value is tuned C8 `moe`, 13.83 ms in the slice against 14.07 ms over the full window.

## Limitations

- One node, one day, one model, one context length. The stock stack was run twice and the tuned stack once.
- Random prompts give very low MTP acceptance: 1.3–2.1 tokens per step here, where real traffic on this model typically gives 3.3–5.5. The tok/s rows depend on acceptance and do not transfer to real traffic.
- The profiled windows were stalled by the profiler. Only kernel durations of four classes are used; the draft loop, collectives and host time are not measured, and 31% (C1) and 16% (C8) of the step saving is therefore not attributed to a class. The restructured draft loop sits in that remainder.
- The class table and the step times are separate measurements: classes from profiled windows, steps from unprofiled runs.
- The two all-reduce measurements marked [measured, not bundled] have no data in this repository. The bundled `mi308x` profile has its own in-graph all-reduce record ([bundled-data.md](bundled-data.md)).
- The case files use uniform routing. The tuned estimate has not been re-measured; this page reports it as it was.
