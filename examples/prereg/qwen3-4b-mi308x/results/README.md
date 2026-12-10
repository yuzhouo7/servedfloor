# qwen3-4b-mi308x: results

The predictions in [`../predictions.json`](../predictions.json) were pushed to GitHub at 2026-12-09T08:29:19Z, in the same push as the A30 pre-registration (head `4a8c669`). The measurement ran from 15:02:32Z to 15:09:25Z that day (`raw/receipt.json`). Nothing in `..` changed after the push. Scoring used servedfloor at `scored_with` = `23b2808`, as the protocol requires.

**By the registered scorer, 16 of 19 claim cells pass and 3 miss; none is inconclusive. Two of the B1 passes are artefacts of a scorer defect described below. D3-B1 is vacuous, because the scorer found no GEMM. D4-B1 passes only because 145 GEMMs were booked as small kernels. With that kernel counted as a GEMM the tally is again 16 / 3, but the misses are D2-B1, D4-B1 and P2-2048.** Every wave passed the gate: exact token counts, no preemption, all eight GPUs idle before and after (99.76% VRAM free, no processes), and the engine argv recorded. All five B1 waves had windows shorter than 2 s (1.60–1.61 s) only because the steps ran faster than predicted. The protocol scores such a fast miss as a miss, using the per-request step. Two of the three misses are fast.

| claim | cell | measured | pass line | verdict |
|---|---|---|---|---|
| D1 | decode B1 / B4 / B8 / B16 | 4.001 / 6.180 / 6.691 / 7.754 ms vs roofline 1.707 / 1.927 / 2.221 / 2.808 | ≥ roofline | PASS ×4 |
| **D2** | **decode B1** | **ratio 0.757** (4.001 ms vs estimate 5.282) | **0.90–2.40** | **MISS** |
| D2 | decode B4 / B8 / B16 | ratio 1.138 / 1.158 / 1.215 | 0.90–2.40 | PASS ×3 |
| D3 | gemm, B1 / B16 | ratio 0.000 / 0.973 | ≤ 1.00 | PASS ×2 (B1 vacuous: no GEMM found, see below) |
| D4 | other, B1 / B16 | ratio 5.196 / 1.714 | ≥ 1.50 | PASS ×2 (B1 is an artefact, see below) |
| **D5** | **gemm calls, B1** | **0** | **145 ± 10%** | **MISS** (scorer defect, see below) |
| D5 | gemm calls, B16 | 145 | 145 ± 10% | PASS |
| D6 | COUNT_DRIFT at B1 | `other` 341 against 294.8; attention 72 against 72 | drift on attention or other | PASS |
| P1 | prefill 2048 / 8192 | 137.37 / 1041.70 ms vs roofline 79.53 / 391.35 | ≥ roofline | PASS ×2 |
| **P2** | **prefill 2048** | **ratio 0.854** (137.37 ms vs estimate 160.84) | **0.90–2.00** | **MISS** |
| P2 | prefill 8192 | ratio 1.173 | 0.90–2.00 | PASS |

No measured context was more than 10% from 2450 (range 2428–2443), so no cell was re-estimated.

## The scorer misread the B1 window

At B1 this vLLM build runs every GEMM as vLLM's ROCm skinny-GEMM kernel `wvSplitK_hf_sml_`: 145 calls a step, which is 36 layers × 4 plus the LM head, exactly the count the spec declares. `diagnose` at `23b2808` has no pattern for that kernel name, so it books all 145 calls in `other`, and the B1 window shows no GEMMs at all. That is a defect in the scoring tool, found while scoring. The registered verdicts above are what the pinned commit says, and they stand. The table below re-reads the same two windows with that one kernel moved to `gemm`. It is a second reading, not a replacement. D5-B1 is scored against "within 10% of 145", the reading less favourable to the prediction; the `COUNT_DRIFT` flag itself is not raised on zero measured calls.

| claim, B1 | registered (`23b2808`) | with `wvSplitK` as gemm |
|---|---|---|
| D3 gemm ratio | 0.000, PASS (vacuous: no GEMM found) | 0.581, PASS |
| D4 other ratio | 5.196, PASS | **1.439, MISS** |
| D5 gemm calls | **0, MISS** | 145, PASS |
| D6 drift | other 341 / 294.8, PASS | other 196 / 294.8, PASS |

The count stays at 16 PASS and 3 MISS, but the misses move. With `wvSplitK` counted as a GEMM, the GEMM count prediction (D5) held. The small-kernel claim (D4) failed at B1: the 196 small kernels took 0.99 ms against an estimate of 0.69 ms, 1.44× rather than the predicted ≥ 1.50×. B16 is unaffected because it ran Tensile `Cijk_*` GEMMs (hipBLASLt), which the classifier knows. The classifier fix goes in a separate commit, with its effect on every bundled case reported there.

## The misses

**D2 decode B1, 24% fast.** The estimate prices decode GEMMs from the nearest MI308X shape in the bundled tables, which the collector measured with `torch.matmul` (the profile does not record which kernel ran): 4.43 ms a step. At B1 the engine switched to the skinny kernel, which took 2.57 ms, 0.58× the estimate. It read weights at 3,126 GB/s, which is the device's stream micro-benchmark (3,124 GB/s) rather than the 4,924 GB/s marginal rate the profile prices decode with. At B16 the engine ran `Cijk_*` GEMMs, and the GEMM estimate held to 3% (4.40 against 4.52 ms). The model has one GEMM implementation per shape. The engine chooses a different one at small M. The step grew 55% from B1 to B4 (4.00 to 6.18 ms), against 3% in the estimate. That is consistent with the kernel switching back between B1 and B4, but B4 was not profiled, so it is not shown.

**P2 prefill 2048, 15% fast; 8192 is 17% slow.** Measured TTFT grows 7.6× from 2,048 to 8,192 tokens. The estimate grows 5.5× and the roofline bound 4.9×. So the estimate is too flat in prompt length on this stack: high at 2K, low at 8K. Prefill was not profiled, so this does not say which class is responsible. The prefill estimate here is mostly analytical GEMM (154 of 161 ms at 2K), with no MI308X table at these shapes.

## What else the windows show

- **Per-call cost, not counts, is what the decode estimate misses here.** The ratio is 0.76, 1.14, 1.16, 1.22 from B1 to B16. The B1→B4 step is a different GEMM kernel at B1 (above). From B4 to B16 the ratio rises 7%. Call counts are identical at B1 and B16 (145 / 72 / 196), unlike the A30, where attention calls halved at B16. Attention is 3.7× its analytical estimate at B1 (0.61 against 0.17 ms) and 1.84× at B16 (2.16 against 1.17). Small kernels are 1.44× at B1 and 1.71× at B16.
- **Counts drift the way D6 predicted, and more than the scorer said.** With `wvSplitK` counted as a GEMM, this build launches 196 small kernels a step against the 294.8 calibrated on vLLM 0.16 CUDA: −34%, at both B1 and B16. The window shows per-layer fused Triton kernels (`fused_add_rms_norm`, `mul…silu`). It does not show whether the 99 missing calls come from these fusions, or whether the change is due to the engine version or the backend; that was not isolated. Attention matched at 72 calls: 36 `paged_attention_ll4mi_QKV` plus 36 `reduce`.
- **The profiled windows stalled, and only kernel durations are used.** The protocol requires that. Each window has 25 aligned pure-decode steps, and its de-skewed step is about 109 ms, against 4–8 ms unprofiled. That is the profiler's host-side stall on this stack, already documented in the [case study](../../../../docs/case-study-glm53-mi308x.md). Summed kernel time per step is 4.17 ms at B1, 4% above the whole unprofiled step (4.00 ms), and 7.73 against 7.75 ms at B16. So kernel durations in the profiled windows run somewhat long. That works against D3 and in favour of D4. D4-B16 (1.71 against 1.50) has not been checked against an unstalled window.

## Files

- `raw/`: `decode.log` and `prefill.log` (one JSON line per wave, with its gate), `profile-b1.log` and `profile-b16.log`, `receipt.json` (engine argv for the timed and profiled engines, environment, model sha256, idle gates, phase times), and `smi-before.txt` and `smi-after.txt` (GPU process lists).
- `score.json`: per-cell measurements and estimates, both readings of each profiled window, and every claim verdict.
- `run.py` and `sfbench2.py`: the measurement script and client as run. In `run.py`, two environment-variable names and comments that referred to the local job runner were replaced. The engine ran with `HIP_VISIBLE_DEVICES=0`. The `env` in `receipt.json` is the runner's, which sees all eight GPUs so the idle gate can check them.
- `score.py`: run as `python3 score.py raw TRACEDIR SFDIR ../predictions.json`, with SFDIR a checkout at `23b2808` and TRACEDIR and SFDIR absolute paths (the scorer runs servedfloor from inside SFDIR). It orders the two windows by file modification time, B1 first.
- The Kineto traces and engine logs are not in the repository, because they carry the local build's commit and container ids. Sanitized copies of the two traces are attached to the [v0.5.0 release](https://github.com/yuzhouo7/servedfloor/releases/tag/v0.5.0) as `servedfloor-prereg-traces-sanitized.tar` (sha256 `7ad1beaf3c55fe512d3fe504b421cde8bcbb7c92af92f8027b972422a4a44269`), with the sanitizer, what it removed (the engine build string, the container id, trace ids, host pointers) and the replay commands. From them the registered scorer writes a `score.json` byte-equal to this one, both readings of D3–D6 included. The engine logs are not published. The originals' sha256:
  - B1 window: `6ddc4b28417bd98c29fe545c2e5cb219031872673b11c72906acf19117542fd8`
  - B16 window: `f20fcb1b11375d1acd9c7f6ccd965ecf9e44ae78f3b3524c6508420f047b9349`

The protocol's last scoring rule names `servedfloor check` and validation cases next to the predictions. As with the A30 results, the verdicts come from `diagnose` and the measured numbers in `score.json`, and no validation case was added.
