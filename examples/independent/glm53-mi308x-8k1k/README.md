# Independent cells: GLM-5.3 8K in / 1K out on MI308X

Twenty throughput cells that were not used to set anything in servedfloor, predicted before they were measured, on a different node from the one the predictions were calibrated on. Every bundled throughput case before this one was measured first and compared afterwards, and the ±15% band was set from those same cells. The workload shape is not new: 11 of those 40 backtest cells are this 8K in / 1K out shape with MTP (on the stock engine path). New here are the node, the day, the tuned engine path, the calibration set, C2 and C6, and the boot without speculative decoding.

**All 20 cells land inside the registered interval. The median error is 5.2% and the maximum 17.4% (no-spec cold C6: the measurement is 14.8% below the prediction, 0.2% inside the band's lower edge). All 20 predictions are above the measurement.**

## How this differs from `examples/prereg/`

The predictions were registered in a private repository, not pushed here before the measurement. So the time order rests on that repository's commit and on the file's sha256, which the measurement's checker verified before scoring. Neither can be checked from here: the registered file is not published (only its sha256 and a copy that differs in two named fields), and `registered_utc` is written by the tool that made the predictions. It does not rest on a public push time, as it does for [`examples/prereg/`](../../prereg/). Read this directory as a blind test that has been published after the fact, not as a public pre-registration.

| UTC | Event |
|---|---|
| 2026-12-10 21:25 | calibration session on node1: hot 8K step time at B1 / B4 / B8 and cold 8K TTFT, once with MTP and once without (the 8 cases in `cases/glm53-indep-{hot8k,cold8k}-*`) |
| 2026-12-11 03:08 | predictions written with servedfloor 0.5.0 (`e458204`) from those 8 cases plus an assumed MTP yield (`registered_utc`) |
| 2026-12-11 03:24 | predictions committed in the private repository (commit time); sha256 `151f44a9…` written into the checker's invocation |
| 2026-12-11 12:47 | measurement on node2 starts; the checker refuses to score if the sha256 differs, and marks the run an independence violation if `registered_utc` is not before the start or if node2 is node1 |

## What was predicted and measured

- **Model and stack.** GLM-5.3 at TP8 on one 8-GPU MI308X node, running a pre-release vLLM 0.34 ROCm build on its tuned path. The engine was booted twice with the same arguments, once with MTP (5 draft tokens) and once with speculative decoding removed. Each boot is predicted from its own four calibration cases only, plus, for MTP, the assumed yield.
- **Workload.** A closed-loop client sends chat completions of 8,192 prompt tokens (random-word text fitted with the server's tokenizer) and receives exactly 1,024 output tokens (ignore EOS, usage checked), at concurrency 1, 2, 4, 6 and 8. Cold cells have no prefix-cache hit. Hot cells first prime the first ~7,680 tokens alone. The engine reused 7,616 tokens (119 blocks of 64) in every hot cell, as in the bundled 8K/1K cases; the predictions assumed 7,680, which raises the hot predictions by under 1%.
- **What is scored.** Output tokens per second, total output tokens divided by wall time.
- **Interval.** The calibrated tier's ±15% band (`docs/throughput.md`), at an assumed MTP yield of 3.4. That yield was taken from earlier runs of this workload (`examples/validation/glm53-tput-8k1k-*`, 3.3–3.7), not from the calibration cases, which measured 5.1–5.6 on their 6,144-token outputs over one repeated prefix. The measured yields were 3.15–3.65.

| Cell | MTP measured | MTP predicted | error | no-spec measured | no-spec predicted | error |
|---|---:|---:|---:|---:|---:|---:|
| cold C1 | 131.9 | 132.6 | +0.6% | 57.3 | 61.8 | +8.0% |
| cold C2 | 187.7 | 206.0 | +9.8% | 105.8 | 109.8 | +3.8% |
| cold C4 | 274.3 | 294.7 | +7.4% | 172.1 | 177.6 | +3.2% |
| cold C6 | 340.1 | 356.3 | +4.8% | 194.0 | 227.8 | +17.4% |
| cold C8 | 383.2 | 399.1 | +4.2% | 261.9 | 268.1 | +2.4% |
| hot C1 | 147.7 | 152.1 | +3.0% | 62.5 | 65.7 | +5.1% |
| hot C2 | 240.2 | 256.9 | +7.0% | 116.6 | 122.7 | +5.3% |
| hot C4 | 382.8 | 411.3 | +7.5% | 208.3 | 213.9 | +2.6% |
| hot C6 | 491.3 | 541.8 | +10.3% | 270.0 | 291.1 | +7.8% |
| hot C8 | 588.3 | 647.2 | +10.0% | 354.9 | 360.4 | +1.6% |

Output tok/s; error = predicted ÷ measured − 1.

## How to read it

- **The interval held, narrowly in one cell.** No-spec cold C6 measured 194.0 tok/s against a lower bound of 193.6: 14.8% below the prediction (an error of +17.4% as defined above), inside by 0.2%. It is also out of line with its neighbours: C4 measured 172.1 and C8 261.9, so C6 gains 22 tok/s where C8 then gains 68. The checker's measurement gates passed for it, and it is reported as measured.
- **The error has a sign.** Every prediction is above its measurement, with a median of 5.2%. A band that is symmetric about the point is wider than it needs to be on the high side and narrower on the low side. The bundled backtest leans the same way (32 of 40 errors positive on the current release; 29 of 40 in 0.7.0 before linear all-reduce extrapolation above 64 MiB, `docs/throughput.md`), so the sign is not new; here it is every cell. Twenty cells from one stack and one day do not say how large the bias is in general. It is the first thing to check in the next independent set.
- **MTP at the measured yield.** The registered `by_yield` table, read at each cell's measured yield, gives a median error of 5.9% and a maximum of 11.3%, and all 10 cells fall inside. For the MTP cells at the assumed yield of 3.4 the median is 7.2%. The difference is small because the assumed yield came from earlier runs of the same workload.
- **What this does not test.**
  - Another model or device.
  - Another workload shape: 11 cells of this 8K/1K shape (MTP, stock path) are among the 40 backtest cells that set the band.
  - Variable output lengths, arrivals or queueing: the model is a closed loop with fixed lengths (`docs/throughput.md`).
  - Whether `rocm_tuned`-style counts transfer: the calibration and the cells ran the same stack.

## Files

- `predictions.json`: the registered predictions. This published copy differs from the registered file in two fields, which the file itself records under `published_copy`:
  - `calibration.host` named the machine and now holds the public label `node1`.
  - `calibration.run_id`, an internal job id, is removed.
- `cases/`: the 8 calibration cases and the 2 measured throughput cases. `servedfloor validate --cases cases` (from a clone) runs them as ordinary validation cases. It prices hot cells at the measured cache hit and MTP cells at the measured yield, so its numbers differ slightly from the registered ones. Its summary line (in releases after 0.5.0) names the bundled backtest as where the interval came from; in 0.5.0 it says the envelope was set from the cases it scores, which is not so for this directory.
- `predict.py`: rebuilds every registered number from the 8 calibration cases with `servedfloor throughput`. Run it with servedfloor 0.5.0, installed or from a clone's root. It exits 0 when all of them match.
- `score.py` → `score.json`: per-cell scores and the summary above, from `predictions.json` and the two measured cases. From the repo root, `python3 examples/reproduce.py` checks these 20 cells (plus the 15 pre-registered timing cells and `servedfloor validate`) without writing files.
- Not published: engine logs, client per-request logs and the Prometheus scrapes. These runs were not profiled, so there are no traces.
- Runs: the calibration session was attempted six times. One was inconclusive (the boot without speculative decoding failed its prefix-hit gate), four never reached the GPUs, and the sixth is the one used; no prediction was made before it. The cells were measured once. No measured run was set aside.
- `node1` and `node2` name machines within this directory only; they are not the nodes of the bundled cases.
