# qwen3-a30: results

The predictions in [`../predictions.json`](../predictions.json) were pushed to GitHub at 2026-12-09T08:29:19Z (head `4a8c669`). The measurement began 21 s later (`raw/state-before.txt`, 08:29:40Z) and ended at 08:42:30Z. Nothing in `..` changed after the push. Scoring used servedfloor at `scored_with` = `23b2808`, as the protocol fixes.

**21 of 22 claim cells pass and 1 misses. No cell is inconclusive.** Every wave passed the gate (exact token counts, no preemption, window ≥ 2 s, none short only because steps ran fast). The co-resident services' GPU memory was 10,063 MiB before and after, and neither restarted.

| claim | cell | measured | pass line | verdict |
|---|---|---|---|---|
| A1 | decode B1 / B4 / B8 / B16, ctx 2450 | 5.995 / 7.177 / 8.791 / 13.105 ms vs roofline 4.255 / 5.219 / 6.504 / 9.074 | ≥ roofline | PASS ×4 |
| A2 | decode B1 / B4 / B8, ctx 2450 | ratio 1.013 / 1.056 / 1.088 | 0.85–1.20 | PASS ×3 |
| **A2** | **decode B16, ctx 2450** | **ratio 1.224** (13.105 ms vs estimate 10.711) | **0.85–1.20** | **MISS** |
| A3 | gemm, B1 / B16 | ratio 0.876 / 0.903 | ≤ 1.00 | PASS ×2 |
| A4 | calls per step, B1 | gemm 113, attention 56, other 231 | ±10% of 113 / 56 / 231.3 | PASS |
| A5 | prefill 2048 / 8192 | 81.03 / 368.52 ms vs roofline 52.47 / 258.31 | ≥ roofline | PASS ×2 |
| A6 | prefill 2048 / 8192 | ratio 1.267 / 1.351 | 0.95–1.60 | PASS ×2 |
| B1 | Qwen3-4B decode B1 ctx 8450 / B1 ctx 15450 / B2 ctx 8450 | 13.796 / 15.995 / 15.240 ms vs roofline 10.622 / 11.802 / 12.046 | ≥ roofline | PASS ×3 |
| B2 | same three cells | ratio 0.960 / 1.028 / 0.980 | 0.85–1.25 | PASS ×3 |
| B3 | attention, B1 ctx 15450 | ratio 1.262 | 0.90–2.00 | PASS |

No measured context was more than 10% from the predicted one (largest gap 0.6%), so no cell was re-estimated.

## The miss: B16 decode

The kernel estimate is 22.4% low at B16 against a 20% pass line. The profiled B16 window (164 aligned steps) shows where the time went:

| class | estimate ms | profiled ms | estimated calls | profiled calls |
|---|---|---|---|---|
| gemm | 5.299 | 4.784 | 113 | 113 |
| attention | 5.140 | 6.538 | 56 | 28 |
| other | 0.273 | 0.897 | 231.3 | 287 |

- **Attention, 1.4 ms over.** At B16 FlashAttention ran one kernel per layer (`flash_fwd_splitkv_kernel`), where at B1 it also ran `flash_fwd_splitkv_combine_kernel`. That is 28 calls instead of 56, and each call is slower than the model's bandwidth term predicts.
- **Other, 0.6 ms over.** 287 small kernels against the model's 231, which is 24% more and would be flagged COUNT_DRIFT. The model's small-kernel counts were taken at B1 and carried over unchanged to every batch size.
- **Gemm, 0.5 ms under.** This partly offsets the other two.

The bundled Qwen3-4B B16 case on the same GPU already showed both drifts: 36 attention calls against 72, and 367 small kernels against 295. The 1.7B counts were carried over from the 4B spec at B1, as the predictions say, so this miss is that known limitation, now measured on a model nobody had looked at. Both errors grow with batch size: the ratio goes 1.013, 1.056, 1.088, 1.224 from B1 to B16. The prediction assumed a flat error and the measurement contradicts it. Fixing it means making call counts depend on batch size, which needs more than one calibration batch size. That is future work, and none of it changes this result.

## Passes worth reading closely

- **Prefill is 27–35% above the estimate.** That passes only because the pass line (0.95–1.60) was set wide in advance, from the 4B bundled cases. The prefill estimate is a weak prediction on this GPU, not a validated one.
- **B3 attention is 26% over at ctx 15450.** This is inside its 0.90–2.00 line, which was also wide by design.
- **The gemm estimate is 10–12% high at both batch sizes (A3).** A3 only required gemm not to be under-predicted.

## Noted, not a gate

At the after-snapshot the GPU showed 52% utilisation, against 0% before, with the same memory and the same process list. The protocol gates on co-resident memory and restarts, not on utilisation, so this changes no verdict. Most waves agree to within 0.5%. B2 ctx 8450 spread 15.13–15.89 ms across its five waves, and its median is the reported value.

## Files

- `raw/`: client logs (one JSON line per wave, with its gate), state before and after (container names and GPU UUID replaced), and `PREREG.txt`, written by the run script before serving.
- `score.json`: per-cell measurements, estimates and profiled class breakdowns, plus every claim verdict.
- `sfbench2.py`, `run.sh`: the measurement client and server script as run. `run.sh` takes the image and the co-resident container names from the environment.
- `score.py`: run as `python3 score.py RUNDIR SFDIR ../predictions.json`, with SFDIR a checkout at `23b2808`. Both paths must be absolute (`"$PWD/raw"`): the scorer runs servedfloor from inside SFDIR. It reads the profiled windows from `prof-*` directories inside RUNDIR and writes `RUNDIR/score.json`.
- Kineto traces are not in the repository (43 MB). Sanitized copies are attached to the [v0.5.0 release](https://github.com/yuzhouo7/servedfloor/releases/tag/v0.5.0) as `servedfloor-prereg-traces-sanitized.tar` (sha256 `7ad1beaf3c55fe512d3fe504b421cde8bcbb7c92af92f8027b972422a4a44269`), with the sanitizer, what it removed (Python call stacks, the engine build string, host and trace ids, host pointers) and the replay commands. From them the registered scorer writes a `score.json` byte-equal to this one, the trace-dependent rows A3, A4 and B3 included. The originals' sha256:
  - B1: `220d6215d50b410c7fa9e9671cf407e29e2743ec85092f8eb7269cae27d9d761`
  - B16: `bfdf292dc88fb02b7c6364fe62f3690adea44187927686bb29806f32020fe7e2`
  - Qwen3-4B, ctx 15450: `3f6402238164779a75afa409ab6ce2d577120ee1f2e740235847a05588bb8800`
