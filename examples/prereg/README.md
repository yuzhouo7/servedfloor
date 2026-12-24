# Pre-registered predictions

Every other bundled case was measured first and compared afterwards. A directory here is the other way round: the predictions, the pass lines and the measurement protocol are committed and pushed to GitHub before the measurement is taken, so the push time on GitHub shows they came first. The measured cases are added later in a separate commit, and the result is published whatever it is: misses stay, and no band changes after the push.

| Directory | What is new for servedfloor | Status |
|---|---|---|
| [`qwen3-a30/`](qwen3-a30/) | a model it has not seen (Qwen3-1.7B, counts carried over from Qwen3-4B); Qwen3-4B at 8K and 15K context | [measured](qwen3-a30/results/): 21 of 22 claim cells pass, 1 misses |
| [`qwen3-4b-mi308x/`](qwen3-4b-mi308x/) | a model spec written for an A30 on an MI308X; counts from vLLM 0.16 CUDA on a vLLM 0.34 ROCm build; no GEMM table at its shapes | [measured](qwen3-4b-mi308x/results/): 16 of 19 claim cells pass by the registered scorer (two B1 passes are scorer artefacts), 3 miss |
| [`qwen3-32b-mi308x/`](qwen3-32b-mi308x/) | a model never run (counts carried over from Qwen3-4B), TP4 on MI308X, B32, context to 16K, prefill to 16K; one primary endpoint on the collect tier; the measurement code frozen with the predictions | [measured](qwen3-32b-mi308x/results/): primary endpoint **PASS**, 20 of 20 cells within 15%, median 3.1%; all four secondary endpoints pass |

## Protocol history before the push

Both directories were revised between the first commit and the push. Every revision was before any measurement; none moved an estimate or a band. Commit times are the author times; the push time is GitHub's.

| UTC (2026-12-09) | Commit | Change |
|---|---|---|
| 07:56:27 | `8f36228` | predictions, pass lines and protocols for both directories |
| 08:00:33 | `9458f96` | the scorer: `diagnose` fixes (CUDA GEMM/FlashAttention classes, count each eager kernel in one step instead of two) |
| 08:02:10 | `23b2808` | review fixes before the push (stack-note handling for versionless scenarios, CHANGELOG/README wording) |
| 08:03:12 | `5cb80f9` | protocols pin `scored_with` = `23b2808` (which includes `9458f96`); MI308X `D6` narrowed from B1/B16 to B1 (`D3–D5` still profile both) and gained a `window ≥ 2 s` gate; A30 window gate lowered from 3 s to 2 s |
| 08:04:19 | `4a8c669` | a decode window shorter than 2 s only because the steps ran faster than predicted is scored from the per-request step instead of being INCONCLUSIVE, so a fast miss counts as a miss |
| 08:29:19 | push | head `4a8c669` |
| 08:29:40 | — | A30 measurement starts |
| 15:02:32 | — | MI308X measurement starts |

The last two protocol changes came 25–26 minutes before the first measurement. `5cb80f9` made the MI308X drift claim (`D6`) narrower (B1 only, not B16), added the `window ≥ 2 s` gate to MI308X (absent in `8f36228`), and lowered A30's window gate from 3 s to 2 s (all A30 decode windows were 3.39–12.40 s, so unaffected). `4a8c669` removed an asymmetry where fast steps were dropped as INCONCLUSIVE instead of scored — which lets a fast cell produce **either** a miss or a pass, so calling it strictly "harder to pass" is incomplete. All five MI308X B1 timed windows were under 2 s (1.60–1.61 s) because B1 ran fast; under `4a8c669` that produced 16 pass / 3 miss / 0 inconclusive (registered, and also with `wvSplitK` as `gemm`). Under `5cb80f9` (immediately before `4a8c669`), dropping only the two timed B1 claims (`D1-B1`, `D2-B1`) would have yielded 15 pass / 2 miss / 2 inconclusive; if the failed B1 cell gate also voided the four profiled B1 claims (`D3–D6`), the tally would have been 12 pass / 1 miss / 6 inconclusive.

From the repo root, `python3 examples/reproduce.py` re-scores all 15 timing cells (30 timing claims) directly from `results/raw/*.log` against `predictions.json` and `score.json` without writing files (the 11 trace-only claims need the sanitized traces attached to the `v0.5.0` release).
