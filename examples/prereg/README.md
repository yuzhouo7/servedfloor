# Pre-registered predictions

Every other bundled case was measured first and compared afterwards. A directory here is the other way round: the predictions, the pass lines and the measurement protocol are committed and pushed to GitHub before the measurement is taken, so the push time on GitHub shows they came first. The measured cases are added later in a separate commit, and the result is published whatever it is: misses stay, and no band changes after the push.

| Directory | What is new for servedfloor | Status |
|---|---|---|
| [`qwen3-a30/`](qwen3-a30/) | a model it has not seen (Qwen3-1.7B, counts carried over from Qwen3-4B); Qwen3-4B at 8K and 15K context | [measured](qwen3-a30/results/): 21 of 22 claim cells pass, 1 misses |
| [`qwen3-4b-mi308x/`](qwen3-4b-mi308x/) | a model spec written for an A30 on an MI308X; counts from vLLM 0.16 CUDA on a vLLM 0.34 ROCm build; no GEMM table at its shapes | [measured](qwen3-4b-mi308x/results/): 16 of 19 claim cells pass by the registered scorer (two B1 passes are scorer artefacts), 3 miss |

## Protocol history before the push

Both directories were revised between the first commit and the push. Every revision was before any measurement; none moved an estimate or a band. Commit times are the author times; the push time is GitHub's.

| UTC (2026-12-09) | Commit | Change |
|---|---|---|
| 07:56:27 | `8f36228` | predictions, pass lines and protocols for both directories |
| 08:02:10 | `23b2808` | the scorer: `diagnose` fixes (CUDA kernel classes, eager kernels counted in two steps) |
| 08:03:12 | `5cb80f9` | protocols pin `scored_with` = `23b2808`; the MI308X count claim narrowed from "in at least one cell" to "at B1", and B16 dropped from its profiled cells |
| 08:04:19 | `4a8c669` | a decode window shorter than 2 s only because the steps ran faster than predicted is scored from the per-request step instead of being INCONCLUSIVE, so a fast miss counts as a miss |
| 08:29:19 | push | head `4a8c669` |
| 08:29:40 | — | A30 measurement starts |
| 15:02:32 | — | MI308X measurement starts |

The last two protocol changes came 25–26 minutes before the first measurement. Both make a pass harder, not easier: a claim restricted to B1 cannot be met by another cell, and a fast window that would have been set aside is scored. They mattered: all five MI308X B1 windows were short because the steps ran fast, and D2-B1 is scored as a fast miss under `4a8c669`. Under the protocol of `8f36228` it would have been INCONCLUSIVE.
