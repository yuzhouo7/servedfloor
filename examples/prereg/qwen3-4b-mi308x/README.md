# Qwen3-4B on one MI308X: pre-registered

[`predictions.json`](predictions.json) holds the frozen estimates and the claims. They come from commit `341fc9d` (estimates identical to v0.3.0) and are scored at `23b2808` (`scored_with`: same estimates, with the `diagnose` fixes). None of the inputs was measured on this stack:

- the `qwen3-4b` spec and its kernel counts were written from vLLM 0.16 on one NVIDIA A30;
- the `mi308x` profile has no GEMM at Qwen3-4B shapes: decode GEMMs are priced from the nearest measured shape, the LM head and prefill GEMMs analytically, and attention analytically.

| Cell | Roofline ms | Kernel estimate ms |
|---|---|---|
| decode B1, ctx 2450 | 1.71 | 5.28 |
| decode B4 | 1.93 | 5.43 |
| decode B8 | 2.22 | 5.78 |
| decode B16 | 2.81 | 6.38 |
| prefill 2,048 cold | 79.5 | 160.8 |
| prefill 8,192 cold | 391.4 | 888.3 |

## Claims and pass lines

| Id | Claim | Passes when |
|---|---|---|
| D1 | The decode step is above the roofline bound | measured ≥ roofline, every B |
| D2 | Measured ÷ estimate | 0.90–2.40 every B (expected 1.0–1.5) |
| D3 | In-graph GEMMs are no slower than the estimate | `gemm` ratio ≤ 1.00 at B1 and B16 |
| D4 | Small kernels run slower than the minimum kernel time | `other` ratio ≥ 1.50 at B1 and B16 |
| D5 | The GEMM count follows from the fusion rules alone | 145 calls ± 10% at B1 and B16 |
| D6 | Counts calibrated on another engine and device drift | `COUNT_DRIFT` on `attention` or `other` at B1 |
| P1 | Time to first token is above the roofline bound | measured ≥ roofline, 2,048 and 8,192 |
| P2 | Measured ÷ estimate for prefill | 0.90–2.00 (expected 1.1–1.6) |

D2 and P2 are wide because nothing here is calibrated: on MI308X the bundled steps run 1.08–2.38× their estimate, and an uncalibrated estimate is not a prediction of the step. D1 and P1 are what the method claims always holds, but here they are weak tests: the bound is about a third of the estimate. The sharper lines are D3–D6, which say where the time and the counts go. D6 looks at B1 only: on the A30 the same spec already drifts at B16 (attention 36 calls against 72), so B16 would not test the change of engine and device.

## Protocol

As close as possible to the A30 cases ([validation.md](../../../docs/validation.md#how-each-number-was-measured)):

- [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) at revision `1cfa9a7208912126459214e8b04321603b3df60c`, BF16, on one MI308X (TP1) of an 8-GPU node with the other GPUs idle.
- The vLLM 0.34 pre-release ROCm build of the [case study](../../../docs/case-study-glm53-mi308x.md), stock (AITER defaults), full graphs, prefix caching on, `max-num-batched-tokens` 8192, no speculative decoding.
- Decode: B requests, each with its own random 2,000-token prompt (new prompts every wave), generate 900 tokens each (EOS ignored); B in 1, 4, 8, 16. Distinct prompts make every request read its own KV cache, which is what the bound charges (on a 256 MB last-level cache, one shared prompt's KV could be served from cache). Step time is 1000 ÷ the engine's iteration-counter rate, scraped at 5 Hz from one second after the last request's first token to one second before the first request ends, median of 5 waves, no profiler. The context is the window midpoint.
- Prefill: three distinct cold prompts each of 2,048 and 8,192 tokens (none shares a prefix with anything cached), client time to first token, median of the three, no profiler.
- Classes and calls: one profiled window at B1 and one at B16, separate from the timed runs, started once all B requests decode. Per-class time and calls are the per-step medians `servedfloor diagnose` reports for the window's pure-decode steps at `scored_with`; only kernel durations and counts are used, never the window's wall time.

Measurement gate (a cell that fails it is INCONCLUSIVE): prompt and output token counts exact in the responses, all B requests decoding through the window, window ≥ 2 s, no preemption, no other process on the GPU, engine argv recorded. A window shorter than 2 s only because the steps ran faster than predicted does not void the cell: its step is then the median over requests of the time from first to last token ÷ (output tokens − 1), from the same wave. So a fast miss is scored as a miss.
