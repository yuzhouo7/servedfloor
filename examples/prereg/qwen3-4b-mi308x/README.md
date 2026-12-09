# Qwen3-4B on one MI308X: pre-registered

[`predictions.json`](predictions.json) holds the frozen estimates and the claims. They come from commit `341fc9d` (estimates identical to v0.3.0), and none of the inputs was measured on this stack:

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
| D6 | Counts calibrated on another engine and device drift | `COUNT_DRIFT` on `attention` or `other` in B1 or B16 |
| P1 | Time to first token is above the roofline bound | measured ≥ roofline, 2,048 and 8,192 |
| P2 | Measured ÷ estimate for prefill | 0.90–2.00 (expected 1.1–1.6) |

D2 and P2 are wide because nothing here is calibrated: on MI308X the bundled steps run 1.08–2.38× their estimate, and an uncalibrated estimate is not a prediction of the step. The narrow lines are D1 and P1, which the method claims always hold, and D3–D6, which say where the time and the counts go.

## Protocol

As close as possible to the A30 cases ([validation.md](../../../docs/validation.md#how-each-number-was-measured)):

- [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) at revision `1cfa9a7208912126459214e8b04321603b3df60c`, BF16, on one MI308X (TP1) of an 8-GPU node with the other GPUs idle.
- The vLLM 0.34 pre-release ROCm build of the [case study](../../../docs/case-study-glm53-mi308x.md), stock (AITER defaults), full graphs, prefix caching on, `max-num-batched-tokens` 8192, no speculative decoding.
- Decode: B requests share one 2,000-token prompt and generate 900 tokens each (EOS ignored); B in 1, 4, 8, 16. Step time is 1000 ÷ the engine's iteration-counter rate, scraped at 5 Hz over the window in which all B requests decode, median of 5 waves, no profiler. The context is the window midpoint.
- Prefill: one cold 2,048- and one cold 8,192-token prompt, empty prefix cache, client time to first token, median of 3, no profiler.
- Classes and calls: one profiled window at B1 and one at B16, separate from the timed runs. Only kernel durations and counts are used, never the window's wall time.

Measurement gate (a cell that fails it is INCONCLUSIVE): prompt and output lengths as above, all B requests in the decode window, no other process on the GPU, engine argv recorded.
