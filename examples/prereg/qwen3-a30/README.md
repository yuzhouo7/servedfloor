# Qwen3 on the bundled A30: pre-registered

Two sets on the A30 behind the bundled `qwen3-4b` cases. [`predictions.json`](predictions.json) holds the frozen estimates and claims; the estimates are identical to v0.3.0 for `qwen3-4b`, and `qwen3-1.7b` is added with this directory. Everything is scored at commit `23b2808` (`scored_with`): same estimates, and a `diagnose` that classes CUDA kernels and counts each eager kernel in one step.

- **A, a model servedfloor has not seen.** [`qwen3-1.7b`](../../../servedfloor/models/qwen3-1.7b.toml) is written from the checkpoint's config and safetensors headers. Its kernel counts are `qwen3-4b`'s per-layer counts carried over unchanged, and the `a30` profile has no GEMM at its shapes (decode GEMMs nearest-shape, LM head and prefill analytical). Every request has its own prompt, so it reads its own KV cache (the bundled cases share one prompt).
- **B, contexts not measured before.** `qwen3-4b` at 8K and 15K context; the bundled cases are at 2.4K.

| Cell | Roofline ms | Kernel estimate ms |
|---|---|---|
| A decode B1, ctx 2450 | 4.26 | 5.92 |
| A decode B4 | 5.22 | 6.80 |
| A decode B8 | 6.50 | 8.08 |
| A decode B16 | 9.07 | 10.71 |
| A prefill 2,048 cold | 52.5 | 63.9 |
| A prefill 8,192 cold | 258.3 | 272.8 |
| B decode B1, ctx 8450 | 10.62 | 14.38 |
| B decode B1, ctx 15450 | 11.80 | 15.56 |
| B decode B2, ctx 8450 | 12.05 | 15.56 |

## Claims and pass lines

| Id | Claim | Passes when |
|---|---|---|
| A1 | The decode step is above the roofline bound | measured ≥ roofline, every B |
| A2 | Measured ÷ estimate | 0.85–1.20 every B (expected 0.90–1.05) |
| A3 | In-graph GEMMs are no slower than the estimate | `gemm` ratio ≤ 1.00 at B1 and B16 |
| A4 | Kernel counts carry over per layer | at B1 `gemm` 113, `attention` 56, `other` 231 calls, each ± 10% |
| A5 | Time to first token is above the roofline bound | 2,048 and 8,192 |
| A6 | Measured ÷ estimate for prefill | 0.95–1.60 (expected 1.10–1.40) |
| B1 | The decode step is above the roofline bound | all three cells |
| B2 | Measured ÷ estimate | 0.85–1.25 (expected 0.92–1.10) |
| B3 | Long-context attention runs near its byte time | `attention` ratio 0.90–2.00 at B1, ctx 15450 |

The bands lean on what the bundled `qwen3-4b` cases showed on this GPU (decode 0.91–0.95, prefill 1.08 / 1.23, in-graph GEMMs 0.84–0.85 of the estimate); that is the point of set A: does it carry to another model.

## Protocol

Same GPU, image and engine flags as the bundled `qwen3-4b` cases ([validation.md](../../../docs/validation.md#how-each-number-was-measured)): one A30 (24 GB partition shared with an idle service), vLLM 0.16.0, torch 2.9.1+cu128, TP1, `--gpu-memory-utilization 0.5`, `--max-model-len 16384`, `--max-num-batched-tokens 8192`, prefix caching on, cascade attention off, BF16, default CUDA graphs, FlashAttention.

- A: [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. Decode: B requests, each with its own random 2,000-token prompt (new prompts every wave), 900 tokens out with EOS ignored; B in 1, 4, 8, 16; 5 waves. Prefill: a cold unique 2,048- and 8,192-token prompt, client time to first token, median of 7.
- B: Qwen/Qwen3-4B at revision `1cfa9a7208912126459214e8b04321603b3df60c`. Decode: B1 with an 8,000- and a 15,000-token prompt, B2 with two distinct 8,000-token prompts; new prompts every wave; 900 tokens out; 5 waves.
- Decode step time: 1000 ÷ the engine's iteration-counter rate, scraped at 5 Hz from one second after the last request's first token to one second before the first request ends; median of the waves; context at the window midpoint. No profiler.
- Classes and calls: a separate engine run with the torch profiler, one window each at A B1, A B16 and B B1 ctx 15450, started once all B requests decode. Per-class time and calls are the per-step medians `servedfloor diagnose` reports for the window's pure-decode steps at `scored_with` (kernel durations and counts only, never the window's wall time). At that commit `diagnose`, run on the (not bundled) Qwen3-4B profiler trace behind the bundled A30 cases, reproduces their census numbers (B1 GEMM 145 calls / 10.77 ms, attention 72 / 0.98 ms, other 295 / 0.79 ms).

Measurement gate (a cell that fails it is INCONCLUSIVE): prompt and output token counts exact in the responses; all B requests decoding through the window, window ≥ 2 s; no preemption (`vllm:num_preemptions` unchanged over the wave); the engine's KV capacity at startup holds B × (prompt + 900) tokens; the co-resident service's GPU memory the same before and after. A window shorter than 2 s only because the steps ran faster than predicted does not void the cell: its step is then the median over requests of the time from first to last token ÷ (output tokens − 1), from the same wave. So a fast miss is scored as a miss.
