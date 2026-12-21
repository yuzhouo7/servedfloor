# Measurement records

`servedfloor device` builds a device profile from JSON-lines measurement records written by your own micro-benchmark: `records.jsonl`, optionally `rccl.jsonl`, and optionally extra records from a serving trace. Only the fields below are read; anything else is ignored. [`examples/records-synthetic/`](../examples/records-synthetic/) is a synthetic example; `records-a30` and `records-mi308x` hold the records of the bundled devices.

## records.jsonl

| `type` | Fields | Used as |
|---|---|---|
| `info` | `device`, `cu`, optional `torch`, `hip`, `aiter` | Identity, copied into the profile. |
| `hbm` | `op` (`read` / `write`), `gib`, `gbps`, optional `via` (how it was read, e.g. `min(sum,amax)`, `gemv_m8_bf16`) | Best `read` is the measured sustained read bandwidth (`hbm_read_gbps`). The best read per size is kept in `hbm_read_by_gib` and every read by method in `hbm_read_by_via`. Measure several sizes: small buffers can sit in cache. |
| `gemm` | `family` (any kernel-family name; `bf16` and names starting with `fp8` also feed the headline peaks), `m`, `n`, `k`, `us`, `tflops` | Every record goes into `gemm_table` and is looked up by family and per-rank (N, K) for the kernel-level estimate, interpolated in M. Measure decode-size M (1–128) on the shapes your models serve, plus a large-M point for the peak. |
| `gemm_error` | `family`, `m`, `n`, `k`, `error` | Not read. A shape the family could not run, with the exception. |
| `bmm` | `family`, `b`, `m`, `n`, `k`, `us`, optional `label`, `what` | One batched GEMM `[b, m, k] @ [b, k, n]`. Goes into `bmm_table[family]`. |
| `moe` | `family`, `tokens`, `top_k`, `experts`, `n`, `k`, `distinct`, `us`, optional `swiglu_limit`, `quant_type`, `label`, `what` | One routed-expert layer (gate/up, activation, down, weighted combine) for `tokens` tokens routed to `top_k` of `experts`; `n` is one expert's intermediate width, `k` the hidden size, `distinct` the experts the routing touched (uniform random routing by default). Goes into `moe_table[family]`. `swiglu_limit` (the SwiGLU clamp; absent = none) and `quant_type` (absent = not recorded) are not stored, but records of one shape that differ in either are refused, since they time different kernels. `family` names the implementation: `moe_torch` (portable reference, bf16), `moe_aiter_<fmt>`, `moe_vllm_<fmt>` with `<fmt>` = `fp8` (128×128 block scales) or `bf16`. |
| `attn` | `family`, `batch`, `rows`, `ctx`, `q_heads`, `kv_heads`, `head_dim`, `us`, optional `kind`, `kv_bytes`, `flops_per_head_token`, `label`, `what` | One decode-attention (or indexer) layer: `batch` requests of `ctx` cached tokens, `rows` query rows each, per-rank heads. `kv_bytes` is the bytes read per cached token (default 4 × `kv_heads` × `head_dim`, BF16 K and V), `flops_per_head_token` defaults to 4 × `head_dim`; latent (MLA) rows read one shared key, indexer rows 2 × `head_dim`. Goes into `attn_table[family]`. Families: `attn_sdpa` (torch SDPA reference, GQA and MLA), `attn_indexer_torch`, `attn_aiter_mla`, `attn_aiter_pa`, `attn_vllm_fa`, `attn_vllm_rocm`. |
| `attn_prefill` | `family`, `queries`, `cached`, `q_heads`, `kv_heads`, `head_dim`, `us`, optional `kind`, `flops_per_head_token`, `label`, `what` | One causal prefill-attention layer: one request of `queries` new tokens after `cached` cached ones, per-rank heads. Goes into `prefill_attn_table[family]` as `[queries, cached, q_heads, kv_heads, head_dim, us, flops_per_head_token]` (repeats: the median). |
| `prefill_indexer` | `family`, `q_rows`, `ctx`, `q_heads`, `head_dim`, `us`, optional `clean_logits` (default true), `max_logits_mb` (the budget timed through; records of one profile must agree), `label`, `what` | One prefill indexer scoring layer: `q_rows` queries, the last of `ctx` keys (row i sees ctx − q_rows + i), `q_heads` heads of `head_dim`, timed through the logits-budget loop the engine runs (vLLM: 512 MiB of fp32 scores per call); `clean_logits` says whether the kernel writes a score for every key. Goes into `prefill_indexer_table[family]` as `[q_rows, ctx, q_heads, head_dim, clean_logits, us]`; repeats take their median. |
| `prefill_topk` | `family`, `q_rows`, `ctx`, `k`, `us`, optional `keys_per_q`, `label`, `what` | One prefill top-k layer: the best `k` of each row's scores, `keys_per_q` valid scores per row on average (default `ctx`; the bundled points put the `q_rows` rows at the end of the context, so ctx − q_rows ÷ 2), which is what a step is matched on, through the same budget loop. Goes into `prefill_topk_table[family]` as `[q_rows, ctx, k, us, keys_per_q]`. |
| `prefill_gather` | `family`, `tokens`, `us`, optional `block_size`, `bytes_in_per_token`, `bytes_out_per_token`, `label`, `what` | One call of a kernel that gathers a request's whole cached prefix (`tokens` of it, in paged blocks of `block_size`) into a contiguous buffer, as the profiled vLLM 0.34 ROCm build's sparse-attention prefill does in every step (`dequantize_and_gather_k_cache`, `cp_gather_indexer_k_quant_cache`; the families take these function names). Goes into `prefill_gather_table[family]` as `[tokens, block_size, us]`; repeats take their median. |
| `bench_skipped` | `section` (`moe` / `attention` / `bmm`), `what`, `reason`, optional `family`, `experts`, `n`, `k` | What the collector did not time and why (implementation unavailable, probe failed, memory, time cap). MoE skips go into `moe_skipped[family]` as `{experts, n, k, reason}` with the reason verbatim, so a family missing from `moe_table` reads as "cannot run" rather than "not run"; records without the structured fields are read from `what` (`<family> E=<experts> n=<n> k=<k>`). Nothing is priced from them. |

## rccl.jsonl

One line per collective and message size: `cfg` (`tp<N>` for one group of N ranks; names with `_x` are ignored), `op` (`allreduce`, `allgather`), `ranks`, `bytes`, `us`, `busbw_gbps`. Times are interpolated log-log between sizes; below the smallest size the smallest size's time is used.

## Extra records from serving (`--extra`)

JSON lines taken from a profiled serving window (kernel durations, step times). `servedfloor export extra` writes the first two from a rocprofv3 kernel trace ([diagnose.md](diagnose.md#6-rocprofv3-kernel-traces-rocprof-and-export)):

| `type` | Fields | Used as |
|---|---|---|
| `kernel_min` | `us`, `what` | The minimum kernel duration (`kernel_min_us`): the device-side time charged per small kernel and the lowest time per kernel for MoE and attention. Use the smallest per-class mean per call inside a graph. `kernel_floor` is read as an alias. |
| `collective` | `impl`, optional `backend`, `op`, `ranks`, `bytes`, `us`, `what` | The engine's own all-reduce time per call, preferred over RCCL (log-log interpolation, clamped at the measured ends). Remove rank waits first. |
| `hbm` | `op` = `read`, `gbps`, `what` | A read rate measured elsewhere, e.g. a regression of step time on the weight bytes read in a serving trace. When it is higher than the micro-benchmark it becomes `hbm_read_gbps` (the micro-benchmark value is kept as `hbm_read_microbench_gbps`, `what` as `hbm_read_note`, and `hbm_read_at_gib` is cleared); otherwise it is only recorded in `hbm_read_by_source`. |
| `activation` | `gbps`, `what` | The rate the small kernels (norms, SiLU-and-mul, QK norm and RoPE, KV-cache writes) move their activations at (`activation_gbps`), e.g. the regression slope of their time on their bytes over a few profiled prefills. It prices the model's `[activations]` bytes; without it they stream at the read rate (`hbm_read_stream_gbps`). |

## Board figures

`--board-hbm-gbps` stores a nominal bandwidth for comparison (`decode --board`); it is never used by default.
