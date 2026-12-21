# Bundled data

Device profiles are in `servedfloor/devices/`, model specs and inventories in `servedfloor/models/`. `--device` and `--model` take a bundled name or a path. Every bundled profile is rebuilt from its measurement records in the tests.

## Devices

### `mi308x`: one AMD Instinct MI308X 8-GPU node

gfx942, 80 CU, max 1.42 GHz; torch 2.13.0+rocm10.0.0, AITER 0.1.30.dev. Measured with `servedfloor-collect`; records in [`examples/records-mi308x/`](../examples/records-mi308x/).

- **Read bandwidth 4,924 GB/s** (92.5% of the 5,325 GB/s board figure): a marginal read rate from a serving engine, the slope of decode step time on the busiest rank's expert bytes over 208 steps (r = 0.988). The 16 GiB stream micro-benchmark reads 3,124 GB/s (kept as `hbm_read_microbench_gbps` / `hbm_read_stream_gbps`, paired with `hbm_read_mfma_gbps = 4,924.3` for op-aware streaming vs MFMA/MoE pricing); a BF16 GEMV at M=8 reads 2,567–2,593 GB/s.
- **GEMMs**: 1,433 table points over six families (`records.jsonl`, `graph-replay.jsonl`, plus `wvsplitk.jsonl` with 112 graph-replayed `wvsplitk_bf16` M = 1..8 points and 200 Qwen3-4B/1.7B `bf16` shapes), M = 1 to 16,384. Best large-M BF16 202.7 and FP8 383.3 TFLOP/s.
- **Decode tables at the GLM-5.3 TP8 shapes**, graph-replayed (`graph-replay.jsonl`, `mla-longctx.jsonl`): 11 FP8 grouped-MoE points (fused shared expert, E=257, top-9), 20 persistent FP8 MLA-attention points (`rows=1`, `B = 1, 2, 4, 8`, `ctx = 2K..128K`; CDNA 3 ASM kernels restrict `qo_len <= 4`, and per-row sparse MLA flattens `(B, 6)` to `(6B, 1)`), 18 indexer points (`rows=1` and `rows=6`), 14 BF16 BMM points (absorbed MLA) and 31 B-preshuffle block-scale GEMM points; more MoE points in `extra.jsonl`.
- **Prefill-size MoE at the GLM-5.3 TP8 shape** (`moe-largem.jsonl`): 9 FP8 points at T = 512 to 16,384 (0.51 to 7.04 ms per layer) from two runs a day apart, whose five common points agree within 0.9%; eager, with AITER's default configs. Only T ≥ 512 is kept: the serving FMoE table of the deployment they describe has 80-CU `per_1x128` rows up to T = 256, so above that the serving engine runs the same default configs.
- **MoE & monokernel decode at the DeepSeek-V4.1-Flash EP4 shapes** (`moe-dsv-ep4.jsonl`, `extra.jsonl`), graph-replayed, T = 1 to 8,192: 14 FP8 points for the target experts (E=96 per rank, top-6, n=2304, k=5120; 0.11 to 20.4 ms per layer) with the SwiGLU clamp the model serves with (10) and the tuned kernel table a serving image loads for it, 14 for the DSpark draft experts (E=32, top-3, no clamp, their own tuned table; 0.05 to 9.1 ms), plus 3 trace-measured `attn_dsv41_mono_fp8` decode rows (`B = 1, 3, 4` × `rows = 6`, SWA-128 fused monokernel with folded FP8 projections, overall LOO median 1.6%: 1.3% in-range / 3.6% extrapolated).
- **Prefill indexer scoring, top-k and prefix gathers** (`prefill-indexer.jsonl`), used only by `prefill --indexer-tables`; torch 2.13.0, AITER 0.1.30, vLLM 0.34, timed by standalone scripts, not `servedfloor-collect`, which does not time prefill kernels yet. Each kernel was timed alone on one GPU with random inputs.
  - 58 points of AITER's FlyDSL FP8 scoring kernel (`flydsl_fp8_mqa_logits`, 32 heads × 128): 128 to 2,048 queries × 8K to 983K keys with and without `clean_logits`, and 4,096 / 8,192 queries × 8K to 131K keys, each timed through vLLM's 512 MiB logits budget (0.10 to 89.6 ms per layer).
  - 60 points of vLLM's `top_k_per_row_prefill` at k = 512 and 2,048, 128 to 8,192 query rows at the end of 8K to 983K keys, through the same budget loop (0.02 to 54.2 ms), on normal-noise scores. On scores the scoring kernel produced from random inputs, the same call takes 4% (k = 512) and 12% (k = 2,048) longer at 1,024 × 131K: the table is a little fast.
  - 20 points of the two kernels that gather a request's whole cached prefix in each prefill step: DeepSeek-V4.1-Flash's `dequantize_and_gather_k_cache` (584 B compressed K records into BF16, cache blocks of 64 and 128, 1K to 262K tokens, 28 µs to 0.83 ms) and `cp_gather_indexer_k_quant_cache` (132 B FP8 indexer K, blocks of 64, 1K to 983K tokens, 38 µs to 3.96 ms).
- **Minimum kernel duration** 2.323 µs (device side, in a graph).
- **All-reduce per call**: vLLM's AITER custom all-reduce in a graph (TP8 74 KB ≈ 9.4 µs; TP4 61–492 KB ≈ 6.8–11.4 µs), and eager RCCL by size.

Archived reference records, not used by the profile:

| File | What | Why not used |
|---|---|---|
| `moe-dsv-ep4-untuned-reference.jsonl` | DeepSeek-V4.1-Flash EP4 MoE (E=96 target and E=32 draft experts, n=2304, k=5120) | Eager, default kernels, no SwiGLU clamp; replaced by `moe-dsv-ep4.jsonl`. Up to about 20% slower than the tuned kernels timed eagerly |
| `moe-dsv-ep4-eager-reference.jsonl` | The target points of `moe-dsv-ep4.jsonl`, timed eagerly in the same session | Eager calls cost 3.2× / 2.7× / 1.4× at T = 1 / 2 / 4 and under 10% more from T = 8; decode runs in a graph |
| `attn-eager-reference.jsonl` | Eager MLA, SDPA and indexer attention | Eager call overhead (~127 µs vs ~24 µs in a graph) and no 6-row points: overstates GLM-5.3 attention ~6× |
| `moe-stock-reference.jsonl` | A second graph-replay pass of the GLM-5.3 MoE shape on stock AITER kernels | Within a few percent of the table used; kept for comparison |
| `prefill-topk-reference.jsonl` | Top-k at k = 2,048 taken as scoring with top-k minus scoring alone (3 points), and two top-k points on scores from the scoring kernel | Replaced by direct timings; the second pair is the check on noise scores quoted above |
| `moe-per128x128-reference.jsonl` | Eager GLM-5.3 MoE, per-128×128 quantisation, no fused shared expert | Not monotonic in tokens (398 µs at T=1, 160 µs at T=6); a test fixture for cliff detection |

### `a30`: one NVIDIA A30 24 GB

sm80, in a shared VM; records in [`examples/records-a30/`](../examples/records-a30/). Stream read 875 GB/s (board 933), best BF16 GEMM 119 TFLOP/s (datasheet 165), minimum kernel duration 1.18 µs, 401 BF16 GEMM points from M = 1 to 16,384 (`records.jsonl` generic and Ergo-at-TP8 shapes plus `qwen3-attn.jsonl` with all 10 Qwen3-4B/1.7B TP1 shapes, 3 repeats each), and 50 graph-replayed `attn_vllm_fa` decode-attention points (`B = 1..16`, `ctx = 1K..16K`). No FP8 (sm80), no collectives (one GPU).

**What measuring buys over datasheet constants.** Tools without measured data for a GPU often fall back to datasheet constants; NVIDIA AIConfigurator does for GPUs it has no silicon data for. As an illustration, not a test of any tool, we applied one such rule, latency = max(2mnk ÷ 165 TFLOP/s, 2(mn + mk + nk) ÷ (0.8 × 933 GB/s)) + 3 µs, to the 221 BF16 GEMM points of `a30`. It is a median 10% too fast at M ≤ 64 and 34% too fast above (26–47% by M; individual points up to 62%).

### `example-synthetic`

A made-up device for docs and tests ([`examples/records-synthetic/`](../examples/records-synthetic/)).

## Models

Each inventory's byte total equals the checkpoint index `total_size`; the `glm53`, `dsv41`, `qwen3-4b` and `qwen3-1.7b` inventories also record the index and config sha256 ([model-spec.md](model-spec.md#bundled-models)).

| Name | Checkpoint | Size | Notes |
|---|---|---|---|
| `glm53` | [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3), FP8 block-128 | 753.3B params, 40.9B active | TP8, MTP5. Scenarios `rocm_stock`, `rocm_tuned`, `rocm_sharded_indexer`, `rocm_fused_mtp`, `rocm_fused_mtp_topk`. Kernel counts from vLLM traces on MI308X |
| `dsv41` | [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | 763.2B params, 17.1B active per decode token; 197.8B (Engram table, vision) never read | TP4/EP4, DSpark5. Scenarios `fp8_attention` (default), `fp8_attention_mono`, `bf16_attention`. Kernel counts from one FP8-attention trace on MI308X |
| `qwen3-4b` | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), BF16 | 4.0B params | TP1, no speculative decoding. Kernel counts from one vLLM 0.16 profile on an A30 |
| `qwen3-1.7b` | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), BF16 | 2.0B params, 1.7B active (the tied `lm_head.weight` copy is unread) | TP1, no speculative decoding. Nothing measured on it; kernel counts are `qwen3-4b`'s per layer |
| `ergo` | [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) at `5700ec7d`, MXFP4 experts | 1.1T params | No kernel counts |

Format: [model-spec.md](model-spec.md).
