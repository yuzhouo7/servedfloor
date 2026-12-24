# Measuring your own GPU: `servedfloor-collect`

`servedfloor-collect` measures one node and writes measurement records plus a device profile. It needs PyTorch for the GPU (ROCm or CUDA); AITER families are timed when `aiter` imports, vLLM's all-reduce with `--vllm-ar`. Only the collector imports PyTorch. Nothing is sent anywhere.

```bash
pip install git+https://github.com/yuzhouo7/servedfloor      # into the environment that has your GPU PyTorch
servedfloor-collect --out node1 --name mynode                  # about 20–40 min on 8 GPUs
servedfloor-collect --out node1 --name mynode --model ergo --tp 8 --vllm-ar   # plus the shapes Ergo serves, engine AR, and its MoE / attention layers
servedfloor decode --model ergo --device node1/mynode.json --tp 8 --ep 8 --batch 1 8
```

`pip install "servedfloor[collect] @ git+https://github.com/yuzhouo7/servedfloor"` also declares PyTorch, but pip installs its default build when none is present, which is not a ROCm build. Install your GPU PyTorch first.

Run it on an idle node, inside the container or virtualenv you serve from, so the kernel libraries match your engine.

## What it measures

| Part | Method | Output |
|---|---|---|
| Stream read / write | faster of `sum` / `amax` over 1–16 GiB, and an M=8 BF16 GEMM over one large weight (`gemv_m8_bf16`); `fill_` for writes | `hbm` |
| GEMM | per family and (M, N, K), weights rotated over ≥ 1 GiB so every call is cold; event-timed, median of 3 runs of ~30 ms (`--gemm-repeats N` records `us_repeats` and `us_spread_pct`). Default M grid covers 1–16,384 including MTP5 multiples of 6 (`6, 12, 18, 24, 30, 36, 42`; `--m` adds extra M values); generic shapes plus `--model` / `--shape` | `gemm` (`gemm_error` when a family cannot run a shape) |
| GEMM families | `bf16` (`torch.matmul`), `fp8_pertensor_hipblaslt` (`torch._scaled_mm`); with AITER `fp8_pertensor_aiter`, `blockscale_ck`, `blockscale_bpreshuffle`; with vLLM ROCm `wvsplitk_bf16` (graph-replayed skinny-M dispatch with `kernels` and `fallback` tagging) | |
| Minimum kernel duration | 256 one-element adds in one graph, replay time each | `kernel_min` |
| All-reduce | one process per GPU, all TP groups active at once; eager and graph replay of 32 chained calls; max over ranks, median of 200 samples. Sizes 4 KiB–128 MiB (the bundled profiles stop at 64 MiB, measured before the range grew) plus decode messages (1–96 rows × `--hidden` × 2 B) and, with `--ar-prefill-tokens T…`, prefill-chunk messages (T × `--hidden` × 2 B: an engine can switch paths between sizes, e.g. AITER's custom all-reduce up to its size limit, then RCCL). `--vllm-ar` (experimental) adds vLLM's custom / AITER all-reduce | `collectives-all.jsonl` (all, incl. errors), `rccl.jsonl` (eager), `extra.jsonl` (best per size: vLLM graph, else RCCL/NCCL graph, else eager) |
| Grouped MoE (`--moe`, `--model`, `--moe-shape E,TOPK,N,K[,fp8[,SHARED]]`) | one routed-expert layer per implementation, shape and T = 1–192 tokens incl. MTP5 multiples of 6 (`--moe-tokens`), with cold-MALL weight-slot rotation (`--moe-cold-mall-mib`, default 384 MiB), uniform or Zipf/power-law routing (`--moe-routing`, `--moe-zipf-alpha`), and optional EP `local_expert_mask` (`--moe-ep-mask` / `--no-moe-ep-mask`), distinct experts recorded; `SHARED` = 1 when one of the E experts is a shared expert fused into the kernel; bf16 or fp8 128×128 weights. `moe_torch` (reference, runs anywhere), `moe_aiter_fp8` / `moe_aiter_bf16`, `moe_vllm_<fmt>`. `--model` adds the whole-expert and TP-sharded shapes | `moe` |
| Decode attention (`--attention`, `--model`, `--attn-shape QH,KVH,D[,gqa\|mla\|indexer[,V]]`) | one layer per implementation and shape over batch 1–16 × context 1k–128k × 1 or 6 rows per request, BF16 cache (skipped above a quarter of free memory). `attn_sdpa` (reference), `attn_indexer_torch`, `attn_aiter_mla`, `attn_aiter_mla_fp8`, `attn_indexer_fp8`, `attn_aiter_pa`, `attn_vllm_fa` (CUDA, vLLM 0.16+ paged `flash_attn_varlen_func` or legacy `flash_attn_with_kvcache`), `attn_vllm_rocm` (ROCm, vLLM's `ROCM_ATTN` backend call `chunked_prefill_paged_decode`). `--model` uses kv groups with `attn_*` keys ([model-spec.md](model-spec.md)) at per-rank heads | `attn` |
| Causal prefill attention (with the attention section, GQA shapes; `--attn-prefill-tokens`, `--attn-prefill-cached`, `--skip attn-prefill`) | one layer, one request of 512–16,384 new tokens after 0 or 8,192 cached ones, eager. `attn_sdpa` (reference, causal mask), `attn_vllm_fa` (CUDA), `attn_vllm_rocm` (ROCm: the Triton `context_attention_fwd` kernel `ROCM_ATTN` runs for prefill) | `attn_prefill` |
| Sparse prefill attention (with the attention section, MLA shapes whose kv group has a `span`; same options as above) | one layer, one request: every new token attends to its own keys, at most `span`, spread over what it can see. `attn_aiter_mla_fp8` (AITER on ROCm), eager | `attn_prefill_sparse` |
| Batched GEMM (`--bmm`, `--model` with `[[bmm_ops]]`, `--bmm-shape`) | heads × M × K @ K × N over `--bmm-m`, weights rotated as for GEMM | `bmm` |

The MoE, attention and BMM benchmarks are in [`servedfloor/kernelbench.py`](../servedfloor/kernelbench.py): it calls the PyTorch references everywhere and the AITER and vLLM kernels where they import, matching the call signature of the installed version. An implementation that cannot run (no AITER, changed signature, memory) gets a `bench_skipped` record with the reason; the run continues. Check those after a run. Prefill is priced from the MoE table only inside its measured range, so to cover it pass `--moe-tokens` up to past your chunk size (an 8,192-token chunk shares its step with decode rows, so measure beyond 8,192); the default stops at 192. `--bench-time-cap S` (900) bounds each section, `--bench-impl NAME ...` picks implementations, `--skip moe attention` turns sections off.

`--graph-replay` times MoE, attention and BMM kernels as a graph replay, as an engine runs them at decode; eager calls include Python overhead (an eager AITER MLA decode call took about 5× its in-graph time). `--fmoe-config` and `--gemm-config` point AITER at your serving image's tuned CSVs (sha256 recorded); without them AITER may pick untuned kernels several times slower. `--moe-quant-type` sets the AITER FP8 MoE quantisation (`per_1x128`). `--moe-swiglu-limit X` clamps the SwiGLU inputs at X, as DeepSeek-V4 does (10); AITER then takes its tuned configs from `AITER_CONFIG_FMOE_SWIGLU_LIMIT` (`--fmoe-swiglu-config`) instead of `AITER_CONFIG_FMOE`, and only the AITER families run, since the torch reference and vLLM's `fused_experts` do not clamp.

`--quick` cuts grids and samples for a first look. `--device cpu --quick` is a smoke test of every code path; its numbers mean nothing.

## Files

`records.jsonl`, `rccl.jsonl` and `extra.jsonl` are [measurement records](measurement-records.md); `<name>.json` is built from them by `servedfloor device` and records their sha256. Keep them together: `servedfloor device --records … --rccl … --extra extra.jsonl` rebuilds the profile byte for byte, and `servedfloor selfcheck --device <name>.json` shows how well its GEMM table interpolates.

## Limits

- GEMMs are timed cold, per call. In a warm serving graph they can be faster (in-graph GLM GEMMs ran at about 0.7× the micro-benchmark time). `servedfloor check` against a serving trace shows the difference.
- Without `--moe` / `--attention` / `--bmm` (or `--model`) those kernels are priced from bytes, FLOPs and the minimum kernel duration. MoE and attention timings use fixed routing and context; `moe_torch` and `attn_sdpa` are references, not engine kernels.
- `--vllm-ar` uses vLLM internals; on failure the error is recorded and RCCL/NCCL numbers are used. Each record names the `backend` vLLM took (`aiter_custom`, `custom`, `quick_reduce`, `pynccl`); a `pynccl` fallback is not preferred over RCCL.
