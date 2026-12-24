# Model TOML

A model is a TOML file plus a grouped inventory. The bundled example is [`servedfloor/models/ergo.toml`](../servedfloor/models/ergo.toml).

## Inventory

`servedfloor inventory` writes `servedfloor-inventory/v1`: tensors grouped by template (numbers in the path replaced by `#`), dtype and shape, each with a count `n` and total `bytes`; plus `weight_bytes`, `tensor_count` and the index's `total_size` when present. A group may carry a source `section` (e.g. `main` / `mtp`), mapped with `[section_alias]`; `--section NAME=FIRST[-LAST]` (repeatable) puts those decoder layers in a section of their own and everything else in `main`, e.g. `--section mtp=78`.

Sources: `--hf REPO --revision SHA` (reads only each shard's header), `--weights-dir DIR` (local `*.safetensors`), or `--raw FILE[.gz]` (a dump `{"shards": {shard: {tensor: [dtype, shape, bytes]}}}` made where the weights live).

## Top-level keys

| Key | Meaning |
|---|---|
| `name` | Display name. |
| `inventory` | Inventory path, relative to the TOML. |
| `hidden_size` | Used for the all-reduce message size (`tokens × hidden × 2` bytes). |
| `quant_scale` | Regex for quantisation scales. When a role is served in another format they are dropped and that format's scales counted. |
| `default_scenario` | Scenario applied when none is given. |

## Tables

| Table | Meaning |
|---|---|
| `[layers]` | `target` and optional `draft` layer counts, used for the all-reduce count (`allreduce_per_layer × layers`, draft counted once per pass). |
| `[roles]` | Regex → role, matched against templates; the first match wins and every group must match. |
| `[sections]` | Regex → section (`target` default, `draft` for MTP / speculative layers). |
| `[section_alias]` | Inventory section name → `target` / `draft`. |
| `[[repeat]]` | Layers a step runs more than once (a looped model): `section` (an inventory section), `runs` per step, and `once`, the roles in it that still run once. Their weights are read, and their kernels launched, on every run; `params` still counts the checkpoint. `[layers]`, `moe_layers`, `[[bmm_ops]]` and `[[kv_groups]]` then count executed layers. See `glm54`. |
| `[packed]` | Regex → elements per stored element (2 for FP4 packed in `U8`/`I8`). Applied to the last axis. |
| `[served]` | Role or `section.role` → served format: `checkpoint` (default), `bf16`, `fp8_block128` (F32 scale per 128×128), `fp8_block32_e8m0` (E8M0 per 32×32), `mxfp4` (E8M0 per 32 along K), `skip`. |
| `[scenarios.<name>.served]` | `[served]` overrides, chosen with `--scenario`. `extends = "<other>"` applies the parent first. `[scenarios.<name>.compute_format]`, `.gemm`, `.gemm_overrides`, `.fold`, `.parallel`, `.kernels`, `.activations`, `.sampling` merge keys into the spec's table; `[[scenarios.<name>.kv_groups]]` and `.bmm_ops` replace the lists. |
| `[experts.target]`, `[experts.draft]` | `num_experts`, `top_k`, `moe_layers` for tensors with role `expert` in that section. |
| `[draft]` | `passes`; `first_rows` (`"target"` = the target pass's rows, or a number); `rows` for later passes; `reread` roles read again by every draft pass (for example a shared LM head); `logits_rows = "request"` when a pass drafts one token per request (sequential MTP), so its LM head runs over one row per request instead of every row of the pass. |
| `[compute_format]` | Role or `section.role` → `bf16`, `fp8`, `a16w4` (BF16 peak), `a8w4` (FP8 peak) for the compute side of the roofline bound. |
| `[parallel]` | `tp_split` (bytes ÷ TP), `replicated`, `lookup` (row reads only, e.g. embeddings), `unread` (not touched by decode), `allreduce_per_layer`, optional `target_allreduce_per_layer` (target layers only). Every role needs a class; experts divide by EP when `ep > 1`, else are TP-sharded. |
| `[[kv_groups]]` | Per group: `layers`; either `kv_heads` + `head_dim` + `kv_bytes` (GQA, heads split by TP) or `bytes_per_token` (replicated rows such as MLA latents or index keys); `span` (fixed window or top-k), `ctx_div` (compressed context) or full context; `per = "row"` (each verified query reads) or `"request"` (reused across a request's query block); optional `section`. |

## Kernel structure (kernel-level estimate)

| Key | Meaning |
|---|---|
| `[gemm]` | Role → GEMM family in the device's `gemm_table` (a string, or a piecewise M-dependent table `{"1": "wvsplitk_bf16", "4": "bf16"}` / `[[1, "wvsplitk_bf16"], [4, "bf16"]]` picking the largest threshold ≤ M). Each 2-D weight tensor of these roles is one GEMM kernel. `servedfloor-collect` expands all families listed in a regime table. |
| `[gemm_class]` | Role → class the GEMM is reported under (default `gemm`), e.g. attention projections under `attention` to match a profiler's buckets. |
| `[fuse]` | Regex → fused kernel name: groups matching the same name run as one kernel, N summed. |
| `[fold]` | Section → regexes of 2-D weights that run inside another kernel (e.g. attention projections inside a fused attention kernel). A folded GEMM has no launch and no per-kernel floor; it is charged the speed of light of its bytes and FLOPs. Set `decode_only = true` when prefill runs the projections unfused. Usually set in a scenario. |
| `[[diagnose_rules]]` | Optional list of `{class, pattern, decode_only?}` trace classification rules bundled with the model (auto-loaded by `servedfloor diagnose --model`, overridden by user `--rules`). Keeps trace buckets aligned with `[gemm_class]`. |
| `[gemm_overrides]` | Regex (fused kernel name or tensor template) → GEMM family; overrides `[gemm]` for those kernels only. |
| `[[bmm_ops]]` | Batched GEMMs that are not weight tensors, e.g. absorbed-MLA `W_UK` / `W_UV`: `name`, `batch_heads` (÷ TP unless `split_heads = false`), `n`, `k`, `dtype` (`bf16`), `family` in `bmm_table` (`bmm_<dtype>`), `layers` (calls per pass), `class` (`gemm`), `section`, and `replaces` (regex of weights whose GEMMs they replace). |
| `split_k` (top level) | Regexes of row-parallel weights: TP splits K instead of N. |
| `[kernels_per_tensor]` | Regex → kernels per tensor (e.g. 2 for an absorbed-MLA `kv_b` used as two batched GEMMs). |
| `[kernels]` | `moe_per_layer` (1), `moe_includes` (roles inside the MoE kernel, e.g. a fused shared expert), `small_per_layer`, `small_per_draft_layer`, `small_per_step` (quant, norm, TopK, copies; `kernel_min_us` each, or `small_us` each when the spec gives their measured time per call from the same trace, at least `kernel_min_us`; each accepts a scalar or a piecewise batch-keyed lookup `{"1": 7.94, "8": 8.94, "16": 9.94}` / `[[1, 7.94], [8, 8.94]]`). Take counts from a kernel census of a real step (or derive batch-keyed tables from multi-batch decode cases with `servedfloor check --trace-census <cases>`), or leave them out. Host floor per decode step, in `other`: `graphs_per_step` × `graph_launch_us` + `host_bubble_ms` (not added to a step that carries a prefill chunk, which runs eagerly). |
| `[activations]` | `bytes_per_token_layer` (and `draft_bytes_per_token_layer`): activation traffic of the small kernels per token and layer on every rank; `sharded_bytes_per_token_layer` (and `draft_sharded_bytes_per_token_layer`): the part split over the TP ranks (divided by `tp`). Charged per layer as the larger of the small kernels' launch time and these bytes at the device's `activation_gbps` (else its stream read rate); matters at large batch and in prefill. |
| `[sampling]` | Sampling outside the decode graph: `vocab_size`, `kernels`, `dtype_bytes`, `per_draft_pass`; or a measured `us_each`. Charged to `other`. |
| `[calibrated_on]` | Where the declared `[kernels]` counts come from: `engine`, `version`, `device` (a device profile `name`) and free-text `trace`. `check` and `validate` print a note for a case whose `stack` or device differs. A scenario that re-declares counts may carry its own `[scenarios.<name>.calibrated_on]`, which replaces the model's whole. |
| `moe_family` in `[kernels]` | Family in the device's `moe_table` for the routed-expert layer (e.g. `moe_aiter_fp8`); ignored without a table. Rows are keyed by experts, top-k, n and k. |
| `kernels` in `[[kv_groups]]` | Attention kernels per layer for that group (e.g. 2 for MLA main + reduce; accepts a scalar or a piecewise batch-keyed lookup such as `{"1": 2, "16": 1}`). |

Measured attention: a kv group may set `attn_family`, a family in the device's `attn_table` / `prefill_attn_table`, or a list of them tried in order (the bundled Qwen3 specs name `["attn_vllm_fa", "attn_vllm_rocm"]`: the kernel vLLM runs differs by device). Its shape is `kv_heads` + `head_dim`, or for latent and indexer groups `attn_head_dim`, `attn_kind` (`mla` or `indexer`) and `attn_v_dim` (value width). `servedfloor-collect --model` uses the same keys to choose what to time; a group without them is not benchmarked.

Attention FLOPs: `[[kv_groups]]` may set `q_heads`, `flops_per_head_token` (default 4 × `head_dim`), `q_heads_split` (default true; false for indexers replicated on every rank) and `attn_format`.

Indexer scores: an index group (a sparse-attention indexer that scores every visible key and keeps the top k) may set `logits_bytes`, the bytes of one materialised score (4 in vLLM, fp32). Its traffic then also counts the score matrix, written by the scoring kernel and read back by the top-k kernel: 2 × queries × visible keys × `logits_bytes` per layer (queries are the chunk's tokens in prefill and the verified rows in decode; visible keys are the causal mean). That is vLLM's path, which materialises a score for every visible key; a kernel that scores pooled or candidate keys, or fuses scoring with selection, moves less, so declare these fields only for a stack that materialises them. The kernel estimate books the top-k read after the scoring kernel, not overlapped with it. `logits_budget_mb` (MiB; vLLM's `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`, default 512) splits a prefill chunk on the query axis when queries × keys read exceed the budget, and each sub-chunk but the last reads the keys visible to its last query again. Decode steps are not split.

Long-context prefill (all off unless named):

- `prefill_q_split` (index group with `q_heads_split = false`): in prefill, each TP rank scores ceil(chunk ÷ TP) of the chunk's queries with all of the group's heads instead of every query, and still reads every visible key. vLLM builds that split a replicated indexer's queries across ranks do this; stock vLLM 0.34 does not. `prefill --prefill-q-split` / `--no-prefill-q-split` overrides the field for every such group. FLOPs, score bytes and the logits-budget split follow the rank's queries. The busiest rank is taken to see the chunk's mean number of keys.
- `[prefill_replay]` (top level): vLLM's SWA bounded replay (DeepSeek-V4: layers whose output only the last sliding window of a chunk needs), used by `prefill --replay`. Target layers from `start_layer` on run only the last `rows` rows of a prefill chunk (and the step's decode rows); the draft passes run every row. A step trims only when its chunk is longer than `rows` and it carries at least `min_tokens` tokens, or more than `graph_max_tokens` (an eager step). Each kv group's `replay_layers` (default 0) says how many of its `layers` are among the trimmed layers. The step is priced twice, over every row and over the last `rows` rows positioned at the end of the chunk, and each layer takes the run it belongs to: bytes, FLOPs, all-reduces and kernel classes by the trimmed share of target layers, each attention group by its `replay_layers`.
- `prefill_family` (index group): the family of the device's measured `prefill_indexer_table` that prices the group's scoring in prefill under `prefill --indexer-tables`, matched on heads per rank, head size (`prefill_head_dim`, else `attn_head_dim`), the logits budget the points were timed with (`logits_budget_mb` against the device's `prefill_logits_budget_mb`) and `clean_logits` (default `true`: the kernel writes scores for every key, not only the causal ones). `prefill_topk_family` and `topk` (keys each query keeps) do the same for the top-k kernel from `prefill_topk_table`, matched on the mean valid scores per row. A lookup interpolates log-linearly between measured points and returns nothing outside them, except that a step with more queries than the most measured, which the group's `logits_budget_mb` runs as a loop of calls just as it ran that point, is priced in proportion to queries. Where no table covers the scoring the group keeps its formula; where none covers top-k, top-k is the score read at the device's read rate. The group's other kernels are charged the minimum kernel time and decode rows merged into the step stay analytical. The run reports the time priced each way (`indexer_ms_by_source`). A lookup also starts from fewer measured queries when the points at the step's own count stop short of its keys (the bundled 4,096- and 8,192-query points stop at 131K keys).
- `prefill_gather` (any kv group): a list of `{family, layers, ctx_div, block_size}` for kernels that gather the request's whole cached prefix again in every prefill step, one call per layer. Under `prefill --indexer-tables` each entry charges `layers` (default the group's) calls over ceil((cached + chunk) ÷ `ctx_div`) tokens (default 1) from the device's `prefill_gather_table` (`block_size` picks points of that cache block size; without it, all of the family's points). Between points the lookup interpolates log-log; past the most tokens measured it scales in proportion to tokens and reports the time as `scaled`; below the fewest it charges nothing. These calls do not depend on the rows a step runs, so `--replay` leaves them as they are. The run reports their time (`gather_ms_by_source`).

## Checking a new model

1. `params()` within a few percent of the model card (scales are excluded from parameter counts).
2. `weight_bytes` equal to the index `total_size`.
3. One configuration compared with an independent hand count of bytes per rank.

## Bundled models

| Name | Checkpoint | Notes |
|---|---|---|
| `ergo` | [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) | MXFP4 experts, no kernel counts. |
| `glm53` | [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) (FP8 block-128) | TP8, MTP5. 78 layers (3 dense, 75 MoE with 256 routed top-8 + 1 shared), MLA with a sparse indexer. Kernel counts calibrated from vLLM serving traces on MI308X. Scenarios `rocm_stock` (FP8 KV cache on the stock ROCm path: separate graph replay per MTP pass, FP8 MLA attention and indexer priced from the device's tables), `rocm_tuned` (`rocm_stock` with `fused_qkv_a` on B-preshuffle block-scale GEMMs and fewer small kernels), `rocm_sharded_indexer` (`rocm_tuned` with TP-sharded indexer `q_heads_split = true`), `rocm_fused_mtp` (2-graph fused MTP + sharded indexer), and `rocm_fused_mtp_topk` (`rocm_fused_mtp` + single-pass LDS Top-K and reduced per-layer small kernels). |
| `glm54` | [zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) (MXFP8, served as FP8 block-128) | TP8, MTP5. A looped GLM-5.3: 78 stored layers, of which 28 run twice, so 106 a step. Shapes and most counts are `glm53`'s; the small-kernel count is from one trace of vLLM's GLM-5.4 branch on MI308X. **Not validated**: no bundled case runs it, and the vision tower is not priced. |
| `qwen3-4b` | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | BF16 dense, TP1, no speculative decoding. 36 layers, GQA 32/8, tied embeddings (the embedding matrix is mapped to the `lm_head` role). Kernel counts from one torch-profiler decode step of vLLM 0.16 on an A30 (145 GEMMs, 72 attention, 295 small kernels). |
| `qwen3-1.7b` | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | BF16 dense, TP1. 28 layers, GQA 16/8, tied embeddings (the checkpoint's `lm_head.weight` is unread: vLLM uses the embedding matrix). Added for a [pre-registered prediction](../examples/prereg/qwen3-a30/): nothing was measured on it, and its kernel counts are `qwen3-4b`'s per layer. |
| `dsv41` | [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | TP4/EP4, DSpark5. 40 layers, 384 routed experts top-6 (MXFP4 in the checkpoint, served as online block-128 FP8) + 1 shared. Scenarios `fp8_attention` (default: target attention weights FP8 as in the checkpoint, FP8 attention kernels priced from block-scale preshuffle), `fp8_attention_mono` (`fp8_attention` on the fused (mono) attention path: the five target attention projections folded into the two attention kernels and one all-reduce per target layer) and `bf16_attention` (attention served as BF16). Kernel counts calibrated from one vLLM serving trace on MI308X (FP8-attention path; the `bf16_attention` scenario reuses them). |

Each inventory's `source` records the Hugging Face repository, revision and shard count; `glm53`, `dsv41`, `qwen3-4b` and `qwen3-1.7b` also record the sha256 of `model.safetensors.index.json` and `config.json`. The first three index hashes match the files the repositories served at that revision on 2026-12-08, `qwen3-1.7b`'s on 2026-12-09.
