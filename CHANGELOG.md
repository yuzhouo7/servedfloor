# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/) (0.y.z: the model TOML, device-profile and validation-case formats may still change in a minor release).

## [0.10.1] - 2026-12-21

Patch release fixing `rocprof` collective wait stripping on all-stalled single-rank traces and replacing stack-specific kernel pattern tokens with generic public names.

### Fixed

- **`rocprof` all-stalled stratum wait stripping**: `_stratum_wait_reference` now detects single-rank staggered-window traces where every call of a collective stratum is stalled (`max >= 20× min` and `max >= 2× median`, plus single-call outliers when the same kernel has a sub-ms bucket on that rank), stripping peer wait spikes against the rank's sub-ms collective baseline while preserving tight legitimate multi-ms prefill/RDMA collectives (`100× 1.8 ms`, `100× 12 ms`).
- **Public kernel family & rule naming**: renamed the bundled fused FP8 MLA decode table from stack-specific naming to `attn_fused_mla_fp8` and restricted built-in `diagnose` / `dsv41.toml` `[[diagnose_rules]]` regexes to generic upstream vLLM/AITER/CK/hipBLASLt kernels (stack-specific custom kernels belong in `--rules FILE`).

## [0.10.0] - 2026-12-21

Full MI308X toolchain audit release covering multi-rank trace de-skewing, target/draft collective accounting, profiler-amplification & diff-attribution safety gates, multi-stream overlap analysis, op-aware MFMA vs. streaming HBM bandwidth separation, DSV4.1 monokernel/engram model fixes, GLM-5.3 `rocm_sharded_indexer`/`rocm_fused_mtp`/`rocm_fused_mtp_topk` serving profiles, and hardened `steps`/`window`/`rocprof`/`kernel`/`throughput`/`collect` workflows.

### Added

- **Multi-stream overlap & critical-path analysis (`diagnose`)**: reports `multi_stream_overlap_ms`, `deskewed_critical_path_ms` (wall-clock stream interval union), per-stream busy/overlap shares, and `high_overlap_classes` warnings when concurrent auxiliary streams overlap ≥25% with the main stream.
- **Profiler amplification & memops/prefill controls (`diagnose`, `diff`, `arrival`)**:
  - `diagnose --unprofiled-ms` flags `profiler_amplified` (`>1.5×`) and withholds distorted wire AR; `diff` withholds untrusted A/B waterfalls (`withheld=true`) on `profiler_dominated`, `profiler_amplified`, `skew_dominated`, or component-sum mismatch `>1%`.
  - `diagnose --include-memops` (`gpu_memcpy`/`gpu_memset`) and `--phase prefill` modes.
  - `diagnose` / `decode` fractional `--rows` (≥1.0) and `diagnose --tokens T` for adaptive speculative verification.
  - `arrival` per-step `--unprofiled-ms` normalization (`steps_in_span`) and explicit `skew_split` (`host_submit_skew` vs. `device_arrival_skew` + `host_skew_absorbed`).
- **Op-aware HBM read rates (`hbm_read_mfma_gbps` vs. `hbm_read_stream_gbps`)**: `mi308x` splits trace-fitted MFMA/MoE read rate (`4924.3 GB/s`) from streaming micro-benchmark rate (`3124.3 GB/s`); non-MFMA streaming ops (activations, sampling, analytical KV/top-k, pure-memory `kernel_tag`) use `hbm_read_stream_gbps` while preserving whole-step `roofline_ms` backward compatibility (`t_mem_op_aware_ms` exposed alongside).
- **DSV4.1 MI308X fused FP8 MLA table & model rules**: added 3 trace-measured fused FP8 MLA decode rows (`B=1/3/4 × rows=6`, overall LOO selfcheck median `1.6%`: `1.3%` in-range / `3.6%` extrapolated) to `examples/records-mi308x/extra.jsonl` and `devices/mi308x.json`, `[scenarios.fp8_attention_mono.fold] decode_only = true` (prefill `gemm_measured_share` `0.21 -> 0.74`), and model-bundled `[[diagnose_rules]]` aligned 1:1 with `[gemm_class]` (auto-loaded by `diagnose --model`, overridden by user `--rules`).
- **GLM-5.3 serving profiles (`models/glm53.toml`)**: added `rocm_sharded_indexer` (`q_heads_split = true` on `indexer-scan` & `mtp-indexer-scan`, cutting 256K C8 attention `32.14 -> 5.91 ms`), `rocm_fused_mtp` (2-graph fused MTP + TP-sharded indexer), and `rocm_fused_mtp_topk` (fused MTP + single-pass LDS Top-K, 2 indexer kernels/layer).
- **`servedfloor-collect` / `kernelbench` MoE realism**: added MTP5 multiples-of-6 (`6, 12, 18, 24, 30, 36, 42`) to `DEFAULT_M`, `MOE_TOKENS`, `BMM_M`; cold-MALL weight-slot rotation (`--moe-cold-mall-mib`, default `384 MiB`), Zipf/power-law routing (`--moe-routing`, `--moe-zipf-alpha`), and EP `local_expert_mask` (`--moe-ep-mask/--no-moe-ep-mask`, `ep` & `global_experts` metadata).
- **`throughput --replay` & `--indexer-tables`**, **`steplog` decode bucketing (`--ctx`) / multi-prompt detection / `--replay` divergence warnings**, **`window judge` `PREFILL_CONTAMINATION` (`--allow-mixed`) & `QUEUEING_DETECTED` (`--max-waiting`)**, and **`kernel --help` JSONL schema docs + fail-fast schema validation**.

### Fixed

- **Rotating slow-rank collective & fused-sync de-skewing (`diagnose`)**: replaced per-step rank-sum `min` with epoch-aligned (`baseTimeNanoseconds`) per-call monotonic overlap (`min(end) - max(start)`) and 1-call boundary alignment across ranks; strictly separated target vs. draft collectives so `wire_comm_ms == target comm`, `draft_wire_comm_ms` is reported separately, and `sum(cls_meas) == deskewed_kernel_ms`.
- **Untruncated kernel hints (`diagnose._hint_for_kernel`)**: matches full kernel names beyond 50 chars for `b_?preshuffle`, BF16 `wvSplitK`/`_fused_wu[kv]_`/`Cijk_` (even under `other`), and single-underscore `topk_?per_?row`.
- **Stratified collective wait stripping (`rocprof`)**: replaced fixed `WAIT_FLOOR_MS = 1.0` cutoff with `(kernel, payload_bucket)` stratification, bimodal scale-free wait detection, and cross-rank concurrent overlap protection so legitimate >1 ms collectives are preserved.
- **`dsv41.toml` `engram_proj` sharding**: moved `engram_proj` (`ColumnParallelLinear [25600, 6144]`) from `replicated` to `tp_split` (fixes 4× per-rank weight read overcount at TP4).
- **Throughput backtest & validation improvement**: bundled MI308X 40-cell throughput backtest median `|error|` improved `2.9% -> 2.8%` (`p90 9.7% -> 9.4%`, `max 14.2% -> 14.1%`, signed median `+2.7% -> +2.6%`); `dsv41-hot50k-b8-fp8attn` `meas/model` improved `1.88× -> 1.27×`; `glm53-cold8k-prefill` `1.66× -> 1.64×` and `glm53-cold128k-prefill` `1.99× -> 1.97×`; post-hoc `qwen3-4b-mi308x` replay median `|error|` `16.1% -> 14.2%`; removed hardcoded `0.68-0.93x` disclaimer from uncalibrated `throughput` output in favour of explicit `calibrated_profile`.

## [0.9.0] - 2026-12-19

Real GPU measurements on both bundled devices (NVIDIA A30 and AMD MI308X), multi-rank collective arrival analysis, and trace-diagnosis fixes from serving runs. Estimates move intentionally on Qwen3 (both devices) and slightly on GLM-5.3 decode (per-row sparse MLA flattening); the frozen 2026-12-09 pre-registration files (`examples/prereg/*/predictions.json`, `score.json`, raw logs) remain untouched and are re-verified as historical records, with post-hoc 0.9.0 replay reported alongside.

### Added

- **New A30 GPU measurements (`examples/records-a30/qwen3-attn.jsonl`)**: 180 BF16 GEMM points covering all 5 Qwen3-4B and 5 Qwen3-1.7B TP1 shapes (3 repeats each) plus 50 graph-replayed `attn_vllm_fa` decode-attention points (`B = 1..16`, `ctx = 1K..16K`). Raises A30 Qwen3 `gemm_measured_share` from `0%` to `100%` and replaces analytical decode attention with measured FlashAttention.
- **New MI308X GPU measurements (`examples/records-mi308x/wvsplitk.jsonl`, `mla-longctx.jsonl`)**: 112 graph-replayed `wvsplitk_bf16` skinny-M GEMM points (`M = 1, 2, 3, 4, 5, 6, 8`, 3 repeats each, with `fallback` tagging when `torch.profiler` captures device events: 18/112 tagged) plus 200 Qwen3-4B/1.7B `bf16` GEMM points, and 11 additional persistent FP8 MLA decode points (`B = 2` and `ctx = 64K / 128K`, `rows = 1`; CDNA 3 AITER ASM kernels restrict `qo_len <= 4`, matching vLLM's flattened `qseqlen=1` sparse MLA dispatch).
- **`servedfloor arrival`**: new stdlib-only subcommand (`servedfloor/arrival.py`) that aligns multi-rank Kineto traces (prefill or decode, CUDA or ROCm, captured graphs or eager) to separate collective arrival wait (`max(start) - min(start)`) from true all-rank wire overlap (`min(end) - max(start)`), checks barrier-exit coherence (`--max-end-spread-us`), separates host `GraphLaunch` submission skew from in-graph pre-AR / inter-AR GPU compute skew, identifies the dominant late rank, and checks profiler amplification (`--unprofiled-ms`).
- **`servedfloor diagnose --rules` / `diff --rules`**: optional TOML `[[rule]]` kernel classification overrides (same format as `servedfloor rocprof --rules`) so custom/fused kernels classify accurately without editing source regexes.
- **`servedfloor-collect` upgrades**:
  - `wvsplitk_bf16` GEMM family (`vllm._custom_ops.wvSplitK` / `LLMM1`) with `--m` range extension, `--gemm-repeats N` median/spread reporting (`us_repeats`, `us_spread_pct`), and automatic `fallback` detection when the dispatcher falls back to hipBLASLt.
  - `attn_vllm_fa` updated for vLLM 0.16+ (`flash_attn_varlen_func` with paged KV cache fallback when legacy `flash_attn_with_kvcache` is absent).
- Cross-device GEMM family fallback (`GEMM_FAMILY_FALLBACK = {"wvsplitk_bf16": "bf16"}` in `core._resolve_gemm_family`) so one model TOML declaring `wvsplitk_bf16` for skinny M on ROCm automatically falls back to `bf16` on CUDA devices such as `a30`.

### Changed

- **`qwen3-4b.toml` and `qwen3-1.7b.toml`**: enabled `attn_family = "attn_vllm_fa"`, piecewise M-keyed `[gemm]` dispatch (`wvsplitk_bf16` for `M = 1..8` on layer projections and `M = 1` on `lm_head`, `bf16` above), and piecewise batch-keyed counts from the bundled A30 B1/B8/B16 profiler census (`small_per_layer = {1: 7.94, 8: 8.94, 16: 9.94}`, `kv_groups[].kernels = {1: 2, 16: 1}`).
  - Bundled A30 Qwen3-4B: `gemm_measured_share` `0% -> 100%`; B1 decode `13.36 -> 12.43 ms` (`0.94× -> 1.01×` vs `12.55 ms` measured: GEMM `12.60 -> 11.23` vs `10.76 ms`, attention `0.41 -> 0.86` vs `0.98 ms`); B4 `14.39 -> 13.83 ms` (`0.92× -> 0.96×`); B8 `16.10 -> 15.83 ms` (`0.91× -> 0.93×`); B16 `19.57 -> 21.24 ms` (`0.95× -> 0.88×`, reflecting cold-KV `attn_vllm_fa` vs L2-cached shared prefix in the B16 case).
  - Post-hoc replay of the frozen 2026-12-09 `qwen3-a30` 9 cells: median `|error|` **`5.6% -> 1.3%`** (`A-decode-b16` `+22.4% -> +1.2%`; all 7 decode cells within `−0.8%` to `+6.8%`).
  - Post-hoc replay of the frozen 2026-12-09 `qwen3-4b-mi308x` 6 cells: `decode-b1` `5.28 -> 3.47 ms` (`−24.3% -> +15.2%`, eliminating the fast miss and reproducing the B1→B4 step jump as `+52.3%` vs `+54.5%` measured, previously `+2.8%`); `prefill-2048` `160.8 -> 96.7 ms` (now a valid floor below `137.4 ms` measured rather than overstating from borrowed hipBLASLt cliffs) and `prefill-8192` `888.3 -> 664.6 ms` (`+17.3% -> +56.7%` vs `1,041.7 ms`, still a valid floor); 6-cell median `|error|` `16.5% -> 16.1%`.
- **Per-row sparse MLA lookup (`core.kernel_estimate`)**: for `kv_groups` with `per = "row"` (where each query row attends to its own top-k KV span), `attn_us` now flattens `(batch, rows)` to `(batch * rows, 1)`, matching vLLM's `qseqlen=1` sparse MLA kernel (`mla_a8w8_qh16_qseqlen1_gqaratio16_ps`).
  - GLM-5.3 B1 census `26.24 -> 26.27 ms` (`attn` hits `measured` directly instead of `nearest-shape`); B4 `30.65 -> 30.97 ms` (`1.26× -> 1.25×`); B8 `47.12 -> 48.35 ms` (`1.08× -> 1.06×`, per-layer MLA `27.6 -> 43.2 µs` vs `43.5 µs` measured in serving traces).
  - Bundled 40-cell throughput backtest: 40/40 inside ±15% band, median `|error|` `2.7% -> 2.9%`, max `14.1% -> 14.2%`, positive errors `32/40 -> 33/40`; LOSO (38 cells) median `|error|` unchanged at `2.9%` (`max 13.6% -> 13.7%`); independent 20-cell replay median `|error|` `4.7% -> 4.8%`, max `17.4%` unchanged.
- `examples/reproduce.py`: continues verifying all frozen historical pre-reg `predictions.json`/`score.json` and frozen `roofline_ms` invariants (tol `0.01 ms`), and now prints the post-hoc current-release replay comparison instead of failing on intentional `kernel_est_ms` updates.

### Fixed

- **`hbm` `op="copy"` regression from 0.8.0**: `_validate_hbm_record` accepts `"copy"` alongside `"read"` and `"write"` (ignoring non-read/write ops in `build_device`, while still rejecting unknown ops).
- **`diagnose` `draft_pass_mismatch` false withholding on fused MTP draft graphs**: when an engine fuses multiple autoregressive draft passes into fewer captured HIP/CUDA graphs (e.g. 2 graphs covering 5 modeled passes) and measured draft kernel calls align with the modeled draft calls, `diagnose` recognizes fused multi-pass capture (`model_reference.draft_graphs_fused = true`) instead of withholding `draft` and `step` useful TFLOP/s; isolated truncated boundary steps (≤10%) also no longer withhold median compute rates.
- **`diagnose` severe cross-rank skew warning**: sets `step_summary.skew_dominated` and prints an explicit warning pointing to `servedfloor arrival` when cross-rank skew exceeds half the de-skewed step or rank kernel sums diverge by >2×.
- Added `flashinfer` and `pa_fwd` to `diagnose._ATTN_RE`; wrapped HuggingFace safetensors URL/header parsing errors cleanly into `ServedfloorError`; hardened `rocprof.load_rules`, `rocprof.summarize_file` (`ValueError`), and `export`/`window` finite checks (`core._is_finite`).

## [0.8.0] - 2026-12-18

Evidence and engineering release; no new GPU measurements. The bundled decode step estimates are unchanged; prefill estimates move where engine all-reduce exceeds 64 MiB (linear extrapolation instead of a flat clamp), and the evidence cards and validation/throughput/LOSO tables in the README, `docs/validation.md`, `docs/throughput.md` and `docs/negative-results.md` are now generated from the code and checked in CI.

### Added

- `servedfloor/constants.py`: single source of truth for calibration bands, bundled backtest summary/quantiles, uncalibrated ratio range, and prior independent-set bias references (verified against live outputs by `scripts/gen_docs.py --check` and tests).
- `scripts/gen_docs.py` and `Makefile` (`docs`, `check-docs`, `repro`, `test`, `lint`): regenerate the three-tier evidence cards, validation/throughput/LOSO/negative-transfer tables, exact CLI snippets, and `docs/img/validation.svg` from live code and JSON; CI fails on drift.
- Three-tier evidence cards in `README.md` and `docs/validation.md` separating in-sample bundled (with LOSO), prospective public pre-registrations (15 cells; A30 and MI308X separate), and node-transfer throughput (20 cells), demoting claim tallies (`21/22`, `16/19`; 15/41 roofline) to a footnote.
- Unified throughput error/band helpers (`band_error_bounds`, `error_in_band`, `error_from_rates`, `log_error_from_rates`, `error_quantiles`), empirical asymmetric P10/P50/P90/max quantiles, interval/bias provenance metadata, optional `--bias` (prior-fitted bias-adjusted output beside raw), repeated `--decode-ratio` / `--prefill-ratio` spread tracking and propagation into tok/s and TPOT, `--yield-range` propagation into TPOT, `--yield-grid` (`by_yield`), calibration cost line, and 3-tier side-by-side summary.
- Leave-one-session-out cross-validation (`servedfloor validate --loso` / `throughput.loso_throughput`), with `session` tags on the 9 bundled throughput arms (7 sessions) and `glm53-cold8k-prefill.json` (`glm53-8k1k`).
- Dev vs. sealed evaluation protocol (`docs/sealed-eval.md`, `docs/sealed-ledger.json`, `scripts/eval_sealed.py`, `.github/workflows/sealed-eval.yml`) for external sealed labels: a protocol scaffold (the once-per-release ledger rule is an honour system, the workflow is a tag-only dry-run, and no sealed evaluation has been run yet).
- Pre-registration freeze/verify helper and template (`scripts/prereg_freeze.py`, `docs/prereg-template.md`) enforcing a single primary endpoint and post-freeze SHA256 integrity.
- First-class error budget in `check` / `validate`: `gemm_measured_share`, `nearest_share`, `analytical_share`, `gemm_shares`, per-class `error_ms`, `cancellation_factor`, `gemm%` column in `validate`, and automatic CLI warnings (`gemm_measured_share == 0`, cancellation > 2×, missing measured MoE/attention tables, target routing without draft routing).
- Regime-aware piecewise spec support for `small_per_layer`, `small_per_draft_layer`, `small_per_step`, `kv_groups[].kernels` (batch-keyed), and `[gemm]` / `[gemm_overrides]` families (M-keyed, expanded by `servedfloor-collect`), `servedfloor check --trace-census` to derive batch-keyed tables from multi-batch decode cases, plus `REGIME_SHIFT` step-growth divergence checks across decode batches (`check_step_growth`).
- `decode --stream` (strict micro-benchmark read rate), `roofline_by_bandwidth` (stream / fitted / board) in `check`, `draft_touch` / `draft_rank_touch` routing arguments (`--draft-expert-touch`, `--draft-rank-touch`), and `SERVEDFLOOR_CASES` env var for `validate`.
- `docs/negative-results.md` (reproducible stock-on-tuned `node2` negative transfer: −31.6% to −12.2%, median −19.5%; tuned case-study step checks; and explicit status for unbundled historical negative runs), `REPRODUCING.md`, and capability comparison table in `docs/related-work.md`.
- `examples/reproduce.py` (offline verification of 20 independent cells, 15 pre-registered timing cells from raw logs, bundled `validate`, LOSO, and SVG coverage), mathematical invariant tests (`tests/test_invariants.py`), and deterministic CLI fuzz tests (`tests/test_fuzz_cli.py`).

### Fixed

- Single-batch `attn_table` lookup no longer labels a different batch size as `measured` when `batch * ctx` happens to fall inside the table's single-batch range (now tagged `extrapolated`).
- `dsv41` `bf16_attention` scenario compute format override and `draft.attn_split` / `draft.attn_repl` (`bf16`): `dsv41` `bf16_attention` B8 `t_compute_ms` `1.562 -> 1.927 ms` (+23%); `fp8_attention` B8 `t_compute_ms` `1.56 -> 1.58 ms`.
- Analytical MoE (and unfused `moe_table` hits) now include fused shared-expert FLOPs.
- Engine all-reduce above the largest measured size (64 MiB on MI308X) extrapolates linearly with the last-segment slope and is tagged `extrapolated` instead of clamping flat (and stays on the extrapolated curve past 4× when RCCL has no larger measured points): GLM-5.3 cold 8K prefill `865.5 -> 897.4 ms` (`1.72× -> 1.66×`), cold 128K `17,892.0 -> 18,401.4 ms` (`2.05× -> 1.99×`), 8K chunk comm `66.3 -> 97.8 ms`; DeepSeek-V4.1-Flash 8K prefill `585.3 -> 605.3 ms`; bundled throughput backtest median `|error|` `2.6% -> 2.7%`, max `13.2% -> 14.1%`, positive errors `29/40 -> 32/40`.
- `validate` default path falls back to `./examples/validation` (for non-editable `pip install .`) and honors `$SERVEDFLOOR_CASES`; `MANIFEST.in` includes `examples` scripts/logs/READMEs, `scripts/*.py`, `REPRODUCING.md`, and `Makefile`.
- CLI input validation rejects `expert_touch > num_experts`, `rank_touch > local_experts`, `touch_pairs > layers * num_experts`, routing on non-MoE models, `prefill` runs of more than 100,000 chunks, negative/NaN/Inf numeric flags, and malformed JSON/output paths with one-line `servedfloor:` errors.
- `docs/validation.md` A30 B1 kernel sum corrected from `12.52 ms` to `12.54 ms` (exact `12.5384 ms`); `examples/prereg/README.md` includes commit `9458f96`; `make_validation_svg.py` includes `glm53-cold8k-prefill` (16/16 rows) and supports explicit `EXCLUDED`.

## [0.7.0] - 2026-12-17

Long-context prefill. Three switches, all off by default: without them every bound and estimate of 0.6.0 is unchanged (the prefill and validate snapshot holds; `decode --json` gains `kernel_est.attn_ops`, `kernel_est.moe_ops` and `kv_groups[].compute_family`, `check --json` the first two). The measured figures quoted below come from profiled runs of vLLM 0.34 on MI308X that are not bundled; they are what the switches were checked against, not inputs to them.

### Added

- `prefill --prefill-q-split`, and `prefill_q_split` on an index group. A sparse-attention indexer whose weights are replicated on every rank (`q_heads_split = false`) normally scores every query of a chunk on every rank. Some vLLM builds split those queries across the TP ranks instead (not stock vLLM 0.34). With the switch, each rank scores ceil(chunk ÷ TP) queries and still reads every visible key. 0.6.0 charged every rank every query, so its bound for a GLM-5.3 TP8 971,000-token prompt (262.4 s) sat above a measured 233.5 s on a build with the split. With the switch the bound is 68.4 s and the kernel estimate drops from 331.7 to 130.3 s.
- `prefill --replay`, with a model's `[prefill_replay]` table and per-group `replay_layers` ([model-spec.md](docs/model-spec.md)). This is vLLM's SWA bounded replay for DeepSeek-V4: layers whose output is needed only for the last sliding window of a chunk run only its last `rows` rows. `dsv41` declares it from the checkpoint's config: layers 20–39 and 128 rows; of the eight index layers, the five full-context ones are in that range. For DeepSeek-V4.1-Flash TP4/EP4, a cold 980,662-token prompt in 8K chunks, the bound goes from 96.3 to 32.2 s and the kernel estimate from 139.0 to 56.5 s.
- `prefill --indexer-tables`: the sparse-attention path of a long prefill step priced from measured kernel tables.
  - New device tables `prefill_indexer_table`, `prefill_topk_table` and `prefill_gather_table`, built from the new record types `prefill_indexer`, `prefill_topk` and `prefill_gather` ([measurement-records.md](docs/measurement-records.md)). The scoring budget the points were timed with is kept as `prefill_logits_budget_mb`.
  - New index-group fields `prefill_family`, `prefill_topk_family`, `topk`, `clean_logits` and `prefill_head_dim`, and `prefill_gather` on any kv group: kernels that gather the request's whole cached prefix again in every prefill step, one call per layer, over all of it or a `ctx_div` share ([model-spec.md](docs/model-spec.md)).
  - Scoring and top-k are priced only inside their measured points (8K to 983,040 keys, 128 or more queries), with one exception: a step with more queries than the points that cover its keys is scaled by query count from the most queries that do, when the logits budget runs both as loops of the same calls. A gather past its largest point scales with tokens and is reported as `scaled`. A group whose step falls outside the scoring table keeps its formula, and the run reports that time as `off-table` (`indexer_ms_by_source`); so is a group that reads more than 983,040 keys.
  - The bundled `mi308x` gains 58 scoring, 60 top-k (k = 512 and 2,048, up to 983K keys) and 20 gather points (`examples/records-mi308x/prefill-indexer.jsonl`, [bundled-data.md](docs/bundled-data.md)); `glm53` and `dsv41` name them. `dsv41` gathers its compressed K on 38 layers (20 over the whole prefix, 18 over half) (the trace counts 38 such calls per step, plus 40 small ones that do not grow) and its indexer K on its 8 index layers, the three half-context ones over half. These counts come from one profiled vLLM 0.34 ROCm build. `glm53` declares one whole-prefix indexer-K gather per index layer, target and draft: a GLM-5.3 trace shows one call per index layer and prefill step, but no GLM-5.3 trace gives its length.
  - Checked against a profiled DeepSeek-V4.1-Flash run (TP4/EP4, 8K chunks): the first 8K step of a request with 946,176 tokens cached took this much longer than an 8K step at position 0, measured / estimated: scoring 561 / 544 ms, top-k 84 / 73 ms, compressed-K gather 88 / 87 ms, indexer-K gather 29 / 25 ms. The layer counts of the gathers come from that run's trace; their times come from the tables.
  - Held-out check, two arms of another cold 980,662-token run that set nothing here (`servedfloor steps` on their iteration logs): slope over position 0.770 against a measured 0.818 ms per 1K positions (6% low), and 0.276 against 0.333 with indexer queries split across ranks (17% low); 0.585 and 0.141 without the top-k and gather points. In the split arm the 5 full-context layers score 128 replayed rows ÷ 4 ranks = 32 queries, fewer than any measured point, so they keep their formula (reported as `off-table`); priced from the table without the split, that arm's slope would be 0.305. The intercept is 331 against 544 ms per step: most of what the model leaves out of a prefill step does not grow with position.
  - Kernel estimates with the switch: DeepSeek-V4.1-Flash 980,662 tokens with replay from 56.5 to 84.5 s (measured 112.8 s of steps); GLM-5.3 971,000 tokens with the split from 130.3 to 174.2 s (160.7 s without the top-k and gather points) (measured 233.5 s; that run has no trace or step log, so the remaining 25% is not attributed).
- `kernel_estimate` returns its attention and MoE kernels (`attn_ops`, `moe_ops`).
- Useful TFLOP/s per rank ([diagnose.md](docs/diagnose.md#useful-tflops-per-rank)). With a model and a device, `diagnose` prints the model's useful FLOPs per class and per step divided by the de-skewed time, beside two references: the device profile's best measured GEMM rate per format, and a dense theoretical rate (`board_peak_tflops` in a device or measurement `info`, else for an 80-CU MI308X 80 × 1.42 GHz × 4,096 FP8 / 2,048 BF16 operations per CU per cycle: 465.3 / 232.7 TFLOP/s). A class mixing formats is compared with the FLOP-weighted harmonic mean of its formats. A rate above the measured reference is kept and flagged; one above the theoretical rate, a draft that cannot be separated from the target, or a profiler-dominated step is withheld with a reason. The JSON report gains `classes[].compute`, `step_summary.compute` and `gemm_peak_tflops`, `board_peak_tflops` and `board_peak_source` in `model_reference`. For GLM-5.3 decode the two BF16 absorbed-MLA products count as BF16 work in place of the FP8 `kv_b_proj` (same total); bounds and class floors are unchanged.
- `servedfloor kernel` gives the same references per record: `useful_tflops`, `measured_peak_tflops`, `pct_of_measured_peak`, `board_peak_tflops`, `pct_of_board_peak`, `board_peak_source`, `above_measured_reference`, `withheld_reason`, `compute_family`, `flops_per_rank` and `flops_by_format`, unrounded. A record with an invalid duration or negative work prints an error line instead of stopping the run.
- `servedfloor steps LOG`: per-step times from vLLM's iteration log (`--enable-logging-iteration-details`), with no profiler. It reports pure decode, prefill and mixed steps, a line of step time over position, and the median step by tenth of the positions. With `--model` and the `prefill` switches, every prefill step is also estimated, and the estimate's sum, line and medians by tenth are printed beside the measured ones ([diagnose.md](docs/diagnose.md#6b-step-times-without-a-profiler-steps)). Two arms of a cold 980,662-token DeepSeek-V4.1-Flash run, one with indexer queries split across ranks and one without, measure slopes of 0.818 and 0.333 ms per 1K positions; the estimates are above.
- `moe_skipped` in a device profile: MoE `bench_skipped` records, by family, as `{experts, n, k, reason}` with the reason verbatim. A family missing from `moe_table` can now be told apart as "cannot run" (for example, an expert width the kernel's quantisation group does not divide) rather than "not run". `servedfloor-collect` writes `family`, `experts`, `n` and `k` on every MoE skip; older records are read from their `what` line. Nothing is priced from it, and the bundled profiles have no MoE skips.

### Fixed

- `diagnose`, `diff` and `rocprof` recognise AITER pre-shuffled FP8 GEMMs, split-K GEMMs and the MoE sorting kernel (`MoeSortingMultiPhaseKernel`). Both trace rankings exclude collective waits when stalls dominate the step. `diagnose` flags durations below the model floor and withholds inconsistent efficiency and bandwidth estimates ([guide](docs/diagnose.md)). In the JSON report, `implied_moe_touch_ratio` is now always null, and `gap_waterfall` and the step ratios can be null.

### Changed

- `servedfloor kernel` no longer assumes BF16 for a record without `dtype`. Such a record with FLOPs gets `tflops` but no `compute_pct` or roofline, and the tag `unknown`; before, it was compared with the BF16 peak. Give `dtype` to keep the old comparison. A record above the theoretical rate is tagged `unknown` the same way.
- [case-study-long-prefill.md](docs/case-study-long-prefill.md): a cold 980,662-token DeepSeek-V4.1-Flash prefill on MI308X, how the estimate moved with each switch, and what it still misses.
- [related-work.md](docs/related-work.md) adds AISim (AIConfigurator's successor), InferaSim and TraceLens, and no longer says that none of the tools listed ships measured AMD Instinct data: InferaSim calibrates on AMD hardware from serving runs.

Considered and left out:

- Pricing GLM-5.3 decode bounds with the absorbed-MLA precision. The two BF16 products replace the FP8 `kv_b_proj`, so the compute time of a GLM-5.3 decode step at the BF16 peak is about 1.4% higher (TP8, batch 128 × 6 rows: bound 36.8 → 37.4 ms). The useful-TFLOP/s references use it; the bounds would move in a release that says it moves nothing by default.
- A class floor from all of a class's FLOPs. `diagnose` floors each class by its bytes or its largest single matmul role, as before. Summing the roles and adding attention and draft FLOPs raises floors by up to 2.7× (GLM-5.3 TP8, batch 32 × 3 rows, GEMM 0.73 → 1.79 ms) and turns reports that were valid into `below_model_floor`; that needs its own check against measured traces first.
- Indexer tables on by default. With every table on, the prefill cases come closer (GLM-5.3 cold 128K measured ÷ estimate 2.05 → 1.54, cold 8K 1.72 → 1.66), but the throughput backtest gets worse (median error 2.6% → 4.6%, 37/40 cells inside the ±15% band instead of 40/40): its cells are priced at a measured/estimate ratio taken at 8K and were fitted with the tables off. The independent GLM-5.3 cells move from 4.6% to 4.5%. Turning them on needs the band refitted, in its own release.
- What the tables still miss on a long prompt ([case study](docs/case-study-long-prefill.md#what-is-still-missed)). In the five replayed DeepSeek-V4.1-Flash index layers, top-k over 128 rows and the whole prefix takes 3.1 ms per call in the trace against 0.81 ms in the table, for a reason not found. On scores the scoring kernel produced from random inputs, top-k takes 4–12% longer than on noise. Each indexer-K gather call is 13–15% slower in the trace than in the table. About 210 ms per 8K step does not depend on position (intercept 331 against 544 ms) and is not attributed: the kernels outside the index path and the host time between steps have not been compared one by one. GLM-5.3 1M has no profiled run to split its gap.

## [0.6.0] - 2026-12-16

Estimates move in this release; compare numbers with 0.5.x only after reading "Changed". Net of everything below: DeepSeek-V4.1-Flash decode measured ÷ estimate 1.57–2.38 → 1.33–1.88, GLM-5.3 cold 8K prefill 1.61 → 1.72 and cold 128K 1.97 → 2.05, throughput backtest median 3.3% → 2.6% and maximum 14.9% → 13.2%, 40/40 cells inside ±15%.

### Added

- Index groups may declare `logits_bytes` and `logits_budget_mb` ([model-spec.md](docs/model-spec.md)). A sparse-attention indexer writes one score per query and visible key, and its top-k kernel reads them back; with `logits_bytes` both passes count in the group's traffic, and the kernel estimate books the top-k read after the scoring kernel instead of inside its max. `logits_budget_mb` follows vLLM's `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` split of a prefill chunk on the query axis, each sub-chunk but the last reading the keys visible to its last query again. This is the traffic of vLLM's path, where the scores are materialised for every visible key: a kernel that scores pooled or candidate keys, or fuses scoring with selection, moves less, and the roofline bound with these fields is a bound for the materialised path.
- `servedfloor-collect --moe-swiglu-limit X` times AITER's fused MoE with the SwiGLU clamp DeepSeek-V4 serves with (10), and `--fmoe-swiglu-config` points AITER at the tuned CSV it reads in that mode (`AITER_CONFIG_FMOE_SWIGLU_LIMIT`, sha256 recorded). Without the clamp AITER takes another code path and another config table, so a DeepSeek-V4 MoE timed without it is not the kernel a serving engine runs. Records carry `swiglu_limit`; only the AITER families run in this mode.
- The bundled `mi308x` prices DeepSeek-V4.1-Flash experts from a measured table: 28 graph-replayed FP8 points at T = 1 to 8,192 (`examples/records-mi308x/moe-dsv-ep4.jsonl`), 14 for the target experts of one EP4 rank with the SwiGLU clamp and the tuned kernel table a serving image loads, 14 for the DSpark draft experts. They were priced by the formula before. Kernel estimates of the four decode cases rise by 18–26% (measured ÷ estimate 1.57–2.38 → 1.33–1.88), an 8K chunk 513 → 585 ms, cold 128K 9.38 → 10.54 s. The `moe` class row of the 8K cases now reads 0.62–0.92: their measured bucket holds the GEMM kernels only and the table times the whole call ([validation.md](docs/validation.md#reading-the-class-table)), so those rows neither confirm nor refute the table. The eager timing of the same target points is archived as a reference.
- `servedfloor prefill` prints what the last chunk's MoE layers were priced from, the measured table or the formula, and `--json` carries it per chunk (`moe_ms_by_source`).
- `tests/test_prefill_snapshot.py`: every bundled model's `prefill` output and both `validate` sets, held to a snapshot that a change regenerates in the commit that moves it.

### Changed

- The bundled GLM-5.3 and DeepSeek-V4.1-Flash index groups declare fp32 scores (`logits_bytes = 4`) and vLLM's default 512 MiB budget. Every roofline bound is unchanged except decode ones that move by under 0.3%. Kernel estimates: GLM-5.3 cold 128K prefill 18.61 → 18.77 s (measured ÷ estimate 1.97 → 1.95), cold 8K +0.1%, a cold 971K prompt 329.7 → 338.1 s; decode under 0.1%. Throughput backtest: median error 3.3% → 3.0%, maximum 14.9% → 14.3% (the hot 50K / 100K cells, priced at a ratio measured on cold 8K, come down slightly); the ±15% band is not refitted. `validate` on the independent GLM-5.3 cases is unchanged (median 5.1%, maximum 17.4%); their registered predictions are not rescored.
- Prefill prices a MoE layer from the device's `moe_table` when the step is inside its measured range (`measured`: same shape, expert count and top-k, pairs inside the measured points, distinct experts within 25%); outside it the formula still applies, and nothing is extrapolated. Before, prefill used no table. The bundled `mi308x` gains 9 GLM-5.3 TP8 FP8 MoE points at T = 512 to 16,384 (`examples/records-mi308x/moe-largem.jsonl`), past 8,192 so that an 8K chunk is measured with or without decode rows in the same step. These points are eager and the T ≤ 192 ones graph-replayed; on the DeepSeek-V4.1-Flash target shape, timed both ways, the two differ by 2% or less from T = 512. A GLM-5.3 8K chunk's MoE is 271 ms measured instead of 325 ms by the formula. Kernel estimates: GLM-5.3 cold 8K 920 → 866 ms (measured ÷ estimate 1.61 → 1.72), cold 128K 18.77 → 17.89 s (1.95 → 2.05), a cold 971K prompt 338.1 → 331.7 s; GLM-5.3 decode unchanged up to batch × rows = 192, above which it was extrapolated. The prefill gap widens because the formula overstated MoE and so covered part of what prefill does not model (the indexer's top-k and the attention at the large-M GEMM peak, [method.md](docs/method.md)); it is not a better fit. Throughput backtest (with the DeepSeek-V4.1-Flash table above): median 3.0% → 2.6%, maximum 14.3% → 13.2%, errors mostly high (29 of 40); the ±15% band is not refitted. `validate` on the independent GLM-5.3 cases: median 5.1% → 4.6%, maximum 17.4% unchanged; their registered predictions are not rescored.
- In a prefill step with decode rows, each draft pass is priced from its own expert bytes, as in decode; the passes shared their average before. GLM-5.3 throughput cells move by under 0.1%.
- [measurement-records.md](docs/measurement-records.md) names `swiglu_limit` and `quant_type` on `moe` records: records of one shape that differ in either are refused when a profile is built. [collect.md](docs/collect.md) says which `--moe-tokens` a prefill estimate needs (the default stops at 192).
- [bundled-data.md](docs/bundled-data.md) said that the archived untuned DeepSeek-V4.1-Flash MoE records are 2–3× slower than the tuned kernels. Those records are eager; against the tuned kernels timed eagerly they are up to about 20% slower, and the rest was eager call overhead.
- The validation figure has a dark-mode rendering (`docs/img/validation-dark.png`), chosen by the README and validation.md through `<picture>`; both PNGs are rendered from the SVG by `docs/img/render_png.js`.
- Kernel classes: top-k kernels named `topk_per_row_*` or `radix_topk_*_prefill` (prefill forms of the decode top-k kernels in the GLM-5.3 case study) are `attention`, as their decode forms already were; they fell to `other`. `top_k_per_row_prefill` / `topKPerRowPrefill` were already `attention`. MoE gating top-k stays `moe`, and KV-cache writes stay with the small kernels in `other`, as `check` books them. No bundled case or snapshot moves.

## [0.5.1] - 2026-12-14

### Added

- [`examples/independent/glm53-mi308x-8k1k/`](examples/independent/glm53-mi308x-8k1k/): 20 throughput cells (GLM-5.3 TP8 on MI308X, 8K in / 1K out, cold and hot, C1–C8, MTP and no speculation) predicted with 0.5.0 from 8 calibration cases measured on another node, and registered before the run in a private repository, with an MTP yield assumed from earlier runs of this workload. They are published after the fact, not pushed before the run as `examples/prereg/` is. All 20 land inside the calibrated band; the median error is 5.2% and the maximum 17.4% (no-spec cold C6, inside by 0.2%). Every prediction is above its measurement. `predict.py` rebuilds every registered number from the calibration cases, and `score.py` reproduces the scores.

### Changed

- README: the throughput line no longer says that no cell has been predicted before it was measured.
- `validate` / `throughput` summary line: the interval is "the envelope of the bundled MI308X backtest"; it said "an envelope set from these cells", which is wrong for any other set of cases.

## [0.5.0] - 2026-12-10

### Added

- `servedfloor window sample` / `window judge`: sample an engine's `/metrics` and judge a profiled window by engine steps per second against equal-length unprofiled windows before and after the profiler's start and stop calls. The verdict (`servedfloor-window/v1`) names what failed (`SLOWDOWN`, `NEIGHBOURS_DIFFER`, `NO_STEP_RATE`, `LOAD_NOT_STEADY`) and, whenever both neighbours have a step rate, carries their unprofiled step time. A neighbour whose samples do not cover it has no step rate; an engine without a running-requests metric is judged with `--min-running 0`; exit 1 when the window's wall and step time are not usable. Rule and reasons in [diagnose.md](docs/diagnose.md#5-what-the-profiled-window-cost-window-judge).
- `servedfloor rocprof`: kernel time and calls by class from rocprofv3 kernel-trace JSON, one file per process (`servedfloor-rocprof/v1`). Collective calls that are a rank waiting for another are counted as one median call and reported separately. `--rules FILE` classifies the kernels of your stack before the built-in classes.
- `servedfloor export extra` / `export case`: `kernel_min` and `collective` records for `device --extra`, and a validation case for `check`, from a `rocprof` summary and a `window judge` verdict. The case's step time is the neighbours', never the profiled window's; a verdict with no unprofiled reference is refused, `--engine` / `--engine-version` record the stack for `check`'s calibration note, and a window under 20 steps or a trace longer or shorter than the judged window is warned about. Both were hand-assembled before.
- [diagnose.md](docs/diagnose.md#7-what-was-observed-about-the-profilers): what rocprofv3 and the torch profiler did to a graph-mode engine on MI308X.
- [examples/prereg/README.md](examples/prereg/README.md): the protocol revisions made between the first prediction commit and the push, with times. The last two came 25–26 minutes before the first measurement; both make a pass harder, and one of them decides D2-B1 (scored as a fast miss, INCONCLUSIVE under the first protocol).
- Sanitized copies of the five profiled windows behind the two pre-registrations, attached to this release as `servedfloor-prereg-traces-sanitized.tar` with the sanitizer and replay commands. The scorer pinned in each protocol reproduces both committed `score.json` files byte for byte from them, so the rows that depend on a trace can now be replayed by anyone.

Considered and left out: a second, TOML-defined default rule set for `rocprof` (it would disagree with the classes `diagnose` and `check` already use; a rule file adds to them instead); a capture command that starts the engine and the profiler (engine-specific, and nothing here needs it); splitting decode from prefill and target from draft passes in a rocprofv3 trace (`diagnose` does that for Kineto traces; the summary sums the whole trace, so draft-pass kernels land in their own classes, not `draft`).

### Fixed

- The DSV4.1 validation cases' routing note gave an internal run label where a route count would go; it now says only that the routes were recorded at TP8.

## [0.4.0] - 2026-12-10

No estimate moves: the throughput backtest (median 3.3%, max 14.9%) and every validation ratio are unchanged. What changes is what `check` and `validate` say about them.

### Added

- `COUNT_DRIFT` flag in `check` / `validate`: measured calls per step more than 10% from the model's. The output now explains each flag it uses. On the bundled cases it marks GLM-5.3 B1 attention (265 calls against 219: the census books 46 index-metadata kernels a step, 0.25 ms, as attention and the model has no kernel for them) and draft (239 against 216), A30 B8 / B16 small kernels (331 / 367 against 295) and A30 B16 attention (36 against 72), and every case-study case: on vLLM 0.34 the stock stack already launches two MoE kernels a layer at B1 and four at B8 where the 0.33 counts declare one (150 / 300 calls against 75) and 645 small kernels at B1 against 849, and the tuned stack moves GEMM counts as well. These rows were in the tables before, without a mark; the case study's conclusions rest on measured ÷ estimate per class moving between two runs and stand.
- `[calibrated_on]` in the model TOML (`engine`, `version`, `device`, `trace`) and `stack` in a validation case (`engine`, `version`, `build`): `check` and `validate` note a case run on another engine version or device than the model's kernel counts came from. A scenario that re-declares counts can carry its own. Bundled: `glm53` vLLM 0.33 on `mi308x` (`rocm_tuned`: an earlier tuned build, version not recorded), `dsv41` vLLM 0.34 on `mi308x`, `qwen3-4b` vLLM 0.16 on `a30`. In `examples/validation/` only `glm53-cold8k-prefill` (vLLM 0.34) gets a note; in `examples/case-study/` the two stock cases do (vLLM 0.34 against 0.33), and the two tuned cases get one saying `rocm_tuned` records no engine version.
- [validation.md](docs/validation.md): which inputs each group of rows is not independent of.
- [`examples/prereg/`](examples/prereg/): predictions, pass lines and protocol pushed before the measurement. `qwen3-a30` (a new model, Qwen3-1.7B, and Qwen3-4B at 8K / 15K context on the A30) and `qwen3-4b-mi308x` (Qwen3-4B on one MI308X, nothing measured on that stack). Results are added in later commits, misses included.
- [`examples/prereg/qwen3-a30/results/`](examples/prereg/qwen3-a30/results/): measured 21 s after the predictions were pushed and scored at the pinned commit. 21 of 22 claim cells pass. One misses: Qwen3-1.7B decode at B16 is 1.224× the estimate against a 1.20 line. Its attention ran one kernel a layer where the counts declare two, and it launched 287 small kernels against 231. The bundled Qwen3-4B B16 case already showed both drifts, and the prediction kept the B1 counts. Prefill passed at 1.27× / 1.35× only because its line was wide. Why pre-register at all: 3266c0b, a day after 0.3.0, corrected a README figure (33% → 24% / 21%) that no test had caught. A number checked only by its author after the fact can drift that way, and a number pushed before the measurement cannot.
- [`examples/prereg/qwen3-4b-mi308x/results/`](examples/prereg/qwen3-4b-mi308x/results/): Qwen3-4B on one MI308X, measured after the predictions were pushed and scored at the pinned commit. By the registered scorer 16 of 19 claim cells pass, two of the B1 passes being artefacts of a scorer defect. Three miss: decode B1 runs 0.76× the estimate (line 0.90–2.40), prefill at 2,048 tokens 0.85× (line 0.90–2.00), and the GEMM count at B1. The engine runs vLLM's ROCm skinny GEMM (`wvSplitK`) at B1, where the bundled tables price hipBLASLt; at B16 it runs hipBLASLt and the GEMM estimate holds to 3%. The pinned `diagnose` does not recognise `wvSplitK` and books all 145 GEMMs as small kernels, so the GEMM-count miss is the scorer's. Read with that kernel as a GEMM, the count holds and the small-kernel claim misses instead (1.44× against ≥ 1.50×). The registered verdicts stand, and the results page shows both readings. Call counts are the same at B1 and B16. What the decode estimate misses is per-call cost: attention is 3.7× its analytical estimate at B1 and 1.84× at B16.
- Model spec `qwen3-1.7b` (Qwen/Qwen3-1.7B), for the A30 pre-registration: written from the config, kernel counts carried over from `qwen3-4b`.

### Changed

- `check` / `validate` JSON: a class row's `flag` is now space-separated tags (`"BELOW_ESTIMATE COUNT_DRIFT"`); `BELOW_ESTIMATE` no longer carries its explanation inline. Results carry `notes`.
- README: the throughput backtest line names what limits it (one device family, 38 of 40 cells one model, ratios from the same stack, the band set from these cells), the decode-calibrated (19%) and uncalibrated (9–75% high) errors, ratios carried to a differently tuned stack in runs not bundled here (21–29% low), and that no cell was predicted before it was measured. The case-study link said the tuned estimate was 33% high; it is 24% (B1) / 21% (B8) since 0.3.0.

### Fixed

- `diagnose` books vLLM's ROCm skinny GEMMs (`wvSplitK*`, `LLGemm1`) as `gemm`; they were `other`. Found while scoring the MI308X pre-registration, where they are every GEMM at B1. The registered verdicts there were scored before this fix and are not re-scored. On the bundled GLM-5.3 case study they run only inside the draft graph, so its class tables, `diff` output and every `validate` ratio are unchanged.
- `diagnose` / `diff` counted an eager kernel twice when it ran less than 2 ms before the next step's first graph: the windows that attach out-of-graph kernels to a step overlapped by up to 2 ms. On an unprofiled-speed CUDA trace (Qwen3-4B on the A30, B1; the trace is not bundled) that put the LM head into two steps: 146 GEMMs and 11.67 ms per step instead of 145 and 10.77 ms. Each eager kernel now belongs to one step, and `diagnose` on that trace reproduces the census numbers of the bundled A30 cases (B1 GEMM 145 / 10.77 ms, attention 72 / 0.98 ms, other 295 / 0.79 ms; B8 other 331; B16 attention 36, other 367). The case-study traces are unchanged to the last digit: their profiler-stalled steps are about 2 s apart, so the windows never met.
- `diagnose` classes CUDA kernels: cuBLAS `ampere_*gemm` (and `turing`, `volta`, `hopper`, `sm*`) GEMMs as `gemm`, FlashAttention `flash_fwd*` split-KV and combine kernels as `attention`, and cuBLASLt's split-K reduce as `other`. Before, every A30 GEMM was `other` and attention had no calls.

Considered and left out: adding the 46 index-metadata kernels to the GLM-5.3 spec (moves every GLM estimate and the backtest; a separate change with its own before/after); error bars on the estimate from `selfcheck` leave-one-out errors (those are per-kernel micro-benchmark errors; the step misses by class ratios of 0.77–2.56, so the bars would be narrower than the error they claim to bound); a `census` command that writes `[kernels]` counts from a trace (first see how far counts drift on a predicted case); splitting `core.py` (no user-facing gain, and `throughput.py` and the tests import its names).

## [0.3.0] - 2026-12-09

Estimates move in this release; compare numbers with 0.2.x only after reading "Changed". The throughput backtest median goes from 3.6% to 3.3% (max 14.9% unchanged, 40/40 cells inside ±15%), and GLM-5.3 decode kernel estimates fall 4–7%.

### Changed

- Attention tables: a fixed per-call time t0 is fitted per table and taken off before utilisation is interpolated, then added back, so a call outside the measured rows or contexts no longer scales its launch cost with the work. MI308X leave-one-out: MLA extrapolated median 70% → 3% (2–10% for any cap on t0 from 0.80 to 0.98 of the fastest point; the bundled MLA table's t0 sits at the 0.92 cap), in range 23% → 4%; indexer extrapolated 32% → 19%, in range 11% → 19%.
- This changes how the README example reads. At GLM-5.3 hot 8K B1 the six-row MLA call is now 21 µs (the trace measures about 24 µs a layer), not 45 µs, so the attention class is 1.68× its estimate instead of 0.90×. The old figure hid that the sparse indexer's logits and top-k run 3.2× their micro-benchmark.
- GEMMs outside a shape's measured M range use the same form, t0 + speed of light ÷ utilisation, never below the speed of light (nor is an attention lookup). MI308X BF16 leave-one-out extrapolated median 29% → 8%.
- GLM-5.3 spec: the indexer reads the cached keys once per request (`per = "request"`), not once per verified row, and `[draft] logits_rows = "request"`: each sequential MTP pass computes logits for one row per request ([model-spec.md](docs/model-spec.md)). Roofline −0.6% to −1.3%.
- Draft passes keep their own rows: the estimate prices each draft pass's MoE bytes, and the bound (decode and prefill) each pass's all-reduce at its own message size, instead of an average over passes. The result's `allreduce.bytes` and `us_each` now describe the target pass, so read the step's all-reduce time from `t_comm_ms` (`per_step × us_each` no longer equals it).
- Weight bytes follow the family's format: 4-bit families (`fp4`, `a16w4`, `a8w4`, `w4a16`, `w4a8`) are 0.53 B a weight, not 1–2 B. `--board` now also reaches the analytical BMM.
- A step that carries a prefill chunk gets no decode graph-launch or host-bubble floor.
- `servedfloor device`: a GEMM shape measured more than once becomes one point, its median time. The lookup merges repeated M the same way in profiles built earlier.
- `diagnose` and `diff` book fused W_UK / W_UV kernels as `gemm` and every indexer top-k kernel as `attention`; both were `other`. The case study's class table is corrected: the tuned stack did not add small-kernel time to `other`. The four-class saving is 8.11 / 7.93 ms at C1 / C8, and the tuned stack's estimate is 24% / 21% high, not 33% / 26%.
- [validation.md](docs/validation.md#not-modelled) says the GLM-5.3 prefill bound assumes the replicated sparse indexer: 211.6 s of the 262.4 s roofline for a cold 971,000-token prompt. A stack that splits the indexer's queries across ranks can measure below this bound without contradicting it.

### Fixed

- `validate --cases DIR` crashed with `AttributeError` on a JSON file in DIR that is not a case (a list or a summary). It now skips such files, naming each one, and unreadable JSON is an error that names the file.

Considered and left out: a per-row attention lookup (backtest max 15.2%, outside ±15%); a regime-cliff guard in the MoE lookup (BF16 MoE leave-one-out median 19% → 33%); the FP8 peak for block-scale families (moves every FP8 compute bound with no measurement behind it); shared-expert FLOPs in the analytical MoE (prefill cases closer, but backtest max 15.7%); data-parallel attention (`--dp`) and a KV-transfer bound (no public case to check them against).

## [0.2.1] - 2026-12-09

### Fixed
- `check` on a `"kind": "throughput"` case no longer fails with `KeyError: 'batch'`: it scores the case against the calibration cases it names, found next to it, as `validate` does (only those files are read; an unreadable one is a clean error).
- `throughput --bench` given more than once kept only the last flag. Every flag is now read: the first cell fits the ratio, a cell of another shape is reported as not used, and two cells of the same shape are refused instead of one silently replacing the other.
- `diff` JSON: when the profiler dominates the step, `speedup_pct` is `null` like `gap_closed_pct` and `% gain`, so a reader of `summary` alone does not take the stalled-step ratio as a result; the text prints "speedup withheld".

### Changed
- `throughput` prints where its interval comes from (the envelope of the tier's backtest errors, not a confidence interval), and the `validate` summary says the 40/40 is set from those same cells.

## [0.2.0] - 2026-12-09

### Added

- `servedfloor throughput`: closed-loop output tok/s, mean E2E and a TPOT interval for C requests of fixed input / cached / output length, from the kernel-level estimate and ratios measured on the user's stack (decode step per batch, prefill TTFT, or one benchmark cell). Calibration tiers print a ±15% / ±30% / −30…+20% interval; without calibration the number is labelled at-estimate, not a prediction. `--yield` is required with speculative decoding.
- Throughput validation cases (`"kind": "throughput"`): nine closed-loop benchmark arms from seven sessions, 40 scored cells (27 from sessions that supplied no calibration) (GLM-5.3 TP8 MTP5 and DeepSeek-V4.1-Flash TP4/EP4 on MI308X, 8K–107K input, C1–C10); `validate` scores them: median error 3.6%, max 14.9%. The ±15% interval is the envelope of these cells, not a confidence interval.
- Validation case `glm53-cold8k-prefill` (C1 TTFT of a cold 8K prompt), the prefill calibration for the GLM-5.3 throughput cases.

### Fixed

- `diff` no longer prints `% gain` and "gap closed" when host gaps and in-graph bubbles are more than half of either de-skewed step (usually a profiler that stalled graph replay); it prints a note instead. Shares of such a total had meaningless signs (−291% for a 5 ms MoE saving in the case study). JSON adds `summary.waiting_share` and `summary.profiler_dominated`.
- `throughput` refuses a `--decode-ratio` or `--prefill-ratio` that is not finite and positive (or a batch below 1), and a `--bench` key given twice; prefill-bound rows print no interval.

## [0.1.4] - 2026-12-08

### Fixed

- `diagnose` and `diff` class AITER `fused_attn_*` kernels as `attention`; they were `other`, which shifted time between the two classes and misdirected the attention entries of the ranking. The case-study traces contain no such kernel, so its numbers are unchanged.
- `diagnose` and `diff` with `--model` but no `--device` now say on stderr that they price against the bundled `mi308x` profile, instead of assuming it silently.

### Added

- `pip install servedfloor[collect]` declares PyTorch for `servedfloor-collect`. pip installs its default PyTorch build when none is present; on ROCm install your PyTorch first ([collect.md](docs/collect.md)).
- Case study: a check that the profiler stall does not lengthen the kernel durations it relies on ([`examples/case-study/idle_check.py`](examples/case-study/idle_check.py): more than 99% of graph kernels start back to back, the pauses add at most 0.7% to any class; the stock B1 classes are no higher than in the unstalled census), and a note that `diff`'s kernel-delta rows include draft-graph launches, so one class's rows do not sum to its waterfall line.

## [0.1.3] - 2026-12-08

### Added

- [docs/case-study-glm53-mi308x.md](docs/case-study-glm53-mi308x.md): one ROCm optimisation of GLM-5.3 decode on one 8x MI308X node, stock against tuned kernels. Unprofiled decode step 34.11 → 22.41 ms at concurrency 1 and 48.53 → 39.09 ms at concurrency 8; why the all-reduce library and bytes per token were left alone; the saving per kernel class and the small-kernel cost; which `diff` lines to ignore when the profiler stalls graph replay; and an out-of-sample `check` of the `rocm_tuned` scenario (estimate 26–33% high; measured ÷ estimate falls from stock to tuned in the classes whose kernels changed).
- `examples/case-study/`: four `servedfloor check` cases (`glm53-mi308x-{stock,tuned}-{b1,c8}.json`) with the unprofiled step and the profiled-window kernel classes `moe`, `gemm`, `attention` and `other`; `comm` and `draft` are left out because the profiled windows cannot measure them. The matching trace slices are a release asset, not part of the repository.
- `tests/test_case_study.py`: the four cases check, and measured ÷ estimate falls from stock to tuned in the replaced classes and rises in `other`.

### Changed

- README links the case study.

## [0.1.2] - 2026-12-08

### Added

- `CONTRIBUTING.md` (measurements first: what a validation case or device profile needs), issue templates, and a `ruff` lint job in CI.

### Fixed

- Text files are read and written as UTF-8 everywhere; on a Windows GBK or cp1252 locale the bundled model specs failed to load. CI runs the tests on Windows.
- Device-profile `sources` paths use forward slashes on every OS, and files are checked out with LF line endings, so a profile rebuilds byte for byte on Windows.
- `--board` now also prices GEMMs that fall back to the analytical speed of light and folded GEMMs; measured GEMM times are unchanged.
- A model TOML that does not parse or lacks a required key gives a one-line error instead of a traceback.
- `validate` loads each device once.
- `servedfloor-collect` without PyTorch no longer chains the `ImportError` into its exit message.

### Changed

- README: the roofline gap of the headline example at all three read figures (fitted, stream micro-benchmark, board), why summed kernel time can exceed the measured step, and the bundled A30 profile. docs/collect.md: the kernel benchmarks module.

## [0.1.1] - 2026-12-08

### Changed

- README leads with a reproducible `servedfloor check` of the bundled GLM-5.3 kernel-class census: what the class table shows that the total hides, what not to chase, and which inputs are not independent of it.

## [0.1.0] - 2026-12-08

First public release.

### Added

- `servedfloor decode` / `prefill`: per-rank roofline bound (bytes ÷ measured read bandwidth, FLOPs ÷ measured GEMM peak) and kernel-level estimate (per kernel, the largest of its bytes, FLOPs and measured time, summed, plus measured all-reduce) for decode steps, chunked prefill and mixed steps, with TP/EP, draft passes for MTP / DSpark-style speculative decoding, KV and index reads, measured routing (`--expert-touch`, `--rank-touch`) and scenarios.
- Byte counts from safetensors headers (`servedfloor inventory`, Hugging Face Range requests or a local directory), re-priced in the formats the engine serves (`bf16`, `fp8_block128`, `fp8_block32_e8m0`, `mxfp4`).
- Model TOML format ([docs/model-spec.md](docs/model-spec.md)): roles, served formats, experts, draft passes, KV groups, GEMM families and fusion, folded kernels, batched GEMMs (`[[bmm_ops]]`), small-kernel counts, host-side floors, activation and sampling floors, and scenarios that extend each other.
- Lookup of measured times in utilisation space for GEMMs, grouped MoE, decode attention / indexer and batched GEMMs, with the source of each number (`measured`, `extrapolated`, `nearest-shape`, `analytical`) and regime-cliff warnings; `servedfloor selfcheck` reports the leave-one-out error.
- `servedfloor-collect`: measures a GPU node with PyTorch on ROCm or CUDA (stream read / write, GEMM per family and shape, minimum kernel duration, all-reduce eager and in graphs, optional vLLM all-reduce, grouped MoE, decode attention, batched GEMMs, optional graph replay and tuned AITER kernel configs) and writes measurement records plus a device profile; `servedfloor device` rebuilds a profile from records.
- `servedfloor check` / `validate`: compare both quantities with measured steps class by class; fifteen bundled validation cases (GLM-5.3 and DeepSeek-V4.1-Flash on MI308X, Qwen3-4B on A30).
- `servedfloor diagnose` / `diff`: read multi-rank torch-profiler traces of a serving engine, keep pure-decode steps, remove rank skew, and rank kernels by time above their roofline and the minimum kernel duration, with a gap waterfall; `diff` compares two traces ([docs/diagnose.md](docs/diagnose.md)).
- `servedfloor kernel`: tag single kernels memory / compute / latency bound.
- Bundled device profiles `mi308x` (one AMD Instinct MI308X node, including graph-replayed decode tables at the GLM-5.3 TP8 shapes), `a30` and `example-synthetic`, each with the measurement records that rebuild it.
- Bundled model specs and inventories: `glm53` (GLM-5.3), `dsv41` (DeepSeek-V4.1-Flash), `qwen3-4b` (Qwen3-4B) and `ergo` (Ergo).
