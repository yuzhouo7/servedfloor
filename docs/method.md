# Method

## The two numbers

Per GPU rank, for one decode step, prefill chunk or mixed chunked-prefill step:

- **Roofline bound**: max(bytes ÷ read bandwidth, FLOPs ÷ GEMM peak). Bytes are the weights the step touches, taken from the safetensors headers and re-priced in the served format, split under TP/EP, plus KV and index rows, for the target pass and every draft pass. It **excludes** collectives (`t_comm_ms`, reported separately as `roofline_plus_comm_ms` / `+AR at bound`) and activation traffic, so it is a loose lower bound on the accounted bytes and FLOPs rather than on the full step, and holds only if its inputs are ceilings (uniform routing overstates expert bytes). `--board` uses the nominal board bandwidth for the roofline bound and analytical/folded terms of the kernel-level estimate (measured table lookups are unchanged).
- **Kernel-level estimate**: sum over kernels of max(bytes ÷ read bandwidth, FLOPs ÷ family peak, measured time for that family and shape, or the minimum kernel duration), plus measured all-reduce time and the declared host, activation and sampling floors. It is not a bound: cold micro-benchmark GEMMs can be slower than the same GEMMs in a warm graph.

Compared with a measured step: **roofline gap** = measured ÷ roofline bound, **measured-to-model ratio** = measured ÷ estimate. Neither is an efficiency, and neither predicts tokens per second; [throughput.md](throughput.md) calibrates the estimate into one.

The bound grows with batch; the estimate adds the fixed per-kernel cost that dominates decode when a step is a thousand-plus small kernels.

## Worked example: Ergo on MI308X

```bash
servedfloor decode --model ergo --device mi308x --tp 8 --ep 8 --batch 1 8 --ctx 8192
```

```text
Amazon-FMR/Ergo  params 1105.6B, active 54.8B (excl. lookup/unread 2.1B), checkpoint 626.0 GB
 TP/EP   B rows     ctx  GB/rank  kv GB  mem ms  cmp ms    bind tok/s at bound  AR ms +AR at bound
  8/8    1    1    8192     7.81   0.08    1.59    0.07  memory            631   0.87          407
  8/8    8    1    8192    22.25   0.64    4.52    0.57  memory           1770   1.24         1390
kernel-level estimate = sum over kernels of max(bytes/read, FLOPs/peak, measured kernel time); an estimate, not a bound (micro-benchmark GEMM times can exceed in-graph ones):
 TP/EP   B rows     ctx | roofline ms kernel est ms tok/s at est tok/s/GPU |   gemm    moe   attn   comm  other  draft  (ms per step, per rank)
  8/8    1    1    8192 |        1.59          9.10          110      13.7 |   7.62   0.46   0.15   0.87   0.00   0.00
  8/8    8    1    8192 |        4.52         12.46          642      80.2 |   7.67   3.28   0.28   1.24   0.00   0.00
  gemm priced from: measured table (nearest-shape)
  moe priced from: analytical (no measured table in this device / spec)
  attention priced from: analytical (no measured table in this device / spec)
device mi308x: read 4924 GB/s (read rate from an extra measurement record; micro-benchmark 3124 GB/s); peaks bf16 202.69 TF, fp8 383.3 TF; all-reduce: measured engine all-reduce
```

At B1 a rank reads 7.8 GB, 1.6 ms at the read bandwidth (the 0.87 ms all-reduce is 55% of that, 2.46 ms combined), but the estimate is 9.1 ms: about 320 GEMM launches take 7.6 ms. All of that GEMM time is borrowed from other shapes (no Ergo shape was measured), and Ergo has no kernel census, so `other` is zero and the estimate is low.

## Glossary

| Term | Meaning | JSON |
|---|---|---|
| Roofline bound | See above | `roofline_ms` (`t_mem_ms`, `t_compute_ms`) |
| Kernel-level estimate | See above | `kernel_est_ms` |
| Roofline gap | measured ÷ roofline bound | `roofline_gap` |
| Measured-to-model ratio | measured ÷ estimate | `measured_to_model` |
| Read bandwidth | The best micro-benchmark read, or a higher marginal read rate from a serving trace when one is given (bundled MI308X: 4,924 GB/s MFMA/MoE trace slope over 208 steps, r = 0.988, paired with the 3,124 GB/s streaming micro-benchmark rate for non-MFMA streaming ops while keeping whole-step `roofline_ms` backward compatible). A fitted rate is a reference, not a guarantee; `--board` prices the bandwidth term at the board figure, the only rate that makes it a hard bound | `hbm_read_gbps`, `hbm_read_mfma_gbps`, `hbm_read_stream_gbps` |
| Minimum kernel duration | Shortest device time of one kernel in a graph; charged per small kernel and as the floor of MoE and attention kernels | `kernel_min_us` |
| Measurement record | One JSON line from a micro-benchmark or a trace ([format](measurement-records.md)) | |

## GEMM lookup

Each GEMM time carries a source (`gemm_ms_by_source`):

- `measured`: same shape, interpolated in M.
- `extrapolated`: same shape outside the measured M range; the shape's fixed per-call time t0 is fitted across its points and kept, and the boundary utilisation (after removing t0) scales the rest.
- `nearest-shape`: unmeasured shape; the utilisation of the nearest measured shape of the family (within two octaves) is borrowed.
- `analytical`: nothing close; speed of light or the family's fastest kernel.

The borrowing follows NVIDIA AIConfigurator's interpolation design. `servedfloor selfcheck` predicts each measured point with it left out, and with its whole shape left out:

```text
mi308x: leave-one-out GEMM prediction error (predicted / measured - 1), by family and source
family                     left out source            n median |err|  p90 |err| M<=128 med
bf16                       point    extrapolated     32         4.7%     173.9%          -
bf16                       point    measured        542         1.9%      57.5%       0.9%
bf16                       shape    analytical       17         8.1%       9.1%       7.8%
bf16                       shape    nearest-shape   557        12.7%      87.9%      10.5%
blockscale_bpreshuffle     point    extrapolated     16         0.7%       2.1%          -
blockscale_bpreshuffle     point    measured        271         0.5%      11.6%       0.5%
blockscale_bpreshuffle     point    nearest-shape     1         8.1%       8.1%          -
blockscale_bpreshuffle     shape    nearest-shape   288         8.1%      77.0%      20.5%
blockscale_ck              point    extrapolated     15         0.5%       6.1%          -
blockscale_ck              point    measured        240         1.3%      21.7%       0.8%
blockscale_ck              shape    analytical       34        37.3%      78.5%      20.8%
blockscale_ck              shape    nearest-shape   221        11.4%      54.3%      12.8%
fp8_pertensor_hipblaslt    point    extrapolated      6        86.4%     162.7%          -
fp8_pertensor_hipblaslt    point    measured         96         2.4%      59.0%       0.9%
fp8_pertensor_hipblaslt    shape    nearest-shape   102        16.7%     132.2%       5.9%
fp8_pertensor_aiter        point    extrapolated      6         1.0%       6.4%          -
fp8_pertensor_aiter        point    measured         96         3.7%      20.3%       2.5%
fp8_pertensor_aiter        shape    nearest-shape   102         6.1%      77.1%       7.3%
wvsplitk_bf16              point    extrapolated     16        31.6%      32.9%      31.6%
wvsplitk_bf16              point    measured         96         5.9%      21.6%       5.9%
wvsplitk_bf16              shape    nearest-shape   112        10.1%      29.9%      10.1%
moe:moe_aiter_bf16         point    extrapolated      3        44.5%      46.4%          -
moe:moe_aiter_bf16         point    measured          5        16.5%      28.3%          -
moe:moe_aiter_fp8          point    extrapolated      7         8.0%      40.5%          -
moe:moe_aiter_fp8          point    measured         41         4.0%      15.8%          -
attn:attn_fused_mla_fp8    point    extrapolated      2         3.6%       5.7%          -
attn:attn_fused_mla_fp8    point    measured          1         1.3%       1.3%          -
attn:attn_aiter_mla_fp8    point    extrapolated      8         2.1%       5.4%          -
attn:attn_aiter_mla_fp8    point    measured         12         0.9%       4.0%          -
attn:attn_indexer_fp8      point    extrapolated     12        19.3%      66.4%          -
attn:attn_indexer_fp8      point    measured          6        19.0%      23.5%          -

regime cliffs detected in moe_table (5 transitions — check FMoE CSV / quant_type):
  moe_aiter_bf16 E=256 k=8 n=256x6144: T=1->2 (230.8->231.9 us, util 0.066->0.124, util-cliff, 1.87x)
  moe_aiter_bf16 E=256 k=8 n=256x6144: T=2->6 (231.9->230.9 us, util 0.124->0.365, util-cliff, 2.95x)
  moe_aiter_bf16 E=256 k=8 n=256x6144: T=48->96 (694.0->1348.9 us, util 0.569->0.348, util-cliff, 1.63x)
  moe_aiter_bf16 E=256 k=8 n=256x6144: T=96->192 (1348.9->2538.4 us, util 0.348->0.193, util-cliff, 1.80x)
  moe_aiter_fp8 E=96 k=6 n=2304x5120: T=1->2 (113.3->134.9 us, util 0.380->0.639, util-cliff, 1.68x)
```

- Within a measured shape, decode sizes are accurate: median error 0.5–2.5% at M ≤ 128.
- Borrowing from another shape has median errors of 6–22% and p90 errors of 54–132%. It cannot see kernel-selection cliffs: one block-scale shape takes 111 µs at M ≤ 8 and 27 µs at M = 16, and borrowing from it overpredicts others by up to 6×. Measure the shapes you serve.
- Extrapolation is the least reliable: p90 163–174% for BF16 and hipBLASLt FP8. Keeping a fixed per-call time brought the BF16 median from 29% to 8%; the p90 is kernel-selection cliffs, which no fit sees.
- MoE and attention tables are small (8–20 points per shape), so their numbers are rough: FP8 MoE 4%, MLA attention 4%, indexer 19% median within range, 3–45% when extrapolated. The fixed per-call time took MLA extrapolation from 70% to 3%; the indexer's in-range error rose from 11% to 19% while its extrapolation fell from 32% to 19%. On the MLA table t0 is set by its cap (0.92× the fastest point), a constant chosen on these same tables: with the cap anywhere from 0.80 to 0.98 MLA extrapolation is 2–10%, so the gain does not depend on it, but the 3% does.
- A **regime cliff** is a jump in utilisation of more than 1.5× between adjacent points, usually a kernel-configuration switch. The lookup holds the conservative side and warns.

## MoE and attention lookup

A profile may carry `moe_table` and `attn_table` (from `servedfloor-collect --moe --attention`). The spec names the family (`[kernels] moe_family`, kv-group `attn_family`). Without a matching table, MoE and attention use the formula of the estimate.

Prefill attention of a GQA group is priced from a `prefill_attn_table` when the profile has one for the group's family (collected with the attention section): its utilisation (causal FLOPs at the measured BF16 peak, or the K/V read, over the measured time) is carried to the step's new tokens and keys per query, and the step's time is that speed of light over the utilisation. Without a table, prefill attention is priced at the measured GEMM peak, which attention kernels rarely reach.

With a table the lookup works like GEMMs, in utilisation space (speed of light ÷ measured time, interpolated log-log):

- **MoE**: speed of light = max(distinct experts × 3nk × bytes per weight ÷ read, token-expert pairs × 6nk ÷ peak), interpolated in pairs reaching the rank. Distinct experts come from the same routing as the bound. Fused shared experts are added at bytes ÷ read.
- **Attention**: speed of light = max(batch × ctx × KV bytes ÷ read, batch × rows × ctx × q heads × FLOPs per head-token ÷ BF16 peak). A fixed per-call time t0 is taken off first (per table: the median over batches of the intercept through each batch's two shortest contexts, at most 0.92× the fastest point), utilisation is interpolated on the rest in batch × ctx at the nearest rows-per-request, and t0 is added back. Sparse top-k groups are looked up at their span. A BF16-cache table is scaled for an FP8 cache.

Sources are reported as `moe_ms_by_source` / `attn_ms_by_source`. Decode uses the tables inside and beyond their range (`extrapolated` past the last point). Prefill uses only the MoE table, and only where it is `measured`: the step's token-expert pairs inside the measured range of the same shape, expert count and top-k, with the distinct experts within 25% of the table's. Outside it a prefill MoE layer is priced by the formula, not extrapolated; prefill attention and BMM never use a table. Name the family of the kernel the engine actually runs; a table from a reference implementation (`moe_torch`, `attn_sdpa`) describes that implementation.

## Decode and prefill

A decode step is one verify round: the target pass over `--rows` rows per request (1 + draft tokens) plus the draft passes. Prefill is split into `--chunk`-token steps: GEMMs at M = chunk, every expert touched, causal attention over the cached prefix plus half the chunk, cached keys read once, the chunk's KV written. `--cached` sets the prefix hit; `--decode-batch/--decode-rows/--decode-ctx` add decode rows to each step. Only rows that need logits run the LM head.

## Assumptions and limitations

- Perfect overlap inside a kernel; kernels are summed, not overlapped. One read of each touched expert per pass. Balanced EP ranks, no load-imbalance factor.
- Routing is uniform unless you give measured routing (`--expert-touch`, `--rank-touch`, or `routing` in a case). Uniform overstates expert bytes by tens of percent at B4–B8.
- Activation traffic only as a declared floor (`[activations]`).
- Small-kernel counts are declared, not derived. Without them `other` is zero and the estimate is low.
- The bundled `mi308x` has MoE tables at the GLM-5.3 TP8 and DeepSeek-V4.1-Flash EP4 shapes (target and draft experts) and attention tables only at GLM-5.3 TP8 head/dim shapes (MLA at `rows=1` only, so `rows=6` decode borrows `rows=1` utilisation and reports `nearest-shape`; indexer at `rows=1` and `rows=6`). The GLM-5.3 table reaches 16,384 tokens per call, so an 8K chunk is priced from it with or without decode rows in the same step; the DeepSeek-V4.1-Flash tables reach 8,192 tokens on one rank's experts, which is a 32K-token step at EP4 with uniform routing. Prefill attention never uses a table: it is charged at the large-M GEMM peak and will read low. Prefill uses the absorbed MLA form; a non-absorbed engine does more work.
- Collectives: measured engine all-reduce (log-log interpolated, flat below the smallest size, extrapolated linearly with the last-segment slope above the largest and reported as `extrapolated`), switching to the RCCL table beyond 4× only when RCCL has measured points larger than the engine table (it can jump at that boundary).
- A profile is one node and one software stack. Re-measure after a driver, ROCm/CUDA or kernel-library change.
- Do not use a profiled window's wall or step time: profilers can slow a graph-mode engine to a few percent of its rate. Use its kernel durations and unprofiled totals.

## Network use

Only `servedfloor inventory --hf` uses the network: unauthenticated GETs to `huggingface.co` (or `--hf-base`) for the index and each shard's header. No telemetry.

## Tests

```bash
python3 -B -m unittest discover -s tests
```

No network and no GPU needed; the collector smoke test needs CPU PyTorch and is skipped without it.
