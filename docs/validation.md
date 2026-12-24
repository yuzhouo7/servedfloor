# Validation against measured runs

`servedfloor validate` runs the cases in [`examples/validation/`](../examples/validation/). Sixteen are measured steps and prefills, printed with the roofline bound and the kernel-level estimate next to the measured time. Nine are closed-loop throughput benchmarks (40 cells), scored as described in [throughput.md](throughput.md#backtest). Each case is one JSON file ([format](validation-case.md)) holding a layout, optional measured routing, the measured step or time to first token, and for some cases measured kernel time per class. The measured numbers are copied from the runs; nothing in a case is fitted.

Two inputs of the bundled `mi308x` profile are not independent of the cases:

- Its read bandwidth, 4,924 GB/s, is a marginal read rate fitted to 208 batch-8 decode steps of a MoE serving trace on this node type. The trace may be the run behind `dsv41-hot50k-b8-fp8attn`, so treat that row's roofline bound as not independent.
- Its MoE, indexer and BMM tables were measured at the GLM-5.3 TP8 shapes on the same type of node; its MLA attention table matches GLM-5.3's `(q_heads, kv_heads, head_dim) = (8, 1, 576)` at `rows=1` only, so target `rows=6` decode borrows `rows=1` utilisation (`nearest-shape`). The GLM-5.3 decode rows are not an independent test.

The A30 profile was collected on the GPU that ran the Qwen3-4B cases.

```bash
servedfloor validate                    # all cases
servedfloor validate --loso             # also run leave-one-session-out CV
servedfloor validate --json out.json    # the same rows as JSON
servedfloor check examples/validation/glm53-hot8k-b1-census.json   # one case, class by class
```

The cases ship in a clone or the sdist, not in the wheel. `servedfloor validate` resolves `--cases DIR`, then `$SERVEDFLOOR_CASES`, then `./examples/validation` in the current working directory (so it works from a clone root after `pip install .`), then `examples/validation` next to the package. See [sealed-eval.md](sealed-eval.md) for the dev/sealed split.

## Evidence summary

<!-- BEGIN GEN:validation-evidence-cards -->
**Takeaway:** on a node measured at the model's own shapes, step estimates missed a frozen blind test by a median **`3.1%`** (max `7.7%`, 20 cells); from the bundled tables alone, zero-shot, they miss by `6.3%` there and **`14.6%`** on the earlier pre-registrations (max `35.1%`); calibrated closed-loop throughput runs roughly **5% high** on another node (median `+5.2%`, max `+17.4%`, 20/20 high).

| Evidence tier | Dataset | Headline cell error | Key caveat |
|---|---|---|---|
| **1. In-sample bundled** *(not predictive evidence)* | **16 step rows** (16 plotted) / **40 throughput cells** (9 arms, 7 sessions; 38 GLM-5.3 + 2 DSV4.1) | **LOSO (6 GLM-5.3 sessions, 38 cells):** median `3.1%`, max `14.2%`, bias `+2.3%`, 32/38 in train-only asym band.<br>**In-sample (40 cells):** median `3.2%`, p90 `10.3%`, max `14.8%`, bias `+3.2%` (mean `+3.6%`, 33/40 positive), 40/40 inside ±15%. | **Not predictive evidence:** the ±15% band was fitted on these 40 cells, includes 3 known C9 outliers (up to `+14.8%`), 11 cells share the prefill-calibration session, all GLM-5.3 LOSO folds still share the same 3 external decode stepfit cases, and LOSO fits `k_pf` as the median over other sessions' cold throughput cells plus the shipped cold-TTFT case when its session is not held out (5 of 6 folds), not from that one case alone; 2 DeepSeek-V4.1-Flash cells skipped (1 session only). ([LOSO](throughput.md#leave-one-session-out-loso) · [backtest](throughput.md#backtest)) |
| **2. Prospective public** *(zero-shot step, pre-registered)* | **15 cells** across 2 public pre-registrations:<br>• [A30](../examples/prereg/qwen3-a30/results/) (Qwen3-1.7B + 4B 8K/15K): **9 cells**<br>• [MI308X](../examples/prereg/qwen3-4b-mi308x/results/) (Qwen3-4B, vLLM 0.34 ROCm): **6 cells** | **Combined (`\|meas/est − 1\|`):** median **`14.6%`**, max **`35.1%`**, ≤10%: **6/15**, >20%: **5/15**.<br>• **A30:** median `5.6%`, max `35.1%`, ≤10%: 6/9, >20%: 3/9.<br>• **MI308X:** median `16.5%`, max `24.3%`, ≤10%: 0/6, >20%: 2/6.<br>**Best one-line baseline** per slice: pooled `12.2%`, A30 `8.6%`, MI308X `28.2%` ([baselines](validation.md#against-one-line-baselines)). | Unseen model/stack; A30 decode B16 missed (`+22.4%`) and prefill hit `+26.7%`/`+35.1%`; MI308X B1 switched to `wvSplitK` (`−24.3%`) and 0/6 landed ≤10%. ([table](validation.md#pre-registered-step-estimates)) |
| **2b. Prospective public, node measured first** *(pre-registered, measurement code frozen too)* | [**20 cells**](../examples/prereg/qwen3-32b-mi308x/results/): Qwen3-32B TP4 on MI308X, decode B1–B32 at 2K–16K context, prefill 1K–16K. The model had never been run; `servedfloor-collect` had measured its shapes on the node | **Collect tier (`\|meas/est − 1\|`):** median **`3.1%`**, max `7.7%`, ≤15%: **20/20**.<br>**Zero-shot tier:** median `6.3%`, max `41.6%`, ≤15%: 16/20.<br>**Best pre-registered baseline:** `19.3%`. | One dense model, one node, one engine build, no speculative decoding. All 5 prefills run slower than estimated (`+3.6%` to `+6.2%`). ([table](validation.md#second-blind-test)) |
| **3. Node-transfer throughput** *(calibrated, private pre-reg)* | [**20 GLM-5.3 cells**](../examples/independent/glm53-mi308x-8k1k/) (8K/1K, C1–C8, MTP + no-spec, two boots on `node2`, calibrated from 4 cases/boot on `node1`) | **Raw (`P/M − 1`):** median **`+5.2%`**, max **`+17.4%`**, **20/20 all high** (MTP `+7.2%` at assumed yield 3.4 / `+5.9%` at measured yield; no-spec `+4.4%`).<br>Equiv. `M/P − 1`: median `−4.9%`, min `−14.8%`. | Same 8K/1K shape as 11 backtest cells; registered in a private repo before running. 20/20 inside `[0.85P, 1.15P]` (equiv. `P/M − 1` in `−13.04%` to `+17.65%`); tightest cell (`nospec cold8k-c6`) is `0.40` tok/s (`0.18%` of `P`) inside the edge. |

- *Claim-count footnote:* the earlier “21 of 22” (A30) and “16 of 19” (MI308X) tallies mix claim types — **15 of the 41 claims** (9/22 A30, 6/19 MI308X) are directional `measured ≥ roofline` assertions, 15 are two-sided total-time checks (12/15 passed, several with wide bands), and 11 are trace checks (10/11 passed). Use the cell errors above as the headline.
- *Less calibration & negative transfer:* decode-only calibration median `|error|` is `18.9%` (`−2.3%` to `+36.2%`); uncalibrated runs `0.70–0.98×` measured/estimate (median `|error|` `24.2%`). Applying stock GLM-5.3 ratios to the tuned-path `node2` MTP cells runs `−31.6%` to `−12.2%` (median `−19.4%`); see [negative results](negative-results.md) for reproducible and unbundled failures.
<!-- END GEN:validation-evidence-cards -->

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/validation-dark.png">
  <img alt="Kernel-level estimate and roofline bound as a fraction of the measured step" src="img/validation.png">
</picture>

<!-- BEGIN GEN:validation-step-summary -->
| Group | Measured ÷ estimate | Measured ÷ roofline | GEMM measured share | Not independent of the cases |
|---|---|---|---:|---|
| GLM-5.3 decode, MI308X TP8 (4 rows) | 1.06–1.29 | 3.00–8.50 | 100% | kernel counts (the B1 census trace); MoE, indexer, BMM and MLA tables (per-row sparse MLA flattens `(B, 6)` to `(6B, 1)` matching vLLM's `qseqlen=1` dispatch) |
| GLM-5.3 prefill 8K / 128K, C1 TTFT | 1.57 / 1.90 | 4.22 / 3.84 | 100% | the same counts and tables; MoE up to 16K tokens from the large-M table |
| DeepSeek-V4.1-Flash decode, MI308X TP4/EP4 (4 cases) | 1.26–1.64 | 3.72–5.66 | 40%–63% | kernel counts (a trace of the FP8-attention path); the MoE table (measured at its shapes); read bandwidth for `hot50k` (possibly fitted on its run) |
| Qwen3-4B, A30 TP1 (4 decode, 2 prefill) | 0.88–1.17 | 1.18–1.33 | **100%** | exact Qwen3-4B GEMMs (5/5 shapes) and graph-replayed `attn_vllm_fa` table added in 0.9.0; piecewise B1/B8/B16 kernel counts from same vLLM run; shared-prefix B8/B16 cases hit L2 KV cache faster than cold-KV table (B1 cancel `9.79×`) |
<!-- END GEN:validation-step-summary -->

No row is a prediction written before its measurement.

- **The estimate is below every MI308X step.** What is left (1.06–1.90×) is time the model does not explain: per-kernel efficiency, graph gaps, scheduling. It is not an error bar.
- **GLM-5.3 decode is close** because its experts, indexer, absorbed-MLA BMMs and sparse MLA (`per="row"`, flattening `(B, 6)` to `(6B, 1)` to match vLLM's `qseqlen=1` ASM dispatch) are priced from tables measured at its shapes, which is why these rows are not an independent test.
- **DeepSeek-V4.1-Flash** has a trace-measured decode table for its fused `fp8_attention_mono` path (`attn_fused_mla_fp8`, 3 rows added in 0.10.0), bringing `dsv41-hot50k-b8-fp8attn` from 1.88× down to 1.27×; its `bf16_attention` packed sparse attention remains analytical. Pricing its EP4 experts from a table (0.6.0) brought the four cases from 1.57–2.38 to 1.33–1.88, and adding the fused FP8 MLA table and `engram_proj` TP4 split (0.10.0) moved them to 1.27–1.68.
- **A roofline alone misses a step by 3–8.5×** on MI308X, and note that `roofline_ms` counts only weights, KV cache and FLOPs — it **excludes** collectives (`roofline_plus_comm_ms`) and activation traffic, and uses the 4,924 GB/s trace-fitted marginal read rate rather than the 3,124 GB/s stream micro-benchmark (1.58× lower; pass `decode --stream` for the strict micro-benchmark rate). For GLM-5.3 B1 census (33.8 ms): roofline is 3.98 / 5.52 ms without/with AR (gap 8.50 / 6.13); across all three read-rate references: **stream 5.4×** (3,124 GB/s, 6.27 ms; 4.3× with AR) / **fitted 8.5×** (4,924 GB/s, 3.98 ms) / **board 9.2×** (5,325 GB/s, 3.68 ms; 6.5× with AR).
- **On the A30 (0.9.0)**, adding exact Qwen3-4B/1.7B BF16 GEMM measurements and graph-replayed `attn_vllm_fa` decode timings raised `gemm_measured_share` from `0%` to `100%` (B1 decode moved from 13.36 to 12.43 ms vs 12.55 ms measured, `1.01×`: GEMM 11.23 vs 10.76 ms, attention 0.86 vs 0.98 ms; B1 prints `cancel 9.79x` because the total residual shrank to `−0.12 ms` while smaller opposite-sign per-class residuals `+0.46 / −0.12 / −0.45 ms` nearly cancel). At B8/B16 the bundled cases share a 2,000-token prefix across all requests (hitting A30's 24 MB L2 cache so measured attention is 4.97 ms at B16, below cold-KV HBM speed-of-light 6.64 ms), while `attn_vllm_fa` measures cold distinct KV per request (9.70 ms at B16, matching the cold-KV `qwen3-a30` pre-reg decode cells within `−0.8%` to `+6.8%` in post-hoc replay). Prior to 0.9.0, all 5 Qwen3-4B GEMMs were borrowed/analytical and B1's `0.94×` total relied on `3.46×` error cancellation.
- The figure is drawn by [`img/make_validation_svg.py`](img/make_validation_svg.py) from `validate --json`.

<!-- BEGIN GEN:validation-cli-output -->
```text
servedfloor validate, device a30, mi308x: roofline bound and kernel-level estimate vs measured, one row per case (ms)
case                       model                                 device  phase   layout   B     ctx | roofline kernel est  measured | meas/model    gap  gemm%  measured basis
dsv41-8k-b1-bf16attn       DeepSeek-V4.1-Flash (bf16_attention)  mi308x  decode  TP4/EP4  1    8192 |      3.6       15.3      20.3 |       1.33   5.66    42%  device step; classes: piecewise buckets
dsv41-8k-b4-bf16attn       DeepSeek-V4.1-Flash (bf16_attention)  mi308x  decode  TP4/EP4  4    8192 |      7.3       20.0      29.9 |       1.49   4.07    42%  device step; classes: piecewise buckets
dsv41-8k-b8-bf16attn       DeepSeek-V4.1-Flash (bf16_attention)  mi308x  decode  TP4/EP4  8    8192 |     10.6       25.4      41.6 |       1.64   3.91    40%  device step; classes: piecewise buckets
dsv41-hot50k-b8-fp8attn    DeepSeek-V4.1-Flash (fp8_attention_mono) mi308x  decode  TP4/EP4  8   53763 |     10.7       31.7      39.9 |       1.26   3.72    63%  device events in graph replay
glm53-cold128k-prefill     GLM-5.3                               mi308x  prefill TP8/EP1  -  131072 |   9529.9    19281.7   36601.4 |       1.90   3.84   100%  client TTFT, unprofiled
glm53-cold8k-prefill       GLM-5.3                               mi308x  prefill TP8/EP1  -    8192 |    351.9      947.2    1485.2 |       1.57   4.22   100%  client TTFT, unprofiled
glm53-hot8k-b1-census      GLM-5.3                               mi308x  decode  TP8/EP1  1    8192 |      4.0       26.3      33.8 |       1.29   8.50   100%  client chunk gap p50; classes: profiled kernels
glm53-hot8k-b1-stepfit     GLM-5.3                               mi308x  decode  TP8/EP1  1    8192 |      4.0       26.3      32.7 |       1.25   8.22   100%  engine steps/s, unprofiled
glm53-hot8k-b4-stepfit     GLM-5.3                               mi308x  decode  TP8/EP1  4    8192 |      7.6       31.0      38.6 |       1.25   5.08   100%  engine steps/s, unprofiled
glm53-hot8k-b8-stepfit     GLM-5.3                               mi308x  decode  TP8/EP1  8    8192 |     17.0       48.4      51.1 |       1.06   3.00   100%  engine steps/s, unprofiled
qwen3-4b-a30-decode-b1     Qwen/Qwen3-4B                         a30     decode  TP1/EP1  1    2444 |      9.6       12.4      12.5 |       1.01   1.31   100%  engine steps/s, unprofiled  [cancel 9.79x]
qwen3-4b-a30-decode-b16    Qwen/Qwen3-4B                         a30     decode  TP1/EP1 16    2460 |     15.8       21.2      18.6 |       0.88   1.18   100%  engine steps/s, unprofiled
qwen3-4b-a30-decode-b4     Qwen/Qwen3-4B                         a30     decode  TP1/EP1  4    2441 |     10.8       13.8      13.2 |       0.96   1.22   100%  engine steps/s, unprofiled
qwen3-4b-a30-decode-b8     Qwen/Qwen3-4B                         a30     decode  TP1/EP1  8    2454 |     12.5       15.8      14.7 |       0.93   1.18   100%  engine steps/s, unprofiled
qwen3-4b-a30-prefill-2k    Qwen/Qwen3-4B                         a30     prefill TP1/EP1  -    2048 |    135.2      157.7     179.6 |       1.14   1.33   100%  client TTFT, unprofiled
qwen3-4b-a30-prefill-8k    Qwen/Qwen3-4B                         a30     prefill TP1/EP1  -    8192 |    665.5      738.2     867.3 |       1.17   1.30   100%  client TTFT, unprofiled

per class, for the cases with measured kernel durations (calls per step; ms per step)
case                       class      calls model calls meas   est ms  meas ms meas/model  flag
dsv41-8k-b1-bf16attn       attention          355          0     5.37    10.41       1.94  
dsv41-8k-b1-bf16attn       comm                80          0     0.54     9.10      16.71  
dsv41-8k-b1-bf16attn       draft              137          0     1.18    11.71       9.90  
dsv41-8k-b1-bf16attn       moe                200          0     4.65     4.27       0.92  
dsv41-8k-b1-bf16attn       other              370          0     3.53     9.69       2.75  
dsv41-8k-b4-bf16attn       attention          355          0     5.45    14.97       2.75  
dsv41-8k-b4-bf16attn       comm                80          0     0.72     5.75       7.99  
dsv41-8k-b4-bf16attn       draft              137          0     1.48     4.42       2.98  
dsv41-8k-b4-bf16attn       moe                200          0     8.85     7.18       0.81  BELOW_ESTIMATE
dsv41-8k-b4-bf16attn       other              370          0     3.54     9.45       2.67  
dsv41-8k-b8-bf16attn       attention          355          0     5.97    22.15       3.71  
dsv41-8k-b8-bf16attn       comm                80          0     0.92     3.60       3.93  
dsv41-8k-b8-bf16attn       draft              137          0     1.80     3.72       2.07  
dsv41-8k-b8-bf16attn       moe                200          0    13.08     8.09       0.62  BELOW_ESTIMATE
dsv41-8k-b8-bf16attn       other              370          0     3.63    10.93       3.01  
glm53-hot8k-b1-census      attention          219        265     2.17     3.59       1.66  COUNT_DRIFT
glm53-hot8k-b1-census      comm               156        158     1.46     2.16       1.47  
glm53-hot8k-b1-census      draft              216        239     2.80     5.00       1.79  COUNT_DRIFT
glm53-hot8k-b1-census      gemm               514        514    11.04     8.47       0.77  BELOW_ESTIMATE
glm53-hot8k-b1-census      moe                 75         75     6.83    11.05       1.62  
glm53-hot8k-b1-census      other              849        849     1.97     5.05       2.56  
qwen3-4b-a30-decode-b1     attention           72         72     0.86     0.98       1.15  
qwen3-4b-a30-decode-b1     comm                72          0     0.00     0.00          -  
qwen3-4b-a30-decode-b1     gemm               145        145    11.23    10.76       0.96  
qwen3-4b-a30-decode-b1     other              295        295     0.35     0.79       2.28  
qwen3-4b-a30-decode-b16    attention           36         36     9.70     4.97       0.51  BELOW_ESTIMATE
qwen3-4b-a30-decode-b16    comm                72          0     0.00     0.00          -  
qwen3-4b-a30-decode-b16    gemm               145        145    11.10    10.60       0.95  
qwen3-4b-a30-decode-b16    other              367        367     0.43     1.17       2.71  
qwen3-4b-a30-decode-b8     attention           72         72     4.49     2.64       0.59  BELOW_ESTIMATE
qwen3-4b-a30-decode-b8     comm                72          0     0.00     0.00          -  
qwen3-4b-a30-decode-b8     gemm               145        145    10.95    10.53       0.96  
qwen3-4b-a30-decode-b8     other              331        331     0.39     1.01       2.60  
  BELOW_ESTIMATE: measured below 90% of the estimate: bytes, routing or ceiling overstated for that class
  COUNT_DRIFT: measured calls per step differ from the model's by more than 10%: the declared kernel structure (fusions, kernels per layer, which class a kernel lands in) does not match this measurement

stack: cases run on another engine or device than the model's kernel counts were calibrated on
  glm53-cold8k-prefill: kernel counts of glm53 were calibrated on vLLM 0.33 on mi308x; this case ran vLLM 0.34 on mi308x: read call counts and the small-kernel class with care

throughput cases: closed-loop output tok/s predicted from calibration cases (named per case), error = predicted / measured - 1
case                                     cell             C yield | measured predicted   error  at est | TPOT p50    interval  tier
dsv41-tput-8k-50k-100k-c8                hot50k-c8        8  3.92 |    614.0     633.9   +3.2%   +7.8% |     11.4    8.8-14.5  calibrated
dsv41-tput-8k-50k-100k-c8                hot100k-c8       8  3.68 |    505.5     488.1   -3.4%   +2.4% |     13.5    9.5-18.5  calibrated
glm53-tput-8k-50k-100k-c7-c10            cold8k-c7        7  3.48 |    278.8     294.4   +5.6%  +28.7% |     20.6   12.0-26.3  calibrated
glm53-tput-8k-50k-100k-c7-c10            cold8k-c8        8  3.48 |    312.0     307.3   -1.5%  +21.9% |     22.4   12.8-28.9  calibrated
glm53-tput-8k-50k-100k-c7-c10            cold8k-c9        9  3.48 |    285.4     319.4  +11.9%  +39.5% |     26.7   13.4-31.5  calibrated  (known outlier)
glm53-tput-8k-50k-100k-c7-c10            cold8k-c10      10  3.48 |    324.6     330.1   +1.7%  +27.5% |     25.4   14.1-33.9  calibrated
glm53-tput-8k-50k-100k-c7-c10            hot50k-c7        7  3.48 |    311.0     334.3   +7.5%  +24.2% |     19.8   13.3-23.6  calibrated
glm53-tput-8k-50k-100k-c7-c10            hot50k-c8        8  3.47 |    346.7     350.8   +1.2%  +18.5% |     20.7   14.2-25.8  calibrated
glm53-tput-8k-50k-100k-c7-c10            hot50k-c9        9  3.48 |    320.6     366.9  +14.4%  +34.8% |     24.5   15.0-27.9  calibrated  (known outlier)
glm53-tput-8k-50k-100k-c7-c10            hot50k-c10      10  3.48 |    365.1     381.4   +4.5%  +23.6% |     23.3   15.8-29.9  calibrated
glm53-tput-8k-50k-100k-c7-c10            hot100k-c7       7  3.48 |    211.8     231.3   +9.2%  +34.1% |     27.6   14.8-33.4  calibrated
glm53-tput-8k-50k-100k-c7-c10            hot100k-c8       8  3.48 |    232.1     239.9   +3.4%  +28.7% |     29.9   15.9-37.0  calibrated
glm53-tput-8k-50k-100k-c7-c10            hot100k-c9       9  3.48 |    215.4     247.3  +14.8%  +43.8% |     35.9   16.9-40.6  calibrated  (known outlier)
glm53-tput-8k-50k-100k-c7-c10            hot100k-c10     10  3.48 |    234.9     253.6   +8.0%  +35.9% |     35.8   17.9-44.1  calibrated
glm53-tput-8k-50k-100k-c8-fixed-yield-a  cold8k-c8        8  3.48 |    314.9     307.3   -2.4%  +20.7% |     20.8   12.8-28.9  calibrated
glm53-tput-8k-50k-100k-c8-fixed-yield-a  hot50k-c8        8  3.47 |    348.4     350.7   +0.7%  +17.9% |     20.6   14.2-25.8  calibrated
glm53-tput-8k-50k-100k-c8-fixed-yield-a  hot100k-c8       8  3.48 |    232.0     240.1   +3.5%  +28.9% |     29.9   15.9-37.0  calibrated
glm53-tput-8k-50k-100k-c8-fixed-yield-b  cold8k-c8        8  3.48 |    314.8     307.3   -2.4%  +20.8% |     20.9   12.8-28.9  calibrated
glm53-tput-8k-50k-100k-c8-fixed-yield-b  hot50k-c8        8  3.47 |    349.4     350.7   +0.4%  +17.6% |     20.5   14.2-25.8  calibrated
glm53-tput-8k-50k-100k-c8-fixed-yield-b  hot100k-c8       8  3.48 |    232.5     240.1   +3.3%  +28.6% |     29.7   15.9-37.0  calibrated
glm53-tput-8k-50k-100k-c8-node1          cold8k-c8        8  5.53 |    385.3     388.7   +0.9%  +30.8% |     16.2    8.0-22.5  calibrated
glm53-tput-8k-50k-100k-c8-node1          hot50k-c8        8  4.66 |    408.1     428.7   +5.1%  +26.2% |     14.4   10.6-21.0  calibrated
glm53-tput-8k-50k-100k-c8-node1          hot100k-c8       8  4.84 |    256.8     283.5  +10.4%  +42.1% |     23.1   11.4-30.9  calibrated
glm53-tput-8k-50k-100k-c8-node2          cold8k-c8        8  5.43 |    384.9     385.6   +0.2%  +29.7% |     15.2    8.2-22.7  calibrated
glm53-tput-8k-50k-100k-c8-node2          hot50k-c8        8  5.01 |    441.8     449.5   +1.8%  +23.0% |     14.3    9.8-19.9  calibrated
glm53-tput-8k-50k-100k-c8-node2          hot100k-c8       8  4.99 |    260.5     287.4  +10.3%  +42.5% |     23.2   11.1-30.5  calibrated
glm53-tput-8k-50k-100k-c8-node3          cold8k-c8        8  5.50 |    386.0     387.8   +0.5%  +30.2% |     16.4    8.1-22.6  calibrated
glm53-tput-8k-50k-100k-c8-node3          hot50k-c8        8  4.88 |    429.4     442.0   +2.9%  +24.2% |     14.2   10.1-20.3  calibrated
glm53-tput-8k-50k-100k-c8-node3          hot100k-c8       8  4.37 |    246.8     270.1   +9.4%  +39.4% |     25.3   12.6-32.6  calibrated
glm53-tput-8k1k-a                        cold8k-c4        4  3.66 |    238.5     246.1   +3.2%  +19.2% |     14.2    9.2-17.4  calibrated
glm53-tput-8k1k-a                        cold8k-c8        8  3.41 |    297.8     304.0   +2.1%  +26.1% |     21.6   13.0-29.3  calibrated
glm53-tput-8k1k-a                        hot8k-c1         1  3.29 |    101.0      98.9   -2.1%  +15.3% |      9.4    8.6-11.7  calibrated
glm53-tput-8k1k-a                        hot8k-c4         4  3.38 |    314.6     331.6   +5.4%   +8.6% |     10.6    9.9-14.0  calibrated
glm53-tput-8k1k-a                        hot8k-c8         8  3.42 |    479.2     495.5   +3.4%  +12.8% |     14.3   13.0-18.8  calibrated
glm53-tput-8k1k-b                        cold8k-c1        1  3.69 |    100.1      97.0   -3.1%  +17.8% |      8.9    7.7-10.4  calibrated
glm53-tput-8k1k-b                        cold8k-c4        4  3.52 |    225.3     240.0   +6.5%  +22.6% |     15.2    9.5-17.9  calibrated
glm53-tput-8k1k-b                        cold8k-c8        8  3.52 |    305.5     309.4   +1.3%  +25.5% |     21.7   12.6-28.7  calibrated
glm53-tput-8k1k-b                        hot8k-c1         1  3.39 |    104.6     101.7   -2.7%  +14.6% |      9.2    8.4-11.4  calibrated
glm53-tput-8k1k-b                        hot8k-c4         4  3.48 |    328.5     341.2   +3.9%   +7.1% |     11.0    9.6-13.6  calibrated
glm53-tput-8k1k-b                        hot8k-c8         8  3.51 |    494.4     508.0   +2.7%  +12.1% |     13.9   12.7-18.3  calibrated
warning (7 cases): prefill ratio measured at a 8192-token context, this workload's is 107527
warning (7 cases): prefill ratio measured at a 8192-token context, this workload's is 53763
warning (1 case): concurrency 10 is outside the calibrated batches [1, 4, 8]: decode ratio held at the nearest one
warning (1 case): concurrency 9 is outside the calibrated batches [1, 4, 8]: decode ratio held at the nearest one
warning (2 cases): fewer than 2,048 new tokens: a TTFT-based prefill ratio includes per-request client and scheduling time and overstates prefill
warning (2 cases): prefill ratio measured at 8192 new tokens, this workload prefills 576
40 cells: median |error| 3.2%, p90 10.3%, max 14.8% (signed median +3.2%, mean +3.6%, 33/40 positive; P10..P90 -2.4%..+10.3%), 40/40 inside the tier's interval (the envelope of the bundled MI308X backtest, docs/throughput.md: not an independent test for those cases); uncalibrated (at estimate) median |error| 24.2%
calibration cost: DeepSeek-V4.1-Flash (fp8_attention_mono): 2 ratios -> 2 cells, GLM-5.3: 4 ratios -> 38 cells
TPOT p50 inside the printed interval for 40/40 cells, inside the model's raw (not tier-widened) interval for 30/40
decode-calibrated tier (same decode cases, no prefill case) on 40 cells: median |error| 18.9%, error -2.3% to +36.2%
```
<!-- END GEN:validation-cli-output -->

Times are ms per verify step (decode) or per prompt (prefill). GLM-5.3 B1 appears twice: once as a client chunk gap (the case with a kernel census) and once as engine steps/s.

## Pre-registered step estimates

Two sets of step predictions were pushed with their pass lines before the measurement ([protocol](https://github.com/yuzhouo7/servedfloor/tree/main/examples/prereg/)). Neither is in the table above. Claim tallies are **not** accuracy: the 41 claims span only 15 measured cells — 15 are directional `measured ≥ roofline` checks (15/15 passed), 15 are two-sided total-time checks (12/15 passed), and 11 are trace-level class/count checks. Several two-sided passes sit inside intentionally wide bands.

<!-- BEGIN GEN:validation-prereg-table -->
| Pre-registration | Cells | Claims (roofline / two-sided / trace) | Per-cell `measured ÷ est − 1` | Median / max `\|error\|` | ≤ 10% | > 20% |
|---|---:|---|---|---:|---:|---:|
| [A30 (`qwen3-a30`)](https://github.com/yuzhouo7/servedfloor/tree/main/examples/prereg/qwen3-a30/results/) (Qwen3-1.7B + Qwen3-4B 8K/15K) | 9 | 21/22 (9/9, 8/9, 4/4) | 1.7B decode +1.3% / +5.6% / +8.8% / +22.4%; prefill +26.7% / +35.1%; 4B decode −4.0% / −2.0% / +2.8% | 5.6% / 35.1% | 6/9 | 3/9 |
| [MI308X (`qwen3-4b-mi308x`)](https://github.com/yuzhouo7/servedfloor/tree/main/examples/prereg/qwen3-4b-mi308x/results/) (Qwen3-4B, vLLM 0.34 ROCm) | 6 | 16/19 (6/6, 4/6, 6/7) | decode −24.3% / +13.8% / +15.8% / +21.5%; prefill −14.6% / +17.3% | 16.5% / 24.3% | 0/6 | 2/6 |
| **Combined** | **15** | **37/41 (15/15, 12/15, 10/11)** | — | **14.6% / 35.1%** | **6/15** | **5/15** |
<!-- END GEN:validation-prereg-table -->

- **A30**: 1.7B decode B16 missed at +22.4% against a 0.85–1.20 line; prefill at +26.7% and +35.1% passed only because the pre-registered line was wide (0.95–1.60).
- **MI308X**: every cell missed the point estimate by 13.8–24.3% (0/6 within 10%); +21.5% (decode B16) and +17.3% (prefill 8K) passed because the pre-registered lines were wide (0.90–2.40 and 0.90–2.00). Under the registered scorer, two B1 passes (`D3-B1`, `D4-B1`) and one miss (`D5-B1`) are artefacts of a scorer defect (`wvSplitK` booked as `other`); with that fixed the tally is still 16/19, but the misses move from `D2-B1`, `D5-B1`, `P2-2048` to `D2-B1` (−24.3%), `D4-B1` and `P2-2048` (−14.6%).
- Run `python3 examples/reproduce.py` to re-score all 15 timing cells directly from `results/raw/*.log` against `predictions.json` and `score.json` (the 11 trace-only claims need the optional trace tarball on the `v0.5.0` release).

## Second blind test

[Qwen3-32B at TP4 on MI308X](../examples/prereg/qwen3-32b-mi308x/results/), 20 cells: decode B1–B32 at 2,450–16,450 tokens of context and cold prefill of 1K–16K tokens. No engine had served the model on the node. The protocol, both tiers of estimates, four baselines, the measurement code and the scorer were pushed before the serving run, with one primary endpoint (collect tier: at least 16 of 20 cells within 15%, median at most 10%). It and all four secondary endpoints passed.

<!-- BEGIN GEN:validation-blind2-table -->
| Tier | Within 15% | Median / max `\|error\|` | Signed median | Decode median / max | Prefill median / max |
|---|---:|---:|---:|---:|---:|
| **collect** (primary): the node measured first | 20/20 | 3.1% / 7.7% | +2.8% | 2.6% / 7.7% | 4.2% / 6.2% |
| zero-shot: the bundled profile | 16/20 | 6.3% / 41.6% | −4.2% | 4.2% / 15.7% | 20.7% / 41.6% |
| best of four pre-registered baselines | — | 19.3% / — | — | — | — |
<!-- END GEN:validation-blind2-table -->

- **The collect tier is the way to use the tool on your own node**: run `servedfloor-collect` at the model's shapes, then estimate. Collecting took under four minutes of the node and loaded no weights.
- **The zero-shot tier passed at the line, 16 of 20.** Decode held; the 1K–4K prefills ran 21–42% below the estimate, because the bundled tables were not measured at this model's per-rank shapes.
- **Every collect-tier prefill was slower than estimated.** The collector does not measure the rate the engine's small kernels move activations at. `servedfloor diagnose --phase prefill --model … --new …` reads that rate off a profiled prefill ([guide](diagnose.md)).

## Against one-line baselines

Does the kernel-level estimate beat what one line of arithmetic gets from the same data? Each baseline below is fitted only on the step rows bundled at the pre-registration push (`4a8c669`, frozen in [`examples/prereg/baselines/insample-4a8c669.json`](../examples/prereg/baselines/insample-4a8c669.json)) and scored on the same 15 cells, against the frozen `kernel_est_ms`. `k` is the median measured ÷ roofline over the rows named; the nearest row is the bundled row on the same device and phase closest in batch (then context), its measured ÷ roofline applied to the cell's roofline; the affine baseline is a least-squares `a + b × roofline` over the rows of the same device and phase (a fixed per-step overhead plus a scaled roofline; two rows each for prefill, so a line through them). The baselines were defined on 2026-12-21, after the outcomes were known (the affine one after a review pointed out it was missing), so taking the best of them favours the baselines.

<!-- BEGIN GEN:validation-prereg-baselines -->
| Estimate (fitted on the 16 rows bundled at `4a8c669`) | Median `\|error\|` | Max | ≤ 10% | > 20% | A30 median | MI308X median | Decode median | Prefill median | Signed median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **servedfloor kernel-level estimate (frozen)** | 14.6% | 35.1% | 6/15 | 5/15 | 5.6% | 16.5% | 8.8% | 22.0% | +8.8% |
| roofline | 44.4% | 220.7% | 0/15 | 15/15 | 37.5% | 171.2% | 40.9% | 63.6% | +44.4% |
| roofline × k(device, phase) | 17.5% | 57.1% | 3/15 | 7/15 | 13.1% | 36.8% | 17.5% | 25.7% | +8.3% |
| roofline × k(device) | 14.5% | 58.2% | 5/15 | 7/15 | 9.0% | 34.4% | 11.7% | 29.0% | +3.0% |
| roofline × k(all rows) | 61.8% | 66.5% | 0/15 | 14/15 | 63.6% | 28.2% | 62.7% | 56.7% | −61.8% |
| nearest row, roofline-scaled | 16.3% | 59.1% | 5/15 | 7/15 | 9.5% | 33.0% | 14.7% | 26.6% | −0.5% |
| roofline affine(device, phase) | 12.2% | 84.0% | 5/15 | 6/15 | 8.6% | 72.6% | 12.2% | 24.2% | −7.9% |
<!-- END GEN:validation-prereg-baselines -->

- **On the pooled median a baseline wins.** The affine fit misses by 12.2% against 14.6%: on A30 its intercept stands in for the fixed per-step overhead. But 9 of the 15 cells are A30, and the same fit misses MI308X by 72.6%, so the pooled median says more about the mix of cells than about either method.
- **Per device, no baseline beats the estimate on the median.** On MI308X every row bundled at the time is a TP8 or TP4/EP4 MoE model, whose measured ÷ roofline (3–8.5×) and overheads are wrong for a TP1 dense model; every baseline's MI308X median miss is at least 1.7× the estimate's. The estimate does better there, yet 0/6 of its own MI308X cells land within 10%.
- **Where a same-family row exists, a baseline comes close.** On A30 the bundled Qwen3-4B rows give the affine fit a 7.9% median miss on decode (the estimate: 4.0%), and every baseline fitted on A30 rows is closer than the estimate on both prefill cells, which the estimate under-prices. Three of the nine A30 cells are Qwen3-4B itself at longer contexts, so A30 is the easier half for the baselines.
- None of the baselines says where the time goes; the class table does, and that is what the estimate is for.
- `python3 examples/prereg/baselines/baselines.py` prints the per-cell errors. A baseline set registered *before* the next blind test, not after, is the comparison that counts.

## Reading the class table

The total hides errors of both signs. Read the classes.

- **GEMM is below the estimate on GLM-5.3** (0.77, flag `BELOW_ESTIMATE`): cold-weight micro-benchmark GEMMs are slower than the same GEMMs in a warm graph. On the A30, exact Qwen3-4B GEMM measurements (0.9.0) sit within 4–5% of measured (0.95–0.96).
- **Small kernels are above it** (2.3–3.4×). Their count is declared in the spec, and larger batches add launches the spec does not know (A30: 295 at B1, 331 at B8, 367 at B16; piecewise counts added in 0.9.0). At B16 the A30 attention also runs half the B1 call count (36 against 72): the split-KV combine kernel is gone.
- **GLM-5.3 B1**: attention 1.66, communication 1.47, MoE 1.62, draft pass 1.79. Within attention the MLA kernels are 1.11× their estimate and the indexer's logits and top-k 3.2× their table (71 against 22 µs a layer), most of it top-k (1.3 ms in 42 calls). GEMM launches match the trace (514 vs 514) from the fusion rules alone. The other counts were calibrated on the same trace, and two classes still miss (`COUNT_DRIFT`). Attention measures 265 calls against 219: the census books 46 index-metadata kernels a step (0.25 ms) as attention, and the model has no kernel for them. The draft passes measure 239 calls against 216.
- **DeepSeek-V4.1-Flash 8K cases** use piecewise-graph bucket times, whose sum is 1.2–2.2× the full-graph step. Read them as direction only. `calls meas` is 0 because buckets have no counts. The `moe` row compares different things. Its bucket holds only the routed-expert GEMM kernels, while the table it is priced from times the whole fused-MoE call; the sort, the two activation quantisations and the finalize step are in the bucket booked under `other`. At B8 the GEMM bucket (8.1 ms, rank mean) is also about the time the declared expert bytes take at the board's full 5,325 GB/s (8.4 ms), which no kernel reaches. The routing in these cases was recorded in another run and probably overstates the distinct experts of this one. The `BELOW_ESTIMATE` flags at B4 and B8 therefore do not show that the table is high, and these rows do not validate it either.
- **A30 attention** with graph-replayed `attn_vllm_fa` (0.9.0) is 1.15× the estimate at B1 and 0.51–0.59× at B8/B16 (`BELOW_ESTIMATE`). All B8/B16 requests share one 2,000-token prefix, hitting A30's L2 cache, whereas `attn_vllm_fa` times distinct cold KV per request.

## How each number was measured

MI308X: vLLM on ROCm (0.33 for GLM-5.3, a 0.34 pre-release for DeepSeek-V4.1-Flash), one 8-GPU node, graph-mode decode with MTP5 / DSpark5. A decode step is one verify round: the target pass over 1 + 5 rows per request, plus the draft passes. Prefill is one cold prompt in 8,192-token chunks. "Hot" means the prefix is cached (8K, or 53.8K at 93% cached for `hot50k`). Cases with a `routing` block use measured distinct experts; GLM-5.3 B8 has none, so its expert bytes are uniform and overstated.

| Quantity | How | Cases |
|---|---|---|
| Engine step time | vLLM iteration counter scraped at 1 Hz over ≥ 12 s windows, no profiler; 1000 ÷ steps/s, median of 4 windows | `glm53-hot8k-b*-stepfit` |
| Client chunk gap | Median gap between streamed chunks of one request | `glm53-hot8k-b1-census` |
| Device events in graph replay | Max over 4 ranks, median of 2,077 B8 steps, minus the in-graph routing copy | `dsv41-hot50k-b8-fp8attn` |
| Full-graph device step | Rank-0 device time of the full graph | `dsv41-8k-b*` |
| Profiled kernel durations | Per-kernel durations from one profiler window, per step, mapped to classes. Only durations are used: with the profiler on, the engine ran at about 3% of its normal step rate | class rows of `glm53-hot8k-b1-census` |
| Piecewise bucket times | Per-bucket means over ranks from a piecewise-graph run | class rows of `dsv41-8k-b*` |
| Client time to first token | One cold 131,072-token prompt, empty prefix cache, median of two waves | `glm53-cold128k-prefill` |

A30: Qwen/Qwen3-4B at revision `1cfa9a72`, vLLM 0.16, torch 2.9.1+cu128, TP1, CUDA graphs, FlashAttention, prefix caching on, cascade attention off, `gpu-memory-utilization` 0.5. The A30 is a 24 GB partition shared with an idle vLLM service. Profile `a30`: read 875 GB/s of 933, BF16 peak 119 TFLOP/s, no FP8, no collectives.

| Quantity | How | Cases |
|---|---|---|
| Engine step time | Iteration counter at 5 Hz while all B requests decode (8–13 s windows), median of 5 waves (spread < 0.5%). All requests share one 2,000-token prompt and generate 900 tokens; `ctx` is taken at the window midpoint | `qwen3-4b-a30-decode-b*` |
| Kernel durations | One step from a separate profiler window (median of about 58). At B1 the kernels sum to 12.54 ms (exact 12.5384 ms) against a 12.55 ms step: no host gaps | class rows, spec `[kernels]` counts |
| Client time to first token | One unique prompt, 7 sequential requests, median | `qwen3-4b-a30-prefill-*` |

Cascade attention is off because the model reads every request's KV. With it on, vLLM reads a shared prefix once from B8 upwards: B8 was 10% slower and B16 7% faster than with it off.

## Not modelled

- Activation traffic beyond a declared floor, and load imbalance between experts or ranks.
- Measured MoE and attention rates outside the profile's shapes. DeepSeek-V4.1-Flash's `fp8_attention_mono` decode uses 3 trace-measured `attn_fused_mla_fp8` rows; its `bf16_attention` / non-mono packed sparse attention and FP8 indexer remain analytical.
- Anything between steps: scheduler, CPU, sampling outside the graph, host copies. A step is one verify round, not one token; use `yield` to convert.
- Overlap between kernels or streams: kernels are summed.
- Other software versions: a profile is one node and one stack, and each spec's kernel counts come from one trace.
- Work split differently from the stack the spec describes. In GLM-5.3 the sparse-attention indexer is replicated: every rank scores every new token against every cached key. At long context that term dominates prefill (211.6 of the 262.4 s roofline for a cold 971,000-token prompt at TP8). A stack that splits the indexer's queries across ranks does an eighth of that work per rank, so its measured time can sit below this bound. Price such a stack with `prefill --prefill-q-split`, which has each rank score ceil(chunk ÷ TP) of the chunk's queries, or with a spec that sets `prefill_q_split` ([model-spec.md](model-spec.md)).

## Per-model outputs

These use uniform routing, so the GLM-5.3 B1 estimate is 27.9 ms here against 26.2 ms with measured routing. DeepSeek-V4.1-Flash books its attention projections under `attn` and its router and shared experts under `other`, so its `gemm` column is zero. `--scenario` picks `fp8_attention` (default), `fp8_attention_mono` (used by `hot50k`: the five attention projections folded into the attention kernels, one all-reduce per target layer) or `bf16_attention` (used by the 8K cases); see [model-spec.md](model-spec.md#bundled-models).

<!-- BEGIN GEN:validation-per-model-outputs -->
```bash
servedfloor decode --model glm53 --device mi308x --tp 8 --rows 6 --batch 1 4 8 --ctx 8192
```

```text
GLM-5.3  params 753.3B, active 40.9B (excl. lookup/unread 1.0B), checkpoint 755.6 GB
 TP/EP   B rows     ctx  GB/rank  kv GB  mem ms  cmp ms    bind tok/s at bound  AR ms +AR at bound
  8/1    1    6    8192    22.71   0.60    4.61    0.29  memory           1301   1.54          976
  8/1    4    6    8192    57.98   2.40   11.77    1.15  memory           2038   1.76         1773
  8/1    8    6    8192    83.75   4.81   17.01    2.30  memory           2822   2.07         2516
kernel-level estimate = sum over kernels of max(bytes/read, FLOPs/peak, measured kernel time); an estimate, not a bound (micro-benchmark GEMM times can exceed in-graph ones):
 TP/EP   B rows     ctx | roofline ms kernel est ms tok/s at est tok/s/GPU |   gemm    moe   attn   comm  other  draft  (ms per step, per rank)
  8/1    1    6    8192 |        4.61         27.91          215      26.9 |  11.04   8.47   2.17   1.46   1.97   2.80
  8/1    4    6    8192 |       11.77         38.29          627      78.4 |  11.02  17.29   3.17   1.68   1.97   3.15
  8/1    8    6    8192 |       17.01         48.35          993     124.1 |  12.24  24.05   4.59   1.97   1.97   3.53
  gemm priced from: measured table (measured)
  moe priced from: measured table (measured)
  attention priced from: measured table (extrapolated), measured table (measured)
device mi308x: read 4924 GB/s (read rate from an extra measurement record; micro-benchmark 3124 GB/s); peaks bf16 202.69 TF, fp8 383.3 TF; all-reduce: measured engine all-reduce
```

```bash
servedfloor decode --model dsv41 --device mi308x --tp 4 --ep 4 --rows 6 --batch 1 4 8 --ctx 8192
```

```text
DeepSeek-V4.1-Flash scenario=fp8_attention  params 763.2B, active 17.1B (excl. lookup/unread 197.8B), checkpoint 510.3 GB
 TP/EP   B rows     ctx  GB/rank  kv GB  mem ms  cmp ms    bind tok/s at bound  AR ms +AR at bound
  4/4    1    6    8192    16.61   0.02    3.37    0.20  memory           1778   0.58         1516
  4/4    4    6    8192    48.12   0.10    9.77    0.79  memory           2456   0.77         2276
  4/4    8    6    8192    78.33   0.19   15.91    1.58  memory           3018   0.98         2842
kernel-level estimate = sum over kernels of max(bytes/read, FLOPs/peak, measured kernel time); an estimate, not a bound (micro-benchmark GEMM times can exceed in-graph ones):
 TP/EP   B rows     ctx | roofline ms kernel est ms tok/s at est tok/s/GPU |   gemm    moe   attn   comm  other  draft  (ms per step, per rank)
  4/4    1    6    8192 |        3.37         16.72          359      89.7 |   0.00   4.83   6.54   0.54   3.53   1.27
  4/4    4    6    8192 |        9.77         25.39          945     236.3 |   0.00  12.94   6.62   0.72   3.54   1.57
  4/4    8    6    8192 |       15.91         34.29         1400     350.0 |   0.00  21.15   6.72   0.92   3.63   1.87
  gemm priced from: measured table (measured), measured table (nearest-shape)
  moe priced from: measured table (measured)
  attention priced from: analytical (no measured table in this device / spec)
device mi308x: read 4924 GB/s (read rate from an extra measurement record; micro-benchmark 3124 GB/s); peaks bf16 202.69 TF, fp8 383.3 TF; all-reduce: measured engine all-reduce
```

```bash
servedfloor prefill --model glm53 --device mi308x --tp 8 --new 8192 131072
```

```text
GLM-5.3  TP8/EP1  chunk 8192
  cached      new chunks | roofline s kernel est s  in tok/s | 1st chunk ms last chunk ms last bind gemm/measured
       0     8192      1 |       0.35         0.95      8648 |        947.2         947.2   compute          1.00
       0   131072     16 |       9.53        19.28      6798 |        947.2        1456.4   compute          1.00
last chunk by class (ms): attention 554.3, comm 97.8, draft 43.8, gemm 427.4, moe 271.4, other 61.8
last chunk moe, target and draft, priced from (ms): measured table 275.0
all-reduce: measured engine all-reduce (extrapolated)
kernel est = sum over kernels of max(bytes/read, FLOPs/peak, measured kernel time); attention FLOPs are causal over cached + chunk/2 keys; an estimate, not a bound
```

```bash
servedfloor prefill --model dsv41 --device mi308x --tp 4 --ep 4 --new 8192 131072
```

```text
DeepSeek-V4.1-Flash scenario=fp8_attention  TP4/EP4  chunk 8192
  cached      new chunks | roofline s kernel est s  in tok/s | 1st chunk ms last chunk ms last bind gemm/measured
       0     8192      1 |       0.25         0.61     13531 |        605.4         605.4   compute          0.80
       0   131072     16 |       5.21        10.89     12041 |        605.4         754.5   compute          0.80
last chunk by class (ms): attention 324.4, comm 93.4, draft 37.4, moe 218.5, other 80.8
last chunk moe, target and draft, priced from (ms): measured table 225.8
all-reduce: measured engine all-reduce (extrapolated)
kernel est = sum over kernels of max(bytes/read, FLOPs/peak, measured kernel time); attention FLOPs are causal over cached + chunk/2 keys; an estimate, not a bound
```
<!-- END GEN:validation-per-model-outputs -->
