# Throughput: `servedfloor throughput`

Output tokens per second, mean end-to-end time and a TPOT interval for a closed-loop, fixed-shape workload: C requests always in flight, each with the same input (of which `--cached` tokens hit the prefix cache) and exactly `--output` output tokens. Ratios measured on your stack turn the kernel-level estimate into a serving rate. Without calibration the number is not a prediction.

```bash
servedfloor throughput --model glm53 --device mi308x --tp 8 --rows 6 --yield 3.5 \
    --concurrency 1 4 8 --input 8192 --output 1024 \
    --calibrate examples/validation/glm53-hot8k-b{1,4,8}-stepfit.json examples/validation/glm53-cold8k-prefill.json
```

<!-- BEGIN GEN:throughput-cli-example -->
```text
GLM-5.3 on mi308x  TP8/EP1  rows 6  closed loop: input 8192 (cached 0), output 1024, chunk 8192, yield 3.5
calibrated_profile: GLM-5.3 (counts calibrated on vLLM 0.33 on mi308x)
calibration: calibrated - decode ratio per batch + prefill ratio, measured on this stack
  decode                 glm53-hot8k-b1-stepfit             ratio 1.173 at B1
  decode                 glm53-hot8k-b4-stepfit             ratio 1.007 at B4
  decode                 glm53-hot8k-b8-stepfit             ratio 1.056 at B8
  prefill                glm53-cold8k-prefill               ratio 1.568
  calibration cost: 4 measurement(s) -> 3 cell(s)
   C |        output tok/s (±15%)  per req   E2E s       TPOT ms  prefill | k_dec  k_pf  dec ms  mix ms
   1 |                79-106 (93)     92.6    11.1   8.1-11.0         13% |  1.17  1.57    27.9   947.2
   4 |              203-275 (239)     59.8    17.1   9.6-18.0         35% |  1.01  1.57    38.3   951.4
   8 |              262-355 (308)     38.6    26.6  12.7-28.8         45% |  1.06  1.57    48.4   954.4
tiers (point tok/s, zero-shot | decode-only | calibrated): C1: 112 | 96 | 93; C4: 275 | 273 | 239; C8: 382 | 362 | 308
note: at least one calibration ratio has n=1; repeat k_dec and k_pf 2-3 times to measure spread
closed loop, fixed lengths, every request decodes to the full output; no queueing, arrivals or variable lengths. TPOT: decode-only to fully interleaved with other requests' prefill.
interval: [0.85P, 1.15P] around point P (equiv. P/M - 1 in -13.04% to +17.65%); type=empirical_backtest_envelope, source=bundled MI308X backtest (docs/throughput.md), n=40, bias=none applied (prior backtest median +3.2%), not a confidence interval. Asymmetric empirical rate band around point P (n=40): P10..P90 [0.91P, 1.02P], min..max [0.87P, 1.04P]. Empirical P/M-1 quantiles (n=40): P10 -2.4%, P50 +3.2%, P90 +10.3%, max +14.8%. Bundled backtest (33/40 positive, signed median +3.2%, mean +3.6%) and independent node2 (20/20, median +5.2%: MTP +7.2%, no-spec +4.4%) both leaned high.
```
<!-- END GEN:throughput-cli-example -->

The bundled cells of this shape on that stack at a yield of about 3.5 measured 100 tok/s at C1, 225–239 at C4 and 298–315 at C8.

## Model

Per completed request, the engine prefills it in `n` chunks shared with the C − 1 requests that are decoding, then runs pure decode steps of C requests:

```text
R     = (output − 1) ÷ yield                     verify steps a request needs
T_mix = k_pf × estimate(prefill of the new tokens, C − 1 decode requests in each chunk)
t_dec = k_dec(C) × estimate(decode step, batch C, context = input + output ÷ 2)
D     = max(0, (R − n(C − 1)) ÷ C)               pure decode steps per completed request
tok/s = output ÷ (T_mix + D × t_dec)             E2E = C × output ÷ tok/s
TPOT  from t_dec ÷ yield (no prefill lands in a request's decode) to every other request's prefill landing in it,
      widened by the tier's interval
```

- **`yield`** is output tokens per request per verify step: 1 + accepted ÷ drafts from the engine's speculative-decoding counters, or 1 without speculative decoding. It is required with `--rows` > 1: servedfloor does not guess acceptance. `--yield-range LO HI` widens both the tok/s and TPOT intervals and emits a `by_yield` table; `--yield-grid Y1 Y2 ...` evaluates an explicit list of yields.
- **`k_dec(B)`** = measured decode step ÷ estimate at batch B, from decode cases (`--calibrate`, [format](validation-case.md)) or `--decode-ratio B:K` (repeat the same `B` to report and propagate calibration spread). It is interpolated linearly between calibrated batches and held at the nearest one outside them, with a warning. Like the prediction, it is computed with uniform routing.
- **`k_pf`** = measured time to first token ÷ prefill estimate, from a C1 prefill case or `--prefill-ratio K` (repeat the flag to report and propagate calibration spread). Repeat both `k_dec` and `k_pf` 2–3 times where possible; when any ratio has `n = 1`, the CLI notes that repeatability spread is unmeasured.
- **`--bias B`** applies an optional **prior-fitted** signed median error (`P/M − 1`) from earlier runs (`P_adj = P / (1 + B)`) and prints it beside the raw estimate. Never tune `B` on the scoring set.
- **`--bench c=8,input=8192,cached=0,output=1024,yield=3.5,tok_s=300`** uses one measured benchmark cell. With decode ratios it fits `k_pf`, and is refused when prefill is under 20% of that cell's engine time, where the fit is meaningless. Without them it fits one ratio for both phases. Further cells are reported as not used; two cells of the same shape are refused (give their mean).
- **`--replay`** and **`--indexer-tables`** pass through the corresponding `prefill` flags (SWA bounded replay and measured prefill indexer/top-k/gather tables) when pricing prefill chunks inside a throughput workload.
- `yield` must lie between 1 and `--rows`. A prediction where other requests' prefills cover a request's whole decode (very long input, short output) is flagged as prefill-bound and unvalidated.

Prefill matters even for decode-heavy shapes: at 8K in / 1K out it is 13–45% of engine time at C1–C8 in the output above, so a decode-only rate overstates the client rate.

## Calibration tiers

| Tier | Ratios | Interval printed |
|---|---|---|
| `calibrated` | `k_dec` per batch and `k_pf`, measured on this stack | ±15% |
| `bench-calibrated` | one ratio from one benchmark cell | ±30% |
| `decode-calibrated` | `k_dec` only; prefill priced with it | −30% / +20%, and a warning when prefill is over 10% of engine time |
| `uncalibrated` | none | none: "at-estimate throughput, not a prediction"; the bundled benchmarks measured 0.70–0.98× of it |

The bands are the envelope of the backtest below and were fitted to those same cells (max error 14.9% when the band was set in 0.4.0, 13.2% in 0.6.0–0.7.0, 14.1% in 0.8.0 after linear all-reduce extrapolation above 64 MiB, 14.2% in 0.9.0 after per-row sparse MLA flattening, 14.1% in 0.10.0 after op-aware streaming read bandwidth and DSV4.1 monokernel/engram fixes). They are not a confidence interval and hold only for a stack like the one measured. Note the denominator difference: a symmetric `±15%` interval is `[0.85P, 1.15P]` around the point prediction `P`, while backtest and independent error are reported as `P ÷ M − 1`, so `M ∈ [0.85P, 1.15P]` corresponds to `P ÷ M − 1` from `−13.04%` (`1/1.15 − 1`) to `+17.65%` (`1/0.85 − 1`). Calibration cases must match the model, scenario and device; a mismatch is refused. Measure them on the same engine version, kernels and node type as the workload.

## Backtest

`servedfloor validate` scores every `"kind": "throughput"` case in [`examples/validation/`](../examples/validation/). Each names the decode and prefill cases it is calibrated from. A case never calibrates from its own cells: cells listed in `calibrate_cells` fit a ratio and are not scored.

Calibration and scored cells can still share a session. The GLM-5.3 prefill ratio is the first cell of the `glm53-tput-8k1k-a` session, which with its `-b` arm supplies 11 scored cells. The two DeepSeek-V4.1-Flash cells take their prefill ratio from their own session's cold 8K cell. The 27 GLM-5.3 cells from the other sessions give median 3.4% and max 14.8%; the 11 same-session cells 3.1% and 6.5%.

The decode ratios come from the GLM-5.3 step-rate cases (an earlier vLLM release) and the prefill ratio from one C1 TTFT. The throughput cells are client benchmarks of a later release on several nodes of the same type: nine arms from seven benchmark sessions (`-a` / `-b` pairs are two arms of one session).

<!-- BEGIN GEN:throughput-backtest-table -->
| Cells (MI308X, closed loop, 1,024 out) | n | Median \|error\| | Max \|error\| | Signed median | Uncalibrated error |
|---|---:|---:|---:|---:|---|
| GLM-5.3 TP8 MTP5, all | 38 | 3.2% | 14.8% | +3.2% | +7% to +44% |
| cold 8K, C1–C10 | 14 | 2.2% | 11.9% | +1.1% | +18% to +39% |
| hot 8K (93% cached), C1–C8 | 6 | 3.1% | 5.4% | +3.1% | +7% to +15% |
| hot 50K (93% cached), C7–C10 | 9 | 2.9% | 14.4% | +2.9% | +18% to +35% |
| hot 100K (93% cached), C7–C10 | 9 | 9.2% | 14.8% | +9.2% | +29% to +44% |
| DeepSeek-V4.1-Flash TP4/EP4, hot 50K / 100K, C8 | 2 | 3.3% | 3.4% | −0.1% | +2% to +8% |
<!-- END GEN:throughput-backtest-table -->

- All 40 cells fall inside the ±15% interval, which was set from them (in-sample interpolation, not a generalisation test); 33 of the 38 GLM cells are within 10%. Errors lean high: 33 of 40 are positive, signed median +3.2%, mean +3.6% (in 0.7.0: 29 of 40 positive, mean +2.8%; in 0.8.0: 32 of 40 positive, mean +3.3%; before the small kernels' activation rate: signed median +2.6%, mean +3.4%). Without the three C9 cells the GLM maximum is 10.4%. Those are flagged `known_outlier`: the engine ran C9 at a mean decode batch of 7.9, no higher than at C8, and C9 was slower than C8. The cause was not found.
- Independent cells, predicted before they were measured on another node from 4 calibration cases per boot ([examples/independent/glm53-mi308x-8k1k](../examples/independent/glm53-mi308x-8k1k/)): 20 GLM-5.3 8K / 1K cells, C1–C8, with and without MTP, all inside `[0.85P, 1.15P]`, median `P/M − 1` = 5.2%, max 17.4% (fits inside `+17.65%` above; tightest cell `no-spec cold C6` is 194.0 vs lower bound 193.6 tok/s, 0.4 tok/s / 0.2% inside the edge), **every prediction high** (roughly +5% optimistic bias on one same-day, two-boot run on `node2`). The workload shape is one the backtest already has (11 cells); node, day, engine path, calibration set, C2 / C6 and the no-speculation boot are new. Run `python3 examples/reproduce.py` to verify all 20 cells offline.
- Hot 100K runs about 8–9% high (signed median +8.5%): its prefill ratio was measured on a cold 8K prompt. The command warns when the prefill context differs from the calibration's by more than 4×.
- Real acceptance (20 cells, yield 3.3–5.5) and acceptance fixed at 3.48 by the engine (18 cells) give similar errors: median 3.0% and 3.4%.
- The measured TPOT median is inside the model's raw interval for 30 of 40 cells and inside the printed (tier-widened) interval for all 40.
- Other tiers on the same cells (`validate` prints the decode-only line): `decode-calibrated` median 18.9%, error −2.3% to +36.2% (high on GLM-5.3, whose prefill is relatively slower than its decode; low on DeepSeek-V4.1-Flash); `bench-calibrated`, one GLM cell predicting every other GLM cell (1,406 pairs), median 8.2%, p90 18.5%, max 37.2%, 99.3% within ±30% and every pair within one benchmark session within ±22% (max 21.6%).
- Ratios measured on one stack do not carry to another. See [negative-results.md](negative-results.md) for the reproducible stock-on-tuned `node2` negative transfer plus the two unbundled historical runs (21–29% low on an earlier differently tuned GLM-5.3 stack, and ~1/3 of at-estimate on DeepSeek-V4.1-Flash TP8).

### Leave-one-session-out (LOSO)

Run `servedfloor validate --loso` to hold out each whole session (pairing `-a`/`-b` arms together, and excluding `glm53-cold8k-prefill` when `glm53-8k1k` is held out). `k_dec` comes from the external decode stepfit cases; `k_pf`, the asymmetric band, and the median bias are fitted strictly on the training folds (without filtering `known_outlier`). Unlike the shipped `calibrated` tier, which takes `k_pf` from one cold-TTFT prefill case, LOSO takes `k_pf` as the median of ratios solved from the training sessions' cold throughput cells (those whose prefill share is at least 20%) plus the shipped cold-TTFT case when its session is not the one held out (5 of 6 folds), so it scores a stronger calibration than a single-TTFT user gets. All 6 GLM-5.3 folds still share the same 3 external vLLM 0.33 decode stepfit cases because only one decode calibration session exists. DeepSeek-V4.1-Flash has only 1 session and is skipped rather than scored in-session. (The 9 arms correspond to 7 sessions: 6 GLM-5.3 + 1 DeepSeek-V4.1-Flash.)

<!-- BEGIN GEN:throughput-loso-table -->
| Held-out session | Arms | n | `k_pf` (donors) | Train-only asym band | Raw med / max `\|err\|` | Raw bias | In train asym band | Train-bias-adj med / bias |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `glm53-8k1k` | 2 | 11 | 1.581 (9) | `[0.87P, 1.03P]` | 2.9% / 6.2% | +2.7% | 10/11 | 2.0% / −0.3% |
| `glm53-c7-c10` | 1 | 12 | 1.586 (10) | `[0.91P, 1.03P]` | 6.1% / 14.2% | +6.1% | 9/12 | 4.5% / +4.0% |
| `glm53-c8-fixed-yield` | 2 | 6 | 1.618 (12) | `[0.88P, 1.04P]` | 1.9% / 3.8% | −0.4% | 4/6 | 3.1% / −3.1% |
| `glm53-c8-node1` | 1 | 3 | 1.612 (13) | `[0.88P, 1.04P]` | 4.0% / 8.7% | +4.0% | 3/3 | 2.7% / +1.9% |
| `glm53-c8-node2` | 1 | 3 | 1.612 (13) | `[0.88P, 1.04P]` | 1.4% / 8.6% | +0.6% | 3/3 | 3.4% / −1.4% |
| `glm53-c8-node3` | 1 | 3 | 1.612 (13) | `[0.88P, 1.04P]` | 1.8% / 7.8% | +1.8% | 3/3 | 3.2% / −0.3% |
| **LOSO overall (6 folds)** | **8** | **38** | — | — | **3.1% / 14.2%** | **+2.3%** | **32/38** | **3.1% / −0.3%** |
| `dsv41-c8` *(skipped)* | 1 | 2 | — | — | — | — | — | only 1 session for DeepSeek-V4.1-Flash (fp8_attention_mono); no cross-session prefill-ratio donor |
| *Reference: in-sample GLM-5.3* | *8* | *38* | *1.568 (1)* | *`[0.85P, 1.15P]`* | *3.2% / 14.8%* | *+3.2%* | *38/38* | *—* |
<!-- END GEN:throughput-loso-table -->

### Independent `node2` set (raw vs. backtest-bias-adjusted)

<!-- BEGIN GEN:throughput-independent-table -->
Evaluated with the single bundled-backtest median bias `+3.2%` (fitted strictly on the bundled 40-cell backtest, never tuned on `node2`; note that the backtest uses the current release after post-0.7.0 linear all-reduce extrapolation above 64 MiB, whereas `node2` was originally predicted in `0.5.0`). The raw MTP (`+7.2%`) and no-spec (`+4.4%`) medians are recorded in `servedfloor/constants.py` as separate priors for the *next* blind test:

| Slice | n | Raw median (`P/M − 1`) | Raw max | Raw `M/P − 1` med / min | High | Backtest-bias-adj median `\|err\|` / bias / max |
|---|---:|---:|---:|---:|---:|---:|
| All registered (`node2`) | 20 | +5.2% | +17.4% | −4.9% / −14.8% | 20/20 | 2.3% / +1.9% / 13.8% |
| MTP (assumed yield 3.4) | 10 | +7.2% | +10.3% | −6.7% / −9.3% | 10/10 | 3.9% / +3.9% / 6.8% |
| MTP (at measured yield) | 10 | +5.9% | +11.3% | −5.6% / −10.2% | 10/10 | 2.6% / +2.6% / 7.8% |
| No-spec (yield 1) | 10 | +4.4% | +17.4% | −4.2% / −14.8% | 10/10 | 1.7% / +1.2% / 13.8% |
<!-- END GEN:throughput-independent-table -->

## Against the hardware: `servedfloor ceiling`

`throughput` predicts what a calibrated stack delivers. `ceiling` puts a measured rate next to what the hardware allows for the same workload:

```bash
servedfloor ceiling --model glm53 --device mi308x --tp 8 --rows 6 --yield 5.527 \
  --concurrency 8 --input 8192 --output 1024 --measured-tok-s 385.3
```

<!-- BEGIN GEN:throughput-ceiling-example -->
```text
GLM-5.3 on mi308x TP8/EP1, rows 6, chunk 8192

C8: 8192 in (0 cached), 1024 out, 185.1 verify steps per request at yield 5.527, measured 385.3 tok/s
  limits           read GB/s | prefill ms/req    bind | decode ms/step    bind | serial tok/s bound tok/s | % serial % bound
  board                 5325 |         290.64 compute |          15.73  memory |       1564.5      2814.2 |    24.6%   13.7%
  profile               4924 |         351.91 compute |          17.01  memory |       1373.8      2527.3 |    28.0%   15.2%
  stream                3124 |         351.91 compute |          26.80  memory |       1053.4      1651.2 |    36.6%   23.3%
  kernel estimate            |                        |                        |        503.9             |    76.5%

serial = every prefill chunk alone, then full-batch decode; bound = work no schedule of this spec and these options avoids (mixed steps share reads and overlap the phases). Collectives, host time and activations are in neither.
note: board row: 5325 GB/s nominal; compute peaks from CDNA 3 dense estimate, 80 CU at 1420 MHz: bf16 232.7, fp8 465.3 TFLOP/s
note: experts read per step assume uniform routing; real routing repeats experts and reads fewer bytes, so pass --expert-touch (measured) before calling a memory-bound row a limit
note: the index queries are priced as repeated on every rank, as this scenario declares; an engine that splits them (--prefill-q-split) does less work and has a higher bound
```
<!-- END GEN:throughput-ceiling-example -->

- **Rows.** `board` uses the board's nominal HBM bandwidth and dense TFLOP/s (the note under the table says where the compute peaks come from; MI308X's are derived from its compute units and a 1,420 MHz clock, not read from a datasheet), `profile` the rates the rest of the tool uses, `stream` the read micro-benchmark. `kernel estimate` is the uncalibrated `throughput` prediction: the sum of measured kernel times and all-reduce. A device without `board_hbm_gbps` and `board_peak_tflops` gets no `board` row, and measured rates are not limits.
- **`serial`** runs each request's prefill chunks alone, then decodes the full batch: C × prefill + (output − 1) ÷ yield × decode, each step at max(bytes ÷ read, FLOPs ÷ peak). It is the usual "theoretical throughput" of a brief, and **it is not a limit**: a step that carries both prefill and decode reads the weights once and overlaps compute-bound prefill with memory-bound decode.
- **`bound`** counts only work no schedule avoids: the larger of all FLOPs and the decode steps' reads. It bounds schedules, not implementations: the work is what the spec, scenario and options describe, at the given yield, layout and routing. An engine that does less has a higher bound, for example with prefill replay (`--replay`) or index queries split across ranks (`--prefill-q-split`); the command says when either applies. The decode context is held at the prompt length, which favours the bound.
- **Routing.** Bytes assume independent uniform routing, the most distinct experts a step is likely to read. Real tokens repeat experts, so a measured `--expert-touch` raises a memory-bound limit.
- **Reading the gap.** From `serial` to `kernel estimate` is per-kernel efficiency and all-reduce; from there to the measured rate is what kernels do not explain (host gaps, scheduling, a batch that is not always full). The gap is not a promise of savings.

## Not modelled

Open-loop arrivals, queueing and time to first token under load; variable or EOS-terminated output lengths; multi-turn prefix reuse beyond a fixed cached share; the engine running fewer requests than C (finite benchmarks ramp up and drain); preemption. For those use a serving simulator such as [Vidur](https://github.com/microsoft/vidur). The backtest is one device family, synthetic fixed-length prompts and one client harness.
