# Throughput: `servedfloor throughput`

Output tokens per second, mean end-to-end time and a TPOT interval for a closed-loop, fixed-shape workload: C requests always in flight, each with the same input (of which `--cached` tokens hit the prefix cache) and exactly `--output` output tokens. Ratios measured on your stack turn the kernel-level estimate into a serving rate. Without calibration the number is not a prediction.

```bash
servedfloor throughput --model glm53 --device mi308x --tp 8 --rows 6 --yield 3.5 \
    --concurrency 1 4 8 --input 8192 --output 1024 \
    --calibrate examples/validation/glm53-hot8k-b{1,4,8}-stepfit.json examples/validation/glm53-cold8k-prefill.json
```

```text
GLM-5.3 on mi308x  TP8/EP1  rows 6  closed loop: input 8192 (cached 0), output 1024, chunk 8192, yield 3.5
calibration: calibrated - decode ratio per batch + prefill ratio, measured on this stack
  decode                 glm53-hot8k-b1-stepfit             ratio 1.174 at B1
  decode                 glm53-hot8k-b4-stepfit             ratio 1.016 at B4
  decode                 glm53-hot8k-b8-stepfit             ratio 1.084 at B8
  prefill                glm53-cold8k-prefill               ratio 1.716
   C |        output tok/s (±15%)  per req   E2E s       TPOT ms  prefill | k_dec  k_pf  dec ms  mix ms
   1 |                79-106 (93)     92.6    11.1   8.1-11.0         13% |  1.17  1.72    27.9   865.5
   4 |              203-275 (239)     59.8    17.1   9.6-18.0         35% |  1.02  1.72    38.0   869.4
   8 |              262-355 (308)     38.6    26.6  12.7-28.8         45% |  1.08  1.72    47.2   871.9
closed loop, fixed lengths, every request decodes to the full output; no queueing, arrivals or variable lengths. TPOT: decode-only to fully interleaved with other requests' prefill.
interval: the envelope of this tier's errors on the bundled MI308X backtest (docs/throughput.md), not a confidence interval
```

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

- **`yield`** is output tokens per request per verify step: 1 + accepted ÷ drafts from the engine's speculative-decoding counters, or 1 without speculative decoding. It is required with `--rows` > 1: servedfloor does not guess acceptance. `--yield-range LO HI` widens the tok/s interval of a calibrated prediction (not TPOT).
- **`k_dec(B)`** = measured decode step ÷ estimate at batch B, from decode cases (`--calibrate`, [format](validation-case.md)) or `--decode-ratio B:K`. It is interpolated linearly between calibrated batches and held at the nearest one outside them, with a warning. Like the prediction, it is computed with uniform routing.
- **`k_pf`** = measured time to first token ÷ prefill estimate, from a C1 prefill case or `--prefill-ratio K`.
- **`--bench c=8,input=8192,cached=0,output=1024,yield=3.5,tok_s=300`** uses one measured benchmark cell. With decode ratios it fits `k_pf`, and is refused when prefill is under 20% of that cell's engine time, where the fit is meaningless. Without them it fits one ratio for both phases. Further cells are reported as not used; two cells of the same shape are refused (give their mean).
- `yield` must lie between 1 and `--rows`. A prediction where other requests' prefills cover a request's whole decode (very long input, short output) is flagged as prefill-bound and unvalidated.

Prefill matters even for decode-heavy shapes: at 8K in / 1K out it is 13–45% of engine time at C1–C8 in the output above, so a decode-only rate overstates the client rate.

## Calibration tiers

| Tier | Ratios | Interval printed |
|---|---|---|
| `calibrated` | `k_dec` per batch and `k_pf`, measured on this stack | ±15% |
| `bench-calibrated` | one ratio from one benchmark cell | ±30% |
| `decode-calibrated` | `k_dec` only; prefill priced with it | −30% / +20%, and a warning when prefill is over 10% of engine time |
| `uncalibrated` | none | none: "at-estimate throughput, not a prediction"; the bundled benchmarks measured 0.67–0.93× of it |

The bands are the envelope of the backtest below and were fitted to those same cells (max error 14.9% when the band was set in 0.4.0, 13.2% since 0.6.0). They are not a confidence interval and hold only for a stack like the one measured. Calibration cases must match the model, scenario and device; a mismatch is refused. Measure them on the same engine version, kernels and node type as the workload.

## Backtest

`servedfloor validate` scores every `"kind": "throughput"` case in [`examples/validation/`](../examples/validation/). Each names the decode and prefill cases it is calibrated from. A case never calibrates from its own cells: cells listed in `calibrate_cells` fit a ratio and are not scored.

Calibration and scored cells can still share a session. The GLM-5.3 prefill ratio is the first cell of the `glm53-tput-8k1k-a` session, which with its `-b` arm supplies 11 scored cells. The two DeepSeek-V4.1-Flash cells take their prefill ratio from their own session's cold 8K cell. The 27 GLM-5.3 cells from the other sessions give median 2.4% and max 13.2%; the 11 same-session cells 2.9% and 6.5%.

The decode ratios come from the GLM-5.3 step-rate cases (an earlier vLLM release) and the prefill ratio from one C1 TTFT. The throughput cells are client benchmarks of a later release on several nodes of the same type: nine arms from seven benchmark sessions (`-a` / `-b` pairs are two arms of one session).

| Cells (MI308X, closed loop, 1,024 out) | n | Median \|error\| | Max \|error\| | Uncalibrated error |
|---|---|---|---|---|
| GLM-5.3 TP8 MTP5, all | 38 | 2.6% | 13.2% | +8% to +49% |
| cold 8K, C1–C10 | 14 | 2.2% | 12.0% | +19% to +47% |
| hot 8K (93% cached), C1–C8 | 6 | 2.8% | 4.9% | +8% to +16% |
| hot 50K (93% cached), C7–C10 | 9 | 1.2% | 12.7% | +21% to +39% |
| hot 100K (93% cached), C7–C10 | 9 | 7.7% | 13.2% | +33% to +49% |
| DeepSeek-V4.1-Flash TP4/EP4, hot 50K / 100K, C8 | 2 | 3.1% | 4.4% | +27% to +38% |

- All 40 cells fall inside the ±15% interval, which was set from them; 35 of the 38 GLM cells are within 10%. Errors lean high: 29 of 40 are positive, mean +2.8%. Without the three C9 cells the GLM maximum is 8.6%. Those are flagged `known_outlier`: the engine ran C9 at a mean decode batch of 7.9, no higher than at C8, and C9 was slower than C8. The cause was not found.
- Independent cells, predicted before they were measured on another node from 8 calibration cases ([examples/independent/glm53-mi308x-8k1k](../examples/independent/glm53-mi308x-8k1k/)): 20 GLM-5.3 8K / 1K cells, C1–C8, with and without MTP, all inside the band, median error 5.2%, max 17.4%, every prediction high. The workload shape is one the backtest already has (11 cells); node, day, engine path, calibration set, C2 / C6 and the no-speculation boot are new.
- Hot 100K runs about 8% high: its prefill ratio was measured on a cold 8K prompt. The command warns when the prefill context differs from the calibration's by more than 4×.
- Real acceptance (20 cells, yield 3.3–5.5) and acceptance fixed at 3.48 by the engine (18 cells) give similar errors: median 2.8% and 2.4%.
- The measured TPOT median is inside the model's raw interval for 30 of 40 cells and inside the printed (tier-widened) interval for all 40.
- Other tiers on the same cells (`validate` prints the decode-only line): `decode-calibrated` median 20.4%, error −8.4% to +37.9% (high on GLM-5.3, whose prefill is relatively slower than its decode; low on DeepSeek-V4.1-Flash); `bench-calibrated`, one GLM cell predicting every other GLM cell (1,406 pairs), median 8.6%, p90 19.6%, max 38.2%, 99.1% within ±30% and every pair within one benchmark session within ±23%.
- Ratios measured on one stack do not carry to another. In runs not bundled here, these GLM-5.3 ratios applied to a differently tuned GLM-5.3 stack were 21–29% low, and a DeepSeek-V4.1-Flash TP8 stack measured about a third of its at-estimate rate.

## Not modelled

Open-loop arrivals, queueing and time to first token under load; variable or EOS-terminated output lengths; multi-turn prefix reuse beyond a fixed cached share; the engine running fewer requests than C (finite benchmarks ramp up and drain); preemption. For those use a serving simulator such as [Vidur](https://github.com/microsoft/vidur). The backtest is one device family, synthetic fixed-length prompts and one client harness.
