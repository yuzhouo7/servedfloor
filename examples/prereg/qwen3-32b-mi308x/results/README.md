# qwen3-32b-mi308x: results

**The primary endpoint passes: on the collect tier 20 of 20 cells are within 15% (16 were needed), with a median error of 3.1% (10% was the line).** All four secondary endpoints pass. Every cell is conclusive, and the scorer reports no run problem.

The bundle was frozen in `f733733` and pushed with `bc4c506`; GitHub's CI run for that push was created at 2026-12-22T02:13:39Z. The serving card ran the same day from 11:02:56Z to 11:36:07Z (`raw/receipt.json`), on the GPUs the collect card had measured. Nothing in `..` changed after the push. `score.json` is the frozen scorer's output with its tree check on.

| Endpoint | Verdict | Result |
|---|---|---|
| **Primary**: collect tier | **PASS** | 20/20 within 15%, median 3.1%, largest 7.7% |
| S1: zero-shot tier, same rule | PASS | 16/20 within 15% (exactly the line), median 6.3%, largest 41.6% |
| S2: collect tier against the four baselines | PASS | 3.1% against 19.3% for the best baseline (nearest row scaled by roofline) |
| S3: by phase | PASS | decode 15/15, median 2.6%; prefill 5/5, median 4.2% |
| S4: roofline is a lower bound | PASS | no cell below it |

## Cells

Error is `measured / estimate − 1`.

| Cell | Measured ms | Collect ms | Error | Zero-shot ms | Error |
|---|---:|---:|---:|---:|---:|
| decode B1, ctx 2,450 | 8.20 | 8.39 | −2.3% | 8.33 | −1.6% |
| decode B2, ctx 2,450 | 9.15 | 8.90 | +2.8% | 9.16 | −0.1% |
| decode B4, ctx 2,450 | 11.41 | 10.59 | +7.7% | 11.90 | −4.2% |
| decode B8, ctx 2,450 | 12.52 | 12.32 | +1.7% | 14.04 | −10.8% |
| decode B16, ctx 2,450 | 12.51 | 13.28 | −5.8% | 14.83 | −15.7% |
| decode B32, ctx 2,450 | 15.64 | 15.64 | +0.0% | 16.48 | −5.1% |
| decode B1, ctx 8,450 | 8.53 | 8.50 | +0.4% | 8.44 | +1.0% |
| decode B2, ctx 8,450 | 9.40 | 9.14 | +2.9% | 9.43 | −0.3% |
| decode B4, ctx 8,450 | 11.85 | 11.12 | +6.5% | 12.37 | −4.2% |
| decode B8, ctx 8,450 | 13.66 | 13.31 | +2.6% | 14.85 | −8.0% |
| decode B16, ctx 8,450 | 14.82 | 15.07 | −1.7% | 16.67 | −11.1% |
| decode B32, ctx 8,450 | 20.07 | 19.42 | +3.3% | 20.25 | −0.9% |
| decode B1, ctx 16,450 | 8.68 | 8.79 | −1.2% | 8.69 | −0.1% |
| decode B4, ctx 16,450 | 12.61 | 11.77 | +7.1% | 12.84 | −1.8% |
| decode B16, ctx 16,450 | 17.69 | 17.39 | +1.7% | 19.16 | −7.7% |
| prefill 1,024 | 145.7 | 137.2 | +6.2% | 249.7 | −41.6% |
| prefill 2,048 | 261.5 | 246.8 | +5.9% | 354.5 | −26.2% |
| prefill 4,096 | 544.4 | 523.4 | +4.0% | 686.4 | −20.7% |
| prefill 8,192 | 1840.7 | 1777.4 | +3.6% | 1701.9 | +8.2% |
| prefill 16,384 | 4454.2 | 4272.8 | +4.2% | 4138.4 | +7.6% |

## What it shows

- **Measuring the node is what buys the accuracy.** The zero-shot tier prices the same model from tables measured at other shapes. It holds on decode (14 of 15 cells within 15%) but the 1K, 2K and 4K prefills ran 21–42% below its estimate. With the node's own tables those cells miss by 4–6%.
- **All five prefills are slower than the collect tier, by 3.6–6.2%, and about half of that is one known gap.** The collector does not measure how fast the engine's small kernels move their activations, so the tier streams those bytes at the read rate (the protocol says so). The profiled 8,192-token prefill puts a number on it: GEMMs, all-reduce and attention are at 1.00, 0.99 and 1.05 of the estimate, the small kernels at 2.2.

  | class, 8,192-token prefill | estimate ms | profiled ms |
  |---|---:|---:|
  | gemm | 1271.6 | 1273.4 |
  | attention | 363.6 | 382.3 |
  | comm | 120.2 | 119.3 |
  | other (small kernels) | 22.1 | 49.0 |

  That is 1,409 GB/s on their activation bytes, and 1,408 GB/s in the 16,384-token window. Priced at that rate the five prefills miss by +1.4% to +3.7%. About half of what then remains at 8,192 tokens is attention, 5% slower in the engine than measured alone. This is a second reading made after the result, not a score. `servedfloor diagnose --phase prefill --model … --new …` now prints the rate.
- **Batch 4 is the worst decode batch**, 6.5–7.7% slow at all three contexts. No window was profiled at B4, so the class responsible is not known.
- **In the profiled decode windows the classes land near the estimate, except attention at B1 (37% slower).** At B1 the estimate and the kernel times are 5.11 / 4.94 ms (gemm), 0.76 / 1.04 (attention) and 1.72 / 1.65 (other); at B16, 8.38 / 7.53, 1.50 / 1.53 and 2.04 / 1.93. The profiler stalls the host on this stack, so only kernel durations are read, and each window holds only 3 aligned steps.

## What it does not show

One model, one node, one engine build, dense and without speculative decoding. The collect tier is an estimate for a node that has been measured at the model's shapes. It says nothing about a GPU that has not.

## Attempts

One collect card and one serving card touched a GPU, and both completed. Neither was repeated. The other runs of these cards were dry runs of the job runner that start no GPU work.

## Files

- `raw/`: the serving card's receipt, the client logs, and the GPU process lists before and after the timed phase. `profile-*.log` are the client logs of the four profiled windows, which are not scored.
- `score.json`: `python3 ../score.py raw`, from a clone (the tree check reads the freeze commit from git).
- `traces/`: sanitized copies of the 16 profiler traces, by window and rank. [`sanitize_traces.py`](sanitize_traces.py) wrote them and lists what it removed. The class times above come from them: `servedfloor diagnose traces/prefill-8192 --phase prefill --new 8192 --model qwen3-32b --device ../collect/mi308x-node.json --tp 4`, and `traces/decode-b16 --batch 16 --ctx 2450 --rows 1` for decode.
- `originals.sha256`: the sha256 of each original trace and of the two engine logs.

**Deviation from the protocol:** it says sanitized copies of the engine and collector logs are published too. They are not: nothing here uses them, and they are mostly local paths and identifiers.
