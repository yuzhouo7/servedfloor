# Qwen3-32B, TP4 on MI308X: protocol

This is the second public blind test. It follows [`docs/prereg-template.md`](../../../docs/prereg-template.md). Both tiers of predictions, this protocol, the measurement code and the scorer are frozen in `freeze-manifest.json` on `main`, and that commit is pushed to GitHub before any engine serves this model on the test node. The push time on GitHub is the timestamp. Nothing in the frozen files changes after the push. The result is published whatever it is, including failed and inconclusive attempts.

## What is new for servedfloor

- **A model it has never seen run.** Qwen3-32B is 64 layers with hidden size 5120. Its kernel counts are carried over from Qwen3-4B on this stack and scaled by layer count ([`qwen3-32b.toml`](../../../servedfloor/models/qwen3-32b.toml)).
- **Tensor parallelism on this node.** Every public MI308X step row is TP1, TP8, or TP4/EP4 of an MoE model (DeepSeek-V4.1-Flash). The all-reduce of a dense TP4 and its per-rank shapes are new.
- **Batches past the public rows.** Public MI308X rows stop at B16; this test includes B32. It also includes B2, which lies between measured batches.
- **Long context and long prefill.** Decode runs at 8,450 and 16,450 tokens of context, and a 16,384-token prefill runs in two 8,192-token chunks.

Not covered: speculative decoding (Qwen3-32B has no MTP head) and MoE.

## Two tiers, two cards

| Tier | Inputs | Made by |
|---|---|---|
| **collect** (primary) | a device profile that `servedfloor-collect` measures on the test node, at this model's shapes, with the registered command below | the collect card, before the freeze: `collect/collect-tier.json` |
| **zero-shot** (secondary) | the bundled `mi308x` profile at the freeze commit | `make_predictions.py` at the freeze: `predictions.json` |

The collect tier is the claim the tool makes to a user: measure your node at your shapes, then estimate. The measurement runs as two cards on the same node, in this order:

1. **Collect card** (`measure/run.py collect`). It checks that every GPU is idle, runs the collect command below on GPUs 0–3, and prices the 20 cells with the profile it measured. It times kernels at this model's shapes on random tensors. It does not load Qwen3-32B and serves no request. Its device profile, `collect-tier.json` and its receipt are committed into `collect/` and frozen with the zero-shot tier. The receipt lists the sha256 of every file the card ran. The scorer checks that the servedfloor package, `measure/run.py` (which holds the collect command) and `make_predictions.py` in it are the freeze commit's, so neither tier was made by code that changed after the collect card. The freeze commit is `git_head` in `freeze-manifest.json`; it is also the servedfloor version both tiers were made with.
2. **Serving card** (`measure/run.py serve`), after the push. It refuses to start unless `collect/collect-tier.json` is the file whose sha256 the collect card's receipt records. Only then does it measure the cells.

Nothing from the serving measurement is an input to either tier: when both tiers are pushed, no serving number exists.

Collect command, run with `HIP_VISIBLE_DEVICES=0,1,2,3`:

```
servedfloor-collect --out collect --name mi308x-node --model qwen3-32b --tp 4 --tp-sizes 4 --gpus 4 --vllm-ar \
  --hidden 5120 --ar-prefill-tokens 1024 2048 4096 8192 \
  --families bf16 wvsplitk_bf16 --gemm-repeats 3 --bench-impl vllm_rocm --graph-replay \
  --attn-batch 1 2 4 8 16 32 --attn-ctx 1024 2048 4096 8192 16384 32768 --attn-rows 1 \
  --attn-prefill-tokens 512 2048 8192 16384 --attn-prefill-cached 0 8192 --bench-time-cap 1800
python3 examples/prereg/qwen3-32b-mi308x/make_predictions.py --device collect/mi308x-node.json --out collect-tier.json
```

`--vllm-ar` times the all-reduce the engine runs at each size: its own custom all-reduce captured in a graph, as the bundled profile did, and RCCL above the largest size that path takes (64 MiB in AITER's default). `--ar-prefill-tokens` adds the exact message sizes of the prefill chunks (tokens × 5120 × 2 bytes), so the 8,192-token chunk's 80 MiB all-reduce is measured, not extrapolated. The attention grid uses powers of two, not the cells' contexts, so the estimate still interpolates.

`make_predictions.py --device` refuses to write a collect tier unless, in every cell:

- every GEMM is priced from this node's measurements inside their measured range;
- decode attention and prefill attention are priced from measured `attn_vllm_rocm` tables, the ROCM_ATTN kernels the engine runs;
- every all-reduce is priced from measurements at 4 ranks inside their measured sizes, of the path the engine takes at that size: its own all-reduce in a graph, and RCCL only above the largest size its own path took;
- the profile has a measured minimum kernel time and HBM read bandwidth (the small kernels and the roofline are priced from them; the small kernels' activation bytes in prefill stream at this node's read rate, since the collector does not measure the slower rate the bundled profile took from profiled Qwen3-4B prefills, which only the zero-shot tier uses).

Before the freeze, local build suffixes (`+g` and a commit hash) are removed from the profile's `software` versions, as in the bundled profile; nothing else in it changes. The receipt's `profile_sha256` is of the file before that; `tier_sha256` is of `collect-tier.json` as published, and `make_predictions.py --device collect/mi308x-node.json` reproduces it byte for byte. Each cell lists these sources in `collect-tier.json`. An attention point the collector skips (out of memory, a failure, the time cap) would leave a hole the estimate interpolates across, so any skipped attention point fails the collect card. No collect tier is ever written by hand.

The first collect card that completes makes the tier. A collect card that did not complete (a gate failed, or the collector or the tier failed) may be fixed and run again before the freeze; a complete one is not run again to get another profile. Every attempt's receipt is published with the results.

## Cells

There are 20 cells. Each estimate is `kernel_est_ms` for its cell.

| Phase | Cells | Measured as |
|---|---|---|
| decode | B ∈ {1, 2, 4, 8, 16, 32} at context 2,450 and 8,450; B ∈ {1, 4, 16} at 16,450 (15 cells) | step time |
| prefill | 1,024, 2,048, 4,096, 8,192 and 16,384 new tokens, cold (5 cells) | time to first token |

The decode context is the midpoint of the scored window: a prompt of context − 450 tokens followed by 900 generated tokens.

## Stack

- Model: [Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) at revision `9216db5781bf21249d130ec9da846c4624c16137`, BF16. The serving card checks the sha256 of `config.json` (`97e295b6…`) and `model.safetensors.index.json` (`bed42c6c…`) against that revision. The weight shards are not hashed; the index pins their names and tensor layout.
- Node: one 8-GPU MI308X node, the same for both cards. Each receipt records a fingerprint of GPUs 0–3 (a sha256 prefix of their UUIDs), and the score says whether the two match. The fingerprint is null if the platform does not report four distinct UUIDs, and then the score says nothing about the match. The engine runs on GPUs 0–3. All eight GPUs are checked idle before each card and again after its measurement; GPUs 4–7 are not watched during it.
- Engine: the same vLLM 0.34 pre-release ROCm image as the [first MI308X test](../qwen3-4b-mi308x/), stock, with AITER defaults. The attention backend is the image's default for this model, ROCM_ATTN. Flags:

  ```
  --dtype bfloat16 --tensor-parallel-size 4 --max-model-len 20480 --max-num-batched-tokens 8192
  --enable-prefix-caching --seed 17 --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}'
  ```

  No speculative decoding. No other flag changes performance. `HIP_VISIBLE_DEVICES=0,1,2,3`.
- Versions: each receipt records the vLLM, torch, AITER, Triton and HIP versions, each null if the package is not found. A local build suffix is replaced by a sha256 prefix of the full version string.

## Measurement

The client is the stdlib client of the first MI308X test. It sends token-id prompts from a seeded generator, with temperature 0, EOS ignored and streaming on.

- **Decode.** B requests are sent at once. Each has its own random prompt of context − 450 tokens and generates 900 tokens. Every wave uses new prompts. The step time is 1000 ÷ the engine's iteration-counter rate, scraped at 5 Hz over the window. The window runs from 1 s after the last request's first token to 1 s before the first request ends. Each cell runs 3 waves and scores the median over the waves that pass the gate. No profiler runs.
  - If the window is shorter than 2 s only because the steps were fast, the wave's step is the median over its requests of (last token − first token) ÷ 899. The requests must have decoded together for at least half of that time. A fast miss is still scored as a miss.
- **Prefill.** Each length sends three distinct cold prompts, generating one token each. No prompt shares a prefix with anything cached. The cell scores the median client time to first token over the requests that pass the gate. No profiler runs.
- **Failures.** A request that fails, a wave that raises, or a client killed at its time limit yields rows that fail the gate, or no rows. The card goes on to the next cell. The receipt is rewritten after every phase.
- **Diagnostics (no claim).** The timed engine retires, and the idle gate runs and the verdict is written. Then a second engine with the torch profiler records:
  - one decode window each at B1 and B16, context 2,450;
  - one prefill each at 8,192 and 16,384.

  A failure here cannot change the verdict. These traces explain a result and are not scored. Only kernel durations are read from them, because the profiler stalls the host on this stack.

## Gates

A wave or prompt passes when:

- every response reports exactly the prompt and output token counts that were sent;
- the preemption counter did not move;
- for a decode wave, the counter samples cover the window (none more than 1 s from either end or from each other), or the fast-step rule above applies.

A cell is **conclusive** when at least 2 of its 3 waves or prompts pass, and, for decode, the median measured context is within 5% of the cell's context. Otherwise the cell is INCONCLUSIVE.

The whole run is INCONCLUSIVE if any of the following fails:

- the model gate;
- the idle gate before or after the timed phase;
- the receipt's record of the engine argv (it must match the flags above);
- the serving card's record of the collect tier it checked (it must be the bundle's);
- the tree check: every file the serving card ran is the freeze commit's, and the bundle's frozen files match `freeze-manifest.json`.

If the bundle's collect tier is not vouched for by a complete collect card running the frozen code, the primary endpoint is INCONCLUSIVE, and so are S2 and S3, which use the collect tier. S1 and S4 are still scored.

A serving run whose timed phase completed with none of the run problems above is the scored run, whatever its number of conclusive cells. It is not repeated to get a different number. A serving card is run again on the same frozen bundle only after a run problem, and every attempt is published.

## Endpoints

Error is `e = measured / estimate − 1` for each cell.

**Primary endpoint (one):** collect tier, all 20 cells: **at least 16 of the 20 cells have |e| ≤ 15%, and the median |e| over the conclusive cells is ≤ 10%.** An inconclusive cell counts as outside 15%. If fewer than 16 cells are conclusive, the primary endpoint is INCONCLUSIVE, not passed. It is FAIL even then if the conclusive misses already exceed four, so that no outcome of the inconclusive cells could pass it.

Secondary endpoints, each reported with its own verdict:

| Id | Endpoint | Passes when |
|---|---|---|
| S1 | zero-shot tier, same rule as the primary | ≥ 16 of 20 within 15% and median ≤ 10% |
| S2 | collect tier against each of the four baselines registered in `predictions.json` (fitted only on MI308X rows public at the freeze) | the tool's median \|e\| is below the baseline's on the same conclusive cells, for every baseline; INCONCLUSIVE with fewer than 16 conclusive cells |
| S3 | collect tier, by phase | decode: ≥ 12 of 15 within 15% and median ≤ 10%; prefill: ≥ 4 of 5 within 15% and median ≤ 10% |
| S4 | the roofline is a lower bound | measured ≥ the zero-shot tier's `roofline_ms` in every measured cell; one cell below fails it, and a pass needs at least 16 measured cells |

A secondary endpoint made of several verdicts (S2, S3) is FAIL if any part fails, otherwise INCONCLUSIVE if any part is, otherwise PASS. S1 tests what the bundled data alone predicts for a stack it has not measured. A pass is not expected, because the bundled MI308X GEMM and attention tables were never measured at this model's per-rank shapes. S4 tests the tool's own roofline: it is priced at the profile's measured bandwidths and peaks, not the datasheet's, so it is a claim that can fail, not a physical certainty.

## Publication

The collect card's device profile, `collect-tier.json` and receipt are in `collect/` from the freeze on. The serving results go in `results/` in a later commit, whatever the verdicts, together with every failed or inconclusive attempt of either card:

- `raw/`: the serving card's receipt, the client logs, and the GPU process lists from before and after the run;
- `score.json`, written by the frozen scorer.

Engine logs, collector logs and profiler traces carry local build and container identifiers, so only sanitized copies are published. Each copy lists what was removed and gives the sha256 of the original. Any other file that has to be redacted gets the same treatment. Nothing is removed from the files the scorer reads.

## Scoring

```
python3 scripts/prereg_freeze.py verify --strict examples/prereg/qwen3-32b-mi308x/freeze-manifest.json
python3 examples/prereg/qwen3-32b-mi308x/score.py RAWDIR
```

`RAWDIR` holds the serving card's receipt and client logs. `score.py` reads both tiers from the frozen bundle, writes `score.json` next to `RAWDIR` and prints every verdict. It runs with stdlib only and does not import servedfloor, so the verdicts do not depend on any later version of the tool.
