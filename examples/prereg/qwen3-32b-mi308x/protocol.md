# Qwen3-32B, TP4 on MI308X: protocol

This is the second public blind test. It follows [`docs/prereg-template.md`](../../../docs/prereg-template.md). The predictions, this protocol and the scorer are frozen in `freeze-manifest.json` on `main`, and that commit is pushed to GitHub before any GPU runs this model. The push time on GitHub is the timestamp. Nothing in the frozen files changes after the push. The result is published whatever it is, including failed and inconclusive attempts.

## What is new for servedfloor

- **A model it has never seen run.** Qwen3-32B is 64 layers with hidden size 5120. Its kernel counts are carried over from Qwen3-4B on this stack and scaled by layer count ([`qwen3-32b.toml`](../../../servedfloor/models/qwen3-32b.toml)).
- **Tensor parallelism on this node.** Every public MI308X step row is TP1 or TP8. Here the TP4 all-reduce and per-rank shapes are new.
- **Batches past the public rows.** Public MI308X rows stop at B16; this test includes B32. It also includes B2, which lies between measured batches.
- **Long context and long prefill.** Decode runs at 8,450 and 16,450 tokens of context, and a 16,384-token prefill runs in two 8,192-token chunks.

Not covered: speculative decoding (Qwen3-32B has no MTP head) and MoE.

## Two tiers

| Tier | Inputs | When it is made |
|---|---|---|
| **collect** (primary) | a device profile that `servedfloor-collect` measures on the serving node, at this model's shapes, with the frozen command below | on the node, after the idle gate and before the serving engine starts |
| **zero-shot** (secondary) | the bundled `mi308x` profile at the freeze commit | at the freeze, in `predictions.json` |

The collect tier is the claim the tool makes to a user: measure your node at your shapes, then estimate. It is made by the frozen code from the frozen command, not by hand. The receipt records the collected profile, `collect-tier.json`, their sha256 and the time each was written, all before the engine's boot time. Nothing from the serving measurement is an input to either tier.

Collect command, run with `HIP_VISIBLE_DEVICES=0,1,2,3` from the servedfloor tree at the freeze commit:

```
servedfloor-collect --out collect --name mi308x-node --model qwen3-32b --tp 4 --tp-sizes 4 --gpus 4 --vllm-ar \
  --families bf16 wvsplitk_bf16 --gemm-repeats 3 --bench-impl vllm_rocm --graph-replay \
  --attn-batch 1 2 4 8 16 32 --attn-ctx 1024 2048 4096 8192 16384 --attn-rows 1 \
  --attn-prefill-tokens 512 2048 8192 16384 --attn-prefill-cached 0 8192 --bench-time-cap 900
python3 examples/prereg/qwen3-32b-mi308x/make_predictions.py --device collect/mi308x-node.json --out collect-tier.json
```

`--vllm-ar` times the engine's own TP all-reduce (AITER's custom all-reduce in a graph), as the bundled profile did. The attention grid uses powers of two, not the cells' contexts, so the estimate still interpolates. If the collector exits non-zero, or a table that the estimate needs is missing, there is no collect tier. The primary endpoint is then INCONCLUSIVE.

## Cells

There are 20 cells. Each estimate is `kernel_est_ms` for its cell.

| Phase | Cells | Measured as |
|---|---|---|
| decode | B ∈ {1, 2, 4, 8, 16, 32} at context 2,450 and 8,450; B ∈ {1, 4, 16} at 16,450 (15 cells) | step time |
| prefill | 1,024, 2,048, 4,096, 8,192 and 16,384 new tokens, cold (5 cells) | time to first token |

The decode context is the midpoint of the scored window: a prompt of context − 450 tokens followed by 900 generated tokens.

## Stack

- Model: [Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) at revision `9216db5781bf21249d130ec9da846c4624c16137`, BF16. The run's gate checks the sha256 of `config.json` (`97e295b6…`) and `model.safetensors.index.json` (`bed42c6c…`) against that revision.
- Node: one 8-GPU MI308X node. The engine runs on GPUs 0–3 and GPUs 4–7 stay idle. Every GPU is idle before the run, and again after it.
- Engine: the same vLLM 0.34 pre-release ROCm image as the [first MI308X test](../qwen3-4b-mi308x/), stock, with AITER defaults. The attention backend is the image's default for this model, ROCM_ATTN. Flags:

  ```
  --dtype bfloat16 --tensor-parallel-size 4 --max-model-len 20480 --max-num-batched-tokens 8192
  --enable-prefix-caching --seed 17 --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}'
  ```

  No speculative decoding. No other flag changes performance. `HIP_VISIBLE_DEVICES=0,1,2,3`.

## Measurement

The client is the stdlib client of the first MI308X test. It sends token-id prompts from a seeded generator, with temperature 0, EOS ignored and streaming on.

- **Decode.** B requests are sent at once. Each has its own random prompt of context − 450 tokens and generates 900 tokens. Every wave uses new prompts. The step time is 1000 ÷ the engine's iteration-counter rate, scraped at 5 Hz over the window. The window runs from 1 s after the last request's first token to 1 s before the first request ends. Each cell runs 3 waves and scores the median over the waves that pass the gate. No profiler runs.
  - If the window is shorter than 2 s only because the steps were fast, the wave's step is the median over its requests of (last token − first token) ÷ 899. A fast miss is still scored as a miss.
- **Prefill.** Each length sends three distinct cold prompts, generating one token each. No prompt shares a prefix with anything cached. The cell scores the median client time to first token over the requests that pass the gate. No profiler runs.
- **Diagnostics (no claim).** After the timed engine retires, a second engine with the torch profiler records:
  - one decode window each at B1 and B16, context 2,450;
  - one prefill each at 8,192 and 16,384.
  
  These traces explain a result and are not scored. Only kernel durations are read from them, because the profiler stalls the host on this stack.

## Gates

A wave or prompt passes when:

- every response reports exactly the prompt and output token counts that were sent;
- the preemption counter did not move;
- for a decode wave, the window is ≥ 2 s or the fast-step rule above applies.

A cell is **conclusive** when at least 2 of its 3 waves or prompts pass, and, for decode, the median measured context is within 5% of the cell's context. Otherwise the cell is INCONCLUSIVE. The whole run is INCONCLUSIVE if any of the following fails:

- the model gate;
- the idle gate before or after;
- the receipt's record of the engine argv (it must match the flags above);
- the collect-tier hashes and times.

An inconclusive run is published. The same frozen bundle may be run again, and every attempt is published. A run whose timed phase completed with the gates passing is the scored run. It is not repeated to get a different number.

## Endpoints

Error is `e = measured / estimate − 1` for each cell.

**Primary endpoint (one):** collect tier, all 20 cells: **at least 16 of the 20 cells have |e| ≤ 15%, and the median |e| over the conclusive cells is ≤ 10%.** An inconclusive cell counts as outside 15%. If fewer than 16 cells are conclusive, the primary endpoint is INCONCLUSIVE, not passed.

Secondary endpoints, each reported with its own verdict:

| Id | Endpoint | Passes when |
|---|---|---|
| S1 | zero-shot tier, same rule as the primary | ≥ 16 of 20 within 15% and median ≤ 10% |
| S2 | collect tier against each of the four baselines registered in `predictions.json` (fitted only on MI308X rows public at the freeze) | the tool's median \|e\| is below the baseline's on the same conclusive cells, for every baseline |
| S3 | collect tier, by phase | decode: ≥ 12 of 15 within 15% and median ≤ 10%; prefill: ≥ 4 of 5 within 15% and median ≤ 10% |
| S4 | the roofline is a lower bound | measured ≥ the zero-shot tier's `roofline_ms` in every conclusive cell |

S1 tests what the bundled data alone predicts for a stack it has not measured. A pass is not expected: the bundled MI308X tables were never measured at this model's per-rank shapes or at TP4.

## Publication

The results go in `results/` in a later commit, whatever the verdicts, together with every failed or inconclusive attempt:

- `raw/`: the receipt, `collect-tier.json`, the collected device profile and its measurement records, the client logs, and the GPU process lists from before and after the run;
- `score.json`, written by the frozen scorer.

Engine logs and profiler traces carry local build and container identifiers, so only sanitized copies are published. Each copy lists what was removed and gives the sha256 of the original. Any other file that has to be redacted gets the same treatment. Nothing is removed from the files the scorer reads.

## Scoring

```
python3 scripts/prereg_freeze.py verify --strict examples/prereg/qwen3-32b-mi308x/freeze-manifest.json
python3 examples/prereg/qwen3-32b-mi308x/score.py RAWDIR
```

`RAWDIR` holds the run's receipt, the collect-tier file and the client logs. `score.py` writes `score.json` next to `RAWDIR` and prints every verdict. It runs with stdlib only and does not import servedfloor, so the verdicts do not depend on any later version of the tool.
