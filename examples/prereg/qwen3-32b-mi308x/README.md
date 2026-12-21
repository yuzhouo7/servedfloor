# Qwen3-32B, TP4 on MI308X: pre-registered (second public blind test)

**Status: draft, not frozen.** No engine has served this model on the test node. The collect card runs first and its outputs are committed into `collect/`. Then both tiers, the protocol, the measurement code and the scorer are frozen together in `freeze-manifest.json` on `main`, and that commit is pushed before the serving card runs.

| File | What it is |
|---|---|
| [`protocol.md`](protocol.md) | the stack, the two cards, the 20 cells, the gates, the one primary endpoint and the secondary endpoints |
| `predictions.json` | the zero-shot tier and the four registered baselines, written by `make_predictions.py` at the freeze |
| `collect/` | the collect card's device profile, `collect-tier.json` (the primary tier) and its receipt |
| [`make_predictions.py`](make_predictions.py) | writes `predictions.json`; with `--device`, the collect tier from a collected profile, refusing one that does not measure every kernel the cells need |
| [`measure/run.py`](measure/run.py), [`measure/client.py`](measure/client.py) | the measurement as it runs: `run.py collect` (the collect card) and `run.py serve` (gates, the timed engine, the diagnostic profiles) |
| [`score.py`](score.py) | the scorer, stdlib only; it checks both cards' trees against the freeze commit |

Unlike the [first MI308X test](../qwen3-4b-mi308x/), the measurement code is frozen with the predictions instead of being published afterwards. Each card's receipt records the sha256 of every file of the servedfloor package and of this directory as it ran.

Reproduce both tiers at the freeze commit:

```
python3 examples/prereg/qwen3-32b-mi308x/make_predictions.py --out /tmp/p.json && cmp /tmp/p.json examples/prereg/qwen3-32b-mi308x/predictions.json
python3 examples/prereg/qwen3-32b-mi308x/make_predictions.py --device examples/prereg/qwen3-32b-mi308x/collect/mi308x-node.json --out /tmp/c.json && cmp /tmp/c.json examples/prereg/qwen3-32b-mi308x/collect/collect-tier.json
```
