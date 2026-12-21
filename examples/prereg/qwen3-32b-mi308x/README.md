# Qwen3-32B, TP4 on MI308X: pre-registered (second public blind test)

**Status: draft, not frozen.** Nothing has been measured on this model. The protocol, the predictions and the scorer are frozen together in `freeze-manifest.json` on `main`, and that commit is pushed before the run.

| File | What it is |
|---|---|
| [`protocol.md`](protocol.md) | the stack, the 20 cells, the gates, the one primary endpoint and the secondary endpoints |
| `predictions.json` | the zero-shot tier and the four registered baselines, written by `make_predictions.py` at the freeze |
| [`make_predictions.py`](make_predictions.py) | writes `predictions.json`; with `--device`, the run uses it to write the collect tier from the profile it measured on the node |
| [`measure/run.py`](measure/run.py), [`measure/client.py`](measure/client.py) | the measurement as it will run: gates, collect, the timed engine and the diagnostic profiles |
| [`score.py`](score.py) | the scorer, stdlib only; it checks that the run's tree is the frozen one |

Unlike the [first MI308X test](../qwen3-4b-mi308x/), the measurement code is frozen with the predictions instead of being published afterwards. The run also records a sha256 for every file it executes.

Reproduce the zero-shot tier at the freeze commit:

```
python3 examples/prereg/qwen3-32b-mi308x/make_predictions.py --out /tmp/p.json && cmp /tmp/p.json examples/prereg/qwen3-32b-mi308x/predictions.json
```
