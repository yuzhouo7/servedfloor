# Reproducing servedfloor results

## One-command offline CPU check

From a clone or an unpacked sdist (`pip install .` or `pip install -e .`, Python ≥ 3.11, stdlib only):

```bash
make repro
# Equivalent without make:
python3 -B examples/reproduce.py
python3 -B scripts/gen_docs.py --check
```

This verifies:
1. All 20 independent throughput cells (`examples/independent/glm53-mi308x-8k1k/score.json`) re-scored from `predictions.json` and `cases/`.
2. All 15 publicly pre-registered timing cells (30 timing claims) re-scored directly from `examples/prereg/*/results/raw/*.log`, plus the 11 trace-claim verdicts against the saved profiles in `score.json`; and the 20 cells of `qwen3-32b-mi308x`, re-scored by its frozen scorer.
3. `servedfloor validate` (16 step rows + 40 backtest throughput cells) and `servedfloor validate --loso` (6 GLM-5.3 leave-one-session-out folds + 1 skipped single-session DSV4.1 arm).
4. That `servedfloor/constants.py`, `README.md`, `docs/validation.md`, `docs/throughput.md`, `docs/negative-results.md`, and `docs/img/validation.svg` match live outputs.

To also run the standalone independent scorer:

```bash
python3 examples/independent/glm53-mi308x-8k1k/score.py --out /tmp/score-check.json
diff -u examples/independent/glm53-mi308x-8k1k/score.json /tmp/score-check.json
```

## Optional assets required for deeper rebuilds

| Artifact | What it reproduces | Location |
|---|---|---|
| `servedfloor==0.5.0` (`e458204`) | Rebuilding `examples/independent/glm53-mi308x-8k1k/predictions.json` via `predict.py` | GitHub tag `v0.5.0` |
| `servedfloor-prereg-traces-sanitized.tar` + commit `23b2808` | Re-extracting the 11 trace-claim profiles in `examples/prereg/` | GitHub `v0.5.0` release asset |
| `servedfloor-case-study-traces.tar` | Re-running `servedfloor diagnose` / `diff` on the GLM-5.3 stock vs. tuned case study | GitHub `v0.1.3` release asset |
| Playwright + Chromium | Re-rendering `docs/img/validation{,-dark}.png` from `docs/img/validation.svg` | `docs/img/render_png.js` |

## Assets not yet published (open gaps)

The following items are **not** currently bundled in this repository and still need public release / external timestamping (e.g. Zenodo DOI):

- Private-repo commit receipt and unredacted registration file for `examples/independent/glm53-mi308x-8k1k/`.
- Raw engine logs, per-request client logs, and Prometheus scrapes for the 20 independent `node2` cells.
- Raw per-cell JSONs and logs for the earlier tuned-stack negative transfer (21–29% low) and DeepSeek-V4.1-Flash TP8 (~1/3 at-estimate) runs (see [docs/negative-results.md](docs/negative-results.md)).
- Traces, iteration logs, and standalone timing scripts for the `0.7.0` 1M-token prefill indexer/top-k/gather tables.

## External reproductions

| Date | Reproducer | Scope | Outcome |
|---|---|---|---|
| — | *None yet (0 external reproductions recorded)* | — | Single-author results only; PRs or issues recording independent reruns of `make repro` or a new blind test are welcome. |
