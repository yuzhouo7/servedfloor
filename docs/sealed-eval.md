# Dev vs. sealed evaluation

To stop backtest scores from steering product defaults (for example, keeping `--indexer-tables` off because it moves the bundled 40-cell backtest from 40/40 to 37/40 inside the band), evaluation is split into two disjoint sets:

1. **Dev set (`examples/validation/`)** — public, committed in this repository. Used for diagnostics, regression tests, and leave-one-session-out cross-validation (`servedfloor validate --loso`). Because every developer and CI run sees it, **it is not unbiased predictive evidence**.
2. **Sealed set (outside this repository)** — labels live only in a repository secret (`SERVEDFLOOR_SEALED_JSON_B64`), an encrypted archive, or with a third-party holder.
   - Evaluated **at most once per release**, after code freeze, via [`scripts/eval_sealed.py`](../scripts/eval_sealed.py) or the manual [`.github/workflows/sealed-eval.yml`](../.github/workflows/sealed-eval.yml) workflow.
   - **Never** used to tune defaults, kernel tables, or error bands.
   - A local (non-`--dry-run`) run of the script appends to [`docs/sealed-ledger.json`](sealed-ledger.json) with UTC timestamp, release version, git HEAD, bundle SHA256, and raw + prior-bias-adjusted metrics, and refuses to re-score a release already in the ledger unless `--allow-repeat` is passed (which stamps `"repeat": true`). The ledger is committed by hand, so the once-per-release rule is an honour system, not something CI can enforce.
   - The GitHub workflow only runs on the release tag (`vX.Y.Z` equal to `__version__`) and is a dry-run: it prints the aggregate entry and writes nothing. Copy that entry into the ledger in a commit.
   - **Status: protocol scaffold. No sealed evaluation has been run yet; the ledger is empty.**

## Running a sealed evaluation

```bash
python3 scripts/eval_sealed.py \
  --labels /path/outside/repo/sealed-cases/ \
  --release 0.8.0 \
  --bias 0.0246 \
  --out /tmp/sealed-report-0.8.0.json
```

`--bias` must come from a *prior* evaluation (for example the bundled-backtest median or the prior independent set), never from the sealed set itself.
