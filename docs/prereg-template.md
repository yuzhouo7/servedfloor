# Pre-registration protocol template (public blind test)

The next blind test should be registered on the default branch (`main`) or a signed tag — not a feature branch — with **one** primary endpoint, frozen before any GPU measurement starts.

## Required checklist

1. **Frozen artifacts** (hashed before measurement via [`scripts/prereg_freeze.py`](../scripts/prereg_freeze.py)):
   - `predictions.json` (both zero-shot and calibrated tiers, plus `by_yield` grids and any prior-fitted bias — never tuned on the new data)
   - `score.py` (exact scoring script)
   - `protocol.md` (exact inclusion/exclusion gates, measurement environment, commit SHA of `servedfloor`)
2. **Exactly one primary endpoint** (all other checks are secondary):
   - *Step example:* `>= 80% of cells satisfy |measured/estimate - 1| <= 15% AND median |measured/estimate - 1| <= 10%`
   - *Throughput example:* `median |P/M - 1| <= 8%, max <= 20%, AND |median signed bias| <= 3%`
3. **Stratification**:
   - At least one previously unmeasured `(model, engine, GPU)` stack, `n >= 20` cells per stack.
   - Include interpolation batches (e.g. C2/C6), extrapolation past calibrated batch (e.g. C12), long context, MTP and no-spec, and 2–3 repeats of `k_dec` / `k_pf` to report calibration spread.
4. **Freeze and verify**:
   ```bash
   # Before measurement (clean tree on main or signed tag):
   python3 scripts/prereg_freeze.py freeze \
     --dir examples/prereg/<run-id> \
     --primary "median |P/M - 1| <= 8%, max <= 20%, and |bias| <= 3%" \
     --secondary "80-90% empirical interval coverage" \
     --bias 0.0516 \
     examples/prereg/<run-id>/predictions.json \
     examples/prereg/<run-id>/score.py \
     examples/prereg/<run-id>/protocol.md

   # After measurement (fails if any frozen file changed or if frozen as an unclean/off-main draft):
   python3 scripts/prereg_freeze.py verify --strict examples/prereg/<run-id>/freeze-manifest.json
   ```
5. **Public raw evidence & timestamping**:
   - Push the freeze commit/tag before starting measurement so the GitHub Activity API records the push time first; archive the frozen bundle on Zenodo/OSF (or with an independent co-signer) where possible.
   - Publish all raw logs, traces, failed/inconclusive attempts, and `score.json` regardless of outcome.
