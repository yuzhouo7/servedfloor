"""Shared calibration bands and bundled-backtest / independent-prior summary constants.

These values are the single source of truth for `servedfloor.throughput` CLI messages and JSON
provenance metadata.  `scripts/gen_docs.py --check` and the unit test suite verify that every
backtest and independent-set constant below matches `servedfloor validate` on `examples/validation/`
and `examples/independent/glm53-mi308x-8k1k/score.json` so code and documentation cannot drift.
"""
from __future__ import annotations

# Printed interval per calibration tier as (below, above) the point P, i.e. M in [(1 - below) * P, (1 + above) * P].
# These are the envelopes of the bundled MI308X backtest (docs/throughput.md), fitted to those cells — not confidence
# intervals.  Decode-only calibration prices prefill with the decode ratio; it ran high where prefill is relatively
# slower than decode (GLM-5.3, up to +37%) and low where it is faster (DeepSeek-V4.1-Flash, -9%).
BANDS: dict[str, tuple[float, float]] = {
    "calibrated": (0.15, 0.15),
    "bench-calibrated": (0.30, 0.30),
    "decode-calibrated": (0.30, 0.20),
}

MIN_BENCH_PREFILL_SHARE = 0.20  # a benchmark cell with less prefill than this cannot fit a prefill ratio

TIER_NOTE: dict[str, str] = {
    "calibrated": "decode ratio per batch + prefill ratio, measured on this stack",
    "bench-calibrated": "one ratio fitted to one measured benchmark cell",
    "decode-calibrated": "decode ratio only; prefill priced with the decode ratio",
    "uncalibrated": "at-estimate throughput: the kernel-level estimate restated as tok/s, NOT a prediction",
}

BACKTEST_SOURCE = "bundled MI308X backtest (docs/throughput.md)"
BACKTEST_N = 40
BACKTEST_POSITIVE = 33
BACKTEST_MEDIAN_ABS_ERROR = 0.032484
BACKTEST_MAX_ABS_ERROR = 0.148129
BACKTEST_SIGNED_MEDIAN_ERROR = 0.032050
BACKTEST_SIGNED_MEAN_ERROR = 0.036320
BACKTEST_UNSCALED_RATIO_RANGE: tuple[float, float] = (0.695276, 0.976329)  # measured / at-estimate tok/s

# Empirical signed error quantiles (P / M - 1) on the 40-cell bundled backtest (calibrated tier).
BACKTEST_ERROR_QUANTILES: dict[str, float] = {
    "min": -0.034391,
    "p10": -0.023915,
    "p50": 0.032050,
    "p90": 0.103209,
    "max": 0.148129,
}

# Equivalent asymmetric empirical rate-relative quantiles (M / P - 1) on the 40-cell bundled backtest.
BACKTEST_RATE_REL_QUANTILES: dict[str, float] = {
    "min": -0.129018,
    "p10": -0.093554,
    "p50": -0.031055,
    "p90": 0.024501,
    "max": 0.035616,
}

# Observed signed median errors (P / M - 1) on the 20-cell independent node-transfer set
# (examples/independent/glm53-mi308x-8k1k/score.json).  Recorded as a reference prior for *future*
# pre-registered blind tests; never fit or tune bias on the scoring set itself.
INDEPENDENT_SOURCE = "independent GLM-5.3 MI308X node2 set (examples/independent/glm53-mi308x-8k1k/)"
INDEPENDENT_N = 20
INDEPENDENT_POSITIVE = 20
INDEPENDENT_PRIOR_BIAS: dict[str, float] = {
    "all": 0.051603,
    "mtp": 0.072113,
    "mtp_at_measured_yield": 0.058867,
    "nospec": 0.044103,
    "max_abs": 0.174063,
}
