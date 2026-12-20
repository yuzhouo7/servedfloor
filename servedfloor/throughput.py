"""Closed-loop serving throughput from the kernel-level estimate and measured calibration ratios.

The model: C requests always in flight, each with the same input (of which `cached` tokens hit the prefix cache),
the same output length and an average of `yield` output tokens per verify step.  Per completed request the engine runs
the request's prefill as `n` chunked steps shared with the other C-1 decoding requests, then pure decode steps of C
requests:

    R     = (output - 1) / yield                       verify steps a request needs after its first token
    T_mix = k_pf * estimate(prefill of `new` tokens with C-1 decode requests in each chunk)
    t_dec = k_dec(C) * estimate(decode step, batch C, ctx = input + output / 2)
    D     = max(0, (R - n (C - 1)) / C)                pure decode steps per completed request
    tok/s = output / (T_mix + D t_dec)

k_dec (measured step / estimate, per batch) and k_pf (measured prefill / estimate) come from measured cases on the
same stack.  Without them the number is the estimate restated as throughput, not a prediction: see `constants.py`
and docs/throughput.md for the bundled benchmark range.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from .constants import (
    BACKTEST_ERROR_QUANTILES,
    BACKTEST_N,
    BACKTEST_POSITIVE,
    BACKTEST_RATE_REL_QUANTILES,
    BACKTEST_SIGNED_MEAN_ERROR,
    BACKTEST_SIGNED_MEDIAN_ERROR,
    BACKTEST_SOURCE,
    BANDS,
    INDEPENDENT_N,
    INDEPENDENT_POSITIVE,
    INDEPENDENT_PRIOR_BIAS,
    MIN_BENCH_PREFILL_SHARE,
    TIER_NOTE,
)
from .core import (
    Model,
    ServedfloorError,
    _is_finite,
    _is_int,
    _need_file,
    _need_pos_finite,
    _need_positive,
    _read_json,
    _req_int,
    _write_text,
    decode_step,
    kernel_estimate,
    load_device,
    prefill_run,
)

__all__ = [
    "BANDS",
    "MIN_BENCH_PREFILL_SHARE",
    "TIER_NOTE",
    "Workload",
    "band_error_bounds",
    "calibration",
    "check_yield",
    "decode_est_ms",
    "error_from_rates",
    "error_in_band",
    "error_quantiles",
    "load_cases",
    "log_error_from_rates",
    "loso_throughput",
    "parse_bench",
    "predict",
    "prefill_est",
    "print_loso_validation",
    "print_prediction",
    "print_throughput_validation",
    "ratio_at",
    "run_cli",
    "throughput_summary",
    "validate_throughput",
]

_BAND_EPS = 1e-12


def error_from_rates(predicted: float, measured: float) -> float:
    """Signed relative prediction error `P / M - 1` (positive means prediction is above measured)."""
    return predicted / measured - 1.0


def log_error_from_rates(predicted: float, measured: float) -> float:
    """Symmetric log-ratio error `ln(P / M)` (positive means prediction is above measured)."""
    return math.log(predicted / measured)


def band_error_bounds(band: tuple[float, float]) -> tuple[float, float]:
    """Convert a rate-relative band `(below, above)` around `P` (`M in [(1-a)P, (1+b)P]`) into the exact
    equivalent bounds `(elo, ehi)` in the prediction-error coordinate `e = P / M - 1`."""
    a, b = band
    if not (math.isfinite(a) and math.isfinite(b)) or a >= 1.0 or b <= -1.0 or 1.0 - a > 1.0 + b:
        raise ServedfloorError(f"invalid rate band {band!r}: needs below < 1, above > -1, and 1 - below <= 1 + above")
    return 1.0 / (1.0 + b) - 1.0, 1.0 / (1.0 - a) - 1.0


def error_in_band(err: float, band: tuple[float, float]) -> bool:
    """Whether `err = P / M - 1` lies inside `band` evaluated in the exact same `P / M - 1` coordinate."""
    elo, ehi = band_error_bounds(band)
    return elo - _BAND_EPS <= err <= ehi + _BAND_EPS


def _quantile(sorted_vals: list[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo))


def error_quantiles(errors: list[float]) -> dict:
    """Summary quantiles of signed errors `P / M - 1` (n, min/p10/p50/p90/max, |err| p50/p90/max, mean, positive)."""
    if not errors:
        return {"n": 0}
    s = sorted(errors)
    sa = sorted(abs(e) for e in errors)
    return {
        "n": len(s),
        "min": s[0],
        "p10": _quantile(s, 0.10),
        "p50": _quantile(s, 0.50),
        "p90": _quantile(s, 0.90),
        "max": s[-1],
        "p50_abs": _quantile(sa, 0.50),
        "p90_abs": _quantile(sa, 0.90),
        "max_abs": sa[-1],
        "mean": statistics.mean(s),
        "positive": sum(e > 0 for e in s),
    }


def _rate_rel_quantiles(mp_vals: list[float]) -> dict:
    if not mp_vals:
        return {}
    s = sorted(mp_vals)
    return {"min": s[0], "p10": _quantile(s, 0.10), "p50": _quantile(s, 0.50),
            "p90": _quantile(s, 0.90), "max": s[-1]}


def _repeat_stats(vals: list[float]) -> dict:
    return {
        "n": len(vals),
        "values": [round(v, 6) for v in vals],
        "min": min(vals),
        "max": max(vals),
        "spread": max(vals) - min(vals),
        "mean": statistics.mean(vals),
        "stdev": statistics.stdev(vals) if len(vals) >= 2 else None,
    }


def decode_est_ms(model: Model, device: dict, *, tp: int, ep: int, batch: int, ctx: int, rows: int) -> float:
    """Kernel-level estimate of one decode step with uniform routing (the routing a throughput prediction assumes)."""
    res = decode_step(model, device, tp=tp, ep=ep, batch=batch, ctx=ctx, rows=rows)
    return kernel_estimate(model, device, res, tp=tp, ep=ep, batch=batch, rows=rows)["kernel_est_ms"]


def prefill_est(model: Model, device: dict, *, tp: int, ep: int, new: int, cached: int, chunk: int,
                decode_batch: int = 0, decode_rows: int = 1, decode_ctx: int | None = None,
                replay: bool = False, indexer_tables: bool = False,
                q_split: bool | None = None) -> tuple[float, int]:
    run = prefill_run(model, device, tp=tp, ep=ep, new=new, chunk=chunk, cached=cached, decode_batch=decode_batch,
                      decode_rows=decode_rows, decode_ctx=decode_ctx if decode_batch else None,
                      replay=replay, indexer_tables=indexer_tables, q_split=q_split)
    return run["kernel_est_ms"], run["chunks"]


def ratio_at(k_dec: dict[int, float], batch: int) -> tuple[float, bool]:
    """Decode ratio at `batch`: linear between calibrated batches, held at the nearest one outside (second value True)."""
    bs = sorted(k_dec)
    if batch <= bs[0]:
        return k_dec[bs[0]], batch < bs[0]
    if batch >= bs[-1]:
        return k_dec[bs[-1]], batch > bs[-1]
    for lo, hi in zip(bs, bs[1:]):
        if lo <= batch <= hi:
            w = (batch - lo) / (hi - lo)
            return k_dec[lo] * (1 - w) + k_dec[hi] * w, False
    raise AssertionError("unreachable")


def _closed_loop(t_dec: float, t_mix: float, chunks: int, c: int, output: int, yld: float) -> dict:
    r = (output - 1) / yld
    others = chunks * (c - 1)
    d = max(0.0, (r - others) / c)
    tau = t_mix + d * t_dec
    if not math.isfinite(tau) or tau <= 0.0:
        raise ServedfloorError("computed closed-loop step time overflowed or is non-positive")
    tps = output / tau * 1e3
    if not math.isfinite(tps) or tps <= 0.0:
        raise ServedfloorError("computed closed-loop throughput overflowed or underflowed to zero")
    e2e = c * output / tps
    tpot_dec = t_dec / yld
    tpot_int = ((c - 1) * t_mix + max(0.0, r - others) * t_dec) / (output - 1)
    if not (math.isfinite(e2e) and math.isfinite(tpot_dec) and math.isfinite(tpot_int)):
        raise ServedfloorError("computed closed-loop latency overflowed (check calibration ratios)")
    return {"verify_steps": r, "decode_steps": d, "engine_ms_per_request": tau, "output_tok_s": tps,
            "e2e_mean_s": e2e, "prefill_share": t_mix / tau,
            "tpot_ms": {"decode_only": tpot_dec, "interleaved": tpot_int}}


class Workload:
    def __init__(self, model: Model, device: dict, *, tp: int, ep: int, rows: int, input_len: int, cached: int,
                 output: int, chunk: int = 8192, replay: bool = False, indexer_tables: bool = False,
                 q_split: bool | None = None):
        _need_positive(tp=tp, ep=ep, rows=rows)
        if (not _is_int(input_len) or input_len < 1 or not _is_int(output) or output < 2
                or not _is_int(cached) or not 0 <= cached < input_len or not _is_int(chunk) or chunk < 1):
            raise ServedfloorError(f"throughput needs input >= 1, output >= 2, 0 <= cached < input, chunk >= 1 "
                                   f"(got input={input_len}, cached={cached}, output={output}, chunk={chunk})")
        self.model, self.device = model, device
        self.tp, self.ep, self.rows = tp, ep, rows
        self.input, self.cached, self.output, self.chunk = input_len, cached, output, chunk
        self.replay = bool(replay)
        self.indexer_tables = bool(indexer_tables)
        self.q_split = q_split
        self.new = input_len - cached
        self.ctx = int(input_len + output / 2)
        self._est: dict[int, tuple[float, float, int]] = {}

    def estimates(self, c: int) -> tuple[float, float, int]:
        """(decode step est ms at batch c, prefill-with-(c-1)-decoders est ms, chunks)."""
        if c not in self._est:
            kw = dict(tp=self.tp, ep=self.ep)
            t_dec = decode_est_ms(self.model, self.device, batch=c, ctx=self.ctx, rows=self.rows, **kw)
            t_mix, n = prefill_est(self.model, self.device, new=self.new, cached=self.cached, chunk=self.chunk,
                                   decode_batch=c - 1, decode_rows=self.rows, decode_ctx=self.ctx,
                                   replay=self.replay, indexer_tables=self.indexer_tables, q_split=self.q_split, **kw)
            self._est[c] = (t_dec, t_mix, n)
        return self._est[c]

    def tok_s(self, c: int, yld: float, k_dec: float, k_pf: float) -> float:
        t_dec, t_mix, n = self.estimates(c)
        return _closed_loop(t_dec * k_dec, t_mix * k_pf, n, c, self.output, yld)["output_tok_s"]


def _is_finite_num(v) -> bool:
    return _is_finite(v)


def check_yield(yld: float, rows: int, yield_range: tuple[float, float] | None = None) -> None:
    if not _is_finite_num(yld) or not 1 <= yld <= rows:
        raise ServedfloorError(f"yield must be finite and between 1 and rows ({rows}): output tokens per request per "
                               f"verify step (got {yld})")
    if yield_range is not None:
        if (len(yield_range) != 2 or not all(_is_finite_num(x) for x in yield_range)
                or not 1 <= yield_range[0] <= yld <= yield_range[1] <= rows):
            raise ServedfloorError(f"--yield-range needs finite 1 <= LO <= yield <= HI <= rows (got {yield_range}, "
                                   f"yield {yld}, rows {rows})")


def _check_bias(bias: float) -> float:
    if not _is_finite_num(bias) or bias <= -1.0:
        raise ServedfloorError(f"--bias must be finite and > -1 (got {bias})")
    return float(bias)


def _solve(f, target: float, lo: float = 0.05, hi: float = 20.0) -> float:
    """k with f(k) == target for f decreasing in k (bisection)."""
    if not f(hi) <= target <= f(lo):
        raise ServedfloorError(f"cannot fit a ratio in [{lo}, {hi}] to the measured {target:.1f} tok/s")
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > target else (lo, mid)
    return (lo + hi) / 2


def _same(case_model: Model, model: Model) -> bool:
    return case_model.spec["name"] == model.spec["name"]


def _check_bench_cell(cell: dict, what: str, chunk: int) -> tuple[int, int, int, int, int, float, float]:
    if not isinstance(cell, dict):
        raise ServedfloorError(f"{what}: expected a JSON object, got {type(cell).__name__}")
    c = _req_int(cell, "concurrency", what)
    inp = _req_int(cell, "input", what)
    cached = _req_int(cell, "cached", what, min_val=0, default=0)
    out = _req_int(cell, "output", what, min_val=2)
    ch = _req_int(cell, "chunk", what, default=chunk)
    if "yield" not in cell or "output_tok_s" not in cell:
        raise ServedfloorError(f"{what}: missing 'yield' or 'output_tok_s'")
    y, meas = cell["yield"], cell["output_tok_s"]
    _need_pos_finite(**{"yield": y, "output_tok_s": meas})
    return c, inp, cached, out, ch, y, meas


def _as_ratio_list(val) -> list[float]:
    return list(val) if isinstance(val, (list, tuple)) else [val]


def calibration(model: Model, device: dict, *, tp: int, ep: int, rows: int, chunk: int = 8192,
                cases: list[tuple[str, dict]] = (),
                decode_ratio: dict[int, float | list[float] | tuple[float, ...]] | None = None,
                prefill_ratio: float | list[float] | tuple[float, ...] | None = None,
                bench: list[dict] = (),
                replay: bool = False, indexer_tables: bool = False, q_split: bool | None = None) -> dict:
    """Ratios from measured decode-step cases (k_dec per batch), prefill TTFT cases (k_pf) and benchmark cells.

    A benchmark cell fits k_pf when decode ratios are known, otherwise one ratio for both phases.  Repeated
    measurements for the same batch (or for k_pf) are averaged for the point ratio, and their spread is kept in
    `k_dec_repeats` / `k_pf_repeats` so `predict` propagates calibration repeatability into tok/s and TPOT.
    """
    k_dec: dict[int, list[float]] = {}
    k_pf: list[float] = []
    pf_new: list[int] = []
    pf_ctx: list[int] = []
    sources, warns = [], []
    for name, case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("model"), str) or not isinstance(case.get("layout"), dict):
            raise ServedfloorError(f"calibration case {name}: must be a JSON object with string 'model' and object 'layout'")
        cm = Model(case["model"], case.get("scenario"))
        if not _same(cm, model):
            raise ServedfloorError(f"calibration case {name} is for {cm.spec['name']}, not {model.spec['name']}")
        lay = case["layout"]
        c_tp, c_ep = _req_int(lay, "tp", f"calibration case {name} layout"), _req_int(lay, "ep", f"calibration case {name} layout")
        if cm.scenario != model.scenario:
            raise ServedfloorError(f"calibration case {name} uses scenario {cm.scenario or 'default'}, the prediction "
                                   f"{model.scenario or 'default'}: ratios do not carry across engine paths")
        if case.get("device") is not None and not isinstance(case.get("device"), str):
            raise ServedfloorError(f"calibration case {name}: 'device' must be a string")
        if case.get("device") and load_device(case["device"])["name"] != device["name"]:
            raise ServedfloorError(f"calibration case {name} was measured on {case['device']}, the prediction is for "
                                   f"{device['name']}")
        if (c_tp, c_ep) != (tp, ep):
            warns.append(f"calibration case {name} is TP{c_tp}/EP{c_ep}, the prediction TP{tp}/EP{ep}")
        if case.get("kind") == "prefill":
            if not case.get("measured_ttft_s"):
                raise ServedfloorError(f"prefill calibration case {name} has no measured_ttft_s")
            _need_pos_finite(measured_ttft_s=case["measured_ttft_s"])
            c_new = _req_int(lay, "new", f"calibration case {name} layout")
            c_cached = _req_int(lay, "cached", f"calibration case {name} layout", min_val=0, default=0)
            c_chunk = _req_int(lay, "chunk", f"calibration case {name} layout", default=chunk)
            est, _ = prefill_est(cm, device, tp=c_tp, ep=c_ep, new=c_new, cached=c_cached, chunk=c_chunk,
                                 replay=replay, indexer_tables=indexer_tables, q_split=q_split)
            k = case["measured_ttft_s"] * 1e3 / est
            k_pf.append(k)
            pf_new.append(c_new)
            pf_ctx.append(c_new + c_cached)
            sources.append({"case": name, "kind": "prefill", "new": c_new, "ratio": round(k, 3)})
        elif case.get("kind") in (None, "decode"):
            if not case.get("measured_step_ms"):
                raise ServedfloorError(f"decode calibration case {name} has no measured_step_ms")
            _need_pos_finite(measured_step_ms=case["measured_step_ms"])
            c_batch = _req_int(lay, "batch", f"calibration case {name} layout")
            c_ctx = _req_int(lay, "ctx", f"calibration case {name} layout")
            c_rows = _req_int(lay, "rows", f"calibration case {name} layout")
            if c_rows != rows:
                warns.append(f"calibration case {name} verifies {c_rows} rows per request, the prediction {rows}")
            est = decode_est_ms(cm, device, tp=c_tp, ep=c_ep, batch=c_batch, ctx=c_ctx, rows=c_rows)
            k = case["measured_step_ms"] / est
            k_dec.setdefault(c_batch, []).append(k)
            sources.append({"case": name, "kind": "decode", "batch": c_batch, "ratio": round(k, 3)})
        else:
            raise ServedfloorError(f"calibration case {name}: kind {case.get('kind')!r} cannot calibrate")
    for b, raw_v in (decode_ratio or {}).items():
        if not _is_int(b) or b < 1:
            raise ServedfloorError(f"--decode-ratio {b}:{raw_v}: the batch must be an integer >= 1")
        vs = _as_ratio_list(raw_v)
        if not vs:
            raise ServedfloorError(f"--decode-ratio {b}: empty ratio list")
        for v in vs:
            if not _is_finite_num(v) or v <= 0:
                raise ServedfloorError(f"--decode-ratio {b}:{v}: the batch must be >= 1 and the ratio finite and > 0")
        k_dec[b] = [float(v) for v in vs]
        sources = [s for s in sources if not (s["kind"] == "decode" and s.get("batch") == b)]
        for v in vs:
            sources.append({"case": "--decode-ratio", "kind": "decode", "batch": b, "ratio": float(v)})
    kd = {b: statistics.mean(v) for b, v in k_dec.items()}
    if prefill_ratio is not None:
        pvs = _as_ratio_list(prefill_ratio)
        if not pvs:
            raise ServedfloorError("--prefill-ratio: empty ratio list")
        for v in pvs:
            if not _is_finite_num(v) or v <= 0:
                raise ServedfloorError(f"--prefill-ratio {v}: must be finite and > 0")
        k_pf = [float(v) for v in pvs]
        sources = [s for s in sources if s["kind"] != "prefill"]
        for v in pvs:
            sources.append({"case": "--prefill-ratio", "kind": "prefill", "ratio": float(v)})
    kp = statistics.mean(k_pf) if k_pf else None
    scalar = None
    shapes: dict[tuple, dict] = {}
    for cell in bench:
        c, inp, cached, out, ch, y, meas = _check_bench_cell(cell, "benchmark cell", chunk)
        key = (c, inp, cached, out, y, ch)
        if key in shapes:
            raise ServedfloorError(f"--bench: two cells describe the same shape (C{key[0]}, input {key[1]}, cached {key[2]}, "
                                   f"output {key[3]}, yield {key[4]:g}) with tok_s {shapes[key]['output_tok_s']:g} and "
                                   f"{meas:g}; give one (their mean, if they are repeats)")
        shapes[key] = cell
        w = Workload(model, device, tp=tp, ep=ep, rows=rows, input_len=inp, cached=cached, output=out, chunk=ch,
                     replay=replay, indexer_tables=indexer_tables, q_split=q_split)
        tag = cell.get("label", f"C{c} in {inp} cached {cached}")
        check_yield(y, rows)
        if kd and kp is None:
            kdc = ratio_at(kd, c)[0]
            k = _solve(lambda k: w.tok_s(c, y, kdc, k), meas)
            t_dec, t_mix, n = w.estimates(c)
            share = _closed_loop(t_dec * kdc, t_mix * k, n, c, w.output, y)["prefill_share"]
            if share < MIN_BENCH_PREFILL_SHARE:
                warns.append(f"benchmark cell {tag} not used: prefill is only {share:.0%} of its engine time, too little "
                             "to fit a prefill ratio (use a cold-prompt cell or a TTFT case)")
                continue
            k_pf = [k]
            kp = k
            pf_new.append(w.new)
            pf_ctx.append(w.input)
            sources.append({"case": tag, "kind": "bench -> prefill ratio", "ratio": round(kp, 3)})
        elif not kd and scalar is None:
            scalar = _solve(lambda k: w.tok_s(c, y, k, k), meas)
            sources.append({"case": tag, "kind": "bench -> one ratio", "ratio": round(scalar, 3)})
        else:
            warns.append(f"benchmark cell {tag} not used: the ratios it would fit are already set")
    tier = ("calibrated" if kd and kp is not None else "decode-calibrated" if kd else
            "bench-calibrated" if scalar is not None else "uncalibrated")
    if kp is not None and not kd:
        raise ServedfloorError("a prefill ratio needs decode ratios too (--calibrate a decode case or --decode-ratio)")
    kd_rep = {b: _repeat_stats(v) for b, v in sorted(k_dec.items())}
    kp_rep = _repeat_stats(k_pf) if k_pf else None
    counts = [r["n"] for r in kd_rep.values()] + ([kp_rep["n"]] if kp_rep else [])
    repeatability = {
        "min_n": min(counts) if counts else 0,
        "has_repeats": any(n >= 2 for n in counts),
        "single_sample_warning": (
            "at least one calibration ratio has n=1; repeat k_dec and k_pf 2-3 times to measure spread"
            if counts and min(counts) < 2 else None
        ),
    }
    return {
        "tier": tier, "k_dec": kd, "k_pf": kp, "scalar": scalar,
        "k_dec_repeats": kd_rep, "k_pf_repeats": kp_rep, "repeatability": repeatability,
        "prefill_new": pf_new, "prefill_ctx": pf_ctx, "sources": sources, "warnings": warns,
    }


def _interval_meta(tier: str, band: tuple[float, float] | None) -> dict:
    if band is None:
        return {"type": "none", "source": BACKTEST_SOURCE, "n": BACKTEST_N,
                "rate_band": None, "error_band": None}
    elo, ehi = band_error_bounds(band)
    n_ref = 38 if tier == "bench-calibrated" else BACKTEST_N
    meta: dict = {
        "type": "empirical_backtest_envelope",
        "source": BACKTEST_SOURCE,
        "n": n_ref,
        "rate_band": list(band),
        "error_band": [elo, ehi],
        "coordinate": "error = P/M - 1; rate band M in [(1-below)P, (1+above)P]",
    }
    if tier == "bench-calibrated":
        meta["pairs"] = 1406
    if tier == "calibrated":
        meta["empirical_error_quantiles"] = dict(BACKTEST_ERROR_QUANTILES)
        meta["empirical_rate_rel_quantiles"] = dict(BACKTEST_RATE_REL_QUANTILES)
    return meta


def _bias_meta(bias: float) -> dict:
    return {
        "applied": bias,
        "source": "caller-supplied prior" if bias != 0.0 else "none",
        "prior_backtest_median": BACKTEST_SIGNED_MEDIAN_ERROR,
        "prior_backtest_n": BACKTEST_N,
        "prior_independent_median": INDEPENDENT_PRIOR_BIAS["all"],
        "prior_independent_mtp_median": INDEPENDENT_PRIOR_BIAS["mtp"],
        "prior_independent_nospec_median": INDEPENDENT_PRIOR_BIAS["nospec"],
        "prior_independent_n": INDEPENDENT_N,
        "note": "fit bias on prior runs only (pre-registered for the next blind test); never tune on the scoring set",
    }


def _ratio_bounds(cal: dict, c: int, kd: float, kp: float, tier: str) -> tuple[float, float, float, float]:
    if tier in ("bench-calibrated", "uncalibrated"):
        return kd, kd, kp, kp
    kd_rep = cal.get("k_dec_repeats") or {}
    if kd_rep:
        kd_min_map = {int(b): r["min"] for b, r in kd_rep.items()}
        kd_max_map = {int(b): r["max"] for b, r in kd_rep.items()}
        kd_lo, _ = ratio_at(kd_min_map, c)
        kd_hi, _ = ratio_at(kd_max_map, c)
    else:
        kd_lo = kd_hi = kd
    if cal["k_pf"] is None:
        return kd_lo, kd_hi, kd_lo, kd_hi
    kp_rep = cal.get("k_pf_repeats")
    if kp_rep:
        kp_lo, kp_hi = kp_rep["min"], kp_rep["max"]
    else:
        kp_lo = kp_hi = kp
    return kd_lo, kd_hi, kp_lo, kp_hi


def predict(w: Workload, cal: dict, concurrency: list[int], yld: float,
            yield_range: tuple[float, float] | None = None,
            yield_grid: list[float] | None = None, bias: float = 0.0) -> list[dict]:
    tier = cal["tier"]
    band = BANDS.get(tier)
    check_yield(yld, w.rows, yield_range)
    bias = _check_bias(bias)
    grid: list[float] | None = None
    if yield_grid is not None:
        for yg in yield_grid:
            check_yield(yg, w.rows)
        grid = sorted({float(yg) for yg in yield_grid})
    elif yield_range is not None:
        grid = sorted({float(yield_range[0]), float(yld), float(yield_range[1])})
    out = []
    for c in concurrency:
        if not _is_int(c) or c < 1:
            raise ServedfloorError(f"concurrency must be an integer >= 1 (got {c})")
        warns = []
        if tier == "bench-calibrated":
            kd = kp = cal["scalar"]
        elif cal["k_dec"]:
            kd, outside = ratio_at(cal["k_dec"], c)
            if outside:
                warns.append(f"concurrency {c} is outside the calibrated batches {sorted(cal['k_dec'])}: "
                             "decode ratio held at the nearest one")
            kp = cal["k_pf"] if cal["k_pf"] is not None else kd
        else:
            kd = kp = 1.0
        kd_lo, kd_hi, kp_lo, kp_hi = _ratio_bounds(cal, c, kd, kp, tier)
        has_spread = (kd_hi > kd_lo) or (kp_hi > kp_lo)
        t_dec, t_mix, n = w.estimates(c)
        pt = _closed_loop(t_dec * kd, t_mix * kp, n, c, w.output, yld)
        at_est = _closed_loop(t_dec, t_mix, n, c, w.output, yld)["output_tok_s"]
        dec_only_tok_s = (_closed_loop(t_dec * kd, t_mix * kd, n, c, w.output, yld)["output_tok_s"]
                          if cal["k_dec"] else None)
        if tier == "decode-calibrated" and pt["prefill_share"] > 0.10:
            warns.append(f"prefill is {pt['prefill_share']:.0%} of engine time but only decode was calibrated: "
                         "add a prefill TTFT case or a benchmark cell")
        if cal["prefill_new"] and cal["k_pf"] is not None and tier == "calibrated":
            ref = statistics.median(cal["prefill_new"])
            if not 0.25 <= w.new / ref <= 4:
                warns.append(f"prefill ratio measured at {ref:.0f} new tokens, this workload prefills {w.new}")
            rc = statistics.median(cal["prefill_ctx"])
            if not 0.25 <= w.input / rc <= 4:
                warns.append(f"prefill ratio measured at a {rc:.0f}-token context, this workload's is {w.input}: "
                             "expect the prediction to run high (+8-15% from 8K to 100K on the validated stack)")
        if w.new < 2048 and tier == "calibrated" and any(s["kind"] == "prefill" and s["case"] != "--prefill-ratio"
                                                          for s in cal["sources"]):
            warns.append("fewer than 2,048 new tokens: a TTFT-based prefill ratio includes per-request client and "
                         "scheduling time and overstates prefill")
        prefill_bound = pt["verify_steps"] <= n * (c - 1)
        if prefill_bound:
            warns.append(f"prefill-bound at concurrency {c}: the other requests' prefills cover a request's whole "
                         "decode, so C requests never decode together; this regime is not validated (no interval)")
        ylo, yhi = yield_range or (yld, yld)
        lo_cl = _closed_loop(t_dec * kd_hi, t_mix * kp_hi, n, c, w.output, ylo)
        hi_cl = _closed_loop(t_dec * kd_lo, t_mix * kp_lo, n, c, w.output, yhi)
        if yield_range is not None and not prefill_bound and (
                lo_cl["verify_steps"] <= n * (c - 1) or hi_cl["verify_steps"] <= n * (c - 1)):
            warns.append(f"yield range [{ylo:g}, {yhi:g}] enters the unvalidated prefill-bound regime at "
                         f"concurrency {c}; inspect per-yield entries in by_yield")
        lo = hi = None
        tpot = {"decode_only": hi_cl["tpot_ms"]["decode_only"], "interleaved": lo_cl["tpot_ms"]["interleaved"]}
        if band is not None and not prefill_bound:
            lo = lo_cl["output_tok_s"] * (1 - band[0])
            hi = hi_cl["output_tok_s"] * (1 + band[1])
            # a rate band of (-a, +b) is a time band of (1/(1+b), 1/(1-a))
            tpot = {"decode_only": tpot["decode_only"] / (1 + band[1]),
                    "interleaved": tpot["interleaved"] / (1 - band[0])}
        interval = _interval_meta(tier, band if not prefill_bound else None)
        if band is not None and not prefill_bound:
            if tier == "calibrated":
                rq = BACKTEST_RATE_REL_QUANTILES
                p_tok = pt["output_tok_s"]
                interval["empirical_p10_p90_tok_s"] = [p_tok * (1.0 + rq["p10"]), p_tok * (1.0 + rq["p90"])]
                interval["empirical_minmax_tok_s"] = [p_tok * (1.0 + rq["min"]), p_tok * (1.0 + rq["max"])]
            widened_by = (["calibration_spread"] if has_spread else []) + (
                ["yield_range"] if yield_range is not None and yhi > ylo else []
            )
            if widened_by:
                interval["widened_by"] = widened_by
        row: dict = {
            "concurrency": c, "yield": yld, "tier": tier, "band": band,
            "ratios": {"k_dec": kd, "k_pf": kp},
            "estimate": {"t_dec_ms": t_dec, "t_mix_ms": t_mix, "chunks": n},
            "output_tok_s": {"low": lo, "point": pt["output_tok_s"], "high": hi},
            "at_estimate_tok_s": at_est,
            "tiers": {
                "uncalibrated_tok_s": at_est,
                "decode_calibrated_tok_s": dec_only_tok_s,
                "calibrated_tok_s": pt["output_tok_s"] if tier == "calibrated" else None,
            },
            "interval": interval,
            "bias": _bias_meta(bias),
            "tok_s_per_request": pt["output_tok_s"] / c,
            "e2e_mean_s": pt["e2e_mean_s"], "tpot_ms": tpot, "tpot_ms_point": pt["tpot_ms"],
            "prefill_share": pt["prefill_share"],
            "steps": {"verify_per_request": pt["verify_steps"], "decode_only_per_request": pt["decode_steps"]},
            "warnings": warns,
        }
        if has_spread:
            sp_lo = _closed_loop(t_dec * kd_hi, t_mix * kp_hi, n, c, w.output, yld)
            sp_hi = _closed_loop(t_dec * kd_lo, t_mix * kp_lo, n, c, w.output, yld)
            row["calibration_spread"] = {
                "k_dec_range": [kd_lo, kd_hi], "k_pf_range": [kp_lo, kp_hi],
                "tok_s": [sp_lo["output_tok_s"], sp_hi["output_tok_s"]],
                "tpot_ms": [sp_hi["tpot_ms"]["decode_only"], sp_lo["tpot_ms"]["interleaved"]],
            }
        if bias != 0.0:
            scale = 1.0 + bias
            adj_pt = pt["output_tok_s"] / scale
            adj_lo = lo / scale if lo is not None else None
            adj_hi = hi / scale if hi is not None else None
            adj_td = tpot["decode_only"] * scale
            adj_ti = tpot["interleaved"] * scale
            if not (math.isfinite(adj_pt) and math.isfinite(adj_td) and math.isfinite(adj_ti)
                    and (adj_lo is None or math.isfinite(adj_lo)) and (adj_hi is None or math.isfinite(adj_hi))):
                raise ServedfloorError(f"--bias {bias} overflows or underflows adjusted output/TPOT")
            row["output_tok_s_bias_adjusted"] = {"low": adj_lo, "point": adj_pt, "high": adj_hi}
            row["tpot_ms_bias_adjusted"] = {"decode_only": adj_td, "interleaved": adj_ti}
        if grid is not None:
            by_y = []
            for yg in grid:
                gpt = _closed_loop(t_dec * kd, t_mix * kp, n, c, w.output, yg)
                g_lo_cl = _closed_loop(t_dec * kd_hi, t_mix * kp_hi, n, c, w.output, yg)
                g_hi_cl = _closed_loop(t_dec * kd_lo, t_mix * kp_lo, n, c, w.output, yg)
                g_lo = g_hi = None
                gt_lo, gt_hi = g_hi_cl["tpot_ms"]["decode_only"], g_lo_cl["tpot_ms"]["interleaved"]
                if band is not None and gpt["verify_steps"] > n * (c - 1):
                    g_lo = g_lo_cl["output_tok_s"] * (1 - band[0])
                    g_hi = g_hi_cl["output_tok_s"] * (1 + band[1])
                    gt_lo /= (1 + band[1])
                    gt_hi /= (1 - band[0])
                entry = {"yield": yg, "point": gpt["output_tok_s"], "low": g_lo, "high": g_hi,
                         "tpot_decode_only": gt_lo, "tpot_interleaved": gt_hi}
                if bias != 0.0:
                    entry["point_bias_adjusted"] = gpt["output_tok_s"] / (1.0 + bias)
                by_y.append(entry)
            row["by_yield"] = by_y
        out.append(row)
    return out


def _calibration_cost(cal: dict, n_cells: int) -> dict:
    srcs = cal.get("sources") or []
    return {
        "measurements": len(srcs),
        "decode_measurements": sum(1 for s in srcs if s["kind"] == "decode"),
        "prefill_measurements": sum(1 for s in srcs if s["kind"] == "prefill"),
        "bench_measurements": sum(1 for s in srcs if s["kind"].startswith("bench")),
        "cells": n_cells,
    }


def _calibrated_profile_summary(model: Model) -> dict:
    cal_on = model.spec.get("calibrated_on") or {}
    return {
        "model": model.spec["name"],
        "scenario": model.scenario,
        "engine": cal_on.get("engine"),
        "version": cal_on.get("version"),
        "device": cal_on.get("device"),
        "trace": cal_on.get("trace"),
    }


def print_prediction(w: Workload, cal: dict, res: list[dict]) -> None:
    if not res:
        return
    m = w.model
    scen = f" ({m.scenario})" if m.scenario else ""
    pf_opts = [lbl for lbl, on in (("replay", w.replay), ("indexer-tables", w.indexer_tables),
                                   ("prefill-q-split", w.q_split)) if on]
    pf_tag = ("  prefill: " + ", ".join(pf_opts)) if pf_opts else ""
    print(f"{m.spec['name']}{scen} on {w.device['name']}  TP{w.tp}/EP{w.ep}  rows {w.rows}  closed loop: input {w.input} "
          f"(cached {w.cached}), output {w.output}, chunk {w.chunk}, yield {res[0]['yield']:g}{pf_tag}")
    prof = _calibrated_profile_summary(m)
    stack_parts = [str(prof[k]) for k in ("engine", "version") if prof.get(k)]
    stack_desc = " ".join(stack_parts) if stack_parts else "unrecorded engine version"
    dev_desc = f" on {prof['device']}" if prof.get("device") else ""
    print(f"calibrated_profile: {m.spec['name']}{scen} (counts calibrated on {stack_desc}{dev_desc})")
    print(f"calibration: {cal['tier']} - {TIER_NOTE[cal['tier']]}")
    for s in cal["sources"]:
        print(f"  {s['kind']:<22} {s['case']:<34} ratio {s['ratio']:.3f}" + (f" at B{s['batch']}" if "batch" in s else ""))
    cost = _calibration_cost(cal, len(res))
    print(f"  calibration cost: {cost['measurements']} measurement(s) -> {cost['cells']} cell(s)")
    rep = cal.get("repeatability") or {}
    if rep.get("has_repeats"):
        parts = [f"k_dec[B{b}] n={r['n']} {r['min']:.3f}-{r['max']:.3f} (spread {r['spread']:.3f})"
                 for b, r in sorted((cal.get("k_dec_repeats") or {}).items()) if r["n"] >= 2]
        kpr = cal.get("k_pf_repeats")
        if kpr and kpr["n"] >= 2:
            parts.append(f"k_pf n={kpr['n']} {kpr['min']:.3f}-{kpr['max']:.3f} (spread {kpr['spread']:.3f})")
        print("  repeatability spread (propagated): " + "; ".join(parts))
    if cal["tier"] == "uncalibrated":
        print(f"  uncalibrated kernel-level estimate from calibrated_profile {m.spec['name']}{scen} "
              f"({stack_desc}{dev_desc}); live serving rates can be faster or slower depending on stack — "
              "calibrate with --calibrate or --bench before treating as a prediction")
    band = res[0]["band"]
    interval_rows = [r for r in res if band is not None and r["output_tok_s"]["low"] is not None]
    has_interval = bool(interval_rows)

    def _row_widened_by(r: dict) -> list[str]:
        wb = (r.get("interval") or {}).get("widened_by")
        if wb is not None:
            return list(wb)
        if band is None:
            return []
        t = r["output_tok_s"]
        if t["low"] is None or t["high"] is None:
            return []
        p = t["point"]
        tol = 1e-9 * max(abs(p), 1.0)
        if t["low"] < p * (1.0 - band[0]) - tol or t["high"] > p * (1.0 + band[1]) + tol:
            return ["calibration_spread"] if r.get("calibration_spread") else ["calibration spread or yield range"]
        return []

    widened_rows = [(r, _row_widened_by(r)) for r in interval_rows]
    widened = {k for _, ks in widened_rows for k in ks}
    widened_cs = [r["concurrency"] for r, ks in widened_rows if ks]
    w_labels = {"calibration_spread": "calibration spread", "yield_range": "yield range"}
    w_parts = [w_labels[k] for k in ("calibration_spread", "yield_range") if k in widened]
    w_parts += [k for k in sorted(widened) if k not in w_labels]
    bias = res[0]["bias"]["applied"]
    if has_interval and band is not None:
        band_str = f"±{band[0]:.0%}" if band[0] == band[1] else f"-{band[0]:.0%}/+{band[1]:.0%}"
        head = f"output tok/s ({band_str}, widened)" if w_parts else f"output tok/s ({band_str})"
    else:
        head = "output tok/s" + (" (no interval)" if band else " at estimate")
    w_col = max(26, len(head))
    adj_h = f" {'bias-adj':>10}" if bias != 0.0 else ""
    print(f"{'C':>4} | {head:>{w_col}}{adj_h} {'per req':>8} {'E2E s':>7} {'TPOT ms':>13} {'prefill':>8} | {'k_dec':>5} {'k_pf':>5} "
          f"{'dec ms':>7} {'mix ms':>7}")
    for r in res:
        t = r["output_tok_s"]
        rng = f"{t['low']:.0f}-{t['high']:.0f} ({t['point']:.0f})" if t["low"] is not None else f"{t['point']:.0f}"
        adj_s = f" {r['output_tok_s_bias_adjusted']['point']:>10.1f}" if bias != 0.0 else ""
        tp = r["tpot_ms"]
        print(f"{r['concurrency']:>4} | {rng:>{w_col}}{adj_s} {r['tok_s_per_request']:>8.1f} {r['e2e_mean_s']:>7.1f} "
              f"{tp['decode_only']:>5.1f}-{tp['interleaved']:<7.1f} {r['prefill_share']:>8.0%} | "
              f"{r['ratios']['k_dec']:>5.2f} {r['ratios']['k_pf']:>5.2f} {r['estimate']['t_dec_ms']:>7.1f} "
              f"{r['estimate']['t_mix_ms']:>7.1f}")
    if cal["tier"] in ("calibrated", "decode-calibrated"):
        print("tiers (point tok/s, zero-shot | decode-only | calibrated): " + "; ".join(
            f"C{r['concurrency']}: {r['tiers']['uncalibrated_tok_s']:.0f} | "
            f"{r['tiers']['decode_calibrated_tok_s']:.0f} | "
            + (f"{r['tiers']['calibrated_tok_s']:.0f}" if r["tiers"]["calibrated_tok_s"] is not None else "-")
            for r in res))
    if any(len(r.get("by_yield") or ()) > 1 for r in res):
        by_y_spread = any(r.get("calibration_spread") and any(e["low"] is not None for e in (r.get("by_yield") or ()))
                          for r in res)
        by_y_suffix = ", widened by calibration spread" if by_y_spread else ""
        print(f"by yield (output tok/s point [low-high]{by_y_suffix}):")
        for r in res:
            if not r.get("by_yield"):
                continue
            pts = ", ".join(
                f"y={e['yield']:g}: {e['point']:.0f}" + (f" [{e['low']:.0f}-{e['high']:.0f}]" if e["low"] is not None else "")
                for e in r["by_yield"])
            print(f"  C{r['concurrency']}: {pts}")
    for wmsg in cal["warnings"] + sorted({x for r in res for x in r["warnings"]}):
        print(f"warning: {wmsg}")
    if rep.get("single_sample_warning"):
        print(f"note: {rep['single_sample_warning']}")
    if bias != 0.0:
        print(f"bias: prior-fitted {bias:+.2%} applied (P_adj = P / {1 + bias:.4f}); shown beside raw above")
    print("closed loop, fixed lengths, every request decodes to the full output; no queueing, arrivals or "
          "variable lengths. TPOT: decode-only to fully interleaved with other requests' prefill.")
    bias_tag = f"{bias:+.2%} applied" if bias != 0.0 else f"none applied (prior backtest median {BACKTEST_SIGNED_MEDIAN_ERROR:+.1%})"
    if has_interval and band is not None:
        a, b = band
        elo, ehi = band_error_bounds(band)
        imeta = next(r["interval"] for r in res if r["output_tok_s"]["low"] is not None)
        n_ref = imeta["n"]
        n_note = f"{n_ref} ({imeta['pairs']} pairs)" if "pairs" in imeta else str(n_ref)
        eq = BACKTEST_ERROR_QUANTILES
        rq = BACKTEST_RATE_REL_QUANTILES
        bias_note = (
            f" Asymmetric empirical rate band around point P (n={BACKTEST_N}): "
            f"P10..P90 [{1 + rq['p10']:.2f}P, {1 + rq['p90']:.2f}P], "
            f"min..max [{1 + rq['min']:.2f}P, {1 + rq['max']:.2f}P]. "
            f"Empirical P/M-1 quantiles (n={BACKTEST_N}): P10 {eq['p10']:+.1%}, P50 {eq['p50']:+.1%}, "
            f"P90 {eq['p90']:+.1%}, max {eq['max']:+.1%}. Bundled backtest ({BACKTEST_POSITIVE}/{BACKTEST_N} positive, "
            f"signed median {BACKTEST_SIGNED_MEDIAN_ERROR:+.1%}, mean {BACKTEST_SIGNED_MEAN_ERROR:+.1%}) and "
            f"independent node2 ({INDEPENDENT_POSITIVE}/{INDEPENDENT_N}, median {INDEPENDENT_PRIOR_BIAS['all']:+.1%}: "
            f"MTP {INDEPENDENT_PRIOR_BIAS['mtp']:+.1%}, no-spec {INDEPENDENT_PRIOR_BIAS['nospec']:+.1%}) both leaned high."
            if cal["tier"] == "calibrated" else ""
        )
        if w_parts:
            w_desc = " and ".join(w_parts)
            scope = ("" if len(widened_cs) == len(interval_rows)
                     else " for " + ", ".join(f"C{c}" for c in widened_cs))
            band_lead = (f"tier envelope [{1 - a:.2f}P, {1 + b:.2f}P] (equiv. P/M - 1 in {elo:+.2%} to {ehi:+.2%}), "
                         f"widened in the table above{scope} by {w_desc} (applied to the extreme endpoint rates)")
        else:
            band_lead = f"[{1 - a:.2f}P, {1 + b:.2f}P] around point P (equiv. P/M - 1 in {elo:+.2%} to {ehi:+.2%})"
        print(f"interval: {band_lead}; "
              f"type=empirical_backtest_envelope, source={BACKTEST_SOURCE}, n={n_note}, bias={bias_tag}, "
              f"not a confidence interval.{bias_note}")
    else:
        print(f"interval: none (type=none, source={BACKTEST_SOURCE}, n={BACKTEST_N}, bias={bias_tag})")


# ------------------------------------------------------------------------------------------------ validation
def validate_throughput(path: Path, case: dict, device: dict, siblings: dict[str, dict], *,
                        bias: float = 0.0) -> dict:
    """Score a `"kind": "throughput"` case: calibrate from the named sibling cases and the case's own calibration
    cells, then predict every other cell.  A case may not calibrate from itself except through `calibrate_cells`,
    which are excluded from scoring."""
    bias = _check_bias(bias)
    if (not isinstance(case, dict) or not isinstance(case.get("model"), str)
            or not isinstance(case.get("layout"), dict) or not isinstance(case.get("cells"), list)):
        raise ServedfloorError(f"{path.name}: throughput case must have string 'model', object 'layout', and list 'cells'")
    if case.get("scenario") is not None and not isinstance(case.get("scenario"), str):
        raise ServedfloorError(f"{path.name}: 'scenario' must be a string")
    if case.get("session") is not None and not isinstance(case.get("session"), str):
        raise ServedfloorError(f"{path.name}: 'session' must be a string")
    lay = case["layout"]
    tp, ep = _req_int(lay, "tp", f"{path.name} layout"), _req_int(lay, "ep", f"{path.name} layout")
    rows = _req_int(lay, "rows", f"{path.name} layout")
    chunk = _req_int(lay, "chunk", f"{path.name} layout", default=8192)
    model = Model(case["model"], case.get("scenario"))
    names_raw = case.get("calibrate_from")
    cal_cells_in = case.get("calibrate_cells")
    names = [] if names_raw is None else names_raw
    cal_cells_raw = [] if cal_cells_in is None else cal_cells_in
    if (not isinstance(names, list) or not all(isinstance(n, str) for n in names)
            or not isinstance(cal_cells_raw, list) or not all(isinstance(n, str) for n in cal_cells_raw)):
        raise ServedfloorError(f"{path.name}: 'calibrate_from' and 'calibrate_cells' must be lists of strings")
    if path.stem in names:
        raise ServedfloorError(f"{path.name}: a throughput case cannot calibrate from itself")
    missing = [n for n in names if n not in siblings]
    if missing:
        raise ServedfloorError(f"{path.name}: calibration cases not found next to it: {', '.join(missing)}")
    cal_cells = set(cal_cells_raw)
    labels = []
    for i, cell in enumerate(case["cells"]):
        if not isinstance(cell, dict) or not isinstance(cell.get("label"), str):
            raise ServedfloorError(f"{path.name}: cells[{i}] must be an object with string 'label'")
        _check_bench_cell(cell, f"{path.name} cell {cell['label']!r}", chunk)
        tpot_v = cell.get("tpot_ms_p50")
        if tpot_v is not None and (not _is_finite_num(tpot_v) or tpot_v <= 0):
            raise ServedfloorError(f"{path.name} cell {cell['label']!r}: 'tpot_ms_p50' must be finite and > 0")
        labels.append(cell["label"])
    if not cal_cells <= set(labels):
        raise ServedfloorError(f"{path.name}: calibrate_cells {sorted(cal_cells - set(labels))} not in cells")
    cal = calibration(model, device, tp=tp, ep=ep, rows=rows, chunk=chunk,
                      cases=[(n, siblings[n]) for n in names],
                      bench=[dict(c, chunk=chunk) for c in case["cells"] if c["label"] in cal_cells])
    dec_names = [n for n in names if siblings[n].get("kind") in (None, "decode")]
    cal_dec = (calibration(model, device, tp=tp, ep=ep, rows=rows, chunk=chunk,
                           cases=[(n, siblings[n]) for n in dec_names]) if dec_names else None)
    scored = []
    for cell in case["cells"]:
        if cell["label"] in cal_cells:
            continue
        w = Workload(model, device, tp=tp, ep=ep, rows=rows, input_len=cell["input"],
                     cached=cell.get("cached", 0), output=cell["output"], chunk=chunk)
        r = predict(w, cal, [cell["concurrency"]], cell["yield"], bias=bias)[0]
        meas = cell["output_tok_s"]
        pred = r["output_tok_s"]["point"]
        tpot = cell.get("tpot_ms_p50")
        err = error_from_rates(pred, meas)
        dec_err = (error_from_rates(
            predict(w, cal_dec, [cell["concurrency"]], cell["yield"])[0]["output_tok_s"]["point"], meas)
            if cal_dec else None)
        has_interval = r["band"] is not None and r["output_tok_s"]["low"] is not None
        band = r["band"] if has_interval else None
        crow: dict = {
            "case": path.stem, "cell": cell["label"], "concurrency": cell["concurrency"],
            "input": cell["input"], "cached": cell.get("cached", 0), "output": cell["output"],
            "yield": cell["yield"], "measured_tok_s": meas, "predicted_tok_s": pred,
            "at_estimate_tok_s": r["at_estimate_tok_s"], "tier": r["tier"], "band": band,
            "error_band": list(band_error_bounds(band)) if band is not None else None,
            "error": err, "log_error": log_error_from_rates(pred, meas),
            "rel_error_to_pred": meas / pred - 1.0,
            "inside_band": error_in_band(err, band) if band is not None else None,
            "at_estimate_error": error_from_rates(r["at_estimate_tok_s"], meas),
            "tpot_p50_ms": tpot, "tpot_interval_ms": [r["tpot_ms"]["decode_only"], r["tpot_ms"]["interleaved"]],
            "tpot_inside": None if tpot is None else
            r["tpot_ms"]["decode_only"] <= tpot <= r["tpot_ms"]["interleaved"],
            "tpot_inside_raw": None if tpot is None else
            r["tpot_ms_point"]["decode_only"] <= tpot <= r["tpot_ms_point"]["interleaved"],
            "prefill_share": r["prefill_share"], "known_outlier": cell.get("known_outlier"),
            "decode_only_error": dec_err,
            "warnings": r["warnings"],
        }
        if bias != 0.0:
            p_adj = r["output_tok_s_bias_adjusted"]["point"]
            crow["predicted_tok_s_bias_adjusted"] = p_adj
            crow["error_bias_adjusted"] = error_from_rates(p_adj, meas)
            crow["log_error_bias_adjusted"] = log_error_from_rates(p_adj, meas)
        scored.append(crow)
    out: dict = {
        "case": path.stem, "label": case.get("label"),
        "model": model.spec["name"] + (f" ({model.scenario})" if model.scenario else ""),
        "session": case.get("session") or path.stem,
        "calibration": cal, "cells": scored,
        "warnings": cal["warnings"] + sorted({x for c in scored for x in c.pop("warnings")}),
    }
    return out


def _validation_calibration_cost(res: list[dict]) -> list[dict]:
    by_model: dict[str, dict] = {}
    for r in res:
        mkey = r.get("model") or r["case"].split("-tput-")[0]
        ent = by_model.setdefault(mkey, {"model": mkey, "ratios": set(), "cells": 0, "arms": 0})
        ent["cells"] += len(r["cells"])
        ent["arms"] += 1
        for s in r["calibration"]["sources"]:
            if s["kind"].startswith("bench"):
                ent["ratios"].add((r["case"], s["kind"], s["case"]))
            else:
                ent["ratios"].add((s["kind"], s["case"], s.get("batch")))
    return [{"model": v["model"], "ratios": len(v["ratios"]), "arms": v["arms"], "cells": v["cells"]}
            for _, v in sorted(by_model.items())]


def throughput_summary(res: list[dict]) -> dict:
    cells = [c for r in res for c in r["cells"]]
    if not cells:
        return {}
    signed = [c["error"] for c in cells]
    q = error_quantiles(signed)
    mp = [c.get("rel_error_to_pred", c["measured_tok_s"] / c["predicted_tok_s"] - 1.0) for c in cells]
    inside = [c for c in cells if c["band"] is not None
              and (c["inside_band"] if c.get("inside_band") is not None else error_in_band(c["error"], c["band"]))]
    dec = [c["decode_only_error"] for c in cells if c["decode_only_error"] is not None]
    tp = [c for c in cells if c["tpot_inside"] is not None]
    return {
        "cells": len(cells),
        "median_abs_error": q["p50_abs"],
        "p90_abs_error": q["p90_abs"],
        "max_abs_error": q["max_abs"],
        "median_error": q["p50"],
        "mean_error": q["mean"],
        "positive_errors": q["positive"],
        "quantiles": q,
        "rate_rel_quantiles": _rate_rel_quantiles(mp),
        "within_band": len(inside),
        "calibration_cost": _validation_calibration_cost(res),
        "tpot": {"cells": len(tp), "inside_printed": sum(c["tpot_inside"] for c in tp),
                 "inside_raw": sum(c["tpot_inside_raw"] for c in tp)},
        "at_estimate_median_abs_error": statistics.median(abs(c["at_estimate_error"]) for c in cells),
        "decode_only": {"cells": len(dec), "median_abs_error": statistics.median(map(abs, dec)) if dec else None,
                        "min_error": min(dec) if dec else None, "max_error": max(dec) if dec else None},
    }


def print_throughput_validation(res: list[dict]) -> None:
    print("\nthroughput cases: closed-loop output tok/s predicted from calibration cases (named per case), "
          "error = predicted / measured - 1")
    print(f"{'case':<40} {'cell':<14} {'C':>3} {'yield':>5} | {'measured':>8} {'predicted':>9} {'error':>7} "
          f"{'at est':>7} | {'TPOT p50':>8} {'interval':>11}  tier")
    for r in res:
        for c in r["cells"]:
            tp = "-" if c["tpot_p50_ms"] is None else f"{c['tpot_p50_ms']:.1f}"
            iv = f"{c['tpot_interval_ms'][0]:.1f}-{c['tpot_interval_ms'][1]:.1f}"
            flag = "  (known outlier)" if c["known_outlier"] else ""
            print(f"{r['case']:<40} {c['cell']:<14} {c['concurrency']:>3} {c['yield']:>5.2f} | {c['measured_tok_s']:>8.1f} "
                  f"{c['predicted_tok_s']:>9.1f} {c['error']:>+7.1%} {c['at_estimate_error']:>+7.1%} | {tp:>8} {iv:>11}  "
                  f"{c['tier']}{flag}")
    seen: dict[str, list[str]] = {}
    for r in res:
        for wmsg in r["warnings"]:
            seen.setdefault(wmsg.split(":")[0] if wmsg.startswith("prefill ratio measured at") else wmsg, []).append(r["case"])
    for wmsg, names in seen.items():
        print(f"warning ({len(names)} case{'s' * (len(names) > 1)}): {wmsg}")
    s = throughput_summary(res)
    if s:
        q = s["quantiles"]
        print(f"{s['cells']} cells: median |error| {s['median_abs_error']:.1%}, p90 {s['p90_abs_error']:.1%}, "
              f"max {s['max_abs_error']:.1%} "
              f"(signed median {s['median_error']:+.1%}, mean {s['mean_error']:+.1%}, "
              f"{s['positive_errors']}/{s['cells']} positive; P10..P90 {q['p10']:+.1%}..{q['p90']:+.1%}), "
              f"{s['within_band']}/{s['cells']} inside the tier's interval (the envelope of the bundled MI308X backtest, "
              f"docs/throughput.md: not an independent test for those cases); uncalibrated (at estimate) median |error| "
              f"{s['at_estimate_median_abs_error']:.1%}")
        cost_parts = ", ".join(f"{c['model']}: {c['ratios']} ratios -> {c['cells']} cells"
                               for c in s["calibration_cost"])
        if cost_parts:
            print(f"calibration cost: {cost_parts}")
        t = s["tpot"]
        if t["cells"]:
            print(f"TPOT p50 inside the printed interval for {t['inside_printed']}/{t['cells']} cells, inside the model's raw "
                  f"(not tier-widened) interval for {t['inside_raw']}/{t['cells']}")
        d = s["decode_only"]
        if d["cells"]:
            print(f"decode-calibrated tier (same decode cases, no prefill case) on {d['cells']} cells: median |error| "
                  f"{d['median_abs_error']:.1%}, error {d['min_error']:+.1%} to {d['max_error']:+.1%}")


# ------------------------------------------------------------------------------------------------ LOSO
def loso_throughput(paths: list[Path], device: dict, *, by_arm: bool = False) -> dict:
    """Leave-one-session-out (or leave-one-arm-out when `by_arm=True`) cross-validation of throughput cases.

    For each held-out session within a (model, scenario, device, tp, ep, rows, chunk) group:
      - `k_dec` comes from external decode calibration cases (`session != held`).
      - `k_pf` is the median of per-donor prefill ratios fitted strictly from the *other* sessions' cold-prefill
        cells (`cached == 0`, `prefill_share >= MIN_BENCH_PREFILL_SHARE`, without filtering `known_outlier`) plus
        any referenced prefill TTFT case whose `session != held`.
      - The asymmetric rate band, symmetric rate band, and median bias are fitted strictly on training-fold cells.
    Model groups with only one session cannot donate a cross-session `k_pf` and are listed under `skipped`.
    """
    all_cases: dict[str, tuple[Path, dict]] = {}
    for p in sorted(paths):
        _need_file(p, "validation case")
        data = _read_json(p, "validation case")
        if not isinstance(data, dict):
            continue
        if data.get("kind") != "throughput" and not (isinstance(data.get("model"), str)
                                                     and isinstance(data.get("layout"), dict)):
            continue
        all_cases[p.stem] = (p, data)

    groups: dict[tuple, list[tuple[str, Path, dict, dict, Model]]] = {}
    loaded_devs: dict[str, dict] = {}
    for stem, (p, case) in sorted(all_cases.items()):
        if case.get("kind") != "throughput":
            continue
        if (not isinstance(case.get("model"), str) or not isinstance(case.get("layout"), dict)
                or not isinstance(case.get("cells"), list)):
            raise ServedfloorError(f"{p.name}: throughput case must have string 'model', object 'layout', and list 'cells'")
        dname = case.get("device")
        if dname is not None and not isinstance(dname, str):
            raise ServedfloorError(f"{p.name}: 'device' must be a string, not {type(dname).__name__}")
        if case.get("scenario") is not None and not isinstance(case.get("scenario"), str):
            raise ServedfloorError(f"{p.name}: 'scenario' must be a string")
        if case.get("session") is not None and not isinstance(case.get("session"), str):
            raise ServedfloorError(f"{p.name}: 'session' must be a string")
        cf_raw = case.get("calibrate_from")
        cc_raw = case.get("calibrate_cells")
        if cf_raw is not None and (not isinstance(cf_raw, list) or not all(isinstance(n, str) for n in cf_raw)):
            raise ServedfloorError(f"{p.name}: 'calibrate_from' must be a list of strings")
        if cc_raw is not None and (not isinstance(cc_raw, list) or not all(isinstance(n, str) for n in cc_raw)):
            raise ServedfloorError(f"{p.name}: 'calibrate_cells' must be a list of strings")
        if dname and dname not in loaded_devs:
            loaded_devs[dname] = load_device(dname)
        dev = loaded_devs[dname] if dname else device
        lay = case["layout"]
        tp, ep = _req_int(lay, "tp", f"{p.name} layout"), _req_int(lay, "ep", f"{p.name} layout")
        rows = _req_int(lay, "rows", f"{p.name} layout")
        chunk = _req_int(lay, "chunk", f"{p.name} layout", default=8192)
        for i, cell in enumerate(case["cells"]):
            if not isinstance(cell, dict) or not isinstance(cell.get("label"), str):
                raise ServedfloorError(f"{p.name}: cells[{i}] must be an object with string 'label'")
            _, _, _, _, _, cy, _ = _check_bench_cell(cell, f"{p.name} cell {cell['label']!r}", chunk)
            check_yield(cy, rows)
        m = Model(case["model"], case.get("scenario"))
        gkey = (m.spec["name"], m.scenario, dev["name"], tp, ep, rows, chunk)
        groups.setdefault(gkey, []).append((stem, p, case, dev, m))

    wl_cache: dict[tuple, Workload] = {}

    def get_wl(m: Model, dev: dict, tp: int, ep: int, rows: int, chunk: int, cell: dict) -> Workload:
        ck = (m.spec["name"], m.scenario, dev["name"], tp, ep, rows, chunk,
              cell["input"], cell.get("cached", 0), cell["output"])
        if ck not in wl_cache:
            wl_cache[ck] = Workload(m, dev, tp=tp, ep=ep, rows=rows, input_len=cell["input"],
                                    cached=cell.get("cached", 0), output=cell["output"], chunk=chunk)
        return wl_cache[ck]

    folds: list[dict] = []
    skipped: list[dict] = []
    all_raw: list[float] = []
    all_adj: list[float] = []
    all_mp: list[float] = []
    in_asym_tot = in_sym_tot = in_fixed_tot = 0

    for (mname, scen, _dname, tp, ep, rows, chunk), items in sorted(groups.items()):
        mlabel = mname + (f" ({scen})" if scen else "")
        by_sess: dict[str, list[tuple[str, Path, dict, dict, Model]]] = {}
        for it in items:
            skey = it[0] if by_arm else (it[2].get("session") or it[0])
            by_sess.setdefault(skey, []).append(it)
        if len(by_sess) < 2:
            only_s = next(iter(by_sess))
            n_c = sum(len([c for c in it[2]["cells"] if c["label"] not in set(it[2].get("calibrate_cells") or [])])
                      for it in by_sess[only_s])
            skipped.append({
                "session": only_s, "model": mlabel, "arms": [it[0] for it in by_sess[only_s]], "cells": n_c,
                "reason": f"only 1 {'arm' if by_arm else 'session'} for {mlabel}; no cross-session prefill-ratio donor",
            })
            continue
        dev, m = items[0][3], items[0][4]
        ref_names = sorted({n for it in items for n in (it[2].get("calibrate_from") or []) if n in all_cases})
        for held, held_items in sorted(by_sess.items()):
            held_arms = {it[0] for it in held_items}
            held_sessions = {it[2].get("session") for it in held_items if it[2].get("session")}
            for n in ref_names:
                rs = all_cases[n][1].get("session")
                if rs is not None and not isinstance(rs, str):
                    raise ServedfloorError(f"{n}: 'session' must be a string")
            # External decode cases (never from held-out session; under by_arm, also exclude cases sharing the arm's session).
            dec_cases = [(n, all_cases[n][1]) for n in ref_names
                         if all_cases[n][1].get("kind") in (None, "decode")
                         and (n if by_arm else (all_cases[n][1].get("session") or n)) != held
                         and not (by_arm and all_cases[n][1].get("session") in held_sessions)]
            if not dec_cases:
                skipped.append({"session": held, "model": mlabel, "arms": sorted(held_arms),
                                "reason": "no external decode calibration cases outside held-out session"})
                continue
            kd = calibration(m, dev, tp=tp, ep=ep, rows=rows, chunk=chunk, cases=dec_cases)["k_dec"]
            kpf_donors: list[tuple[str, float]] = []
            # External prefill TTFT cases (excluded when tagged with the held-out session).
            for n in ref_names:
                pc = all_cases[n][1]
                if pc.get("kind") != "prefill":
                    continue
                if pc.get("session") == held:
                    continue
                if by_arm and pc.get("session") in held_sessions:
                    continue
                cp = calibration(m, dev, tp=tp, ep=ep, rows=rows, chunk=chunk, cases=dec_cases + [(n, pc)])
                kpf_donors.append((n, cp["k_pf"]))
            train_cells: list[tuple[str, dict]] = []
            for s, s_items in sorted(by_sess.items()):
                if s == held:
                    continue
                for stem, _, case, _, _ in s_items:
                    cal_c = set(case.get("calibrate_cells") or [])
                    for cell in case["cells"]:
                        if cell["label"] not in cal_c:
                            train_cells.append((stem, cell))
                        if cell.get("cached", 0) != 0:
                            continue
                        w = get_wl(m, dev, tp, ep, rows, chunk, cell)
                        c, y, meas = cell["concurrency"], cell["yield"], cell["output_tok_s"]
                        kdc = ratio_at(kd, c)[0]
                        try:
                            k = _solve(lambda k: w.tok_s(c, y, kdc, k), meas)
                        except ServedfloorError:
                            continue
                        td, tm, n_ch = w.estimates(c)
                        sh = _closed_loop(td * kdc, tm * k, n_ch, c, w.output, y)["prefill_share"]
                        if sh >= MIN_BENCH_PREFILL_SHARE:
                            kpf_donors.append((f"{stem}:{cell['label']}", k))
            if not kpf_donors:
                skipped.append({"session": held, "model": mlabel, "arms": sorted(held_arms),
                                "reason": "no cold-prefill donor outside held-out session"})
                continue
            if not train_cells:
                skipped.append({"session": held, "model": mlabel, "arms": sorted(held_arms),
                                "reason": "no training-fold scored cells outside held-out session"})
                continue
            kpf_vals = [v for _, v in kpf_donors]
            kpf = statistics.median(kpf_vals)

            # Fit band & bias strictly on training-fold cells.
            train_errs: list[float] = []
            train_mp: list[float] = []
            for _, cell in train_cells:
                w = get_wl(m, dev, tp, ep, rows, chunk, cell)
                p = w.tok_s(cell["concurrency"], cell["yield"], ratio_at(kd, cell["concurrency"])[0], kpf)
                train_errs.append(error_from_rates(p, cell["output_tok_s"]))
                train_mp.append(cell["output_tok_s"] / p - 1.0)
            asym_band = (max(0.0, -min(train_mp)), max(0.0, max(train_mp)))
            sym_half = max(abs(x) for x in train_mp)
            sym_elo = 1.0 / (1.0 + sym_half) - 1.0
            train_bias = statistics.median(train_errs)

            fold_raw: list[float] = []
            fold_adj: list[float] = []
            in_asym = in_sym = in_fixed = 0
            for _, _, case, _, _ in held_items:
                cal_c = set(case.get("calibrate_cells") or [])
                for cell in case["cells"]:
                    if cell["label"] in cal_c:
                        continue
                    w = get_wl(m, dev, tp, ep, rows, chunk, cell)
                    p = w.tok_s(cell["concurrency"], cell["yield"], ratio_at(kd, cell["concurrency"])[0], kpf)
                    meas = cell["output_tok_s"]
                    e = error_from_rates(p, meas)
                    e_adj = error_from_rates(p / (1.0 + train_bias), meas)
                    fold_raw.append(e)
                    fold_adj.append(e_adj)
                    all_mp.append(meas / p - 1.0)
                    if error_in_band(e, asym_band):
                        in_asym += 1
                    if (error_in_band(e, (sym_half, sym_half)) if sym_half < 1.0 else e >= sym_elo - _BAND_EPS):
                        in_sym += 1
                    if error_in_band(e, BANDS["calibrated"]):
                        in_fixed += 1
            if not fold_raw:
                skipped.append({"session": held, "model": mlabel, "arms": sorted(held_arms), "cells": 0,
                                "reason": "no scored cells in held-out session"})
                continue
            all_raw.extend(fold_raw)
            all_adj.extend(fold_adj)
            in_asym_tot += in_asym
            in_sym_tot += in_sym
            in_fixed_tot += in_fixed
            folds.append({
                "session": held, "model": mlabel, "arms": sorted(held_arms), "cells": len(fold_raw),
                "k_pf": kpf, "k_pf_donors": len(kpf_vals), "k_pf_spread": max(kpf_vals) - min(kpf_vals),
                "train_cells": len(train_cells), "train_bias": train_bias,
                "train_asym_rate_band": list(asym_band),
                "train_asym_error_band": list(band_error_bounds(asym_band)),
                "train_sym_rate_band": [sym_half, sym_half],
                "raw": error_quantiles(fold_raw),
                "bias_adjusted": error_quantiles(fold_adj),
                "within_train_asym_band": in_asym,
                "within_train_sym_band": in_sym,
                "within_fixed_15pct_band": in_fixed,
            })

    overall = {
        "mode": "leave-one-arm-out" if by_arm else "leave-one-session-out",
        "folds": len(folds),
        "cells": len(all_raw),
        "skipped_sessions": len(skipped),
        "raw": error_quantiles(all_raw),
        "bias_adjusted": error_quantiles(all_adj),
        "rate_rel_quantiles": _rate_rel_quantiles(all_mp),
        "within_train_asym_band": in_asym_tot,
        "within_train_sym_band": in_sym_tot,
        "within_fixed_15pct_band": in_fixed_tot,
        "note": "k_pf, bands and bias are fitted strictly on training folds; all folds within a model group still share the same external decode stepfit cases when only one decode calibration session exists.",
    }
    return {"overall": overall, "folds": folds, "skipped": skipped}


def print_loso_validation(loso: dict) -> None:
    ov = loso["overall"]
    print(f"\n{ov['mode']} (k_pf, bands and bias fitted on training folds only):")
    print(f"{'session':<22} {'n':>3} {'k_pf':>6} {'donors':>6} {'train asym band':>18} | {'med|e|':>7} {'max|e|':>7} "
          f"{'bias':>7} {'in band':>8} | {'adj med':>7} {'adj bias':>8}")
    for f in loso["folds"]:
        a, b = f["train_asym_rate_band"]
        band_s = f"[{1 - a:.2f}P,{1 + b:.2f}P]"
        rq, aq = f["raw"], f["bias_adjusted"]
        print(f"{f['session']:<22} {f['cells']:>3} {f['k_pf']:>6.3f} {f['k_pf_donors']:>6} {band_s:>18} | "
              f"{rq['p50_abs']:>7.1%} {rq['max_abs']:>7.1%} {rq['p50']:>+7.1%} "
              f"{f['within_train_asym_band']:>3}/{f['cells']:<4} | {aq['p50_abs']:>7.1%} {aq['p50']:>+8.1%}")
    if ov["cells"]:
        rq, aq = ov["raw"], ov["bias_adjusted"]
        print(f"overall ({ov['folds']} folds, {ov['cells']} cells): raw median |error| {rq['p50_abs']:.1%}, "
              f"p90 {rq['p90_abs']:.1%}, max {rq['max_abs']:.1%}, signed median {rq['p50']:+.1%}, "
              f"{ov['within_train_asym_band']}/{ov['cells']} in train-only asym band "
              f"({ov['within_train_sym_band']}/{ov['cells']} sym, {ov['within_fixed_15pct_band']}/{ov['cells']} fixed ±15%); "
              f"train-bias-adjusted median |error| {aq['p50_abs']:.1%}, max {aq['max_abs']:.1%}, "
              f"signed median {aq['p50']:+.1%}")
    for sk in loso.get("skipped", []):
        print(f"skipped {sk['session']} ({sk['model']}): {sk['reason']}")


def load_cases(paths: list[Path]) -> list[tuple[str, dict]]:
    out = []
    for p in paths:
        _need_file(p, "calibration case")
        out.append((p.stem, _read_json(p, "calibration case", expect_dict=True)))
    return out


def parse_bench(spec: str) -> dict:
    """`c=8,input=8192,cached=0,output=1024,yield=3.5,tok_s=300` -> a benchmark cell."""
    keys = {"c": "concurrency", "input": "input", "cached": "cached", "output": "output", "yield": "yield",
            "tok_s": "output_tok_s"}
    cell: dict = {}
    for part in spec.split(","):
        k, _, v = part.partition("=")
        if k.strip() not in keys:
            raise ServedfloorError(f"--bench: unknown key {k!r} (use {', '.join(keys)})")
        if keys[k.strip()] in cell:
            raise ServedfloorError(f"--bench: {k.strip()} given twice in {spec!r}")
        try:
            cell[keys[k.strip()]] = float(v) if k.strip() in ("yield", "tok_s") else int(v)
        except ValueError:
            raise ServedfloorError(f"--bench: {k.strip()}={v!r} is not a number of the right type") from None
    need = {"concurrency", "input", "output", "yield", "output_tok_s"} - set(cell)
    if need:
        raise ServedfloorError(f"--bench: missing {', '.join(sorted(need))}")
    return cell


def run_cli(a) -> int:
    _need_positive(tp=a.tp, ep=a.ep, rows=a.rows, chunk=a.chunk)
    model, dev = Model(a.model, a.scenario), load_device(a.device)
    if a.rows > 1 and a.yield_ is None:
        raise ServedfloorError("--yield is required with --rows > 1: read it from the engine's speculative-decoding "
                               "counters (1 + accepted / drafts); servedfloor does not guess acceptance")
    yld = a.yield_ if a.yield_ is not None else 1.0
    kd: dict[int, list[float]] = {}
    for s in a.decode_ratio or []:
        b, sep, k = s.partition(":")
        if not sep:
            raise ServedfloorError(f"--decode-ratio wants B:K, e.g. 8:1.04 (got {s!r})")
        try:
            kd.setdefault(int(b), []).append(float(k))
        except ValueError:
            raise ServedfloorError(f"--decode-ratio wants B:K, e.g. 8:1.04 (got {s!r})") from None
    pf_ratio = getattr(a, "prefill_ratio", None)
    if isinstance(pf_ratio, list) and len(pf_ratio) == 1:
        pf_ratio = pf_ratio[0]
    replay = bool(getattr(a, "replay", False))
    indexer_tables = bool(getattr(a, "indexer_tables", False))
    q_split = getattr(a, "prefill_q_split", None)
    cal = calibration(model, dev, tp=a.tp, ep=a.ep, rows=a.rows, chunk=a.chunk, cases=load_cases(a.calibrate or []),
                      decode_ratio=kd or None, prefill_ratio=pf_ratio,
                      bench=[parse_bench(s) for s in a.bench or []],
                      replay=replay, indexer_tables=indexer_tables, q_split=q_split)
    w = Workload(model, dev, tp=a.tp, ep=a.ep, rows=a.rows, input_len=a.input, cached=a.cached, output=a.output,
                 chunk=a.chunk, replay=replay, indexer_tables=indexer_tables, q_split=q_split)
    bias = getattr(a, "bias", 0.0)
    yield_grid = getattr(a, "yield_grid", None)
    res = predict(w, cal, a.concurrency, yld, tuple(a.yield_range) if a.yield_range else None,
                  yield_grid=yield_grid, bias=bias)
    print_prediction(w, cal, res)
    if a.json:
        _write_text(a.json, json.dumps({
            "model": str(a.model), "device": dev["name"],
            "calibrated_profile": _calibrated_profile_summary(model),
            "workload": {"tp": a.tp, "ep": a.ep, "rows": a.rows, "input": a.input,
                         "cached": a.cached, "output": a.output, "chunk": a.chunk,
                         "replay": replay, "indexer_tables": indexer_tables, "prefill_q_split": q_split,
                         "yield": yld, "yield_range": a.yield_range, "yield_grid": yield_grid,
                         "bias": bias},
            "calibration": cal,
            "calibration_cost": _calibration_cost(cal, len(res)),
            "results": res,
        }, indent=2) + "\n", "JSON output")
    return 0
