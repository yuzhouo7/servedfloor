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
same stack.  Without them the number is the estimate restated as throughput, not a prediction: on the bundled
benchmarks the measured rate was 0.57-0.97x of it.  docs/throughput.md.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from .core import Model, ServedfloorError, _need_file, decode_step, kernel_estimate, load_device, prefill_run

# Printed interval per calibration tier as (below, above) the point: the envelope of the backtest in
# docs/throughput.md (fitted to those cells, not a confidence interval).
# Decode-only calibration prices prefill with the decode ratio; it ran high where prefill is relatively slower than
# decode (GLM-5.3, up to +39%) and low where it is faster (DeepSeek-V4.1-Flash, -13%), hence the skewed interval.
BANDS = {"calibrated": (0.15, 0.15), "bench-calibrated": (0.30, 0.30), "decode-calibrated": (0.30, 0.20)}
MIN_BENCH_PREFILL_SHARE = 0.20  # a benchmark cell with less prefill than this cannot fit a prefill ratio
TIER_NOTE = {
    "calibrated": "decode ratio per batch + prefill ratio, measured on this stack",
    "bench-calibrated": "one ratio fitted to one measured benchmark cell",
    "decode-calibrated": "decode ratio only; prefill priced with the decode ratio",
    "uncalibrated": "at-estimate throughput: the kernel-level estimate restated as tok/s, NOT a prediction",
}


def decode_est_ms(model: Model, device: dict, *, tp: int, ep: int, batch: int, ctx: int, rows: int) -> float:
    """Kernel-level estimate of one decode step with uniform routing (the routing a throughput prediction assumes)."""
    res = decode_step(model, device, tp=tp, ep=ep, batch=batch, ctx=ctx, rows=rows)
    return kernel_estimate(model, device, res, tp=tp, ep=ep, batch=batch, rows=rows)["kernel_est_ms"]


def prefill_est(model: Model, device: dict, *, tp: int, ep: int, new: int, cached: int, chunk: int,
                decode_batch: int = 0, decode_rows: int = 1, decode_ctx: int | None = None) -> tuple[float, int]:
    run = prefill_run(model, device, tp=tp, ep=ep, new=new, chunk=chunk, cached=cached, decode_batch=decode_batch,
                      decode_rows=decode_rows, decode_ctx=decode_ctx if decode_batch else None)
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
    tps = output / tau * 1e3
    return {"verify_steps": r, "decode_steps": d, "engine_ms_per_request": tau, "output_tok_s": tps,
            "e2e_mean_s": c * output / tps, "prefill_share": t_mix / tau,
            "tpot_ms": {"decode_only": t_dec / yld,
                        "interleaved": ((c - 1) * t_mix + max(0.0, r - others) * t_dec) / (output - 1)}}


class Workload:
    def __init__(self, model: Model, device: dict, *, tp: int, ep: int, rows: int, input_len: int, cached: int,
                 output: int, chunk: int = 8192):
        if input_len < 1 or output < 2 or not 0 <= cached < input_len or chunk < 1:
            raise ServedfloorError(f"throughput needs input >= 1, output >= 2, 0 <= cached < input, chunk >= 1 "
                                   f"(got input={input_len}, cached={cached}, output={output}, chunk={chunk})")
        self.model, self.device = model, device
        self.tp, self.ep, self.rows = tp, ep, rows
        self.input, self.cached, self.output, self.chunk = input_len, cached, output, chunk
        self.new = input_len - cached
        self.ctx = int(input_len + output / 2)
        self._est: dict[int, tuple[float, float, int]] = {}

    def estimates(self, c: int) -> tuple[float, float, int]:
        """(decode step est ms at batch c, prefill-with-(c-1)-decoders est ms, chunks)."""
        if c not in self._est:
            kw = dict(tp=self.tp, ep=self.ep)
            t_dec = decode_est_ms(self.model, self.device, batch=c, ctx=self.ctx, rows=self.rows, **kw)
            t_mix, n = prefill_est(self.model, self.device, new=self.new, cached=self.cached, chunk=self.chunk,
                                   decode_batch=c - 1, decode_rows=self.rows, decode_ctx=self.ctx, **kw)
            self._est[c] = (t_dec, t_mix, n)
        return self._est[c]

    def tok_s(self, c: int, yld: float, k_dec: float, k_pf: float) -> float:
        t_dec, t_mix, n = self.estimates(c)
        return _closed_loop(t_dec * k_dec, t_mix * k_pf, n, c, self.output, yld)["output_tok_s"]


def check_yield(yld: float, rows: int, yield_range: tuple[float, float] | None = None) -> None:
    if not 1 <= yld <= rows:
        raise ServedfloorError(f"yield must be between 1 and rows ({rows}): output tokens per request per verify step "
                               f"(got {yld})")
    if yield_range is not None and not 1 <= yield_range[0] <= yld <= yield_range[1] <= rows:
        raise ServedfloorError(f"--yield-range needs 1 <= LO <= yield <= HI <= rows (got {yield_range}, yield {yld}, "
                               f"rows {rows})")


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


def calibration(model: Model, device: dict, *, tp: int, ep: int, rows: int, chunk: int = 8192,
                cases: list[tuple[str, dict]] = (), decode_ratio: dict[int, float] | None = None,
                prefill_ratio: float | None = None, bench: list[dict] = ()) -> dict:
    """Ratios from measured decode-step cases (k_dec per batch), prefill TTFT cases (k_pf) and benchmark cells.

    A benchmark cell fits k_pf when decode ratios are known, otherwise one ratio for both phases.
    """
    k_dec: dict[int, list[float]] = {}
    k_pf: list[float] = []
    pf_new: list[int] = []
    pf_ctx: list[int] = []
    sources, warns = [], []
    for name, case in cases:
        cm = Model(case["model"], case.get("scenario"))
        if not _same(cm, model):
            raise ServedfloorError(f"calibration case {name} is for {cm.spec['name']}, not {model.spec['name']}")
        lay = case["layout"]
        if cm.scenario != model.scenario:
            raise ServedfloorError(f"calibration case {name} uses scenario {cm.scenario or 'default'}, the prediction "
                                   f"{model.scenario or 'default'}: ratios do not carry across engine paths")
        if case.get("device") and load_device(case["device"])["name"] != device["name"]:
            raise ServedfloorError(f"calibration case {name} was measured on {case['device']}, the prediction is for "
                                   f"{device['name']}")
        if (lay["tp"], lay["ep"]) != (tp, ep):
            warns.append(f"calibration case {name} is TP{lay['tp']}/EP{lay['ep']}, the prediction TP{tp}/EP{ep}")
        if case.get("kind") == "prefill":
            if not case.get("measured_ttft_s"):
                raise ServedfloorError(f"prefill calibration case {name} has no measured_ttft_s")
            est, _ = prefill_est(cm, device, tp=lay["tp"], ep=lay["ep"], new=lay["new"], cached=lay.get("cached", 0),
                                 chunk=lay.get("chunk", chunk))
            k = case["measured_ttft_s"] * 1e3 / est
            k_pf.append(k)
            pf_new.append(lay["new"])
            pf_ctx.append(lay["new"] + lay.get("cached", 0))
            sources.append({"case": name, "kind": "prefill", "new": lay["new"], "ratio": round(k, 3)})
        elif case.get("kind") in (None, "decode"):
            if not case.get("measured_step_ms"):
                raise ServedfloorError(f"decode calibration case {name} has no measured_step_ms")
            if lay["rows"] != rows:
                warns.append(f"calibration case {name} verifies {lay['rows']} rows per request, the prediction {rows}")
            est = decode_est_ms(cm, device, tp=lay["tp"], ep=lay["ep"], batch=lay["batch"], ctx=lay["ctx"],
                                rows=lay["rows"])
            k = case["measured_step_ms"] / est
            k_dec.setdefault(lay["batch"], []).append(k)
            sources.append({"case": name, "kind": "decode", "batch": lay["batch"], "ratio": round(k, 3)})
        else:
            raise ServedfloorError(f"calibration case {name}: kind {case.get('kind')!r} cannot calibrate")
    kd = {b: statistics.mean(v) for b, v in k_dec.items()}
    for b, v in (decode_ratio or {}).items():
        if b < 1 or not math.isfinite(v) or v <= 0:
            raise ServedfloorError(f"--decode-ratio {b}:{v}: the batch must be >= 1 and the ratio finite and > 0")
        kd[b] = v
        sources.append({"case": "--decode-ratio", "kind": "decode", "batch": b, "ratio": v})
    kp = statistics.mean(k_pf) if k_pf else None
    if prefill_ratio is not None:
        if not math.isfinite(prefill_ratio) or prefill_ratio <= 0:
            raise ServedfloorError(f"--prefill-ratio {prefill_ratio}: must be finite and > 0")
        kp = prefill_ratio
        sources.append({"case": "--prefill-ratio", "kind": "prefill", "ratio": prefill_ratio})
    scalar = None
    shapes: dict[tuple, dict] = {}
    for cell in bench:
        key = (cell["concurrency"], cell["input"], cell.get("cached", 0), cell["output"], cell["yield"], cell.get("chunk", chunk))
        if key in shapes:
            raise ServedfloorError(f"--bench: two cells describe the same shape (C{key[0]}, input {key[1]}, cached {key[2]}, "
                                   f"output {key[3]}, yield {key[4]:g}) with tok_s {shapes[key]['output_tok_s']:g} and "
                                   f"{cell['output_tok_s']:g}; give one (their mean, if they are repeats)")
        shapes[key] = cell
        w = Workload(model, device, tp=tp, ep=ep, rows=rows, input_len=cell["input"], cached=cell.get("cached", 0),
                     output=cell["output"], chunk=cell.get("chunk", chunk))
        c, y, meas = cell["concurrency"], cell["yield"], cell["output_tok_s"]
        tag = cell.get("label", f"C{c} in {cell['input']} cached {cell.get('cached', 0)}")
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
    return {"tier": tier, "k_dec": kd, "k_pf": kp, "scalar": scalar, "prefill_new": pf_new, "prefill_ctx": pf_ctx, "sources": sources,
            "warnings": warns}


def predict(w: Workload, cal: dict, concurrency: list[int], yld: float, yield_range: tuple[float, float] | None = None
            ) -> list[dict]:
    tier = cal["tier"]
    band = BANDS.get(tier)
    check_yield(yld, w.rows, yield_range)
    out = []
    for c in concurrency:
        if c < 1:
            raise ServedfloorError(f"concurrency must be >= 1 (got {c})")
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
        t_dec, t_mix, n = w.estimates(c)
        pt = _closed_loop(t_dec * kd, t_mix * kp, n, c, w.output, yld)
        at_est = _closed_loop(t_dec, t_mix, n, c, w.output, yld)["output_tok_s"]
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
        lo = hi = None
        tpot = dict(pt["tpot_ms"])
        if band is not None and not prefill_bound:
            ylo, yhi = yield_range or (yld, yld)
            lo = _closed_loop(t_dec * kd, t_mix * kp, n, c, w.output, ylo)["output_tok_s"] * (1 - band[0])
            hi = _closed_loop(t_dec * kd, t_mix * kp, n, c, w.output, yhi)["output_tok_s"] * (1 + band[1])
            # a rate band of (-a, +b) is a time band of (1/(1+b), 1/(1-a))
            tpot = {"decode_only": tpot["decode_only"] / (1 + band[1]), "interleaved": tpot["interleaved"] / (1 - band[0])}
        out.append({"concurrency": c, "yield": yld, "tier": tier, "band": band,
                    "ratios": {"k_dec": kd, "k_pf": kp},
                    "estimate": {"t_dec_ms": t_dec, "t_mix_ms": t_mix, "chunks": n},
                    "output_tok_s": {"low": lo, "point": pt["output_tok_s"], "high": hi},
                    "at_estimate_tok_s": at_est, "tok_s_per_request": pt["output_tok_s"] / c,
                    "e2e_mean_s": pt["e2e_mean_s"], "tpot_ms": tpot, "tpot_ms_point": pt["tpot_ms"], "prefill_share": pt["prefill_share"],
                    "steps": {"verify_per_request": pt["verify_steps"], "decode_only_per_request": pt["decode_steps"]},
                    "warnings": warns})
    return out


def print_prediction(w: Workload, cal: dict, res: list[dict]) -> None:
    m = w.model
    scen = f" ({m.scenario})" if m.scenario else ""
    print(f"{m.spec['name']}{scen} on {w.device['name']}  TP{w.tp}/EP{w.ep}  rows {w.rows}  closed loop: input {w.input} "
          f"(cached {w.cached}), output {w.output}, chunk {w.chunk}, yield {res[0]['yield']:g}")
    print(f"calibration: {cal['tier']} - {TIER_NOTE[cal['tier']]}")
    for s in cal["sources"]:
        print(f"  {s['kind']:<22} {s['case']:<34} ratio {s['ratio']:.3f}" + (f" at B{s['batch']}" if "batch" in s else ""))
    if cal["tier"] == "uncalibrated":
        print("  on the bundled MI308X benchmarks the measured rate was 0.57-0.97x this number; calibrate with "
              "--calibrate or --bench before using it")
    band = res[0]["band"]
    head = "output tok/s" + ((f" (±{band[0]:.0%})" if band[0] == band[1] else f" (-{band[0]:.0%}/+{band[1]:.0%})")
                             if band else " at estimate")
    print(f"{'C':>4} | {head:>26} {'per req':>8} {'E2E s':>7} {'TPOT ms':>13} {'prefill':>8} | {'k_dec':>5} {'k_pf':>5} "
          f"{'dec ms':>7} {'mix ms':>7}")
    for r in res:
        t = r["output_tok_s"]
        rng = f"{t['low']:.0f}-{t['high']:.0f} ({t['point']:.0f})" if t["low"] is not None else f"{t['point']:.0f}"
        tp = r["tpot_ms"]
        print(f"{r['concurrency']:>4} | {rng:>26} {r['tok_s_per_request']:>8.1f} {r['e2e_mean_s']:>7.1f} "
              f"{tp['decode_only']:>5.1f}-{tp['interleaved']:<7.1f} {r['prefill_share']:>8.0%} | "
              f"{r['ratios']['k_dec']:>5.2f} {r['ratios']['k_pf']:>5.2f} {r['estimate']['t_dec_ms']:>7.1f} "
              f"{r['estimate']['t_mix_ms']:>7.1f}")
    for wmsg in cal["warnings"] + sorted({x for r in res for x in r["warnings"]}):
        print(f"warning: {wmsg}")
    print("closed loop, fixed lengths, every request decodes to the full output; no queueing, arrivals or "
          "variable lengths. TPOT: decode-only to fully interleaved with other requests' prefill.")
    if band and any(r["output_tok_s"]["low"] is not None for r in res):
        print("interval: the envelope of this tier's errors on the bundled MI308X backtest (docs/throughput.md), "
              "not a confidence interval")


# ------------------------------------------------------------------------------------------------ validation
def validate_throughput(path: Path, case: dict, device: dict, siblings: dict[str, dict]) -> dict:
    """Score a `"kind": "throughput"` case: calibrate from the named sibling cases and the case's own calibration
    cells, then predict every other cell.  A case may not calibrate from itself except through `calibrate_cells`,
    which are excluded from scoring."""
    lay = case["layout"]
    model = Model(case["model"], case.get("scenario"))
    names = case.get("calibrate_from", [])
    if path.stem in names:
        raise ServedfloorError(f"{path.name}: a throughput case cannot calibrate from itself")
    missing = [n for n in names if n not in siblings]
    if missing:
        raise ServedfloorError(f"{path.name}: calibration cases not found next to it: {', '.join(missing)}")
    cal_cells = set(case.get("calibrate_cells", []))
    labels = [c["label"] for c in case["cells"]]
    if not cal_cells <= set(labels):
        raise ServedfloorError(f"{path.name}: calibrate_cells {sorted(cal_cells - set(labels))} not in cells")
    chunk = lay.get("chunk", 8192)
    cal = calibration(model, device, tp=lay["tp"], ep=lay["ep"], rows=lay["rows"], chunk=chunk,
                      cases=[(n, siblings[n]) for n in names],
                      bench=[dict(c, chunk=chunk) for c in case["cells"] if c["label"] in cal_cells])
    dec_names = [n for n in names if siblings[n].get("kind") in (None, "decode")]
    cal_dec = (calibration(model, device, tp=lay["tp"], ep=lay["ep"], rows=lay["rows"], chunk=chunk,
                           cases=[(n, siblings[n]) for n in dec_names]) if dec_names else None)
    rows = []
    for cell in case["cells"]:
        if cell["label"] in cal_cells:
            continue
        w = Workload(model, device, tp=lay["tp"], ep=lay["ep"], rows=lay["rows"], input_len=cell["input"],
                     cached=cell.get("cached", 0), output=cell["output"], chunk=chunk)
        r = predict(w, cal, [cell["concurrency"]], cell["yield"])[0]
        meas = cell["output_tok_s"]
        tpot = cell.get("tpot_ms_p50")
        dec_err = (predict(w, cal_dec, [cell["concurrency"]], cell["yield"])[0]["output_tok_s"]["point"] / meas - 1
                   if cal_dec else None)
        rows.append({"case": path.stem, "cell": cell["label"], "concurrency": cell["concurrency"],
                     "input": cell["input"], "cached": cell.get("cached", 0), "output": cell["output"],
                     "yield": cell["yield"], "measured_tok_s": meas, "predicted_tok_s": r["output_tok_s"]["point"],
                     "at_estimate_tok_s": r["at_estimate_tok_s"], "tier": r["tier"], "band": r["band"],
                     "error": r["output_tok_s"]["point"] / meas - 1, "at_estimate_error": r["at_estimate_tok_s"] / meas - 1,
                     "tpot_p50_ms": tpot, "tpot_interval_ms": [r["tpot_ms"]["decode_only"], r["tpot_ms"]["interleaved"]],
                     "tpot_inside": None if tpot is None else
                     r["tpot_ms"]["decode_only"] <= tpot <= r["tpot_ms"]["interleaved"],
                     "tpot_inside_raw": None if tpot is None else
                     r["tpot_ms_point"]["decode_only"] <= tpot <= r["tpot_ms_point"]["interleaved"],
                     "prefill_share": r["prefill_share"], "known_outlier": cell.get("known_outlier"),
                     "decode_only_error": dec_err,
                     "warnings": r["warnings"]})
    return {"case": path.stem, "label": case.get("label"), "calibration": cal, "cells": rows,
            "warnings": cal["warnings"] + sorted({x for c in rows for x in c.pop("warnings")})}


def throughput_summary(res: list[dict]) -> dict:
    cells = [c for r in res for c in r["cells"]]
    if not cells:
        return {}
    err = sorted(abs(c["error"]) for c in cells)
    inside = [c for c in cells if c["band"] is not None
              and c["predicted_tok_s"] * (1 - c["band"][0]) <= c["measured_tok_s"] <= c["predicted_tok_s"] * (1 + c["band"][1])]
    dec = [c["decode_only_error"] for c in cells if c["decode_only_error"] is not None]
    tp = [c for c in cells if c["tpot_inside"] is not None]
    return {"cells": len(cells), "median_abs_error": statistics.median(err), "max_abs_error": err[-1],
            "within_band": len(inside),
            "tpot": {"cells": len(tp), "inside_printed": sum(c["tpot_inside"] for c in tp),
                     "inside_raw": sum(c["tpot_inside_raw"] for c in tp)},
            "at_estimate_median_abs_error": statistics.median(abs(c["at_estimate_error"]) for c in cells),
            "decode_only": {"cells": len(dec), "median_abs_error": statistics.median(map(abs, dec)) if dec else None,
                            "min_error": min(dec) if dec else None, "max_error": max(dec) if dec else None}}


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
        print(f"{s['cells']} cells: median |error| {s['median_abs_error']:.1%}, max {s['max_abs_error']:.1%}, "
              f"{s['within_band']}/{s['cells']} inside the tier's interval (the envelope of the bundled MI308X backtest, "
              f"docs/throughput.md: not an independent test for those cases); uncalibrated (at estimate) median |error| "
              f"{s['at_estimate_median_abs_error']:.1%}")
        t = s["tpot"]
        if t["cells"]:
            print(f"TPOT p50 inside the printed interval for {t['inside_printed']}/{t['cells']} cells, inside the model's raw "
                  f"(not tier-widened) interval for {t['inside_raw']}/{t['cells']}")
        d = s["decode_only"]
        if d["cells"]:
            print(f"decode-calibrated tier (same decode cases, no prefill case) on {d['cells']} cells: median |error| "
                  f"{d['median_abs_error']:.1%}, error {d['min_error']:+.1%} to {d['max_error']:+.1%}")


def load_cases(paths: list[Path]) -> list[tuple[str, dict]]:
    out = []
    for p in paths:
        _need_file(p, "calibration case")
        out.append((p.stem, json.loads(p.read_text(encoding="utf-8"))))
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
    model, dev = Model(a.model, a.scenario), load_device(a.device)
    if a.rows > 1 and a.yield_ is None:
        raise ServedfloorError("--yield is required with --rows > 1: read it from the engine's speculative-decoding "
                               "counters (1 + accepted / drafts); servedfloor does not guess acceptance")
    yld = a.yield_ if a.yield_ is not None else 1.0
    kd = {}
    for s in a.decode_ratio or []:
        b, _, k = s.partition(":")
        try:
            kd[int(b)] = float(k)
        except ValueError:
            raise ServedfloorError(f"--decode-ratio wants B:K, e.g. 8:1.04 (got {s!r})") from None
    cal = calibration(model, dev, tp=a.tp, ep=a.ep, rows=a.rows, chunk=a.chunk, cases=load_cases(a.calibrate or []),
                      decode_ratio=kd or None, prefill_ratio=a.prefill_ratio,
                      bench=[parse_bench(s) for s in a.bench or []])
    w = Workload(model, dev, tp=a.tp, ep=a.ep, rows=a.rows, input_len=a.input, cached=a.cached, output=a.output,
                 chunk=a.chunk)
    res = predict(w, cal, a.concurrency, yld, tuple(a.yield_range) if a.yield_range else None)
    print_prediction(w, cal, res)
    if a.json:
        a.json.write_text(json.dumps({"model": str(a.model), "device": dev["name"],
                                      "workload": {"tp": a.tp, "ep": a.ep, "rows": a.rows, "input": a.input,
                                                   "cached": a.cached, "output": a.output, "chunk": a.chunk,
                                                   "yield": yld, "yield_range": a.yield_range},
                                      "calibration": cal, "results": res}, indent=2) + "\n", encoding="utf-8")
    return 0
