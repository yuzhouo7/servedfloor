#!/usr/bin/env python3
"""Score the 15 pre-registered step cells against one-line baselines.

Usage: python3 examples/prereg/baselines/baselines.py

Each baseline uses only what was bundled at the pre-registration push (insample-4a8c669.json):
the 16 measured step rows and their roofline bounds. The servedfloor column is the frozen
`kernel_est_ms` in predictions.json. Error is `measured / estimate - 1`, as in the pre-registered
scoring. The baselines were defined on 2026-12-21, after the outcomes were known (the affine one
after a review pointed out it was missing), so picking the best of them favours the baselines,
not servedfloor.

Read-only and stdlib-only.
"""
from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PREREGS = (("qwen3-a30", "a30"), ("qwen3-4b-mi308x", "mi308x"))
METHODS = (
    "servedfloor",
    "roofline",
    "roofline x k(device, phase)",
    "roofline x k(device)",
    "roofline x k(all rows)",
    "nearest row, roofline-scaled",
    "roofline affine(device, phase)",
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_cells(root: Path = ROOT) -> list[dict]:
    cells = []
    for name, device in PREREGS:
        d = root / "examples" / "prereg" / name
        est = _load_json(d / "predictions.json")["estimates"]
        for cell, r in _load_json(d / "results" / "score.json")["results"].items():
            e = est[cell]
            phase = "prefill" if "prefill" in cell else "decode"
            # Both protocols decode with 2,000-token prompts and 900 tokens out (--ctx 2450).
            ctx = e.get("ctx") or e.get("new") or (2450 if phase == "decode" else int(re.search(r"(\d+)$", cell).group(1)))
            batch = e.get("batch") or (int(re.search(r"-b(\d+)", cell).group(1)) if phase == "decode" else None)
            cells.append({
                "cell": cell, "device": device, "phase": phase, "batch": batch, "ctx": ctx,
                "roofline_ms": e["roofline_ms"], "kernel_est_ms": e["kernel_est_ms"],
                "measured_ms": r.get("step_ms") or r["ttft_ms"],
            })
    return cells


def _gap(r: dict) -> float:
    return r["measured_ms"] / r["roofline_ms"]


def _nearest(rows: list[dict], cell: dict) -> dict:
    if cell["phase"] == "decode":
        return min(rows, key=lambda r: (abs(math.log(r["batch"] / cell["batch"])), abs(math.log(r["ctx"] / cell["ctx"]))))
    return min(rows, key=lambda r: abs(math.log(r["ctx"] / cell["ctx"])))


def _affine(rows: list[dict], roof: float) -> float:
    """Least-squares `a + b * roofline` over the rows: a fixed per-step overhead plus a scaled roofline."""
    b, a = statistics.linear_regression([r["roofline_ms"] for r in rows], [r["measured_ms"] for r in rows])
    return a + b * roof


def predict(cell: dict, rows: list[dict]) -> dict[str, float]:
    same_dp = [r for r in rows if r["device"] == cell["device"] and r["phase"] == cell["phase"]]
    same_d = [r for r in rows if r["device"] == cell["device"]]
    roof = cell["roofline_ms"]
    return {
        "servedfloor": cell["kernel_est_ms"],
        "roofline": roof,
        "roofline x k(device, phase)": roof * statistics.median(_gap(r) for r in same_dp),
        "roofline x k(device)": roof * statistics.median(_gap(r) for r in same_d),
        "roofline x k(all rows)": roof * statistics.median(_gap(r) for r in rows),
        "nearest row, roofline-scaled": roof * _gap(_nearest(same_dp, cell)),
        "roofline affine(device, phase)": _affine(same_dp, roof),
    }


def _summary(errs: list[float]) -> dict:
    a = [abs(e) for e in errs]
    return {"n": len(a), "med_abs": statistics.median(a), "max_abs": max(a),
            "le10": sum(x <= 0.10 for x in a), "gt20": sum(x > 0.20 for x in a),
            "med_signed": statistics.median(errs)}


def compare(root: Path = ROOT) -> dict:
    rows = _load_json(HERE / "insample-4a8c669.json")["rows"]
    cells = load_cells(root)
    per_cell = []
    for c in cells:
        p = predict(c, rows)
        per_cell.append({**c, "errors": {m: c["measured_ms"] / p[m] - 1.0 for m in METHODS}})
    methods = {}
    for m in METHODS:
        s = _summary([c["errors"][m] for c in per_cell])
        for dev in ("a30", "mi308x"):
            s[dev] = _summary([c["errors"][m] for c in per_cell if c["device"] == dev])
        for ph in ("decode", "prefill"):
            s[ph] = _summary([c["errors"][m] for c in per_cell if c["phase"] == ph])
        methods[m] = s
    baselines = [m for m in METHODS if m != "servedfloor"]
    best = {"all": min(baselines, key=lambda m: methods[m]["med_abs"])}
    best.update({dev: min(baselines, key=lambda m: methods[m][dev]["med_abs"]) for dev in ("a30", "mi308x")})
    return {"cells": per_cell, "methods": methods, "best_baseline": best, "insample_rows": len(rows)}


def main() -> int:
    res = compare()
    print(f"{len(res['cells'])} pre-registered step cells; baselines fitted on the {res['insample_rows']} step rows bundled at 4a8c669")
    print(f"{'method':30s} {'med|e|':>7s} {'max|e|':>7s} {'<=10%':>6s} {'>20%':>5s} {'A30 med':>8s} {'MI308X med':>10s} {'MI308X<=10%':>11s} {'signed med':>10s}")
    for m, s in res["methods"].items():
        print(f"{m:30s} {s['med_abs']:6.1%} {s['max_abs']:7.1%} {s['le10']:3d}/{s['n']} {s['gt20']:3d}/{s['n']} "
              f"{s['a30']['med_abs']:8.1%} {s['mi308x']['med_abs']:10.1%} {s['mi308x']['le10']:8d}/{s['mi308x']['n']} "
              f"{s['med_signed']:+10.1%}")
    print()
    short = ("sf", "roof", "k(d,ph)", "k(d)", "k(all)", "nearest", "affine")
    print(f"{'cell':22s} {'device':7s} {'measured':>9s} " + " ".join(f"{s:>8s}" for s in short))
    for c in res["cells"]:
        print(f"{c['cell']:22s} {c['device']:7s} {c['measured_ms']:9.2f} " + " ".join(f"{c['errors'][m]:+8.1%}" for m in METHODS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
