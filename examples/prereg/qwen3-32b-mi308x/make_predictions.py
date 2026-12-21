#!/usr/bin/env python3
"""Pre-registration qwen3-32b-mi308x: the estimates and the baselines, before any measurement of this model.

Usage:
  python3 examples/prereg/qwen3-32b-mi308x/make_predictions.py --out predictions.json
      zero-shot tier and the baselines, from the bundled data at the freeze commit
  python3 examples/prereg/qwen3-32b-mi308x/make_predictions.py --device <collected>.json --out collect-tier.json
      collect tier: the same cells priced with a device profile that servedfloor-collect measured on the serving node
      at this model's shapes before the serving measurement starts (run by the measurement card, hashed in its receipt)

Stdlib only; deterministic. Nothing here reads a measurement of Qwen3-32B.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from servedfloor import core  # noqa: E402

MODEL = "qwen3-32b"
TP = 4
CHUNK = 8192
OUT_TOKENS = 900
DECODE = [(b, ctx) for ctx in (2450, 8450) for b in (1, 2, 4, 8, 16, 32)] + [(b, 16450) for b in (1, 4, 16)]
PREFILL = (1024, 2048, 4096, 8192, 16384)
BASELINES = (
    "roofline x k(device)",
    "roofline x k(device, phase)",
    "roofline affine(device, phase)",
    "nearest row, roofline-scaled",
)


def cell_ids() -> list[str]:
    return [f"decode-b{b}-ctx{ctx}" for b, ctx in DECODE] + [f"prefill-{n}" for n in PREFILL]


def estimate(device: dict) -> dict[str, dict]:
    mod = core.Model(MODEL)
    out = {}
    for b, ctx in DECODE:
        ds = core.decode_step(mod, device, tp=TP, ep=1, batch=b, ctx=ctx, rows=1)
        ke = core.kernel_estimate(mod, device, ds, tp=TP, ep=1, batch=b, rows=1)
        out[f"decode-b{b}-ctx{ctx}"] = {
            "phase": "decode", "batch": b, "ctx": ctx,
            "roofline_ms": round(ds["roofline_ms"], 4), "kernel_est_ms": round(ke["kernel_est_ms"], 4),
            "classes_ms": {k: round(v["ms"], 4) for k, v in sorted(ke["classes"].items())},
            "gemm_shares": {k: round(v, 4) for k, v in sorted(ke["gemm_shares"].items())},
        }
    for n in PREFILL:
        run = core.prefill_run(mod, device, tp=TP, ep=1, new=n, chunk=CHUNK)
        out[f"prefill-{n}"] = {"phase": "prefill", "new": n, "ctx": n,
                               "roofline_ms": round(run["roofline_ms"], 4), "kernel_est_ms": round(run["kernel_est_ms"], 4),
                               "gemm_shares": {k: round(v, 4) for k, v in sorted(run["gemm_shares"].items())}}
    return out


def public_mi308x_rows(device: dict) -> list[dict]:
    """Every MI308X step measurement public at the freeze commit, with its roofline at this commit."""
    cases = sorted((ROOT / "examples" / "validation").glob("*.json"))
    val = core.validate_cases(cases, device)
    rows = [{"case": r["case"], "phase": r["phase"], "batch": r["batch"] or 0, "ctx": r["ctx"],
             "roofline_ms": r["roofline_ms"], "measured_ms": r["measured_ms"]}
            for r in val["cases"] if r["device"] == "mi308x" and r.get("measured_ms")]
    d = ROOT / "examples" / "prereg" / "qwen3-4b-mi308x"
    sc = json.loads((d / "results" / "score.json").read_text(encoding="utf-8"))["results"]
    mod = core.Model("qwen3-4b")
    for cell, r in sc.items():
        if cell.startswith("decode"):
            b = int(cell.split("-b")[-1])
            roof = core.decode_step(mod, device, tp=1, ep=1, batch=b, ctx=2450, rows=1)["roofline_ms"]
            rows.append({"case": f"qwen3-4b-mi308x/{cell}", "phase": "decode", "batch": b, "ctx": 2450,
                         "roofline_ms": roof, "measured_ms": r["step_ms"]})
        else:
            n = int(cell.split("-")[-1])
            roof = core.prefill_run(mod, device, tp=1, ep=1, new=n, chunk=CHUNK)["roofline_ms"]
            rows.append({"case": f"qwen3-4b-mi308x/{cell}", "phase": "prefill", "batch": 0, "ctx": n,
                         "roofline_ms": roof, "measured_ms": r["ttft_ms"]})
    return rows


def baselines(cells: dict[str, dict], rows: list[dict]) -> dict[str, dict[str, float]]:
    gap = [r["measured_ms"] / r["roofline_ms"] for r in rows]
    out: dict[str, dict[str, float]] = {m: {} for m in BASELINES}
    for cid, c in cells.items():
        same = [r for r in rows if r["phase"] == c["phase"]]
        g_same = [r["measured_ms"] / r["roofline_ms"] for r in same]
        roof = c["roofline_ms"]
        slope, icpt = statistics.linear_regression([r["roofline_ms"] for r in same], [r["measured_ms"] for r in same])
        if c["phase"] == "decode":
            nn = min(same, key=lambda r: (abs(math.log(r["batch"] / c["batch"])), abs(math.log(r["ctx"] / c["ctx"]))))
        else:
            nn = min(same, key=lambda r: abs(math.log(r["ctx"] / c["ctx"])))
        out["roofline x k(device)"][cid] = round(roof * statistics.median(gap), 4)
        out["roofline x k(device, phase)"][cid] = round(roof * statistics.median(g_same), 4)
        out["roofline affine(device, phase)"][cid] = round(icpt + slope * roof, 4)
        out["nearest row, roofline-scaled"][cid] = round(roof * nn["measured_ms"] / nn["roofline_ms"], 4)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", help="collected device profile (collect tier); default: bundled mi308x (zero-shot tier)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.device:
        dev = core.load_device(args.device)
        doc = {"schema": "servedfloor-prereg-tier/v1", "id": "qwen3-32b-mi308x", "tier": "collect",
               "servedfloor": core.__version__, "device": dev.get("name"), "estimates": estimate(dev)}
    else:
        dev = core.load_device("mi308x")
        cells = estimate(dev)
        rows = public_mi308x_rows(dev)
        doc = {"schema": "servedfloor-prereg/v2", "id": "qwen3-32b-mi308x", "tier": "zero-shot",
               "servedfloor": core.__version__, "cells": cell_ids(), "estimates": cells,
               "baseline_rows": rows, "baselines": baselines(cells, rows)}
    Path(args.out).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"{doc['tier']}: {len(doc['estimates'])} cells -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
