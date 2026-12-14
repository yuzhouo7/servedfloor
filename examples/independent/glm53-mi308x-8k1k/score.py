#!/usr/bin/env python3
"""Score the registered predictions against the measured cells: python3 score.py [--out score.json]

Reads predictions.json and cases/glm53-indep-tput-8k1k-{mtp,nospec}.json next to this file. Per cell:
error = predicted / measured - 1, and whether the measured output tok/s is inside the registered interval.
MTP cells are also read off the registered by_yield table at the measured yield (linear interpolation).
"""
import argparse
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def interp_by_yield(table, y):
    if not table:
        return None
    t = sorted(table, key=lambda r: r[0])
    if not t[0][0] <= y <= t[-1][0]:
        return None
    for a, b in zip(t, t[1:]):
        if a[0] <= y <= b[0]:
            f = 0.0 if b[0] == a[0] else (y - a[0]) / (b[0] - a[0])
            return [a[i] + f * (b[i] - a[i]) for i in (1, 2, 3)]
    return t[0][1:4]


def score_cell(entry, measured, y):
    p = entry["predicted_tok_s"]
    lo, hi = entry["interval_tok_s"]
    out = {"measured_tok_s": measured, "measured_yield": y, "predicted_tok_s": p,
           "assumed_yield": entry.get("assumed_yield"), "tier": entry.get("tier"),
           "error": p / measured - 1, "interval_tok_s": [lo, hi], "inside_interval": lo <= measured <= hi}
    at = interp_by_yield(entry.get("by_yield"), y)
    if at is not None:
        out["at_measured_yield"] = {"predicted_tok_s": at[0], "error": at[0] / measured - 1, "interval_tok_s": at[1:],
                                    "inside_interval": at[1] <= measured <= at[2]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "score.json")
    a = ap.parse_args()
    pred = json.loads((HERE / "predictions.json").read_text(encoding="utf-8"))
    scores = {}
    for boot in ("mtp", "nospec"):
        case = json.loads((HERE / "cases" / f"glm53-indep-tput-8k1k-{boot}.json").read_text(encoding="utf-8"))
        for cell in case["cells"]:
            scores.setdefault(boot, {})[cell["label"]] = score_cell(pred["boots"][boot][cell["label"]],
                                                                    cell["output_tok_s"], cell["yield"])
    cells = [s for b in scores.values() for s in b.values()]
    at = [s["at_measured_yield"] for s in cells if "at_measured_yield" in s]
    summary = {
        "registered": {"cells": len(cells), "inside_interval": sum(s["inside_interval"] for s in cells),
                       "median_abs_error": statistics.median(abs(s["error"]) for s in cells),
                       "max_abs_error": max(abs(s["error"]) for s in cells),
                       "predicted_above_measured": sum(s["error"] > 0 for s in cells)},
        "mtp_at_measured_yield": {"cells": len(at), "inside_interval": sum(x["inside_interval"] for x in at),
                                  "median_abs_error": statistics.median(abs(x["error"]) for x in at),
                                  "max_abs_error": max(abs(x["error"]) for x in at)},
    }
    a.out.write_text(json.dumps({"summary": summary, "scores": scores}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
