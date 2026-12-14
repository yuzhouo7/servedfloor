#!/usr/bin/env python3
"""Rebuild the registered predictions from the eight calibration cases and compare: python3 predict.py

Runs `servedfloor throughput` (the installed one, or `python3 -m servedfloor` from a clone) for every cell exactly as
registered: each boot calibrated on its own four cases, MTP at the assumed yield and at every yield of the by_yield
grid. Exit 0 when every number equals predictions.json. The predictions were made with servedfloor 0.5.0.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONC = (1, 2, 4, 6, 8)


def throughput(cases, rows, yld, cached):
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "t.json"
        cmd = [sys.executable, "-m", "servedfloor", "throughput", "--model", "glm53", "--device", "mi308x", "--tp", "8",
               "--rows", str(rows), "--concurrency", *map(str, CONC), "--input", "8192", "--cached", str(cached),
               "--output", "1024", "--chunk", "8192", "--calibrate", *map(str, cases), "--json", str(out)]
        if rows > 1:
            cmd += ["--yield", str(yld)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return {r["concurrency"]: r for r in json.loads(out.read_text(encoding="utf-8"))["results"]}


def main():
    pred = json.loads((HERE / "predictions.json").read_text(encoding="utf-8"))
    grid = [r[0] for r in pred["boots"]["mtp"]["cold8k-c1"]["by_yield"]]
    rebuilt = {}
    for boot, rows in (("mtp", 6), ("nospec", 1)):
        cases = [HERE / "cases" / f"glm53-indep-hot8k-b{b}-stepfit-{boot}.json" for b in (1, 4, 8)]
        cases.append(HERE / "cases" / f"glm53-indep-cold8k-prefill-{boot}.json")
        y0 = pred["boots"][boot]["cold8k-c1"]["assumed_yield"]
        for temp, cached in (("cold", 0), ("hot", 7680)):
            at = throughput(cases, rows, y0, cached)
            by = {y: throughput(cases, rows, y, cached) for y in grid} if rows > 1 else {}
            for c in CONC:
                r = at[c]["output_tok_s"]
                e = {"predicted_tok_s": round(r["point"], 2), "interval_tok_s": [round(r["low"], 2), round(r["high"], 2)],
                     "tier": at[c]["tier"], "assumed_yield": y0}
                if by:
                    e["by_yield"] = [[y, *(round(g[c]["output_tok_s"][k], 2) for k in ("point", "low", "high"))]
                                     for y, g in sorted(by.items())]
                rebuilt.setdefault(boot, {})[f"{temp}8k-c{c}"] = e
    same = rebuilt == pred["boots"]
    print("every registered prediction rebuilt exactly" if same else "rebuilt predictions differ from predictions.json")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
