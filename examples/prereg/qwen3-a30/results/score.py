#!/usr/bin/env python3
"""Score the qwen3-a30 pre-registration. Args: RUNDIR SFDIR (a servedfloor checkout at scored_with) PREDICTIONS_JSON. Writes RUNDIR/score.json."""
import glob, json, statistics, subprocess, sys
from pathlib import Path
run, sf, preds = map(Path, sys.argv[1:4])
P = json.loads(preds.read_text())
E = P["estimates"]


def sfrun(*a):
    tmp = run / "tmp.json"
    subprocess.run([sys.executable, "-m", "servedfloor", *a, "--json", str(tmp)], cwd=sf, check=True, capture_output=True)
    return json.loads(tmp.read_text())


def waves(log):
    rows = [json.loads(l) for l in Path(log).read_text().splitlines() if l.startswith("{")]
    return rows


decode = {}  # cell -> dict
for log, model, tag in ((run / "A-decode.log", "qwen3-1.7b", "A"), (run / "B-decode-8000.log", "qwen3-4b", "B"),
                        (run / "B-decode-15000.log", "qwen3-4b", "B")):
    rows = waves(log)
    for B in sorted({r["B"] for r in rows}):
        ws = [r for r in rows if r["B"] == B]
        ok = [r for r in ws if r.get("gate", {}).get("ok")]
        plen = ws[0]["plen"]
        cell = next(k for k, v in E.items() if k.startswith(f"{tag}-decode-b{B}-") and v["model"] == model
                    and abs(v["ctx"] - (plen + 450)) < 100)
        rec = {"cell": cell, "model": model, "B": B, "plen": plen, "waves": len(ws), "waves_ok": len(ok),
               "short_window_waves": sum(1 for r in ok if r["gate"].get("short_window")),
               "gate_fail": [r["gate"] for r in ws if not r["gate"].get("ok")]}
        if ok:
            rec["step_ms"] = statistics.median(r["step_ms"] for r in ok)
            rec["steps_ms_all"] = [round(r["step_ms"], 4) for r in ok]
            rec["ctx_mid"] = round(statistics.median(r["ctx_mid"] for r in ok))
        decode[cell] = rec

prefill = {}
for r in waves(run / "A-prefill.log"):
    prefill.setdefault(f"A-prefill-{r['prompt_tokens']}", []).append(r)

# re-run at the measured context when it differs by more than 10% (protocol)
res = {}
for cell, d in decode.items():
    e = E[cell]
    if "step_ms" not in d:
        res[cell] = {"status": "INCONCLUSIVE", **d}
        continue
    roof, est, cls = e["roofline_ms"], e["kernel_est_ms"], e["classes_ms"]
    if abs(d["ctx_mid"] - e["ctx"]) / e["ctx"] > 0.10:
        r = sfrun("decode", "--model", d["model"], "--device", "a30", "--tp", "1", "--rows", "1", "--batch", str(d["B"]),
                  "--ctx", str(d["ctx_mid"]))["results"][0]
        roof, est = r["roofline_ms"], r["kernel_est"]["kernel_est_ms"]
        cls = {k: v["ms"] for k, v in r["kernel_est"]["classes"].items()}
        d["rerun_at_ctx"] = d["ctx_mid"]
    res[cell] = d | {"roofline_ms": roof, "kernel_est_ms": est, "classes_est_ms": cls,
                     "ratio": d["step_ms"] / est, "above_roofline": d["step_ms"] >= roof}

for cell, ws in prefill.items():
    ok = [w["ttft_ms"] for w in ws if w["usage_ok"]]
    e = E[cell]
    m = statistics.median(ok) if ok else None
    res[cell] = {"cell": cell, "waves": len(ws), "waves_ok": len(ok), "ttft_ms": m, "ttft_all": [round(x, 2) for x in ok],
                 "roofline_ms": e["roofline_ms"], "kernel_est_ms": e["kernel_est_ms"],
                 "ratio": m / e["kernel_est_ms"] if m else None, "above_roofline": m >= e["roofline_ms"] if m else None}

# profiled windows -> diagnose at scored_with
prof = {}
for name, model, B, cell in (("sf-prereg-q17-prof", "qwen3-1.7b", 1, "A-decode-b1-ctx2450"),
                             ("sf-prereg-q17-prof", "qwen3-1.7b", 16, "A-decode-b16-ctx2450"),
                             ("sf-prereg-q4-prof", "qwen3-4b", 1, "B-decode-b1-ctx15450")):
    traces = sorted(glob.glob(str(run / f"prof-{name}" / "*rank-0*.pt.trace.json.gz")))
    if not traces:
        continue
    # windows are taken in order: for q17, first trace = B1, second = B16
    t = traces[0] if (B == 1) else traces[-1]
    ctx = res[cell].get("ctx_mid") or E[cell]["ctx"]
    dg = sfrun("diagnose", "--model", model, "--device", "a30", "--tp", "1", "--batch", str(B), "--ctx", str(ctx),
               "--rows", "1", t)
    prof[cell] = {"trace": Path(t).name, "steps": dg["steps_aligned"],
                  "classes": {c["class"]: {"calls": c["calls"], "ms": c["deskewed_ms"]} for c in dg["classes"]}}

# claims
out = []
def verdict(ok):
    return "PASS" if ok else "MISS"
for c in P["claims"]:
    for cell in c["cells"]:
        r, v, val = res.get(cell, {}), None, None
        if c["id"] in ("A1", "B1", "A5"):
            if r.get("above_roofline") is None: v = "INCONCLUSIVE"
            else:
                meas = r.get("step_ms") or r.get("ttft_ms")
                val, v = f"{meas:.3f} vs roofline {r['roofline_ms']:.3f}", verdict(r["above_roofline"])
        elif c["id"] in ("A2", "B2", "A6"):
            lo, hi = {"A2": (0.85, 1.20), "B2": (0.85, 1.25), "A6": (0.95, 1.60)}[c["id"]]
            if r.get("ratio") is None: v = "INCONCLUSIVE"
            else: val, v = f"{r['ratio']:.3f}", verdict(lo <= r["ratio"] <= hi)
        elif c["id"] == "A3":
            p = prof.get(cell)
            if not p: v = "INCONCLUSIVE"
            else:
                x = p["classes"]["gemm"]["ms"] / r["classes_est_ms"]["gemm"]; val, v = f"{x:.3f}", verdict(x <= 1.00)
        elif c["id"] == "A4":
            p = prof.get(cell)
            if not p: v = "INCONCLUSIVE"
            else:
                want = {"gemm": 113, "attention": 56, "other": 231.3}
                got = {k: p["classes"].get(k, {}).get("calls", 0) for k in want}
                val = got
                v = verdict(all(abs(got[k] / want[k] - 1) <= 0.10 for k in want))
        elif c["id"] == "B3":
            p = prof.get(cell)
            if not p: v = "INCONCLUSIVE"
            else:
                x = p["classes"]["attention"]["ms"] / r["classes_est_ms"]["attention"]; val, v = f"{x:.3f}", verdict(0.90 <= x <= 2.00)
        out.append({"claim": c["id"], "cell": cell, "value": val, "verdict": v, "pass_line": c["pass"]})
json.dump({"results": res, "profiles": prof, "claims": out}, open(run / "score.json", "w"), indent=1)
for o in out:
    print(f"{o['claim']:3} {o['cell']:24} {o['verdict']:12} {o['value']}")
