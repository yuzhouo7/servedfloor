#!/usr/bin/env python3
"""Score the qwen3-4b-mi308x pre-registration.

Usage: python3 score.py RAWDIR TRACEDIR SFDIR PREDICTIONS_JSON
  RAWDIR    this directory's raw/ (decode.log, prefill.log)
  TRACEDIR  the two Kineto traces (not bundled; sha256 in README.md), B1 window first by time
  SFDIR     a servedfloor checkout at `scored_with` (23b2808)
Writes score.json next to this file.

Verdicts are scored with `diagnose` at `scored_with`, as registered. Its kernel classifier does not know ROCm's
skinny GEMM (`wvSplitK_*`) and books it as `other`; a second column re-reads the same windows with that one kernel
moved to `gemm`. The registered verdict is the first column; the second does not replace it.
"""
import glob, json, re, statistics, subprocess, sys
from pathlib import Path

raw, tdir, sf, preds = map(Path, sys.argv[1:5])
here = Path(__file__).resolve().parent
P = json.loads(preds.read_text())
E = P["estimates"]
COUNT_DRIFT = 0.10  # servedfloor/core.py at scored_with
SKINNY = re.compile(r"wvSplitK", re.I)


def rows(log):
    return [json.loads(l) for l in Path(log).read_text().splitlines() if l.startswith("{")]


res = {}
for B in (1, 4, 8, 16):
    ws = [r for r in rows(raw / "decode.log") if r["B"] == B]
    ok = [r for r in ws if r["gate"]["ok"]]
    cell, e = f"decode-b{B}", E[f"decode-b{B}"]
    d = {"waves": len(ws), "waves_ok": len(ok), "short_window_waves": sum(1 for r in ok if r["gate"].get("short_window")),
         "gate_fail": [r["gate"] for r in ws if not r["gate"]["ok"]]}
    if ok:
        d["step_ms"] = statistics.median(r["step_ms"] for r in ok)
        d["steps_ms_all"] = [round(r["step_ms"], 4) for r in ok]
        d["ctx_mid"] = round(statistics.median(r["ctx_mid"] for r in ok))
        assert abs(d["ctx_mid"] - 2450) / 2450 <= 0.10, "re-run at the measured context (protocol)"
        d |= {"roofline_ms": e["roofline_ms"], "kernel_est_ms": e["kernel_est_ms"], "ratio": d["step_ms"] / e["kernel_est_ms"],
              "above_roofline": d["step_ms"] >= e["roofline_ms"]}
    res[cell] = d

for n in (2048, 8192):
    ws = [r for r in rows(raw / "prefill.log") if r["prompt_tokens"] == n]
    ok = [r["ttft_ms"] for r in ws if r["usage_ok"]]
    e, m = E[f"prefill-{n}"], (statistics.median(ok) if ok else None)
    res[f"prefill-{n}"] = {"waves": len(ws), "waves_ok": len(ok), "ttft_ms": m, "ttft_all": [round(x, 2) for x in ok],
                           "roofline_ms": e["roofline_ms"], "kernel_est_ms": e["kernel_est_ms"],
                           "ratio": m / e["kernel_est_ms"] if m else None,
                           "above_roofline": m >= e["roofline_ms"] if m else None}

traces = sorted(glob.glob(str(tdir / "rank0.*.pt.trace.json.gz")), key=lambda p: Path(p).stat().st_mtime)
assert len(traces) == 2, traces
prof = {}
for B, t in ((1, traces[0]), (16, traces[1])):
    tmp = here / f"diag-b{B}.tmp.json"
    subprocess.run([sys.executable, "-m", "servedfloor", "diagnose", "--model", "qwen3-4b", "--device", "mi308x", "--tp", "1",
                    "--batch", str(B), "--ctx", str(res[f"decode-b{B}"]["ctx_mid"]), "--rows", "1", t, "--json", str(tmp)],
                   cwd=sf, check=True, capture_output=True)
    dg = json.loads(tmp.read_text())
    tmp.unlink()
    reg = {c["class"]: {"calls": c["calls"], "ms": round(c["deskewed_ms"], 4)} for c in dg["classes"]}
    cor = {k: dict(v) for k, v in reg.items()}
    moved = [k for k in dg["all_kernels"] if k["class"] != "gemm" and SKINNY.search(k["kernel"])]
    for k in moved:
        cor[k["class"]]["calls"] -= k["calls"]; cor[k["class"]]["ms"] = round(cor[k["class"]]["ms"] - k["deskewed_ms"], 4)
        g = cor.setdefault("gemm", {"calls": 0, "ms": 0.0})
        g["calls"] += k["calls"]; g["ms"] = round(g["ms"] + k["deskewed_ms"], 4)
    prof[f"decode-b{B}"] = {"trace": Path(t).name, "steps": dg["steps_aligned"], "classes": reg,
                            "classes_skinny_as_gemm": cor,
                            "moved": [{"kernel": k["kernel"], "calls": k["calls"], "ms": k["deskewed_ms"]} for k in moved]}


def drift(cls, cell):
    est = E[cell]["classes_calls"]
    return sorted(k for k in ("attention", "gemm", "other")
                  if est.get(k) and cls.get(k, {}).get("calls") and abs(cls[k]["calls"] / est[k] - 1) > COUNT_DRIFT)


def V(ok):
    return "PASS" if ok else "MISS"


def prof_claim(cid, cell, cls):
    est = E[cell]["classes_ms"]
    if cid == "D3":
        x = cls.get("gemm", {}).get("ms", 0.0) / est["gemm"]; return f"{x:.3f}", V(x <= 1.00)
    if cid == "D4":
        x = cls["other"]["ms"] / est["other"]; return f"{x:.3f}", V(x >= 1.50)
    if cid == "D5":
        n = cls.get("gemm", {}).get("calls", 0); return f"{n} calls", V(abs(n / 145 - 1) <= 0.10)
    if cid == "D6":
        f = [k for k in drift(cls, cell) if k in ("attention", "other")]
        return f"COUNT_DRIFT on {f or 'none'} (attention {cls['attention']['calls']}/72, other {cls['other']['calls']}/294.8)", V(bool(f))


out = []
for c in P["claims"]:
    for cell in c["cells"]:
        r, o = res[cell], {"claim": c["id"], "cell": cell, "pass_line": c["pass"]}
        if c["id"] in ("D1", "P1"):
            m = r.get("step_ms") or r.get("ttft_ms")
            o |= {"value": f"{m:.3f} vs roofline {r['roofline_ms']:.3f}", "verdict": V(r["above_roofline"])}
        elif c["id"] in ("D2", "P2"):
            lo, hi = {"D2": (0.90, 2.40), "P2": (0.90, 2.00)}[c["id"]]
            o |= {"value": f"{r['ratio']:.3f}", "verdict": V(lo <= r["ratio"] <= hi)}
        else:
            p = prof[cell]
            o["value"], o["verdict"] = prof_claim(c["id"], cell, p["classes"])
            o["value_skinny_as_gemm"], o["verdict_skinny_as_gemm"] = prof_claim(c["id"], cell, p["classes_skinny_as_gemm"])
        out.append(o)

json.dump({"results": res, "profiles": prof, "claims": out}, open(here / "score.json", "w"), indent=1)
for o in out:
    alt = f"   [skinny-as-gemm: {o['verdict_skinny_as_gemm']} {o['value_skinny_as_gemm']}]" if "verdict_skinny_as_gemm" in o else ""
    print(f"{o['claim']:3} {o['cell']:13} {o['verdict']:5} {o['value']}{alt}")
n = {v: sum(1 for o in out if o["verdict"] == v) for v in ("PASS", "MISS")}
m = {v: sum(1 for o in out if o.get("verdict_skinny_as_gemm", o["verdict"]) == v) for v in ("PASS", "MISS")}
print(f"registered: {n} | skinny-as-gemm: {m}")
