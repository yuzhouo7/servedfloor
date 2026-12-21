#!/usr/bin/env python3
"""Score the qwen3-32b-mi308x pre-registration (protocol.md). Stdlib only; it does not import servedfloor.

Usage: python3 examples/prereg/qwen3-32b-mi308x/score.py RAWDIR [--no-tree-check]
  RAWDIR  the run's receipt.json, collect-tier.json, decode-*.log and prefill.log
Writes score.json next to RAWDIR and prints every verdict.

Run it from a git clone of servedfloor: the run's receipt lists the sha256 of every file of the tree it ran, and
they must equal the freeze commit's (freeze-manifest.json, `git_head`). `--no-tree-check` skips that for tests only;
its output says so.
"""
from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REL = HERE.relative_to(ROOT).as_posix()
GEN = 900
WAVES = 3
MIN_OK = 2
CTX_TOL = 0.05
WITHIN = 0.15
MEDIAN = 0.10
MIN_CONCLUSIVE = 16
FLAGS = ["--served-model-name", "q", "--dtype", "bfloat16", "--tensor-parallel-size", "4", "--max-model-len", "20480",
         "--max-num-batched-tokens", "8192", "--enable-prefix-caching", "--seed", "17", "--compilation-config",
         json.dumps({"cudagraph_mode": "FULL_AND_PIECEWISE"}), "--host", "127.0.0.1", "--port", "8100"]
OPTIONAL_FILES = {"servedfloor/window.py"}  # only the `window` CLI imports it; a run may leave it out


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.startswith("{")] if p.exists() else []


def tree_problems(receipt: dict) -> list[str]:
    """The receipt's tree against the freeze commit, file by file."""
    head = load(HERE / "freeze-manifest.json")["git_head"]
    ls = subprocess.run(["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", head, "servedfloor", REL],
                        capture_output=True, text=True, encoding="utf-8", check=True).stdout.split()
    frozen = {}
    for path in ls:
        if "__pycache__" in path:
            continue
        blob = subprocess.run(["git", "-C", str(ROOT), "show", f"{head}:{path}"], capture_output=True, check=True).stdout
        frozen[path] = hashlib.sha256(blob).hexdigest()
    frozen[f"{REL}/freeze-manifest.json"] = hashlib.sha256((HERE / "freeze-manifest.json").read_bytes()).hexdigest()
    ran = receipt.get("tree_sha256") or {}
    out = [f"{p}: differs from the freeze" for p in sorted(ran) if p in frozen and ran[p] != frozen[p]]
    out += [f"{p}: not in the freeze" for p in sorted(set(ran) - set(frozen))]
    out += [f"{p}: missing from the run" for p in sorted(set(frozen) - set(ran) - OPTIONAL_FILES)]
    return out


def run_problems(raw: Path, receipt: dict, tree_check: bool) -> list[str]:
    out = []
    for g in ("model_gate", "idle_before", "idle_after"):
        if not (receipt.get(g) or {}).get("ok"):
            out.append(f"{g} did not pass")
    if not receipt.get("timed_complete"):
        out.append(f"the timed phase did not complete: {receipt.get('error')}")
    argv = receipt.get("engine_argv_timed") or []
    if argv[:2] != ["vllm", "serve"] or argv[3:] != FLAGS:
        out.append(f"engine argv differs from the protocol: {argv}")
    if tree_check:
        out += tree_problems(receipt)
    return out


def collect_tier(raw: Path, receipt: dict, zero_shot: dict) -> tuple[dict | None, str | None]:
    """The collect tier's estimates if the receipt proves they were made before the engine started, else why not."""
    c = receipt.get("collect") or {}
    p = raw / "collect-tier.json"
    if not c.get("ok") or not p.exists():
        return None, f"no collect tier: {c.get('why') or 'collect phase did not run'}"
    if hashlib.sha256(p.read_bytes()).hexdigest() != c.get("tier_sha256"):
        return None, "collect-tier.json does not match the sha256 in the receipt"
    boot = next((x["t"] for x in receipt.get("phases", []) if x["phase"] == "boot_timed_start"), None)
    if not boot or datetime.fromisoformat(c["tier_written"]) >= datetime.fromisoformat(boot):
        return None, "collect-tier.json was not written before the timed engine started"
    t = load(p)
    if t.get("servedfloor") != zero_shot.get("servedfloor") or set(t["estimates"]) != set(zero_shot["cells"]):
        return None, "collect-tier.json is not from the frozen version or does not price the registered cells"
    return t, None


def measure(raw: Path, P: dict) -> dict[str, dict]:
    dec = [r for p in sorted(raw.glob("decode-*.log")) for r in rows(p)]
    pre = rows(raw / "prefill.log")
    out = {}
    for cid in P["cells"]:
        e = P["estimates"][cid]
        if e["phase"] == "decode":
            ws = [r for r in dec if r["B"] == e["batch"] and r["plen"] == e["ctx"] - GEN // 2]
            ok = [r for r in ws if r["gate"]["ok"]]
            d = {"waves": len(ws), "waves_ok": len(ok), "steps_ms": [round(r["step_ms"], 4) for r in ok],
                 "short_window_waves": sum(1 for r in ok if r["gate"].get("short_window"))}
            if len(ok) >= MIN_OK:
                d["ctx_mid"] = statistics.median(r["ctx_mid"] for r in ok)
                if abs(d["ctx_mid"] / e["ctx"] - 1) <= CTX_TOL:
                    d["measured_ms"] = statistics.median(r["step_ms"] for r in ok)
                else:
                    d["why"] = f"measured context {d['ctx_mid']} is more than {CTX_TOL:.0%} from {e['ctx']}"
            else:
                d["why"] = f"{len(ok)} of {len(ws)} waves passed the gate"
        else:
            ws = [r for r in pre if r["prompt_tokens"] == e["new"]]
            ok = [r for r in ws if r["ok"]]
            d = {"prompts": len(ws), "prompts_ok": len(ok), "ttft_ms": [round(r["ttft_ms"], 3) for r in ok]}
            if len(ok) >= MIN_OK:
                d["measured_ms"] = statistics.median(r["ttft_ms"] for r in ok)
            else:
                d["why"] = f"{len(ok)} of {len(ws)} prompts passed the gate"
        out[cid] = d
    return out


def rule(errs: dict[str, float | None], cells: list[str], need: int) -> dict:
    """`need` of `cells` within 15% (an inconclusive cell is outside) and median |e| <= 10% over conclusive cells."""
    conc = [abs(errs[c]) for c in cells if errs.get(c) is not None]
    within = sum(1 for c in cells if errs.get(c) is not None and abs(errs[c]) <= WITHIN)
    med = statistics.median(conc) if conc else None
    if len(conc) < need:
        v = "INCONCLUSIVE"
    else:
        v = "PASS" if within >= need and med <= MEDIAN else "FAIL"
    return {"verdict": v, "cells": len(cells), "conclusive": len(conc), "within_15pct": within, "need": need,
            "median_abs_err": None if med is None else round(med, 4)}


def errors(meas: dict, est: dict, key: str = "kernel_est_ms") -> dict[str, float | None]:
    return {c: (m["measured_ms"] / est[c][key] - 1 if "measured_ms" in m else None) for c, m in meas.items()}


def main(argv: list[str]) -> int:
    raw = Path(argv[0]).resolve()
    tree_check = "--no-tree-check" not in argv
    P = load(HERE / "predictions.json")
    receipt = load(raw / "receipt.json")
    problems = run_problems(raw, receipt, tree_check)
    meas = measure(raw, P)
    if problems:  # the whole run is inconclusive; the cells are still reported
        for m in meas.values():
            m.pop("measured_ms", None)
    cells = P["cells"]
    dec = [c for c in cells if P["estimates"][c]["phase"] == "decode"]
    pre = [c for c in cells if P["estimates"][c]["phase"] == "prefill"]
    zs = errors(meas, P["estimates"])
    tier, why = collect_tier(raw, receipt, P)
    ct = errors(meas, tier["estimates"]) if tier else {c: None for c in cells}

    primary = rule(ct, cells, MIN_CONCLUSIVE) | ({"why": why} if why else {})
    if why:
        primary["verdict"] = "INCONCLUSIVE"
    s1 = rule(zs, cells, MIN_CONCLUSIVE)
    conc = [c for c in cells if ct[c] is not None]
    s2 = {}
    for name, est in P["baselines"].items():
        b = [abs(meas[c]["measured_ms"] / est[c] - 1) for c in conc]
        t = [abs(ct[c]) for c in conc]
        s2[name] = {"baseline_median_abs_err": round(statistics.median(b), 4) if b else None,
                    "tool_median_abs_err": round(statistics.median(t), 4) if t else None,
                    "verdict": ("PASS" if statistics.median(t) < statistics.median(b) else "FAIL") if t else "INCONCLUSIVE"}
    s2_all = ("INCONCLUSIVE" if any(v["verdict"] == "INCONCLUSIVE" for v in s2.values())
              else "PASS" if all(v["verdict"] == "PASS" for v in s2.values()) else "FAIL")
    s3 = {"decode": rule(ct, dec, 12), "prefill": rule(ct, pre, 4)}
    s3_all = ("PASS" if all(v["verdict"] == "PASS" for v in s3.values())
              else "INCONCLUSIVE" if any(v["verdict"] == "INCONCLUSIVE" for v in s3.values()) else "FAIL")
    below = [c for c in cells if "measured_ms" in meas[c] and meas[c]["measured_ms"] < P["estimates"][c]["roofline_ms"]]
    s4 = {"verdict": "INCONCLUSIVE" if not any("measured_ms" in m for m in meas.values()) else ("FAIL" if below else "PASS"),
          "below_roofline": below}

    per_cell = {c: meas[c] | {"zero_shot_est_ms": P["estimates"][c]["kernel_est_ms"],
                              "collect_est_ms": tier["estimates"][c]["kernel_est_ms"] if tier else None,
                              "roofline_ms": P["estimates"][c]["roofline_ms"],
                              "err_collect": None if ct[c] is None else round(ct[c], 4),
                              "err_zero_shot": None if zs[c] is None else round(zs[c], 4)} for c in cells}
    doc = {"schema": "servedfloor-prereg-score/v1", "id": P["id"], "tree_check": tree_check, "run_problems": problems,
           "primary": primary, "S1_zero_shot": s1, "S2_baselines": {"verdict": s2_all, "by_baseline": s2},
           "S3_by_phase": {"verdict": s3_all} | s3, "S4_roofline": s4, "cells": per_cell}
    (raw.parent / "score.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")

    for c in cells:
        r = per_cell[c]
        m = r.get("measured_ms")
        print(f"{c:22} measured {m if m is None else round(m, 3)!s:>10}  collect {r['collect_est_ms']!s:>10} "
              f"e={r['err_collect']!s:>8}  zero-shot {r['zero_shot_est_ms']!s:>10} e={r['err_zero_shot']!s:>8}"
              + (f"  ({r['why']})" if r.get("why") else ""))
    for p in problems:
        print(f"RUN PROBLEM: {p}")
    if not tree_check:
        print("WARNING: tree check skipped (--no-tree-check); not a registered score")
    print(f"PRIMARY {primary['verdict']}: {primary}")
    print(f"S1 zero-shot {s1['verdict']} | S2 baselines {s2_all} | S3 by phase {s3_all} | S4 roofline {s4['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
