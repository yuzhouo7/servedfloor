#!/usr/bin/env python3
"""Score the qwen3-32b-mi308x pre-registration (protocol.md). Stdlib only; it does not import servedfloor.

Usage: python3 examples/prereg/qwen3-32b-mi308x/score.py RAWDIR [--no-tree-check]
  RAWDIR  the serving card's receipt.json, decode-*.log and prefill.log
Writes score.json next to RAWDIR and prints every verdict.

Both tiers are read from the frozen bundle: predictions.json (zero-shot) and collect/collect-tier.json (collect),
whose sha256 must be the one in the collect card's receipt, collect/receipt.json.

Run it from a git clone of servedfloor. Each card's receipt lists the sha256 of every file of the tree it ran. The
serving card's must equal the freeze commit's (freeze-manifest.json, `git_head`) file by file; the collect card ran
before the freeze, so only the files that make its tier (the servedfloor package, measure/run.py with the collect
command, make_predictions.py) must. The bundle's frozen files must also match the manifest's sha256. The
`--no-tree-check` flag skips these checks for tests only; its output says so.
"""
from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REL = HERE.relative_to(ROOT).as_posix()
TIER = HERE / "collect" / "collect-tier.json"
COLLECT_RECEIPT = HERE / "collect" / "receipt.json"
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
OPTIONAL_FILES = {"servedfloor/window.py"}  # only the `window` CLI imports it; a card may leave it out


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def rows(p: Path, bad: list[str]) -> list[dict]:
    """The JSON rows of a client log; a line that does not parse (a client killed mid-write) is listed in `bad`."""
    out = []
    for i, x in enumerate(p.read_text(encoding="utf-8").splitlines() if p.exists() else []):
        if x.startswith("{"):
            try:
                out.append(json.loads(x))
            except json.JSONDecodeError:
                bad.append(f"{p.name}:{i + 1}")
    return out


def frozen_tree() -> dict[str, str]:
    head = load(HERE / "freeze-manifest.json")["git_head"]
    ls = subprocess.run(["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", head, "servedfloor", REL],
                        capture_output=True, text=True, encoding="utf-8", check=True).stdout.split()
    out = {}
    for path in ls:
        if "__pycache__" in path:
            continue
        blob = subprocess.run(["git", "-C", str(ROOT), "show", f"{head}:{path}"], capture_output=True, check=True).stdout
        out[path] = hashlib.sha256(blob).hexdigest()
    out[f"{REL}/freeze-manifest.json"] = sha256(HERE / "freeze-manifest.json")
    return out


def in_tier_scope(path: str) -> bool:
    """The files that make the collect tier: the package, the registered collect command and its gates (run.py), and
    the pricing of the cells (make_predictions.py)."""
    return path.startswith("servedfloor/") or path in (f"{REL}/make_predictions.py", f"{REL}/measure/run.py")


def manifest_problems() -> list[str]:
    """The bundle's frozen files against the sha256 the freeze manifest lists (what `prereg_freeze verify` checks)."""
    m = load(HERE / "freeze-manifest.json")
    return [f"{f}: differs from the freeze manifest" for f, h in sorted(m["files_sha256"].items())
            if not (HERE / f).exists() or sha256(HERE / f) != h]


def tree_problems(receipt: dict, scope=None) -> list[str]:
    """A card's tree against the freeze commit, file by file (only the paths `scope` accepts, if given)."""
    frozen = frozen_tree()
    ran = receipt.get("tree_sha256") or {}
    if scope:
        frozen = {p: s for p, s in frozen.items() if scope(p)}
        ran = {p: s for p, s in ran.items() if scope(p)}
    out = [f"{p}: differs from the freeze" for p in sorted(ran) if p in frozen and ran[p] != frozen[p]]
    out += [f"{p}: not in the freeze" for p in sorted(set(ran) - set(frozen))]
    out += [f"{p}: missing from the run" for p in sorted(set(frozen) - set(ran) - OPTIONAL_FILES)]
    return out


def run_problems(receipt: dict | None, tree_check: bool) -> list[str]:
    if receipt is None:
        return ["no receipt.json: the serving card did not finish writing one"]
    out = []
    if receipt.get("mode") != "serve":
        out.append(f"the receipt is not a serving card's (mode {receipt.get('mode')!r})")
    for g in ("model_gate", "idle_before", "idle_after"):
        if not (receipt.get(g) or {}).get("ok"):
            out.append(f"{g} did not pass")
    if not receipt.get("timed_complete"):
        out.append(f"the timed phase did not complete: {receipt.get('error')}")
    argv = receipt.get("engine_argv_timed") or []
    if argv[:2] != ["vllm", "serve"] or argv[3:] != FLAGS:
        out.append(f"engine argv differs from the protocol: {argv}")
    if TIER.exists() and (receipt.get("frozen_tier") or {}).get("tier_sha256") != sha256(TIER):
        out.append("the serving card did not run against the bundle's collect tier")
    if tree_check:
        out += manifest_problems() + tree_problems(receipt)
    return out


def collect_tier(zero_shot: dict, tree_check: bool) -> tuple[dict | None, str | None]:
    """The collect tier from the bundle, if the collect card's receipt vouches for it, else why not."""
    if not (TIER.exists() and COLLECT_RECEIPT.exists()):
        return None, "the bundle has no collect tier"
    c = load(COLLECT_RECEIPT)
    if c.get("mode") != "collect" or not c.get("complete"):
        return None, f"the collect card did not complete: {c.get('error')}"
    if sha256(TIER) != (c.get("collect") or {}).get("tier_sha256"):
        return None, "collect-tier.json does not match the sha256 in the collect card's receipt"
    if tree_check:
        bad = tree_problems(c, in_tier_scope)
        if bad:
            return None, "the collect card ran other code than the freeze: " + "; ".join(bad)
    t = load(TIER)
    if t.get("servedfloor") != zero_shot.get("servedfloor") or set(t["estimates"]) != set(zero_shot["cells"]):
        return None, "collect-tier.json is not from the frozen version or does not price the registered cells"
    return t, None


def measure(raw: Path, P: dict, bad: list[str]) -> dict[str, dict]:
    dec = [r for p in sorted(raw.glob("decode-*.log")) for r in rows(p, bad)]
    pre = rows(raw / "prefill.log", bad)
    out = {}
    for cid in P["cells"]:
        e = P["estimates"][cid]
        if e["phase"] == "decode":
            ws = [r for r in dec if r.get("B") == e["batch"] and r.get("plen") == e["ctx"] - GEN // 2]
            ok = [r for r in ws if (r.get("gate") or {}).get("ok")]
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
            ws = [r for r in pre if r.get("prompt_tokens") == e["new"]]
            ok = [r for r in ws if r.get("ok")]
            d = {"prompts": len(ws), "prompts_ok": len(ok), "ttft_ms": [round(r["ttft_ms"], 3) for r in ok]}
            if len(ok) >= MIN_OK:
                d["measured_ms"] = statistics.median(r["ttft_ms"] for r in ok)
            else:
                d["why"] = f"{len(ok)} of {len(ws)} prompts passed the gate"
        out[cid] = d
    return out


def rule(errs: dict[str, float | None], cells: list[str], need: int) -> dict:
    """`need` of `cells` within 15% (an inconclusive cell is outside) and median |e| <= 10% over conclusive cells.
    With fewer than `need` conclusive cells it is INCONCLUSIVE, unless even the inconclusive cells all landing within
    15% could not reach `need`: that is already a FAIL."""
    conc = [abs(errs[c]) for c in cells if errs.get(c) is not None]
    within = sum(1 for c in cells if errs.get(c) is not None and abs(errs[c]) <= WITHIN)
    med = statistics.median(conc) if conc else None
    if within + len(cells) - len(conc) < need:
        v = "FAIL"
    elif len(conc) < need:
        v = "INCONCLUSIVE"
    else:
        v = "PASS" if within >= need and med <= MEDIAN else "FAIL"
    return {"verdict": v, "cells": len(cells), "conclusive": len(conc), "within_15pct": within, "need": need,
            "median_abs_err": None if med is None else round(med, 4)}


def worst(verdicts) -> str:
    """One verdict for several: FAIL if any failed, else INCONCLUSIVE if any was, else PASS."""
    v = set(verdicts)
    return "FAIL" if "FAIL" in v else "INCONCLUSIVE" if "INCONCLUSIVE" in v or not v else "PASS"


def errors(meas: dict, est: dict, key: str = "kernel_est_ms") -> dict[str, float | None]:
    return {c: (m["measured_ms"] / est[c][key] - 1 if "measured_ms" in m else None) for c, m in meas.items()}


def main(argv: list[str]) -> int:
    raw = Path(argv[0]).resolve()
    tree_check = "--no-tree-check" not in argv
    P = load(HERE / "predictions.json")
    receipt = load(raw / "receipt.json") if (raw / "receipt.json").exists() else None
    problems = run_problems(receipt, tree_check)
    bad: list[str] = []
    meas = measure(raw, P, bad)
    if problems:  # the whole run is inconclusive; the cells are still reported
        for m in meas.values():
            m.pop("measured_ms", None)
    cells = P["cells"]
    dec = [c for c in cells if P["estimates"][c]["phase"] == "decode"]
    pre = [c for c in cells if P["estimates"][c]["phase"] == "prefill"]
    zs = errors(meas, P["estimates"])
    tier, why = collect_tier(P, tree_check)
    ct = errors(meas, tier["estimates"]) if tier else {c: None for c in cells}

    primary = rule(ct, cells, MIN_CONCLUSIVE) | ({"verdict": "INCONCLUSIVE", "why": why} if why else {})
    s1 = rule(zs, cells, MIN_CONCLUSIVE)
    conc = [c for c in cells if ct[c] is not None]
    s2 = {}
    for name, est in P["baselines"].items():
        b = [abs(meas[c]["measured_ms"] / est[c] - 1) for c in conc]
        t = [abs(ct[c]) for c in conc]
        s2[name] = {"baseline_median_abs_err": round(statistics.median(b), 4) if b else None,
                    "tool_median_abs_err": round(statistics.median(t), 4) if t else None, "cells": len(t),
                    "verdict": ("PASS" if statistics.median(t) < statistics.median(b) else "FAIL")
                    if len(t) >= MIN_CONCLUSIVE else "INCONCLUSIVE"}
    s3 = {"decode": rule(ct, dec, 12), "prefill": rule(ct, pre, 4)}
    measured = [c for c in cells if "measured_ms" in meas[c]]
    below = [c for c in measured if meas[c]["measured_ms"] < P["estimates"][c]["roofline_ms"]]
    # one cell under the roofline fails it; a pass needs as many measured cells as the primary endpoint
    s4 = {"verdict": "FAIL" if below else "PASS" if len(measured) >= MIN_CONCLUSIVE else "INCONCLUSIVE",
          "cells": len(measured), "below_roofline": below}

    fp = [((receipt or {}).get("idle_before") or {}).get("node_fingerprint"),
          ((receipt or {}).get("frozen_tier") or {}).get("collect_node_fingerprint")]
    per_cell = {c: meas[c] | {"zero_shot_est_ms": P["estimates"][c]["kernel_est_ms"],
                              "collect_est_ms": tier["estimates"][c]["kernel_est_ms"] if tier else None,
                              "roofline_ms": P["estimates"][c]["roofline_ms"],
                              "err_collect": None if ct[c] is None else round(ct[c], 4),
                              "err_zero_shot": None if zs[c] is None else round(zs[c], 4)} for c in cells}
    doc = {"schema": "servedfloor-prereg-score/v2", "id": P["id"], "tree_check": tree_check, "run_problems": problems,
           "unparsed_lines": bad, "same_gpus_as_collect": None if None in fp else fp[0] == fp[1],
           "primary": primary, "S1_zero_shot": s1,
           "S2_baselines": {"verdict": worst(v["verdict"] for v in s2.values()), "by_baseline": s2},
           "S3_by_phase": {"verdict": worst(v["verdict"] for v in s3.values())} | s3, "S4_roofline": s4,
           "cells": per_cell}
    (raw.parent / "score.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")

    for c in cells:
        r = per_cell[c]
        m = r.get("measured_ms")
        print(f"{c:22} measured {m if m is None else round(m, 3)!s:>10}  collect {r['collect_est_ms']!s:>10} "
              f"e={r['err_collect']!s:>8}  zero-shot {r['zero_shot_est_ms']!s:>10} e={r['err_zero_shot']!s:>8}"
              + (f"  ({r['why']})" if r.get("why") else ""))
    for p in problems:
        print(f"RUN PROBLEM: {p}")
    if bad:
        print(f"unparsed log lines: {bad}")
    if not tree_check:
        print("WARNING: tree check skipped (--no-tree-check); not a registered score")
    print(f"PRIMARY {primary['verdict']}: {primary}")
    print(f"S1 zero-shot {s1['verdict']} | S2 baselines {doc['S2_baselines']['verdict']} | "
          f"S3 by phase {doc['S3_by_phase']['verdict']} | S4 roofline {s4['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
