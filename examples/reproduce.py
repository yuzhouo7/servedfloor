#!/usr/bin/env python3
"""Reproduce the bundled validation, 20-cell independent test, and 15 pre-registered timing cells.

Usage: python3 examples/reproduce.py [--skip-validate]

Read-only (writes no files) and stdlib-only. Exits 0 when every re-scored value matches the
committed score.json files and the validation suite runs cleanly.

What this checks offline from a clone or unpacked sdist:
  1. 20 independent throughput cells (examples/independent/glm53-mi308x-8k1k/): re-scored from
     predictions.json and cases/glm53-indep-tput-8k1k-{mtp,nospec}.json against score.json.
     (Rebuilding predictions.json from scratch via predict.py requires servedfloor 0.5.0.)
  2. 15 pre-registered timing cells (examples/prereg/qwen3-a30 and qwen3-4b-mi308x): re-scored
     from results/raw/*.log and predictions.json against results/score.json (30 timing claims:
     15 roofline + 15 two-sided). The remaining 11 trace-dependent claim verdicts (4 A30,
     7 MI308X) are re-evaluated from saved score.json profiles; re-extracting those profiles
     needs the sanitized Kineto traces attached to the v0.5.0 GitHub release and commit 23b2808.
  3. The same 15 cells against one-line baselines fitted on the step rows bundled at the
     pre-registration push (examples/prereg/baselines/).
  4. Bundled `servedfloor validate` (16 step rows + 40 backtest throughput cells) and the 20
     independent cases scored by the current release, plus SVG figure row coverage.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import math
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_waves(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("{")]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _close(a: float, b: float, rel: float = 1e-12, abs_tol: float = 1e-12) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def check_independent(errors: list[str], root: Path = ROOT) -> None:
    before = len(errors)
    d = root / "examples" / "independent" / "glm53-mi308x-8k1k"
    scorer = _load_module("indep_score", d / "score.py")
    pred = _load_json(d / "predictions.json")
    want = _load_json(d / "score.json")

    cells = []
    at_meas = []
    for boot in ("mtp", "nospec"):
        case = _load_json(d / "cases" / f"glm53-indep-tput-8k1k-{boot}.json")
        for cell in case["cells"]:
            label = cell["label"]
            got = scorer.score_cell(pred["boots"][boot][label], cell["output_tok_s"], cell["yield"])
            exp = want["scores"][boot][label]
            for k in ("measured_tok_s", "measured_yield", "predicted_tok_s", "error"):
                if not _close(got[k], exp[k]):
                    errors.append(f"independent {boot}/{label} {k}: got {got[k]} != {exp[k]}")
            if not all(_close(a, b) for a, b in zip(got["interval_tok_s"], exp["interval_tok_s"])):
                errors.append(f"independent {boot}/{label} interval_tok_s: got {got['interval_tok_s']} != {exp['interval_tok_s']}")
            if got["inside_interval"] != exp["inside_interval"]:
                errors.append(f"independent {boot}/{label} inside_interval: got {got['inside_interval']} != {exp['inside_interval']}")
            if "at_measured_yield" in got:
                if not _close(got["at_measured_yield"]["error"], exp["at_measured_yield"]["error"]):
                    errors.append(f"independent {boot}/{label} at_measured_yield error mismatch")
                at_meas.append(got["at_measured_yield"])
            lo, hi = got["interval_tok_s"]
            margin = min(got["measured_tok_s"] - lo, hi - got["measured_tok_s"])
            cells.append((boot, label, got, margin, margin / got["predicted_tok_s"]))

    med = statistics.median(abs(c[2]["error"]) for c in cells)
    mx = max(abs(c[2]["error"]) for c in cells)
    mp = [c[2]["measured_tok_s"] / c[2]["predicted_tok_s"] - 1 for c in cells]
    med_mp = statistics.median(mp)
    min_mp = min(mp)
    pos = sum(c[2]["error"] > 0 for c in cells)
    inside = sum(c[2]["inside_interval"] for c in cells)
    tight = min(cells, key=lambda c: c[4])
    at_med = statistics.median(abs(x["error"]) for x in at_meas)
    at_mx = max(abs(x["error"]) for x in at_meas)
    at_in = sum(x["inside_interval"] for x in at_meas)

    wreg = want["summary"]["registered"]
    if (len(cells), inside, pos) != (wreg["cells"], wreg["inside_interval"], wreg["predicted_above_measured"]):
        errors.append("independent summary counts differ from score.json")
    if not (_close(med, wreg["median_abs_error"]) and _close(mx, wreg["max_abs_error"])):
        errors.append("independent summary error stats differ from score.json")

    status = "verified" if len(errors) == before else f"FAILED ({len(errors) - before} mismatch(es))"
    print(f"[independent] {len(cells)} cells {status} against {d.relative_to(root).as_posix()}/score.json")
    print(f"  registered: {inside}/{len(cells)} inside [0.85P, 1.15P] (P/M-1 in -13.04%..+17.65%), {pos}/{len(cells)} high")
    print(f"  |P/M - 1|: median {med:.1%}, max {mx:.1%} | M/P - 1: median {med_mp:+.1%}, min {min_mp:+.1%}")
    print(f"  tightest cell: {tight[0]} {tight[1]} measured {tight[2]['measured_tok_s']:.2f} vs "
          f"band {tight[2]['interval_tok_s']} (margin {tight[3]:.2f} tok/s, {tight[4]:.2%} of P)")
    print(f"  MTP at measured yield: {at_in}/{len(at_meas)} inside, median {at_med:.1%}, max {at_mx:.1%}")
    print("  note: predictions.json was generated with servedfloor 0.5.0 (e458204); run predict.py on 0.5.0 for exact rebuild.")


def _check_prereg_a30(errors: list[str], root: Path = ROOT) -> tuple[list[float], list[str]]:
    d = root / "examples" / "prereg" / "qwen3-a30"
    raw = d / "results" / "raw"
    pred = _load_json(d / "predictions.json")
    want = _load_json(d / "results" / "score.json")
    est = pred["estimates"]

    ratios = []
    got_cells: dict[str, dict] = {}
    for fname, model, tag in (("A-decode.log", "qwen3-1.7b", "A"), ("B-decode-8000.log", "qwen3-4b", "B"),
                              ("B-decode-15000.log", "qwen3-4b", "B")):
        rows = _read_waves(raw / fname)
        for batch in sorted({r["B"] for r in rows}):
            ws = [r for r in rows if r["B"] == batch]
            ok = [r for r in ws if r.get("gate", {}).get("ok")]
            plen = ws[0]["plen"]
            cell = next(k for k, v in est.items() if k.startswith(f"{tag}-decode-b{batch}-")
                        and v["model"] == model and abs(v["ctx"] - (plen + 450)) < 100)
            ctx_mid = round(statistics.median(r["ctx_mid"] for r in ok))
            e = est[cell]
            if abs(ctx_mid - e["ctx"]) / e["ctx"] > 0.10:
                errors.append(f"prereg a30 {cell}: ctx_mid {ctx_mid} differs >10% from {e['ctx']}")
            step_ms = statistics.median(r["step_ms"] for r in ok)
            ratio = step_ms / e["kernel_est_ms"]
            got_cells[cell] = {"step_ms": step_ms, "ratio": ratio, "above": step_ms >= e["roofline_ms"], "e": e}
            ratios.append(ratio)

    by_pf: dict[str, list[dict]] = {}
    for r in _read_waves(raw / "A-prefill.log"):
        by_pf.setdefault(f"A-prefill-{r['prompt_tokens']}", []).append(r)
    for cell, ws in by_pf.items():
        ok = [w["ttft_ms"] for w in ws if w["usage_ok"]]
        e = est[cell]
        ttft = statistics.median(ok)
        ratio = ttft / e["kernel_est_ms"]
        got_cells[cell] = {"ttft_ms": ttft, "ratio": ratio, "above": ttft >= e["roofline_ms"], "e": e}
        ratios.append(ratio)

    if set(got_cells) != set(want["results"]):
        errors.append(f"prereg a30 cell set mismatch: {sorted(got_cells)} != {sorted(want['results'])}")
    bands = {"A2": (0.85, 1.20), "B2": (0.85, 1.25), "A6": (0.95, 1.60)}
    for cell, g in got_cells.items():
        w = want["results"][cell]
        key = "step_ms" if "step_ms" in g else "ttft_ms"
        e = g["e"]
        if not (_close(g[key], w[key]) and _close(g["ratio"], w["ratio"]) and g["above"] == w["above_roofline"]
                and _close(e["roofline_ms"], w["roofline_ms"]) and _close(e["kernel_est_ms"], w["kernel_est_ms"])):
            errors.append(f"prereg a30 {cell}: mismatch vs score.json")
    prof = want.get("profiles", {})
    n_roof = n_trace = 0
    for cl in want["claims"]:
        cid, cell = cl["claim"], cl["cell"]
        if cid in ("A1", "A5", "B1"):
            n_roof += 1
            v = "PASS" if got_cells[cell]["above"] else "MISS"
        elif cid in bands:
            lo, hi = bands[cid]
            v = "PASS" if lo <= got_cells[cell]["ratio"] <= hi else "MISS"
        elif cid in ("A3", "A4", "B3"):
            n_trace += 1
            cls = prof[cell]["classes"]
            if cid == "A3":
                v = "PASS" if cls["gemm"]["ms"] / est[cell]["classes_ms"]["gemm"] <= 1.00 else "MISS"
            elif cid == "A4":
                tgt = {"gemm": 113, "attention": 56, "other": 231.3}
                v = "PASS" if all(abs(cls[k]["calls"] / tgt[k] - 1) <= 0.10 for k in tgt) else "MISS"
            else:
                r_att = cls["attention"]["ms"] / est[cell]["classes_ms"]["attention"]
                v = "PASS" if 0.90 <= r_att <= 2.00 else "MISS"
        else:
            errors.append(f"prereg a30 unexpected claim {cid} {cell}")
            continue
        if v != cl["verdict"]:
            errors.append(f"prereg a30 {cid} {cell}: verdict {v} != {cl['verdict']}")

    abs_e = [abs(r - 1.0) for r in ratios]
    n_pass = sum(c["verdict"] == "PASS" for c in want["claims"])
    n_2 = sum(c["verdict"] == "PASS" for c in want["claims"] if c["claim"] in bands)
    n_2_tot = sum(c["claim"] in bands for c in want["claims"])
    lines = [
        f"  a30 ({len(ratios)} cells, {len(want['claims'])} claims: {n_pass}/{len(want['claims'])} pass; "
        f"{n_roof} roofline, {n_2}/{n_2_tot} two-sided, {n_trace} from saved profiles)",
        f"    |measured/est - 1|: median {statistics.median(abs_e):.1%}, max {max(abs_e):.1%}, "
        f"<=10%: {sum(x <= 0.10 for x in abs_e)}/{len(abs_e)}, >20%: {sum(x > 0.20 for x in abs_e)}/{len(abs_e)}",
    ]
    return abs_e, lines


def _mi_prof_verdict(cid: str, cell: str, cls: dict, est: dict) -> str:
    if cid == "D3":
        return "PASS" if cls.get("gemm", {}).get("ms", 0.0) / est[cell]["classes_ms"]["gemm"] <= 1.00 else "MISS"
    if cid == "D4":
        return "PASS" if cls["other"]["ms"] / est[cell]["classes_ms"]["other"] >= 1.50 else "MISS"
    if cid == "D5":
        return "PASS" if abs(cls.get("gemm", {}).get("calls", 0) / 145 - 1) <= 0.10 else "MISS"
    ec = est[cell]["classes_calls"]
    drift = any(ec.get(k) and cls.get(k, {}).get("calls") and abs(cls[k]["calls"] / ec[k] - 1) > 0.10
                for k in ("attention", "other"))
    return "PASS" if drift else "MISS"


def _check_prereg_mi308x(errors: list[str], root: Path = ROOT) -> tuple[list[float], list[str]]:
    d = root / "examples" / "prereg" / "qwen3-4b-mi308x"
    raw = d / "results" / "raw"
    pred = _load_json(d / "predictions.json")
    want = _load_json(d / "results" / "score.json")
    est = pred["estimates"]

    ratios = []
    got_cells: dict[str, dict] = {}
    dec_rows = _read_waves(raw / "decode.log")
    for batch in (1, 4, 8, 16):
        ws = [r for r in dec_rows if r["B"] == batch]
        ok = [r for r in ws if r["gate"]["ok"]]
        cell = f"decode-b{batch}"
        e = est[cell]
        ctx_mid = round(statistics.median(r["ctx_mid"] for r in ok))
        if abs(ctx_mid - 2450) / 2450 > 0.10:
            errors.append(f"prereg mi308x {cell}: ctx_mid {ctx_mid} differs >10% from 2450")
        step_ms = statistics.median(r["step_ms"] for r in ok)
        ratio = step_ms / e["kernel_est_ms"]
        got_cells[cell] = {"step_ms": step_ms, "ratio": ratio, "above": step_ms >= e["roofline_ms"], "e": e}
        ratios.append(ratio)

    pf_rows = _read_waves(raw / "prefill.log")
    for n in (2048, 8192):
        ok = [r["ttft_ms"] for r in pf_rows if r["prompt_tokens"] == n and r["usage_ok"]]
        cell = f"prefill-{n}"
        e = est[cell]
        ttft = statistics.median(ok)
        ratio = ttft / e["kernel_est_ms"]
        got_cells[cell] = {"ttft_ms": ttft, "ratio": ratio, "above": ttft >= e["roofline_ms"], "e": e}
        ratios.append(ratio)

    if set(got_cells) != set(want["results"]):
        errors.append(f"prereg mi308x cell set mismatch: {sorted(got_cells)} != {sorted(want['results'])}")
    bands = {"D2": (0.90, 2.40), "P2": (0.90, 2.00)}
    for cell, g in got_cells.items():
        w = want["results"][cell]
        key = "step_ms" if "step_ms" in g else "ttft_ms"
        e = g["e"]
        if not (_close(g[key], w[key]) and _close(g["ratio"], w["ratio"]) and g["above"] == w["above_roofline"]
                and _close(e["roofline_ms"], w["roofline_ms"]) and _close(e["kernel_est_ms"], w["kernel_est_ms"])):
            errors.append(f"prereg mi308x {cell}: mismatch vs score.json")
    prof = want.get("profiles", {})
    n_roof = n_trace = 0
    for cl in want["claims"]:
        cid, cell = cl["claim"], cl["cell"]
        if cid in ("D1", "P1"):
            n_roof += 1
            v = "PASS" if got_cells[cell]["above"] else "MISS"
        elif cid in bands:
            lo, hi = bands[cid]
            v = "PASS" if lo <= got_cells[cell]["ratio"] <= hi else "MISS"
        elif cid in ("D3", "D4", "D5", "D6"):
            n_trace += 1
            v = _mi_prof_verdict(cid, cell, prof[cell]["classes"], est)
            vc = _mi_prof_verdict(cid, cell, prof[cell]["classes_skinny_as_gemm"], est)
            if vc != cl.get("verdict_skinny_as_gemm"):
                errors.append(f"prereg mi308x {cid} {cell} skinny: verdict {vc} != {cl.get('verdict_skinny_as_gemm')}")
        else:
            errors.append(f"prereg mi308x unexpected claim {cid} {cell}")
            continue
        if v != cl["verdict"]:
            errors.append(f"prereg mi308x {cid} {cell}: verdict {v} != {cl['verdict']}")

    abs_e = [abs(r - 1.0) for r in ratios]
    n_pass = sum(c["verdict"] == "PASS" for c in want["claims"])
    n_2 = sum(c["verdict"] == "PASS" for c in want["claims"] if c["claim"] in bands)
    n_2_tot = sum(c["claim"] in bands for c in want["claims"])
    reg_miss = [f"{c['claim']}-{c['cell'].split('-')[-1].upper()}" for c in want["claims"] if c["verdict"] == "MISS"]
    cor_miss = [f"{c['claim']}-{c['cell'].split('-')[-1].upper()}" for c in want["claims"]
                if c.get("verdict_skinny_as_gemm", c["verdict"]) == "MISS"]
    lines = [
        f"  mi308x ({len(ratios)} cells, {len(want['claims'])} claims: {n_pass}/{len(want['claims'])} pass; "
        f"{n_roof} roofline, {n_2}/{n_2_tot} two-sided, {n_trace} from saved profiles)",
        f"    |measured/est - 1|: median {statistics.median(abs_e):.1%}, max {max(abs_e):.1%}, "
        f"<=10%: {sum(x <= 0.10 for x in abs_e)}/{len(abs_e)}, >20%: {sum(x > 0.20 for x in abs_e)}/{len(abs_e)}",
        f"    misses: registered={reg_miss}, wvSplitK-as-gemm={cor_miss}",
    ]
    return abs_e, lines


def check_prereg(errors: list[str], root: Path = ROOT) -> None:
    before = len(errors)
    a30_e, a30_lines = _check_prereg_a30(errors, root)
    mi_e, mi_lines = _check_prereg_mi308x(errors, root)
    all_e = a30_e + mi_e
    status = "verified" if len(errors) == before else f"FAILED ({len(errors) - before} mismatch(es))"
    print(f"[prereg] {len(all_e)} timing cells {status} from results/raw/*.log against predictions.json and score.json")
    for ln in a30_lines + mi_lines:
        print(ln)
    print(f"  combined ({len(all_e)} cells, {2 * len(all_e)} timing claims): median {statistics.median(all_e):.1%}, "
          f"max {max(all_e):.1%}, <=10%: {sum(x <= 0.10 for x in all_e)}/{len(all_e)}, "
          f">20%: {sum(x > 0.20 for x in all_e)}/{len(all_e)}")
    print("  note: the 11 trace-claim verdicts (A3, A4, B3, D3-D6) are re-evaluated from saved score.json profiles; "
          "re-extracting those profiles from Kineto traces needs servedfloor-prereg-traces-sanitized.tar "
          "(v0.5.0 release) and commit 23b2808.")


def check_blind2(errors: list[str], root: Path = ROOT) -> None:
    """The second blind test, by its own frozen scorer. The tree check needs the freeze commit from git, so an unpacked
    sdist cannot run it; everything else is compared with the committed score.json."""
    d = root / "examples" / "prereg" / "qwen3-32b-mi308x"
    want = _load_json(d / "results" / "score.json")
    scorer = _load_module("prereg_q32_score", d / "score.py")
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(d / "results" / "raw", Path(tmp) / "raw")
        with contextlib.redirect_stdout(io.StringIO()):
            scorer.main([str(Path(tmp) / "raw"), "--no-tree-check"])
        got = _load_json(Path(tmp) / "score.json")
    ok = got | {"tree_check": True} == want
    if not ok:
        errors.append("qwen3-32b-mi308x: the frozen scorer's output differs from results/score.json")
    p = want["primary"]
    print(f"[blind test 2] {p['cells']} cells {'verified' if ok else 'FAILED'} from results/raw by the frozen scorer: primary "
          f"{p['verdict']}, {p['within_15pct']}/{p['cells']} within 15%, median |err| {p['median_abs_err']:.1%}")


def check_baselines(errors: list[str], root: Path = ROOT) -> None:
    d = root / "examples" / "prereg" / "baselines"
    res = _load_module("prereg_baselines", d / "baselines.py").compare(root)
    snap = {r["case"]: r["measured_ms"] for r in _load_json(d / "insample-4a8c669.json")["rows"]}
    for path in sorted((root / "examples" / "validation").glob("*.json")):
        case = _load_json(path)
        meas = case.get("measured_step_ms") or 1000.0 * case.get("measured_ttft_s", 0.0)
        if path.stem in snap and not _close(meas, snap[path.stem], rel=1e-9):
            errors.append(f"baseline snapshot measured_ms drift for {path.stem}: {snap[path.stem]} != {meas}")
    m = res["methods"]
    print(f"[baselines] {len(res['cells'])} pre-registered cells vs one-line baselines fitted on {res['insample_rows']} rows bundled at 4a8c669")
    for name in ("servedfloor", res["best_baseline"]["all"], res["best_baseline"]["mi308x"]):
        q = m[name]
        print(f"  {name}: median |err| {q['med_abs']:.1%}, max {q['max_abs']:.1%} | A30 {q['a30']['med_abs']:.1%}, MI308X {q['mi308x']['med_abs']:.1%}")


def check_validate(errors: list[str]) -> None:
    from servedfloor import core, throughput as tq  # noqa: I001

    dev = core.load_device("mi308x")
    val_cases = sorted((ROOT / "examples" / "validation").glob("*.json"))
    v = core.validate_cases(val_cases, dev)
    ts = v["throughput_summary"]
    cells = [c for r in v["throughput"] for c in r["cells"]]
    uncal = [c["measured_tok_s"] / c["at_estimate_tok_s"] for c in cells]
    print(f"[validate] {len(v['cases'])} step rows, {ts['cells']} backtest throughput cells")
    print(f"  backtest: median |err| {ts['median_abs_error']:.1%}, p90 {ts['p90_abs_error']:.1%}, "
          f"max {ts['max_abs_error']:.1%}, signed median {ts['median_error']:+.1%}, mean {ts['mean_error']:+.1%}, "
          f"{ts['positive_errors']}/{ts['cells']} positive, {ts['within_band']}/{ts['cells']} inside band")
    print(f"  uncalibrated meas/at_est: {min(uncal):.2f}-{max(uncal):.2f}x "
          f"(median |err| {ts['at_estimate_median_abs_error']:.1%})")
    loso = tq.loso_throughput(val_cases, dev)
    lo = loso["overall"]
    lq = lo["raw"]
    print(f"  LOSO ({lo['folds']} folds, {lo['cells']} cells, {lo['skipped_sessions']} skipped): "
          f"median |err| {lq['p50_abs']:.1%}, max {lq['max_abs']:.1%}, bias {lq['p50']:+.1%}, "
          f"{lo['within_train_asym_band']}/{lo['cells']} in train-only asym band")

    vi = core.validate_cases(sorted((ROOT / "examples" / "independent" / "glm53-mi308x-8k1k" / "cases").glob("*.json")), dev)
    tsi = vi["throughput_summary"]
    print(f"  independent cases on current release: {tsi['cells']} cells, median |err| {tsi['median_abs_error']:.1%}, "
          f"max {tsi['max_abs_error']:.1%}, {tsi['positive_errors']}/{tsi['cells']} positive, "
          f"{tsi['within_band']}/{tsi['cells']} inside band")

    a30_dev = core.load_device("a30")
    rebuilt = 0
    for pname, dname, pdev in (("qwen3-a30", None, a30_dev), ("qwen3-4b-mi308x", "qwen3-4b", dev)):
        pred = _load_json(ROOT / "examples" / "prereg" / pname / "predictions.json")
        sc = _load_json(ROOT / "examples" / "prereg" / pname / "results" / "score.json")
        abs_old, abs_now = [], []
        for cell, e in pred["estimates"].items():
            mod = core.Model(dname or e["model"])
            if "prefill" in cell:
                toks = int(cell.split("-")[-1]) if dname else e["new"]
                run = core.prefill_run(mod, pdev, tp=1, ep=1, new=toks, chunk=8192)
                r_ms, k_ms = run["roofline_ms"], run["kernel_est_ms"]
            else:
                b = int(cell.split("-b")[-1]) if dname else e["batch"]
                ctx = 2450 if dname else e["ctx"]
                ds = core.decode_step(mod, pdev, tp=1, ep=1, batch=b, ctx=ctx, rows=1)
                ke = core.kernel_estimate(mod, pdev, ds, tp=1, ep=1, batch=b, rows=1)
                r_ms, k_ms = ds["roofline_ms"], ke["kernel_est_ms"]
            rebuilt += 1
            if abs(r_ms - e["roofline_ms"]) > 0.01:
                errors.append(f"frozen roofline drift {pname}/{cell}: got {r_ms:.4f} != {e['roofline_ms']}")
            m_row = sc["results"][cell]
            mm = m_row.get("step_ms") or m_row.get("ttft_ms")
            if mm:
                abs_old.append(abs(mm / e["kernel_est_ms"] - 1.0))
                abs_now.append(abs(mm / k_ms - 1.0))
        print(f"  post-hoc replay {pname} (frozen roofline checked; kernel_est updated in 0.9.0): "
              f"median |err| {statistics.median(abs_old):.1%} -> {statistics.median(abs_now):.1%}")
    print(f"  frozen pre-reg rooflines on current release: {rebuilt} cells checked (tol 0.01 ms)")

    svg_script = ROOT / "docs" / "img" / "make_validation_svg.py"
    if svg_script.is_file():
        mod = _load_module("make_validation_svg", svg_script)
        listed_seq = [k for _, rows in mod.GROUPS for k, _ in rows]
        listed = set(listed_seq)
        excluded = set(getattr(mod, "EXCLUDED", {}))
        actual = {c["case"] for c in v["cases"]}
        if len(listed_seq) != len(listed):
            errors.append("make_validation_svg.py GROUPS contains duplicate case keys")
        elif listed & excluded:
            errors.append(f"make_validation_svg.py GROUPS/EXCLUDED overlap: {sorted(listed & excluded)}")
        elif (listed | excluded) != actual:
            errors.append(f"make_validation_svg.py GROUPS mismatch: missing={sorted(actual - (listed | excluded))} extra={sorted((listed | excluded) - actual)}")
        else:
            print(f"  validation SVG groups: {len(listed)}/{len(actual)} step rows covered ({len(excluded)} excluded)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify bundled validation, independent, and pre-registered results.")
    ap.add_argument("--skip-validate", action="store_true", help="skip running `servedfloor validate`")
    args = ap.parse_args()

    errors: list[str] = []
    check_independent(errors)
    check_prereg(errors)
    check_blind2(errors)
    check_baselines(errors)
    if not args.skip_validate:
        check_validate(errors)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("OK: all checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
