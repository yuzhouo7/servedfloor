#!/usr/bin/env python3
"""Generate validation cards, tables, CLI snippets, and validation.svg from live code & JSON.

Single source of truth for numbers in README.md, docs/validation.md, docs/throughput.md,
docs/negative-results.md, and docs/img/validation.svg.  Also verifies that
`servedfloor/constants.py`, `examples/independent/glm53-mi308x-8k1k/README.md`,
`examples/prereg/README.md`, and the A30 B1 kernel sum match live outputs, and that the README's
words about the one-line baselines (examples/prereg/baselines/) still hold.

Usage:
  python3 scripts/gen_docs.py          # rewrite generated blocks and validation.svg
  python3 scripts/gen_docs.py --check  # exit 1 if anything drifts (no files written)
"""
from __future__ import annotations

import argparse
import contextlib
import difflib
import importlib.util
import io
import json
import math
import os
import re
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from servedfloor import constants as const  # noqa: E402
from servedfloor import core  # noqa: E402
from servedfloor import throughput as tq  # noqa: E402

GH_BLOB = "https://github.com/yuzhouo7/servedfloor/blob/main"
GH_TREE = "https://github.com/yuzhouo7/servedfloor/tree/main"
BASELINE_PROSE = {
    "roofline": "the roofline alone",
    "roofline x k(device, phase)": "the roofline times the median measured ÷ roofline of that device and phase",
    "roofline x k(device)": "the roofline times the device's median measured ÷ roofline",
    "roofline x k(all rows)": "the roofline times the median measured ÷ roofline of all rows",
    "nearest row, roofline-scaled": "the nearest bundled row scaled by roofline",
    "roofline affine(device, phase)": "a least-squares `a + b × roofline` per device and phase",
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_svg_mod():
    p = ROOT / "docs" / "img" / "make_validation_svg.py"
    spec = importlib.util.spec_from_file_location("make_validation_svg", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_baselines_mod():
    p = ROOT / "examples" / "prereg" / "baselines" / "baselines.py"
    spec = importlib.util.spec_from_file_location("prereg_baselines", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_cli(*args: str) -> str:
    old = Path.cwd()
    buf = io.StringIO()
    err = io.StringIO()
    try:
        os.chdir(ROOT)
        core._WARNED.clear()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            rc = core.main(list(args))
    finally:
        os.chdir(old)
    if rc != 0:
        raise SystemExit(f"gen_docs: servedfloor {' '.join(args)} exited {rc}: {err.getvalue()}")
    return buf.getvalue().lstrip("\n").rstrip("\n")


def _blind2_stats() -> dict:
    """The second blind test (examples/prereg/qwen3-32b-mi308x/), from the frozen scorer's score.json."""
    sc = _load_json(ROOT / "examples" / "prereg" / "qwen3-32b-mi308x" / "results" / "score.json")

    def tier(key: str, phase: str = "") -> dict:
        e = [c[key] for n, c in sc["cells"].items() if n.startswith(phase)]
        a = [abs(x) for x in e]
        return {"n": len(e), "med": statistics.median(a), "max": max(a), "le10": sum(x <= 0.10 for x in a),
                "le15": sum(x <= 0.15 for x in a), "gt20": sum(x > 0.20 for x in a), "signed": statistics.median(e),
                "lo": min(e), "hi": max(e)}

    verdicts = [sc["primary"]["verdict"]] + [sc[k]["verdict"] for k in ("S1_zero_shot", "S2_baselines", "S3_by_phase", "S4_roofline")]
    return {"score": sc, "verdicts": verdicts, "collect": tier("err_collect"), "zero": tier("err_zero_shot"),
            "collect_dec": tier("err_collect", "decode"), "collect_pf": tier("err_collect", "prefill"),
            "zero_dec": tier("err_zero_shot", "decode"), "zero_pf": tier("err_zero_shot", "prefill"),
            "best_baseline": min(b["baseline_median_abs_err"] for b in sc["S2_baselines"]["by_baseline"].values())}


def _blind2_reprices(errors: list[str]) -> None:
    """README says the current release prices the second blind test's cells as they were frozen."""
    d = ROOT / "examples" / "prereg" / "qwen3-32b-mi308x"
    spec = importlib.util.spec_from_file_location("prereg_q32_predict", d / "make_predictions.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with tempfile.TemporaryDirectory() as tmp:
        for name, args, frozen in (("zero-shot", [], d / "predictions.json"),
                                   ("collect", ["--device", str(d / "collect" / "mi308x-node.json")], d / "collect" / "collect-tier.json")):
            out = Path(tmp) / f"{name}.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = mod.main([*args, "--out", str(out)])
            got, want = (({c: v["kernel_est_ms"] for c, v in _load_json(p)["estimates"].items()}) for p in (out, frozen))
            if rc or got != want:
                errors.append(f"this release no longer prices the second blind test's {name} tier as frozen: reword the "
                              "README's 'as they were frozen' and say which release the result belongs to")


def _prereg_stats() -> dict:
    a30 = _load_json(ROOT / "examples" / "prereg" / "qwen3-a30" / "results" / "score.json")
    mi = _load_json(ROOT / "examples" / "prereg" / "qwen3-4b-mi308x" / "results" / "score.json")

    def summarize(sc: dict, roof_ids: set[str], two_ids: set[str]) -> dict:
        ratios = {k: v["ratio"] for k, v in sc["results"].items()}
        errs = [r - 1.0 for r in ratios.values()]
        abs_e = [abs(e) for e in errs]
        claims = sc["claims"]
        return {
            "n": len(ratios),
            "ratios": ratios,
            "errs": errs,
            "abs_e": abs_e,
            "med_abs": statistics.median(abs_e),
            "max_abs": max(abs_e),
            "le10": sum(x <= 0.10 for x in abs_e),
            "gt20": sum(x > 0.20 for x in abs_e),
            "claims_pass": sum(c["verdict"] == "PASS" for c in claims),
            "claims_tot": len(claims),
            "roof_pass": sum(c["verdict"] == "PASS" for c in claims if c["claim"] in roof_ids),
            "roof_tot": sum(c["claim"] in roof_ids for c in claims),
            "two_pass": sum(c["verdict"] == "PASS" for c in claims if c["claim"] in two_ids),
            "two_tot": sum(c["claim"] in two_ids for c in claims),
            "trace_pass": sum(c["verdict"] == "PASS" for c in claims if c["claim"] not in roof_ids | two_ids),
            "trace_tot": sum(c["claim"] not in roof_ids | two_ids for c in claims),
        }

    sa = summarize(a30, {"A1", "A5", "B1"}, {"A2", "A6", "B2"})
    sm = summarize(mi, {"D1", "P1"}, {"D2", "P2"})
    comb_abs = sa["abs_e"] + sm["abs_e"]
    comb = {
        "n": sa["n"] + sm["n"],
        "med_abs": statistics.median(comb_abs),
        "max_abs": max(comb_abs),
        "le10": sa["le10"] + sm["le10"],
        "gt20": sa["gt20"] + sm["gt20"],
        "claims_pass": sa["claims_pass"] + sm["claims_pass"],
        "claims_tot": sa["claims_tot"] + sm["claims_tot"],
        "roof_pass": sa["roof_pass"] + sm["roof_pass"],
        "roof_tot": sa["roof_tot"] + sm["roof_tot"],
        "two_pass": sa["two_pass"] + sm["two_pass"],
        "two_tot": sa["two_tot"] + sm["two_tot"],
        "trace_pass": sa["trace_pass"] + sm["trace_pass"],
        "trace_tot": sa["trace_tot"] + sm["trace_tot"],
    }
    return {"a30": sa, "mi308x": sm, "combined": comb}


def _indep_stats(prior_bias: float) -> dict:
    sc = _load_json(ROOT / "examples" / "independent" / "glm53-mi308x-8k1k" / "score.json")
    rows = []
    for boot in ("mtp", "nospec"):
        for label, entry in sc["scores"][boot].items():
            p, m = entry["predicted_tok_s"], entry["measured_tok_s"]
            lo, hi = entry["interval_tok_s"]
            margin = min(m - lo, hi - m)
            p_adj = p / (1.0 + prior_bias)
            rows.append({
                "boot": boot, "label": label, "m": m, "p": p, "err": entry["error"],
                "mp": m / p - 1.0, "inside": entry["inside_interval"],
                "margin": margin, "margin_pct": margin / p,
                "lo": lo, "hi": hi, "p_adj": p_adj, "err_adj": p_adj / m - 1.0,
                "at_meas": entry.get("at_measured_yield"),
            })
    def _slice_stats(items: list[tuple[float, float]]) -> dict:
        errs = [p / m - 1.0 for p, m in items]
        mps = [m / p - 1.0 for p, m in items]
        adjs = [(p / (1.0 + prior_bias)) / m - 1.0 for p, m in items]
        return {
            "n": len(items),
            "pos": sum(e > 0 for e in errs),
            "med": statistics.median(errs),
            "max": max(abs(e) for e in errs),
            "max_signed": max(errs, key=abs),
            "mp_med": statistics.median(mps),
            "mp_min": min(mps),
            "adj_med_abs": statistics.median(abs(e) for e in adjs),
            "adj_med": statistics.median(adjs),
            "adj_max_abs": max(abs(e) for e in adjs),
            "adj_pos": sum(e > 0 for e in adjs),
        }

    mtp = [r for r in rows if r["boot"] == "mtp"]
    ns = [r for r in rows if r["boot"] == "nospec"]
    mtp_am_pairs = [(r["at_meas"]["predicted_tok_s"], r["m"]) for r in mtp if r["at_meas"]]
    s_all = _slice_stats([(r["p"], r["m"]) for r in rows])
    s_mtp = _slice_stats([(r["p"], r["m"]) for r in mtp])
    s_mtp_am = _slice_stats(mtp_am_pairs)
    s_ns = _slice_stats([(r["p"], r["m"]) for r in ns])
    tight = min(rows, key=lambda r: r["margin"])
    return {
        "n": s_all["n"],
        "inside": sum(r["inside"] for r in rows),
        "pos": s_all["pos"],
        "med_err": s_all["med"],
        "max_err": s_all["max_signed"],
        "med_mp": s_all["mp_med"],
        "min_mp": s_all["mp_min"],
        "mtp_med": s_mtp["med"],
        "mtp_max": s_mtp["max_signed"],
        "mtp_pos": s_mtp["pos"],
        "mtp_n": s_mtp["n"],
        "mtp_am_med": s_mtp_am["med"],
        "mtp_am_max": s_mtp_am["max_signed"],
        "mtp_am_pos": s_mtp_am["pos"],
        "mtp_am_n": s_mtp_am["n"],
        "ns_med": s_ns["med"],
        "ns_max": s_ns["max_signed"],
        "ns_pos": s_ns["pos"],
        "ns_n": s_ns["n"],
        "slices": {"all": s_all, "mtp": s_mtp, "mtp_am": s_mtp_am, "nospec": s_ns},
        "adj_med_abs": s_all["adj_med_abs"],
        "adj_med": s_all["adj_med"],
        "adj_max_abs": s_all["adj_max_abs"],
        "adj_pos": s_all["adj_pos"],
        "tight": tight,
    }


def _cross_stack_negative(dev: dict) -> dict:
    m = core.Model("glm53")
    cdir = ROOT / "examples" / "validation"
    stock_files = [cdir / f"glm53-hot8k-b{b}-stepfit.json" for b in (1, 4, 8)] + [cdir / "glm53-cold8k-prefill.json"]
    cal = tq.calibration(m, dev, tp=8, ep=1, rows=6, cases=tq.load_cases(stock_files))
    indep = _load_json(ROOT / "examples" / "independent" / "glm53-mi308x-8k1k" / "cases" / "glm53-indep-tput-8k1k-mtp.json")
    rows = []
    for cell in indep["cells"]:
        w = tq.Workload(m, dev, tp=8, ep=1, rows=6, input_len=cell["input"],
                        cached=cell.get("cached", 0), output=cell["output"], chunk=8192)
        p = tq.predict(w, cal, [cell["concurrency"]], cell["yield"])[0]["output_tok_s"]["point"]
        meas = cell["output_tok_s"]
        rows.append({"label": cell["label"], "c": cell["concurrency"], "yield": cell["yield"],
                     "measured": meas, "stock_pred": p, "err": p / meas - 1.0})
    cs_dir = ROOT / "examples" / "case-study"
    step_rows = []
    for fn in ("glm53-mi308x-tuned-b1.json", "glm53-mi308x-tuned-c8.json"):
        d = _load_json(cs_dir / fn)
        r = core.check_case(d, dev)
        step_rows.append({"case": Path(fn).stem, "est": r["kernel_est_ms"],
                          "meas": r["measured_step_ms"], "ratio": r["measured_to_model"],
                          "err": r["kernel_est_ms"] / r["measured_step_ms"] - 1.0})
    return {"cells": rows, "steps": step_rows,
            "min_err": min(r["err"] for r in rows), "max_err": max(r["err"] for r in rows),
            "med_err": statistics.median(r["err"] for r in rows)}


def _check_constants(val: dict, ind: dict, errors: list[str]) -> None:
    ts = val["throughput_summary"]
    cells = [c for r in val["throughput"] for c in r["cells"]]
    ratios = [c["measured_tok_s"] / c["at_estimate_tok_s"] for c in cells]
    checks = [
        ("BACKTEST_N", const.BACKTEST_N, ts["cells"], 0),
        ("BACKTEST_POSITIVE", const.BACKTEST_POSITIVE, ts["positive_errors"], 0),
        ("BACKTEST_MEDIAN_ABS_ERROR", const.BACKTEST_MEDIAN_ABS_ERROR, ts["median_abs_error"], 1e-5),
        ("BACKTEST_MAX_ABS_ERROR", const.BACKTEST_MAX_ABS_ERROR, ts["max_abs_error"], 1e-5),
        ("BACKTEST_SIGNED_MEDIAN_ERROR", const.BACKTEST_SIGNED_MEDIAN_ERROR, ts["median_error"], 1e-5),
        ("BACKTEST_SIGNED_MEAN_ERROR", const.BACKTEST_SIGNED_MEAN_ERROR, ts["mean_error"], 1e-5),
        ("BACKTEST_UNSCALED_RATIO_RANGE[0]", const.BACKTEST_UNSCALED_RATIO_RANGE[0], min(ratios), 1e-5),
        ("BACKTEST_UNSCALED_RATIO_RANGE[1]", const.BACKTEST_UNSCALED_RATIO_RANGE[1], max(ratios), 1e-5),
        ("INDEPENDENT_N", const.INDEPENDENT_N, ind["n"], 0),
        ("INDEPENDENT_POSITIVE", const.INDEPENDENT_POSITIVE, ind["pos"], 0),
        ("INDEPENDENT_PRIOR_BIAS['all']", const.INDEPENDENT_PRIOR_BIAS["all"], ind["med_err"], 1e-5),
        ("INDEPENDENT_PRIOR_BIAS['mtp']", const.INDEPENDENT_PRIOR_BIAS["mtp"], ind["mtp_med"], 1e-5),
        ("INDEPENDENT_PRIOR_BIAS['mtp_at_measured_yield']", const.INDEPENDENT_PRIOR_BIAS["mtp_at_measured_yield"], ind["mtp_am_med"], 1e-5),
        ("INDEPENDENT_PRIOR_BIAS['nospec']", const.INDEPENDENT_PRIOR_BIAS["nospec"], ind["ns_med"], 1e-5),
        ("INDEPENDENT_PRIOR_BIAS['max_abs']", const.INDEPENDENT_PRIOR_BIAS["max_abs"], ind["max_err"], 1e-5),
    ]
    for k in ("min", "p10", "p50", "p90", "max"):
        checks.append((f"BACKTEST_ERROR_QUANTILES[{k!r}]", const.BACKTEST_ERROR_QUANTILES[k], ts["quantiles"][k], 1e-5))
        checks.append((f"BACKTEST_RATE_REL_QUANTILES[{k!r}]", const.BACKTEST_RATE_REL_QUANTILES[k], ts["rate_rel_quantiles"][k], 1e-5))
    for name, got, want, tol in checks:
        if tol == 0:
            if got != want:
                errors.append(f"constants.py drift: {name} = {got!r} != {want!r}")
        elif not math.isclose(got, want, abs_tol=tol):
            errors.append(f"constants.py drift: {name} = {got:.6f} != {want:.6f}")


def _fmt_pct_signed(x: float) -> str:
    return f"{x:+.1%}".replace("-", "−")


def _build_blocks(val: dict, loso: dict, pr: dict, ind: dict, neg: dict, svg_mod, bl: dict, b2: dict) -> dict[str, dict[str, str]]:
    ts = val["throughput_summary"]
    lo = loso["overall"]
    lq = lo["raw"]
    cells = [c for r in val["throughput"] for c in r["cells"]]
    ratios = [c["measured_tok_s"] / c["at_estimate_tok_s"] for c in cells]
    n_step = len(val["cases"])
    n_plot = sum(len(rows) for _, rows in svg_mod.GROUPS)
    excl_note = ("" if not svg_mod.EXCLUDED else
                 " Excluded from plot: " + ", ".join(f"`{k}` ({v})" for k, v in sorted(svg_mod.EXCLUDED.items())) + ".")
    elo, ehi = tq.band_error_bounds(const.BANDS["calibrated"])
    band_equiv = f"`{elo:+.2%}` to `{ehi:+.2%}`".replace("-", "−")
    pa, pm, pc = pr["a30"], pr["mi308x"], pr["combined"]
    tight = ind["tight"]
    sk_dsv = next((s for s in loso["skipped"] if "DeepSeek" in s["model"]), None)
    sk_note = f"; {sk_dsv['cells']} DeepSeek-V4.1-Flash cells skipped (1 session only)" if sk_dsv else ""
    glm_arms = [r for r in val["throughput"] if r["case"].startswith("glm53-")]
    dsv_arms = [r for r in val["throughput"] if r["case"].startswith("dsv41-")]
    n_arms = len(val["throughput"])
    n_sessions = len({r.get("session") or r["case"] for r in val["throughput"]})
    n_glm_cells = sum(len(r["cells"]) for r in glm_arms)
    n_dsv_cells = sum(len(r["cells"]) for r in dsv_arms)
    n_outliers = sum(bool(c.get("known_outlier")) for c in cells)
    bm, bb = bl["methods"], bl["best_baseline"]
    a30_b16_e = _fmt_pct_signed(pa["ratios"]["A-decode-b16-ctx2450"] - 1.0)
    a30_p2k_e = _fmt_pct_signed(pa["ratios"]["A-prefill-2048"] - 1.0)
    a30_p8k_e = _fmt_pct_signed(pa["ratios"]["A-prefill-8192"] - 1.0)
    mi_b1_e = _fmt_pct_signed(pm["ratios"]["decode-b1"] - 1.0)
    loso_arms = sum(len(f["arms"]) for f in loso["folds"])

    # LOSO table (built before evidence_card_block so README can embed it in a collapsible <details> block)
    glm_cells = [c for r in glm_arms for c in r["cells"]]
    dsv_cells = [c for r in dsv_arms for c in r["cells"]]
    loso_lines = [
        "| Held-out session | Arms | n | `k_pf` (donors) | Train-only asym band | Raw med / max `\\|err\\|` | Raw bias | In train asym band | Train-bias-adj med / bias |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for f in loso["folds"]:
        a, b = f["train_asym_rate_band"]
        rq, aq = f["raw"], f["bias_adjusted"]
        loso_lines.append(
            f"| `{f['session']}` | {len(f['arms'])} | {f['cells']} | {f['k_pf']:.3f} ({f['k_pf_donors']}) | "
            f"`[{1 - a:.2f}P, {1 + b:.2f}P]` | {rq['p50_abs']:.1%} / {rq['max_abs']:.1%} | "
            f"{_fmt_pct_signed(rq['p50'])} | {f['within_train_asym_band']}/{f['cells']} | "
            f"{aq['p50_abs']:.1%} / {_fmt_pct_signed(aq['p50'])} |"
        )
    laq = lo["bias_adjusted"]
    loso_lines.append(
        f"| **LOSO overall ({lo['folds']} folds)** | **{loso_arms}** | **{lo['cells']}** | — | — | "
        f"**{lq['p50_abs']:.1%} / {lq['max_abs']:.1%}** | **{_fmt_pct_signed(lq['p50'])}** | "
        f"**{lo['within_train_asym_band']}/{lo['cells']}** | "
        f"**{laq['p50_abs']:.1%} / {_fmt_pct_signed(laq['p50'])}** |"
    )
    for sk in loso["skipped"]:
        loso_lines.append(f"| `{sk['session']}` *(skipped)* | {len(sk['arms'])} | {sk.get('cells', '—')} | — | — | — | — | — | {sk['reason']} |")
    glm_ref_kpf = next(r["calibration"]["k_pf"] for r in glm_arms)
    loso_lines.append(
        f"| *Reference: in-sample GLM-5.3* | *{len(glm_arms)}* | *{len(glm_cells)}* | *{glm_ref_kpf:.3f} (1)* | *`[0.85P, 1.15P]`* | "
        f"*{statistics.median(abs(c['error']) for c in glm_cells):.1%} / {max(abs(c['error']) for c in glm_cells):.1%}* | "
        f"*{_fmt_pct_signed(statistics.median(c['error'] for c in glm_cells))}* | "
        f"*{sum(c['inside_band'] for c in glm_cells)}/{len(glm_cells)}* | *—* |"
    )
    loso_table = "\n".join(loso_lines)

    def evidence_card_block(abs_links: bool) -> str:
        val_link = f"{GH_BLOB}/docs/validation.md" if abs_links else "validation.md"
        tput_link = f"{GH_BLOB}/docs/throughput.md" if abs_links else "throughput.md"
        neg_link = f"{GH_BLOB}/docs/negative-results.md" if abs_links else "negative-results.md"
        ind_link = f"{GH_TREE}/examples/independent/glm53-mi308x-8k1k/" if abs_links else "../examples/independent/glm53-mi308x-8k1k/"
        a30_link = f"{GH_TREE}/examples/prereg/qwen3-a30/results/" if abs_links else "../examples/prereg/qwen3-a30/results/"
        mi_link = f"{GH_TREE}/examples/prereg/qwen3-4b-mi308x/results/" if abs_links else "../examples/prereg/qwen3-4b-mi308x/results/"
        q32_link = f"{GH_TREE}/examples/prereg/qwen3-32b-mi308x/results/" if abs_links else "../examples/prereg/qwen3-32b-mi308x/results/"
        out_lines = [
            f"**Takeaway:** on a node measured at the model's own shapes, step estimates missed a frozen blind test by a median **`{b2['collect']['med']:.1%}`** (max `{b2['collect']['max']:.1%}`, {b2['collect']['n']} cells); from the bundled tables alone, zero-shot, they miss by `{b2['zero']['med']:.1%}` there and **`{pc['med_abs']:.1%}`** on the earlier pre-registrations (max `{pc['max_abs']:.1%}`); calibrated closed-loop throughput runs roughly **5% high** on another node (median `{_fmt_pct_signed(ind['med_err'])}`, max `{_fmt_pct_signed(ind['max_err'])}`, {ind['pos']}/{ind['n']} high).",
            "",
            "| Evidence tier | Dataset | Headline cell error | Key caveat |",
            "|---|---|---|---|",
            f"| **1. In-sample bundled** *(not predictive evidence)* | **{n_step} step rows** ({n_plot} plotted) / **{ts['cells']} throughput cells** ({n_arms} arms, {n_sessions} sessions; {n_glm_cells} GLM-5.3 + {n_dsv_cells} DSV4.1) | **LOSO ({lo['folds']} GLM-5.3 sessions, {lo['cells']} cells):** median `{lq['p50_abs']:.1%}`, max `{lq['max_abs']:.1%}`, bias `{_fmt_pct_signed(lq['p50'])}`, {lo['within_train_asym_band']}/{lo['cells']} in train-only asym band.<br>**In-sample ({ts['cells']} cells):** median `{ts['median_abs_error']:.1%}`, p90 `{ts['p90_abs_error']:.1%}`, max `{ts['max_abs_error']:.1%}`, bias `{_fmt_pct_signed(ts['median_error'])}` (mean `{_fmt_pct_signed(ts['mean_error'])}`, {ts['positive_errors']}/{ts['cells']} positive), {ts['within_band']}/{ts['cells']} inside ±15%. | **Not predictive evidence:** the ±15% band was fitted on these {ts['cells']} cells, includes {n_outliers} known C9 outliers (up to `+{ts['max_abs_error']:.1%}`), 11 cells share the prefill-calibration session, all GLM-5.3 LOSO folds still share the same 3 external decode stepfit cases, and LOSO fits `k_pf` as the median over other sessions' cold throughput cells plus the shipped cold-TTFT case when its session is not held out (5 of 6 folds), not from that one case alone{sk_note}. ([LOSO]({tput_link}#leave-one-session-out-loso) · [backtest]({tput_link}#backtest)) |",
            f"| **2. Prospective public** *(zero-shot step, pre-registered)* | **{pc['n']} cells** across 2 public pre-registrations:<br>• [A30]({a30_link}) (Qwen3-1.7B + 4B 8K/15K): **{pa['n']} cells**<br>• [MI308X]({mi_link}) (Qwen3-4B, vLLM 0.34 ROCm): **{pm['n']} cells** | **Combined (`\\|meas/est − 1\\|`):** median **`{pc['med_abs']:.1%}`**, max **`{pc['max_abs']:.1%}`**, ≤10%: **{pc['le10']}/{pc['n']}**, >20%: **{pc['gt20']}/{pc['n']}**.<br>• **A30:** median `{pa['med_abs']:.1%}`, max `{pa['max_abs']:.1%}`, ≤10%: {pa['le10']}/{pa['n']}, >20%: {pa['gt20']}/{pa['n']}.<br>• **MI308X:** median `{pm['med_abs']:.1%}`, max `{pm['max_abs']:.1%}`, ≤10%: {pm['le10']}/{pm['n']}, >20%: {pm['gt20']}/{pm['n']}.<br>**Best one-line baseline** per slice: pooled `{bm[bb['all']]['med_abs']:.1%}`, A30 `{bm[bb['a30']]['a30']['med_abs']:.1%}`, MI308X `{bm[bb['mi308x']]['mi308x']['med_abs']:.1%}` ([baselines]({val_link}#against-one-line-baselines)). | Unseen model/stack; A30 decode B16 missed (`{a30_b16_e}`) and prefill hit `{a30_p2k_e}`/`{a30_p8k_e}`; MI308X B1 switched to `wvSplitK` (`{mi_b1_e}`) and {pm['le10']}/{pm['n']} landed ≤10%. ([table]({val_link}#pre-registered-step-estimates)) |",
            f"| **2b. Prospective public, node measured first** *(pre-registered, measurement code frozen too)* | [**{b2['collect']['n']} cells**]({q32_link}): Qwen3-32B TP4 on MI308X, decode B1–B32 at 2K–16K context, prefill 1K–16K. The model had never been run; `servedfloor-collect` had measured its shapes on the node | **Collect tier (`\\|meas/est − 1\\|`):** median **`{b2['collect']['med']:.1%}`**, max `{b2['collect']['max']:.1%}`, ≤15%: **{b2['collect']['le15']}/{b2['collect']['n']}**.<br>**Zero-shot tier:** median `{b2['zero']['med']:.1%}`, max `{b2['zero']['max']:.1%}`, ≤15%: {b2['zero']['le15']}/{b2['zero']['n']}.<br>**Best pre-registered baseline:** `{b2['best_baseline']:.1%}`. | One dense model, one node, one engine build, no speculative decoding. All {b2['collect_pf']['n']} prefills run slower than estimated (`{_fmt_pct_signed(b2['collect_pf']['lo'])}` to `{_fmt_pct_signed(b2['collect_pf']['hi'])}`). ([table]({val_link}#second-blind-test)) |",
            f"| **3. Node-transfer throughput** *(calibrated, private pre-reg)* | [**{ind['n']} GLM-5.3 cells**]({ind_link}) (8K/1K, C1–C8, MTP + no-spec, two boots on `node2`, calibrated from 4 cases/boot on `node1`) | **Raw (`P/M − 1`):** median **`{_fmt_pct_signed(ind['med_err'])}`**, max **`{_fmt_pct_signed(ind['max_err'])}`**, **{ind['pos']}/{ind['n']} all high** (MTP `{_fmt_pct_signed(ind['mtp_med'])}` at assumed yield 3.4 / `{_fmt_pct_signed(ind['mtp_am_med'])}` at measured yield; no-spec `{_fmt_pct_signed(ind['ns_med'])}`).<br>Equiv. `M/P − 1`: median `{_fmt_pct_signed(ind['med_mp'])}`, min `{_fmt_pct_signed(ind['min_mp'])}`. | Same 8K/1K shape as 11 backtest cells; registered in a private repo before running. {ind['inside']}/{ind['n']} inside `[0.85P, 1.15P]` (equiv. `P/M − 1` in {band_equiv}); tightest cell (`{tight['boot']} {tight['label']}`) is `{tight['margin']:.2f}` tok/s (`{tight['margin_pct']:.2%}` of `P`) inside the edge. |",
            "",
            f"- *Claim-count footnote:* the earlier “{pa['claims_pass']} of {pa['claims_tot']}” (A30) and “{pm['claims_pass']} of {pm['claims_tot']}” (MI308X) tallies mix claim types — **{pc['roof_tot']} of the {pc['claims_tot']} claims** ({pa['roof_tot']}/{pa['claims_tot']} A30, {pm['roof_tot']}/{pm['claims_tot']} MI308X) are directional `measured ≥ roofline` assertions, {pc['two_tot']} are two-sided total-time checks ({pc['two_pass']}/{pc['two_tot']} passed, several with wide bands), and {pc['trace_tot']} are trace checks ({pc['trace_pass']}/{pc['trace_tot']} passed). Use the cell errors above as the headline.",
            f"- *Less calibration & negative transfer:* decode-only calibration median `|error|` is `{ts['decode_only']['median_abs_error']:.1%}` (`{_fmt_pct_signed(ts['decode_only']['min_error'])}` to `{_fmt_pct_signed(ts['decode_only']['max_error'])}`); uncalibrated runs `{min(ratios):.2f}–{max(ratios):.2f}×` measured/estimate (median `|error|` `{ts['at_estimate_median_abs_error']:.1%}`). Applying stock GLM-5.3 ratios to the tuned-path `node2` MTP cells runs `{_fmt_pct_signed(neg['min_err'])}` to `{_fmt_pct_signed(neg['max_err'])}` (median `{_fmt_pct_signed(neg['med_err'])}`); see [negative results]({neg_link}) for reproducible and unbundled failures.{excl_note}",
        ]
        if abs_links:
            out_lines += [
                "",
                f"<details><summary>Per-fold LOSO table ({lo['folds']} GLM-5.3 sessions + {lo['skipped_sessions']} skipped)</summary>",
                "",
                loso_table,
                "",
                "</details>",
            ]
        return "\n".join(out_lines)

    # Step summary table with GEMM measured share
    by_case = {r["case"]: r for r in val["cases"]}
    glm_dec = [by_case[k] for k in ("glm53-hot8k-b1-census", "glm53-hot8k-b1-stepfit", "glm53-hot8k-b4-stepfit", "glm53-hot8k-b8-stepfit")]
    dsv_dec = [by_case[k] for k in ("dsv41-8k-b1-bf16attn", "dsv41-8k-b4-bf16attn", "dsv41-8k-b8-bf16attn", "dsv41-hot50k-b8-fp8attn")]
    a30_all = [r for r in val["cases"] if r["device"] == "a30"]
    g8, g128 = by_case["glm53-cold8k-prefill"], by_case["glm53-cold128k-prefill"]

    def rng(xs, key):
        vs = [x[key] for x in xs]
        return f"{min(vs):.2f}–{max(vs):.2f}"

    def sh_rng(xs):
        vs = [x["gemm_measured_share"] for x in xs]
        return f"{vs[0]:.0%}" if min(vs) == max(vs) else f"{min(vs):.0%}–{max(vs):.0%}"

    a30_b1_cf = by_case["qwen3-4b-a30-decode-b1"]["cancellation_factor"]
    step_summary = "\n".join([
        "| Group | Measured ÷ estimate | Measured ÷ roofline | GEMM measured share | Not independent of the cases |",
        "|---|---|---|---:|---|",
        f"| GLM-5.3 decode, MI308X TP8 ({len(glm_dec)} rows) | {rng(glm_dec, 'measured_to_model')} | {rng(glm_dec, 'roofline_gap')} | {sh_rng(glm_dec)} | kernel counts (the B1 census trace); MoE, indexer, BMM and MLA tables (per-row sparse MLA flattens `(B, 6)` to `(6B, 1)` matching vLLM's `qseqlen=1` dispatch) |",
        f"| GLM-5.3 prefill 8K / 128K, C1 TTFT | {g8['measured_to_model']:.2f} / {g128['measured_to_model']:.2f} | {g8['roofline_gap']:.2f} / {g128['roofline_gap']:.2f} | {g8['gemm_measured_share']:.0%} | the same counts and tables; MoE up to 16K tokens from the large-M table |",
        f"| DeepSeek-V4.1-Flash decode, MI308X TP4/EP4 ({len(dsv_dec)} cases) | {rng(dsv_dec, 'measured_to_model')} | {rng(dsv_dec, 'roofline_gap')} | {sh_rng(dsv_dec)} | kernel counts (a trace of the FP8-attention path); the MoE table (measured at its shapes); read bandwidth for `hot50k` (possibly fitted on its run) |",
        f"| Qwen3-4B, A30 TP1 (4 decode, 2 prefill) | {rng(a30_all, 'measured_to_model')} | {rng(a30_all, 'roofline_gap')} | **{sh_rng(a30_all)}** | exact Qwen3-4B GEMMs (5/5 shapes) and graph-replayed `attn_vllm_fa` table added in 0.9.0; piecewise B1/B8/B16 kernel counts from same vLLM run; shared-prefix B8/B16 cases hit L2 KV cache faster than cold-KV table (B1 cancel `{a30_b1_cf:.2f}×`) |",
    ])

    prereg_a30_fmt = " / ".join(_fmt_pct_signed(pa["ratios"][k] - 1) for k in ("A-decode-b1-ctx2450", "A-decode-b4-ctx2450", "A-decode-b8-ctx2450", "A-decode-b16-ctx2450"))
    prereg_a30_pf = " / ".join(_fmt_pct_signed(pa["ratios"][k] - 1) for k in ("A-prefill-2048", "A-prefill-8192"))
    prereg_a30_4b = " / ".join(_fmt_pct_signed(pa["ratios"][k] - 1) for k in ("B-decode-b1-ctx8450", "B-decode-b2-ctx8450", "B-decode-b1-ctx15450"))
    prereg_mi_dec = " / ".join(_fmt_pct_signed(pm["ratios"][k] - 1) for k in ("decode-b1", "decode-b4", "decode-b8", "decode-b16"))
    prereg_mi_pf = " / ".join(_fmt_pct_signed(pm["ratios"][k] - 1) for k in ("prefill-2048", "prefill-8192"))
    prereg_table = "\n".join([
        "| Pre-registration | Cells | Claims (roofline / two-sided / trace) | Per-cell `measured ÷ est − 1` | Median / max `\\|error\\|` | ≤ 10% | > 20% |",
        "|---|---:|---|---|---:|---:|---:|",
        f"| [A30 (`qwen3-a30`)]({GH_TREE}/examples/prereg/qwen3-a30/results/) (Qwen3-1.7B + Qwen3-4B 8K/15K) | {pa['n']} | {pa['claims_pass']}/{pa['claims_tot']} ({pa['roof_pass']}/{pa['roof_tot']}, {pa['two_pass']}/{pa['two_tot']}, {pa['trace_pass']}/{pa['trace_tot']}) | 1.7B decode {prereg_a30_fmt}; prefill {prereg_a30_pf}; 4B decode {prereg_a30_4b} | {pa['med_abs']:.1%} / {pa['max_abs']:.1%} | {pa['le10']}/{pa['n']} | {pa['gt20']}/{pa['n']} |",
        f"| [MI308X (`qwen3-4b-mi308x`)]({GH_TREE}/examples/prereg/qwen3-4b-mi308x/results/) (Qwen3-4B, vLLM 0.34 ROCm) | {pm['n']} | {pm['claims_pass']}/{pm['claims_tot']} ({pm['roof_pass']}/{pm['roof_tot']}, {pm['two_pass']}/{pm['two_tot']}, {pm['trace_pass']}/{pm['trace_tot']}) | decode {prereg_mi_dec}; prefill {prereg_mi_pf} | {pm['med_abs']:.1%} / {pm['max_abs']:.1%} | {pm['le10']}/{pm['n']} | {pm['gt20']}/{pm['n']} |",
        f"| **Combined** | **{pc['n']}** | **{pc['claims_pass']}/{pc['claims_tot']} ({pc['roof_pass']}/{pc['roof_tot']}, {pc['two_pass']}/{pc['two_tot']}, {pc['trace_pass']}/{pc['trace_tot']})** | — | **{pc['med_abs']:.1%} / {pc['max_abs']:.1%}** | **{pc['le10']}/{pc['n']}** | **{pc['gt20']}/{pc['n']}** |",
    ])

    # Second blind test: both tiers by phase
    def b2_row(label: str, dec: dict, pf: dict, al: dict) -> str:
        return (f"| {label} | {al['le15']}/{al['n']} | {al['med']:.1%} / {al['max']:.1%} | {_fmt_pct_signed(al['signed'])} | "
                f"{dec['med']:.1%} / {dec['max']:.1%} | {pf['med']:.1%} / {pf['max']:.1%} |")

    blind2_table = "\n".join([
        "| Tier | Within 15% | Median / max `\\|error\\|` | Signed median | Decode median / max | Prefill median / max |",
        "|---|---:|---:|---:|---:|---:|",
        b2_row("**collect** (primary): the node measured first", b2["collect_dec"], b2["collect_pf"], b2["collect"]),
        b2_row("zero-shot: the bundled profile", b2["zero_dec"], b2["zero_pf"], b2["zero"]),
        f"| best of four pre-registered baselines | — | {b2['best_baseline']:.1%} / — | — | — | — |",
    ])

    # Pre-registered cells against one-line baselines
    bl_lines = [
        f"| Estimate (fitted on the {bl['insample_rows']} rows bundled at `4a8c669`) | Median `\\|error\\|` | Max | ≤ 10% | > 20% | A30 median | MI308X median | Decode median | Prefill median | Signed median |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, q in bm.items():
        name = "**servedfloor kernel-level estimate (frozen)**" if m == "servedfloor" else m.replace(" x ", " × ")
        bl_lines.append(
            f"| {name} | {q['med_abs']:.1%} | {q['max_abs']:.1%} | {q['le10']}/{q['n']} | {q['gt20']}/{q['n']} | "
            f"{q['a30']['med_abs']:.1%} | {q['mi308x']['med_abs']:.1%} | {q['decode']['med_abs']:.1%} | "
            f"{q['prefill']['med_abs']:.1%} | {_fmt_pct_signed(q['med_signed'])} |"
        )
    baseline_table = "\n".join(bl_lines)

    sf = bm["servedfloor"]
    best_all, best_a30, best_mi = bm[bb["all"]], bm[bb["a30"]], bm[bb["mi308x"]]
    mi_rows = [r for r in val["cases"] if r["device"] == "mi308x"]
    a30_rows = [r for r in val["cases"] if r["device"] == "a30"]
    at_a_glance = "\n".join([
        "| Bundled measurements | Models and engine | Bundled measured rows |",
        "|---|---|---|",
        f"| AMD Instinct MI308X, one 8-GPU node | GLM-5.3 TP8 and DeepSeek-V4.1-Flash TP4/EP4, vLLM 0.33–0.34 ROCm; Qwen3-4B TP1 and Qwen3-32B TP4 only in pre-registrations | {len(mi_rows)} step rows, {ts['cells']} closed-loop throughput cells |",
        f"| NVIDIA A30 | Qwen3-4B TP1, vLLM 0.16 CUDA; Qwen3-1.7B only in one pre-registration | {len(a30_rows)} step rows |",
        "",
        "Any other GPU, model or engine starts from `servedfloor-collect` and a model TOML, and is unvalidated until `servedfloor check` compares it with a measured step.",
        "",
        f"- **Pre-registered cells outside the bundled data** (a new model, device or context, nothing fitted to them): the {pc['n']} step cells missed by a median `{pc['med_abs']:.1%}` (A30 `{pa['med_abs']:.1%}`, MI308X `{pm['med_abs']:.1%}`; {pc['le10']}/{pc['n']} within 10%, {pm['le10']}/{pm['n']} on MI308X). Those are the estimates frozen on 2026-12-09. 0.9.0 changed the A30 and MI308X tables after seeing these results.",
        f"- **Second blind test, on a node measured first** ([Qwen3-32B TP4 on MI308X]({GH_TREE}/examples/prereg/qwen3-32b-mi308x/results/), a model never run before): with `servedfloor-collect` run on the node at the model's shapes, {b2['collect']['le15']} of {b2['collect']['n']} cells are within 15%, median `{b2['collect']['med']:.1%}`, against `{b2['best_baseline']:.1%}` for the best of four baselines registered with it. From the bundled tables alone it is {b2['zero']['le15']} of {b2['zero']['n']}, median `{b2['zero']['med']:.1%}`, with short prefills measured up to `{-b2['zero_pf']['lo']:.0%}` below the estimate. This release prices those cells as they were frozen. It is one dense model without speculative decoding.",
        f"- **Against one-line baselines** fitted on the {bl['insample_rows']} rows bundled at the time ([table](https://github.com/yuzhouo7/servedfloor/blob/main/docs/validation.md#against-one-line-baselines)): on the pooled median one wins, {BASELINE_PROSE[bb['all']]} (`{best_all['med_abs']:.1%}` against the estimate's `{sf['med_abs']:.1%}`), but 9 of the 15 cells are A30 and it misses MI308X by `{best_all['mi308x']['med_abs']:.1%}`. Per device none wins: the best on A30 misses by `{best_a30['a30']['med_abs']:.1%}` against `{sf['a30']['med_abs']:.1%}`, the best on MI308X, where every row bundled then was a large MoE model, by `{best_mi['mi308x']['med_abs']:.1%}` against `{sf['mi308x']['med_abs']:.1%}`. On both A30 prefill cells every baseline fitted on A30 rows is closer than the estimate.",
        f"- **Calibrated throughput on another node of the same stack:** {ind['inside']}/{ind['n']} cells inside ±15%, but all {ind['pos']} high (median `{_fmt_pct_signed(ind['med_err'])}`).",
        "- **Use it** to find which kernel class holds a step's next milliseconds and to check a stack against its own measurements. **Not for** capacity planning under open-loop arrivals, queueing or SLOs, or for a GPU, model or engine with no measurements here.",
    ])

    # Throughput backtest table
    def bt_row(label: str, subset: list[dict]) -> str:
        med = statistics.median(abs(c["error"]) for c in subset)
        mx = max(abs(c["error"]) for c in subset)
        bias = statistics.median(c["error"] for c in subset)
        u_lo = min(c["at_estimate_error"] for c in subset)
        u_hi = max(c["at_estimate_error"] for c in subset)
        return f"| {label} | {len(subset)} | {med:.1%} | {mx:.1%} | {_fmt_pct_signed(bias)} | {f'{u_lo:+.0%}'.replace('-', '−')} to {f'{u_hi:+.0%}'.replace('-', '−')} |"

    bt_table = "\n".join([
        "| Cells (MI308X, closed loop, 1,024 out) | n | Median \\|error\\| | Max \\|error\\| | Signed median | Uncalibrated error |",
        "|---|---:|---:|---:|---:|---|",
        bt_row("GLM-5.3 TP8 MTP5, all", glm_cells),
        bt_row("cold 8K, C1–C10", [c for c in glm_cells if c["cached"] == 0 and c["input"] == 8192]),
        bt_row("hot 8K (93% cached), C1–C8", [c for c in glm_cells if c["cached"] > 0 and c["input"] == 8192]),
        bt_row("hot 50K (93% cached), C7–C10", [c for c in glm_cells if c["input"] == 53763]),
        bt_row("hot 100K (93% cached), C7–C10", [c for c in glm_cells if c["input"] == 107527]),
        bt_row("DeepSeek-V4.1-Flash TP4/EP4, hot 50K / 100K, C8", dsv_cells),
    ])

    # Independent summary table (raw vs backtest-prior-bias-adjusted)
    def ind_row(label: str, sl: dict, note: str = "") -> str:
        return (
            f"| {label} | {sl['n']} | {_fmt_pct_signed(sl['med'])} | {_fmt_pct_signed(sl['max_signed'])} | "
            f"{_fmt_pct_signed(sl['mp_med'])} / {_fmt_pct_signed(sl['mp_min'])} | {sl['pos']}/{sl['n']} | "
            f"{sl['adj_med_abs']:.1%} / {_fmt_pct_signed(sl['adj_med'])} / {sl['adj_max_abs']:.1%}{note} |"
        )

    sl = ind["slices"]
    ind_table = "\n".join([
        f"Evaluated with the single bundled-backtest median bias `{_fmt_pct_signed(ts['median_error'])}` (fitted strictly on the bundled {ts['cells']}-cell backtest, never tuned on `node2`; note that the backtest uses the current release after post-0.7.0 linear all-reduce extrapolation above 64 MiB, whereas `node2` was originally predicted in `0.5.0`). The raw MTP (`{_fmt_pct_signed(ind['mtp_med'])}`) and no-spec (`{_fmt_pct_signed(ind['ns_med'])}`) medians are recorded in `servedfloor/constants.py` as separate priors for the *next* blind test:",
        "",
        "| Slice | n | Raw median (`P/M − 1`) | Raw max | Raw `M/P − 1` med / min | High | Backtest-bias-adj median `\\|err\\|` / bias / max |",
        "|---|---:|---:|---:|---:|---:|---:|",
        ind_row("All registered (`node2`)", sl["all"]),
        ind_row("MTP (assumed yield 3.4)", sl["mtp"]),
        ind_row("MTP (at measured yield)", sl["mtp_am"]),
        ind_row("No-spec (yield 1)", sl["nospec"]),
    ])

    # Cross-stack negative transfer table
    neg_lines = [
        "| Cell (tuned-path `node2`, MTP) | C | Yield | Measured tok/s | Stock-ratio pred tok/s | Error (`P/M − 1`) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in neg["cells"]:
        neg_lines.append(f"| `{r['label']}` | {r['c']} | {r['yield']:.2f} | {r['measured']:.1f} | {r['stock_pred']:.1f} | {_fmt_pct_signed(r['err'])} |")
    neg_lines.append("")
    neg_lines.append(f"Summary across {len(neg['cells'])} cells: range **{_fmt_pct_signed(neg['min_err'])} to {_fmt_pct_signed(neg['max_err'])}**, median **{_fmt_pct_signed(neg['med_err'])}** (all low: stock-stack ratios underpredict the faster tuned stack).")
    neg_lines.append("")
    neg_lines.append("Bundled step-level tuned case study (`examples/case-study/`):")
    neg_lines.append("")
    neg_lines.append("| Case | Kernel est ms | Measured ms | Measured ÷ est | Est ÷ meas − 1 |")
    neg_lines.append("|---|---:|---:|---:|---:|")
    for sr in neg["steps"]:
        neg_lines.append(f"| `{sr['case']}` | {sr['est']:.2f} | {sr['meas']:.2f} | {sr['ratio']:.2f}× | {_fmt_pct_signed(sr['err'])} |")
    neg_table = "\n".join(neg_lines)

    # CLI snippets
    check_out = _run_cli("check", "--device", "mi308x", "examples/validation/glm53-hot8k-b1-census.json")
    val_out = _run_cli("validate", "--device", "mi308x")
    glm_dec_out = _run_cli("decode", "--model", "glm53", "--device", "mi308x", "--tp", "8", "--rows", "6", "--batch", "1", "4", "8", "--ctx", "8192")
    dsv_dec_out = _run_cli("decode", "--model", "dsv41", "--device", "mi308x", "--tp", "4", "--ep", "4", "--rows", "6", "--batch", "1", "4", "8", "--ctx", "8192")
    glm_pf_out = _run_cli("prefill", "--model", "glm53", "--device", "mi308x", "--tp", "8", "--new", "8192", "131072")
    dsv_pf_out = _run_cli("prefill", "--model", "dsv41", "--device", "mi308x", "--tp", "4", "--ep", "4", "--new", "8192", "131072")
    tput_out = _run_cli(
        "throughput", "--model", "glm53", "--device", "mi308x", "--tp", "8", "--rows", "6", "--yield", "3.5",
        "--concurrency", "1", "4", "8", "--input", "8192", "--output", "1024",
        "--calibrate",
        "examples/validation/glm53-hot8k-b1-stepfit.json",
        "examples/validation/glm53-hot8k-b4-stepfit.json",
        "examples/validation/glm53-hot8k-b8-stepfit.json",
        "examples/validation/glm53-cold8k-prefill.json",
    )

    node1 = _load_json(ROOT / "examples" / "validation" / "glm53-tput-8k-50k-100k-c8-node1.json")
    cell = next(c for c in node1["cells"] if c["label"] == "cold8k-c8")
    ceil_out = _run_cli("ceiling", "--model", "glm53", "--device", "mi308x", "--tp", "8", "--rows", "6", "--yield", str(cell["yield"]),
                        "--concurrency", "8", "--input", "8192", "--output", "1024", "--measured-tok-s", str(cell["output_tok_s"]))

    per_model = "\n".join([
        "```bash",
        "servedfloor decode --model glm53 --device mi308x --tp 8 --rows 6 --batch 1 4 8 --ctx 8192",
        "```", "", "```text", glm_dec_out, "```", "",
        "```bash",
        "servedfloor decode --model dsv41 --device mi308x --tp 4 --ep 4 --rows 6 --batch 1 4 8 --ctx 8192",
        "```", "", "```text", dsv_dec_out, "```", "",
        "```bash",
        "servedfloor prefill --model glm53 --device mi308x --tp 8 --new 8192 131072",
        "```", "", "```text", glm_pf_out, "```", "",
        "```bash",
        "servedfloor prefill --model dsv41 --device mi308x --tp 4 --ep 4 --new 8192 131072",
        "```", "", "```text", dsv_pf_out, "```",
    ])

    return {
        "README.md": {
            "at-a-glance": at_a_glance,
            "evidence-cards": evidence_card_block(abs_links=True),
            "reading-a-check": f"```text\n{check_out}\n```",
        },
        "docs/validation.md": {
            "validation-evidence-cards": evidence_card_block(abs_links=False),
            "validation-step-summary": step_summary,
            "validation-cli-output": f"```text\n{val_out}\n```",
            "validation-prereg-table": prereg_table,
            "validation-prereg-baselines": baseline_table,
            "validation-blind2-table": blind2_table,
            "validation-per-model-outputs": per_model,
        },
        "docs/throughput.md": {
            "throughput-cli-example": f"```text\n{tput_out}\n```",
            "throughput-backtest-table": bt_table,
            "throughput-ceiling-example": f"```text\n{ceil_out}\n```",
            "throughput-loso-table": loso_table,
            "throughput-independent-table": ind_table,
        },
        "docs/negative-results.md": {
            "negative-cross-stack-table": neg_table,
        },
    }


def _replace_block(text: str, name: str, body: str, rel_path: str) -> str:
    begin = f"<!-- BEGIN GEN:{name} -->"
    end = f"<!-- END GEN:{name} -->"
    pat = re.compile(re.escape(begin) + r".*?" + re.escape(end), flags=re.S)
    if not pat.search(text):
        raise SystemExit(f"gen_docs: missing markers {begin!r} ... {end!r} in {rel_path}")
    return pat.sub(lambda _: f"{begin}\n{body}\n{end}", text, count=1)


def _baseline_claim_checks(bl: dict, errors: list[str]) -> None:
    """The README and validation.md words about the one-line baselines must stay true."""
    bm, bb = bl["methods"], bl["best_baseline"]
    sf = bm["servedfloor"]
    baselines = [m for m in bm if m != "servedfloor"]
    if not bm[bb["all"]]["med_abs"] < sf["med_abs"]:
        errors.append("baselines: 'on the pooled median one wins' no longer holds")
    for dev in ("a30", "mi308x"):
        if not all(bm[m][dev]["med_abs"] > sf[dev]["med_abs"] for m in baselines):
            errors.append(f"baselines: 'per device none wins' no longer holds on {dev}")
    if sum(c["device"] == "a30" for c in bl["cells"]) != 9:
        errors.append("baselines: '9 of the 15 cells are A30' no longer holds")
    a30_fitted = [m for m in baselines if m not in ("roofline", "roofline x k(all rows)")]
    a30_pf = [c for c in bl["cells"] if c["device"] == "a30" and c["phase"] == "prefill"]
    if not all(abs(c["errors"][m]) < abs(c["errors"]["servedfloor"]) for c in a30_pf for m in a30_fitted):
        errors.append("baselines: 'on both A30 prefill cells every baseline fitted on A30 rows is closer' no longer holds")
    a30_dec = [c for c in bl["cells"] if c["device"] == "a30" and c["phase"] == "decode"]
    mi_ratio = min(bm[m]["mi308x"]["med_abs"] for m in baselines) / sf["mi308x"]["med_abs"]
    val_md = (ROOT / "docs" / "validation.md").read_text(encoding="utf-8")
    for needle in (
        f"median miss is at least {math.floor(mi_ratio * 10) / 10:.1f}× the estimate's",
        f"a {statistics.median(abs(c['errors'][bb['a30']]) for c in a30_dec):.1%} median miss on decode "
        f"(the estimate: {statistics.median(abs(c['errors']['servedfloor']) for c in a30_dec):.1%})",
        f"misses by {bm[bb['all']]['med_abs']:.1%} against {sf['med_abs']:.1%}",
        f"misses MI308X by {bm[bb['all']]['mi308x']['med_abs']:.1%}",
    ):
        if needle not in val_md:
            errors.append(f"docs/validation.md baseline prose missing {needle!r}")


def _extra_consistency_checks(val: dict, pr: dict, ind: dict, svg_mod, errors: list[str]) -> None:
    ts = val["throughput_summary"]
    cells = [c for r in val["throughput"] for c in r["cells"]]
    ratios = [c["measured_tok_s"] / c["at_estimate_tok_s"] for c in cells]
    glm_cells = [c for r in val["throughput"] if r["case"].startswith("glm53-") for c in r["cells"]]
    same_s = [c for c in glm_cells if c["case"].startswith("glm53-tput-8k1k-")]
    other_s = [c for c in glm_cells if not c["case"].startswith("glm53-tput-8k1k-")]
    no_c9 = [c for c in glm_cells if not c.get("known_outlier")]
    fixed_y = [c for c in glm_cells if "fixed-yield" in c["case"] or "c7-c10" in c["case"]]
    real_y = [c for c in glm_cells if c not in fixed_y]

    n_step = len(val["cases"])
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if f"**{n_step} step rows**" not in readme:
        errors.append(f"README.md does not report '**{n_step} step rows**' matching validate_cases ({n_step})")
    if f"{sum(len(r) for _, r in svg_mod.GROUPS)} validation rows" not in readme:
        errors.append("README.md figure alt text does not match plotted SVG row count")
    if f"\n{core.__version__}, " not in readme:
        errors.append(f"README.md Status section does not match core.__version__ ({core.__version__!r})")
    ind_readme = (ROOT / "examples" / "independent" / "glm53-mi308x-8k1k" / "README.md").read_text(encoding="utf-8")
    want_pos = f"{ts['positive_errors']} of {ts['cells']} errors positive"
    if want_pos not in ind_readme:
        errors.append(f"examples/independent/glm53-mi308x-8k1k/README.md missing {want_pos!r}")
    prereg_readme = (ROOT / "examples" / "prereg" / "README.md").read_text(encoding="utf-8")
    for sha in ("8f36228", "9458f96", "23b2808", "5cb80f9", "4a8c669"):
        if f"`{sha}`" not in prereg_readme:
            errors.append(f"examples/prereg/README.md missing commit `{sha}`")
    a30_b1 = _load_json(ROOT / "examples" / "validation" / "qwen3-4b-a30-decode-b1.json")
    ksum = sum(sum(p["ms"].values()) for p in a30_b1["measured_classes"])
    val_md = (ROOT / "docs" / "validation.md").read_text(encoding="utf-8")
    if f"{ksum:.2f} ms" not in val_md or "12.52 ms" in val_md:
        errors.append(f"docs/validation.md A30 B1 kernel sum should read {ksum:.2f} ms (exact {ksum:.4f} ms), not 12.52 ms")
    by_case = {r["case"]: r for r in val["cases"]}
    g_b1 = by_case["glm53-hot8k-b1-census"]
    mi_steps = [r["measured_to_model"] for r in val["cases"] if r["device"] == "mi308x" and r["measured_to_model"]]
    for needle in (
        f"{min(mi_steps):.2f}–{max(mi_steps):.2f}×",
        f"{g_b1['roofline_ms']:.2f} / {g_b1['roofline_plus_comm_ms']:.2f} ms",
        f"{g_b1['roofline_gap']:.2f} / {g_b1['roofline_plus_comm_gap']:.2f}",
    ):
        if needle not in val_md:
            errors.append(f"docs/validation.md prose missing {needle!r}")

    tput_md = (ROOT / "docs" / "throughput.md").read_text(encoding="utf-8")
    le10 = sum(abs(c["error"]) <= 0.10 for c in glm_cells)
    dec_o = ts["decode_only"]
    for needle in (
        f"{min(ratios):.2f}–{max(ratios):.2f}×",
        f"The {len(other_s)} GLM-5.3 cells from the other sessions give median {statistics.median(abs(c['error']) for c in other_s):.1%} and max {max(abs(c['error']) for c in other_s):.1%}; the {len(same_s)} same-session cells {statistics.median(abs(c['error']) for c in same_s):.1%} and {max(abs(c['error']) for c in same_s):.1%}.",
        f"{le10} of the {len(glm_cells)} GLM cells are within 10%",
        f"{ts['positive_errors']} of {ts['cells']} are positive, signed median {ts['median_error']:+.1%}, mean {ts['mean_error']:+.1%}",
        f"GLM maximum is {max(abs(c['error']) for c in no_c9):.1%}",
        f"median {statistics.median(abs(c['error']) for c in real_y):.1%} and {statistics.median(abs(c['error']) for c in fixed_y):.1%}",
        f"raw interval for {ts['tpot']['inside_raw']} of {ts['tpot']['cells']} cells",
        f"`decode-calibrated` median {dec_o['median_abs_error']:.1%}, error {_fmt_pct_signed(dec_o['min_error'])} to {_fmt_pct_signed(dec_o['max_error'])}",
    ):
        if needle not in tput_md:
            errors.append(f"docs/throughput.md prose missing {needle!r}")

    rel_md = (ROOT / "docs" / "related-work.md").read_text(encoding="utf-8")
    pc = pr["combined"]
    want_rel = (f"{pc['n']} public pre-reg step cells (median {pc['med_abs']:.1%}, max {pc['max_abs']:.1%}); "
                f"{ind['n']} private-reg node-transfer cells (median {ind['med_err']:+.1%}, max {ind['max_err']:+.1%})")
    if want_rel not in rel_md:
        errors.append(f"docs/related-work.md missing {want_rel!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate or check single-source-of-truth docs and validation.svg.")
    ap.add_argument("--check", action="store_true", help="exit 1 if any generated file or invariant has drifted")
    args = ap.parse_args(argv)

    dev = core.load_device("mi308x")
    cases = sorted((ROOT / "examples" / "validation").glob("*.json"))
    val = core.validate_cases(cases, dev)
    loso = tq.loso_throughput(cases, dev)
    pr = _prereg_stats()
    ind = _indep_stats(val["throughput_summary"]["median_error"])
    neg = _cross_stack_negative(dev)
    svg_mod = _load_svg_mod()
    bl = _load_baselines_mod().compare(ROOT)

    errors: list[str] = []
    _check_constants(val, ind, errors)
    _baseline_claim_checks(bl, errors)
    b2 = _blind2_stats()
    if set(b2["verdicts"]) != {"PASS"} or b2["score"]["run_problems"] or not b2["score"]["tree_check"]:
        errors.append("the second blind test's score.json is not the all-PASS registered score the docs describe")
    _blind2_reprices(errors)
    blocks = _build_blocks(val, loso, pr, ind, neg, svg_mod, bl, b2)

    changed: list[str] = []
    for rel, mapping in blocks.items():
        path = ROOT / rel
        old = path.read_text(encoding="utf-8")
        new = old
        for name, body in mapping.items():
            new = _replace_block(new, name, body, rel)
        if new != old:
            changed.append(rel)
            if args.check:
                diff = list(difflib.unified_diff(old.splitlines(), new.splitlines(), fromfile=rel, tofile=f"{rel} (gen)", lineterm=""))
                errors.append(f"{rel} is out of date ({len(diff)} diff lines):\n" + "\n".join(diff[:30]))
            else:
                path.write_text(new, encoding="utf-8")

    svg_path = ROOT / "docs" / "img" / "validation.svg"
    old_svg = svg_path.read_text(encoding="utf-8")
    new_svg = svg_mod.render_svg(val)
    if new_svg != old_svg:
        changed.append("docs/img/validation.svg")
        if args.check:
            errors.append("docs/img/validation.svg is out of date")
        else:
            svg_path.write_text(new_svg, encoding="utf-8")

    _extra_consistency_checks(val, pr, ind, svg_mod, errors)

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if args.check:
        print("OK: docs, validation.svg, and constants.py match live outputs.")
    else:
        print(f"Updated {len(changed)} file(s): {', '.join(changed) if changed else 'none (already up to date)'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
