"""`servedfloor steps`: per-step times from an engine's iteration log, side by side with the estimate.

vLLM writes one line per engine step with `--enable-logging-iteration-details`:

    Iteration(12): 1 context requests, 8192 context tokens, 24 generation requests, 144 generation tokens,
    iteration elapsed time: 412.3 ms

Steps are pure decode (no context tokens), prefill (context tokens only) or mixed (both). For the steps that carry
context tokens, the position is the context tokens of the steps before them: right for one long prompt prefilled
chunk by chunk (the case this command is for), wrong when several prompts interleave. A line fitted to step time
over position gives the slope (ms per 1K positions) the estimate is compared with.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

SCHEMA = "servedfloor-steps/v1"
ITER_RE = re.compile(
    r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, (\d+) generation requests, "
    r"(\d+) generation tokens(?:, iteration elapsed time: ([0-9.]+) ms)?(?P<dummy> \(dummy\))?")


def parse(lines) -> list[dict]:
    """Iteration lines in order, with their time; dummy (data-parallel padding) iterations and lines without a time
    are left out."""
    out = []
    for ln in lines:
        m = ITER_RE.search(ln)
        if not m or m.group("dummy") or m.group(6) is None:
            continue
        out.append({"iter": int(m.group(1)), "ctx_reqs": int(m.group(2)), "ctx_tokens": int(m.group(3)),
                    "gen_reqs": int(m.group(4)), "gen_tokens": int(m.group(5)), "ms": float(m.group(6))})
    return out


def kind(s: dict) -> str:
    if not s["ctx_tokens"]:
        return "decode"
    return "mixed" if s["gen_reqs"] else "prefill"


def fit_line(xs: list[float], ys: list[float]) -> dict | None:
    """Least squares y = intercept + slope * x, with r squared; None for fewer than 3 points or one x."""
    n = len(xs)
    if n < 3 or len(set(xs)) < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    tot = sum((y - my) ** 2 for y in ys)
    res = sum((y - a - b * x) ** 2 for x, y in zip(xs, ys))
    return {"intercept_ms": a, "slope_ms_per_kpos": b, "r2": 1.0 - res / tot if tot else 1.0}


def deciles(pos_ms: list[tuple[float, float]], span: float) -> list[float | None]:
    """Median step time in each tenth of the positions."""
    bins: list[list[float]] = [[] for _ in range(10)]
    for p, ms in pos_ms if span > 0 else []:
        bins[max(0, min(9, int(p / span * 10)))].append(ms)
    return [statistics.median(b) if b else None for b in bins]


def analyse(steps: list[dict], chunk: int | None = None) -> dict:
    """Pure-decode (bucketed by `(gen_reqs, gen_tokens)`), prefill and mixed step times.

    Detects multi-prompt logs (`ctx_reqs > 1`, decode gaps between prefill bursts, or chunks following a
    tail chunk) so `pos` is tracked per continuous prompt segment instead of summed monotonically across
    unrelated requests. Fits `pos` slope only over a single-request continuous prompt segment (>= 3 full chunks).
    """
    for s in steps:
        s["kind"] = kind(s)
    ctx_steps = [s for s in steps if s["ctx_tokens"]]
    full_at = chunk or max((s["ctx_tokens"] for s in ctx_steps), default=0)

    # Segment context-carrying steps into continuous single-request prompt prefills.
    total_ctx_tokens = 0
    seg_id = -1
    seg_pos = 0
    seg_ended = True
    seen_decode_since_ctx = False
    multi_req_seen = False
    for s in steps:
        if not s["ctx_tokens"]:
            if seg_id >= 0:
                seen_decode_since_ctx = True
            continue
        if s["ctx_reqs"] > 1:
            multi_req_seen = True
        starts_new = seg_ended or seen_decode_since_ctx or s["ctx_reqs"] > 1
        if starts_new:
            seg_id += 1
            seg_pos = 0
            seg_ended = False
            seen_decode_since_ctx = False
        s["segment"] = seg_id
        s["pos"] = seg_pos
        s["cum_pos"] = total_ctx_tokens
        seg_pos += s["ctx_tokens"]
        total_ctx_tokens += s["ctx_tokens"]
        if full_at > 0 and s["ctx_tokens"] < 0.9 * full_at:
            seg_ended = True
        if s["ctx_reqs"] > 1:
            seg_ended = True

    n_segments = seg_id + 1 if ctx_steps else 0
    multi_prompt_detected = bool(multi_req_seen or n_segments > 1)
    warnings: list[str] = []
    if multi_prompt_detected:
        reasons = []
        if multi_req_seen:
            reasons.append("ctx_reqs > 1")
        if n_segments > 1:
            reasons.append(f"{n_segments} separated prompt segments")
        warnings.append(
            f"multi-prompt log detected ({', '.join(reasons)}); position reset per segment "
            "instead of accumulating across independent prompts"
        )

    out: dict = {
        "schema": SCHEMA,
        "steps": len(steps),
        "context_tokens": total_ctx_tokens,
        "chunk": full_at,
        "prompt_segments": n_segments,
        "multi_prompt_detected": multi_prompt_detected,
        "warnings": warnings,
        "by_kind": {},
        "decode_buckets": [],
    }

    # Bucket pure decode steps by (gen_reqs, gen_tokens).
    dec_groups: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for s in steps:
        if s["kind"] == "decode":
            dec_groups[(s["gen_reqs"], s["gen_tokens"])].append(s)
    decode_buckets = []
    for (gr, gt), grp in sorted(dec_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        rows_eff = (gt / gr) if gr > 0 else 1.0
        rows_val: int | float = int(rows_eff) if float(rows_eff).is_integer() else round(rows_eff, 2)
        decode_buckets.append({
            "gen_reqs": gr,
            "gen_tokens": gt,
            "rows": rows_val,
            "n": len(grp),
            "ms_p50": round(statistics.median(x["ms"] for x in grp), 3),
            "sum_s": round(sum(x["ms"] for x in grp) / 1e3, 3),
        })
    out["decode_buckets"] = decode_buckets

    def _fit_continuous(sel: list[dict]) -> tuple[dict | None, int | None]:
        full = [s for s in sel if s["ctx_tokens"] >= 0.9 * full_at and s["ctx_reqs"] == 1]
        if not multi_prompt_detected:
            return fit_line([s["pos"] / 1e3 for s in full], [s["ms"] for s in full]), (full[0]["segment"] if full else None)
        # In multi-prompt logs, fit only over the longest single-request continuous segment with >= 3 full chunks.
        by_seg: dict[int, list[dict]] = defaultdict(list)
        for s in full:
            by_seg[s["segment"]].append(s)
        best_seg = max(by_seg.items(), key=lambda kv: len(kv[1]), default=(None, []))
        if best_seg[0] is None or len(best_seg[1]) < 3:
            return None, None
        return fit_line([s["pos"] / 1e3 for s in best_seg[1]], [s["ms"] for s in best_seg[1]]), best_seg[0]

    for k in ("decode", "prefill", "mixed"):
        sel = [s for s in steps if s["kind"] == k]
        if not sel:
            continue
        row: dict = {"n": len(sel), "ms_p50": statistics.median(s["ms"] for s in sel), "sum_s": sum(s["ms"] for s in sel) / 1e3}
        if k != "decode":
            full_all = [s for s in sel if s["ctx_tokens"] >= 0.9 * full_at]
            row["full_chunk_steps"] = len(full_all)
            if full_all:
                row["full_chunk_p50_ms"] = round(statistics.median(s["ms"] for s in full_all), 3)
            fit, fit_seg = _fit_continuous(sel)
            if fit:
                row |= fit
                if multi_prompt_detected and fit_seg is not None:
                    row["fit_segment"] = fit_seg
            elif multi_prompt_detected and len(full_all) >= 3:
                row["slope_withheld_reason"] = "multi_prompt_no_continuous_segment"
            span = max((s["pos"] + s["ctx_tokens"] for s in sel), default=0) if multi_prompt_detected else total_ctx_tokens
            row["deciles_ms"] = deciles([(s["pos"], s["ms"]) for s in sel], span)
            row["gen_reqs_p50"] = statistics.median(s["gen_reqs"] for s in sel)
        out["by_kind"][k] = row
    return out


def estimate(steps: list[dict], model, device: dict, *, tp: int, ep: int, decode_ctx: int = 8192, **kw) -> None:
    """Add `est_ms` and `roofline_ms` to context-carrying steps (prefill/mixed) AND pure-decode steps (cached per bucket)."""
    from .core import decode_step, kernel_estimate, prefill_run
    dec_cache: dict[tuple[int, int], tuple[float, float]] = {}
    for s in steps:
        if not s["ctx_tokens"]:
            gr, gt = s["gen_reqs"], s["gen_tokens"]
            if gr >= 1 and gt >= 1:
                key = (gr, gt)
                if key not in dec_cache:
                    eff_rows = max(1.0, gt / gr)
                    d_res = decode_step(model, device, tp=tp, ep=ep, batch=gr, ctx=decode_ctx, rows=eff_rows)
                    k_est = kernel_estimate(model, device, d_res, tp=tp, ep=ep, batch=gr, rows=eff_rows)
                    dec_cache[key] = (k_est["kernel_est_ms"], d_res["roofline_ms"])
                s["est_ms"], s["roofline_ms"] = dec_cache[key]
            continue
        rows = max(1, round(s["gen_tokens"] / s["gen_reqs"])) if s["gen_reqs"] else 1
        r = prefill_run(model, device, tp=tp, ep=ep, new=s["ctx_tokens"], chunk=s["ctx_tokens"], cached=s["pos"],
                        decode_batch=s["gen_reqs"], decode_rows=rows, **kw)
        s["est_ms"] = r["kernel_est_ms"]
        s["roofline_ms"] = r["roofline_ms"]


def read(path: Path) -> list[dict]:
    from .core import ServedfloorError
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        raise ServedfloorError(f"cannot read iteration log {str(path)!r}: {e.strerror or e}") from None
    return parse(text.splitlines())


def compare(steps: list[dict], res: dict, *, replay: bool = False) -> dict:
    """The same summary over `est_ms` (both decode buckets and prefill/mixed steps), by kind."""
    out: dict = {}
    dec_sel = [s for s in steps if s["kind"] == "decode" and "est_ms" in s]
    if dec_sel:
        by_bkt: dict[tuple[int, int], list[dict]] = defaultdict(list)
        for s in dec_sel:
            by_bkt[(s["gen_reqs"], s["gen_tokens"])].append(s)
        bkt_rows = []
        for b in res.get("decode_buckets", []):
            grp = by_bkt.get((b["gen_reqs"], b["gen_tokens"]))
            if not grp:
                continue
            est_ms = grp[0]["est_ms"]
            roof_ms = grp[0]["roofline_ms"]
            bkt_rows.append({
                "gen_reqs": b["gen_reqs"],
                "gen_tokens": b["gen_tokens"],
                "rows": b["rows"],
                "n": b["n"],
                "meas_p50_ms": b["ms_p50"],
                "est_ms": round(est_ms, 3),
                "roofline_ms": round(roof_ms, 3),
                "meas_over_est": round(b["ms_p50"] / est_ms, 3) if est_ms > 0 else None,
            })
        out["decode"] = {
            "sum_s": round(sum(s["est_ms"] for s in dec_sel) / 1e3, 3),
            "roofline_s": round(sum(s["roofline_ms"] for s in dec_sel) / 1e3, 3),
            "buckets": bkt_rows,
        }

    multi = bool(res.get("multi_prompt_detected"))
    for k in ("prefill", "mixed"):
        sel = [s for s in steps if s["kind"] == k and "est_ms" in s]
        if not sel:
            continue
        full_all = [s for s in sel if s["ctx_tokens"] >= 0.9 * res["chunk"]]
        span = max((s["pos"] + s["ctx_tokens"] for s in sel), default=0) if multi else res["context_tokens"]
        row: dict = {
            "sum_s": sum(s["est_ms"] for s in sel) / 1e3,
            "roofline_s": sum(s["roofline_ms"] for s in sel) / 1e3,
            "deciles_ms": deciles([(s["pos"], s["est_ms"]) for s in sel], span),
        }
        if full_all:
            row["full_chunk_p50_ms"] = round(statistics.median(s["est_ms"] for s in full_all), 3)
        fit_seg = res["by_kind"][k].get("fit_segment")
        if multi and fit_seg is not None:
            fit_pts = [s for s in full_all if s.get("segment") == fit_seg]
        elif not multi:
            fit_pts = full_all
        else:
            fit_pts = []
        fit = fit_line([s["pos"] / 1e3 for s in fit_pts], [s["est_ms"] for s in fit_pts])
        if fit:
            row |= fit
        out[k] = row

    # Detect sharp divergence between --replay estimated prefill intercept/full-chunk and measured prefill/mixed.
    if replay:
        ref_kind = "prefill" if ("prefill" in out and "prefill" in res["by_kind"]) else (
            "mixed" if ("mixed" in out and "mixed" in res["by_kind"]) else None
        )
        if ref_kind is not None:
            pm = res["by_kind"][ref_kind]
            pe = out[ref_kind]
            meas_ref = pm.get("intercept_ms") if pm.get("intercept_ms") is not None else pm.get("full_chunk_p50_ms")
            est_ref = pe.get("intercept_ms") if pe.get("intercept_ms") is not None else pe.get("full_chunk_p50_ms")
            if meas_ref and est_ref and meas_ref > 0 and abs(est_ref / meas_ref - 1.0) > 0.20:
                pct = (est_ref / meas_ref - 1.0) * 100.0
                res.setdefault("warnings", []).append(
                    f"--replay {ref_kind} estimate ({est_ref:.1f} ms) diverges from measured full-chunk {ref_kind} "
                    f"({meas_ref:.1f} ms, {pct:+.1f}%); check whether bounded replay was active for this run"
                )
    return out


def _f(x, fmt="{:.1f}") -> str:
    return "-" if x is None else fmt.format(x)


def run_cli(a) -> int:
    from .core import Model, ServedfloorError, _need_positive, _write_text, load_device
    if a.chunk is not None:
        _need_positive(chunk=a.chunk)
    decode_ctx = getattr(a, "ctx", 8192) or 8192
    _need_positive(ctx=decode_ctx)
    steps = read(a.log)
    if not steps:
        raise ServedfloorError(f"{a.log}: no timed iteration lines (vLLM --enable-logging-iteration-details)")
    res = analyse(steps, a.chunk)
    print(f"{a.log}: {res['steps']} steps, {res['context_tokens']} context tokens, full chunk {res['chunk']}")
    print(f"{'kind':<8} {'steps':>6} {'p50 ms':>8} {'sum s':>8} | {'full':>5} {'intercept ms':>12} {'ms / 1K pos':>11} "
          f"{'r2':>6}")
    for k, r in res["by_kind"].items():
        print(f"{k:<8} {r['n']:>6} {r['ms_p50']:>8.1f} {r['sum_s']:>8.2f} | {r.get('full_chunk_steps', ''):>5} "
              f"{_f(r.get('intercept_ms')):>12} {_f(r.get('slope_ms_per_kpos'), '{:.3f}'):>11} "
              f"{_f(r.get('r2'), '{:.3f}'):>6}")
    if res["decode_buckets"] and not a.model:
        print("decode buckets by (gen_reqs, gen_tokens):")
        print(f"  {'reqs':>4} {'toks':>5} {'rows':>5} {'steps':>6} {'p50 ms':>8} {'sum s':>8}")
        for b in res["decode_buckets"][:12]:
            print(f"  {b['gen_reqs']:>4} {b['gen_tokens']:>5} {b['rows']:>5g} {b['n']:>6} {b['ms_p50']:>8.1f} {b['sum_s']:>8.2f}")
    if a.model:
        if not a.device:
            raise ServedfloorError("steps --model needs --device (or $SERVEDFLOOR_DEVICE)")
        model = Model(a.model, a.scenario)
        estimate(steps, model, load_device(a.device), tp=a.tp, ep=a.ep, decode_ctx=decode_ctx,
                 q_split=a.prefill_q_split, replay=a.replay, indexer_tables=a.indexer_tables)
        res["estimate"] = compare(steps, res, replay=bool(a.replay))
        print(f"estimate, {model.spec['name']} TP{a.tp}/EP{a.ep}"
              + "".join(f", {n}" for n, on in (("queries split", a.prefill_q_split), ("replay", a.replay),
                                               ("indexer tables", a.indexer_tables)) if on)
              + f" (kernel est; roofline bound in brackets; decode ctx={decode_ctx}):")
        if "decode" in res["estimate"]:
            de = res["estimate"]["decode"]
            dm = res["by_kind"]["decode"]
            print(f"decode   sum {de['sum_s']:.2f} s ({de['roofline_s']:.2f}) against {dm['sum_s']:.2f} s "
                  f"({len(de['buckets'])} bucket(s)):")
            print(f"  {'reqs':>4} {'toks':>5} {'rows':>5} {'steps':>6} {'meas p50':>9} {'est ms':>8} {'roof ms':>8} {'meas/est':>9}")
            for b in de["buckets"][:12]:
                ratio_s = "-" if b["meas_over_est"] is None else f"{b['meas_over_est']:.2f}x"
                print(f"  {b['gen_reqs']:>4} {b['gen_tokens']:>5} {b['rows']:>5g} {b['n']:>6} "
                      f"{b['meas_p50_ms']:>9.2f} {b['est_ms']:>8.2f} {b['roofline_ms']:>8.2f} {ratio_s:>9}")
        for k in ("prefill", "mixed"):
            if k not in res["estimate"]:
                continue
            e = res["estimate"][k]
            m = res["by_kind"][k]
            print(f"{k:<8} sum {e['sum_s']:.2f} s ({e['roofline_s']:.2f}) against {m['sum_s']:.2f} s; intercept "
                  f"{_f(e.get('intercept_ms'))} against {_f(m.get('intercept_ms'))} ms; slope "
                  f"{_f(e.get('slope_ms_per_kpos'), '{:.3f}')} against {_f(m.get('slope_ms_per_kpos'), '{:.3f}')} "
                  "ms / 1K pos")
            print(f"{'':<8} median step by tenth of the positions, measured / estimate (ms): "
                  + "  ".join(f"{_f(x, '{:.0f}')}/{_f(y, '{:.0f}')}" for x, y in zip(m["deciles_ms"], e["deciles_ms"])))
    for wmsg in res.get("warnings", []):
        print(f"warning: {wmsg}")
    if a.json:
        res["log"] = str(a.log)
        _write_text(a.json, json.dumps(res, indent=2) + "\n", "JSON output")
    return 0
