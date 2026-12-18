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
    """Pure-decode, prefill and mixed step times; for the steps that carry context tokens, the position of each and
    a line over the full ones (at least 90% of `chunk`, default the largest context-token count)."""
    pos = 0
    for s in steps:
        s["kind"] = kind(s)
        if s["ctx_tokens"]:
            s["pos"] = pos
            pos += s["ctx_tokens"]
    out: dict = {"schema": SCHEMA, "steps": len(steps), "context_tokens": pos, "by_kind": {}}
    ctx = [s for s in steps if s["ctx_tokens"]]
    full_at = chunk or max((s["ctx_tokens"] for s in ctx), default=0)
    out["chunk"] = full_at
    for k in ("decode", "prefill", "mixed"):
        sel = [s for s in steps if s["kind"] == k]
        if not sel:
            continue
        row = {"n": len(sel), "ms_p50": statistics.median(s["ms"] for s in sel), "sum_s": sum(s["ms"] for s in sel) / 1e3}
        if k != "decode":
            full = [s for s in sel if s["ctx_tokens"] >= 0.9 * full_at]
            row["full_chunk_steps"] = len(full)
            fit = fit_line([s["pos"] / 1e3 for s in full], [s["ms"] for s in full])
            if fit:
                row |= fit
            row["deciles_ms"] = deciles([(s["pos"], s["ms"]) for s in sel], pos)
            row["gen_reqs_p50"] = statistics.median(s["gen_reqs"] for s in sel)
        out["by_kind"][k] = row
    return out


def estimate(steps: list[dict], model, device: dict, *, tp: int, ep: int, **kw) -> None:
    """Add `est_ms` to every step that carries context tokens: prefill_run of that one step at its position, with its
    decode requests and their rows (generation tokens / requests, rounded) in the same step."""
    from .core import prefill_run
    for s in steps:
        if not s["ctx_tokens"]:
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


def compare(steps: list[dict], res: dict) -> dict:
    """The same summary over `est_ms` (the estimate of each step that carries context tokens), by kind."""
    out = {}
    for k in ("prefill", "mixed"):
        sel = [s for s in steps if s["kind"] == k and "est_ms" in s]
        if not sel:
            continue
        full = [s for s in sel if s["ctx_tokens"] >= 0.9 * res["chunk"]]
        row = {"sum_s": sum(s["est_ms"] for s in sel) / 1e3,
               "roofline_s": sum(s["roofline_ms"] for s in sel) / 1e3,
               "deciles_ms": deciles([(s["pos"], s["est_ms"]) for s in sel], res["context_tokens"])}
        fit = fit_line([s["pos"] / 1e3 for s in full], [s["est_ms"] for s in full])
        if fit:
            row |= fit
        out[k] = row
    return out


def _f(x, fmt="{:.1f}") -> str:
    return "-" if x is None else fmt.format(x)


def run_cli(a) -> int:
    from .core import Model, ServedfloorError, _need_positive, _write_text, load_device
    if a.chunk is not None:
        _need_positive(chunk=a.chunk)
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
    if a.model:
        if not a.device:
            raise ServedfloorError("steps --model needs --device (or $SERVEDFLOOR_DEVICE)")
        model = Model(a.model, a.scenario)
        estimate(steps, model, load_device(a.device), tp=a.tp, ep=a.ep, q_split=a.prefill_q_split, replay=a.replay,
                 indexer_tables=a.indexer_tables)
        res["estimate"] = compare(steps, res)
        print(f"estimate, {model.spec['name']} TP{a.tp}/EP{a.ep}"
              + "".join(f", {n}" for n, on in (("queries split", a.prefill_q_split), ("replay", a.replay),
                                               ("indexer tables", a.indexer_tables)) if on)
              + " (kernel est; roofline bound in brackets):")
        for k, e in res["estimate"].items():
            m = res["by_kind"][k]
            print(f"{k:<8} sum {e['sum_s']:.2f} s ({e['roofline_s']:.2f}) against {m['sum_s']:.2f} s; intercept "
                  f"{_f(e.get('intercept_ms'))} against {_f(m.get('intercept_ms'))} ms; slope "
                  f"{_f(e.get('slope_ms_per_kpos'), '{:.3f}')} against {_f(m.get('slope_ms_per_kpos'), '{:.3f}')} "
                  "ms / 1K pos")
            print(f"{'':<8} median step by tenth of the positions, measured / estimate (ms): "
                  + "  ".join(f"{_f(x, '{:.0f}')}/{_f(y, '{:.0f}')}" for x, y in zip(m["deciles_ms"], e["deciles_ms"])))
    if a.json:
        res["log"] = str(a.log)
        _write_text(a.json, json.dumps(res, indent=2) + "\n", "JSON output")
    return 0
