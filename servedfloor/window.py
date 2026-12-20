"""Sample an engine's Prometheus /metrics and judge what a profiling window cost.

A profile is only usable for wall-time attribution if the profiled window ran like its unprofiled neighbours.
``judge`` compares engine steps per second inside the window with equal-length windows before and after the
profiler control calls.  The two neighbours must agree with each other, and the window must meet the slowdown
bound against each of them (a mean of the two can hide a one-sided failure).  Steps per second is the yardstick
because with speculative decoding the tokens per step drift between adjacent windows while the step rate holds.

    servedfloor window sample --url http://127.0.0.1:8000/metrics --seconds 320 --out samples.jsonl
    servedfloor window judge samples.jsonl --t0 <epoch> --t1 <epoch> [--guard-t0 <epoch> --guard-t1 <epoch>]

``--t0/--t1`` bound the profiled window; ``--guard-t0`` is when the start-profile request was sent and
``--guard-t1`` when the stop-profile request returned, so that the profiler's own start-up and flush are never
part of a neighbour window.  A window that is not usable still has valid kernel durations; its wall and step
time are not.  Whenever both neighbours have a step rate the verdict carries their unprofiled step time.

The default metric names are vLLM's.  Stdlib only, so it runs wherever the engine does.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from . import core

SCHEMA = "servedfloor-window/v1"
VLLM_METRICS = {
    "steps": "vllm:iteration_tokens_total_count",
    "gen_tokens": "vllm:generation_tokens_total",
    "prompt_tokens": "vllm:prompt_tokens_total",
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
}


def parse_metrics(text: str, metrics: dict[str, str] | None = None) -> dict:
    """Sum each metric over its label sets; None when the metric is absent."""
    out = {}
    for key, name in (metrics or VLLM_METRICS).items():
        vals = [float(m.group(1)) for m in re.finditer(rf"^{re.escape(name)}(?:{{[^}}]*}})? ([0-9.e+-]+)$", text, re.M)]
        out[key] = sum(vals) if vals else None
    return out


def sample(url: str, seconds: float, out: Path, period: float = 1.0, stop=None, metrics: dict[str, str] | None = None) -> int:
    """Append one /metrics sample per period until ``seconds`` pass or ``stop`` (threading.Event) is set; successful scrapes."""
    if urllib.parse.urlparse(url).scheme not in ("http", "https"):
        raise core.ServedfloorError(f"window sample --url must use http:// or https:// (got {url!r})")
    core._need_nonneg_finite(seconds=seconds)
    core._need_pos_finite(period=period)
    end, n = time.time() + seconds, 0
    try:
        fh = open(out, "a", encoding="utf-8")
    except OSError as exc:
        raise core.ServedfloorError(f"cannot open sample output {str(out)!r}: {exc.strerror or exc}") from None
    with fh:
        while time.time() < end and not (stop is not None and stop.is_set()):
            t = time.time()
            try:
                with urllib.request.urlopen(url, timeout=5) as resp:
                    row = {"t": t, **parse_metrics(resp.read().decode("utf-8", "replace"), metrics)}
            except (OSError, ValueError) as exc:
                row = {"t": t, "error": str(exc)}
            try:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
            except OSError as exc:
                raise core.ServedfloorError(f"cannot write sample output {str(out)!r}: {exc.strerror or exc}") from None
            n += "error" not in row
            time.sleep(max(0.0, period - (time.time() - t)))
    return n


def load_samples(path: Path) -> list[dict]:
    """Samples of a JSONL file written by ``sample``; rows of a failed scrape are dropped."""
    core._need_file(path, "samples")
    rows = [r for r in core._read_jsonl(path, "samples file") if "error" not in r]
    if any(not isinstance(r.get("t"), (int, float)) for r in rows):
        raise core.ServedfloorError(f"{path}: every sample needs a numeric 't' (epoch seconds)")
    return rows


def _rate(samples: list[dict], t0: float, t1: float, key: str) -> float | None:
    inside = [s for s in samples if t0 <= s["t"] <= t1 and s.get(key) is not None]
    if len(inside) < 2 or inside[-1]["t"] <= inside[0]["t"]:
        return None
    return (inside[-1][key] - inside[0][key]) / (inside[-1]["t"] - inside[0]["t"])


def _covered_s(samples: list[dict], t0: float, t1: float, key: str = "steps") -> float:
    inside = [s["t"] for s in samples if t0 <= s["t"] <= t1 and s.get(key) is not None]
    return inside[-1] - inside[0] if len(inside) >= 2 else 0.0


def _period(samples: list[dict]) -> float:
    ts = sorted(s["t"] for s in samples)
    gaps = sorted(b - a for a, b in zip(ts, ts[1:]) if b > a)
    return gaps[len(gaps) // 2] if gaps else 0.0


def _delta(samples: list[dict], t0: float, t1: float, key: str) -> float | None:
    inside = sorted(
        (s for s in samples if t0 <= s["t"] <= t1 and s.get(key) is not None),
        key=lambda s: s["t"],
    )
    if len(inside) < 2:
        return None
    # Sum positive counter increments so mid-window engine restarts/resets cannot mask prompt_tokens growth.
    vals = [float(s[key]) for s in inside]
    return sum(max(0.0, b - a) for a, b in zip(vals, vals[1:]))


def window(samples: list[dict], t0: float, t1: float) -> dict:
    steps, toks = _rate(samples, t0, t1, "steps"), _rate(samples, t0, t1, "gen_tokens")
    running = [s["running"] for s in samples if t0 <= s["t"] <= t1 and s.get("running") is not None]
    waiting = [s["waiting"] for s in samples if t0 <= s["t"] <= t1 and s.get("waiting") is not None]
    prompt_delta = _delta(samples, t0, t1, "prompt_tokens")
    return {"t0": t0, "t1": t1, "covered_s": _covered_s(samples, t0, t1), "steps_per_s": steps, "gen_tok_per_s": toks,
            "tok_per_step": toks / steps if steps and toks is not None else None,
            "prompt_tokens_delta": prompt_delta,
            "running_min": min(running) if running else None,
            "running_mean": sum(running) / len(running) if running else None,
            "waiting_max": max(waiting) if waiting else None}


def judge(samples: list[dict], t0: float, t1: float, window_s: float = 20.0, max_slowdown: float = 0.05,
          min_running: float = 1.0, *, guard_t0: float | None = None, guard_t1: float | None = None,
          allow_mixed: bool = False, max_waiting: float = 0.0) -> dict:
    """Verdict on the profiled window t0..t1 against the unprofiled windows before and after it."""
    before_end = t0 if guard_t0 is None else guard_t0
    after_start = t1 if guard_t1 is None else guard_t1
    if not before_end <= t0 < t1 <= after_start:
        raise core.ServedfloorError("window bounds must satisfy guard-t0 <= t0 < t1 <= guard-t1")
    if not (window_s > 0) or not (0 <= max_slowdown <= 1) or not (min_running >= 0) or not (core._is_finite(max_waiting) and max_waiting >= 0):
        raise core.ServedfloorError("--window-s must be positive, --max-slowdown between 0 and 1, --min-running >= 0, and --max-waiting >= 0")
    wins = {"before": window(samples, before_end - window_s, before_end),
            "during": window(samples, t0, t1),
            "after": window(samples, after_start, after_start + window_s)}
    before, during, after = (wins[k]["steps_per_s"] for k in ("before", "during", "after"))
    ratio, neighbour_ratio, unprofiled_step_ms = None, None, None
    side_ratios = {"before": None, "after": None}
    problems = []
    # a neighbour must be sampled over nearly its whole length: 90% of it, less one sampling period for a slow scrape
    # at an edge, and never less than half of it
    need_s = max(0.9 * window_s - _period(samples), 0.5 * window_s)
    short = [k for k in ("before", "after") if wins[k]["covered_s"] < need_s]
    if short:
        problems.append(f"NO_STEP_RATE ({' and '.join(short)} sampled over less than {need_s:.1f} of {window_s:g} s)")
    elif any(not core._is_finite(v) or v <= 0 for v in (before, after)):
        problems.append("NO_STEP_RATE")
    else:
        unprofiled_step_ms = 2000.0 / (before + after)
        neighbour_ratio = min(before, after) / max(before, after)
        if neighbour_ratio < 1.0 - max_slowdown:
            problems.append(f"NEIGHBOURS_DIFFER {1 - neighbour_ratio:.1%} > {max_slowdown:.0%}")
        if not core._is_finite(during) or during < 0:
            problems.append("NO_STEP_RATE")
        else:
            ratio = during / ((before + after) / 2)
            side_ratios = {"before": during / before, "after": during / after}
            slowest_relative = min(side_ratios.values())
            if slowest_relative < 1.0 - max_slowdown:
                problems.append(f"SLOWDOWN {1 - slowest_relative:.1%} > {max_slowdown:.0%}")
    if min_running > 0:
        if all(w["running_min"] is None for w in wins.values()):
            problems.append("LOAD_NOT_STEADY (no running-requests metric; pass --min-running 0 for an engine without one)")
        elif any(w["running_min"] is None or w["running_min"] < min_running for w in wins.values()):
            problems.append("LOAD_NOT_STEADY (a window had fewer running requests than --min-running)")
    if not allow_mixed:
        pf_bad = [f"{k}=+{w['prompt_tokens_delta']:.0f}" for k, w in wins.items()
                  if w["prompt_tokens_delta"] is not None and w["prompt_tokens_delta"] > 0]
        if pf_bad:
            problems.append(f"PREFILL_CONTAMINATION (prompt_tokens increased in {', '.join(pf_bad)}; "
                            "pass --allow-mixed for mixed prefill+decode windows)")
    wait_bad = [f"{k}={w['waiting_max']:.0f}" for k, w in wins.items()
                if w["waiting_max"] is not None and w["waiting_max"] > max_waiting]
    if wait_bad:
        problems.append(f"QUEUEING_DETECTED (waiting requests exceeded {max_waiting:g} in {', '.join(wait_bad)})")
    return {"schema": SCHEMA, "windows": wins,
            "steps_ratio_during_over_neighbours": ratio, "steps_ratio_during_over_each": side_ratios,
            "steps_ratio_slower_over_faster_neighbour": neighbour_ratio,
            "unprofiled_step_ms": unprofiled_step_ms,
            "usable": not problems, "problems": problems, "max_slowdown": max_slowdown,
            "allow_mixed": allow_mixed, "max_waiting": max_waiting}


def print_verdict(verdict: dict) -> None:
    def f(v, spec):
        return "n/a" if v is None else format(v, spec)

    print(f"  {'window':<8} {'steps/s':>9} {'tok/step':>9} {'running min':>12} {'waiting max':>12} {'prompt +tok':>12}")
    for name, w in verdict["windows"].items():
        print(f"  {name:<8} {f(w['steps_per_s'], '9.2f'):>9} {f(w['tok_per_step'], '9.2f'):>9} "
              f"{f(w['running_min'], '12.0f'):>12} {f(w.get('waiting_max'), '12.0f'):>12} "
              f"{f(w.get('prompt_tokens_delta'), '12.0f'):>12}")
    each = verdict["steps_ratio_during_over_each"]
    print(f"  steps/s during ÷ before {f(each['before'], '.3f')}, ÷ after {f(each['after'], '.3f')}; "
          f"slower ÷ faster neighbour {f(verdict['steps_ratio_slower_over_faster_neighbour'], '.3f')}")
    print(f"  unprofiled step {f(verdict['unprofiled_step_ms'], '.2f')} ms (from the neighbours; use this next to kernel durations)")
    if verdict["usable"]:
        print("  USABLE: the window's wall and step time are representative")
    else:
        print("  NOT USABLE for wall or step time (kernel durations still are): " + "; ".join(verdict["problems"]))


def run(a) -> int:
    """`servedfloor window sample|judge`: exit 1 when the judged window is not usable."""
    if a.window_cmd == "sample":
        names = {k: getattr(a, f"{k}_metric", None) or v for k, v in VLLM_METRICS.items()}
        n = sample(a.url, a.seconds, a.out, a.period, metrics=names)
        print(f"{n} successful samples appended to {a.out}")
        return 0 if n else 1
    verdict = judge(load_samples(a.samples), a.t0, a.t1, a.window_s, a.max_slowdown, a.min_running,
                    guard_t0=a.guard_t0, guard_t1=a.guard_t1,
                    allow_mixed=bool(getattr(a, "allow_mixed", False)),
                    max_waiting=float(getattr(a, "max_waiting", 0.0)))
    print_verdict(verdict)
    if a.json:
        core._write_text(a.json, json.dumps(verdict, indent=2) + "\n", "JSON output")
    return 0 if verdict["usable"] else 1
