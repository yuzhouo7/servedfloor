"""Turn a kernel-trace summary into the inputs `servedfloor device --extra` and `servedfloor check` read.

The micro-benchmark collector cannot see two things that only a serving trace shows; `export extra` writes them
from a `servedfloor rocprof` summary as extra records (docs/measurement-records.md):

    servedfloor export extra summary.json --what "node1, engine X, 8K decode" \\
        [--ranks 8 --collective-bytes 65536 --impl my-allreduce] --out extra.jsonl
    servedfloor device --records records.jsonl --name node1 --extra extra.jsonl --out node1.json

`kernel_min` is the smallest per-class mean kernel duration, the device-side time charged per small kernel;
`collective`, written when the message size is given, is the engine's own all-reduce time per call with rank
waits removed.

    servedfloor export case summary.json --window window.json --model m.toml --tp 8 --batch 8 --rows 1 --ctx 8192 \\
        --out case.json
    servedfloor check --device node1.json case.json

`export case` writes a validation case (docs/validation-case.md): per-class kernel milliseconds and calls per
step (medians over ranks, divided by the steps of the profiled window) next to the *unprofiled* step time from
the neighbour windows of `servedfloor window judge`.  The step time never comes from the profiled window.
"""

from __future__ import annotations

import json
import math
import statistics
import sys

from . import core
from .diagnose import KERNEL_CLASSES

# classes `check` compares: the kernel classes plus the draft passes
CASE_CLASSES = (*KERNEL_CLASSES, "draft")


def _ranks(summary: dict) -> list[dict]:
    raw = summary.get("ranks", []) if isinstance(summary, dict) else []
    ranks = [r for r in raw if isinstance(r, dict) and r.get("kernels")] if isinstance(raw, list) else []
    if not ranks:
        raise core.ServedfloorError("summary has no rank with kernel records (is it the --json of `servedfloor rocprof`?)")
    return ranks


def extra_records(summary: dict, what: str, *, min_calls: int = 20, ranks: int | None = None,
                  collective_bytes: int | None = None, impl: str = "engine", op: str = "allreduce") -> list[dict]:
    """`kernel_min` and, with a message size, `collective` extra records for `servedfloor device --extra`."""
    rows = _ranks(summary)
    per_class = {}
    for cls in summary.get("classes") or rows[0]["class_ms"]:
        if cls in ("comm", "memcpy"):
            continue
        means = [1000.0 * r["class_ms"][cls] / r["class_calls"][cls] for r in rows if r["class_calls"].get(cls, 0) >= min_calls]
        if means:
            per_class[cls] = statistics.median(means)
    if not per_class:
        raise core.ServedfloorError(f"no kernel class has {min_calls} calls on any rank")
    cls, us = min(per_class.items(), key=lambda kv: kv[1])
    out = [{"type": "kernel_min", "us": round(us, 3),
            "what": f"{what}: smallest per-class mean kernel duration (class {cls}, median over {len(rows)} ranks)"}]
    if collective_bytes:
        medians = [r["comm_median_ms"] * 1000.0 for r in rows if r.get("comm_median_ms")]
        if not medians:
            raise core.ServedfloorError("no collective calls in the summary")
        rec = {"impl": impl, "op": op, "ranks": ranks or len(rows), "bytes": collective_bytes,
               "us": round(statistics.median(medians), 3),
               "what": f"{what}: median un-waited collective call, median over {len(rows)} ranks"}
        out.append({"type": "collective"} | {k: rec[k] for k in core.COLLECTIVE_KEYS if k in rec})
    return out


# Fewer steps than this in the profiled window and one partial step moves every per-step count by more than 5%.
MIN_STEPS = 20


def _no_reference(verdict: dict) -> list[str]:
    """Verdict problems that leave no unprofiled reference (a SLOWDOWN of the window itself does not)."""
    return [p for p in verdict.get("problems") or [] if not p.startswith("SLOWDOWN")]


def validation_case(summary: dict, *, model: str, layout: dict, steps: float | None = None, verdict: dict | None = None,
                    step_ms: float | None = None, label: str = "", device: str | None = None,
                    scenario: str | None = None, stack: dict | None = None,
                    warnings: list[str] | None = None) -> dict:
    """A decode validation case for `servedfloor check`: kernel time per class per step, unprofiled step time.
    Doubts about the step count are appended to ``warnings``."""
    rows = _ranks(summary)
    if verdict is not None and not isinstance(verdict, dict):
        raise core.ServedfloorError("window verdict must be a JSON object")
    warn = warnings if warnings is not None else []
    if steps is None and verdict is not None:
        during = (verdict.get("windows") or {}).get("during") or {}
        if during.get("steps_per_s") is not None:
            window_s = during["t1"] - during["t0"]
            steps = during["steps_per_s"] * window_s
            spans = [r["span_ms"] / 1000.0 for r in rows if r.get("span_ms")]
            if spans:
                span = statistics.median(spans)
                if abs(span - window_s) > 0.2 * window_s:
                    warn.append(f"the trace spans {span:.1f} s (median over ranks) but the judged window t0..t1 is "
                                f"{window_s:.1f} s: steps = window step rate x t0..t1 only holds when t0..t1 is the "
                                "collection period; pass --steps")
    if steps is not None and (isinstance(steps, bool) or not isinstance(steps, (int, float))
                              or not math.isfinite(steps) or steps <= 0):
        raise core.ServedfloorError(f"--steps must be finite and > 0 (got {steps!r})")
    if step_ms is not None and (isinstance(step_ms, bool) or not isinstance(step_ms, (int, float))
                                or not math.isfinite(step_ms) or step_ms <= 0):
        raise core.ServedfloorError(f"--step-ms must be finite and > 0 (got {step_ms!r})")
    if not steps or steps <= 0:
        raise core.ServedfloorError("number of steps in the profiled window unknown: pass --steps or a --window verdict with a step rate")
    if steps < MIN_STEPS:
        warn.append(f"{steps:.1f} steps in the profiled window: one partial step moves every per-step count by "
                    f"{100 / steps:.0f}% (COUNT_DRIFT flags at 10%); profile longer or pass an exact --steps")
    basis = "caller-supplied step time"
    if step_ms is None:
        if verdict is None or verdict.get("unprofiled_step_ms") is None:
            raise core.ServedfloorError("unprofiled step time unknown: pass --step-ms or a --window verdict with both neighbour windows")
        bad = _no_reference(verdict)
        if bad:
            raise core.ServedfloorError("the window verdict has no unprofiled reference (" + "; ".join(bad) +
                                        "): its step time is not a measurement; re-measure, or pass --step-ms")
        step_ms = verdict["unprofiled_step_ms"]
        basis = "engine iterations/s in the unprofiled windows before and after the profiled one"
    classes = summary.get("classes") or list(rows[0]["class_ms"])
    ms = {c: round(statistics.median(r["class_ms"][c] for r in rows) / steps, 4) for c in classes}
    calls = {c: round(statistics.median(r["class_calls"][c] for r in rows) / steps, 2) for c in classes}
    ms = {c: v for c, v in ms.items() if calls[c] > 0}
    case = {"model": model}
    if scenario:
        case["scenario"] = scenario
    if device:
        case["device"] = device
    if stack:
        case["stack"] = stack
    case.update({
        "label": label or f"servedfloor export from {summary.get('trace_dir') or 'trace'}",
        "measured_basis": f"step: {basis}; classes: profiled kernel durations, collective waits removed",
        "layout": layout,
        "measured_step_ms": round(step_ms, 3),
        "class_map": {c: (c if c in CASE_CLASSES else "other") for c in ms},
        "measured_classes": [{"part": f"median over {len(rows)} ranks, {steps:.0f} steps",
                              "ms": ms, "calls": {c: calls[c] for c in ms}}],
    })
    return case


def _load(path, what: str) -> dict:
    core._need_file(path, what)
    return core._read_json(path, what)


def _collapse_regime(by_batch: dict[int, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    prev = None
    for b in sorted(by_batch):
        v = by_batch[b]
        if prev is None or v != prev:
            out[str(b)] = v
            prev = v
    return out


def derive_census(cases: list[tuple], model: core.Model | None = None) -> dict:
    """Derive piecewise batch-keyed `small_per_layer` and `kv_groups[].kernels` tables from multi-batch decode
    validation cases that carry `measured_classes` call counts."""
    if not cases:
        raise core.ServedfloorError("--trace-census needs at least one decode case JSON with measured_classes")
    per_batch_other: dict[int, list[float]] = {}
    per_batch_attn: dict[int, list[float]] = {}
    ident = None
    m = model
    for path, case in cases:
        if case.get("kind") not in (None, "decode"):
            raise core.ServedfloorError(f"{path.name}: --trace-census accepts decode cases only (got kind={case.get('kind')!r})")
        if not isinstance(case.get("model"), str) or not isinstance(case.get("layout"), dict):
            raise core.ServedfloorError(f"{path.name}: case must have string 'model' and object 'layout'")
        cm = core.Model(case["model"], case.get("scenario"))
        lay = case["layout"]
        batch = core._req_int(lay, "batch", f"{path.name} layout")
        qrows = core._req_int(lay, "rows", f"{path.name} layout")
        key = (cm.spec["name"], cm.scenario, qrows)
        if ident is None:
            ident, m = key, m or cm
        elif key != ident:
            raise core.ServedfloorError(f"{path.name}: --trace-census cannot mix models/scenarios/rows ({key} vs {ident})")
        mcls = case.get("measured_classes")
        cmap = case.get("class_map") or {}
        if not isinstance(mcls, list) or not mcls:
            raise core.ServedfloorError(f"{path.name}: --trace-census requires non-empty 'measured_classes'")
        if not isinstance(cmap, dict) or not all(isinstance(v, str) for v in cmap.values()):
            raise core.ServedfloorError(f"{path.name}: 'class_map' must map strings to strings")
        calls: dict[str, float] = {}
        for part in mcls:
            pc = part.get("calls") if isinstance(part, dict) else None
            if not isinstance(pc, dict):
                raise core.ServedfloorError(f"{path.name}: each measured_classes entry needs a 'calls' object")
            for k, cv in pc.items():
                if isinstance(cv, bool) or not isinstance(cv, (int, float)) or not math.isfinite(cv) or cv < 0:
                    raise core.ServedfloorError(f"{path.name}: calls[{k!r}] must be finite and >= 0")
                c = cmap.get(k, k)
                calls[c] = calls.get(c, 0.0) + float(cv)
        if "other" in calls:
            per_batch_other.setdefault(batch, []).append(calls["other"])
        if "attention" in calls:
            per_batch_attn.setdefault(batch, []).append(calls["attention"])
    assert m is not None and ident is not None
    n_layers = int(m.spec["layers"]["target"])
    step_raw = m.spec.get("kernels", {}).get("small_per_step", 0)
    small_step = float(step_raw) if isinstance(step_raw, (int, float)) and not isinstance(step_raw, bool) else 0.0
    small_by_b = {b: round(max(0.0, statistics.median(vs) - small_step) / n_layers, 2)
                  for b, vs in sorted(per_batch_other.items())}
    tgt_kv = [g for g in m.spec.get("kv_groups", []) if g.get("section", "target") == "target"]
    attn_by_b = None
    if len(tgt_kv) == 1 and per_batch_attn:
        kv_layers = int(tgt_kv[0]["layers"])
        attn_by_b = {b: round(statistics.median(vs) / kv_layers, 2) for b, vs in sorted(per_batch_attn.items())}
    return {
        "model": ident[0], "scenario": ident[1], "rows": ident[2], "target_layers": n_layers,
        "batches": sorted(set(per_batch_other) | set(per_batch_attn)),
        "small_per_step_subtracted": small_step,
        "small_per_layer": _collapse_regime(small_by_b) if small_by_b else None,
        "kv_group_kernels": _collapse_regime(attn_by_b) if attn_by_b else None,
        "per_batch_raw": {
            str(b): {
                "other_calls": round(statistics.median(per_batch_other[b]), 2) if b in per_batch_other else None,
                "attention_calls": round(statistics.median(per_batch_attn[b]), 2) if b in per_batch_attn else None,
            }
            for b in sorted(set(per_batch_other) | set(per_batch_attn))
        },
    }


def _fmt_toml_map(d: dict[str, float]) -> str:
    return "{" + ", ".join(f'"{k}" = {int(v) if v == int(v) else v}' for k, v in d.items()) + "}"


def print_census(census: dict) -> None:
    scen = f" ({census['scenario']})" if census["scenario"] else ""
    print(f"# derived trace census: {census['model']}{scen}, rows={census['rows']}, "
          f"batches={census['batches']}, layers={census['target_layers']}")
    if census["small_per_layer"] is not None:
        print("[kernels]")
        print(f"small_per_layer = {_fmt_toml_map(census['small_per_layer'])}  "
              f"# after subtracting small_per_step={census['small_per_step_subtracted']:g}")
    if census["kv_group_kernels"] is not None:
        print("[[kv_groups]]")
        print(f"kernels = {_fmt_toml_map(census['kv_group_kernels'])}")


def run(a) -> int:
    """`servedfloor export extra|case`: to --out, else stdout."""
    summary = _load(a.summary, "summary")
    if a.export_cmd == "extra":
        records = extra_records(summary, a.what, min_calls=a.min_calls, ranks=a.ranks,
                                collective_bytes=a.collective_bytes, impl=a.impl)
        text = "".join(json.dumps(r) + "\n" for r in records)
    else:
        verdict = _load(a.window, "window verdict") if a.window else None
        layout = {"tp": a.tp, "ep": a.ep, "batch": a.batch, "rows": a.rows, "ctx": a.ctx}
        core.Model(a.model, a.scenario)  # refuse an unknown model or scenario here, not in `check`
        stack = {k: v for k, v in (("engine", a.engine), ("version", a.engine_version), ("build", a.build)) if v}
        warnings: list[str] = []
        case = validation_case(summary, model=a.model, layout=layout, steps=a.steps, verdict=verdict,
                               step_ms=a.step_ms, label=a.label, device=a.device, scenario=a.scenario,
                               stack=stack or None, warnings=warnings)
        for w in warnings:
            print(f"warning: {w}", file=sys.stderr)
        if not stack:
            print("note: no --engine / --engine-version: `check` cannot say whether the model's kernel counts "
                  "were calibrated on this engine", file=sys.stderr)
        text = json.dumps(case, indent=1) + "\n"
    if a.out:
        core._write_text(a.out, text, "output")
    else:
        sys.stdout.write(text)
    return 0
