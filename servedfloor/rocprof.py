"""Summarise rocprofv3 ``--kernel-trace --output-format json`` output (one file per process) by kernel class.

Kernel *durations* are trusted; wall time inside the profiled window is not: a kernel-trace window can run a
graph-mode engine at a few percent of its normal step rate, so never derive step time from such a window
(``servedfloor window judge`` tells you what the window cost).

Ranks rarely open their windows at the same instant, and a rank that is not being traced yet spins inside a
collective waiting for the traced one.  A collective call longer than max(1 ms, 20 x this rank's median
un-waited collective call) is therefore counted as the median call, and the rest is reported as
``comm_wait_ms`` instead of communication work.

    servedfloor rocprof traces/ --expect-ranks 8 --json summary.json [--rules my-rules.toml]

Kernels are classified as `diagnose` classifies them, plus `memcpy` for runtime copies and fills.  A rule file
adds the kernels of your stack; its rules are tried first, in order, and may introduce new classes:

    [[rule]]
    class = "moe"
    pattern = 'my_fused_expert_kernel'

Patterns are Python regular expressions, searched anywhere in the name, case-insensitive.  Names from profilers
are often C++-mangled (_ZN...): write patterns on identifiers, never on "name<".
"""

from __future__ import annotations

import json
import re
import statistics
import tomllib
from collections.abc import Callable
from pathlib import Path

from . import core
from .diagnose import KERNEL_CLASSES, classify_kernel

SCHEMA = "servedfloor-rocprof/v1"
WAIT_FLOOR_MS = 1.0
WAIT_FACTOR = 20.0
FALLBACK = "other"

_MEMCPY_RE = re.compile(r"^Memcpy|^Memset|copyBuffer|fillBuffer", re.I)


def load_rules(path: Path | None = None) -> tuple[Callable[[str], str], tuple[str, ...]]:
    """(classify, classes): the rules of a TOML file first, then memcpy, then `diagnose`'s kernel classes."""
    rules: list[tuple[str, re.Pattern[str]]] = []
    if path is not None:
        core._need_file(path, "rule")
        try:
            doc = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            raise core.ServedfloorError(f"{path}: not readable TOML: {exc}") from exc
        raw_rules = doc.get("rule", [])
        if not isinstance(raw_rules, list):
            raise core.ServedfloorError(f"{path}: 'rule' must be a list of tables")
        for i, rule in enumerate(raw_rules, 1):
            if not isinstance(rule, dict) or not isinstance(rule.get("class"), str) or not isinstance(rule.get("pattern"), str):
                raise core.ServedfloorError(f"{path}: rule {i} needs string 'class' and 'pattern'")
            try:
                rules.append((rule["class"], re.compile(rule["pattern"], re.I)))
            except re.error as exc:
                raise core.ServedfloorError(f"{path}: rule {i} pattern does not compile: {exc}") from exc
    order = [c for c in KERNEL_CLASSES if c != FALLBACK] + ["memcpy"]
    order += [c for c in dict.fromkeys(cls for cls, _ in rules) if c not in order and c != FALLBACK]

    def classify(name: str) -> str:
        for cls, pattern in rules:
            if pattern.search(name):
                return cls
        return "memcpy" if _MEMCPY_RE.search(name) else classify_kernel(name)

    return classify, (*order, FALLBACK)


def _kernel_names(tool: dict) -> dict:
    names = {}
    syms = tool.get("kernel_symbols")
    if isinstance(syms, list):
        for sym in syms:
            if not isinstance(sym, dict):
                continue
            kid = sym.get("kernel_id")
            name = sym.get("formatted_kernel_name") or sym.get("truncated_kernel_name") or sym.get("kernel_name") or ""
            if kid is not None and isinstance(name, str):
                names[kid] = name
    if isinstance(tool.get("strings"), dict):  # older layouts keep kernel names in a string table
        knames = tool["strings"].get("kernel_names")
        if isinstance(knames, dict):
            for kid, name in knames.items():
                if isinstance(name, str):
                    try:
                        names.setdefault(int(kid), name)
                    except (TypeError, ValueError):
                        continue
    return names


def summarize_file(path: Path, rules: tuple[Callable[[str], str], tuple[str, ...]] | None = None) -> dict:
    """Per-process kernel time and call count by class, collective waits split off."""
    classify, classes = rules or load_rules()
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise core.ServedfloorError(f"{path}: not readable JSON: {exc}") from exc
    if not isinstance(doc, dict):
        tools: list = []
    else:
        raw_tools = doc.get("rocprofiler-sdk-tool", [])
        if not isinstance(raw_tools, list):
            raise core.ServedfloorError(f"{path}: 'rocprofiler-sdk-tool' must be a list")
        tools = raw_tools
    pid, first, last, rows = None, None, None, []
    for tool in tools:
        if not isinstance(tool, dict):
            raise core.ServedfloorError(f"{path}: entries of 'rocprofiler-sdk-tool' must be objects")
        meta = tool.get("metadata")
        if isinstance(meta, dict):
            pid = meta.get("pid", pid)
        names = _kernel_names(tool)
        buf = tool.get("buffer_records")
        if buf is not None and not isinstance(buf, dict):
            raise core.ServedfloorError(f"{path}: 'buffer_records' must be an object")
        dispatches = (buf or {}).get("kernel_dispatch", [])
        if dispatches is None:
            dispatches = []
        if not isinstance(dispatches, list):
            raise core.ServedfloorError(f"{path}: 'buffer_records.kernel_dispatch' must be a list")
        for rec in dispatches:
            if not isinstance(rec, dict):
                raise core.ServedfloorError(f"{path}: kernel_dispatch entries must be objects")
            info = rec.get("dispatch_info", rec)
            if not isinstance(info, dict):
                info = rec
            start, end = rec.get("start_timestamp"), rec.get("end_timestamp")
            if start is None or end is None:
                continue
            if (isinstance(start, bool) or isinstance(end, bool)
                    or not isinstance(start, (int, float)) or not isinstance(end, (int, float))):
                raise core.ServedfloorError(f"{path}: kernel_dispatch timestamps must be numeric")
            kid = info.get("kernel_id")
            name = names.get(kid, f"kernel_id:{kid}")
            rows.append((name, classify(name), (end - start) / 1e6))
            first = start if first is None else min(first, start)
            last = end if last is None else max(last, end)
    comm = sorted(ms for _, cls, ms in rows if cls == "comm")
    # Reference = median of the calls that did not wait (below the floor). The plain median fails when most
    # calls are waits, which is the normal case on every rank but the one whose window opened first.
    fast = [ms for ms in comm if ms <= WAIT_FLOOR_MS]
    comm_median = statistics.median(fast) if fast else (comm[0] if comm else 0.0)
    threshold = max(WAIT_FLOOR_MS, WAIT_FACTOR * comm_median)
    by_class = dict.fromkeys(classes, 0.0)
    calls = dict.fromkeys(classes, 0)
    per_name, wait_ms, wait_calls = {}, 0.0, 0
    for name, cls, ms in rows:
        if cls == "comm" and ms > threshold:
            wait_ms += ms - comm_median
            wait_calls += 1
            ms = comm_median
        by_class[cls] += ms
        calls[cls] += 1
        entry = per_name.setdefault(name, [0.0, 0, cls])
        entry[0] += ms
        entry[1] += 1
    top = sorted(per_name.items(), key=lambda kv: kv[1][0], reverse=True)[:25]
    return {"file": Path(path).name, "pid": pid, "kernels": len(rows), "class_ms": by_class, "class_calls": calls,
            "comm_wait_ms": wait_ms, "comm_wait_calls": wait_calls, "comm_median_ms": comm_median,
            "span_ms": (last - first) / 1e6 if rows else 0.0, "first_ns": first, "last_ns": last,
            "top_kernels": [{"name": n[:160], "ms": round(v[0], 3), "count": v[1], "class": v[2]} for n, v in top]}


def summarize_dir(trace_dir: Path, expect_ranks: int = 0,
                  rules: tuple[Callable[[str], str], tuple[str, ...]] | None = None) -> dict:
    """Summary over every *.json under trace_dir; `complete` when at least expect_ranks processes have kernel records."""
    if not Path(trace_dir).is_dir():
        raise core.ServedfloorError(f"no trace directory {str(trace_dir)!r}")
    rules = rules or load_rules()
    classes = rules[1]
    files = sorted(p for p in Path(trace_dir).rglob("*.json") if p.is_file())
    ranks = [summarize_file(p, rules) for p in files]
    gpu = [r for r in ranks if r["kernels"] > 0]
    return {"schema": SCHEMA, "trace_dir": Path(trace_dir).name, "files": len(files),
            "processes_with_kernels": len(gpu),
            "complete": bool(gpu) and (not expect_ranks or len(gpu) >= expect_ranks),
            "classes": list(classes),
            "class_ms_median": {c: statistics.median(r["class_ms"][c] for r in gpu) for c in classes} if gpu else {},
            "class_calls_median": {c: statistics.median(r["class_calls"][c] for r in gpu) for c in classes} if gpu else {},
            "ranks": ranks,
            "note": "kernel durations only; wall time inside a profiled window is not representative"}


def print_summary(summary: dict, expect_ranks: int = 0) -> None:
    print(f"  {summary['files']} files, {summary['processes_with_kernels']} processes with kernel records"
          + (f" (expected {expect_ranks})" if expect_ranks else ""))
    if summary["class_ms_median"]:
        print(f"  {'class':<10} {'calls':>9} {'ms':>10} {'us/call':>9}   (median over processes, whole trace)")
        for c in summary["classes"]:
            n, ms = summary["class_calls_median"][c], summary["class_ms_median"][c]
            if n:
                print(f"  {c:<10} {n:>9.0f} {ms:>10.3f} {1000.0 * ms / n:>9.2f}")
        waits = [r["comm_wait_ms"] for r in summary["ranks"] if r["kernels"]]
        print(f"  collective waits removed: {min(waits):.1f} to {max(waits):.1f} ms per process")
    if not summary["complete"]:
        print("  INCOMPLETE: fewer processes with kernel records than expected")


def run(a) -> int:
    """`servedfloor rocprof`: exit 1 when fewer processes than --expect-ranks have kernel records."""
    summary = summarize_dir(a.trace_dir, a.expect_ranks, load_rules(a.rules))
    print_summary(summary, a.expect_ranks)
    if a.json:
        core._write_text(a.json, json.dumps(summary, indent=2) + "\n", "JSON output")
    return 0 if summary["complete"] else 1
