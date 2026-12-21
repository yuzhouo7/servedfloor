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
import math
import re
import statistics
import tomllib
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from . import core
from .diagnose import KERNEL_CLASSES, classify_kernel

SCHEMA = "servedfloor-rocprof/v1"
WAIT_FLOOR_MS = 1.0  # legacy constant retained for callers; wait splitting no longer truncates at a blanket 1 ms cutoff
WAIT_FACTOR = 20.0
FALLBACK = "other"

_MEMCPY_RE = re.compile(r"^Memcpy|^Memset|copyBuffer|fillBuffer", re.I)
_PAYLOAD_NAME_RE = re.compile(r"<(\d+)ul>|_(\d+)b\b|bytes[=_](\d+)", re.I)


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


def _payload_bucket(name: str, info: dict, rec: dict) -> str:
    """Stratification bucket for collective calls using explicit payload bytes, grid size, or name payload tag."""
    for src in (info, rec):
        for key in ("bytes", "message_bytes", "payload_bytes", "size_bytes"):
            val = src.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                exp = int(math.floor(math.log2(float(val))))
                return f"b2^{exp}"
    gs = info.get("grid_size")
    if isinstance(gs, dict):
        g_prod = int(gs.get("x", 1) or 1) * int(gs.get("y", 1) or 1) * int(gs.get("z", 1) or 1)
        if g_prod > 0:
            return f"grid:{g_prod}"
    elif isinstance(gs, (int, float)) and not isinstance(gs, bool) and gs > 0:
        return f"grid:{int(gs)}"
    m = _PAYLOAD_NAME_RE.search(name)
    if m:
        tag = next(g for g in m.groups() if g is not None)
        return f"tag:{tag}"
    return "default"


def _stratum_wait_reference(
    durs_ms: list[float],
    rank_fast_ref_ms: float | None = None,
    same_kernel_fast_ref_ms: float | None = None,
) -> tuple[float, float]:
    """Return (reference_ms, wait_threshold_ms) for one collective (name, payload_bucket) stratum.

    Replaces the blanket 1 ms cutoff with a scale-free bimodal gap detector so legitimate multi-ms
    prefill/RDMA collectives (whether 1.8 ms, 12 ms, or 50 ms) are never truncated just because tiny
    20 us barriers share the same kernel name, while true staggered-window wait spikes (>= 20x jump
    above a lower mode, or an all-stalled wide-spread stratum with max >= 20x min and max >= 2x median)
    are still stripped accurately.
    """
    if not durs_ms:
        return 0.0, math.inf
    s = sorted(durs_ms)
    n = len(s)
    med = statistics.median(s)
    # 1. Bimodal staggered-window split where a real lower mode (>= max(2, 5% of calls)) sits >= 20x
    # below the upper cluster (e.g. 24 fast 14 us calls + 24 wait 25 ms calls, or 10x 15 us + 2x 25 ms).
    min_mode = max(2, math.ceil(0.05 * n))
    best_split = None
    for i in range(min_mode, n):
        # Only test genuine inter-cluster gaps, not indices inside an already-skipped upper cluster.
        if s[i] <= 2.0 * s[i - 1]:
            continue
        low_med = statistics.median(s[:i])
        if low_med <= 0:
            continue
        if s[i] >= WAIT_FACTOR * low_med:
            # If the upper cluster is the STRICT majority (i < n / 2) and forms a tight mode
            # (max < 2x min of the upper cluster), it represents legitimate larger-payload collectives
            # (e.g. 100x 1.8 ms or 100x 12 ms RDMA ARs + a few 20 us barriers), not random wait spikes.
            if i < n / 2.0 and s[-1] < 2.0 * s[i]:
                continue
            best_split = (low_med, WAIT_FACTOR * low_med)
            break
    if best_split is not None:
        return best_split
    # 2. All-stalled / wide-spread stratum: a single (kernel, payload_bucket) spanning >= 20x from min to max
    # whose upper tail is NOT a tight payload mode (max >= 2x median) reflects staggered-window peer waits.
    if n >= 2 and s[0] > 0 and s[-1] >= WAIT_FACTOR * s[0] and s[-1] >= 2.0 * med:
        if (
            rank_fast_ref_ms is not None
            and 0 < rank_fast_ref_ms < WAIT_FLOOR_MS
            and s[0] > max(WAIT_FLOOR_MS, WAIT_FACTOR * rank_fast_ref_ms)
        ):
            return rank_fast_ref_ms, max(WAIT_FLOOR_MS, WAIT_FACTOR * rank_fast_ref_ms)
        thresh = WAIT_FACTOR * s[0] if s[0] <= WAIT_FLOOR_MS else max(WAIT_FLOOR_MS, 2.0 * s[0])
        return s[0], thresh
    # 3. Single-call bucket whose same kernel already has a sub-ms fast bucket on this rank.
    if (
        n == 1
        and same_kernel_fast_ref_ms is not None
        and 0 < same_kernel_fast_ref_ms < WAIT_FLOOR_MS
        and s[0] > max(WAIT_FLOOR_MS, WAIT_FACTOR * same_kernel_fast_ref_ms)
    ):
        return same_kernel_fast_ref_ms, max(WAIT_FLOOR_MS, WAIT_FACTOR * same_kernel_fast_ref_ms)
    return med, WAIT_FACTOR * med


def _parse_dispatch_rows(path: Path, classify: Callable[[str], str]) -> tuple[int | None, float | None, float | None, list[tuple]]:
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
            cls = classify(name)
            ms = (end - start) / 1e6
            bucket = _payload_bucket(name, info, rec) if cls == "comm" else ""
            rows.append((name, cls, ms, float(start), float(end), bucket))
            first = start if first is None else min(first, start)
            last = end if last is None else max(last, end)
    return pid, first, last, rows


def _summarize_rows(path: Path, pid, first, last, rows: list[tuple], classes: tuple[str, ...],
                    concurrent_wire_indices: set[int] | None = None) -> dict:
    # Stratify collectives by (kernel_name, payload_bucket) so distinct message sizes never distort one another.
    by_stratum: dict[tuple[str, str], list[float]] = defaultdict(list)
    fast_by_kernel: dict[str, list[float]] = defaultdict(list)
    fast_all: list[float] = []
    for name, cls, ms, _st, _en, bucket in rows:
        if cls == "comm":
            by_stratum[(name, bucket)].append(ms)
            if 0 < ms < WAIT_FLOOR_MS:
                fast_by_kernel[name].append(ms)
                fast_all.append(ms)
    rank_fast_ref = statistics.median(fast_all) if fast_all else None
    stratum_ref = {
        key: _stratum_wait_reference(
            vals,
            rank_fast_ref_ms=rank_fast_ref,
            same_kernel_fast_ref_ms=statistics.median(fast_by_kernel[key[0]]) if fast_by_kernel.get(key[0]) else None,
        )
        for key, vals in by_stratum.items()
    }

    by_class = dict.fromkeys(classes, 0.0)
    calls = dict.fromkeys(classes, 0)
    per_name: dict[str, list] = {}
    wait_ms, wait_calls = 0.0, 0
    unwaited_comm_durs: list[float] = []
    protected = concurrent_wire_indices or set()

    for idx, (name, cls, ms, _st, _en, bucket) in enumerate(rows):
        if cls == "comm":
            ref_ms, thresh_ms = stratum_ref[(name, bucket)]
            if idx not in protected and ms > thresh_ms:
                wait_ms += ms - ref_ms
                wait_calls += 1
                ms = ref_ms
            unwaited_comm_durs.append(ms)
        by_class[cls] += ms
        calls[cls] += 1
        entry = per_name.setdefault(name, [0.0, 0, cls])
        entry[0] += ms
        entry[1] += 1

    comm_median = statistics.median(unwaited_comm_durs) if unwaited_comm_durs else 0.0
    top = sorted(per_name.items(), key=lambda kv: kv[1][0], reverse=True)[:25]
    return {"file": Path(path).name, "pid": pid, "kernels": len(rows), "class_ms": by_class, "class_calls": calls,
            "comm_wait_ms": wait_ms, "comm_wait_calls": wait_calls, "comm_median_ms": comm_median,
            "span_ms": (last - first) / 1e6 if rows else 0.0, "first_ns": first, "last_ns": last,
            "top_kernels": [{"name": n[:160], "ms": round(v[0], 3), "count": v[1], "class": v[2]} for n, v in top]}


def summarize_file(path: Path, rules: tuple[Callable[[str], str], tuple[str, ...]] | None = None) -> dict:
    """Per-process kernel time and call count by class, collective waits split off."""
    classify, classes = rules or load_rules()
    pid, first, last, rows = _parse_dispatch_rows(path, classify)
    return _summarize_rows(path, pid, first, last, rows, classes)


def _find_concurrent_wire_comm(
    parsed_ranks: list[tuple[Path, int | None, float | None, float | None, list[tuple]]],
    expect_ranks: int = 0,
) -> list[set[int]]:
    """Identify comm dispatches executing simultaneously across ALL present ranks (all-rank wire overlap >= 50%).

    Simultaneous all-rank collective execution represents real wire transfer (e.g. a 1.8 ms or 12 ms prefill/RDMA AR),
    not ranks spinning for an absent/late peer. Disabled when fewer than `expect_ranks` GPU processes are present
    because a missing rank could be the late peer causing all present ranks to spin simultaneously.
    """
    n_ranks = len(parsed_ranks)
    protected: list[set[int]] = [set() for _ in range(n_ranks)]
    if n_ranks < 2 or (expect_ranks > 0 and n_ranks < expect_ranks):
        return protected
    # Collect sorted comm intervals per rank keyed by kernel name.
    comm_by_rank: list[dict[str, list[tuple[float, float, int]]]] = []
    for _, _, _, _, rows in parsed_ranks:
        by_n: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
        for idx, (name, cls, _ms, st, en, _bkt) in enumerate(rows):
            if cls == "comm" and en > st:
                by_n[name].append((st, en, idx))
        for lst in by_n.values():
            lst.sort()
        comm_by_rank.append(by_n)

    for ri in range(n_ranks):
        for name, ivs in comm_by_rank[ri].items():
            # Every other GPU rank MUST participate in `name` to prove simultaneous all-rank execution.
            peers = [comm_by_rank[rj].get(name, []) for rj in range(n_ranks) if rj != ri]
            if any(not plst for plst in peers):
                continue
            cursors = [0] * len(peers)
            for st, en, idx in ivs:
                dur = en - st
                all_st = [st]
                all_en = [en]
                all_dur = [dur]
                all_ok = True
                for pi, plst in enumerate(peers):
                    cur = cursors[pi]
                    while cur < len(plst) and plst[cur][1] <= st:
                        cur += 1
                    cursors[pi] = cur
                    best_ov = 0.0
                    best_iv = None
                    k = cur
                    while k < len(plst) and plst[k][0] < en:
                        ov = min(en, plst[k][1]) - max(st, plst[k][0])
                        if ov > best_ov:
                            best_ov = ov
                            best_iv = plst[k]
                        k += 1
                    if best_iv is None or best_ov < 0.5 * dur:
                        all_ok = False
                        break
                    all_st.append(best_iv[0])
                    all_en.append(best_iv[1])
                    all_dur.append(best_iv[1] - best_iv[0])
                if all_ok:
                    sim_ov = min(all_en) - max(all_st)
                    max_dur = max(all_dur)
                    end_sp = max(all_en) - min(all_en)
                    if sim_ov >= 0.5 * max_dur and end_sp <= max(1_000_000.0, 0.25 * max_dur):
                        protected[ri].add(idx)
    return protected


def summarize_dir(trace_dir: Path, expect_ranks: int = 0,
                  rules: tuple[Callable[[str], str], tuple[str, ...]] | None = None) -> dict:
    """Summary over every *.json under trace_dir; `complete` when at least expect_ranks processes have kernel records."""
    if not Path(trace_dir).is_dir():
        raise core.ServedfloorError(f"no trace directory {str(trace_dir)!r}")
    rules = rules or load_rules()
    classify, classes = rules
    files = sorted(p for p in Path(trace_dir).rglob("*.json") if p.is_file())
    parsed = [(p, *_parse_dispatch_rows(p, classify)) for p in files]
    gpu_idxs = [i for i, item in enumerate(parsed) if item[4]]
    protected_all: list[set[int]] = [set() for _ in parsed]
    if len(gpu_idxs) >= 2:
        gpu_prot = _find_concurrent_wire_comm([parsed[i] for i in gpu_idxs], expect_ranks=expect_ranks)
        for gi, prot in zip(gpu_idxs, gpu_prot):
            protected_all[gi] = prot
    ranks = [
        _summarize_rows(p, pid, first, last, rows, classes, protected_all[i])
        for i, (p, pid, first, last, rows) in enumerate(parsed)
    ]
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
