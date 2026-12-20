"""servedfloor arrival: align multi-rank Kineto traces to separate collective arrival skew from wire overlap.

Stdlib only.  Works for both prefill and decode traces, captured CUDA/HIP graphs and eager execution.
By aligning matching collective barriers across ranks (by graph launch correlation when graphs are present,
with timestamp-overlap matching for staggered profiler boundaries), it splits each collective call into:

- **arrival spread** (`max(start) - min(start)`): how long early ranks waited for the last rank to arrive;
- **all-rank overlap** (`min(end) - max(start)`): wire collective execution while every rank is inside the barrier;
- **end spread** (`max(end) - min(end)`): barrier-exit coherence check (flags misaligned ordinals);
- **host launch vs in-graph compute skew** (graph mode): compares `hipGraphLaunch`/`cudaGraphLaunch` CPU submission
  times, first-kernel GPU start times, and first-kernel-to-AR GPU durations across ranks.

All timings describe *instrumented* intervals; pass `--unprofiled-ms` to check whether profiling amplified wall time.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

from . import core, diagnose

SCHEMA = "servedfloor-arrival/v1"


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (idx - lo))


def _spread(values: list[float]) -> float:
    return max(values) - min(values)


def _stats_us(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "sum_ms": 0.0, "median_us": 0.0, "p90_us": 0.0, "max_us": 0.0}
    return {
        "count": len(values),
        "sum_ms": round(sum(values) / 1e3, 3),
        "median_us": round(statistics.median(values), 2),
        "p90_us": round(_percentile(values, 90.0), 2),
        "max_us": round(max(values), 2),
    }


def _load_trace_doc(path: Path) -> tuple[dict, list[dict]]:
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
    except Exception as exc:
        msg = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        raise core.ServedfloorError(f"failed to parse trace {path}: {msg}") from None
    if isinstance(data, dict) and isinstance(data.get("traceEvents"), list):
        return data, data["traceEvents"]
    if isinstance(data, list):
        return {}, data
    raise core.ServedfloorError(f"{path}: expected JSON with 'traceEvents' list")


def _extract_rank_data(path: Path, fallback_rank: int, ar_re: re.Pattern[str]) -> dict:
    doc, events = _load_trace_doc(path)
    dist = doc.get("distributedInfo") if isinstance(doc.get("distributedInfo"), dict) else {}
    raw_rank = dist.get("rank")
    rank = int(raw_rank) if core._is_int(raw_rank) and raw_rank >= 0 else fallback_rank
    world_size = int(dist["world_size"]) if core._is_int(dist.get("world_size")) and dist["world_size"] > 0 else None
    host = doc.get("host_name") if isinstance(doc.get("host_name"), str) else None
    base_ns = doc.get("baseTimeNanoseconds") if core._is_int(doc.get("baseTimeNanoseconds")) else None
    vllm_ver = doc.get("vllm_version") if isinstance(doc.get("vllm_version"), str) else None

    launches: dict[int | float | str, dict] = {}
    kernels: list[dict] = []
    for e in events:
        if not isinstance(e, dict) or e.get("ph", "X") != "X":
            continue
        cat = e.get("cat")
        name = e.get("name")
        ts = e.get("ts")
        dur = e.get("dur")
        if not (isinstance(cat, str) and isinstance(name, str) and core._is_finite(ts) and core._is_finite(dur)):
            continue
        ts_f, dur_f = float(ts), float(dur)
        if dur_f < 0 or not math.isfinite(ts_f + dur_f):
            continue
        corr = diagnose._corr_key(e.get("args"))
        if cat == "cuda_runtime" and "GraphLaunch" in name and corr is not None:
            launches[corr] = {"ts": ts_f, "dur": dur_f, "name": name, "corr": corr}
        elif cat in ("kernel", "gpu_kernel") and dur_f > 0:
            args = e.get("args") if isinstance(e.get("args"), dict) else {}
            kernels.append({
                "ts": ts_f,
                "dur": dur_f,
                "end": ts_f + dur_f,
                "name": name,
                "corr": corr,
                "stream": args.get("stream"),
            })

    kernels.sort(key=lambda k: k["ts"])
    by_corr: dict[int | float | str, list[dict]] = defaultdict(list)
    for k in kernels:
        if k["corr"] is not None and k["corr"] in launches:
            by_corr[k["corr"]].append(k)

    ar_cache: dict[str, bool] = {}

    def _is_ar(name: str) -> bool:
        hit = ar_cache.get(name)
        if hit is None:
            hit = bool(ar_re.search(name))
            ar_cache[name] = hit
        return hit

    graphs: list[dict] = []
    for corr, launch in sorted(launches.items(), key=lambda item: item[1]["ts"]):
        grp = by_corr.get(corr)
        if not grp:
            continue
        ars = [k for k in grp if _is_ar(k["name"])]
        if not ars:
            continue
        graphs.append({
            "launch_ts": launch["ts"],
            "launch_dur": launch["dur"],
            "first_kernel_ts": grp[0]["ts"],
            "last_kernel_end": max(k["end"] for k in grp),
            "kernel_count": len(grp),
            "ars": ars,
        })

    all_ars = [k for k in kernels if _is_ar(k["name"])]
    span_ms = ((max(k["end"] for k in kernels) - kernels[0]["ts"]) / 1e3) if kernels else 0.0
    # Count major eager steps: kernel bursts separated by > 5 ms idle gaps that carry >= 50% of the peak
    # per-burst collective count (ignoring tiny warmup/epilogue bursts while keeping multi-layer eager
    # prefill steps whose layers run back-to-back as 1 step).
    eager_bursts = 0
    if kernels:
        burst_ars: list[int] = []
        prev_end = kernels[0]["end"]
        cur_ars = 1 if _is_ar(kernels[0]["name"]) else 0
        for k in kernels[1:]:
            if k["ts"] - prev_end > 5000.0:
                if cur_ars > 0:
                    burst_ars.append(cur_ars)
                cur_ars = 1 if _is_ar(k["name"]) else 0
            else:
                if _is_ar(k["name"]):
                    cur_ars += 1
            if k["end"] > prev_end:
                prev_end = k["end"]
        if cur_ars > 0:
            burst_ars.append(cur_ars)
        if burst_ars:
            max_ars = max(burst_ars)
            eager_bursts = sum(1 for c in burst_ars if c >= 0.5 * max_ars)
    return {
        "rank": rank,
        "file": path.name,
        "world_size": world_size,
        "host_name": host,
        "base_time_ns": base_ns,
        "vllm_version": vllm_ver,
        "graphs": graphs,
        "all_ars": all_ars,
        "kernel_count": len(kernels),
        "eager_bursts": eager_bursts,
        "span_ms": span_ms,
    }


def _match_graphs_across_ranks(ranks: list[dict], max_end_spread_us: float) -> tuple[list[list[dict]], int]:
    """Align captured graphs across ranks.

    Uses direct 1-to-1 ordinal pairing when all ranks have the same graph count and matching collective counts;
    otherwise aligns graphs whose first collective barrier overlaps across every rank (handling staggered trace
    start/stop boundaries cleanly).
    """
    counts = [len(r["graphs"]) for r in ranks]
    if all(c == counts[0] and c > 0 for c in counts):
        same_ar_counts = all(
            len({len(r["graphs"][i]["ars"]) for r in ranks}) == 1
            for i in range(counts[0])
        )
        if same_ar_counts:
            # Verify the first graph's first collective actually overlaps across ranks so shifted
            # equal-count windows ([g1,g2,g3] vs [g2,g3,g4]) fall through to overlap matching.
            a0s = [r["graphs"][0]["ars"][0] for r in ranks]
            first_overlap = min(x["end"] for x in a0s) - max(x["ts"] for x in a0s)
            first_end_sp = _spread([x["end"] for x in a0s])
            if first_overlap >= 0 and first_end_sp <= max_end_spread_us:
                return [[r["graphs"][i] for r in ranks] for i in range(counts[0])], 0

    # Staggered or shifted boundaries: sort per-rank graphs by first collective start so monotonic sweep
    # is immune to out-of-order CPU launch timestamps, then match overlapping graphs across all ranks.
    sorted_graphs = [sorted(r["graphs"], key=lambda g: g["ars"][0]["ts"]) for r in ranks]
    anchor_idx = min(range(len(ranks)), key=lambda i: len(sorted_graphs[i]))
    cursors = [0] * len(ranks)
    aligned: list[list[dict]] = []
    unmatched = 0
    for ag in sorted_graphs[anchor_idx]:
        a0 = ag["ars"][0]
        matched: list[dict | None] = [None] * len(ranks)
        matched[anchor_idx] = ag
        ok = True
        for ri in range(len(ranks)):
            if ri == anchor_idx:
                continue
            glist = sorted_graphs[ri]
            cur = cursors[ri]
            best_j = None
            best_diff = math.inf
            while cur < len(glist):
                cand = glist[cur]
                c0 = cand["ars"][0]
                if c0["end"] < a0["ts"]:
                    cur += 1
                    continue
                if c0["ts"] > a0["end"]:
                    break
                if len(cand["ars"]) == len(ag["ars"]):
                    diff = abs(c0["end"] - a0["end"])
                    if diff <= max_end_spread_us and diff < best_diff:
                        best_diff = diff
                        best_j = cur
                cur += 1
            if best_j is None:
                ok = False
                break
            matched[ri] = glist[best_j]
        if ok:
            for ri, g in enumerate(matched):
                if ri != anchor_idx:
                    glist = sorted_graphs[ri]
                    while cursors[ri] < len(glist) and glist[cursors[ri]] is not g:
                        cursors[ri] += 1
                    cursors[ri] += 1
            aligned.append(matched)  # type: ignore[arg-type]
        else:
            unmatched += 1
    return aligned, unmatched


def _match_eager_collectives(ranks: list[dict], max_end_spread_us: float) -> tuple[list[list[dict]], int]:
    """Align eager collective kernels across ranks by overlapping execution intervals."""
    counts = [len(r["all_ars"]) for r in ranks]
    if all(c == counts[0] and c > 0 for c in counts):
        a0s = [r["all_ars"][0] for r in ranks]
        if min(x["end"] for x in a0s) - max(x["ts"] for x in a0s) >= 0 and _spread([x["end"] for x in a0s]) <= max_end_spread_us:
            return [[r["all_ars"][i] for r in ranks] for i in range(counts[0])], 0

    anchor_idx = min(range(len(ranks)), key=lambda i: len(ranks[i]["all_ars"]))
    cursors = [0] * len(ranks)
    aligned: list[list[dict]] = []
    unmatched = 0
    for a0 in ranks[anchor_idx]["all_ars"]:
        matched: list[dict | None] = [None] * len(ranks)
        matched[anchor_idx] = a0
        ok = True
        for ri, r in enumerate(ranks):
            if ri == anchor_idx:
                continue
            alist = r["all_ars"]
            cur = cursors[ri]
            best_j = None
            best_diff = math.inf
            while cur < len(alist):
                c0 = alist[cur]
                if c0["end"] < a0["ts"]:
                    cur += 1
                    continue
                if c0["ts"] > a0["end"]:
                    break
                diff = abs(c0["end"] - a0["end"])
                if diff <= max_end_spread_us and diff < best_diff:
                    best_diff = diff
                    best_j = cur
                cur += 1
            if best_j is None:
                ok = False
                break
            matched[ri] = alist[best_j]
        if ok:
            for ri, item in enumerate(matched):
                if ri != anchor_idx:
                    alist = ranks[ri]["all_ars"]
                    while cursors[ri] < len(alist) and alist[cursors[ri]] is not item:
                        cursors[ri] += 1
                    cursors[ri] += 1
            aligned.append(matched)  # type: ignore[arg-type]
        else:
            unmatched += 1
    return aligned, unmatched


def analyze_arrival(
    trace_paths: list[Path],
    *,
    ar_pattern: str | None = None,
    mode: str = "auto",
    max_end_spread_us: float = 1000.0,
    unprofiled_ms: float | None = None,
    strict: bool = False,
    top_n: int = 10,
) -> dict:
    """Align multi-rank Kineto traces and measure collective arrival skew vs all-rank wire overlap."""
    if mode not in ("auto", "graph", "eager"):
        raise core.ServedfloorError(f"--mode must be 'auto', 'graph', or 'eager' (got {mode!r})")
    if not core._is_finite(max_end_spread_us) or max_end_spread_us <= 0:
        raise core.ServedfloorError(f"--max-end-spread-us must be finite and > 0 (got {max_end_spread_us!r})")
    if unprofiled_ms is not None and (not core._is_finite(unprofiled_ms) or unprofiled_ms <= 0):
        raise core.ServedfloorError(f"--unprofiled-ms must be finite and > 0 (got {unprofiled_ms!r})")
    if not core._is_int(top_n) or top_n < 0:
        raise core.ServedfloorError(f"--top must be an integer >= 0 (got {top_n!r})")
    if ar_pattern is not None:
        try:
            ar_re = re.compile(ar_pattern, re.I)
        except re.error as exc:
            raise core.ServedfloorError(f"invalid --ar-pattern regex {ar_pattern!r}: {exc}") from None
    else:
        ar_re = diagnose._COMM_RE

    ranked_files = diagnose.discover_rank_traces(trace_paths)
    if len(ranked_files) < 2:
        raise core.ServedfloorError(f"arrival analysis requires at least 2 rank traces (found {len(ranked_files)})")

    ranks = [_extract_rank_data(path, rid, ar_re) for rid, path in ranked_files]
    ranks.sort(key=lambda r: (r["rank"], r["file"]))
    rank_ids = [r["rank"] for r in ranks]
    if len(set(rank_ids)) != len(rank_ids):
        raise core.ServedfloorError(f"duplicate rank IDs among trace files: {rank_ids}")

    warnings: list[str] = []

    def _warn_or_fail(msg: str) -> None:
        if strict:
            raise core.ServedfloorError(msg)
        warnings.append(msg)

    hosts = {r["host_name"] for r in ranks if r["host_name"]}
    if len(hosts) > 1:
        _warn_or_fail(f"traces come from multiple hosts ({sorted(hosts)}); cross-node clocks may not be synchronized")
    bases = {r["base_time_ns"] for r in ranks if r["base_time_ns"] is not None}
    if bases and any(r["base_time_ns"] is None for r in ranks):
        _warn_or_fail("baseTimeNanoseconds is present on some ranks and missing on others; timestamps may not share an epoch")
    if len(bases) > 1:
        _warn_or_fail("traces have different baseTimeNanoseconds epochs; shifting timestamps to common epoch")
        ref_base = min(bases)
        for r in ranks:
            if r["base_time_ns"] is not None and r["base_time_ns"] != ref_base:
                delta_us = (r["base_time_ns"] - ref_base) / 1e3
                shifted_ids: set[int] = set()
                for g in r["graphs"]:
                    g["launch_ts"] += delta_us
                    g["first_kernel_ts"] += delta_us
                    g["last_kernel_end"] += delta_us
                    for k in g["ars"]:
                        if id(k) not in shifted_ids:
                            k["ts"] += delta_us
                            k["end"] += delta_us
                            shifted_ids.add(id(k))
                for k in r["all_ars"]:
                    if id(k) not in shifted_ids:
                        k["ts"] += delta_us
                        k["end"] += delta_us
                        shifted_ids.add(id(k))
    vers = {r["vllm_version"] for r in ranks if r["vllm_version"]}
    if len(vers) > 1:
        _warn_or_fail(f"traces mix engine versions ({sorted(vers)})")
    worlds = {r["world_size"] for r in ranks if r["world_size"] is not None}
    if len(worlds) == 1 and next(iter(worlds)) != len(ranks):
        _warn_or_fail(f"loaded {len(ranks)} rank traces out of world_size={next(iter(worlds))}")

    has_graphs_all = all(bool(r["graphs"]) for r in ranks)
    use_mode = "graph" if (mode == "graph" or (mode == "auto" and has_graphs_all)) else "eager"
    if use_mode == "graph" and not has_graphs_all:
        raise core.ServedfloorError("--mode graph requested, but one or more ranks have no graph launches containing matching collectives")
    if use_mode == "eager" and not all(bool(r["all_ars"]) for r in ranks):
        raise core.ServedfloorError("no matching collective kernels found on every rank")

    arrival_spreads: list[float] = []
    overlap_execs: list[float] = []
    end_spreads: list[float] = []
    latest_counts: dict[int, int] = {rid: 0 for rid in rank_ids}
    tied_count = 0
    rejected_sites = 0
    site_records: list[dict] = []

    # Graph-only diagnostics
    graphs_aligned = 0
    graphs_unmatched = 0
    launch_spreads: list[float] = []
    first_kernel_spreads: list[float] = []
    pre_ar_compute_spreads: list[float] = []
    inter_ar_compute_spreads: list[float] = []
    launch_cpu_by_rank: dict[int, list[float]] = {rid: [] for rid in rank_ids}
    late_launch_1ms = 0
    first_start_us = math.inf
    last_end_us = -math.inf

    def _score_site(site: list[dict], graph_idx: int | None, site_idx: int) -> None:
        nonlocal tied_count, rejected_sites, first_start_us, last_end_us
        names = {e["name"] for e in site}
        starts = [e["ts"] for e in site]
        ends = [e["end"] for e in site]
        end_sp = _spread(ends)
        overlap = min(ends) - max(starts)
        arr_sp = _spread(starts)
        if not all(math.isfinite(x) for x in (end_sp, overlap, arr_sp)):
            raise core.ServedfloorError("collective timestamps overflow finite floating-point arithmetic")
        if len(names) != 1:
            rejected_sites += 1
            if strict:
                raise core.ServedfloorError(f"collective site #{site_idx}: mismatched kernel signatures across ranks")
            return
        if end_sp > max_end_spread_us or overlap < 0:
            rejected_sites += 1
            if strict:
                raise core.ServedfloorError(
                    f"collective site #{site_idx}: barrier coherence failed (end_spread={end_sp:.1f} us, overlap={overlap:.1f} us)"
                )
            return
        arrival_spreads.append(arr_sp)
        overlap_execs.append(overlap)
        end_spreads.append(end_sp)
        first_start_us = min(first_start_us, min(starts))
        last_end_us = max(last_end_us, max(ends))
        mx = max(starts)
        if starts.count(mx) == 1:
            late_rank = rank_ids[starts.index(mx)]
            latest_counts[late_rank] += 1
        else:
            late_rank = None
            tied_count += 1
        site_records.append({
            "graph_index": graph_idx,
            "site_index": site_idx,
            "kernel": diagnose.normalize_kernel_name(site[0]["name"]),
            "arrival_spread_us": round(arr_sp, 2),
            "overlap_exec_us": round(overlap, 2),
            "end_spread_us": round(end_sp, 2),
            "latest_rank": late_rank,
        })

    if use_mode == "graph":
        aligned_graphs, graphs_unmatched = _match_graphs_across_ranks(ranks, max_end_spread_us)
        if graphs_unmatched:
            _warn_or_fail(f"skipped {graphs_unmatched} unmatched boundary graph(s) due to staggered trace start/stop")
        graphs_aligned = len(aligned_graphs)
        site_idx = 0
        for gi, group in enumerate(aligned_graphs):
            l_ts = [g["launch_ts"] for g in group]
            f_ts = [g["first_kernel_ts"] for g in group]
            l_sp = _spread(l_ts)
            f_sp = _spread(f_ts)
            launch_spreads.append(l_sp)
            first_kernel_spreads.append(f_sp)
            if l_sp > 1000.0:
                late_launch_1ms += 1
            for rid, g in zip(rank_ids, group):
                launch_cpu_by_rank[rid].append(g["launch_dur"])
            pre_ar_compute_spreads.append(_spread([g["ars"][0]["ts"] - g["first_kernel_ts"] for g in group]))
            n_ars = len(group[0]["ars"])
            for ai in range(n_ars):
                site = [g["ars"][ai] for g in group]
                _score_site(site, gi, site_idx)
                site_idx += 1
                if ai > 0:
                    inter = [g["ars"][ai]["ts"] - g["ars"][ai - 1]["end"] for g in group]
                    if all(x >= 0 for x in inter):
                        inter_ar_compute_spreads.append(_spread(inter))
    else:
        aligned_sites, unmatched_sites = _match_eager_collectives(ranks, max_end_spread_us)
        if unmatched_sites:
            _warn_or_fail(f"skipped {unmatched_sites} unmatched boundary collective(s)")
        for si, site in enumerate(aligned_sites):
            _score_site(site, None, si)

    if not arrival_spreads:
        raise core.ServedfloorError(
            f"no coherent multi-rank collective sites aligned (rejected {rejected_sites} site(s); "
            "check --ar-pattern or --max-end-spread-us)"
        )
    if rejected_sites:
        warnings.append(f"rejected {rejected_sites} collective site(s) failing signature, overlap, or end-spread coherence")

    total_aligned = len(arrival_spreads)
    max_late = max(latest_counts.values())
    if max_late > 0:
        dom_rank: int | None = max(latest_counts, key=lambda rid: latest_counts[rid])
        dom_share = latest_counts[dom_rank] / total_aligned
        dom_note = f"rank {dom_rank} last {dom_share:.0%} of sites"
    else:
        dom_rank = None
        dom_share = 0.0
        dom_note = "all sites tied"

    arr_stats = _stats_us(arrival_spreads)
    ov_stats = _stats_us(overlap_execs)
    end_stats = _stats_us(end_spreads)
    launch_stats = _stats_us(launch_spreads) if use_mode == "graph" else None
    first_k_stats = _stats_us(first_kernel_spreads) if use_mode == "graph" else None
    pre_ar_stats = _stats_us(pre_ar_compute_spreads) if use_mode == "graph" else None
    inter_ar_stats = _stats_us(inter_ar_compute_spreads) if use_mode == "graph" and inter_ar_compute_spreads else None
    all_launch_cpu = [v for vs in launch_cpu_by_rank.values() for v in vs]
    launch_cpu_stats = _stats_us(all_launch_cpu) if all_launch_cpu else None
    launch_cpu_median_by_rank = (
        {str(rid): round(statistics.median(vs), 2) for rid, vs in launch_cpu_by_rank.items() if vs}
        if use_mode == "graph" else None
    )

    # Estimate aligned step count and full-span step count so --unprofiled-ms is compared per step.
    if use_mode == "graph" and aligned_graphs:
        max_kc = max(g[0]["kernel_count"] for g in aligned_graphs)
        steps_aligned = max(1, sum(1 for g in aligned_graphs if g[0]["kernel_count"] >= 0.7 * max_kc))
        rank_steps = []
        for r in ranks:
            rmax = max((g["kernel_count"] for g in r["graphs"]), default=1)
            rank_steps.append(max(1, sum(1 for g in r["graphs"] if g["kernel_count"] >= 0.7 * rmax)))
        steps_in_span = max(steps_aligned, int(round(statistics.median(rank_steps))))
    else:
        # Eager mode: use median per-rank kernel-burst count (> 5 ms idle gap between any GPU kernels)
        # so multi-layer eager prefill steps (with 15-60 ms of compute between collectives) count as 1 step.
        burst_counts = [max(1, int(r.get("eager_bursts", 1))) for r in ranks]
        steps_aligned = max(1, int(round(statistics.median(burst_counts))))
        steps_in_span = steps_aligned

    host_skew_absorbed = bool(
        launch_stats is not None
        and launch_stats["median_us"] >= 100.0
        and arr_stats["median_us"] < 0.1 * launch_stats["median_us"]
        and arr_stats["median_us"] < 50.0
    )
    skew_split = {
        "host_submit_skew": launch_stats,
        "device_arrival_skew": arr_stats,
        "host_skew_absorbed": host_skew_absorbed,
    }

    # Automatic 1-line attribution of what drives arrival skew.
    arr_med = arr_stats["median_us"]
    if arr_med < 10.0 and arr_stats["p90_us"] < 50.0:
        if host_skew_absorbed:
            diagnosis = "balanced rank arrival (minimal device skew; host submit skew absorbed before GPU barriers)"
        else:
            diagnosis = "balanced rank arrival (minimal skew)"
    elif use_mode == "graph" and launch_stats and pre_ar_stats:
        l_med = launch_stats["median_us"]
        p_med = pre_ar_stats["median_us"]
        i_med = inter_ar_stats["median_us"] if inter_ar_stats else 0.0
        in_graph_med = max(p_med, i_med)
        if l_med >= 0.6 * max(arr_med, 1e-6) and l_med > 2.0 * max(in_graph_med, 1.0):
            diagnosis = f"host launch skew dominates ({dom_note})"
        elif in_graph_med >= 0.6 * max(arr_med, 1e-6) and in_graph_med > 2.0 * max(l_med, 1.0):
            diagnosis = f"in-graph GPU compute imbalance dominates ({dom_note})"
        else:
            diagnosis = f"mixed host launch and in-graph compute skew ({dom_note})"
    else:
        diagnosis = f"rank arrival skew present ({dom_note})"

    aligned_span_ms = round((last_end_us - first_start_us) / 1e3, 3) if last_end_us >= first_start_us else 0.0
    profiler_amp = None
    if unprofiled_ms is not None:
        med_span = statistics.median(r["span_ms"] for r in ranks)
        profiled_step_ms = med_span / steps_in_span
        ratio = profiled_step_ms / unprofiled_ms
        if not math.isfinite(ratio):
            raise core.ServedfloorError("profiler amplification ratio overflowed finite floating-point arithmetic")
        profiler_amp = {
            "unprofiled_ms": round(unprofiled_ms, 3),
            "profiled_span_ms": round(med_span, 3),
            "steps_aligned": steps_aligned,
            "steps_in_span": steps_in_span,
            "profiled_step_ms": round(profiled_step_ms, 3),
            "aligned_collectives_span_ms": aligned_span_ms,
            "profile_over_unprofiled": round(ratio, 3),
            "amplified": ratio > 1.2,
        }
        if ratio > 1.2:
            warnings.append(
                f"instrumented trace step ({profiled_step_ms:.2f} ms/step = {med_span:.2f} ms / {steps_in_span} steps) "
                f"is {ratio:.2f}x the unprofiled reference ({unprofiled_ms:.2f} ms); arrival skew may be profiler-amplified"
            )

    site_records.sort(key=lambda x: (-x["arrival_spread_us"], x["site_index"]))
    return {
        "schema": SCHEMA,
        "scope": "instrumented_only",
        "mode": use_mode,
        "ranks": len(ranks),
        "rank_files": [{"rank": r["rank"], "file": r["file"], "graphs": len(r["graphs"]),
                        "collectives": len(r["all_ars"]), "span_ms": round(r["span_ms"], 3)} for r in ranks],
        "identity": {
            "host_name": next(iter(hosts)) if len(hosts) == 1 else sorted(hosts),
            "vllm_version": next(iter(vers)) if len(vers) == 1 else sorted(vers),
        },
        "graphs_aligned": graphs_aligned if use_mode == "graph" else None,
        "graphs_unmatched": graphs_unmatched if use_mode == "graph" else None,
        "steps_aligned": steps_aligned,
        "collectives_aligned": total_aligned,
        "collectives_rejected": rejected_sites,
        "arrival_spread": arr_stats,
        "overlap_exec": ov_stats,
        "end_spread": end_stats,
        "skew_split": skew_split,
        "latest_rank_counts": {str(k): v for k, v in latest_counts.items()},
        "tied_latest_count": tied_count,
        "dominant_late_rank": {"rank": dom_rank, "count": max_late, "share": round(dom_share, 4)},
        "graph_timing": {
            "host_launch_spread": launch_stats,
            "first_kernel_spread": first_k_stats,
            "pre_ar_compute_spread": pre_ar_stats,
            "inter_ar_compute_spread": inter_ar_stats,
            "graph_launch_cpu": launch_cpu_stats,
            "graph_launch_cpu_median_by_rank_us": launch_cpu_median_by_rank,
            "host_launch_late_1ms_count": late_launch_1ms,
        } if use_mode == "graph" else None,
        "profiler_amplification": profiler_amp,
        "diagnosis": diagnosis,
        "warnings": warnings,
        "top_skew_sites": site_records[:top_n],
    }


def print_arrival_report(report: dict, top_n: int = 10) -> None:
    """Print the multi-rank collective arrival skew report to stdout."""
    arr = report["arrival_spread"]
    ov = report["overlap_exec"]
    end = report["end_spread"]
    dom = report["dominant_late_rank"]
    hdr = f"servedfloor arrival: {report['ranks']} ranks, mode={report['mode']}, {report['collectives_aligned']} collective sites"
    if report["graphs_aligned"] is not None:
        hdr += f" across {report['graphs_aligned']} aligned graph(s)"
    if report["collectives_rejected"]:
        hdr += f" ({report['collectives_rejected']} rejected)"
    print(hdr)
    print(f"  diagnosis: {report['diagnosis']} (instrumented trace timing)")
    print(f"  arrival spread (wait):  sum {arr['sum_ms']:.2f} ms | median {arr['median_us']:.1f} us | "
          f"p90 {arr['p90_us']:.1f} us | max {arr['max_us']:.1f} us")
    print(f"  all-rank wire overlap:  sum {ov['sum_ms']:.2f} ms | median {ov['median_us']:.1f} us | "
          f"p90 {ov['p90_us']:.1f} us")
    print(f"  barrier end spread:     median {end['median_us']:.1f} us | max {end['max_us']:.1f} us")
    last_s = ", ".join(f"r{k}:{v}" for k, v in report["latest_rank_counts"].items())
    tied_s = f", tied:{report['tied_latest_count']}" if report["tied_latest_count"] else ""
    dom_s = "all tied" if dom["rank"] is None else f"dominant: rank {dom['rank']}, {dom['share']:.0%}"
    print(f"  latest rank counts:     {last_s}{tied_s} ({dom_s})")
    gt = report.get("graph_timing")
    if gt:
        ls = gt["host_launch_spread"]
        fk = gt["first_kernel_spread"]
        pa = gt["pre_ar_compute_spread"]
        ia = gt["inter_ar_compute_spread"]
        lc = gt["graph_launch_cpu"]
        print(f"  host launch spread:     median {ls['median_us']:.1f} us | p90 {ls['p90_us']:.1f} us | "
              f"max {ls['max_us']:.1f} us (>1ms: {gt['host_launch_late_1ms_count']})")
        print(f"  first-kernel spread:    median {fk['median_us']:.1f} us | p90 {fk['p90_us']:.1f} us | max {fk['max_us']:.1f} us")
        ia_s = f" | inter-AR compute spread median {ia['median_us']:.1f} us" if ia else ""
        print(f"  in-graph pre-AR spread: median {pa['median_us']:.1f} us | max {pa['max_us']:.1f} us{ia_s}")
        if lc:
            by_r = ", ".join(f"r{k}:{v:.0f}" for k, v in (gt.get("graph_launch_cpu_median_by_rank_us") or {}).items())
            print(f"  GraphLaunch CPU dur:    median {lc['median_us']:.1f} us | p90 {lc['p90_us']:.1f} us ({by_r})")
        ss = report.get("skew_split") or {}
        abs_tag = " [host submit skew absorbed on device]" if ss.get("host_skew_absorbed") else ""
        print(f"  skew split (host/dev):  host submit median {ls['median_us']:.1f} us (max {ls['max_us']:.1f} us) vs "
              f"device arrival median {arr['median_us']:.1f} us (sum {arr['sum_ms']:.2f} ms){abs_tag}")
    amp = report.get("profiler_amplification")
    if amp:
        tag = "AMPLIFIED" if amp["amplified"] else "within 1.2x"
        print(f"  profiler check:         profiled step {amp['profiled_step_ms']:.2f} ms/step "
              f"({amp['profiled_span_ms']:.2f} ms / {amp['steps_in_span']} steps) vs unprofiled "
              f"{amp['unprofiled_ms']:.2f} ms ({amp['profile_over_unprofiled']:.2f}x, {tag})")
    for w in report.get("warnings", []):
        print(f"  warning: {w}")
    sites = report.get("top_skew_sites", [])[:top_n]
    if sites:
        print(f"\nTop-{len(sites)} collective sites by arrival spread:")
        print(f"  {'site':>5} {'graph':>6} {'wait us':>9} {'wire us':>9} {'end us':>8} {'last':>5}  kernel")
        for s in sites:
            gi = "-" if s["graph_index"] is None else str(s["graph_index"])
            lr = "tied" if s["latest_rank"] is None else f"r{s['latest_rank']}"
            print(f"  {s['site_index']:>5} {gi:>6} {s['arrival_spread_us']:>9.1f} {s['overlap_exec_us']:>9.1f} "
                  f"{s['end_spread_us']:>8.1f} {lr:>5}  {s['kernel'][:52]}")


def run(a) -> int:
    report = analyze_arrival(
        a.traces,
        ar_pattern=a.ar_pattern,
        mode=a.mode,
        max_end_spread_us=a.max_end_spread_us,
        unprofiled_ms=a.unprofiled_ms,
        strict=a.strict,
        top_n=a.top,
    )
    print_arrival_report(report, top_n=a.top)
    if a.json:
        core._write_text(a.json, json.dumps(report, indent=2, allow_nan=False) + "\n", "JSON output")
    return 0
