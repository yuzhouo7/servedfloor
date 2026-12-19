"""servedfloor diagnose: rank the kernels of a multi-rank Kineto trace by time above the roofline and measured kernel floor.

Stdlib only.  Reads PyTorch/ROCm Kineto traces (`*rank*.pt.trace.json[.gz]` or `rank*/step.pt.trace.json[.gz]`) and
optional `rocprofv3` PMC summaries.  Keeps pure-decode steps (prefill chunks are dropped), removes profiler and host
skew (`min_rank` wire collectives, `min_rank` host gaps, fused-comm kernel arrival skew), and prints the kernel families
ranked by ms above the hardware roofline and the measured kernel floor.
"""

from __future__ import annotations

import bisect
import csv
import functools
import gzip
import json
import math
import re
import statistics
import tomllib
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from . import core

RANK_RE = re.compile(r"(?:^|[/_.-])rank(\d+)(?:$|[/_.-])", re.I)
TP_RE = re.compile(r"(?:^|[/_.-])tp(\d+)(?:$|[/_.-])", re.I)

# Above this share of host gaps + in-graph bubbles in the de-skewed step, the total is the profiler, not the kernels.
WAITING_DOMINATED = 0.5

# Kernel classes, in the order the rules are tried (first match wins; no match is "other").
KERNEL_CLASSES = ("comm", "moe", "attention", "gemm", "other")

_COMM_RE = re.compile(
    r"allreduce|all_reduce|allgather|all_gather|reducescatter|reduce_scatter|alltoall|all_to_all|"
    r"rccl|nccl|lamport|cross_device_reduce|quick_allreduce|custom_ar|fly_ar|p2p|sendrecv",
    re.I,
)
_MOE_RE = re.compile(
    r"fmoe|moe_gemm|moe_ck|fused_moe|moe_align|moe_sort|MoeSortingMultiPhaseKernel|topk_reg|topkGating|"
    r"grouped_gemm|ep_dispatch|ep_combine",
    re.I,
)
_ATTN_RE = re.compile(
    r"mla_|kn_mla|flash_attn|flash_fwd|flashinfer|paged_attention|pa_fwd|mqa_logits|topKPerRow|top_?k_?per_?row|"
    r"topk\w*(?:decode|prefill)|sparse_attn|fused_attn|indexer|sdpa|fmha|attention|attn_decode|kpool",
    re.I,
)
# cuBLASLt's split-K reduce is a small kernel after the GEMM (the qwen3-4b spec counts it with the small kernels).
_SMALL_RE = re.compile(r"splitKreduce", re.I)
_GEMM_RE = re.compile(
    r"Cijk_|kernel_gemm|gemm_xdl|gemm_a8w8|cublas|hipblas|rocblas|cutlass|ck::.*gemm|bmm|"
    r"(?:ampere|turing|volta|hopper|sm\d+)_\w*gemm|"
    r"batched_gemm|scaled_mm|triton_mm|triton_fp8_bmm|fused_bf16_bmm|fused_wu[kv]_|"
    # vLLM's ROCm skinny GEMMs for small M (wvSplitK*, and LLGemm1 behind ops.LLMM1)
    r"wvSplitK|LLGemm1|fp8gemm_|splitk_gemm",
    re.I,
)


@functools.lru_cache(maxsize=4096)
def classify_kernel(name: str) -> str:
    """Classify a GPU kernel name into one of servedfloor's classes: comm, moe, attention, gemm, other."""
    if _COMM_RE.search(name):
        return "comm"
    if _MOE_RE.search(name):
        return "moe"
    if _ATTN_RE.search(name):
        return "attention"
    if _SMALL_RE.search(name):
        return "other"
    if _GEMM_RE.search(name):
        return "gemm"
    return "other"


def load_diagnose_rules(path: Path | None = None) -> Callable[[str], str]:
    """Load optional `[[rule]]` TOML kernel classification overrides (same syntax as `servedfloor rocprof --rules`)."""
    if path is None:
        return classify_kernel
    core._need_file(path, "rule")
    try:
        doc = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise core.ServedfloorError(f"{path}: not readable TOML: {exc}") from exc
    raw_rules = doc.get("rule", [])
    if not isinstance(raw_rules, list):
        raise core.ServedfloorError(f"{path}: 'rule' must be a list of tables")
    rules: list[tuple[str, re.Pattern[str]]] = []
    valid = set(KERNEL_CLASSES)
    for i, rule in enumerate(raw_rules, 1):
        if not isinstance(rule, dict) or not isinstance(rule.get("class"), str) or not isinstance(rule.get("pattern"), str):
            raise core.ServedfloorError(f"{path}: rule {i} needs string 'class' and 'pattern'")
        if rule["class"] not in valid:
            raise core.ServedfloorError(f"{path}: rule {i} class {rule['class']!r} must be one of {', '.join(KERNEL_CLASSES)}")
        try:
            rules.append((rule["class"], re.compile(rule["pattern"], re.I)))
        except re.error as exc:
            raise core.ServedfloorError(f"{path}: rule {i} pattern does not compile: {exc}") from exc

    @functools.lru_cache(maxsize=4096)
    def classify(name: str) -> str:
        for cls, pattern in rules:
            if pattern.search(name):
                return cls
        return classify_kernel(name)

    return classify


def _demangle_itanium_prefix(sym: str) -> str | None:
    """Extract namespace::identifier tokens from an Itanium C++ mangled `_ZN<len><id>...` or `_Z<len><id>` symbol."""
    if sym.startswith("_ZN"):
        pos = 3
    elif sym.startswith("_Z") and len(sym) > 2 and sym[2].isdigit():
        pos = 2
    else:
        return None
    parts: list[str] = []
    n = len(sym)
    while pos < n and len(parts) < 3:
        m = re.match(r"(\d+)", sym[pos:])
        if not m:
            break
        digits = m.group(1)
        pos += len(digits)
        nz = digits.lstrip("0") or "0"
        if len(nz) > len(str(n - pos)):
            break
        ln = int(nz)
        if pos + ln > n:
            break
        parts.append(sym[pos:pos + ln])
        pos += ln
    return "::".join(parts) if parts else None


@functools.lru_cache(maxsize=4096)
def normalize_kernel_name(name: str) -> str:
    """Compact, deterministic kernel-family label preserving tile / implementation identity."""
    s = name.strip()
    if s.endswith(".kd"):
        s = s[:-3]
    dem = _demangle_itanium_prefix(s)
    if dem:
        return dem if len(dem) <= 72 else dem[:69] + "..."
    m_tile = re.search(r"(Cijk_[A-Za-z0-9_]+?MT[0-9x]+_MI[0-9x]+)", s)
    if m_tile:
        return m_tile.group(1)
    if len(s) > 72:
        s = re.sub(r"\([^)]*\)$", "", s).strip()
        if len(s) > 72:
            s = s[:69] + "..."
    return s


def _hint_for_kernel(norm: str, cls: str, us_per_call: float, tau: float) -> str:
    low = norm.lower()
    if cls == "comm":
        if "lamport" in low or "twoshot" in low:
            return "all-reduce (fuse with the following norm / one-shot AR at small sizes / check rank skew)"
        return "all-reduce (check fusion / algorithm / TP size)"
    if cls == "moe":
        if "sort" in low:
            return "MoE sorting (check calls per layer / faster sort kernel)"
        if "topk" in low or "gating" in low:
            return "routing overhead (fuse router GEMM + sigmoid + group-topk)"
        return "grouped MoE GEMM (tile config for this CU count / split-K at small M / EP balance)"
    if cls == "attention":
        if "topkperrow" in low or "top_k_per_row" in low:
            return "indexer top-k (faster top-k kernel / shard the indexer)"
        if "mla_a8w8" in low and "qseqlen1" in low:
            return "MLA FP8 one query row (head padding waste / verify rows in one call / split-KV)"
        if "mla" in low or "mono" in low:
            return "MLA/sparse attention (split-KV / FP8 KV cache / fuse head padding)"
        return "attention kernel (split-KV / KV quantization)"
    if cls == "gemm":
        if "bpreshuffle" in low:
            return "pre-shuffled GEMM (check tile and split-K for this shape)"
        if "splitk_gemm" in low:
            return "split-K GEMM (check split count and reduction cost)"
        if "cijk" in low:
            return "BF16 GEMM/BMM (fuse with neighbouring RoPE/quant/pad / split-K at small M)"
        if "xdl_cshuffle" in low or "kernel_gemm" in low:
            return "FP8 GEMM, default kernel (try tuned or pre-shuffled block-scale kernels)"
        return "FP8 GEMM (tune for this shape / pre-shuffled weights)"
    if "_topp_sb" in low or "topp" in low:
        return "sampling (single-pass top-k/top-p kernel)"
    if "dynamic_per_group_scaled_quant" in low:
        return "FP8 group quant (fuse into the producing kernel / remove duplicate quant)"
    if "rmsnorm" in low or "quant" in low:
        return "norm/quant traffic (fused norm + quant / fuse with all-reduce)"
    if "elementwise" in low or "fill" in low or "copy" in low:
        return "elementwise/pad/copy (fuse into a neighbour / remove extra copies)"
    if tau > 0 and us_per_call < 2.5 * tau:
        return "launch-latency bound (fuse small ops / fewer graph replays per step)"
    return "misc GPU kernel"


def _extract_rank_id(path: Path, fallback: int) -> int:
    for text in (path.name, path.parent.name, str(path)):
        m = RANK_RE.search(text)
        if m:
            return int(m.group(1))
    for text in (path.name, path.parent.name):
        m = TP_RE.search(text)
        if m:
            return int(m.group(1))
    return fallback


def discover_rank_traces(paths: list[Path]) -> list[tuple[int, Path]]:
    """Discover multi-rank Kineto trace files from directories or explicit file paths."""
    found: list[Path] = []
    for raw in paths:
        p = Path(raw)
        try:
            if p.is_file():
                found.append(p)
            elif p.is_dir():
                next(p.iterdir(), None)  # surface unreadable-directory OSError instead of empty glob
                direct = sorted(p.glob("*.pt.trace.json.gz")) + sorted(p.glob("*.pt.trace.json"))
                if direct:
                    found.extend(direct)
                else:
                    nested = sorted(p.glob("rank*/*.pt.trace.json.gz")) + sorted(p.glob("rank*/*.pt.trace.json"))
                    if not nested:
                        nested = sorted(p.rglob("*.pt.trace.json.gz")) + sorted(p.rglob("*.pt.trace.json"))
                    found.extend(nested)
            else:
                raise core.ServedfloorError(f"no trace file or directory {str(p)!r}")
        except OSError as e:
            raise core.ServedfloorError(f"cannot read trace path {str(p)!r}: {e.strerror or e}") from None
    if not found:
        raise core.ServedfloorError(f"no *.pt.trace.json[.gz] trace files found in {[str(x) for x in paths]}")
    dedup = sorted(set(found))
    ranked = [(_extract_rank_id(p, i), p) for i, p in enumerate(dedup)]
    ranked.sort(key=lambda x: (x[0], str(x[1])))
    return ranked


def _load_trace_events(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
    except Exception as e:
        msg = str(e).splitlines()[0] if str(e) else type(e).__name__
        raise core.ServedfloorError(f"failed to parse trace {path}: {msg}") from None
    if isinstance(data, dict) and isinstance(data.get("traceEvents"), list):
        return data["traceEvents"]
    if isinstance(data, list):
        return data
    raise core.ServedfloorError(f"{path}: expected JSON with 'traceEvents' list")


def _union_duration_us(intervals: list[tuple[float, float]]) -> float:
    """Total busy GPU time covered by possibly overlapping (start, end) intervals."""
    if not intervals:
        return 0.0
    ivs = sorted(intervals)
    cur_s, cur_e = ivs[0]
    total = 0.0
    for s, e in ivs[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return total + (cur_e - cur_s)


def _corr_key(args) -> int | float | str | None:
    if not isinstance(args, dict):
        return None
    corr = args.get("correlation")
    if isinstance(corr, bool) or corr is None:
        return None
    if isinstance(corr, str) or isinstance(corr, int):
        return corr
    if isinstance(corr, float) and math.isfinite(corr):
        return corr
    return None


def extract_decode_steps(events: list[dict], *, prefill_min_ms: float = 5.0,
                         prefill_min_kernels: int = 100, max_steps: int | None = None,
                         classify: Callable[[str], str] = classify_kernel) -> dict:
    """Isolate pure-decode steps from one rank's Kineto events, dropping prefill chunks.

    Returns dict with `steps` (each containing target/draft/eager kernel buckets, host gaps, in-graph bubble,
    per-kernel-family sums/counts), `prefill_chunks_dropped`, `contaminated_steps_dropped`, and `mode`.
    """
    if not isinstance(events, list):
        raise core.ServedfloorError(f"trace events must be a list, got {type(events).__name__}")
    rt_name: dict[int | float | str, str] = {}
    kernels: list[dict] = []
    for e in events:
        if not isinstance(e, dict):
            continue
        cat = e.get("cat")
        if not isinstance(cat, str):
            continue
        if cat == "cuda_runtime":
            rname = e.get("name")
            corr = _corr_key(e.get("args"))
            if corr is not None and isinstance(rname, str):
                rt_name[corr] = rname
        elif cat in ("kernel", "gpu_kernel"):
            ph = e.get("ph", "X")
            if not isinstance(ph, str) or ph != "X":
                continue
            name = e.get("name")
            dur = e.get("dur")
            ts = e.get("ts")
            if not (isinstance(name, str) and core._is_finite(dur) and core._is_finite(ts)):
                continue
            ts_f, dur_f = float(ts), float(dur)
            if dur_f <= 0 or not math.isfinite(ts_f + dur_f):
                continue
            kernels.append({"ts": ts_f, "dur": dur_f, "name": name, "corr": _corr_key(e.get("args"))})

    if not kernels:
        return {"mode": "empty", "steps": [], "prefill_chunks_dropped": 0, "contaminated_steps_dropped": 0}

    kernels.sort(key=lambda k: k["ts"])
    graph_groups: dict[int | float | str, list[dict]] = defaultdict(list)
    eager_kernels: list[dict] = []
    for k in kernels:
        corr = k["corr"]
        rname = rt_name.get(corr, "") if corr is not None else ""
        if "GraphLaunch" in rname:
            graph_groups[corr].append(k)
        else:
            eager_kernels.append(k)

    # Identify eager bursts separated by > 5 ms gaps; large eager bursts are prefill chunks.
    eager_bursts: list[dict] = []
    cur: list[dict] = []
    for k in eager_kernels:
        if cur and (k["ts"] - (cur[-1]["ts"] + cur[-1]["dur"])) > 5000.0:
            eager_bursts.append({
                "t0": cur[0]["ts"], "t1": max(x["ts"] + x["dur"] for x in cur),
                "sum_us": sum(x["dur"] for x in cur), "kernels": cur,
            })
            cur = []
        cur.append(k)
    if cur:
        eager_bursts.append({
            "t0": cur[0]["ts"], "t1": max(x["ts"] + x["dur"] for x in cur),
            "sum_us": sum(x["dur"] for x in cur), "kernels": cur,
        })

    prefill_bursts: list[dict] = []
    glue_eager: list[dict] = []
    for b in eager_bursts:
        dur_ms = b["sum_us"] / 1e3
        is_prefill = (
            (dur_ms >= prefill_min_ms and len(b["kernels"]) >= prefill_min_kernels)
            or (dur_ms >= 50.0 and bool(graph_groups))
        )
        if is_prefill:
            prefill_bursts.append(b)
        else:
            glue_eager.extend(b["kernels"])

    def _summarize_step(target_ks: list[dict], draft_gs: list[list[dict]], glue_ks: list[dict],
                        graph_launches: list[tuple[float, float, list[dict]]]) -> dict:
        all_ks = list(target_ks)
        for dg in draft_gs:
            all_ks.extend(dg)
        all_ks.extend(glue_ks)
        all_ks.sort(key=lambda x: x["ts"])
        t0 = all_ks[0]["ts"]
        t1 = max(x["ts"] + x["dur"] for x in all_ks)
        span_us = t1 - t0
        busy_us = _union_duration_us([(x["ts"], x["ts"] + x["dur"]) for x in all_ks])

        # Separate in-graph bubble (idle time inside captured graph replays) from inter-launch host gap.
        in_graph_bubble_us = 0.0
        for g0, g1, gks in graph_launches:
            g_busy = _union_duration_us([(x["ts"], x["ts"] + x["dur"]) for x in gks])
            in_graph_bubble_us += max(0.0, (g1 - g0) - g_busy)
        total_idle_us = max(0.0, span_us - busy_us)
        host_gap_us = max(0.0, total_idle_us - in_graph_bubble_us)
        kernel_sum_us = sum(x["dur"] for x in all_ks)
        if not all(math.isfinite(x) for x in (span_us, busy_us, in_graph_bubble_us, host_gap_us, kernel_sum_us)):
            raise core.ServedfloorError("trace timestamps or durations overflow finite floating-point arithmetic")

        by_family: dict[str, dict] = {}
        by_class: dict[str, dict] = defaultdict(lambda: {"us": 0.0, "calls": 0})
        draft_us = sum(x["dur"] for dg in draft_gs for x in dg)
        draft_calls = sum(len(dg) for dg in draft_gs)
        # Attribute draft kernels both in per-family (tagged) and class summary.
        draft_set = {id(x) for dg in draft_gs for x in dg}
        for k in all_ks:
            norm = normalize_kernel_name(k["name"])
            cls = classify(k["name"])
            is_draft = id(k) in draft_set
            rec = by_family.get(norm)
            if rec is None:
                rec = {"class": cls, "us": 0.0, "calls": 0, "draft_us": 0.0, "draft_calls": 0}
                by_family[norm] = rec
            rec["us"] += k["dur"]
            rec["calls"] += 1
            if is_draft:
                rec["draft_us"] += k["dur"]
                rec["draft_calls"] += 1
            c_key = "draft" if is_draft else cls
            by_class[c_key]["us"] += k["dur"]
            by_class[c_key]["calls"] += 1

        return {
            "t0": t0, "t1": t1,
            "span_ms": span_us / 1e3,
            "busy_ms": busy_us / 1e3,
            "kernel_sum_ms": kernel_sum_us / 1e3,
            "target_graph_ms": sum(x["dur"] for x in target_ks) / 1e3,
            "draft_graph_ms": draft_us / 1e3,
            "draft_calls": draft_calls,
            "draft_graphs": len(draft_gs),
            "eager_glue_ms": sum(x["dur"] for x in glue_ks) / 1e3,
            "in_graph_bubble_ms": in_graph_bubble_us / 1e3,
            "host_gap_ms": host_gap_us / 1e3,
            "total_kernels": len(all_ks),
            "families": by_family,
            "classes": dict(by_class),
        }

    steps: list[dict] = []
    contaminated = 0
    if graph_groups:
        g_list = []
        for ks in graph_groups.values():
            ks.sort(key=lambda x: x["ts"])
            g_list.append((ks[0]["ts"], max(x["ts"] + x["dur"] for x in ks), len(ks), ks))
        g_list.sort(key=lambda x: x[0])
        max_n = max(x[2] for x in g_list)
        target_thresh = max(1, int(0.7 * max_n))
        target_idxs = [i for i, x in enumerate(g_list) if x[2] >= target_thresh]

        glue_eager.sort(key=lambda k: k["ts"])
        glue_ts = [k["ts"] for k in glue_eager]

        prev_hi = float("-inf")  # glue up to here went to the previous step: each glue kernel counts once
        for ti, idx in enumerate(target_idxs):
            tgt = g_list[idx]
            next_idx = target_idxs[ti + 1] if ti + 1 < len(target_idxs) else len(g_list)
            next_t0 = g_list[next_idx][0] if next_idx < len(g_list) else float("inf")
            sub_graphs = g_list[idx + 1:next_idx]
            win_t0 = tgt[0]
            win_t1 = sub_graphs[-1][1] if sub_graphs else tgt[1]

            # Drop any step whose window overlaps a dropped prefill chunk.
            if any(pb["t0"] < win_t1 and pb["t1"] > win_t0 for pb in prefill_bursts):
                contaminated += 1
                prev_hi = min(next_t0 - 1.0, win_t1 + 2000.0)
                continue
            # Also ignore draft graphs that sit *after* a prefill chunk before the next target graph.
            clean_subs = []
            for sg in sub_graphs:
                if any(pb["t0"] < sg[0] and pb["t1"] > tgt[1] for pb in prefill_bursts):
                    break
                clean_subs.append(sg)
            step_end = clean_subs[-1][1] if clean_subs else tgt[1]
            # Attach glue eager kernels strictly inside [tgt.t0 - 2ms, min(next_t0, step_end + 2ms)].
            lo_ts = win_t0 - 2000.0
            hi_ts = min(next_t0 - 1.0, step_end + 2000.0)
            i0 = (bisect.bisect_right(glue_ts, prev_hi) if prev_hi >= lo_ts  # taken by the previous step
                  else bisect.bisect_left(glue_ts, lo_ts))
            prev_hi = hi_ts
            i1 = bisect.bisect_right(glue_ts, hi_ts)
            step_glue = [
                k for k in glue_eager[i0:i1]
                if not any(pb["t0"] <= k["ts"] <= pb["t1"] for pb in prefill_bursts)
            ]
            launches = [(tgt[0], tgt[1], tgt[3])] + [(sg[0], sg[1], sg[3]) for sg in clean_subs]
            steps.append(_summarize_step(tgt[3], [sg[3] for sg in clean_subs], step_glue, launches))
        mode = "graph"
    else:
        # Pure eager fallback: treat non-prefill bursts as decode steps, dropping >3x median outliers.
        if eager_bursts:
            med = statistics.median(b["sum_us"] for b in eager_bursts)
            for b in eager_bursts:
                if b["sum_us"] > 3.0 * med and b["sum_us"] > 20000.0:
                    prefill_bursts.append(b)
                    continue
                steps.append(_summarize_step(b["kernels"], [], [], []))
        mode = "eager"

    if max_steps is not None and len(steps) > max_steps:
        steps = steps[:max_steps]
    return {
        "mode": mode,
        "steps": steps,
        "prefill_chunks_dropped": len(prefill_bursts),
        "contaminated_steps_dropped": contaminated,
    }


def load_pmc_summary(path: Path) -> dict[str, dict]:
    """Load optional rocprofv3 PMC summary (JSON, JSONL, or CSV) keyed by normalized kernel name."""
    core._need_file(path, "PMC summary")
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError as e:
        raise core.ServedfloorError(f"cannot read PMC summary {path}: {e.strerror or e}") from None
    if not text:
        return {}
    rows: list[dict] = []
    if path.suffix.lower() == ".csv":
        if "\x00" in text:
            raise core.ServedfloorError(f"PMC summary {path}: malformed CSV (contains NUL byte)")
        try:
            rows = list(csv.DictReader(text.splitlines()))
        except csv.Error as e:
            raise core.ServedfloorError(f"PMC summary {path}: malformed CSV ({e})") from None
    elif path.suffix.lower() == ".jsonl":
        rows = core._read_jsonl(path, "PMC summary")
    else:
        try:
            parsed = json.loads(text)
        except ValueError as e:
            raise core.ServedfloorError(f"PMC summary {path}: not readable JSON ({e})") from None
        if isinstance(parsed, list):
            rows = parsed
        elif isinstance(parsed, dict):
            if isinstance(parsed.get("kernels"), list):
                rows = parsed["kernels"]
            elif isinstance(parsed.get("rows"), list):
                rows = parsed["rows"]
            else:
                # Direct mapping {kernel_name: {metric: val}}
                rows = [(v if isinstance(v, dict) else {"value": v}) | {"kernel": k} for k, v in parsed.items()]
        else:
            raise core.ServedfloorError(f"PMC summary {path}: expected JSON object or array, got {type(parsed).__name__}")

    out: dict[str, dict] = {}
    name_keys = ("kernel", "Kernel_Name", "KernelName", "name")
    metric_keys = (
        "VALUUtilization", "MFMAUtil", "L2CacheHit", "MemUnitBusy", "FetchSize", "WriteSize",
        "TCC_HIT", "TCC_MISS", "SQ_WAVES", "hbm_read_gbps", "hbm_write_gbps", "l2_hit_pct", "valu_pct",
    )
    for r in rows:
        if not isinstance(r, dict):
            continue
        raw_name = next((r[k] for k in name_keys if isinstance(r.get(k), str) and r[k]), None)
        if not raw_name:
            continue
        norm = normalize_kernel_name(raw_name)
        metrics: dict[str, float] = {}
        for mk in metric_keys:
            val = r.get(mk)
            if isinstance(val, bool) or val is None or val == "":
                continue
            if isinstance(val, (int, float, str)):
                try:
                    fv = float(val)
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(fv):
                    metrics[mk] = fv
        if metrics:
            out[norm] = metrics
    return out


def _class_bytes_per_rank(model: core.Model, res: dict) -> dict[str, float]:
    """Per-class HBM bytes read per rank matching servedfloor's class taxonomy."""
    gclass = model.spec.get("gemm_class", {})
    kspec = model.spec.get("kernels", {})
    moe_inc = set(kspec.get("moe_includes", []))
    out: dict[str, float] = defaultdict(float)
    for role, nbytes in res["bytes_per_rank"].items():
        if role.startswith("draft:") or role == "kv:draft":
            out["draft"] += float(nbytes)
        elif role == "kv:target":
            out["attention"] += float(nbytes)
        elif role == "expert" or role in moe_inc:
            out["moe"] += float(nbytes)
        elif role in model.spec.get("gemm", {}):
            out[gclass.get(role, "gemm")] += float(nbytes)
        else:
            out["other"] += float(nbytes)
    return dict(out)


def _class_work(model: core.Model, res: dict) -> dict[str, dict[str, float]]:
    """Partition decode_step's useful work by trace class and model compute family."""
    work = defaultdict(lambda: defaultdict(float))
    moe = {"expert", *model.spec.get("kernels", {}).get("moe_includes", [])}
    classes = model.spec.get("gemm_class", {})
    for i, tokens in enumerate(res["pass_tokens"]):
        section = "draft" if i else "target"
        for role, family, flops in core._matmul_work(model, section, tokens, res["tp"], res["ep"], res["logits_rows"][i], decode=True):
            cls = "draft" if i else "moe" if role in moe else classes.get(role, "gemm")
            work[cls][family] += flops
    for group in res["kv_groups"]:
        if group["flops"]:
            cls = "draft" if group["section"] == "draft" else "attention"
            work[cls][group["compute_family"]] += group["flops"]
    for formats in list(work.values()):
        for family, flops in formats.items():
            work["step"][family] += flops
    return {key: dict(values) for key, values in work.items()}


def _class_roofline_ms(model: core.Model, device: dict, res: dict, *, tp: int, ep: int, batch: int, rows: int) -> dict[str, float]:
    """Per-class hardware roofline floor (ms) matching servedfloor's class taxonomy."""
    bw = device["hbm_read_gbps"] * 1e6  # bytes per ms
    gclass = model.spec.get("gemm_class", {})
    kspec = model.spec.get("kernels", {})
    out: dict[str, float] = defaultdict(float)

    moe_inc = set(kspec.get("moe_includes", []))
    for cls, nbytes in _class_bytes_per_rank(model, res).items():
        out[cls] += nbytes / bw

    # A compute-bound class is floored by FLOPs / peak.
    tok_t = batch * rows
    split = set(model.spec["parallel"]["tp_split"])
    for role in dict.fromkeys(k.split(".", 1)[-1] for k in model.spec.get("compute_format", {})):
        fmt = model.compute_format(role, "target")
        if fmt is None:
            continue
        el = model.matmul_elems(role, "target")
        if not el:
            continue
        if role == "expert":
            e = model.expert_cfg("target")
            el = el / int(e["num_experts"]) * int(e["top_k"]) / (ep if ep > 1 else tp)
            cls = "moe"
        else:
            if role in split:
                el /= tp
            cls = "moe" if role in moe_inc else gclass.get(role, "gemm")
        f_ms = (2.0 * tok_t * el) / (core._peak_tflops(device, core.COMPUTE_FAMILY[fmt]) * 1e9)
        if f_ms > out[cls]:
            out[cls] = f_ms

    # Collectives read no HBM bytes; their floor is the measured all-reduce time in kernel_est, a separate column.
    out["comm"] = 0.0
    return {k: round(v, 4) for k, v in out.items()}


def diagnose_traces(
    trace_paths: list[Path],
    *,
    model: core.Model | None = None,
    device: dict | None = None,
    tp: int = 8,
    ep: int = 1,
    batch: int = 1,
    ctx: int = 8192,
    rows: int = 6,
    expert_touch: float | None = None,
    rank_touch: float | None = None,
    pmc_path: Path | None = None,
    rules_path: Path | None = None,
    top_n: int = 15,
    max_steps: int | None = None,
) -> dict:
    """Analyze multi-rank Kineto traces and produce a ranked hardware-roofline & kernel-floor bottleneck report."""
    if not core._is_int(top_n) or top_n < 0:
        raise core.ServedfloorError(f"--top must be an integer >= 0 (got {top_n!r})")
    if max_steps is not None and (not core._is_int(max_steps) or max_steps < 1):
        raise core.ServedfloorError(f"--max-steps must be an integer >= 1 (got {max_steps!r})")
    classify = load_diagnose_rules(rules_path)
    ranked_files = discover_rank_traces(trace_paths)
    pmc_map = load_pmc_summary(pmc_path) if pmc_path else {}

    per_rank: list[dict] = []
    for rid, path in ranked_files:
        events = _load_trace_events(path)
        ext = extract_decode_steps(events, max_steps=max_steps, classify=classify)
        per_rank.append({"rank": rid, "file": path.name, **ext})

    usable = [r for r in per_rank if r["steps"]]
    if not usable:
        raise core.ServedfloorError("no pure-decode steps found in the supplied trace(s)")

    n_ranks = len(usable)
    n_steps = min(len(r["steps"]) for r in usable)
    prefill_dropped = max(r["prefill_chunks_dropped"] for r in per_rank)
    contaminated_dropped = max(r["contaminated_steps_dropped"] for r in per_rank)

    # Steps 0..n_steps-1 are aligned across the usable ranks: per-step min / median / max over ranks.
    all_families: set[str] = set()
    fam_class: dict[str, str] = {}
    for r in usable:
        for st in r["steps"][:n_steps]:
            for fn, info in st["families"].items():
                all_families.add(fn)
                fam_class[fn] = info["class"]

    fam_stats: dict[str, dict] = {}
    for fn in sorted(all_families):
        min_s, med_s, max_s, skew_s, calls_s, draft_min_s = [], [], [], [], [], []
        for si in range(n_steps):
            durs = [r["steps"][si]["families"].get(fn, {}).get("us", 0.0) / 1e3 for r in usable]
            dr_durs = [r["steps"][si]["families"].get(fn, {}).get("draft_us", 0.0) / 1e3 for r in usable]
            cnts = [r["steps"][si]["families"].get(fn, {}).get("calls", 0) for r in usable]
            lo, hi = min(durs), max(durs)
            min_s.append(lo)
            med_s.append(statistics.median(durs))
            max_s.append(hi)
            skew_s.append(hi - lo)
            calls_s.append(statistics.median(cnts))
            draft_min_s.append(min(dr_durs))
        cls = fam_class[fn]
        min_ms = statistics.median(min_s)
        med_ms = statistics.median(med_s)
        max_ms = statistics.median(max_s)
        skew_ms = statistics.median(skew_s)
        calls = statistics.median(calls_s)
        # min_rank for comm kernels and for kernels with strong cross-rank arrival skew (e.g. a fused all-reduce).
        is_skewed_sync = (cls == "comm") or (n_ranks > 1 and skew_ms >= 1.0 and max_ms > 1.35 * max(min_ms, 1e-6))
        deskewed_ms = min_ms if is_skewed_sync else med_ms
        fam_stats[fn] = {
            "kernel": fn,
            "class": cls,
            "calls": round(calls, 1),
            "deskewed_ms": deskewed_ms,
            "min_rank_ms": min_ms,
            "median_rank_ms": med_ms,
            "max_rank_ms": max_ms,
            "rank_skew_ms": skew_ms,
            "is_skewed_sync": is_skewed_sync,
            "draft_ms": statistics.median(draft_min_s),
        }

    # Step-level span, host gap, in-graph bubble across ranks (min_rank strips single-rank profiler stalls).
    min_host_gap = statistics.median(min(r["steps"][si]["host_gap_ms"] for r in usable) for si in range(n_steps))
    max_host_gap = statistics.median(max(r["steps"][si]["host_gap_ms"] for r in usable) for si in range(n_steps))
    min_bubble = statistics.median(min(r["steps"][si]["in_graph_bubble_ms"] for r in usable) for si in range(n_steps))
    max_bubble = statistics.median(max(r["steps"][si]["in_graph_bubble_ms"] for r in usable) for si in range(n_steps))
    raw_span_min = statistics.median(min(r["steps"][si]["span_ms"] for r in usable) for si in range(n_steps))
    raw_span_max = statistics.median(max(r["steps"][si]["span_ms"] for r in usable) for si in range(n_steps))
    raw_kern_min = statistics.median(min(r["steps"][si]["kernel_sum_ms"] for r in usable) for si in range(n_steps))
    raw_kern_max = statistics.median(max(r["steps"][si]["kernel_sum_ms"] for r in usable) for si in range(n_steps))

    cls_meas: dict[str, dict] = {}
    class_keys = ("moe", "gemm", "attention", "comm", "other", "draft")
    for ck in class_keys:
        min_c, med_c, max_c, cnt_c = [], [], [], []
        for si in range(n_steps):
            vals = [r["steps"][si]["classes"].get(ck, {}).get("us", 0.0) / 1e3 for r in usable]
            cnts = [r["steps"][si]["classes"].get(ck, {}).get("calls", 0) for r in usable]
            min_c.append(min(vals))
            med_c.append(statistics.median(vals))
            max_c.append(max(vals))
            cnt_c.append(statistics.median(cnts))
        lo = statistics.median(min_c)
        med = statistics.median(med_c)
        hi = statistics.median(max_c)
        skew = hi - lo
        use_min = (ck == "comm") or (n_ranks > 1 and skew >= 1.0 and hi > 1.35 * max(lo, 1e-6))
        cls_meas[ck] = {
            "calls": round(statistics.median(cnt_c), 1),
            "deskewed_ms": round(lo if use_min else med, 3),
            "min_rank_ms": round(lo, 3),
            "max_rank_ms": round(hi, 3),
            "skew_ms": round(skew, 3),
        }

    wire_comm_ms = sum(v["min_rank_ms"] for v in fam_stats.values() if v["class"] == "comm")
    comm_skew_ms = sum(v["rank_skew_ms"] for v in fam_stats.values() if v["class"] == "comm")
    sync_other_skew_ms = sum(
        v["rank_skew_ms"] for v in fam_stats.values() if v["class"] != "comm" and v["is_skewed_sync"]
    )
    deskewed_kernel_ms = sum(v["deskewed_ms"] for v in fam_stats.values())
    deskewed_step_ms = deskewed_kernel_ms + min_host_gap + min_bubble
    if not math.isfinite(deskewed_step_ms):
        raise core.ServedfloorError("trace step duration overflowed finite floating-point arithmetic")

    waiting_share = (min_host_gap + min_bubble) / deskewed_step_ms if deskewed_step_ms > 0 else 0.0
    profiler_dominated = waiting_share > WAITING_DOMINATED
    total_skew_ms = comm_skew_ms + sync_other_skew_ms
    skew_dominated = (
        n_ranks >= 2
        and deskewed_step_ms > 0
        and (
            total_skew_ms > 0.5 * deskewed_step_ms
            or (raw_kern_min > 0 and raw_kern_max / raw_kern_min > 2.0)
        )
    )

    tau = (device.get("kernel_min_us") or 0.0) if device else 0.0
    model_ref = None
    cls_roof: dict[str, float] = {}
    cls_bytes: dict[str, float] = {}
    cls_est: dict[str, float] = {}
    below_floor_classes: set[str] = set()
    if model is not None and device is not None:
        d_res = core.decode_step(model, device, tp=tp, ep=ep, batch=batch, ctx=ctx, rows=rows,
                                 touch=expert_touch, rank_touch=rank_touch)
        k_est = core.kernel_estimate(model, device, d_res, tp=tp, ep=ep, batch=batch, rows=rows)
        cls_bytes = _class_bytes_per_rank(model, d_res)
        work = _class_work(model, d_res)
        measured = {k: v["tflops"] for k, v in device["gemm_peak_tflops"].items()}
        board, board_source = core._board_reference(device)
        cls_roof = _class_roofline_ms(model, device, d_res, tp=tp, ep=ep, batch=batch, rows=rows)
        cls_est = {k: v["ms"] for k, v in k_est["classes"].items()}
        # A faster kernel does not tell us how many experts the router selected.
        routing = "rank_touch" if rank_touch is not None else "expert_touch" if expert_touch is not None else "uniform"
        # Without graphs the draft pass cannot be told apart: its kernels sit in their own classes, and "draft" reads 0.
        separable = [ck for ck in class_keys if ck != "draft" or any(r["mode"] == "graph" for r in usable)]
        below_floor_classes = {ck for ck in separable if cls_meas[ck]["deskewed_ms"] < cls_roof.get(ck, 0.0)}
        step_ok = not profiler_dominated and not below_floor_classes and deskewed_step_ms >= d_res["roofline_ms"] > 0
        hbm_gbps = float(device.get("hbm_read_gbps") or 0.0)
        tot_bytes = sum(cls_bytes.values())
        achieved_step_gbps = round(tot_bytes / (deskewed_step_ms * 1e6), 1) if step_ok else None
        model_ref = {
            "model": model.spec["name"],
            "gemm_peak_tflops": measured, "board_peak_tflops": board, "board_peak_source": board_source,
            "scenario": model.scenario,
            "device": device["name"],
            "layout": f"TP{tp}/EP{ep}",
            "batch": batch, "rows": rows, "ctx": ctx,
            "hbm_read_gbps": round(hbm_gbps, 1) if hbm_gbps else None,
            "achieved_step_gbps": achieved_step_gbps,
            "roofline_ms": round(d_res["roofline_ms"], 3),
            "roofline_plus_comm_ms": round(d_res["roofline_plus_comm_ms"], 3),
            "roofline_eff_pct": round(100.0 * d_res["roofline_ms"] / deskewed_step_ms, 1) if step_ok else None,
            "roofline_plus_comm_eff_pct": round(100.0 * d_res["roofline_plus_comm_ms"] / deskewed_step_ms, 1)
            if step_ok and deskewed_step_ms >= d_res["roofline_plus_comm_ms"] else None,
            "kernel_est_ms": round(k_est["kernel_est_ms"], 3),
            "roofline_gap": round(deskewed_step_ms / d_res["roofline_ms"], 2) if step_ok else None,
            "measured_to_model": round(deskewed_step_ms / k_est["kernel_est_ms"], 2) if step_ok and k_est["kernel_est_ms"] else None,
            "implied_moe_touch_ratio": None,  # retained for v1 readers
            "moe_routing": routing if "expert" in d_res["bytes_per_rank"] else None,
            "below_model_floor": deskewed_step_ms < d_res["roofline_ms"],
            "kernel_min_us": tau,
        }

    class_rows = []
    for ck in class_keys:
        m_row = cls_meas[ck]
        r_ms = cls_roof.get(ck)
        e_ms = cls_est.get(ck)
        b_cnt = cls_bytes.get(ck)
        if not (m_row["calls"] or m_row["deskewed_ms"] or e_ms or r_ms):
            continue
        dm = m_row["deskewed_ms"]
        below_floor = ck in below_floor_classes
        comparable = dm > 0 and not below_floor and not (profiler_dominated and ck == "draft")
        eff_pct = round(100.0 * r_ms / dm, 1) if comparable and r_ms else None
        ach_gbps = round(b_cnt / (dm * 1e6), 1) if comparable and b_cnt else None
        class_rows.append({
            "class": ck,
            "calls": m_row["calls"],
            "deskewed_ms": dm,
            "skew_ms": m_row["skew_ms"],
            "roofline_ms": round(r_ms, 3) if r_ms is not None else None,
            "below_model_floor": below_floor,
            "roofline_eff_pct": eff_pct,
            "achieved_gbps": ach_gbps,
            "bytes_mb": round(b_cnt / 1e6, 2) if b_cnt is not None else None,
            "kernel_est_ms": round(e_ms, 3) if e_ms is not None else None,
            "above_roofline_ms": round(dm - r_ms, 3) if r_ms is not None else None,
            "above_kernel_est_ms": round(dm - e_ms, 3) if e_ms is not None else None,
        })

    step_compute = None
    if model_ref is not None:
        # An eager trace blends draft work into its target classes. A partial final graph can also miss passes.
        # Speculative decode engines can fuse several autoregressive draft passes into fewer captured graphs
        # (e.g. 2 graphs covering 5 modeled passes); recognize fused capture when draft kernel calls match the model.
        passes = len(d_res["draft_rows"])
        eager_draft = bool(passes) and any(r["mode"] != "graph" for r in usable)
        draft_graphs_all = [st["draft_graphs"] for r in usable for st in r["steps"][:n_steps]]
        draft_graphs_med = round(statistics.median(draft_graphs_all), 2) if draft_graphs_all else 0.0
        draft_calls_est = float((k_est.get("classes") or {}).get("draft", {}).get("calls", 0.0))
        draft_calls_meas = float(cls_meas["draft"]["calls"])
        # Distinguish fused multi-pass draft capture (e.g. 2 graphs covering 5 modeled passes) from truncated
        # single-pass capture (e.g. 3 of 5 passes missing 2 graphs): require both total draft calls >= 80% of
        # modeled calls AND calls per captured draft graph >= 1.25x modeled calls per single pass.
        calls_per_pass_est = (draft_calls_est / passes) if passes > 0 else 0.0
        calls_per_graph_meas = (draft_calls_meas / draft_graphs_med) if draft_graphs_med > 0 else 0.0
        draft_graphs_fused = (
            passes > 1
            and not eager_draft
            and 0 < draft_graphs_med < passes
            and draft_calls_est > 0
            and draft_calls_meas >= 0.80 * draft_calls_est
            and calls_per_graph_meas >= 1.25 * calls_per_pass_est
        )
        if not draft_graphs_all:
            draft_mismatch = bool(passes)
        elif passes == 0:
            draft_mismatch = (sum(1 for g in draft_graphs_all if g != 0) / len(draft_graphs_all)) > 0.1
        elif draft_graphs_fused:
            expected_fused = int(round(draft_graphs_med))
            draft_mismatch = (sum(1 for g in draft_graphs_all if g != expected_fused) / len(draft_graphs_all)) > 0.1
        else:
            draft_mismatch = (sum(1 for g in draft_graphs_all if g != passes) / len(draft_graphs_all)) > 0.1
        model_ref["draft_passes_expected"] = passes
        model_ref["draft_graphs_median"] = draft_graphs_med
        model_ref["draft_graphs_fused"] = draft_graphs_fused
        covered = set()
        for c in class_rows:
            key = c["class"]
            reason = None
            if eager_draft:
                reason = "unseparated_draft"
            elif key == "draft" and profiler_dominated:
                reason = "profiler_dominated"
            elif key == "draft" and draft_mismatch:
                reason = "draft_pass_mismatch"
            elif not c["calls"]:
                reason = "missing_kernels"
            c["compute"] = core._compute_metrics(work.get(key, {}), c["deskewed_ms"], measured, board, reason)
            if c["compute"]["useful_tflops"] is not None:
                covered.add(key)
        step_reason = None
        if profiler_dominated:
            step_reason = "profiler_dominated"
        elif draft_mismatch or set(work) - {"step"} - covered:
            step_reason = "incomplete_classes"
        step_compute = core._compute_metrics(work.get("step", {}), deskewed_step_ms, measured, board, step_reason)

    # Kernel families ranked by ms above the roofline and kernel launch floor.
    cls_tgt_tot_ms: dict[str, float] = defaultdict(float)
    draft_tot_ms = 0.0
    for v in fam_stats.values():
        d_ms = min(v["deskewed_ms"], v["draft_ms"])
        cls_tgt_tot_ms[v["class"]] += max(0.0, v["deskewed_ms"] - d_ms)
        draft_tot_ms += d_ms

    # A median of totals and a sum of medians can disagree. Both must support the allocation.
    invalid_shares = below_floor_classes | {
        ck for ck, floor in cls_roof.items()
        if floor > (draft_tot_ms if ck == "draft" else cls_tgt_tot_ms[ck])
    }
    ranked_kernels = []
    for fn, v in fam_stats.items():
        calls = v["calls"]
        us_each = (v["deskewed_ms"] * 1e3 / calls) if calls > 0 else 0.0
        min_floor_ms = (calls * tau / 1e3) if tau > 0 else 0.0
        d_ms = min(v["deskewed_ms"], v["draft_ms"])
        tgt_ms = max(0.0, v["deskewed_ms"] - d_ms)
        tgt_share = tgt_ms / max(cls_tgt_tot_ms[v["class"]], 1e-9)
        draft_share = d_ms / max(draft_tot_ms, 1e-9) if d_ms > 0 else 0.0
        est_roof_ms = (
            (cls_roof.get(v["class"], 0.0) * tgt_share + cls_roof.get("draft", 0.0) * draft_share)
            if cls_roof else 0.0
        )
        # An inconsistent class floor cannot be apportioned to individual kernel families.
        below_floor = (tgt_ms > 0 and v["class"] in invalid_shares) or (d_ms > 0 and "draft" in invalid_shares)
        kernel_floor = min_floor_ms if below_floor else max(min_floor_ms, est_roof_ms)
        above_floor_ms = max(0.0, v["deskewed_ms"] - kernel_floor)
        hint = _hint_for_kernel(fn, v["class"], us_each, tau)
        if below_floor:
            hint += " [launch floor only]"
        entry = {
            "kernel": fn,
            "class": v["class"],
            "calls": calls,
            "deskewed_ms": round(v["deskewed_ms"], 3),
            "min_rank_ms": round(v["min_rank_ms"], 3),
            "max_rank_ms": round(v["max_rank_ms"], 3),
            "rank_skew_ms": round(v["rank_skew_ms"], 3),
            "us_each": round(us_each, 2),
            "min_floor_ms": round(min_floor_ms, 3),
            "roofline_share_ms": round(est_roof_ms, 3) if cls_roof and not below_floor else None,
            "above_floor_ms": round(above_floor_ms, 3),
            "hint": hint,
        }
        if fn in pmc_map:
            entry["pmc"] = pmc_map[fn]
        ranked_kernels.append(entry)

    ranked_kernels.sort(key=lambda x: (-x["above_floor_ms"], -x["deskewed_ms"]))

    # A stalled replay inflates collectives. Retain their timings for inspection and diff.
    candidates = [k for k in ranked_kernels if not (profiler_dominated and k["class"] == "comm")]

    # Only attribute a gap when the model floors fit the measured classes.
    gap_waterfall = None
    if model_ref is not None and model_ref["roofline_eff_pct"] is not None:
        roof_ms = float(model_ref["roofline_ms"])
        wire_ms = round(wire_comm_ms, 3)
        floor_plus_wire = round(roof_ms + wire_ms, 3)
        recoverable_total = max(0.0, deskewed_step_ms - floor_plus_wire)
        total_calls = sum(float(v["calls"]) for v in fam_stats.values())
        launch_floor_tax_ms = round(total_calls * tau / 1e3, 3) if tau > 0 else 0.0
        buckets: list[dict] = []
        for c in class_rows:
            if c["class"] == "comm":
                continue
            excess = max(0.0, float(c["above_roofline_ms"])) if c["above_roofline_ms"] is not None else 0.0
            if excess <= 0.005:
                continue
            buckets.append({
                "bucket": c["class"],
                "recoverable_ms": round(excess, 3),
                "share_of_gap_pct": round(100.0 * excess / recoverable_total, 1) if recoverable_total > 1e-6 else 0.0,
                "share_of_step_pct": round(100.0 * excess / deskewed_step_ms, 1) if deskewed_step_ms > 1e-6 else 0.0,
            })
        host_bubble_ms = round(min_host_gap + min_bubble, 3)
        if host_bubble_ms > 0.005:
            buckets.append({
                "bucket": "host_gap+bubble",
                "recoverable_ms": host_bubble_ms,
                "share_of_gap_pct": round(100.0 * host_bubble_ms / recoverable_total, 1) if recoverable_total > 1e-6 else 0.0,
                "share_of_step_pct": round(100.0 * host_bubble_ms / deskewed_step_ms, 1) if deskewed_step_ms > 1e-6 else 0.0,
            })
        buckets.sort(key=lambda b: -b["recoverable_ms"])
        gap_waterfall = {
            "hardware_roofline_ms": round(roof_ms, 3),
            "wire_comm_ms": wire_ms,
            "irreducible_floor_ms": floor_plus_wire,
            "deskewed_step_ms": round(deskewed_step_ms, 3),
            "recoverable_gap_ms": round(recoverable_total, 3),
            "total_kernel_calls": round(total_calls, 1),
            "launch_floor_tax_ms": launch_floor_tax_ms,
            "cross_rank_skew_tax_ms": round(comm_skew_ms + sync_other_skew_ms, 3),
            "buckets": buckets,
        }

    return {
        "schema": "servedfloor-diagnose/v1",
        "ranks": n_ranks,
        "rank_files": [{"rank": r["rank"], "file": r["file"], "steps": len(r["steps"]),
                        "prefill_chunks_dropped": r["prefill_chunks_dropped"]} for r in per_rank],
        "steps_aligned": n_steps,
        "prefill_chunks_dropped": prefill_dropped,
        "contaminated_steps_dropped": contaminated_dropped,
        "step_summary": {
            "compute": step_compute,
            "waiting_share": waiting_share,
            "profiler_dominated": profiler_dominated,
            "skew_dominated": skew_dominated,
            "raw_span_min_rank_ms": round(raw_span_min, 3),
            "raw_span_max_rank_ms": round(raw_span_max, 3),
            "raw_kernel_sum_min_rank_ms": round(raw_kern_min, 3),
            "raw_kernel_sum_max_rank_ms": round(raw_kern_max, 3),
            "deskewed_kernel_ms": round(deskewed_kernel_ms, 3),
            "wire_comm_ms": round(wire_comm_ms, 3),
            "comm_rank_skew_ms": round(comm_skew_ms, 3),
            "fused_sync_rank_skew_ms": round(sync_other_skew_ms, 3),
            "min_rank_host_gap_ms": round(min_host_gap, 3),
            "max_rank_host_gap_ms": round(max_host_gap, 3),
            "in_graph_bubble_ms": round(min_bubble, 3),
            "max_rank_in_graph_bubble_ms": round(max_bubble, 3),
            "deskewed_step_ms": round(deskewed_step_ms, 3),
        },
        "model_reference": model_ref,
        "gap_waterfall": gap_waterfall,
        "classes": class_rows,
        "top_bottlenecks": candidates[:top_n],
        "all_kernels": ranked_kernels,
        "all_kernels_count": len(ranked_kernels),
    }


def diff_traces(
    base_paths: list[Path],
    cand_paths: list[Path],
    *,
    model: core.Model | None = None,
    cand_model: core.Model | None = None,
    device: dict | None = None,
    tp: int = 8,
    ep: int = 1,
    batch: int = 1,
    ctx: int = 8192,
    rows: int = 6,
    expert_touch: float | None = None,
    rank_touch: float | None = None,
    rules_path: Path | None = None,
    top_n: int = 15,
    max_steps: int | None = None,
) -> dict:
    """De-skewed multi-rank A/B waterfall comparing baseline vs candidate Kineto traces."""
    base = diagnose_traces(
        base_paths, model=model, device=device, tp=tp, ep=ep, batch=batch, ctx=ctx, rows=rows,
        expert_touch=expert_touch, rank_touch=rank_touch, rules_path=rules_path, top_n=top_n, max_steps=max_steps,
    )
    cand = diagnose_traces(
        cand_paths, model=cand_model or model, device=device, tp=tp, ep=ep, batch=batch, ctx=ctx, rows=rows,
        expert_touch=expert_touch, rank_touch=rank_touch, rules_path=rules_path, top_n=top_n, max_steps=max_steps,
    )
    bs = base["step_summary"]
    cs = cand["step_summary"]
    base_ms = bs["deskewed_step_ms"]
    cand_ms = cs["deskewed_step_ms"]
    delta_ms = round(cand_ms - base_ms, 3)
    saved_ms = round(base_ms - cand_ms, 3)
    raw_speedup = (base_ms / cand_ms - 1.0) * 100.0 if cand_ms > 0 else None
    speedup_pct = round(raw_speedup, 2) if raw_speedup is not None and math.isfinite(raw_speedup) else None

    bref = base.get("model_reference")
    cref = cand.get("model_reference")
    roof_plus_ar = bref["roofline_plus_comm_ms"] if bref else None
    # A profiler that stalls graph replay turns most of the de-skewed step into host gaps and in-graph bubbles. The
    # total then measures the stall, not the kernels, and shares of its change are meaningless.
    waiting_share = {"base": bs["waiting_share"], "cand": cs["waiting_share"]}
    profiler_dominated = bs["profiler_dominated"] or cs["profiler_dominated"]
    shares = abs(saved_ms) > 1e-6 and not profiler_dominated
    if profiler_dominated:
        speedup_pct = None  # a ratio of two stalled step totals; the JSON must not carry it as a number either
    gap_closed_pct = None
    if roof_plus_ar is not None and base_ms > roof_plus_ar and base["gap_waterfall"] and cand["gap_waterfall"]:
        raw_gc = 100.0 * (base_ms - cand_ms) / (base_ms - roof_plus_ar)
        gap_closed_pct = round(raw_gc, 1) if math.isfinite(raw_gc) else None

    b_cls = {c["class"]: c for c in base["classes"]}
    c_cls = {c["class"]: c for c in cand["classes"]}
    waterfall = []
    def _gain_share(dm: float) -> float | None:
        if not shares:
            return None
        val = -dm / saved_ms * 100.0
        return round(val, 1) if math.isfinite(val) else None

    for ck in ("moe", "gemm", "attention", "comm", "other", "draft"):
        bm = b_cls.get(ck, {}).get("deskewed_ms", 0.0)
        cm = c_cls.get(ck, {}).get("deskewed_ms", 0.0)
        if not (bm or cm):
            continue
        dm = round(cm - bm, 3)
        waterfall.append({
            "component": ck,
            "base_ms": round(bm, 3),
            "cand_ms": round(cm, 3),
            "delta_ms": dm,
            "share_of_gain_pct": _gain_share(dm),
        })
    for comp, key in (("host_gap", "min_rank_host_gap_ms"), ("in_graph_bubble", "in_graph_bubble_ms")):
        bm, cm = bs[key], cs[key]
        dm = round(cm - bm, 3)
        if bm or cm:
            waterfall.append({
                "component": comp,
                "base_ms": round(bm, 3),
                "cand_ms": round(cm, 3),
                "delta_ms": dm,
                "share_of_gain_pct": _gain_share(dm),
            })

    b_kerns = {k["kernel"]: k for k in base.get("all_kernels", base["top_bottlenecks"])}
    c_kerns = {k["kernel"]: k for k in cand.get("all_kernels", cand["top_bottlenecks"])}
    kernel_deltas = []
    for kn in sorted(set(b_kerns) | set(c_kerns)):
        bk = b_kerns.get(kn)
        ck_rec = c_kerns.get(kn)
        if profiler_dominated and (ck_rec or bk)["class"] == "comm":
            continue
        bm = bk["deskewed_ms"] if bk else 0.0
        cm = ck_rec["deskewed_ms"] if ck_rec else 0.0
        dm = round(cm - bm, 3)
        if abs(dm) < 0.005:
            continue
        status = "ELIMINATED" if (bk and not ck_rec) else ("NEW" if (ck_rec and not bk) else ("WIN" if dm < 0 else "REGRESSION"))
        kernel_deltas.append({
            "kernel": kn,
            "class": (ck_rec or bk)["class"],
            "status": status,
            "base_calls": bk["calls"] if bk else 0.0,
            "cand_calls": ck_rec["calls"] if ck_rec else 0.0,
            "base_ms": round(bm, 3),
            "cand_ms": round(cm, 3),
            "delta_ms": dm,
        })
    kernel_deltas.sort(key=lambda x: (-abs(x["delta_ms"]), x["delta_ms"]))

    return {
        "schema": "servedfloor-diff/v1",
        "base": {"ranks": base["ranks"], "steps_aligned": base["steps_aligned"],
                 "deskewed_step_ms": base_ms, "model_reference": bref},
        "cand": {"ranks": cand["ranks"], "steps_aligned": cand["steps_aligned"],
                 "deskewed_step_ms": cand_ms, "model_reference": cref},
        "summary": {
            "base_step_ms": base_ms,
            "cand_step_ms": cand_ms,
            "delta_ms": delta_ms,
            "saved_ms": saved_ms,
            "speedup_pct": speedup_pct,
            "roofline_plus_comm_ms": roof_plus_ar,
            "gap_closed_pct": gap_closed_pct,
            "waiting_share": {k: round(v, 3) for k, v in waiting_share.items()},
            "profiler_dominated": profiler_dominated,
        },
        "waterfall": waterfall,
        "top_kernel_deltas": kernel_deltas[:top_n],
    }


def print_diff_report(diff: dict, top_n: int = 15) -> None:
    """Print the de-skewed A/B waterfall to stdout."""
    s = diff["summary"]
    bref = diff["base"].get("model_reference")
    print(f"servedfloor diff: base ({diff['base']['ranks']}r, {diff['base']['steps_aligned']} steps) -> "
          f"cand ({diff['cand']['ranks']}r, {diff['cand']['steps_aligned']} steps)")
    sp = (f"{s['speedup_pct']:+.2f}%" if s["speedup_pct"] is not None
          else "speedup withheld" if s.get("profiler_dominated") else "n/a")
    line = f"  de-skewed step: {s['base_step_ms']:.2f} -> {s['cand_step_ms']:.2f} ms ({s['delta_ms']:+.2f} ms, {sp})"
    if s["roofline_plus_comm_ms"] is not None and s["gap_closed_pct"] is not None:
        line += f" | roofline+AR {s['roofline_plus_comm_ms']:.2f} ms | gap closed {s['gap_closed_pct']:.1f}%"
    print(line)
    if s.get("profiler_dominated"):
        w = s["waiting_share"]
        print(f"  note: host gaps and in-graph bubbles are {w['base']:.0%} (base) and {w['cand']:.0%} (cand) of the "
              "de-skewed step, usually a profiler stalling graph replay. Compare kernel durations only. "
              "Collectives include waiting and are excluded from the kernel ranking.")
    if bref:
        print(f"  model: {bref['model']} on {bref['device']} {bref['layout']} B={bref['batch']} rows={bref['rows']} ctx={bref['ctx']}")

    print("\nper-component ablation waterfall (de-skewed ms/step):")
    print(f"  {'component':<16} {'base ms':>9} {'cand ms':>9} {'delta ms':>9} {'% gain':>8}")
    for w in diff["waterfall"]:
        sh = "-" if w["share_of_gain_pct"] is None else f"{w['share_of_gain_pct']:+.1f}%"
        print(f"  {w['component']:<16} {w['base_ms']:>9.2f} {w['cand_ms']:>9.2f} {w['delta_ms']:>+9.2f} {sh:>8}")

    print(f"\nTop-{min(top_n, len(diff['top_kernel_deltas']))} kernel deltas (by |delta ms|):")
    print(f"  {'status':<10} {'class':<9} {'base':>7} {'cand':>7} {'delta':>8}  kernel")
    for k in diff["top_kernel_deltas"][:top_n]:
        print(f"  {k['status']:<10} {k['class']:<9} {k['base_ms']:>7.2f} {k['cand_ms']:>7.2f} {k['delta_ms']:>+8.2f}  {k['kernel'][:56]}")


def _print_compute(report: dict) -> None:
    ref = report["model_reference"]
    rates = ref["gemm_peak_tflops"]
    board = ref.get("board_peak_tflops") or {}

    def value(x):
        return "-" if x is None else f"{x:.2f}"

    print("\nEstimated useful TFLOP/s per rank (model FLOPs / de-skewed time, including class auxiliaries)")
    print("  model precision | measured GEMM / theoretical dense TFLOP/s: " +
          ", ".join(f"{fmt} {value(rate)} / {value(board.get(fmt))}" for fmt, rate in sorted(rates.items())))
    if ref.get("board_peak_source"):
        print(f"  theory source: {ref['board_peak_source']}")
    print(f"  {'class':<10} {'format':<10} {'useful':>8} {'GEMM ref':>9} {'% ref':>7} {'theory':>9} {'% theory':>9}")
    rows = [(c["class"], c["compute"]) for c in report["classes"]]
    rows.append(("step", report["step_summary"]["compute"]))
    for name, metrics in rows:
        formats = "+".join(sorted(metrics["flops_by_format"])) or "-"
        fields = ("useful_tflops", "measured_peak_tflops", "pct_of_measured_peak", "board_peak_tflops", "pct_of_board_peak")
        values = " ".join(f"{value(metrics[k]):>{w}}" for k, w in zip(fields, (8, 9, 7, 9, 9)))
        status = "above measured reference" if metrics["above_measured_reference"] else metrics["withheld_reason"]
        print(f"  {name:<10} {formats:<10} {values}  {status or ''}".rstrip())
    print("  Mixed references use modeled time at each format's peak. These ratios are independent of HBM estimates.")


def print_report(report: dict, top_n: int = 15) -> None:
    """Print the ranked bottleneck report to stdout."""
    ss = report["step_summary"]
    ref = report.get("model_reference")
    hdr = f"servedfloor diagnose: {report['ranks']} rank(s), {report['steps_aligned']} pure-decode step(s)"
    if report["prefill_chunks_dropped"] or report["contaminated_steps_dropped"]:
        hdr += (f" (dropped {report['prefill_chunks_dropped']} prefill chunk(s), "
                f"{report['contaminated_steps_dropped']} mixed step(s))")
    print(hdr)
    if ref:
        sc = f" ({ref['scenario']})" if ref.get("scenario") else ""
        print(f"  model: {ref['model']}{sc} on {ref['device']} {ref['layout']} B={ref['batch']} rows={ref['rows']} ctx={ref['ctx']}")
        print(f"  roofline {ref['roofline_ms']:.2f} ms (+AR {ref['roofline_plus_comm_ms']:.2f} ms) | "
              f"kernel est {ref['kernel_est_ms']:.2f} ms | de-skewed step {ss['deskewed_step_ms']:.2f} ms")
        if ref["roofline_eff_pct"] is not None:
            ar = ref["roofline_plus_comm_eff_pct"]
            extra = f", {ar:.1f}% +AR" if ar is not None else ""
            print(f"  gap {ref['roofline_gap']}x ({ref['roofline_eff_pct']:.1f}% roof{extra}) | "
                  f"meas/model {ref['measured_to_model']}x | estimated read {ref['achieved_step_gbps']:.0f} GB/s")
        elif ref.get("below_model_floor"):
            print("  step below model floor, roofline ratios withheld")
        print("  Roof percentages and read rates use model work and bytes. Hardware counters are separate.")
        if ref.get("moe_routing") == "uniform":
            print("  MoE assumes uniform routing. Use --rank-touch or --expert-touch for measured routing.")
        mismatches = [c["class"] for c in report["classes"] if c.get("below_model_floor")]
        if mismatches:
            print(f"  below model floor: {', '.join(mismatches)}. Roofline ratios withheld. Check shapes, routing and classification.")
        if ref.get("draft_graphs_fused"):
            print(f"  draft capture: {ref['draft_graphs_median']:g} graph(s)/step covering "
                  f"{ref['draft_passes_expected']} modeled draft passes (fused multi-pass draft graph)")
    else:
        print(f"  de-skewed step {ss['deskewed_step_ms']:.2f} ms (kernels {ss['deskewed_kernel_ms']:.2f} ms + "
              f"min_rank host gap {ss['min_rank_host_gap_ms']:.2f} ms + in-graph bubble {ss['in_graph_bubble_ms']:.2f} ms)")
    if ss.get("profiler_dominated"):
        print(f"  host gaps and in-graph bubbles account for {ss['waiting_share']:.0%} of the step, "
              "step ratios withheld. Collectives excluded from ranking.")
    if ss.get("skew_dominated"):
        tot_skew = ss["comm_rank_skew_ms"] + ss["fused_sync_rank_skew_ms"]
        print(f"  warning: severe cross-rank skew ({tot_skew:.1f} ms skew, raw kernel sum "
              f"{ss['raw_kernel_sum_min_rank_ms']:.1f}..{ss['raw_kernel_sum_max_rank_ms']:.1f} ms); "
              "wire AR and collective rankings may still reflect arrival jitter. "
              "Run `servedfloor arrival` to separate launch skew from in-graph work.")
    comm_label = "collectives including wait" if ss.get("profiler_dominated") else "wire AR"
    print(f"  skew separation: {comm_label} {ss['wire_comm_ms']:.2f} ms (comm skew {ss['comm_rank_skew_ms']:.2f} ms, "
          f"fused-sync skew {ss['fused_sync_rank_skew_ms']:.2f} ms) | "
          f"host gap min/max {ss['min_rank_host_gap_ms']:.2f}/{ss['max_rank_host_gap_ms']:.2f} ms | "
          f"raw kernel sum {ss['raw_kernel_sum_min_rank_ms']:.2f}..{ss['raw_kernel_sum_max_rank_ms']:.2f} ms")

    print("\nper-class breakdown (de-skewed ms per pure-decode step):")
    print(f"  {'class':<10} {'calls':>6} {'de-skew':>8} {'skew':>6} {'roof':>7} {'eff%':>6} {'GB/s':>7} {'kern est':>9} {'+roof':>7} {'+est':>7}")
    for c in report["classes"]:
        rf = "-" if c["roofline_ms"] is None else f"{c['roofline_ms']:.2f}"
        ef = "-" if c.get("roofline_eff_pct") is None else f"{c['roofline_eff_pct']:.1f}%"
        gb = "-" if c.get("achieved_gbps") is None else f"{c['achieved_gbps']:.0f}"
        ke = "-" if c["kernel_est_ms"] is None else f"{c['kernel_est_ms']:.2f}"
        ar = "-" if c["above_roofline_ms"] is None else f"{c['above_roofline_ms']:+.2f}"
        ae = "-" if c["above_kernel_est_ms"] is None else f"{c['above_kernel_est_ms']:+.2f}"
        print(f"  {c['class']:<10} {c['calls']:>6.0f} {c['deskewed_ms']:>8.2f} {c['skew_ms']:>6.2f} "
              f"{rf:>7} {ef:>6} {gb:>7} {ke:>9} {ar:>7} {ae:>7}")

    if ss.get("compute"):
        _print_compute(report)

    gw = report.get("gap_waterfall")
    if gw:
        parts = ", ".join(f"{b['bucket']} +{b['recoverable_ms']:.2f}ms ({b['share_of_gap_pct']:.0f}%)" for b in gw["buckets"])
        print(f"\nhardware-limit gap waterfall (irreducible floor {gw['irreducible_floor_ms']:.2f} ms = "
              f"roof {gw['hardware_roofline_ms']:.2f} + wire AR {gw['wire_comm_ms']:.2f} -> "
              f"de-skewed {gw['deskewed_step_ms']:.2f} ms, recoverable +{gw['recoverable_gap_ms']:.2f} ms):")
        print(f"  headroom: {parts}")
        print(f"  dispatch tax: {gw['total_kernel_calls']:.0f} kernel launches (~{gw['launch_floor_tax_ms']:.2f} ms @ tau) | "
              f"cross-rank skew tax (outside de-skewed): +{gw['cross_rank_skew_tax_ms']:.2f} ms")

    print(f"\nTop-{min(top_n, len(report['top_bottlenecks']))} kernels ranked by ms above hardware roofline & kernel floor:")
    print(f"  {'#':>2} {'class':<9} {'calls':>6} {'ms':>7} {'+floor':>7} {'skew':>7} {'us/op':>7}  kernel  [hint]")
    for i, k in enumerate(report["top_bottlenecks"][:top_n], 1):
        pmc_str = ""
        if "pmc" in k:
            pmc_str = " PMC(" + ",".join(f"{pk}={pv:g}" for pk, pv in sorted(k["pmc"].items())[:3]) + ")"
        print(f"  {i:>2} {k['class']:<9} {k['calls']:>6.0f} {k['deskewed_ms']:>7.2f} {k['above_floor_ms']:>7.2f} "
              f"{k['rank_skew_ms']:>7.2f} {k['us_each']:>7.1f}  {k['kernel'][:48]}  [{k['hint']}]{pmc_str}")
