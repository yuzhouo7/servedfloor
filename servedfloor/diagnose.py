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
    r"mla_|kn_mla|flash_attn|flash_fwd|flashinfer|paged_attention|paged_attn|pa_fwd|mqa_logits|topKPerRow|top_?k_?per_?row|"
    r"topk\w*(?:decode|prefill)|topk942|topK512|"
    r"sparse_attn|fused_attn|indexer|sdpa|fmha|attention|attn_decode|kpool|"
    # vLLM's Triton attention kernels keep bare names: prefill (_fwd_kernel, _fwd_kernel_alibi), decode
    # (_fwd_kernel_stage1/2, _fwd_grouped_kernel_stage1) and Triton flash attention (_attn_fwd)
    r"^_fwd_(?:grouped_)?kernel(?:_alibi|_stage[12])?(?:\.kd)?$|^_attn_fwd",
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


def _compile_rule_list(raw_rules: object, source: str, *, phase: str = "decode") -> list[tuple[str, re.Pattern[str]]]:
    if not isinstance(raw_rules, list):
        raise core.ServedfloorError(f"{source}: 'rule' must be a list of tables")
    rules: list[tuple[str, re.Pattern[str]]] = []
    valid = set(KERNEL_CLASSES)
    for i, rule in enumerate(raw_rules, 1):
        if not isinstance(rule, dict) or not isinstance(rule.get("class"), str) or not isinstance(rule.get("pattern"), str):
            raise core.ServedfloorError(f"{source}: rule {i} needs string 'class' and 'pattern'")
        if rule["class"] not in valid:
            raise core.ServedfloorError(f"{source}: rule {i} class {rule['class']!r} must be one of {', '.join(KERNEL_CLASSES)}")
        if phase == "prefill" and rule.get("decode_only"):
            continue
        try:
            rules.append((rule["class"], re.compile(rule["pattern"], re.I)))
        except re.error as exc:
            raise core.ServedfloorError(f"{source}: rule {i} pattern does not compile: {exc}") from exc
    return rules


def load_diagnose_rules(path: Path | None = None, *, model: core.Model | None = None,
                        phase: str = "decode") -> Callable[[str], str]:
    """Load optional `[[rule]]` TOML overrides and/or model-spec `[[diagnose_rules]]` (user --rules tried first)."""
    rules: list[tuple[str, re.Pattern[str]]] = []
    if path is not None:
        core._need_file(path, "rule")
        try:
            doc = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            raise core.ServedfloorError(f"{path}: not readable TOML: {exc}") from exc
        rules.extend(_compile_rule_list(doc.get("rule", []), str(path), phase=phase))
    if model is not None:
        model_rules = model.spec.get("diagnose_rules")
        if model_rules:
            rules.extend(_compile_rule_list(model_rules, f"{model.path}: diagnose_rules", phase=phase))
    if not rules:
        return classify_kernel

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


def _hint_for_kernel(norm: str, cls: str, us_per_call: float, tau: float, *, raw_name: str | None = None) -> str:
    low = (raw_name or norm).lower()
    if cls == "comm":
        if "lamport" in low or "twoshot" in low:
            return "all-reduce (fuse with the following norm / one-shot AR at small sizes / check rank skew)"
        return "all-reduce (check fusion / algorithm / TP size)"
    if cls == "moe":
        if "sort" in low:
            return "MoE sorting (check calls per layer / faster sort kernel)"
        if "front_kernel" in low:
            return "fused MoE front-end (sort + quant; check occupancy / EP balance)"
        if "topk" in low or "gating" in low or "router_reduce" in low:
            return "routing overhead (fuse router GEMM + sigmoid + group-topk)"
        return "grouped MoE GEMM (tile config for this CU count / split-K at small M / EP balance)"
    if cls == "attention":
        if re.search(r"top_?k_?per_?row|topk512|topk942", low):
            return "indexer top-k (faster top-k kernel / shard the indexer)"
        if "mla_a8w8" in low and "qseqlen1" in low:
            return "MLA FP8 one query row (head padding waste / verify rows in one call / split-KV)"
        if "mla" in low or "mono" in low:
            return "MLA/sparse attention (split-KV / FP8 KV cache / fuse head padding)"
        return "attention kernel (split-KV / KV quantization)"
    if cls == "gemm":
        if re.search(r"b_?preshuffle", low):
            return "pre-shuffled GEMM (check tile and split-K for this shape)"
        if "splitk_gemm" in low:
            return "split-K GEMM (check split count and reduction cost)"
        if "cijk" in low:
            return "BF16 GEMM/BMM (fuse with neighbouring RoPE/quant/pad / split-K at small M)"
        if "fp8" not in low and (
            "bfloat16" in low or "bf16" in low or "wvsplitk" in low or "fused_wuk" in low or "fused_wuv" in low
        ):
            return "BF16 GEMM/BMM (skinny/fused tile / split-K / fuse with neighbouring op)"
        if "xdl_cshuffle" in low or "kernel_gemm" in low:
            return "FP8 GEMM, default kernel (try tuned or pre-shuffled block-scale kernels)"
        return "FP8 GEMM (tune for this shape / pre-shuffled weights)"
    if re.search(r"b_?preshuffle", low):
        return "pre-shuffled GEMM (check tile and split-K for this shape)"
    if "cijk" in low:
        return "BF16 GEMM/BMM (fuse with neighbouring RoPE/quant/pad / split-K at small M)"
    if "fp8" not in low and (
        "wvsplitk" in low or "fused_wuk" in low or "fused_wuv" in low
        or "_se_gu_splitk" in low or "_se_down_fused_add" in low or "_router_gemm" in low
        or "splitk_gemm" in low or "kernel_gemm" in low or "xdl_cshuffle" in low
    ):
        return "BF16 GEMM/BMM (skinny/fused tile / split-K / fuse with neighbouring op)"
    if "act_and_mul" in low or "swiglu" in low:
        return "activation (SiLU-and-mul; fuse into adjacent GEMM or MoE)"
    if "memcpy" in low or "memset" in low or "copybuffer" in low or "fillbuffer" in low:
        return "host/device memcpy/memset (eliminate sync copy / overlap on copy stream)"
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


def _load_trace_doc(path: Path) -> tuple[dict, list[dict]]:
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
    except Exception as e:
        msg = str(e).splitlines()[0] if str(e) else type(e).__name__
        raise core.ServedfloorError(f"failed to parse trace {path}: {msg}") from None
    if isinstance(data, dict) and isinstance(data.get("traceEvents"), list):
        return data, data["traceEvents"]
    if isinstance(data, list):
        return {}, data
    raise core.ServedfloorError(f"{path}: expected JSON with 'traceEvents' list")


def _load_trace_events(path: Path) -> list[dict]:
    return _load_trace_doc(path)[1]


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ivs = sorted(intervals)
    merged: list[tuple[float, float]] = [ivs[0]]
    for s, e in ivs[1:]:
        ls, le = merged[-1]
        if s <= le:
            if e > le:
                merged[-1] = (ls, e)
        else:
            merged.append((s, e))
    return merged


def _union_duration_us(intervals: list[tuple[float, float]]) -> float:
    """Total busy GPU time covered by possibly overlapping (start, end) intervals."""
    return sum(e - s for s, e in _merge_intervals(intervals))


def _intervals_intersection(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sorted disjoint intersection intervals between two sorted disjoint interval lists."""
    i = j = 0
    out: list[tuple[float, float]] = []
    na, nb = len(a), len(b)
    while i < na and j < nb:
        s = a[i][0] if a[i][0] > b[j][0] else b[j][0]
        e = a[i][1] if a[i][1] < b[j][1] else b[j][1]
        if e > s:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _intervals_overlap_us(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    """Total overlap duration between two sorted disjoint interval lists."""
    return sum(e - s for s, e in _intervals_intersection(a, b))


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
                         classify: Callable[[str], str] = classify_kernel,
                         include_memops: bool = False, phase: str = "decode",
                         ts_offset_us: float = 0.0) -> dict:
    """Isolate pure-decode steps (or prefill bursts when `phase='prefill'`) from one rank's Kineto events.

    Returns dict with `steps` (each containing target/draft/eager kernel buckets, host gaps, in-graph bubble,
    per-kernel-family sums/counts, per-call timestamps for cross-rank overlap, and multi-stream overlap stats),
    `prefill_chunks_dropped`, `contaminated_steps_dropped`, `memops_included`, and `mode`.
    """
    if phase not in ("decode", "prefill"):
        raise core.ServedfloorError(f"--phase must be 'decode' or 'prefill' (got {phase!r})")
    if not isinstance(events, list):
        raise core.ServedfloorError(f"trace events must be a list, got {type(events).__name__}")
    valid_cats = ("kernel", "gpu_kernel", "gpu_memcpy", "gpu_memset") if include_memops else ("kernel", "gpu_kernel")
    rt_name: dict[int | float | str, str] = {}
    kernels: list[dict] = []
    memops_count = 0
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
        elif cat in valid_cats:
            ph = e.get("ph", "X")
            if not isinstance(ph, str) or ph != "X":
                continue
            name = e.get("name")
            dur = e.get("dur")
            ts = e.get("ts")
            if not (isinstance(name, str) and core._is_finite(dur) and core._is_finite(ts)):
                continue
            ts_f, dur_f = float(ts) + ts_offset_us, float(dur)
            if dur_f <= 0 or not math.isfinite(ts_f + dur_f):
                continue
            args = e.get("args") if isinstance(e.get("args"), dict) else {}
            stream = args.get("stream")
            if stream is None:
                stream = e.get("tid", 0)
            if cat in ("gpu_memcpy", "gpu_memset"):
                memops_count += 1
            kernels.append({
                "ts": ts_f, "dur": dur_f, "end": ts_f + dur_f,
                "name": name, "corr": _corr_key(args), "stream": stream,
            })

    if not kernels:
        return {"mode": "empty", "steps": [], "prefill_chunks_dropped": 0,
                "contaminated_steps_dropped": 0, "memops_included": 0}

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
        t1 = max(x["end"] for x in all_ks)
        span_us = t1 - t0
        busy_us = _union_duration_us([(x["ts"], x["end"]) for x in all_ks])

        # Separate in-graph bubble (idle time inside captured graph replays) from inter-launch host gap.
        in_graph_bubble_us = 0.0
        for g0, g1, gks in graph_launches:
            g_busy = _union_duration_us([(x["ts"], x["end"]) for x in gks])
            in_graph_bubble_us += max(0.0, (g1 - g0) - g_busy)
        total_idle_us = max(0.0, span_us - busy_us)
        host_gap_us = max(0.0, total_idle_us - in_graph_bubble_us)
        kernel_sum_us = sum(x["dur"] for x in all_ks)
        multi_stream_overlap_us = max(0.0, kernel_sum_us - busy_us)
        if not all(math.isfinite(x) for x in (span_us, busy_us, in_graph_bubble_us, host_gap_us, kernel_sum_us)):
            raise core.ServedfloorError("trace timestamps or durations overflow finite floating-point arithmetic")

        by_family: dict[str, dict] = {}
        split_families: dict[tuple[bool, str], dict] = {}
        by_class: dict[str, dict] = defaultdict(lambda: {"us": 0.0, "calls": 0})
        by_stream_ivs: dict[str, list[tuple[float, float]]] = defaultdict(list)
        by_stream_calls: dict[str, int] = defaultdict(int)
        by_stream_cls_us: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        by_cls_stream_ivs: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)

        draft_us = sum(x["dur"] for dg in draft_gs for x in dg)
        draft_calls = sum(len(dg) for dg in draft_gs)
        draft_set = {id(x) for dg in draft_gs for x in dg}
        for k in all_ks:
            norm = normalize_kernel_name(k["name"])
            cls = classify(k["name"])
            is_draft = id(k) in draft_set
            c_key = "draft" if is_draft else cls
            rec = by_family.get(norm)
            if rec is None:
                rec = {"class": cls, "us": 0.0, "calls": 0, "draft_us": 0.0, "draft_calls": 0, "raw_name": k["name"]}
                by_family[norm] = rec
            rec["us"] += k["dur"]
            rec["calls"] += 1
            if is_draft:
                rec["draft_us"] += k["dur"]
                rec["draft_calls"] += 1

            skey = (is_draft, norm)
            srec = split_families.get(skey)
            if srec is None:
                srec = {"class": cls, "bucket": c_key, "us": 0.0, "calls": 0, "raw_name": k["name"], "calls_iv": []}
                split_families[skey] = srec
            srec["us"] += k["dur"]
            srec["calls"] += 1
            srec["calls_iv"].append((k["ts"], k["end"], k["dur"]))

            by_class[c_key]["us"] += k["dur"]
            by_class[c_key]["calls"] += 1

            st_id = str(k.get("stream", 0))
            iv = (k["ts"], k["end"])
            by_stream_ivs[st_id].append(iv)
            by_stream_calls[st_id] += 1
            by_stream_cls_us[st_id][c_key] += k["dur"]
            by_cls_stream_ivs[(c_key, st_id)].append(iv)

        stream_info: dict[str, dict] = {}
        cls_overlap_ms: dict[str, float] = {}
        stream_ids = sorted(by_stream_ivs)
        if len(stream_ids) >= 2:
            merged_by_s = {s: _merge_intervals(by_stream_ivs[s]) for s in stream_ids}
            other_by_s: dict[str, list[tuple[float, float]]] = {}
            for s in stream_ids:
                others = [iv for os_id in stream_ids if os_id != s for iv in merged_by_s[os_id]]
                other_by_s[s] = _merge_intervals(others)
                s_busy = sum(e - st for st, e in merged_by_s[s])
                s_ov = _intervals_overlap_us(merged_by_s[s], other_by_s[s])
                top_cls = sorted(by_stream_cls_us[s].items(), key=lambda kv: -kv[1])
                stream_info[s] = {
                    "calls": by_stream_calls[s],
                    "busy_ms": s_busy / 1e3,
                    "overlap_ms": s_ov / 1e3,
                    "classes": {ck: round(us / 1e3, 3) for ck, us in top_cls},
                }
            for ck in by_class:
                # Union of per-stream intersections guarantees self-overlap of the same class across
                # two streams is counted once (never 2x) and class_overlap_ms[ck] <= multi_stream_overlap_ms.
                ov_ivs: list[tuple[float, float]] = []
                for s in stream_ids:
                    c_ivs = by_cls_stream_ivs.get((ck, s))
                    if c_ivs:
                        ov_ivs.extend(_intervals_intersection(_merge_intervals(c_ivs), other_by_s[s]))
                ov_us = _union_duration_us(ov_ivs)
                if ov_us > 0:
                    cls_overlap_ms[ck] = ov_us / 1e3
        elif len(stream_ids) == 1:
            s = stream_ids[0]
            top_cls = sorted(by_stream_cls_us[s].items(), key=lambda kv: -kv[1])
            stream_info[s] = {
                "calls": by_stream_calls[s],
                "busy_ms": busy_us / 1e3,
                "overlap_ms": 0.0,
                "classes": {ck: round(us / 1e3, 3) for ck, us in top_cls},
            }

        return {
            "t0": t0, "t1": t1,
            "span_ms": span_us / 1e3,
            "busy_ms": busy_us / 1e3,
            "kernel_sum_ms": kernel_sum_us / 1e3,
            "multi_stream_overlap_ms": multi_stream_overlap_us / 1e3,
            "streams": stream_info,
            "class_overlap_ms": cls_overlap_ms,
            "target_graph_ms": sum(x["dur"] for x in target_ks) / 1e3,
            "draft_graph_ms": draft_us / 1e3,
            "draft_calls": draft_calls,
            "draft_graphs": len(draft_gs),
            "eager_glue_ms": sum(x["dur"] for x in glue_ks) / 1e3,
            "in_graph_bubble_ms": in_graph_bubble_us / 1e3,
            "host_gap_ms": host_gap_us / 1e3,
            "total_kernels": len(all_ks),
            "families": by_family,
            "split_families": split_families,
            "classes": dict(by_class),
        }

    steps: list[dict] = []
    contaminated = 0
    if phase == "prefill":
        # Extract prefill chunks: handle (1) hybrid eager + piecewise-graph prefill (e.g. SWA bounded replay
        # where L0..19 run eager and L20..39 run small piecewise graphs, and Kineto may insert 5-35 ms host
        # pauses inside one rank's eager segment), (2) eager prefill bursts embedded in decode traces, and
        # (3) pure eager prefill traces.
        runs: list[dict] = []
        for k in kernels:
            corr = k["corr"]
            is_g = corr is not None and "GraphLaunch" in rt_name.get(corr, "")
            if is_g:
                if runs and runs[-1]["is_graph"] and runs[-1]["corr"] == corr:
                    runs[-1]["kernels"].append(k)
                    runs[-1]["t1"] = max(runs[-1]["t1"], k["end"])
                    runs[-1]["sum_us"] += k["dur"]
                else:
                    runs.append({"is_graph": True, "corr": corr, "t0": k["ts"], "t1": k["end"],
                                 "sum_us": k["dur"], "kernels": [k]})
            else:
                # Merge consecutive eager kernels unless separated by a >100 ms inter-chunk idle gap.
                if runs and not runs[-1]["is_graph"] and (k["ts"] - runs[-1]["t1"]) <= 100_000.0:
                    runs[-1]["kernels"].append(k)
                    runs[-1]["t1"] = max(runs[-1]["t1"], k["end"])
                    runs[-1]["sum_us"] += k["dur"]
                else:
                    runs.append({"is_graph": False, "corr": None, "t0": k["ts"], "t1": k["end"],
                                 "sum_us": k["dur"], "kernels": [k]})

        max_g_n = max((len(r["kernels"]) for r in runs if r["is_graph"]), default=0)
        piecewise_only = bool(graph_groups) and max_g_n < prefill_min_kernels
        big_eager_idxs = [
            i for i, r in enumerate(runs)
            if not r["is_graph"] and (
                (r["sum_us"] / 1e3 >= prefill_min_ms and len(r["kernels"]) >= prefill_min_kernels)
                or r["sum_us"] / 1e3 >= 50.0
            )
        ]
        if big_eager_idxs:
            for bi, start_i in enumerate(big_eager_idxs):
                end_i = big_eager_idxs[bi + 1] if bi + 1 < len(big_eager_idxs) else len(runs)
                if piecewise_only:
                    chunk_ks: list[dict] = []
                    launches: list[tuple[float, float, list[dict]]] = []
                    for r in runs[start_i:end_i]:
                        chunk_ks.extend(r["kernels"])
                        if r["is_graph"]:
                            launches.append((r["t0"], r["t1"], r["kernels"]))
                    steps.append(_summarize_step(chunk_ks, [], [], launches))
                else:
                    steps.append(_summarize_step(runs[start_i]["kernels"], [], [], []))
        else:
            chosen = prefill_bursts if prefill_bursts else eager_bursts
            for b in chosen:
                steps.append(_summarize_step(b["kernels"], [], [], []))
        mode = "prefill"
        prefill_dropped = 0
    elif graph_groups:
        g_list = []
        for ks in graph_groups.values():
            ks.sort(key=lambda x: x["ts"])
            g_list.append((ks[0]["ts"], max(x["end"] for x in ks), len(ks), ks))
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
        prefill_dropped = len(prefill_bursts)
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
        prefill_dropped = len(prefill_bursts)

    if max_steps is not None and len(steps) > max_steps:
        steps = steps[:max_steps]
    return {
        "mode": mode,
        "steps": steps,
        "prefill_chunks_dropped": prefill_dropped,
        "contaminated_steps_dropped": contaminated,
        "memops_included": memops_count,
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


def _implied_activation_rate(model: core.Model, device: dict, tp: int, run: dict, est_ms: float, meas_ms: float) -> dict | None:
    """The rate the small kernels moved the spec's `[activations]` bytes at in a profiled prefill (GB/s), the record a
    device profile needs as `activation_gbps`: servedfloor-collect does not measure it, since it takes the engine's own
    fused kernels. None without declared bytes, with replay (not every layer runs every token), or when launches, not
    bytes, set the class's time."""
    act = model.spec.get("activations", {})
    per_tok = float(act.get("bytes_per_token_layer", 0)) + float(act.get("sharded_bytes_per_token_layer", 0)) / tp
    nbytes = per_tok * run["new"] * int(model.spec["layers"]["target"])
    if nbytes <= 0 or "replay_trimmed_chunks" in run:
        return None
    priced = float(device.get("activation_gbps") or core._read_gbps_for_op(device, "stream"))
    moved_ms = meas_ms - (est_ms - nbytes / (priced * 1e6))  # less the launches and sampling priced beside the bytes
    if est_ms < nbytes / (priced * 1e6) * 0.999 or moved_ms < 0.5 * meas_ms or moved_ms <= 0:
        return None
    return {"gb": round(nbytes / 1e9, 3), "gbps": round(nbytes / (moved_ms * 1e6), 1), "priced_gbps": round(priced, 1),
            "in_profile": bool(device.get("activation_gbps"))}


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


def _class_roofline_ms(model: core.Model, device: dict, res: dict, *, tp: int, ep: int, batch: int,
                       rows: int | float) -> dict[str, float]:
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


def _align_steps_across_ranks(usable: list[dict]) -> list[list[dict]]:
    """Return list of per-step rank step dicts aligned across all usable ranks.

    Uses direct ordinal pairing when step 0 overlaps across all ranks or when no steps overlap in wall time
    (e.g. single-rank or synthetic traces without shared clocks). When ranks share a clock epoch but capture
    windows started at staggered steps, matches steps whose [t0, t1] execution windows overlap across every rank.
    """
    n_ranks = len(usable)
    n_min = min(len(r["steps"]) for r in usable)
    if n_ranks < 2 or n_min == 0:
        return [[r["steps"][si] for r in usable] for si in range(n_min)]

    def _overlaps_all(sts: list[dict]) -> bool:
        return min(s["t1"] for s in sts) > max(s["t0"] for s in sts)

    if _overlaps_all([r["steps"][0] for r in usable]):
        return [[r["steps"][si] for r in usable] for si in range(n_min)]

    # Check if timestamps share a window at all; if so, match overlapping steps across ranks.
    anchor_idx = min(range(n_ranks), key=lambda i: len(usable[i]["steps"]))
    cursors = [0] * n_ranks
    aligned: list[list[dict]] = []
    for ast in usable[anchor_idx]["steps"]:
        matched: list[dict | None] = [None] * n_ranks
        matched[anchor_idx] = ast
        ok = True
        for ri in range(n_ranks):
            if ri == anchor_idx:
                continue
            slist = usable[ri]["steps"]
            cur = cursors[ri]
            best_j = None
            best_ov = 0.0
            while cur < len(slist):
                cand = slist[cur]
                if cand["t1"] <= ast["t0"]:
                    cur += 1
                    continue
                if cand["t0"] >= ast["t1"]:
                    break
                ov = min(cand["t1"], ast["t1"]) - max(cand["t0"], ast["t0"])
                if ov > best_ov:
                    best_ov = ov
                    best_j = cur
                cur += 1
            if best_j is None:
                ok = False
                break
            matched[ri] = slist[best_j]
        if ok:
            for ri, st in enumerate(matched):
                if ri != anchor_idx:
                    slist = usable[ri]["steps"]
                    while cursors[ri] < len(slist) and slist[cursors[ri]] is not st:
                        cursors[ri] += 1
                    cursors[ri] += 1
            aligned.append(matched)  # type: ignore[arg-type]
    if aligned:
        return aligned
    return [[r["steps"][si] for r in usable] for si in range(n_min)]


def _align_calls_across_ranks(
    call_lists: list[list[tuple[float, float, float]]],
    max_end_spread_us: float = 1000.0,
) -> list[list[tuple[float, float, float]]]:
    """Align per-call (ts, end, dur) tuples of one kernel family within one step across ranks.

    Uses direct 1-to-1 ordinal pairing when all ranks have the exact same non-zero call count.
    When counts differ slightly (e.g. an extra boundary eager glue call on one rank), matches
    overlapping calls monotonically across ranks (preferring coherent barrier exits <= max_end_spread_us).
    """
    n_ranks = len(call_lists)
    if n_ranks < 2 or any(not cl for cl in call_lists):
        return []
    lens = [len(cl) for cl in call_lists]
    if len(set(lens)) == 1:
        return [[cl[ci] for cl in call_lists] for ci in range(lens[0])]

    anchor_idx = min(range(n_ranks), key=lambda i: lens[i])
    cursors = [0] * n_ranks
    aligned: list[list[tuple[float, float, float]]] = []
    for ac in call_lists[anchor_idx]:
        ats, aend, _ = ac
        matched: list[tuple[float, float, float] | None] = [None] * n_ranks
        matched[anchor_idx] = ac
        ok = True
        for ri in range(n_ranks):
            if ri == anchor_idx:
                continue
            cl = call_lists[ri]
            cur = cursors[ri]
            best_j = None
            best_key = (1, math.inf)
            while cur < len(cl):
                cts, cend, _ = cl[cur]
                if cend < ats:
                    cur += 1
                    continue
                if cts > aend:
                    break
                end_diff = abs(cend - aend)
                ov = min(cend, aend) - max(cts, ats)
                if end_diff <= max_end_spread_us:
                    cand_key = (0, end_diff)
                elif ov > 0.0:
                    cand_key = (1, -ov)
                else:
                    cur += 1
                    continue
                if cand_key < best_key:
                    best_key = cand_key
                    best_j = cur
                cur += 1
            if best_j is None:
                ok = False
                break
            matched[ri] = cl[best_j]
        if ok:
            for ri, item in enumerate(matched):
                if ri != anchor_idx:
                    cl = call_lists[ri]
                    while cursors[ri] < len(cl) and cl[cursors[ri]] is not item:
                        cursors[ri] += 1
                    cursors[ri] += 1
            aligned.append(matched)  # type: ignore[arg-type]
    return aligned


def diagnose_traces(
    trace_paths: list[Path],
    *,
    model: core.Model | None = None,
    device: dict | None = None,
    tp: int = 8,
    ep: int = 1,
    batch: int = 1,
    ctx: int = 8192,
    rows: int | float = 6,
    tokens: float | None = None,
    expert_touch: float | None = None,
    rank_touch: float | None = None,
    pmc_path: Path | None = None,
    rules_path: Path | None = None,
    top_n: int = 15,
    max_steps: int | None = None,
    unprofiled_ms: float | None = None,
    include_memops: bool = False,
    phase: str = "decode",
    prefill: dict | None = None,
) -> dict:
    """Analyze multi-rank Kineto traces and produce a ranked hardware-roofline & kernel-floor bottleneck report.

    `prefill` (phase "prefill" only) describes one burst for the model comparison, as prefill_run arguments: `new` and
    optionally `cached`, `chunk`, `q_split`, `replay`, `indexer_tables`."""
    if not core._is_int(top_n) or top_n < 0:
        raise core.ServedfloorError(f"--top must be an integer >= 0 (got {top_n!r})")
    if max_steps is not None and (not core._is_int(max_steps) or max_steps < 1):
        raise core.ServedfloorError(f"--max-steps must be an integer >= 1 (got {max_steps!r})")
    if unprofiled_ms is not None and (not core._is_finite(unprofiled_ms) or unprofiled_ms <= 0):
        raise core.ServedfloorError(f"--unprofiled-ms must be finite and > 0 (got {unprofiled_ms!r})")
    if phase not in ("decode", "prefill"):
        raise core.ServedfloorError(f"--phase must be 'decode' or 'prefill' (got {phase!r})")
    if prefill is not None and phase != "prefill":
        raise core.ServedfloorError("--new describes a prefill burst; use it with --phase prefill")
    core._need_positive(batch=batch)
    if tokens is not None:
        core._need_pos_finite(tokens=tokens)
        eff_rows_f = float(tokens) / batch
        if eff_rows_f < 1.0:
            raise core.ServedfloorError(f"--tokens ({tokens:g}) must be >= --batch ({batch})")
    else:
        if not core._is_finite(rows) or rows < 1:
            raise core.ServedfloorError(f"--rows must be >= 1 (got {rows!r})")
        eff_rows_f = float(rows)
    eff_rows: int | float = int(eff_rows_f) if eff_rows_f.is_integer() else round(eff_rows_f, 4)

    classify = load_diagnose_rules(rules_path, model=model, phase=phase)
    ranked_files = discover_rank_traces(trace_paths)
    pmc_map = load_pmc_summary(pmc_path) if pmc_path else {}

    loaded_docs: list[tuple[int, Path, dict, list[dict]]] = []
    for rid, path in ranked_files:
        doc, events = _load_trace_doc(path)
        loaded_docs.append((rid, path, doc, events))
    bases = [d.get("baseTimeNanoseconds") for _, _, d, _ in loaded_docs if core._is_int(d.get("baseTimeNanoseconds"))]
    ref_base = min(bases) if len(set(bases)) > 1 else None

    per_rank: list[dict] = []
    for rid, path, doc, events in loaded_docs:
        bns = doc.get("baseTimeNanoseconds")
        off_us = ((bns - ref_base) / 1e3) if (ref_base is not None and core._is_int(bns)) else 0.0
        ext = extract_decode_steps(
            events, max_steps=max_steps, classify=classify,
            include_memops=include_memops, phase=phase, ts_offset_us=off_us,
        )
        per_rank.append({"rank": rid, "file": path.name, **ext})

    usable = [r for r in per_rank if r["steps"]]
    if not usable:
        what = "prefill bursts" if phase == "prefill" else "pure-decode steps"
        raise core.ServedfloorError(f"no {what} found in the supplied trace(s)")

    n_ranks = len(usable)
    aligned_steps = _align_steps_across_ranks(usable)
    n_steps = len(aligned_steps)
    prefill_dropped = max(r["prefill_chunks_dropped"] for r in per_rank)
    contaminated_dropped = max(r["contaminated_steps_dropped"] for r in per_rank)
    memops_included = sum(r.get("memops_included", 0) for r in usable)

    # Collect all (is_draft, norm) entries across aligned steps so target and draft are strictly separated.
    all_split_keys: set[tuple[bool, str]] = set()
    split_class: dict[tuple[bool, str], str] = {}
    split_raw_name: dict[tuple[bool, str], str] = {}
    for st_group in aligned_steps:
        for st in st_group:
            for skey, info in st["split_families"].items():
                all_split_keys.add(skey)
                split_class[skey] = info["class"]
                split_raw_name.setdefault(skey, info["raw_name"])

    # Per-call cross-rank overlap intersection (P0-1) with strict target/draft separation (P0-2).
    split_stats: dict[tuple[bool, str], dict] = {}
    split_step_eff: dict[tuple[bool, str], list[float]] = {}
    split_step_skew: dict[tuple[bool, str], list[float]] = {}
    target_comm_has_calls = False
    target_comm_coherent = True

    # First pass collects per-family metrics; second pass resolves non-comm sync-skew so real compute
    # imbalance (e.g. EP4 MoE) is never misclassified as fused-sync skew when clocks have coherent barriers.
    raw_split_meta: dict[tuple[bool, str], dict] = {}
    for skey in sorted(all_split_keys):
        is_draft, fn = skey
        cls = split_class[skey]
        min_s, med_s, max_s, rsum_skew_s, calls_s = [], [], [], [], []
        call_eff_s, call_max_s, call_skew_s = [], [], []
        active_idxs: list[int] = []
        aligned_call_steps = 0
        coherent_barrier_steps = 0
        any_coherent_overlap = False

        for si, st_group in enumerate(aligned_steps):
            recs = [st["split_families"].get(skey) for st in st_group]
            durs = [(rec["us"] / 1e3) if rec else 0.0 for rec in recs]
            cnts = [rec["calls"] if rec else 0 for rec in recs]
            if max(cnts) > 0:
                active_idxs.append(si)
            lo, hi = min(durs), max(durs)
            min_s.append(lo)
            med_s.append(statistics.median(durs))
            max_s.append(hi)
            rsum_skew_s.append(hi - lo)
            calls_s.append(statistics.median(cnts))

            med_cnt = statistics.median(cnts)
            active_recs = [rec for rec in recs if rec and rec["calls"] > 0]
            if med_cnt > 0 and len(active_recs) >= 2:
                call_lists = [rec["calls_iv"] for rec in active_recs]
                aligned_calls = _align_calls_across_ranks(call_lists)
                min_cnt = min(rec["calls"] for rec in active_recs)
                lo_active = min(rec["us"] / 1e3 for rec in active_recs)
            else:
                aligned_calls = []
                min_cnt = min(cnts)
                lo_active = lo
            if aligned_calls and len(aligned_calls) * 2 >= max(1, min_cnt):
                aligned_call_steps += 1
                eff_d_list: list[float] = []
                eff_us_sum = 0.0
                max_us_sum = 0.0
                skew_us_sum = 0.0
                skewed_calls = 0
                coherent_skewed_calls = 0
                coherent_ov_calls = 0
                for call_grp in aligned_calls:
                    starts = [c[0] for c in call_grp]
                    ends = [c[1] for c in call_grp]
                    cdurs = [c[2] for c in call_grp]
                    ov = min(ends) - max(starts)
                    end_sp = max(ends) - min(ends)
                    start_sp = max(starts) - min(starts)
                    min_d = min(cdurs)
                    max_d = max(cdurs)
                    if ov > 0.0 and end_sp <= 1000.0:
                        eff_d = ov
                        coherent_ov_calls += 1
                    else:
                        eff_d = min_d
                        if end_sp <= 1000.0:
                            coherent_ov_calls += 1
                    eff_d_list.append(eff_d)
                    eff_us_sum += eff_d
                    max_us_sum += max_d
                    skew_us_sum += max(0.0, max_d - eff_d)
                    if max_d - min_d > 50.0:
                        skewed_calls += 1
                        if end_sp <= 1000.0 and end_sp < 0.35 * max(start_sp, 1.0):
                            coherent_skewed_calls += 1
                # Scale gently if an extra boundary call existed on most ranks (e.g. 41 vs 40).
                if med_cnt > len(aligned_calls) and eff_d_list:
                    eff_us_sum += (med_cnt - len(aligned_calls)) * statistics.median(eff_d_list)
                call_eff_s.append(eff_us_sum / 1e3)
                call_max_s.append(max_us_sum / 1e3)
                call_skew_s.append(skew_us_sum / 1e3)
                if coherent_ov_calls > 0:
                    any_coherent_overlap = True
                if skewed_calls > 0 and coherent_skewed_calls * 2 >= skewed_calls:
                    coherent_barrier_steps += 1
            else:
                call_eff_s.append(lo_active)
                call_max_s.append(hi)
                call_skew_s.append(hi - lo_active)

        act_n = len(active_idxs)
        has_aligned_calls = n_ranks >= 2 and act_n > 0 and aligned_call_steps * 2 >= act_n
        has_coherent_barrier = has_aligned_calls and coherent_barrier_steps > 0
        raw_split_meta[skey] = {
            "min_s": min_s, "med_s": med_s, "max_s": max_s, "rsum_skew_s": rsum_skew_s, "calls_s": calls_s,
            "call_eff_s": call_eff_s, "call_max_s": call_max_s, "call_skew_s": call_skew_s,
            "active_idxs": active_idxs, "has_aligned_calls": has_aligned_calls,
            "has_coherent_barrier": has_coherent_barrier, "any_coherent_overlap": any_coherent_overlap,
        }

    trace_has_coherent_barriers = any(
        split_class[sk] == "comm" and m["has_aligned_calls"] and m["any_coherent_overlap"]
        for sk, m in raw_split_meta.items()
    )

    for skey in sorted(all_split_keys):
        is_draft, fn = skey
        cls = split_class[skey]
        m = raw_split_meta[skey]
        min_s, med_s, max_s, rsum_skew_s, calls_s = m["min_s"], m["med_s"], m["max_s"], m["rsum_skew_s"], m["calls_s"]
        call_eff_s, call_max_s, call_skew_s = m["call_eff_s"], m["call_max_s"], m["call_skew_s"]
        active_idxs = m["active_idxs"]
        has_aligned_calls = m["has_aligned_calls"]
        has_coherent_barrier = m["has_coherent_barrier"]
        any_coherent_overlap = m["any_coherent_overlap"]

        min_ms = statistics.median(min_s)
        med_ms = statistics.median(med_s)
        max_ms = statistics.median(max_s)
        rsum_skew_ms = statistics.median(rsum_skew_s)
        c_eff_ms = statistics.median(call_eff_s)
        c_skew_ms = statistics.median(call_skew_s)
        calls = statistics.median(calls_s)

        # Evaluate sync-skew & alignment over active steps so adaptive-verification kernel variants
        # (e.g. an s24 fused-sync kernel on half the steps and an s28 variant on the other half) are still detected cleanly.
        act_n = len(active_idxs)
        act_min = statistics.median(min_s[i] for i in active_idxs) if act_n else 0.0
        act_max = statistics.median(max_s[i] for i in active_idxs) if act_n else 0.0
        act_rskew = statistics.median(rsum_skew_s[i] for i in active_idxs) if act_n else 0.0
        act_ceff = statistics.median(call_eff_s[i] for i in active_idxs) if act_n else 0.0
        act_cmax = statistics.median(call_max_s[i] for i in active_idxs) if act_n else 0.0
        act_cskew = statistics.median(call_skew_s[i] for i in active_idxs) if act_n else 0.0

        # When multi-rank clocks have coherent barriers, only kernels whose calls actually exit together
        # as a coherent barrier (has_coherent_barrier) are treated as fused-sync kernels; EP MoE or prefill
        # compute imbalance is never misclassified as barrier wait. Unsynchronized synthetic traces fall back
        # to rsum_skewed for non-MoE classes.
        call_skewed = has_coherent_barrier and act_cskew >= 1.0 and act_cmax > 1.35 * max(act_ceff, 1e-6)
        rsum_skewed = (
            not trace_has_coherent_barriers
            and cls != "moe"
            and n_ranks > 1
            and act_rskew >= 1.0
            and act_max > 1.35 * max(act_min, 1e-6)
        )
        is_skewed_sync = (cls == "comm") or call_skewed or rsum_skewed

        if is_skewed_sync:
            step_eff = call_eff_s if has_aligned_calls else min_s
            step_skew = call_skew_s if has_aligned_calls else rsum_skew_s
            deskewed_ms = c_eff_ms if has_aligned_calls else min_ms
            skew_ms = c_skew_ms if has_aligned_calls else rsum_skew_ms
        else:
            step_eff = med_s
            step_skew = rsum_skew_s
            deskewed_ms = med_ms
            skew_ms = rsum_skew_ms

        if not is_draft and cls == "comm" and calls > 0:
            target_comm_has_calls = True
            if n_ranks >= 2 and not (has_aligned_calls and any_coherent_overlap):
                target_comm_coherent = False

        split_step_eff[skey] = step_eff
        split_step_skew[skey] = step_skew
        split_stats[skey] = {
            "kernel": fn,
            "raw_name": split_raw_name[skey],
            "class": cls,
            "bucket": "draft" if is_draft else cls,
            "is_draft": is_draft,
            "calls": round(calls, 1),
            "deskewed_ms": deskewed_ms,
            "min_rank_ms": min_ms,
            "median_rank_ms": med_ms,
            "max_rank_ms": max_ms,
            "rank_skew_ms": skew_ms,
            "is_skewed_sync": is_skewed_sync,
            "per_call_aligned": has_aligned_calls,
            "coherent_overlap": any_coherent_overlap,
        }

    # Combine per-family view (target + draft de-skewed SEPARATELY) for kernel ranking & diff_traces.
    fam_stats: dict[str, dict] = {}
    all_families = sorted({fn for _, fn in all_split_keys})
    for fn in all_families:
        t_rec = split_stats.get((False, fn))
        d_rec = split_stats.get((True, fn))
        ref_rec = t_rec or d_rec
        assert ref_rec is not None
        tgt_ms = t_rec["deskewed_ms"] if t_rec else 0.0
        dr_ms = d_rec["deskewed_ms"] if d_rec else 0.0
        fam_stats[fn] = {
            "kernel": fn,
            "raw_name": ref_rec["raw_name"],
            "class": ref_rec["class"],
            "calls": round((t_rec["calls"] if t_rec else 0.0) + (d_rec["calls"] if d_rec else 0.0), 1),
            "deskewed_ms": tgt_ms + dr_ms,
            "target_ms": tgt_ms,
            "draft_ms": dr_ms,
            "min_rank_ms": (t_rec["min_rank_ms"] if t_rec else 0.0) + (d_rec["min_rank_ms"] if d_rec else 0.0),
            "median_rank_ms": (t_rec["median_rank_ms"] if t_rec else 0.0) + (d_rec["median_rank_ms"] if d_rec else 0.0),
            "max_rank_ms": (t_rec["max_rank_ms"] if t_rec else 0.0) + (d_rec["max_rank_ms"] if d_rec else 0.0),
            "rank_skew_ms": (t_rec["rank_skew_ms"] if t_rec else 0.0) + (d_rec["rank_skew_ms"] if d_rec else 0.0),
            "is_skewed_sync": bool((t_rec and t_rec["is_skewed_sync"]) or (d_rec and d_rec["is_skewed_sync"])),
        }

    # Step-level span, host gap, in-graph bubble, and multi-stream overlap across ranks.
    min_host_gap = statistics.median(min(st["host_gap_ms"] for st in sg) for sg in aligned_steps)
    max_host_gap = statistics.median(max(st["host_gap_ms"] for st in sg) for sg in aligned_steps)
    min_bubble = statistics.median(min(st["in_graph_bubble_ms"] for st in sg) for sg in aligned_steps)
    max_bubble = statistics.median(max(st["in_graph_bubble_ms"] for st in sg) for sg in aligned_steps)
    raw_span_min = statistics.median(min(st["span_ms"] for st in sg) for sg in aligned_steps)
    raw_span_max = statistics.median(max(st["span_ms"] for st in sg) for sg in aligned_steps)
    raw_kern_min = statistics.median(min(st["kernel_sum_ms"] for st in sg) for sg in aligned_steps)
    raw_kern_max = statistics.median(max(st["kernel_sum_ms"] for st in sg) for sg in aligned_steps)
    multi_stream_overlap_ms = statistics.median(
        statistics.median(st["multi_stream_overlap_ms"] for st in sg) for sg in aligned_steps
    )

    # Per-class de-skewed totals: per step, median over ranks of non-sync kernels + per-call de-skewed sync kernels.
    # This preserves per-step class medians (cannot be overridden by family-median sum) AND guarantees
    # sum(cls_meas) == deskewed_kernel_ms and wire_comm_ms == target comm.
    cls_meas: dict[str, dict] = {}
    cls_deskewed_raw: dict[str, float] = {}
    class_keys = ("moe", "gemm", "attention", "comm", "other", "draft")
    for ck in class_keys:
        bucket_keys = [sk for sk, st in split_stats.items() if st["bucket"] == ck]
        sync_keys = [sk for sk in bucket_keys if split_stats[sk]["is_skewed_sync"]]
        nonsync_keys = [sk for sk in bucket_keys if not split_stats[sk]["is_skewed_sync"]]

        step_deskew, step_min, step_max, step_skew, cnt_c = [], [], [], [], []
        for si, sg in enumerate(aligned_steps):
            raw_vals = [st["classes"].get(ck, {}).get("us", 0.0) / 1e3 for st in sg]
            cnts = [st["classes"].get(ck, {}).get("calls", 0) for st in sg]
            nonsync_rank = [
                sum((st["split_families"].get(sk, {}).get("us", 0.0) / 1e3) for sk in nonsync_keys)
                for st in sg
            ]
            ns_med = statistics.median(nonsync_rank) if nonsync_keys else 0.0
            ns_skew = (max(nonsync_rank) - min(nonsync_rank)) if nonsync_keys else 0.0
            sync_eff = sum(split_step_eff[sk][si] for sk in sync_keys)
            sync_sk = sum(split_step_skew[sk][si] for sk in sync_keys)
            step_deskew.append(ns_med + sync_eff)
            step_min.append(min(raw_vals))
            step_max.append(max(raw_vals))
            step_skew.append(ns_skew + sync_sk)
            cnt_c.append(statistics.median(cnts))

        dm_raw = statistics.median(step_deskew) if step_deskew else 0.0
        lo = statistics.median(step_min) if step_min else 0.0
        hi = statistics.median(step_max) if step_max else 0.0
        sk_ms = statistics.median(step_skew) if step_skew else 0.0
        cls_deskewed_raw[ck] = dm_raw
        cls_meas[ck] = {
            "calls": round(statistics.median(cnt_c), 1) if cnt_c else 0.0,
            "deskewed_ms": round(dm_raw, 3),
            "min_rank_ms": round(lo, 3),
            "max_rank_ms": round(hi, 3),
            "skew_ms": round(sk_ms, 3),
        }

    # P0-2: strict target/draft separation -> wire_comm_ms == target comm, sum(cls_meas) == deskewed_kernel_ms.
    wire_comm_ms = cls_deskewed_raw["comm"]
    draft_comm_keys = [sk for sk, v in split_stats.items() if sk[0] and v["class"] == "comm"]
    draft_wire_comm_ms = (
        statistics.median(sum(split_step_eff[sk][si] for sk in draft_comm_keys) for si in range(n_steps))
        if draft_comm_keys and n_steps else 0.0
    )
    comm_skew_ms = sum(
        v["rank_skew_ms"] for (is_dr, _), v in split_stats.items() if not is_dr and v["class"] == "comm"
    )
    sync_other_skew_ms = sum(
        v["rank_skew_ms"] for (is_dr, _), v in split_stats.items()
        if (is_dr or v["class"] != "comm") and v["is_skewed_sync"]
    )
    deskewed_kernel_ms = sum(cls_deskewed_raw.values())
    deskewed_step_ms = deskewed_kernel_ms + min_host_gap + min_bubble
    if not math.isfinite(deskewed_step_ms):
        raise core.ServedfloorError("trace step duration overflowed finite floating-point arithmetic")

    # P1-9: aggregate multi-stream concurrency & critical-path wall union.
    # Different ranks can assign different raw HIP stream IDs (e.g. rank 3 using '2' while rank 0 uses '6');
    # when raw stream ID sets diverge across ranks, align by per-rank activity order (primary, aux-1, ...).
    rank_stream_sets = [
        frozenset(st.get("streams", {}).keys())
        for sg in aligned_steps for st in sg if st.get("streams")
    ]
    same_stream_ids = len(set(rank_stream_sets)) <= 1
    per_stream_rows: list[dict] = []
    if same_stream_ids:
        stream_keys = sorted(rank_stream_sets[0]) if rank_stream_sets else []
        for sid in stream_keys:
            s_calls = statistics.median(
                statistics.median(st.get("streams", {}).get(sid, {}).get("calls", 0) for st in sg)
                for sg in aligned_steps
            )
            if s_calls <= 0:
                continue
            s_busy = statistics.median(
                statistics.median(st.get("streams", {}).get(sid, {}).get("busy_ms", 0.0) for st in sg)
                for sg in aligned_steps
            )
            s_ov = statistics.median(
                statistics.median(st.get("streams", {}).get(sid, {}).get("overlap_ms", 0.0) for st in sg)
                for sg in aligned_steps
            )
            cls_acc: dict[str, list[float]] = defaultdict(list)
            for sg in aligned_steps:
                for st in sg:
                    for ck, val in st.get("streams", {}).get(sid, {}).get("classes", {}).items():
                        cls_acc[ck].append(val)
            top_cls = sorted(((ck, round(statistics.median(vs), 3)) for ck, vs in cls_acc.items()), key=lambda kv: -kv[1])
            per_stream_rows.append({
                "stream": sid,
                "calls": round(s_calls, 1),
                "busy_ms": round(s_busy, 3),
                "overlap_ms": round(s_ov, 3),
                "overlap_pct": round(100.0 * s_ov / s_busy, 1) if s_busy > 1e-6 else 0.0,
                "classes": dict(top_cls),
            })
    else:
        max_slots = max((len(st.get("streams", {})) for sg in aligned_steps for st in sg), default=0)
        ordered_by_st: list[list[list[tuple[str, dict]]]] = [
            [sorted(st.get("streams", {}).items(), key=lambda kv: (-kv[1]["calls"], -kv[1]["busy_ms"], kv[0])) for st in sg]
            for sg in aligned_steps
        ]
        for slot in range(max_slots):
            s_calls = statistics.median(
                statistics.median(ord_s[slot][1]["calls"] if slot < len(ord_s) else 0 for ord_s in sg_ord)
                for sg_ord in ordered_by_st
            )
            if s_calls <= 0:
                continue
            s_busy = statistics.median(
                statistics.median(ord_s[slot][1]["busy_ms"] if slot < len(ord_s) else 0.0 for ord_s in sg_ord)
                for sg_ord in ordered_by_st
            )
            s_ov = statistics.median(
                statistics.median(ord_s[slot][1]["overlap_ms"] if slot < len(ord_s) else 0.0 for ord_s in sg_ord)
                for sg_ord in ordered_by_st
            )
            cls_acc = defaultdict(list)
            for sg_ord in ordered_by_st:
                for ord_s in sg_ord:
                    if slot < len(ord_s):
                        for ck, val in ord_s[slot][1].get("classes", {}).items():
                            cls_acc[ck].append(val)
            top_cls = sorted(((ck, round(statistics.median(vs), 3)) for ck, vs in cls_acc.items()), key=lambda kv: -kv[1])
            lbl = "primary" if slot == 0 else f"aux-{slot}"
            per_stream_rows.append({
                "stream": lbl,
                "calls": round(s_calls, 1),
                "busy_ms": round(s_busy, 3),
                "overlap_ms": round(s_ov, 3),
                "overlap_pct": round(100.0 * s_ov / s_busy, 1) if s_busy > 1e-6 else 0.0,
                "classes": dict(top_cls),
            })
    streams_active = len(per_stream_rows)
    per_class_overlap: dict[str, dict] = {}
    high_overlap_classes: list[dict] = []
    for ck in class_keys:
        ov_vals = [
            statistics.median(st.get("class_overlap_ms", {}).get(ck, 0.0) for st in sg)
            for sg in aligned_steps
        ]
        c_ov = statistics.median(ov_vals) if ov_vals else 0.0
        c_ov = min(c_ov, multi_stream_overlap_ms)
        c_tot = cls_deskewed_raw[ck]
        if c_ov > 0.005 and c_tot > 0.005:
            pct = min(100.0, 100.0 * c_ov / c_tot)
            rec = {"overlap_ms": round(c_ov, 3), "overlap_pct": round(pct, 1)}
            per_class_overlap[ck] = rec
            if c_ov >= 0.1 and pct >= 15.0:
                high_overlap_classes.append({"class": ck, **rec})
    high_overlap_classes.sort(key=lambda x: -x["overlap_ms"])
    deskewed_wall_union_ms = max(0.0, deskewed_kernel_ms - multi_stream_overlap_ms)
    multi_stream_summary = {
        "streams_active": streams_active,
        "multi_stream_overlap_ms": round(multi_stream_overlap_ms, 3),
        "deskewed_critical_path_ms": round(deskewed_wall_union_ms, 3),
        "overlap_pct_of_kernels": round(100.0 * multi_stream_overlap_ms / deskewed_kernel_ms, 1) if deskewed_kernel_ms > 1e-6 else 0.0,
        "per_stream": per_stream_rows,
        "per_class_overlap": per_class_overlap,
        "high_overlap_classes": high_overlap_classes,
    }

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
    comm_overlap_coherent = (n_ranks < 2) or (not target_comm_has_calls) or target_comm_coherent
    profile_over_unprofiled = (deskewed_step_ms / unprofiled_ms) if unprofiled_ms is not None else None
    profiler_amplified = bool(profile_over_unprofiled is not None and profile_over_unprofiled > 1.5)
    wire_comm_withheld = bool(
        profiler_amplified
        or profiler_dominated
        or (skew_dominated and not comm_overlap_coherent)
    )

    tau = (device.get("kernel_min_us") or 0.0) if device else 0.0
    model_ref = None
    cls_roof: dict[str, float] = {}
    cls_bytes: dict[str, float] = {}
    cls_est: dict[str, float] = {}
    below_floor_classes: set[str] = set()
    if model is not None and device is not None and phase == "decode":
        d_res = core.decode_step(model, device, tp=tp, ep=ep, batch=batch, ctx=ctx, rows=eff_rows,
                                 touch=expert_touch, rank_touch=rank_touch)
        k_est = core.kernel_estimate(model, device, d_res, tp=tp, ep=ep, batch=batch, rows=eff_rows)
        cls_bytes = _class_bytes_per_rank(model, d_res)
        work = _class_work(model, d_res)
        measured = {k: v["tflops"] for k, v in device["gemm_peak_tflops"].items()}
        board, board_source = core._board_reference(device)
        cls_roof = _class_roofline_ms(model, device, d_res, tp=tp, ep=ep, batch=batch, rows=eff_rows)
        cls_est = {k: v["ms"] for k, v in k_est["classes"].items()}
        # A faster kernel does not tell us how many experts the router selected.
        routing = "rank_touch" if rank_touch is not None else "expert_touch" if expert_touch is not None else "uniform"
        # Without graphs the draft pass cannot be told apart: its kernels sit in their own classes, and "draft" reads 0.
        separable = [ck for ck in class_keys if ck != "draft" or any(r["mode"] == "graph" for r in usable)]
        below_floor_classes = {ck for ck in separable if cls_meas[ck]["deskewed_ms"] < cls_roof.get(ck, 0.0)}
        step_ok = (
            not profiler_dominated
            and not profiler_amplified
            and not below_floor_classes
            and deskewed_step_ms >= d_res["roofline_ms"] > 0
        )
        hbm_gbps = float(device.get("hbm_read_gbps") or 0.0)
        tot_bytes = sum(cls_bytes.values())
        achieved_step_gbps = round(tot_bytes / (deskewed_step_ms * 1e6), 1) if step_ok else None
        model_ref = {
            "model": model.spec["name"],
            "gemm_peak_tflops": measured, "board_peak_tflops": board, "board_peak_source": board_source,
            "scenario": model.scenario,
            "device": device["name"],
            "layout": f"TP{tp}/EP{ep}",
            "batch": batch, "rows": eff_rows, "tokens": round(batch * eff_rows, 2), "ctx": ctx,
            "hbm_read_gbps": round(hbm_gbps, 1) if hbm_gbps else None,
            "board_hbm_gbps": device.get("board_hbm_gbps"),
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

    elif model is not None and device is not None and prefill is not None:
        # A burst is a whole prompt: every chunk of it, so the estimate is the run's, summed over its chunks. Class
        # rooflines are left out (prefill attention is bound by FLOPs the class floors do not carry).
        run = core.prefill_run(model, device, tp=tp, ep=ep, **({"chunk": 8192} | prefill))
        cls_est = defaultdict(float)
        for x in run["steps"]:
            for ck, v in x["classes"].items():
                cls_est[ck] += v["ms"]
        trusted = not profiler_dominated and not profiler_amplified
        model_ref = {
            "model": model.spec["name"], "scenario": model.scenario, "device": device["name"], "layout": f"TP{tp}/EP{ep}",
            "new": run["new"], "cached": run["cached"], "chunk": run["chunk"], "chunks": run["chunks"],
            "roofline_ms": round(run["roofline_ms"], 3),
            "roofline_plus_comm_ms": round(run["roofline_plus_comm_ms"], 3),
            "kernel_est_ms": round(run["kernel_est_ms"], 3),
            "roofline_gap": round(deskewed_step_ms / run["roofline_ms"], 2) if trusted else None,
            "measured_to_model": round(deskewed_step_ms / run["kernel_est_ms"], 2) if trusted else None,
            "kernels_to_model": round(deskewed_kernel_ms / run["kernel_est_ms"], 2) if not wire_comm_withheld else None,
            "roofline_eff_pct": None, "below_model_floor": trusted and deskewed_step_ms < run["roofline_ms"],
            "kernel_min_us": tau,
            "activation": _implied_activation_rate(model, device, tp, run, cls_est["other"], cls_meas["other"]["deskewed_ms"]),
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
        ov_rec = per_class_overlap.get(ck)
        class_rows.append({
            "class": ck,
            "calls": m_row["calls"],
            "deskewed_ms": dm,
            "skew_ms": m_row["skew_ms"],
            "overlap_ms": ov_rec["overlap_ms"] if ov_rec else 0.0,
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
    if model_ref is not None and phase == "decode":
        passes = len(d_res["draft_rows"])
        eager_draft = bool(passes) and any(r["mode"] != "graph" for r in usable)
        draft_graphs_all = [st["draft_graphs"] for sg in aligned_steps for st in sg]
        draft_graphs_med = round(statistics.median(draft_graphs_all), 2) if draft_graphs_all else 0.0
        draft_calls_est = float((k_est.get("classes") or {}).get("draft", {}).get("calls", 0.0))
        draft_calls_meas = float(cls_meas["draft"]["calls"])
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
        elif profiler_amplified:
            step_reason = "profiler_amplified"
        elif draft_mismatch or set(work) - {"step"} - covered:
            step_reason = "incomplete_classes"
        step_compute = core._compute_metrics(work.get("step", {}), deskewed_step_ms, measured, board, step_reason)

    # Kernel families ranked by ms above the roofline and kernel launch floor.
    cls_tgt_tot_ms: dict[str, float] = defaultdict(float)
    draft_tot_ms = 0.0
    for v in fam_stats.values():
        cls_tgt_tot_ms[v["class"]] += v["target_ms"]
        draft_tot_ms += v["draft_ms"]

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
        d_ms = v["draft_ms"]
        tgt_ms = v["target_ms"]
        tgt_share = tgt_ms / max(cls_tgt_tot_ms[v["class"]], 1e-9) if tgt_ms > 0 else 0.0
        draft_share = d_ms / max(draft_tot_ms, 1e-9) if d_ms > 0 else 0.0
        est_roof_ms = (
            (cls_roof.get(v["class"], 0.0) * tgt_share + cls_roof.get("draft", 0.0) * draft_share)
            if cls_roof else 0.0
        )
        # An inconsistent class floor cannot be apportioned to individual kernel families.
        below_floor = (tgt_ms > 0 and v["class"] in invalid_shares) or (d_ms > 0 and "draft" in invalid_shares)
        kernel_floor = min_floor_ms if below_floor else max(min_floor_ms, est_roof_ms)
        above_floor_ms = max(0.0, v["deskewed_ms"] - kernel_floor)
        hint = _hint_for_kernel(fn, v["class"], us_each, tau, raw_name=v.get("raw_name"))
        if below_floor:
            hint += " [launch floor only]"
        entry = {
            "kernel": fn,
            "class": v["class"],
            "calls": calls,
            "deskewed_ms": round(v["deskewed_ms"], 3),
            "target_ms": round(tgt_ms, 3),
            "draft_ms": round(d_ms, 3),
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

    # A stalled or amplified replay inflates collectives. Retain their timings for inspection and diff.
    candidates = [k for k in ranked_kernels if not ((profiler_dominated or wire_comm_withheld) and k["class"] == "comm")]

    # Only attribute a gap when the model floors fit the measured classes and wire AR is trusted.
    gap_waterfall = None
    if model_ref is not None and model_ref["roofline_eff_pct"] is not None and not wire_comm_withheld:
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
        "phase": phase,
        "include_memops": include_memops,
        "memops_included": memops_included,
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
            "profiler_amplified": profiler_amplified,
            "unprofiled_ms": round(unprofiled_ms, 3) if unprofiled_ms is not None else None,
            "profile_over_unprofiled": round(profile_over_unprofiled, 3) if profile_over_unprofiled is not None else None,
            "skew_dominated": skew_dominated,
            "comm_overlap_coherent": comm_overlap_coherent,
            "wire_comm_withheld": wire_comm_withheld,
            "raw_span_min_rank_ms": round(raw_span_min, 3),
            "raw_span_max_rank_ms": round(raw_span_max, 3),
            "raw_kernel_sum_min_rank_ms": round(raw_kern_min, 3),
            "raw_kernel_sum_max_rank_ms": round(raw_kern_max, 3),
            "deskewed_kernel_ms": round(deskewed_kernel_ms, 3),
            "multi_stream_overlap_ms": round(multi_stream_overlap_ms, 3),
            "deskewed_critical_path_ms": round(deskewed_wall_union_ms, 3),
            "wire_comm_ms": round(wire_comm_ms, 3),
            "draft_wire_comm_ms": round(draft_wire_comm_ms, 3),
            "comm_rank_skew_ms": round(comm_skew_ms, 3),
            "fused_sync_rank_skew_ms": round(sync_other_skew_ms, 3),
            "min_rank_host_gap_ms": round(min_host_gap, 3),
            "max_rank_host_gap_ms": round(max_host_gap, 3),
            "in_graph_bubble_ms": round(min_bubble, 3),
            "max_rank_in_graph_bubble_ms": round(max_bubble, 3),
            "deskewed_step_ms": round(deskewed_step_ms, 3),
        },
        "multi_stream": multi_stream_summary,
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
    rows: int | float = 6,
    tokens: float | None = None,
    expert_touch: float | None = None,
    rank_touch: float | None = None,
    rules_path: Path | None = None,
    top_n: int = 15,
    max_steps: int | None = None,
    base_unprofiled_ms: float | None = None,
    cand_unprofiled_ms: float | None = None,
    include_memops: bool = False,
    phase: str = "decode",
) -> dict:
    """De-skewed multi-rank A/B waterfall comparing baseline vs candidate Kineto traces."""
    base = diagnose_traces(
        base_paths, model=model, device=device, tp=tp, ep=ep, batch=batch, ctx=ctx, rows=rows, tokens=tokens,
        expert_touch=expert_touch, rank_touch=rank_touch, rules_path=rules_path, top_n=top_n, max_steps=max_steps,
        unprofiled_ms=base_unprofiled_ms, include_memops=include_memops, phase=phase,
    )
    cand = diagnose_traces(
        cand_paths, model=cand_model or model, device=device, tp=tp, ep=ep, batch=batch, ctx=ctx, rows=rows, tokens=tokens,
        expert_touch=expert_touch, rank_touch=rank_touch, rules_path=rules_path, top_n=top_n, max_steps=max_steps,
        unprofiled_ms=cand_unprofiled_ms, include_memops=include_memops, phase=phase,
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
    waiting_share = {"base": bs["waiting_share"], "cand": cs["waiting_share"]}
    profiler_dominated = bs["profiler_dominated"] or cs["profiler_dominated"]
    profiler_amplified = bool(bs.get("profiler_amplified") or cs.get("profiler_amplified"))
    skew_dominated = bool(bs["skew_dominated"] or cs["skew_dominated"])

    base_comp_sum = sum(c["deskewed_ms"] for c in base["classes"]) + bs["min_rank_host_gap_ms"] + bs["in_graph_bubble_ms"]
    cand_comp_sum = sum(c["deskewed_ms"] for c in cand["classes"]) + cs["min_rank_host_gap_ms"] + cs["in_graph_bubble_ms"]
    comp_mismatch = (
        (base_ms > 0 and abs(base_comp_sum - base_ms) / base_ms > 0.01)
        or (cand_ms > 0 and abs(cand_comp_sum - cand_ms) / cand_ms > 0.01)
    )
    withheld_reasons: list[str] = []
    if profiler_dominated:
        withheld_reasons.append("profiler_dominated")
    if profiler_amplified:
        withheld_reasons.append("profiler_amplified")
    if skew_dominated:
        withheld_reasons.append("skew_dominated")
    if comp_mismatch:
        withheld_reasons.append("component_sum_mismatch")
    withheld = bool(withheld_reasons)

    shares = abs(saved_ms) > 1e-6 and not withheld
    if withheld:
        speedup_pct = None
    gap_closed_pct = None
    if not withheld and roof_plus_ar is not None and base_ms > roof_plus_ar and base["gap_waterfall"] and cand["gap_waterfall"]:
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
        if (profiler_dominated or bs.get("wire_comm_withheld") or cs.get("wire_comm_withheld")) and (ck_rec or bk)["class"] == "comm":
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

    base_kern_ms = bs["deskewed_kernel_ms"]
    cand_kern_ms = cs["deskewed_kernel_ms"]
    base_ov_ms = bs.get("multi_stream_overlap_ms", 0.0)
    cand_ov_ms = cs.get("multi_stream_overlap_ms", 0.0)
    base_crit_ms = bs.get("deskewed_critical_path_ms", base_kern_ms)
    cand_crit_ms = cs.get("deskewed_critical_path_ms", cand_kern_ms)
    return {
        "schema": "servedfloor-diff/v1",
        "phase": phase,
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
            "base_kernel_ms": base_kern_ms,
            "cand_kernel_ms": cand_kern_ms,
            "kernel_delta_ms": round(cand_kern_ms - base_kern_ms, 3),
            "base_overlap_ms": base_ov_ms,
            "cand_overlap_ms": cand_ov_ms,
            "base_critical_path_ms": base_crit_ms,
            "cand_critical_path_ms": cand_crit_ms,
            "critical_path_delta_ms": round(cand_crit_ms - base_crit_ms, 3),
            "roofline_plus_comm_ms": roof_plus_ar,
            "gap_closed_pct": gap_closed_pct,
            "waiting_share": {k: round(v, 3) for k, v in waiting_share.items()},
            "profiler_dominated": profiler_dominated,
            "profiler_amplified": profiler_amplified,
            "skew_dominated": skew_dominated,
            "component_sum_mismatch": comp_mismatch,
            "withheld": withheld,
            "withheld_reasons": withheld_reasons,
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
          else "speedup withheld" if s.get("withheld") or s.get("profiler_dominated") else "n/a")
    line = f"  de-skewed step: {s['base_step_ms']:.2f} -> {s['cand_step_ms']:.2f} ms ({s['delta_ms']:+.2f} ms, {sp})"
    if s["roofline_plus_comm_ms"] is not None and s["gap_closed_pct"] is not None:
        line += f" | roofline+AR {s['roofline_plus_comm_ms']:.2f} ms | gap closed {s['gap_closed_pct']:.1f}%"
    print(line)
    if (s.get("profiler_dominated") or s.get("base_overlap_ms", 0.0) >= 0.05
            or s.get("cand_overlap_ms", 0.0) >= 0.05):
        print(f"  kernels: {s['base_kernel_ms']:.2f} -> {s['cand_kernel_ms']:.2f} ms ({s['kernel_delta_ms']:+.2f} ms) | "
              f"critical-path wall union: {s['base_critical_path_ms']:.2f} -> {s['cand_critical_path_ms']:.2f} ms "
              f"({s['critical_path_delta_ms']:+.2f} ms) | overlap: {s['base_overlap_ms']:.2f} -> {s['cand_overlap_ms']:.2f} ms")
    if s.get("withheld"):
        reasons = ", ".join(s.get("withheld_reasons") or [])
        print(f"  warning: A/B waterfall attribution WITHHELD ({reasons}); compare unprofiled step times "
              "and individual non-collective kernel durations only.")
    if s.get("profiler_dominated"):
        w = s["waiting_share"]
        print(f"  note: host gaps and in-graph bubbles are {w['base']:.0%} (base) and {w['cand']:.0%} (cand) of the "
              "de-skewed step, usually a profiler stalling graph replay. Compare kernel durations only. "
              "Collectives include waiting and are excluded from the kernel ranking.")
    if bref:
        print(f"  model: {bref['model']} on {bref['device']} {bref['layout']} B={bref['batch']} rows={bref['rows']} ctx={bref['ctx']}")

    tag = " [WITHHELD — diagnostic only]" if s.get("withheld") else ""
    print(f"\nper-component ablation waterfall (de-skewed ms/step){tag}:")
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


def _floor_advice(report: dict) -> str:
    """What a class below its floor points at: a read rate that is not a limit, or a mismatch with the model."""
    ref = report["model_reference"]
    hbm, board = ref.get("hbm_read_gbps"), ref.get("board_hbm_gbps")
    # Implied read rate of each such class; one the profile's rate already covers is under its FLOP floor instead.
    implied = {c["class"]: c["bytes_mb"] / c["deskewed_ms"] for c in report["classes"]
               if c.get("below_model_floor") and c["bytes_mb"] and c["deskewed_ms"]}
    n_below = sum(bool(c.get("below_model_floor")) for c in report["classes"])
    if hbm and implied and len(implied) == n_below and all(v > hbm for v in implied.values()):
        rates = ", ".join(f"{k} {v:.0f}" for k, v in implied.items())
        if board and max(implied.values()) <= min(board, 1.15 * hbm):
            return (f"Implied read (GB/s): {rates}, above the profile's {hbm:.0f} but within the board's {board:.0f}: "
                    "the profile's rate is not a hard limit, so the model is not contradicted.")
        if board and max(implied.values()) <= board:
            return (f"Implied read (GB/s): {rates}, against the profile's {hbm:.0f} and the board's {board:.0f}: either the "
                    "profile's rate is low for these kernels, or kernels of the class are missing. Check the call counts.")
        if not board and max(implied.values()) <= 1.15 * hbm:
            return (f"Implied read (GB/s): {rates}, against the profile's {hbm:.0f}, a measured rate and not a hard limit "
                    "(the profile has no board_hbm_gbps to check against).")
    return "Check shapes, routing and classification."


def print_report(report: dict, top_n: int = 15) -> None:
    """Print the ranked bottleneck report to stdout."""
    ss = report["step_summary"]
    ref = report.get("model_reference")
    phase = report.get("phase", "decode")
    step_noun = "prefill burst(s)" if phase == "prefill" else "pure-decode step(s)"
    hdr = f"servedfloor diagnose: {report['ranks']} rank(s), {report['steps_aligned']} {step_noun}"
    if report.get("include_memops"):
        hdr += f" [memops included: {report.get('memops_included', 0)}]"
    if phase == "decode" and (report["prefill_chunks_dropped"] or report["contaminated_steps_dropped"]):
        hdr += (f" (dropped {report['prefill_chunks_dropped']} prefill chunk(s), "
                f"{report['contaminated_steps_dropped']} mixed step(s))")
    print(hdr)
    if ref:
        sc = f" ({ref['scenario']})" if ref.get("scenario") else ""
        shape = (f"B={ref['batch']} rows={ref['rows']} ctx={ref['ctx']}" if "batch" in ref else
                 f"new={ref['new']} cached={ref['cached']} in {ref['chunks']} chunk(s) of {ref['chunk']}")
        print(f"  model: {ref['model']}{sc} on {ref['device']} {ref['layout']} {shape}")
        print(f"  roofline {ref['roofline_ms']:.2f} ms (+AR {ref['roofline_plus_comm_ms']:.2f} ms) | "
              f"kernel est {ref['kernel_est_ms']:.2f} ms | de-skewed step {ss['deskewed_step_ms']:.2f} ms")
        if ref["roofline_eff_pct"] is not None:
            ar = ref["roofline_plus_comm_eff_pct"]
            extra = f", {ar:.1f}% +AR" if ar is not None else ""
            print(f"  gap {ref['roofline_gap']}x ({ref['roofline_eff_pct']:.1f}% roof{extra}) | "
                  f"meas/model {ref['measured_to_model']}x | estimated read {ref['achieved_step_gbps']:.0f} GB/s")
        elif ref.get("below_model_floor"):
            print("  step below model floor, roofline ratios withheld")
        elif ref.get("measured_to_model") is not None:
            print(f"  gap {ref['roofline_gap']}x | meas/model {ref['measured_to_model']}x")
        act = ref.get("activation")
        if act and abs(act["gbps"] / act["priced_gbps"] - 1) > 0.1:
            why = ("the profile's activation_gbps" if act["in_profile"] else
                   "the stream read rate, as the profile has no activation_gbps")
            print(f"  small kernels moved their {act['gb']:.1f} GB of activations at {act['gbps']:.0f} GB/s; the estimate uses "
                  f"{act['priced_gbps']:.0f} ({why}). To price this stack's prefill, build the profile with an extra record "
                  f'{{"type": "activation", "gbps": {act["gbps"]:.0f}}}')
        if phase == "decode":
            print("  Roof percentages and read rates use model work and bytes. Hardware counters are separate.")
        if ref.get("moe_routing") == "uniform":
            print("  MoE assumes uniform routing. Use --rank-touch or --expert-touch for measured routing.")
        mismatches = [c["class"] for c in report["classes"] if c.get("below_model_floor")]
        if mismatches:
            print(f"  below model floor: {', '.join(mismatches)}. Roofline ratios withheld. {_floor_advice(report)}")
        if ref.get("draft_graphs_fused"):
            print(f"  draft capture: {ref['draft_graphs_median']:g} graph(s)/step covering "
                  f"{ref['draft_passes_expected']} modeled draft passes (fused multi-pass draft graph)")
    else:
        print(f"  de-skewed step {ss['deskewed_step_ms']:.2f} ms (kernels {ss['deskewed_kernel_ms']:.2f} ms + "
              f"min_rank host gap {ss['min_rank_host_gap_ms']:.2f} ms + in-graph bubble {ss['in_graph_bubble_ms']:.2f} ms)")
    if ss.get("unprofiled_ms") is not None:
        tag = "AMPLIFIED (>1.5x, step ratios & wire AR withheld)" if ss.get("profiler_amplified") else "within 1.5x"
        print(f"  unprofiled check: de-skewed step {ss['deskewed_step_ms']:.2f} ms vs unprofiled "
              f"{ss['unprofiled_ms']:.2f} ms ({ss['profile_over_unprofiled']:.2f}x, {tag})")
    if ss.get("profiler_dominated"):
        print(f"  host gaps and in-graph bubbles account for {ss['waiting_share']:.0%} of the step, "
              "step ratios withheld. Collectives excluded from ranking.")
    if ss.get("skew_dominated"):
        tot_skew = ss["comm_rank_skew_ms"] + ss["fused_sync_rank_skew_ms"]
        if ss.get("comm_overlap_coherent"):
            wh_note = ""
            if ss.get("wire_comm_withheld"):
                wh_reasons = [lbl for lbl, on in (("profiler_amplified", ss.get("profiler_amplified")),
                                                  ("profiler_dominated", ss.get("profiler_dominated"))) if on]
                wh_note = f"; wire AR withheld ({', '.join(wh_reasons)})" if wh_reasons else "; wire AR withheld"
            print(f"  note: severe raw cross-rank skew ({tot_skew:.1f} ms skew, raw kernel sum "
                  f"{ss['raw_kernel_sum_min_rank_ms']:.1f}..{ss['raw_kernel_sum_max_rank_ms']:.1f} ms) "
                  f"stripped via per-call barrier overlap{wh_note}. Run `servedfloor arrival` to inspect launch vs in-graph skew.")
        else:
            print(f"  warning: severe cross-rank skew ({tot_skew:.1f} ms skew, raw kernel sum "
                  f"{ss['raw_kernel_sum_min_rank_ms']:.1f}..{ss['raw_kernel_sum_max_rank_ms']:.1f} ms); "
                  "wire AR withheld (unverified barrier overlap). "
                  "Run `servedfloor arrival` to separate launch skew from in-graph work.")
    if ss.get("wire_comm_withheld"):
        comm_text = f"wire AR withheld (raw {ss['wire_comm_ms']:.2f} ms)"
    else:
        comm_label = "collectives including wait" if ss.get("profiler_dominated") else "wire AR"
        comm_text = f"{comm_label} {ss['wire_comm_ms']:.2f} ms"
    dr_ar = ss.get("draft_wire_comm_ms", 0.0)
    dr_note = f", draft wire AR {dr_ar:.2f} ms" if dr_ar > 0.005 else ""
    bub_note = f" | in-graph bubble {ss['in_graph_bubble_ms']:.2f} ms" if ss.get("in_graph_bubble_ms", 0.0) > 0.005 else ""
    print(f"  skew separation: {comm_text}{dr_note} (comm skew {ss['comm_rank_skew_ms']:.2f} ms, "
          f"fused-sync skew {ss['fused_sync_rank_skew_ms']:.2f} ms) | "
          f"host gap min/max {ss['min_rank_host_gap_ms']:.2f}/{ss['max_rank_host_gap_ms']:.2f} ms{bub_note} | "
          f"raw kernel sum {ss['raw_kernel_sum_min_rank_ms']:.2f}..{ss['raw_kernel_sum_max_rank_ms']:.2f} ms")
    ms_info = report.get("multi_stream")
    if ms_info and ms_info["streams_active"] >= 2 and ms_info["multi_stream_overlap_ms"] >= 0.01:
        print(f"  multi-stream: {ms_info['streams_active']} active streams | overlap {ms_info['multi_stream_overlap_ms']:.2f} ms "
              f"({ms_info['overlap_pct_of_kernels']:.1f}% of kernel sum) | critical-path wall union "
              f"~{ms_info['deskewed_critical_path_ms']:.2f} ms")
        if ms_info["high_overlap_classes"]:
            hi_s = ", ".join(f"{x['class']} {x['overlap_ms']:.2f}ms ({x['overlap_pct']:.0f}%)"
                             for x in ms_info["high_overlap_classes"])
            print(f"  multi-stream warning: high-overlap branch(es): {hi_s} — optimizing must preserve async stream "
                  "concurrency (serializing forfeits overlap)")

    unit_lbl = "prefill burst" if phase == "prefill" else "pure-decode step"
    print(f"\nper-class breakdown (de-skewed ms per {unit_lbl}):")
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
