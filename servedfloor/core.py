"""servedfloor: roofline bound and kernel-level time estimate for LLM serving, from measured ceilings and served formats.

Stdlib only.  Every ceiling comes from a micro-benchmark measurement record you ran (read bandwidth, GEMM peaks, collective
times; see docs/measurement-records.md), every weight byte from the checkpoint's own safetensors headers, and the format the engine
serves (online FP8, BF16 fallbacks, MXFP4) is declared per tensor role in a model TOML (docs/model-spec.md).

    servedfloor device    --records mygpu/records.jsonl --rccl mygpu/rccl.jsonl --name mygpu --out mygpu.json
    servedfloor inventory --hf Amazon-FMR/Ergo --revision <sha> --out ergo.inventory.json
    servedfloor inventory --weights-dir /path/to/checkpoint --out model.inventory.json   # or --raw headers.json.gz
    servedfloor decode    --model ergo --device mygpu.json --tp 8 --ep 8 --batch 1 8 --ctx 8192
    servedfloor prefill   --model ergo --device mygpu.json --tp 8 --ep 8 --new 8192 131072 --cached 0
    servedfloor selfcheck --device mygpu.json                      # leave-one-out error of the GEMM interpolation
    servedfloor check     case.json --device mygpu.json            # kernel-level estimate vs a measured step, by class
    servedfloor kernel    --in kernels.jsonl --device mygpu.json   # {"kernel","us","bytes","flops","dtype"} per line
    servedfloor window judge samples.jsonl --t0 T0 --t1 T1         # did a profiled window run like its neighbours
    servedfloor rocprof   traces/ --json summary.json              # rocprofv3 kernel trace -> kernel time by class
    servedfloor export    case summary.json --window window.json --model ergo --tp 8 --batch 1 --ctx 8192   # -> check

Two numbers per decode step and rank.  (1) The roofline bound is max(bytes the step must move / measured sustained read
bandwidth, FLOPs / measured GEMM peak); bytes are the target pass plus draft passes: weights touched plus KV and index
rows read.  It is a lower bound if no kernel reads faster than the measured read bandwidth or computes faster than the
measured GEMM peak, and the byte count is not overstated (uniform routing overstates expert bytes; use measured
routing).  (2) The kernel-level estimate sums, over every kernel, max(bytes / read, FLOPs / family peak, measured time
of that GEMM family and shape or the minimum kernel duration), plus the engine's measured all-reduce time per call.  It
is an estimate, not a bound: cold-cache GEMM micro-benchmark times can exceed in-graph ones.  Both assume perfect
overlap inside a kernel, uniform independent top-k routing unless measured routing is injected, balanced EP ranks, one
read of each touched expert per pass, and no activation traffic.  Neither predicts serving TPS.  Ratios: measured /
roofline = roofline gap, measured / estimate = measured-to-model ratio.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import statistics
import struct
import sys
import time
import tomllib
import urllib.error
import urllib.request
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
__version__ = "0.10.1"
# Peak used for a matmul, keyed by the format the kernel computes in.  On GPUs without native FP4 (e.g. gfx942),
# "a16w4" (BF16 activations x MXFP4 weights) runs at the BF16 peak and "a8w4" at the FP8 peak.
COMPUTE_FAMILY = {"bf16": "bf16", "fp8": "fp8", "a16w4": "bf16", "a8w4": "fp8"}
TEMPLATE_RE = re.compile(r"\.\d+(?=\.|$)")


# fields of a `collective` extra record kept in a device profile (docs/measurement-records.md); `export extra` writes these
COLLECTIVE_KEYS = ("impl", "backend", "op", "ranks", "bytes", "us", "what")


class ServedfloorError(ValueError):
    """A user-facing error (bad input, missing file, impossible request); the CLI prints it as one line."""


def _need_file(path: Path, what: str) -> Path:
    p = Path(path)
    try:
        is_f = p.is_file()
    except (OSError, ValueError) as e:
        raise ServedfloorError(f"cannot access {what} {str(path)!r}: {getattr(e, 'strerror', None) or e}") from None
    if not is_f:
        raise ServedfloorError(f"no {what} file {str(path)!r}")
    return p


def _read_jsonl(path: Path, what: str) -> list[dict]:
    """JSON-lines measurement-record rows; a line that is not a JSON object is a one-line error naming file and line."""
    try:
        lines = Path(path).read_text(errors="replace", encoding="utf-8").splitlines()
    except (OSError, ValueError) as e:
        raise ServedfloorError(f"cannot read {what} {str(path)!r}: {getattr(e, 'strerror', None) or e}") from None
    rows = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if not isinstance(row, dict):
            raise ServedfloorError(f"{path}: line {n} is not a JSON object; a {what} must be JSON lines (one object per line)")
        rows.append(row)
    return rows


def _read_json(path: Path, what: str, *, expect_dict: bool = False):
    """Read a UTF-8 (or gzipped UTF-8) JSON file; unreadable or malformed input is a one-line ServedfloorError."""
    p = Path(path)
    try:
        if p.suffix == ".gz":
            with gzip.open(p, "rt", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, gzip.BadGzipFile) as e:
        raise ServedfloorError(f"{what} {p}: not readable JSON ({e})") from None
    if expect_dict and not isinstance(data, dict):
        raise ServedfloorError(f"{what} {p}: expected a JSON object, got {type(data).__name__}")
    return data


def _write_text(path: Path, text: str, what: str = "output") -> None:
    """Write UTF-8 text to `path`; filesystem errors are one-line ServedfloorError messages."""
    try:
        Path(path).write_text(text, encoding="utf-8")
    except (OSError, ValueError) as e:
        raise ServedfloorError(f"cannot write {what} {str(path)!r}: {getattr(e, 'strerror', None) or e}") from None


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_finite(v) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


def _need_positive(**kw: int) -> None:
    bad = {k: v for k, v in kw.items() if not _is_int(v) or v < 1}
    if bad:
        raise ServedfloorError(" and ".join(f"--{k.replace('_', '-')} must be >= 1 (got {v})" for k, v in bad.items()))


def _req_int(obj: dict, key: str, what: str, *, min_val: int = 1, default=...) -> int:
    if key not in obj:
        if default is not ...:
            return default
        raise ServedfloorError(f"{what}: missing integer field {key!r}")
    v = obj[key]
    if not _is_int(v) or v < min_val or not _is_finite(v):
        raise ServedfloorError(f"{what}: {key!r} must be a finite integer >= {min_val} (got {v!r})")
    return v


def _opt_int(obj: dict, key: str, what: str, *, min_val: int = 1) -> int | None:
    v = obj.get(key)
    if v is None:
        return None
    if not _is_int(v) or v < min_val or not _is_finite(v):
        raise ServedfloorError(f"{what}: {key!r} must be a finite integer >= {min_val} (got {v!r})")
    return v


def _req_str(obj: dict, key: str, what: str, *, nonempty: bool = True) -> str:
    if key not in obj:
        raise ServedfloorError(f"{what}: missing string field {key!r}")
    v = obj[key]
    if not isinstance(v, str) or (nonempty and not v):
        kind = "non-empty string" if nonempty else "string"
        raise ServedfloorError(f"{what}: {key!r} must be a {kind} (got {v!r})")
    return v


def _opt_str(obj: dict, key: str, what: str, *, nonempty: bool = False) -> str | None:
    v = obj.get(key)
    if v is None:
        return None
    if not isinstance(v, str) or (nonempty and not v):
        kind = "non-empty string" if nonempty else "string"
        raise ServedfloorError(f"{what}: {key!r} must be a {kind} (got {v!r})")
    return v


def _check_num(v, key: str, what: str, *, gt: float | None = None, ge: float | None = None) -> int | float:
    if not _is_finite(v) or (gt is not None and v <= gt) or (ge is not None and v < ge):
        cond = f"> {gt:g}" if gt is not None else f">= {ge:g}" if ge is not None else "finite"
        raise ServedfloorError(f"{what}: {key!r} must be a finite number {cond} (got {v!r})")
    return v


def _req_num(obj: dict, key: str, what: str, *, gt: float | None = None, ge: float | None = None) -> int | float:
    if key not in obj:
        raise ServedfloorError(f"{what}: missing numeric field {key!r}")
    return _check_num(obj[key], key, what, gt=gt, ge=ge)


def _opt_num(obj: dict, key: str, what: str, *, gt: float | None = None, ge: float | None = None) -> int | float | None:
    v = obj.get(key)
    return None if v is None else _check_num(v, key, what, gt=gt, ge=ge)


def _need_nonneg_finite(**kw: float | None) -> None:
    for k, v in kw.items():
        if v is not None and (not _is_finite(v) or v < 0):
            raise ServedfloorError(f"--{k.replace('_', '-')} must be finite and >= 0 (got {v})")


def _need_pos_finite(**kw: float | None) -> None:
    for k, v in kw.items():
        if v is not None and (not _is_finite(v) or v <= 0):
            raise ServedfloorError(f"--{k.replace('_', '-')} must be finite and > 0 (got {v})")


def _check_yield(yld: float | None, rows: int, flag: str = "--yield") -> None:
    if yld is not None and (not _is_finite(yld) or not 1 <= yld <= rows):
        raise ServedfloorError(f"{flag} must be finite and between 1 and rows ({rows}) (got {yld})")


# ----------------------------------------------------------------------------------------------- device profile
def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as e:
        raise ServedfloorError(f"cannot read {str(path)!r}: {e.strerror or e}") from None


def _rel(path: Path, base: Path | None = None) -> str:
    """Path relative to `base` (default cwd) for a profile's `sources`; never an absolute path."""
    try:
        return path.resolve().relative_to((base or Path.cwd()).resolve()).as_posix()
    except (ValueError, OSError):
        return path.name


def _record_type(r: dict, what: str) -> str | None:
    if "type" not in r:
        return None
    t = r["type"]
    if not isinstance(t, str):
        raise ServedfloorError(f"{what}: 'type' must be a string (got {t!r})")
    return t


def _check_json_finite(val, what: str) -> None:
    stack = [val]
    while stack:
        cur = stack.pop()
        if isinstance(cur, float) and not math.isfinite(cur):
            raise ServedfloorError(f"{what}: contains non-finite number {cur!r}")
        if isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)


def _parse_regex_pos_int(tok: str, key: str, what: str) -> int:
    try:
        v = int(tok)
    except ValueError:
        raise ServedfloorError(f"{what}: {key!r} in 'what' is too large to parse") from None
    if v < 1 or not _is_finite(v):
        raise ServedfloorError(f"{what}: {key!r} in 'what' must be a finite integer >= 1 (got {tok!r})")
    return v


def _validate_info_record(r: dict, what: str) -> None:
    _opt_str(r, "device", what)
    _opt_int(r, "cu", what, min_val=1)
    for k in ("torch", "hip", "aiter", "note"):
        _opt_str(r, k, what)
    bpt = r.get("board_peak_tflops")
    if bpt is not None:
        if not isinstance(bpt, dict):
            raise ServedfloorError(f"{what}: 'board_peak_tflops' must be a JSON object (got {type(bpt).__name__})")
        for fk, fv in bpt.items():
            if not isinstance(fk, str) or not _is_finite(fv) or fv <= 0:
                raise ServedfloorError(f"{what}: board_peak_tflops[{fk!r}] must be a finite number > 0 (got {fv!r})")
    cfg = r.get("configs")
    if cfg is not None:
        if not isinstance(cfg, dict):
            raise ServedfloorError(f"{what}: 'configs' must be a JSON object (got {type(cfg).__name__})")
        _check_json_finite(cfg, f"{what}: 'configs'")
    gr = r.get("graph_replay")
    if gr is not None and not isinstance(gr, bool):
        raise ServedfloorError(f"{what}: 'graph_replay' must be a boolean (got {gr!r})")


def _validate_hbm_record(r: dict, what: str, *, require_read_gib: bool) -> tuple[str, int | float | None, int | float]:
    op = _req_str(r, "op", what)
    if op not in ("read", "write", "copy"):
        raise ServedfloorError(f"{what}: 'op' must be 'read', 'write', or 'copy' (got {op!r})")
    gib = _req_num(r, "gib", what, gt=0) if (require_read_gib and op == "read") else _opt_num(r, "gib", what, gt=0)
    gbps = _req_num(r, "gbps", what, gt=0)
    _opt_str(r, "via", what, nonempty=True)
    _opt_str(r, "what", what)
    return op, gib, gbps


def _validate_gemm_record(r: dict, what: str, *, require_tflops: bool) -> tuple[str, int, int, int, int | float, int | float | None]:
    fam = _req_str(r, "family", what)
    m = _req_int(r, "m", what)
    n = _req_int(r, "n", what)
    k = _req_int(r, "k", what)
    us = _req_num(r, "us", what, ge=0)
    tflops = _req_num(r, "tflops", what, ge=0) if require_tflops else _opt_num(r, "tflops", what, ge=0)
    return fam, m, n, k, us, tflops


def _validate_kernel_min_record(r: dict, what: str) -> tuple[int | float, str]:
    us = _req_num(r, "us", what, ge=0)
    note = _opt_str(r, "what", what)
    return us, "" if note is None else note


def _validate_collective_record(r: dict, what: str) -> dict:
    _req_str(r, "op", what)
    _req_int(r, "ranks", what, min_val=1)
    _req_int(r, "bytes", what, min_val=1)
    _req_num(r, "us", what, gt=0)
    _opt_str(r, "impl", what)
    _opt_str(r, "backend", what)
    _opt_str(r, "what", what)
    return {k: r.get(k) for k in COLLECTIVE_KEYS if k != "backend" or r.get(k)}


def _validate_rccl_record(r: dict, what: str) -> dict:
    _req_str(r, "cfg", what)
    _req_str(r, "op", what)
    _req_int(r, "ranks", what, min_val=1)
    _req_int(r, "bytes", what, min_val=1)
    _req_num(r, "us", what, gt=0)
    _req_num(r, "busbw_gbps", what, ge=0)
    return {k: r[k] for k in ("cfg", "op", "ranks", "bytes", "us", "busbw_gbps")}


def _finite_median(vals: list[float], what: str) -> float:
    med = statistics.median(vals)
    if not math.isfinite(med):
        raise ServedfloorError(f"{what}: median duration overflowed finite float")
    return med


def build_device(records: Path, rccl: Path | None, board_hbm_gbps: float | None, name: str,
                 base: Path | None = None, extra: list[Path] | None = None) -> dict:
    """Device profile from measurement records (docs/measurement-records.md).  Source paths are recorded relative to `base` (default: cwd).

    `extra` records add the minimum kernel duration (`kernel_min`; `kernel_floor` is read as an alias), engine collectives (`collective`), achieved
    read bandwidths (`hbm`, op `read`, e.g. regressed from step time in a serving trace; used when higher than the
    micro-benchmark) and the small kernels' activation rate (`activation`), typically taken from kernel durations in
    a profiled serving window.
    """
    _need_file(records, "records")
    _need_pos_finite(board_hbm_gbps=board_hbm_gbps)
    for path in ([rccl] if rccl else []) + list(extra or []):
        _need_file(path, "measurement record")
    rows = _read_jsonl(records, "records file")
    info: dict = {}
    has_info = False
    hbm: list[dict] = []
    gemm: list[tuple[str, int, int, int, int | float, int | float]] = []
    for idx, r in enumerate(rows, 1):
        base_what = f"{records.name} record #{idx}"
        t = _record_type(r, base_what)
        what = f"{base_what} ({t})" if t else base_what
        if t == "info":
            _validate_info_record(r, what)
            if not has_info:
                info = r
                has_info = True
        elif t == "hbm":
            _validate_hbm_record(r, what, require_read_gib=True)
            hbm.append(r)
        elif t == "gemm":
            fam, m, n, k, us, tflops = _validate_gemm_record(r, what, require_tflops=True)
            assert tflops is not None
            gemm.append((fam, m, n, k, us, tflops))
        elif t in ("kernel_min", "kernel_floor"):
            _validate_kernel_min_record(r, what)
        elif t == "collective":
            _validate_collective_record(r, what)
        elif t == "rccl":
            _validate_rccl_record(r, what)
    if not hbm or not gemm:
        raise ServedfloorError(f"{records}: need hbm and gemm records")

    def best(op: str) -> dict:
        cand = [r for r in hbm if r["op"] == op]
        return max(cand, key=lambda r: r["gbps"]) if cand else {}

    by_gib: dict[str, float] = {}  # best read per size (a size may have several reads, e.g. reduction and GEMV)
    by_via: dict[str, dict[str, float]] = {}
    for r in hbm:
        if r["op"] == "read":
            g = f"{r['gib']:g}"
            by_gib[g] = max(by_gib.get(g, 0.0), r["gbps"])
            via = by_via.setdefault(g, {})
            v_raw = r.get("via")
            v = "read" if v_raw is None else v_raw
            via[v] = max(via.get(v, 0.0), r["gbps"])

    peaks: dict[str, dict] = {}
    for fam, m, n, k, _us, tflops in gemm:
        key = "bf16" if fam == "bf16" else "fp8" if fam.startswith("fp8") else None
        if key and tflops > peaks.get(key, {}).get("tflops", 0):
            peaks[key] = {"tflops": tflops, "family": fam, "mnk": [m, n, k]}
    best_read = best("read")
    out = {
        "name": name,
        "device": info.get("device"),
        "cu": info.get("cu"),
        "software": {k: info.get(k) for k in ("torch", "hip", "aiter")},
        "hbm_read_gbps": best_read.get("gbps"),
        "hbm_read_at_gib": best_read.get("gib"),
        "hbm_write_gbps": best("write").get("gbps"),
        "hbm_read_by_gib": by_gib,
        "hbm_read_by_via": by_via,
        "board_hbm_gbps": board_hbm_gbps,
        "gemm_peak_tflops": peaks,
        "gemm_table": {},
        "kernel_min_us": None,
        "collectives": [],
        "rccl": [],
        "sources": {_rel(records, base): _sha256(records)},
        "note": info.get("note") or "Best measured cases from the measurement records (single-card stream read, GEMM by family and "
                                    "shape, collectives); not datasheet peaks.",
    }
    if info.get("board_peak_tflops"):
        out["board_peak_tflops"] = info["board_peak_tflops"]
    if info.get("configs"):
        out["configs"] = info["configs"]
    if info.get("graph_replay"):
        out["graph_replay"] = True
    extra_gemm: dict[tuple[str, int, int, int], float] = {}
    extra_entries: list[tuple[Path, list[dict]]] = []
    kernel_rows = list(rows)
    for path in extra or []:
        extra_rows = _read_jsonl(path, "measurement record")
        extra_entries.append((path, extra_rows))
        kernel_rows += extra_rows
        for idx, r in enumerate(extra_rows, 1):
            base_what = f"{path.name} record #{idx}"
            t = _record_type(r, base_what)
            what = f"{base_what} ({t})" if t else base_what
            if t == "info":
                _validate_info_record(r, what)
            elif t == "gemm":
                fam, m, n, k, us, _tf = _validate_gemm_record(r, what, require_tflops=False)
                if us > 0:
                    extra_gemm[(fam, m, n, k)] = float(us)
            elif t == "rccl":
                _validate_rccl_record(r, what)
    repeats: dict[tuple[str, int, int, int], list[float]] = defaultdict(list)
    for fam, m, n, k, us, _tf in gemm:
        if us > 0:
            key = (fam, m, n, k)
            if key not in extra_gemm:
                repeats[key].append(float(us))
    for (fam, m, n, k), us_vals in repeats.items():  # a shape measured more than once: its median
        out["gemm_table"].setdefault(fam, []).append([m, n, k, _finite_median(us_vals, f"gemm {fam} ({m},{n},{k})")])
    for (fam, m, n, k), us_f in extra_gemm.items():
        out["gemm_table"].setdefault(fam, []).append([m, n, k, us_f])
    for fam in out["gemm_table"]:
        out["gemm_table"][fam].sort()
    _add_kernel_tables(out, kernel_rows)
    for path, extra_rows in extra_entries:
        out["sources"][_rel(path, base)] = _sha256(path)
        for idx, r in enumerate(extra_rows, 1):
            t = r.get("type")
            what = f"{path.name} record #{idx} ({t})" if t else f"{path.name} record #{idx}"
            if t == "hbm":
                op, _gib, gbps = _validate_hbm_record(r, what, require_read_gib=False)
                if op == "read":
                    # an achieved read bandwidth measured elsewhere (e.g. regressing step time on weight bytes read in a
                    # serving trace); used when it beats the micro-benchmark, the micro-benchmark value is kept
                    what_s = r.get("what")
                    src_key = "extra" if what_s is None else what_s
                    out["hbm_read_by_source"] = out.get("hbm_read_by_source", {}) | {src_key: gbps}
                    if out["hbm_read_gbps"] is None or gbps > out["hbm_read_gbps"]:
                        if out["hbm_read_gbps"] is not None:
                            out.setdefault("hbm_read_microbench_gbps", out["hbm_read_gbps"])
                        out["hbm_read_gbps"] = gbps
                        out["hbm_read_at_gib"] = None  # no longer a micro-benchmark size
                        out["hbm_read_note"] = "" if what_s is None else what_s
            elif t in ("kernel_min", "kernel_floor"):
                us, note = _validate_kernel_min_record(r, what)
                out["kernel_min_us"] = us
                out["kernel_min_note"] = note
            elif t == "activation":
                # the rate the small kernels move their activations at ([activations] bytes), e.g. regressed
                # from their time on their bytes in a profiled prefill; without it they stream at the read rate
                out["activation_gbps"] = _req_num(r, "gbps", what, gt=0)
                out["activation_note"] = _opt_str(r, "what", what) or ""
            elif t == "collective":
                out["collectives"].append(_validate_collective_record(r, what))
    if out["hbm_read_gbps"] is None:
        raise ServedfloorError(f"{records}: need at least one hbm read record")
    out["hbm_read_mfma_gbps"] = out["hbm_read_gbps"]
    out["hbm_read_stream_gbps"] = out.get("hbm_read_microbench_gbps") or out["hbm_read_gbps"]
    if rccl:
        out["sources"][_rel(rccl, base)] = _sha256(rccl)
        for idx, r in enumerate(_read_jsonl(rccl, "measurement record"), 1):
            what = f"{rccl.name} record #{idx} (rccl)"
            _record_type(r, what)
            out["rccl"].append(_validate_rccl_record(r, what))
    return out


def _add_kernel_tables(out: dict, rows: list[dict]) -> None:
    """`moe`, `attn`, `attn_prefill`, `bmm`, `prefill_indexer`, `prefill_topk` and `prefill_gather` records ->
    `moe_table` / `attn_table` / `prefill_attn_table` / `bmm_table` / `prefill_indexer_table` / `prefill_topk_table` /
    `prefill_gather_table`, and MoE
    `bench_skipped` records -> `moe_skipped` (keys exist only when records do).

    `moe_skipped` keeps "not run" apart from "cannot run": a family missing from `moe_table` may have been skipped, and
    its reason (verbatim) says why. Structured fields (family/experts/n/k) win; older records fall back to the `what`
    line (`<family> E=<experts> n=<n> k=<k>`)."""
    moe_by_key: dict[tuple, list] = {}
    attn_by_key: dict[tuple, list] = {}
    pattn_by_key: dict[tuple, list] = {}
    psparse_by_key: dict[tuple, list] = {}
    bmm_by_key: dict[tuple, list] = {}
    pidx_by_key: dict[tuple, list] = {}
    budgets: set[float] = set()
    ptopk_by_key: dict[tuple, list] = {}
    pgather_by_key: dict[tuple, list] = {}
    moe_kind: dict[tuple, tuple] = {}
    for idx, r in enumerate(rows, 1):
        if not isinstance(r, dict):
            raise ServedfloorError(f"record #{idx}: expected a JSON object, got {type(r).__name__}")
        base_what = f"record #{idx}"
        t = _record_type(r, base_what)
        what = f"{base_what} ({t})" if t else base_what
        if t == "moe":
            fam = _req_str(r, "family", what)
            tokens = _req_int(r, "tokens", what)
            top_k = _req_int(r, "top_k", what)
            experts = _req_int(r, "experts", what)
            n = _req_int(r, "n", what)
            k = _req_int(r, "k", what)
            distinct = _req_num(r, "distinct", what, gt=0)
            us = _req_num(r, "us", what, ge=0)
            lim = _opt_num(r, "swiglu_limit", what, gt=0)
            qt = _opt_str(r, "quant_type", what, nonempty=True)
            if us == 0:
                continue
            row = [tokens, top_k, experts, n, k, distinct, us]
            key = (fam, tokens, top_k, experts, n, k)
            # A clamped (SwiGLU limit) or differently quantised layer is another kernel: one curve must not mix them.
            # No swiglu_limit means unclamped; no quant_type means not recorded (older collectors), which matches any.
            curve = key[:1] + key[2:]
            seen_lim, seen_qt = moe_kind.get(curve, (lim, qt))
            if seen_lim != lim or (qt and seen_qt and qt != seen_qt):
                raise ServedfloorError(
                    f"moe records for {key[0]} experts={key[3]} top_k={key[2]} n={key[4]} k={key[5]} mix swiglu_limit "
                    f"{seen_lim} / {lim} or quant_type {seen_qt} / {qt}: build them into separate profiles")
            moe_kind[curve] = (lim, qt or seen_qt)
            moe_by_key[key] = row
        elif t == "attn":
            fam = _req_str(r, "family", what)
            batch = _req_int(r, "batch", what)
            qrows = _req_int(r, "rows", what)
            ctx = _req_int(r, "ctx", what)
            qh = _req_int(r, "q_heads", what)
            kvh = _req_int(r, "kv_heads", what)
            hd = _req_int(r, "head_dim", what)
            us = _req_num(r, "us", what, ge=0)
            kv_b = _opt_num(r, "kv_bytes", what, ge=0)
            fph = _opt_num(r, "flops_per_head_token", what, ge=0)
            if us == 0:
                continue
            attn_by_key[(fam, batch, qrows, ctx, qh, kvh, hd)] = [batch, qrows, ctx, qh, kvh, hd, us, kv_b, fph]
        elif t == "attn_prefill":
            fam = _req_str(r, "family", what)
            queries = _req_int(r, "queries", what)
            cached = _req_int(r, "cached", what, min_val=0)
            qh = _req_int(r, "q_heads", what)
            kvh = _req_int(r, "kv_heads", what)
            hd = _req_int(r, "head_dim", what)
            us = _req_num(r, "us", what, ge=0)
            fph = _opt_num(r, "flops_per_head_token", what, ge=0)
            if us == 0:
                continue
            pattn_by_key.setdefault((fam, queries, cached, qh, kvh, hd, fph), []).append(float(us))
        elif t == "attn_prefill_sparse":
            fam = _req_str(r, "family", what)
            key = (fam, _req_int(r, "queries", what), float(_req_num(r, "keys_per_query", what, gt=0)),
                   _req_int(r, "q_heads", what), _req_int(r, "head_dim", what))
            us = _req_num(r, "us", what, ge=0)
            if us == 0:
                continue
            psparse_by_key.setdefault(key, []).append(float(us))
        elif t == "bmm":
            fam = _req_str(r, "family", what)
            b = _req_int(r, "b", what)
            m = _req_int(r, "m", what)
            n = _req_int(r, "n", what)
            k = _req_int(r, "k", what)
            us = _req_num(r, "us", what, ge=0)
            if us == 0:
                continue
            bmm_by_key[(fam, b, m, n, k)] = [b, m, n, k, us]
        elif t == "prefill_indexer":
            fam = _req_str(r, "family", what)
            q_rows = _req_int(r, "q_rows", what)
            ctx = _req_int(r, "ctx", what)
            q_heads = _req_int(r, "q_heads", what)
            head_dim = _req_int(r, "head_dim", what)
            us = _req_num(r, "us", what, ge=0)
            mlm = _opt_num(r, "max_logits_mb", what, gt=0)
            clean = r.get("clean_logits", True)
            if not isinstance(clean, bool):
                raise ServedfloorError(f"{what}: 'clean_logits' must be a boolean (got {clean!r})")
            if us == 0:
                continue
            if mlm is not None:
                budgets.add(float(mlm))
            pidx_by_key.setdefault((fam, q_rows, ctx, q_heads, head_dim, clean), []).append(float(us))
        elif t == "prefill_topk":
            fam = _req_str(r, "family", what)
            q_rows = _req_int(r, "q_rows", what)
            ctx = _req_int(r, "ctx", what)
            k = _req_int(r, "k", what)
            us = _req_num(r, "us", what, ge=0)
            kpq = _opt_num(r, "keys_per_q", what, gt=0)
            if us == 0:
                continue
            key = (fam, q_rows, ctx, k, round(float(kpq), 1) if kpq else None)
            ptopk_by_key.setdefault(key, []).append(float(us))
        elif t == "prefill_gather":
            fam = _req_str(r, "family", what)
            tokens = _req_int(r, "tokens", what)
            us = _req_num(r, "us", what, ge=0)
            block_size = _opt_int(r, "block_size", what, min_val=1)
            if us == 0:
                continue
            pgather_by_key.setdefault((fam, tokens, block_size), []).append(float(us))
        elif t == "bench_skipped":
            sec = _req_str(r, "section", what)
            raw_what = _opt_str(r, "what", what)
            reason = _opt_str(r, "reason", what)
            if sec != "moe":
                continue
            raw_fam = _opt_str(r, "family", what)
            m_re = re.match(r"(\S+)\s+E=(\d+)\s+n=(\d+)\s+k=(\d+)", "" if raw_what is None else raw_what)
            exp = _opt_int(r, "experts", what, min_val=1)
            n_val = _opt_int(r, "n", what, min_val=1)
            k_val = _opt_int(r, "k", what, min_val=1)
            fam = raw_fam or (m_re and m_re.group(1))
            if not fam:
                continue
            out.setdefault("moe_skipped", {}).setdefault(fam, []).append({
                "experts": exp if "experts" in r else (_parse_regex_pos_int(m_re.group(2), "experts", what) if m_re else None),
                "n": n_val if "n" in r else (_parse_regex_pos_int(m_re.group(3), "n", what) if m_re else None),
                "k": k_val if "k" in r else (_parse_regex_pos_int(m_re.group(4), "k", what) if m_re else None),
                "reason": "" if reason is None else reason,
            })
    for (fam, *_), row in moe_by_key.items():
        out.setdefault("moe_table", {}).setdefault(fam, []).append(row)
    for (fam, *_), row in attn_by_key.items():
        out.setdefault("attn_table", {}).setdefault(fam, []).append(row)
    for (fam, *_), row in bmm_by_key.items():
        out.setdefault("bmm_table", {}).setdefault(fam, []).append(row)
    # prefill attention: [queries, cached, q_heads, kv_heads, head_dim, us, flops_per_head_token]; repeats: the median
    for (fam, q, c, qh, kvh, hd, fph), us in pattn_by_key.items():
        out.setdefault("prefill_attn_table", {}).setdefault(fam, []).append(
            [q, c, qh, kvh, hd, round(_finite_median(us, f"attn_prefill {fam}"), 3), fph])
    # sparse prefill attention: [queries, keys_per_query, q_heads, head_dim, us]
    for (fam, q, kpq, qh, hd), us in psparse_by_key.items():
        out.setdefault("prefill_sparse_attn_table", {}).setdefault(fam, []).append(
            [q, kpq, qh, hd, round(_finite_median(us, f"attn_prefill_sparse {fam}"), 3)])
    # prefill indexer: [q_rows, ctx, q_heads, head_dim, clean_logits, us]; prefill top-k: [q_rows, ctx, k, us,
    # keys_per_q] (keys_per_q left out when not recorded: every row then sees ctx keys). A repeated point: its median.
    if len(budgets) > 1:
        raise ServedfloorError(f"prefill_indexer records mix logits budgets {sorted(budgets)} MiB: build them into "
                               "separate profiles")
    if budgets:  # the budget whose loop of calls the scoring points were timed through
        out["prefill_logits_budget_mb"] = budgets.pop()
    for (fam, q, ctx, qh, hd, clean), us in pidx_by_key.items():
        out.setdefault("prefill_indexer_table", {}).setdefault(fam, []).append(
            [q, ctx, qh, hd, clean, round(_finite_median(us, f"prefill_indexer {fam}"), 3)])
    for (fam, q, ctx, k, kpq), us in ptopk_by_key.items():
        out.setdefault("prefill_topk_table", {}).setdefault(fam, []).append(
            [q, ctx, k, round(_finite_median(us, f"prefill_topk {fam}"), 3)] + ([kpq] if kpq else []))
    for (fam, n, block), us in pgather_by_key.items():  # prefill gather: [tokens, block_size, us]
        out.setdefault("prefill_gather_table", {}).setdefault(fam, []).append(
            [n, block, round(_finite_median(us, f"prefill_gather {fam}"), 3)])
    for key in ("moe_table", "attn_table", "prefill_attn_table", "prefill_sparse_attn_table", "bmm_table",
                "prefill_indexer_table", "prefill_topk_table", "prefill_gather_table"):
        for fam in out.get(key, {}):
            out[key][fam].sort(key=lambda x: [v if v is not None else -1 for v in x])
    for skips in out.get("moe_skipped", {}).values():
        skips.sort(key=lambda e: [e[f] if e[f] is not None else -1 for f in ("experts", "n", "k")])


def _loglog(pts: list, x: float) -> float:
    """Log-log interpolation of sorted (x, y) points at x within their range."""
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            f = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return math.exp(math.log(y0) + f * (math.log(y1) - math.log(y0)))
    return pts[-1][1]


def _rccl_pts(device: dict, op: str, ranks: int) -> list[tuple[float, float]]:
    return sorted((r["bytes"], r["us"]) for r in device.get("rccl", [])
                  if r["op"] == op and r["ranks"] == ranks and r["cfg"].startswith(f"tp{ranks}") and "_x" not in r["cfg"])


def rccl_us(device: dict, op: str, ranks: int, nbytes: float) -> float | None:
    """Log-log interpolation of measured collective time; below the smallest size returns that size's time."""
    pts = _rccl_pts(device, op, ranks)
    if not pts:
        return None
    if nbytes <= pts[0][0]:
        return pts[0][1]
    if nbytes <= pts[-1][0]:
        return _loglog(pts, nbytes)
    b0, t0 = pts[-1]
    return t0 * nbytes / b0


def collective_us(device: dict, op: str, ranks: int, nbytes: float) -> tuple[float | None, str]:
    """Measured engine collective (log-log interpolation, flat below the smallest size, linear last-segment slope
    above the largest; falls back to RCCL past 4x only when RCCL has measured points larger than the engine table)."""
    by_b: dict[float, list[float]] = defaultdict(list)
    for c in device.get("collectives", []):
        if c.get("op") == op and c.get("ranks") == ranks:
            by_b[float(c["bytes"])].append(float(c["us"]))
    pts = sorted((b, statistics.median(v)) for b, v in by_b.items())
    if pts and nbytes > 4 * pts[-1][0]:
        rpts = _rccl_pts(device, op, ranks)
        if rpts and rpts[-1][0] > pts[-1][0]:
            pts = []  # far beyond the measured engine sizes and RCCL actually covers larger sizes
    if pts:
        if nbytes <= pts[0][0]:
            return pts[0][1], "measured"
        if nbytes == pts[-1][0]:
            return pts[-1][1], "measured"
        if nbytes < pts[-1][0]:
            return _loglog(pts, nbytes), "measured"
        if len(pts) >= 2:
            (b1, t1), (b2, t2) = pts[-2], pts[-1]
            slope = max(0.0, (t2 - t1) / (b2 - b1))
            return t2 + slope * (nbytes - b2), "extrapolated"
        return pts[-1][1], "extrapolated"
    us = rccl_us(device, op, ranks, nbytes)
    return us, "rccl" if us is not None else "none"


_WARNED: set = set()


def _warn_no_collectives(device: dict, tp: int) -> None:
    """One stderr warning per (device, TP) when the all-reduce time cannot be priced (no engine or RCCL data)."""
    key = (device.get("name"), tp)
    if key not in _WARNED:
        _WARNED.add(key)
        print(f"warning: device {device.get('name')} has no all-reduce data for TP{tp}; communication time is counted "
              f"as 0 (measure collectives or pass --ar-us)", file=sys.stderr)


def _read_gbps(device: dict, board: bool = False, stream: bool = False) -> float:
    """Read bandwidth the roofline bound divides by: measured read (default), stream micro-benchmark (`--stream`),
    or nominal board figure (`--board`)."""
    if board and stream:
        raise ServedfloorError("cannot combine --board and --stream")
    if board:
        if not device.get("board_hbm_gbps"):
            raise ServedfloorError(f"device {device.get('name')} has no board_hbm_gbps; rebuild it with --board-hbm-gbps "
                                   f"or drop --board")
        return device["board_hbm_gbps"]
    if stream:
        return device.get("hbm_read_stream_gbps") or device.get("hbm_read_microbench_gbps") or device["hbm_read_gbps"]
    return device["hbm_read_gbps"]


_STREAM_OP_KINDS = frozenset({"stream", "kv", "activation", "small", "sampling", "norm", "quant", "topk"})


def _read_gbps_for_op(device: dict, op_kind: str = "mfma", *, board: bool = False, stream: bool = False) -> float:
    """Operator-aware HBM read bandwidth (GB/s): MFMA/NT-load weight reads use `hbm_read_mfma_gbps`
    (falling back to `hbm_read_gbps`), whereas non-MFMA streaming ops (KV, activations, norms, quants,
    top-k score reads, sampling) use `hbm_read_stream_gbps` (falling back to `hbm_read_microbench_gbps`,
    then `hbm_read_gbps`). Explicit `--board` / `--stream` flags override both."""
    if board or stream:
        return _read_gbps(device, board=board, stream=stream)
    if op_kind in _STREAM_OP_KINDS:
        return float(
            device.get("hbm_read_stream_gbps")
            or device.get("hbm_read_microbench_gbps")
            or device["hbm_read_gbps"]
        )
    return float(device.get("hbm_read_mfma_gbps") or device["hbm_read_gbps"])


def _roofline_by_bandwidth(device: dict, total_bytes: float, t_comp_ms: float, t_comm_ms: float,
                           meas_ms: float | None = None) -> dict[str, dict]:
    """Roofline and +AR bounds across stream micro-benchmark, default (fitted), and board read rates when distinct."""
    out: dict[str, dict] = {}
    default_bw = float(device["hbm_read_gbps"])
    mb = device.get("hbm_read_microbench_gbps")
    board = device.get("board_hbm_gbps")
    entries: list[tuple[str, float]] = []
    if mb and not math.isclose(float(mb), default_bw, rel_tol=1e-6):
        entries.append(("stream", float(mb)))
    entries.append(("fitted" if entries else "default", default_bw))
    if board and not math.isclose(float(board), default_bw, rel_tol=1e-6):
        entries.append(("board", float(board)))
    if len(entries) <= 1:
        return {}
    for label, gbps in entries:
        t_mem = total_bytes / (gbps * 1e9) * 1e3
        rf = max(t_mem, t_comp_ms)
        rpc = rf + t_comm_ms
        out[label] = {
            "gbps": gbps, "roofline_ms": round(rf, 4), "roofline_plus_comm_ms": round(rpc, 4),
            "roofline_gap": round(meas_ms / rf, 2) if meas_ms and rf else None,
            "roofline_plus_comm_gap": round(meas_ms / rpc, 2) if meas_ms and rpc else None,
        }
    return out


_FP4_TOKENS = ("fp4", "a16w4", "a8w4", "w4a16", "w4a8")


def _elem_bytes(family: str, default: float = 1.0) -> float:
    """Weight bytes per element a kernel family reads, from its name: 4-bit (MXFP4, with one E8M0 scale byte per 32
    elements, as served_bytes) 0.53125, BF16 2, FP8 1, else `default`."""
    fl = family.lower()
    if any(t in fl for t in _FP4_TOKENS):
        return 0.53125
    if "bf16" in fl:
        return 2.0
    if "fp8" in fl or "blockscale" in fl or "a8w8" in fl:
        return 1.0
    return default


def _family_peak(table: list) -> float:
    return max(2.0 * r[0] * r[1] * r[2] / (r[3] * 1e-6) for r in table)


def _gemm_sol_us(device: dict, peak: float, family: str, m: float, n: int, k: int, wbytes: float | None,
                 read_gbps: float | None = None) -> float:
    """Speed of light: max(FLOPs / family peak, (weights + BF16 activations in and out) / read), read defaulting to
    the measured read."""
    w = wbytes if wbytes else n * k * _elem_bytes(family)
    nbytes = w + 2.0 * m * (n + k)
    return max(2.0 * m * n * k / peak * 1e6, nbytes / ((read_gbps or device["hbm_read_gbps"]) * 1e3))


def _same_shape_us(points: list, m: float) -> tuple[float, str] | None:
    """Measured time at M for one (N, K): linear between points, flat below a small (<= 64) first point."""
    if m <= points[0][0]:
        return (points[0][1], "measured") if points[0][0] <= 64 or m == points[0][0] else None
    for (m0, t0), (m1, t1) in zip(points, points[1:]):
        if m <= m1:
            return t0 + (t1 - t0) * (m - m0) / (m1 - m0), "measured"
    return None


GEMM_FAMILY_FALLBACK: dict[str, str] = {
    "wvsplitk_bf16": "bf16",
}


def _resolve_gemm_family(device: dict, family: str) -> tuple[str, list]:
    """Return `(resolved_family, table)` for `family` on `device`, falling back to a base dtype family when a
    backend-specific dispatch table (e.g. ROCm `wvsplitk_bf16`) is not present on another vendor's device."""
    gtable = device.get("gemm_table", {})
    cur: str | None = family
    seen: set[str] = set()
    while cur and cur not in seen:
        table = gtable.get(cur)
        if table:
            return cur, table
        seen.add(cur)
        cur = GEMM_FAMILY_FALLBACK.get(cur)
    raise ServedfloorError(f"device {device.get('name')} has no GEMM records for family {family!r}")


def gemm_us(device: dict, family: str, m: float, n: int, k: int, wbytes: float | None,
            exclude: tuple | None = None, exclude_shape: tuple | None = None,
            read_gbps: float | None = None) -> tuple[float, str]:
    """Time of one GEMM of a served kernel family on this device, with where the number comes from.

    - ``measured``: same (N, K) measured; linear in M between points, the smallest M's time below it when that M is
      small (<= 64; decode-size GEMMs are flat).
    - ``extrapolated``: same (N, K) but M outside the measured range; T = t0 + speed of light / u, with t0 the shape's
      fixed per-call time (weighted fit across its points) and u the boundary point's utilisation once t0 is removed.
    - ``nearest-shape``: (N, K) not measured; borrow the utilisation at this M of the family's shapes within two octaves
      (|log2 N/N'| + |log2 K/K'| <= 2) measured at this M, their log-utilisations weighted by 1 / (distance + 0.1); the
      closest shape alone, held at its edge, when none is measured at this M.
    - ``analytical``: nothing close: max(speed of light, the family's fastest measured kernel).
    Utilisation borrowing follows NVIDIA AIConfigurator's interpolation design.  `exclude` drops one (m, n, k) point
    (leave-one-out self-check). `read_gbps` (the --board figure) prices only the analytical speed of light;
    utilisations are relative to the measured read they were derived with.
    """
    family, table = _resolve_gemm_family(device, family)
    if exclude is not None:
        table = [r for r in table if (r[0], r[1], r[2]) != tuple(exclude)]
    if exclude_shape is not None:
        table = [r for r in table if (r[1], r[2]) != tuple(exclude_shape)]
    peak = _family_peak(table)
    tau = min(r[3] for r in table)
    sol = _gemm_sol_us(device, peak, family, m, n, k, wbytes)

    def shape_points(nn, kk):  # one point per M (median of repeats)
        by_m: dict[float, list[float]] = defaultdict(list)
        for r in table:
            if r[1] == nn and r[2] == kk:
                by_m[r[0]].append(r[3])
        return sorted((mm, statistics.median(v)) for mm, v in by_m.items())

    def extrapolated(nn, kk, mm):  # T = t0 + speed of light / u, u from the measured edge after removing t0
        pts = shape_points(nn, kk)
        spts = [(_gemm_sol_us(device, peak, family, pm, nn, kk, None), pt) for pm, pt in pts]
        t0 = _fit_wls_t0(spts)
        e_sol, e_us = spts[0] if mm < pts[0][0] else spts[-1]
        return t0 + sol * max(e_us - t0, 1e-6) / e_sol

    def util_at(nn, kk, mm):
        pts = shape_points(nn, kk)
        hit = _same_shape_us(pts, mm)
        if hit is not None:
            return _gemm_sol_us(device, peak, family, mm, nn, kk, None) / hit[0]
        edge = pts[0] if mm < pts[0][0] else pts[-1]
        return _gemm_sol_us(device, peak, family, edge[0], nn, kk, None) / edge[1]

    def covers(nn, kk, mm):
        p2 = shape_points(nn, kk)
        return bool(p2) and _same_shape_us(p2, mm) is not None

    def neighbours(exclude_self, need_cover):
        cands = []
        for nn, kk in {(r[1], r[2]) for r in table}:
            if exclude_self and (nn, kk) == (n, k):
                continue
            if need_cover and not covers(nn, kk, m):
                continue
            d = abs(math.log2(n / nn)) + abs(math.log2(k / kk))
            if d <= 2.0:
                cands.append((d, nn, kk))
        return sorted(cands)

    def borrowed_util(cands):
        # Inverse-distance-weighted log-utilisation over the neighbours measured at this M. One neighbour picked per M
        # can change with M and make the borrowed time drop as M grows; the weighted mean keeps it monotone and halves
        # the p90 of the leave-one-shape-out self-check on MI308X (selfcheck, shape mode).
        w = [1.0 / (d + 0.1) for d, _, _ in cands]
        return math.exp(sum(wi * math.log(util_at(nn, kk, m)) for wi, (_, nn, kk) in zip(w, cands)) / sum(w))

    pts = shape_points(n, k)
    if pts:
        hit = _same_shape_us(pts, m)
        if hit is not None:
            return hit
        edge_m = pts[0][0] if m < pts[0][0] else pts[-1][0]
        if abs(math.log2(m / edge_m)) > 2.0:  # utilisation changes with M; prefer neighbours measured at this M
            nbs = neighbours(True, True)
            if nbs:
                return max(sol / borrowed_util(nbs), tau), "nearest-shape"
        return max(extrapolated(n, k, m), sol, tau), "extrapolated"
    nbs = neighbours(False, True) or neighbours(False, False)[:1]
    if nbs:
        return max(sol / borrowed_util(nbs), tau), "nearest-shape"
    return max(_gemm_sol_us(device, peak, family, m, n, k, wbytes, read_gbps), tau), "analytical"


def gemm_selfcheck(device: dict) -> dict:
    """Predict every measured GEMM without it (leave one point out) and without its whole shape (leave the shape
    out, which exercises shape borrowing); error = predicted / measured - 1."""
    out = {}
    for fam, table in device.get("gemm_table", {}).items():
        rows = []
        for m, n, k, us in table:
            pred, src = gemm_us(device, fam, m, n, k, None, exclude=(m, n, k))
            rows.append({"mode": "point", "m": m, "n": n, "k": k, "us": us, "pred_us": pred, "source": src,
                         "err": pred / us - 1})
            if len({(r[1], r[2]) for r in table}) > 1:
                pred, src = gemm_us(device, fam, m, n, k, None, exclude_shape=(n, k))
                rows.append({"mode": "shape", "m": m, "n": n, "k": k, "us": us, "pred_us": pred, "source": src,
                             "err": pred / us - 1})
        out[fam] = rows
    return out


def _interp_util(pts: list[tuple], x: float) -> tuple[float, float, bool]:
    """Utilisation and mean `aux` at x from sorted (x, util, aux) points: log-log between points, boundary value outside.
    Points with equal x are averaged.  Returns (util, aux, inside range)."""
    acc: dict[float, list] = {}
    for px, u, a in pts:
        acc.setdefault(px, []).append((u, a))
    P = [(px, sum(u for u, _ in v) / len(v), sum(a for _, a in v) / len(v)) for px, v in sorted(acc.items())]
    if x <= P[0][0]:
        return P[0][1], P[0][2], x == P[0][0]
    for (x0, u0, a0), (x1, u1, a1) in zip(P, P[1:]):
        if x <= x1:
            f = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return math.exp(math.log(u0) + f * (math.log(u1) - math.log(u0))), a0 + f * (a1 - a0), True
    return P[-1][1], P[-1][2], False


def _peak_tflops(device: dict, family: str) -> float:
    entry = device["gemm_peak_tflops"].get(family)
    if not entry:
        have = sorted(device["gemm_peak_tflops"])
        raise ServedfloorError(f"device {device.get('name')!r} has no {family!r} peak in gemm_peak_tflops (have {have})")
    return entry["tflops"]


def _peak_flop_us(device: dict, family: str) -> float:
    """FLOP per us at the device's peak for the family's format (fp8 when the family name says so, else bf16)."""
    peaks = device["gemm_peak_tflops"]
    key = "fp8" if "fp8" in family and "fp8" in peaks else "bf16" if "bf16" in peaks else next(iter(peaks), None)
    if key is None:
        return _peak_tflops(device, "fp8" if "fp8" in family else "bf16") * 1e6
    return peaks[key]["tflops"] * 1e6


def _moe_sol_us(device: dict, family: str, pairs: float, distinct: float, n: int, k: int) -> float:
    """Grouped MoE layer speed of light: max(distinct experts' weights / measured read, 6 n k FLOPs per token-expert pair /
    peak).  n is one expert's intermediate width (gate and up fused: 2n rows), k the hidden size."""
    eb = _elem_bytes(family, default=2.0)
    return max(distinct * 3.0 * n * k * eb / (device["hbm_read_gbps"] * 1e3),
               pairs * 6.0 * n * k / _peak_flop_us(device, family))


def moe_regime_cliffs(rows: list, device: dict, family: str, util_jump: float = 1.5,
                      drop_ratio: float = 0.85) -> list[dict]:
    """Detect kernel-dispatch regime cliffs in `moe_table` rows: either a non-monotonic drop in duration as token count
    rises (`us1 < drop_ratio * us0`), or a steep single-step utilisation jump (`>= util_jump`)."""
    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        if r[6] > 0:
            groups[(r[2], r[1], r[3], r[4])].append(r)
    cliffs = []
    for (exp, tk, n, k), grp in sorted(groups.items()):
        grp.sort(key=lambda r: r[0] * r[1])
        for r0, r1 in zip(grp, grp[1:]):
            p0, p1 = r0[0] * r0[1], r1[0] * r1[1]
            if p0 == p1:
                continue
            u0 = _moe_sol_us(device, family, p0, r0[5], n, k) / r0[6]
            u1 = _moe_sol_us(device, family, p1, r1[5], n, k) / r1[6]
            ratio = max(u1 / max(u0, 1e-12), u0 / max(u1, 1e-12))
            if r1[6] < r0[6] * drop_ratio:
                kind = "non-monotonic-drop"
            elif ratio >= util_jump:
                kind = "util-cliff"
            else:
                continue
            cliffs.append({
                "family": family, "experts": exp, "top_k": tk, "n": n, "k": k,
                "t0": r0[0], "t1": r1[0], "pairs0": p0, "pairs1": p1,
                "us0": r0[6], "us1": r1[6], "u0": round(u0, 4), "u1": round(u1, 4),
                "util_ratio": round(ratio, 2), "kind": kind,
            })
    return cliffs


_CLIFF_WARNED: set = set()


def moe_lookup(rows: list, device: dict, family: str, pairs: float, distinct: float, n: int, k: int,
               experts: int | None = None, top_k: int | None = None) -> tuple[float, str] | None:
    """Time of one routed-expert layer from `rows` of a `moe_table` family ([tokens, top_k, experts, n, k, distinct, us]).

    Same shape (n, k): ``measured`` when `pairs` (tokens x top_k reaching this rank) is inside the measured range and the
    distinct experts touched are within 25% of what the table saw at that size, else ``extrapolated``.  Other shape within
    two octaves (|log2 n/n'| + |log2 k/k'|): ``nearest-shape``.  When `experts` and `top_k` are given and the table has
    rows for that pair (e.g. DSV4.1 target 384 / top-6 against draft 128 / top-3), only those rows are used; if the table has
    rows for other pairs only, the answer is at best ``nearest-shape``.  Both interpolate utilisation (speed of light / time)
    log-log in pairs and divide the query's speed of light by it.  If `pairs` falls strictly inside a non-monotonic
    kernel-regime cliff (`us1 < 0.85 * us0`), emits a warning and uses the slower side's utilisation rather than
    optimistically interpolating across a dispatch boundary.  None when the family has nothing close.
    """
    capped = False
    if experts is not None and top_k is not None:
        same = [r for r in rows if r[2] == experts and r[1] == top_k]
        if same:
            rows = same
        else:
            capped = True  # no curve for this expert count / top-k: borrow another, never call it "measured"

    def pts(nn, kk):
        return sorted((r[0] * r[1], _moe_sol_us(device, family, r[0] * r[1], r[5], nn, kk) / r[6], r[5], r[6])
                      for r in rows if r[3] == nn and r[4] == kk and r[6] > 0)
    sol = _moe_sol_us(device, family, pairs, distinct, n, k)
    p = pts(n, k)
    if p:
        # Do not interpolate across a non-monotonic kernel-regime cliff.
        for a, b in zip(p, p[1:]):
            if a[0] < pairs < b[0] and b[3] < a[3] * 0.85:
                key = (device.get("name"), family, experts, top_k, n, k, a[0], b[0])
                if key not in _CLIFF_WARNED:
                    _CLIFF_WARNED.add(key)
                    warnings.warn(
                        f"moe_table {family} (n={n}, k={k}) has a non-monotonic regime cliff between "
                        f"pairs={a[0]} ({a[3]:.1f} us) and pairs={b[0]} ({b[3]:.1f} us); holding conservative "
                        f"utilisation across the cliff (re-collect with the exact serving FMoE CSV / quant_type)",
                        stacklevel=2,
                    )
                u = min(a[1], b[1])
                return sol / u, "nearest-shape" if capped else "extrapolated"
        u, d, inside = _interp_util([(x[0], x[1], x[2]) for x in p], pairs)
        src = "measured" if inside and abs(distinct / max(d, 1e-9) - 1) <= 0.25 else "extrapolated"
        return sol / u, "nearest-shape" if capped else src
    cands = sorted((abs(math.log2(n / nn)) + abs(math.log2(k / kk)), nn, kk) for nn, kk in {(r[3], r[4]) for r in rows})
    if cands and cands[0][0] <= 2.0:
        u, _, _ = _interp_util([(x[0], x[1], x[2]) for x in pts(cands[0][1], cands[0][2])], pairs)
        return sol / u, "nearest-shape"
    return None


def moe_us(device: dict, family: str, pairs: float, distinct: float, n: int, k: int,
           experts: int | None = None, top_k: int | None = None) -> tuple[float, str] | None:
    rows = device.get("moe_table", {}).get(family)
    return moe_lookup(rows, device, family, pairs, distinct, n, k, experts, top_k) if rows else None


def _bmm_sol_us(device: dict, family: str, b: int, m: float, n: int, k: int, read_gbps: float | None = None) -> float:
    """Batched GEMM [B, M, K] @ [B, K, N] speed of light: max(bytes / read, 2 B M N K / peak), read defaulting to the
    measured read."""
    eb = _elem_bytes(family)
    nbytes = float(b) * (n * k * eb + 2.0 * m * (n + k))
    return max(2.0 * b * m * n * k / _peak_flop_us(device, family), nbytes / ((read_gbps or device["hbm_read_gbps"]) * 1e3))


def bmm_lookup(rows: list, device: dict, family: str, b: int, m: float, n: int, k: int) -> tuple[float, str] | None:
    """Time of one batched GEMM [B, M, K] @ [B, K, N] from `bmm_table` rows ([b, m, n, k, us])."""
    sol = _bmm_sol_us(device, family, b, m, n, k)
    tau = min(r[4] for r in rows if r[4] > 0) if any(r[4] > 0 for r in rows) else (device.get("kernel_min_us") or 0.0)

    def shape_pts(bb, nn, kk):
        return sorted((r[1], r[4]) for r in rows if r[0] == bb and r[2] == nn and r[3] == kk and r[4] > 0)

    def util_at(bb, nn, kk, mm):
        pts = shape_pts(bb, nn, kk)
        hit = _same_shape_us(pts, mm)
        if hit is not None:
            return _bmm_sol_us(device, family, bb, mm, nn, kk) / hit[0]
        edge = pts[0] if mm < pts[0][0] else pts[-1]
        return _bmm_sol_us(device, family, bb, edge[0], nn, kk) / edge[1]

    pts = shape_pts(b, n, k)
    if pts:
        hit = _same_shape_us(pts, m)
        if hit is not None:
            return hit
        return max(sol / util_at(b, n, k, m), tau), "extrapolated"
    shapes = {(r[0], r[2], r[3]) for r in rows if r[4] > 0}
    cands = sorted((abs(math.log2(b / bb)) + abs(math.log2(n / nn)) + abs(math.log2(k / kk)), bb, nn, kk)
                   for bb, nn, kk in shapes)
    if cands and cands[0][0] <= 2.0:
        _, bb, nn, kk = cands[0]
        return max(sol / util_at(bb, nn, kk, m), tau), "nearest-shape"
    return None


def bmm_us(device: dict, family: str, b: int, m: float, n: int, k: int) -> tuple[float, str] | None:
    rows = device.get("bmm_table", {}).get(family)
    return bmm_lookup(rows, device, family, b, m, n, k) if rows else None


def _attn_defaults(r: list) -> tuple[float, float]:
    """(KV bytes per token and layer read per request, FLOPs per q head per cached token) of a table row."""
    return (r[7] if r[7] else 4.0 * r[4] * r[5]), (r[8] if r[8] else 4.0 * r[5])


def _attn_sol_us(device: dict, family: str, batch: float, rows: float, ctx: float, qh: int, kv_bytes: float, fph: float) -> float:
    """Decode-attention speed of light of one layer: max(batch x ctx x KV bytes / read, FLOPs / peak).  The KV block is read
    once per request and shared by the request's query rows."""
    return max(batch * ctx * kv_bytes / (device["hbm_read_gbps"] * 1e3),
               batch * rows * ctx * qh * fph / _peak_flop_us(device, family))


def _fit_wls_t0(spts: list[tuple[float, float]], cap_ratio: float = 0.95) -> float:
    """Fixed per-call time t0 (us) in T = t0 + slope x speed of light, by 1/T^2-weighted least squares over (speed of light,
    T) points, clamped to [0, cap_ratio x the fastest point]."""
    if len(spts) < 2:
        return 0.0
    ws = [1.0 / (y * y) for _, y in spts]
    sw = sum(ws)
    xm = sum(w * x for w, (x, _) in zip(ws, spts)) / sw
    ym = sum(w * y for w, (_, y) in zip(ws, spts)) / sw
    sxx = sum(w * (x - xm) ** 2 for w, (x, _) in zip(ws, spts))
    if sxx <= 1e-18:
        return 0.0
    slope = sum(w * (x - xm) * (y - ym) for w, (x, y) in zip(ws, spts)) / sxx
    if slope <= 0:
        return 0.0
    return max(0.0, min(ym - slope * xm, cap_ratio * min(y for _, y in spts)))


def _fit_attn_t0(grp: list[tuple[float, float, float, float]]) -> float:
    """Fixed per-call time t0 (us) of one attention-table curve [(batch, ctx, speed of light, us)]: the median over batches
    of the intercept of the secant through each batch's two smallest-context points (so batches with different occupancy
    do not mix), else a weighted fit over all points; at most 92% of the fastest point."""
    if len(grp) < 2:
        return 0.0
    min_us = min(us for _, _, _, us in grp)
    by_b: dict[float, list[tuple[float, float]]] = {}
    for bb, _, s_pt, us in grp:
        by_b.setdefault(bb, []).append((s_pt, us))
    t0s = []
    for pts in by_b.values():
        pts = sorted(pts)
        if len(pts) < 2:
            continue
        (s0, y0), (s1, y1) = pts[0], pts[1]
        if s1 > s0 and y1 > y0:
            t0s.append(max(0.0, y0 - (y1 - y0) / (s1 - s0) * s0))
    if t0s:
        return max(0.0, min(statistics.median(t0s), 0.92 * min_us))
    return _fit_wls_t0([(s_pt, us) for _, _, s_pt, us in grp], cap_ratio=0.92)


def attn_lookup(rows: list, device: dict, family: str, batch: float, qrows: int, ctx: float, qh: int, kvh: int, hd: int,
                kv_bytes: float, fph: float) -> tuple[float, str] | None:
    """Time of one decode-attention (or indexer) layer from `rows` of an `attn_table` family ([batch, rows, ctx, q_heads,
    kv_heads, head_dim, us, kv_bytes, flops_per_head_token]).

    T = t0 + speed of light / u: t0 is a fixed per-call time fitted to the curve at the table's rows-per-request nearest to
    `qrows`, and u (speed of light / (time - t0)) is interpolated log-log in batch x ctx on that curve.  Same
    (q_heads, kv_heads, head_dim) and rows: ``measured`` inside the measured range, else ``extrapolated``; another rows
    value or a shape within two octaves (summed |log2| of the three): ``nearest-shape``, the geometric mean over the
    shapes equally near.
    """
    if batch <= 0 or qrows <= 0 or ctx <= 0 or qh <= 0 or kvh <= 0 or hd <= 0:
        return None
    sol = _attn_sol_us(device, family, batch, qrows, ctx, qh, kv_bytes, fph)
    shapes = {(r[3], r[4], r[5]) for r in rows if r[6] > 0}
    dist = sorted((sum(abs(math.log2(a / b)) for a, b in zip((qh, kvh, hd), s)), s) for s in shapes)
    if not dist or dist[0][0] > 2.0:
        return None
    ties = [s for d, s in dist if d - dist[0][0] < 1e-9]
    if len(ties) > 1:  # equally near shapes, e.g. (8, 2) and (16, 4) for (16, 2): the geometric mean of their times
        hits = [h for t in ties if (h := attn_lookup([r for r in rows if (r[3], r[4], r[5]) == t], device, family, batch,
                                                     qrows, ctx, qh, kvh, hd, kv_bytes, fph))]
        return (math.exp(statistics.fmean(math.log(h[0]) for h in hits)), "nearest-shape") if hits else None
    shape, borrowed = dist[0][1], dist[0][0] > 0
    have = sorted({r[1] for r in rows if (r[3], r[4], r[5]) == shape and r[6] > 0})
    rw = min(have, key=lambda v: abs(math.log2(v / qrows)))
    grp = []
    for r in rows:
        if (r[3], r[4], r[5]) == shape and r[1] == rw and r[6] > 0:
            kb, fp = _attn_defaults(r)
            s_pt = _attn_sol_us(device, family, r[0], r[1], r[2], r[3], kb, fp)
            grp.append((float(r[0]), float(r[2]), s_pt, float(r[6])))
    if not grp:
        return None
    t0 = _fit_attn_t0(grp)
    by_b: dict[float, list[tuple[float, float, float]]] = {}
    for bb, cc, s_pt, us in grp:
        u_pt = s_pt / max(us - t0, 1e-6)
        by_b.setdefault(bb, []).append((cc, u_pt, 0.0))
    by_b = {b: sorted(v) for b, v in by_b.items()}
    if len(by_b) >= 2:
        bs = sorted(by_b)
        b_pts = []
        ctx_in: dict[float, bool] = {}
        for bb in bs:
            u_bb, _, in_c = _interp_util(by_b[bb], ctx)
            b_pts.append((bb, u_bb, 0.0))
            ctx_in[bb] = in_c
        u, _, in_b = _interp_util(b_pts, batch)
        # Inside only when both batch and ctx fall within the bracketing measured grid.
        if batch in ctx_in:
            inside = ctx_in[batch]
        elif in_b:
            lo_b = max(bb for bb in bs if bb <= batch)
            hi_b = min(bb for bb in bs if bb >= batch)
            inside = ctx_in[lo_b] and ctx_in[hi_b]
        else:
            inside = False
    else:
        only_b, c_pts = next(iter(by_b.items()))
        u, _, inside = _interp_util([(only_b * c, uu, 0.0) for c, uu, _ in c_pts], batch * ctx)
        inside = inside and (batch == only_b)
    src = "nearest-shape" if borrowed or rw != qrows else "measured" if inside else "extrapolated"
    return max(t0 + sol / u, sol), src  # never below the speed of light, whatever t0 left


def attn_us(device: dict, family: str, batch: float, qrows: int, ctx: float, qh: int, kvh: int, hd: int, kv_bytes: float,
            fph: float) -> tuple[float, str] | None:
    rows = device.get("attn_table", {}).get(family)
    return attn_lookup(rows, device, family, batch, qrows, ctx, qh, kvh, hd, kv_bytes, fph) if rows else None


def attn_families(spec_g: dict) -> list[str]:
    """A kv group's `attn_family`: one name, or a list tried in order (the kernel the engine runs differs by device)."""
    fam = spec_g.get("attn_family")
    return [fam] if isinstance(fam, str) else list(fam or [])


def _prefill_attn_sol_us(device: dict, queries: float, kpq: float, qh: int, kvh: int, hd: int, fph: float) -> float:
    """Causal prefill attention speed of light of one layer: max(FLOPs / peak, the visible K and V read once / stream read),
    FLOPs = queries x mean keys per query x q heads x FLOPs per head and key."""
    keys = max(kpq + queries / 2.0, queries)
    return max(queries * kpq * qh * fph / _peak_flop_us(device, "bf16"),
               keys * 2 * kvh * hd * 2 / (_read_gbps_for_op(device, "stream") * 1e3))


def prefill_attn_us(device: dict, families: list[str], queries: float, kpq: float, qh: int, kvh: int, hd: int,
                    fph: float) -> tuple[float, str, str] | None:
    """Time of one causal prefill-attention layer (`queries` new tokens a rank, `kpq` keys per query on average) from the
    device's `prefill_attn_table` ([queries, cached, q_heads, kv_heads, head_dim, us, flops_per_head_token]) of the first
    family in `families` it holds: (us, source, family).

    T = speed of light / u. log u is the mean over the four measured points of the shape nearest in (log queries, log
    keys per query), weighted 1 / squared distance, so a measured point returns itself. Same shape inside the measured
    ranges: ``measured``; outside them: ``extrapolated``; a shape within two octaves (summed |log2| of q heads, kv heads,
    head dim; u carries over, the speed of light is the asked shape's): ``nearest-shape``, the geometric mean over the
    shapes equally near.
    """
    if queries <= 0 or kpq <= 0 or qh <= 0 or kvh <= 0 or hd <= 0:
        return None
    table = device.get("prefill_attn_table", {})
    fam = next((f for f in families if table.get(f)), None)
    if fam is None:
        return None
    rows = table[fam]
    shapes = {(r[2], r[3], r[4]) for r in rows if r[5] > 0}
    dist = sorted((sum(abs(math.log2(a / b)) for a, b in zip((qh, kvh, hd), s)), s) for s in shapes)
    if not dist or dist[0][0] > 2.0:
        return None
    ties = [s for d, s in dist if d - dist[0][0] < 1e-9]
    if len(ties) > 1:  # equally near shapes: the geometric mean of their times
        hits = [h for t in ties if (h := prefill_attn_us(dict(device, prefill_attn_table={fam: [
            r for r in rows if (r[2], r[3], r[4]) == t]}), [fam], queries, kpq, qh, kvh, hd, fph))]
        return (math.exp(statistics.fmean(math.log(h[0]) for h in hits)), "nearest-shape", fam) if hits else None
    shape = dist[0][1]
    pts = []
    for r in rows:
        if (r[2], r[3], r[4]) != shape or r[5] <= 0:
            continue
        r_kpq = r[1] + (r[0] + 1) / 2.0
        r_fph = r[6] if len(r) > 6 and r[6] else 4.0 * r[4]
        sol = _prefill_attn_sol_us(device, r[0], r_kpq, r[2], r[3], r[4], r_fph)
        pts.append((math.log(r[0]), math.log(r_kpq), math.log(sol / r[5])))
    lq, lk = math.log(queries), math.log(kpq)
    near = sorted(((lq - a) ** 2 + (lk - c) ** 2, lu) for a, c, lu in pts)[:4]
    if near[0][0] < 1e-12:
        lu = near[0][1]
    else:
        w = [1.0 / d for d, _ in near]
        lu = sum(wi * x for wi, (_, x) in zip(w, near)) / sum(w)
    inside = (min(a for a, _, _ in pts) <= lq <= max(a for a, _, _ in pts)
              and min(c for _, c, _ in pts) <= lk <= max(c for _, c, _ in pts))
    src = "nearest-shape" if dist[0][0] > 0 else "measured" if inside else "extrapolated"
    return _prefill_attn_sol_us(device, queries, kpq, qh, kvh, hd, fph) / math.exp(lu), src, fam


def prefill_sparse_attn_us(device: dict, families: list[str], queries: float, kpq: float, qh: int,
                           hd: int) -> tuple[float, str] | None:
    """Time of one sparse prefill-attention layer (`queries` queries reading `kpq` selected keys each on average) from the
    device's `prefill_sparse_attn_table` ([queries, keys_per_query, q_heads, head_dim, us]): log-log in query-key pairs
    between the points of the same heads and head dim. None outside them: the group keeps its formula."""
    for fam in families:
        pts: dict[float, list[float]] = {}
        for r in device.get("prefill_sparse_attn_table", {}).get(fam, []):
            if (r[2], r[3]) == (qh, hd) and r[4] > 0:
                pts.setdefault(float(r[0] * r[1]), []).append(r[4])
        if pts:
            curve = sorted((x, statistics.median(us)) for x, us in pts.items())
            x = queries * kpq
            if curve[0][0] * (1 - 1e-6) <= x <= curve[-1][0] * (1 + 1e-6):
                return _loglog(curve, min(max(x, curve[0][0]), curve[-1][0])), "measured"
    return None


def _grid_us(pts: list[tuple[float, float, float]], q: float, x: float) -> float | None:
    """Time at (q, x) from measured (q, x, us) points, log-linear in both, only inside the measured points: x between
    two points of the same q on each side of q (or at a measured q). None outside: nothing is extrapolated."""
    by_q: dict[float, list[tuple[float, float]]] = defaultdict(list)
    for pq, px, us in pts:
        by_q[pq].append((px, us))

    def along(arr: list[tuple[float, float]], t: float) -> float | None:
        arr = sorted(arr)
        if not arr[0][0] <= t <= arr[-1][0]:
            return None
        for (a0, u0), (a1, u1) in zip(arr, arr[1:] or arr):
            if a0 <= t <= a1:
                w = 0.0 if a1 == a0 else (math.log(t) - math.log(a0)) / (math.log(a1) - math.log(a0))
                return math.exp(math.log(u0) * (1 - w) + math.log(u1) * w)
        return None

    at_q = [(pq, us) for pq, arr in by_q.items() if (us := along(arr, x)) is not None]
    return along(at_q, q) if at_q else None


def _calls(queries: float, ctx: float, budget_mb: float | None, logits_bytes: float) -> int:
    """Calls vLLM makes for `queries` rows over `ctx` keys: the logits budget splits the query axis (_logits_traffic)."""
    if not budget_mb or ctx <= 0:
        return 1
    return math.ceil(queries / max(1, int(budget_mb * 1024 * 1024 // logits_bytes // ctx)))


def _split_us(pts: list[tuple[float, float, float, float]], queries: float, ctx: float, x: float,
              budget_mb: float | None, logits_bytes: float) -> float | None:
    """Time of `queries` rows from measured (rows, ctx, x, us) points, each timed through vLLM's logits-budget loop.

    Inside the points: _grid_us. Otherwise from the most rows measured below `queries` whose points cover x, only
    where those rows and `queries` both run as several calls of the same size (the budget splits them at every ctx
    used): time in proportion to rows, since the loop runs more of the same calls. Anything else is None."""
    hit = _grid_us([(q, px, us) for q, _, px, us in pts], queries, x)
    if hit is not None or _calls(queries, ctx, budget_mb, logits_bytes) <= 1:
        return hit
    for qm in sorted({q for q, *_ in pts if q < queries}, reverse=True):
        top = [(px, us) for q, c, px, us in pts if q == qm and _calls(q, c, budget_mb, logits_bytes) > 1]
        one = _grid_us([(qm, px, us) for px, us in top], qm, x) if top else None
        if one is not None:
            return one * queries / qm
    return None


def prefill_indexer_us(device: dict, family: str, queries: float, ctx: float, q_heads: int, head_dim: int,
                       clean_logits: bool = True, budget_mb: float | None = None,
                       logits_bytes: float = 4.0) -> float | None:
    """One layer's prefill indexer scoring (scores of `queries` rows over `ctx` keys) from the device's measured
    `prefill_indexer_table`, inside its measured points or above them in calls of the same size (_split_us); else None."""
    rows = [r for r in device.get("prefill_indexer_table", {}).get(family, [])
            if r[2] == q_heads and r[3] == head_dim and bool(r[4]) == clean_logits]
    pts = [(float(r[0]), float(r[1]), float(r[1]), float(r[5])) for r in rows]
    return _split_us(pts, queries, ctx, ctx, budget_mb, logits_bytes) if rows else None


def prefill_topk_us(device: dict, family: str, queries: float, ctx: float, keys_per_q: float, k: int,
                    budget_mb: float | None = None, logits_bytes: float = 4.0) -> float | None:
    """One layer's prefill top-k (best `k` of `keys_per_q` scores on average, per row) from the device's measured
    `prefill_topk_table`, inside its measured points or above them in calls of the same size (_split_us); else None."""
    rows = [r for r in device.get("prefill_topk_table", {}).get(family, []) if r[2] == k]
    pts = [(float(r[0]), float(r[1]), float(r[4] if len(r) > 4 else r[1]), float(r[3])) for r in rows]
    return _split_us(pts, queries, ctx, keys_per_q, budget_mb, logits_bytes) if rows else None


def prefill_gather_us(device: dict, family: str, tokens: float, block_size: int | None = None
                      ) -> tuple[float, str] | None:
    """One call of a kernel that gathers a request's whole cached prefix (`tokens` of it) from the paged cache, from
    the device's measured `prefill_gather_table`: ("measured", log-log between points) inside its points; above the
    most tokens measured, in proportion to tokens ("scaled": the kernel walks the prefix block by block, and the
    bundled points grow at least linearly at their top end); below the fewest, None. With `block_size`, only points
    of that cache block size; without, all of the family's points (their median where two block sizes share a count).
    """
    rows = [r for r in device.get("prefill_gather_table", {}).get(family, [])
            if block_size is None or r[1] == block_size]
    by_n: dict[float, list[float]] = defaultdict(list)
    for n, _, us in rows:
        by_n[float(n)].append(float(us))
    pts = sorted((n, statistics.median(v)) for n, v in by_n.items())
    if not pts or tokens < pts[0][0]:
        return None
    if tokens > pts[-1][0]:
        return pts[-1][1] * tokens / pts[-1][0], "scaled"
    return _loglog(pts, tokens), "measured"


def kernel_selfcheck(device: dict) -> dict:
    """Leave-one-point-out and leave-one-shape-out prediction of every measured MoE and attention row (by family,
    "moe:<family>" / "attn:<family>" / "prefill_attn:<family>"); error = predicted / measured - 1.  Only families with a table appear."""
    out = {}
    for fam, table in device.get("moe_table", {}).items():
        res = []
        for i, r in enumerate(table):
            for mode, rest in (("point", [x for j, x in enumerate(table) if j != i]),
                               ("shape", [x for x in table if (x[3], x[4]) != (r[3], r[4])])):
                if not rest or (mode == "shape" and len({(x[3], x[4]) for x in table}) < 2):
                    continue
                hit = moe_lookup(rest, device, fam, r[0] * r[1], r[5], r[3], r[4], r[2], r[1])
                if hit:
                    res.append({"mode": mode, "pairs": r[0] * r[1], "us": r[6], "pred_us": hit[0], "source": hit[1],
                                "err": hit[0] / r[6] - 1})
        out[f"moe:{fam}"] = res
    for fam, table in device.get("attn_table", {}).items():
        res = []
        for i, r in enumerate(table):
            kb, fp = _attn_defaults(r)
            for mode, rest in (("point", [x for j, x in enumerate(table) if j != i]),
                               ("shape", [x for x in table if tuple(x[3:6]) != tuple(r[3:6])])):
                if not rest or (mode == "shape" and len({tuple(x[3:6]) for x in table}) < 2):
                    continue
                hit = attn_lookup(rest, device, fam, r[0], r[1], r[2], r[3], r[4], r[5], kb, fp)
                if hit:
                    res.append({"mode": mode, "pairs": r[0] * r[2], "us": r[6], "pred_us": hit[0], "source": hit[1],
                                "err": hit[0] / r[6] - 1})
        out[f"attn:{fam}"] = res
    for fam, table in device.get("prefill_attn_table", {}).items():
        res = []
        for i, r in enumerate(table):
            fph = r[6] if len(r) > 6 and r[6] else 4.0 * r[4]
            for mode, rest in (("point", [x for j, x in enumerate(table) if j != i]),
                               ("shape", [x for x in table if tuple(x[2:5]) != tuple(r[2:5])])):
                if not rest or (mode == "shape" and len({tuple(x[2:5]) for x in table}) < 2):
                    continue
                hit = prefill_attn_us(device | {"prefill_attn_table": {fam: rest}}, [fam], r[0], r[1] + (r[0] + 1) / 2,
                                      r[2], r[3], r[4], fph)
                if hit:
                    res.append({"mode": mode, "pairs": r[0], "us": r[5], "pred_us": hit[0], "source": hit[1],
                                "err": hit[0] / r[5] - 1})
        out[f"prefill_attn:{fam}"] = res
    return out


# ---------------------------------------------------------------------------------------------- weight inventory
# Grouped schema: groups of tensors with the same template (numeric path components -> "#"), dtype and shape;
# "n" tensors, "bytes" total; optional "section".
def group_tensors(tensors: dict[str, tuple[str, list, int]], sections: dict[str, tuple[int, int]] | None = None) -> list[dict]:
    """`sections` names decoder-layer ranges, {name: (first, last)}: their tensors are grouped apart under that
    `section`, every other tensor under "main"."""
    acc: dict[tuple, dict] = {}
    hits = dict.fromkeys(sections or {}, 0)
    for name, (dtype, shape, nbytes) in tensors.items():
        sec = ""
        if sections:
            # the decoder's own layer number: a vision tower counts its blocks separately
            lm = _LAYER_RE.search(name)
            layer = int(lm.group(1)) if lm and not _VISION_RE.search(name) else -1
            sec = next((s for s, (lo, hi) in sections.items() if lo <= layer <= hi), "main")
            if sec in hits:
                hits[sec] += 1
        key = (sec, TEMPLATE_RE.sub(".#", name), dtype, tuple(shape))
        g = acc.setdefault(key, ({"section": sec} if sec else {})
                           | {"template": key[1], "dtype": dtype, "shape": list(shape), "n": 0, "bytes": 0})
        g["n"] += 1
        g["bytes"] += nbytes
    empty = [k for k, v in hits.items() if not v]
    if empty:
        raise ServedfloorError(f"--section {', '.join(empty)}: no tensor is in that layer range")
    return [acc[k] for k in sorted(acc)]


_LAYER_RE = re.compile(r"\blayers\.(\d+)\.")
_VISION_RE = re.compile(r"\b(visual|vision\w*)\.")


def parse_sections(specs: list[str]) -> dict[str, tuple[int, int]]:
    """`loop=26-53`, `mtp=78` -> {"loop": (26, 53), "mtp": (78, 78)}."""
    out: dict[str, tuple[int, int]] = {}
    for spec in specs:
        m = re.fullmatch(r"([A-Za-z_][\w-]*)=(\d+)(?:-(\d+))?", spec)
        if not m:
            raise ServedfloorError(f"--section wants NAME=FIRST[-LAST] with layer numbers, e.g. mtp=78 (got {spec!r})")
        lo, hi = int(m[2]), int(m[3] or m[2])
        if m[1] in out or m[1] == "main" or hi < lo or any(lo <= b and a <= hi for a, b in out.values()):
            raise ServedfloorError(f"--section {spec!r}: names must be unique and not 'main', and ranges must not overlap")
        out[m[1]] = (lo, hi)
    return out


_MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024  # matches Hugging Face safetensors limit


def _header_from_file(path: Path) -> dict:
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            raw_n = f.read(8)
            if len(raw_n) < 8:
                raise ServedfloorError(f"safetensors file {path}: truncated header length")
            (n,) = struct.unpack("<Q", raw_n)
            if n > _MAX_SAFETENSORS_HEADER or n > size - 8:
                raise ServedfloorError(f"safetensors file {path}: header length {n} exceeds file bounds")
            hdr = json.loads(f.read(n))
    except (OSError, struct.error, UnicodeDecodeError, ValueError) as e:
        raise ServedfloorError(f"safetensors file {path}: unreadable header ({e})") from None
    if not isinstance(hdr, dict):
        raise ServedfloorError(f"safetensors file {path}: expected JSON object header")
    return hdr


def _header_from_url(url: str) -> dict:
    def get(lo: int, hi: int) -> bytes:
        req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi}", "User-Agent": "servedfloor"})
        for left in (2, 1, 0):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.read()
            except OSError as e:
                # a missing or forbidden file will not appear on a retry; a dropped connection or a 5xx may
                if not left or (isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429):
                    raise
                time.sleep(3 - left)

    try:
        raw_n = get(0, 7)
        if len(raw_n) < 8:
            raise ServedfloorError(f"safetensors URL {url}: truncated header length")
        (n,) = struct.unpack("<Q", raw_n)
        if n == 0 or n > _MAX_SAFETENSORS_HEADER:
            raise ServedfloorError(f"safetensors URL {url}: invalid header length {n}")
        body = get(8, 7 + n)
        if len(body) != n:
            raise ServedfloorError(f"safetensors URL {url}: expected {n} header bytes, got {len(body)}")
        hdr = json.loads(body)
    except ServedfloorError:
        raise
    except (OSError, struct.error, UnicodeDecodeError, ValueError) as e:
        raise ServedfloorError(f"safetensors URL {url}: unreadable header ({e})") from None
    if not isinstance(hdr, dict):
        raise ServedfloorError(f"safetensors URL {url}: expected JSON object header")
    return hdr


def _flatten(headers: list[dict]) -> dict:
    out = {}
    for hdr in headers:
        for k, v in hdr.items():
            if k != "__metadata__":
                if not isinstance(v, dict):
                    raise ServedfloorError(f"safetensors header entry {k!r}: expected JSON object")
                offsets = v.get("data_offsets")
                dtype = v.get("dtype")
                shape = v.get("shape")
                if (not isinstance(offsets, list) or len(offsets) != 2
                        or not all(_is_int(x) for x in offsets) or offsets[0] < 0 or offsets[1] < offsets[0]
                        or not isinstance(dtype, str) or not isinstance(shape, list)):
                    raise ServedfloorError(f"safetensors header entry {k!r}: malformed dtype/shape/data_offsets")
                out[k] = (dtype, shape, offsets[1] - offsets[0])
    return out


def finish_inventory(tensors: dict, source: dict, index_total: int | None,
                     sections: dict[str, tuple[int, int]] | None = None) -> dict:
    groups = group_tensors(tensors, sections)
    if sections:
        source = source | {"sections": {k: list(v) for k, v in sections.items()}}
    return {"schema": "servedfloor-inventory/v1", "source": source, "tensor_count": len(tensors),
            "weight_bytes": sum(g["bytes"] for g in groups), "index_total_size": index_total, "groups": groups}


def inventory_from_hf(repo: str, revision: str, base: str, sections: dict | None = None) -> dict:
    index_url = f"{base}/{repo}/resolve/{revision}/model.safetensors.index.json"
    try:
        with urllib.request.urlopen(urllib.request.Request(index_url, headers={"User-Agent": "servedfloor"}),
                                    timeout=120) as r:
            index = json.loads(r.read())
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise ServedfloorError(f"HuggingFace index {index_url}: unreadable ({e})") from None
    if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
        raise ServedfloorError(f"HuggingFace index {index_url}: missing 'weight_map' object")
    shards = sorted({s for s in index["weight_map"].values() if isinstance(s, str) and s})
    if not shards:
        raise ServedfloorError(f"HuggingFace index {index_url}: empty 'weight_map'")
    # Two small range requests per shard: a 280-shard model takes minutes one shard at a time.
    with ThreadPoolExecutor(max_workers=16) as pool:
        heads = list(pool.map(_header_from_url, (f"{base}/{repo}/resolve/{revision}/{s}" for s in shards)))
    meta = index.get("metadata")
    total = meta.get("total_size") if isinstance(meta, dict) else None
    return finish_inventory(_flatten(heads), {"repo": repo, "revision": revision, "shards": len(shards)}, total,
                            sections)


def inventory_from_dir(d: Path, sections: dict | None = None) -> dict:
    if not d.is_dir():
        raise ServedfloorError(f"--weights-dir {str(d)!r} is not a directory")
    shards = sorted(d.glob("*.safetensors"))
    if not shards:
        raise ServedfloorError(f"no *.safetensors files in {str(d)!r}")
    idx = d / "model.safetensors.index.json"
    total = None
    if idx.exists():
        meta = _read_json(idx, "safetensors index", expect_dict=True).get("metadata")
        if meta is not None and not isinstance(meta, dict):
            raise ServedfloorError(f"safetensors index {idx}: 'metadata' must be a JSON object")
        total = meta.get("total_size") if meta else None
    src = {"weights_dir": str(d), "shards": len(shards)}
    if idx.exists():
        src["index_sha256"] = _sha256(idx)
    return finish_inventory(_flatten([_header_from_file(p) for p in shards]), src, total, sections)


def inventory_from_raw(path: Path, sections: dict | None = None) -> dict:
    """Raw dump {"dir", "index_sha256", "config_sha256", "shards": {shard: {name: [dtype, shape, bytes]}}}."""
    _need_file(path, "raw inventory")
    raw = _read_json(path, "raw inventory", expect_dict=True)
    if not isinstance(raw.get("shards"), dict):
        raise ServedfloorError(f"raw inventory {path}: missing 'shards' object")
    tensors: dict[str, tuple[str, list, int]] = {}
    for sname, s in raw["shards"].items():
        if not isinstance(s, dict):
            raise ServedfloorError(f"raw inventory {path}: shard {sname!r} must be a JSON object")
        for k, v in s.items():
            if not (isinstance(v, list) and len(v) == 3 and isinstance(v[0], str)
                    and isinstance(v[1], list) and all(_is_int(dim) and dim >= 0 for dim in v[1])
                    and _is_int(v[2]) and v[2] >= 0):
                raise ServedfloorError(f"raw inventory {path}: shard {sname!r} tensor {k!r} must be [dtype, shape, bytes]")
            tensors[k] = (v[0], v[1], v[2])
    src = {k: raw.get(k) for k in ("dir", "index_sha256", "config_sha256")} | {"shards": len(raw["shards"])}
    return finish_inventory(tensors, src, raw.get("index_total_size"), sections)


# ------------------------------------------------------------------------------------------------- model spec
def _elems(shape: list, factor: int) -> int:
    return math.prod(shape) * factor


def served_bytes(fmt: str, shape: list, factor: int, n: int) -> int:
    """Bytes of `n` matrices of logical shape `shape` (packed factor applied to the last axis) in a served format."""
    logical = list(shape[:-1]) + [shape[-1] * factor]
    e = math.prod(logical)
    rows, cols = (logical[-2], logical[-1]) if len(logical) >= 2 else (1, logical[-1])
    lead = math.prod(logical[:-2]) if len(logical) > 2 else 1
    if fmt == "bf16":
        return 2 * e * n
    if fmt == "fp8_block128":  # 1 B/elem + one F32 scale per 128x128 block
        return n * (e + lead * math.ceil(rows / 128) * math.ceil(cols / 128) * 4)
    if fmt == "fp8_block32_e8m0":  # 1 B/elem + one E8M0 byte per 32x32 block
        return n * (e + lead * math.ceil(rows / 32) * math.ceil(cols / 32))
    if fmt == "mxfp4":  # 0.5 B/elem + one E8M0 byte per 32 elements along K
        return n * (e // 2 + lead * rows * math.ceil(cols / 32))
    if fmt == "skip":
        return 0
    raise ServedfloorError(f"unknown served format {fmt!r}")


def _resolve(arg: str | Path, kind: str, suffix: str) -> Path:
    """A path, or a bare name looked up in $SERVEDFLOOR_<KIND>S (os.pathsep list) and the bundled <kind>s/ dir."""
    p = Path(arg)
    try:
        if p.is_file():
            return p
    except (OSError, ValueError) as e:
        raise ServedfloorError(f"cannot access {kind} {arg!r}: {getattr(e, 'strerror', None) or e}") from None
    dirs = [Path(d) for d in os.environ.get(f"SERVEDFLOOR_{kind.upper()}S", "").split(os.pathsep) if d]
    for d in dirs + [HERE / f"{kind}s"]:
        try:
            if (d / f"{arg}{suffix}").is_file():
                return d / f"{arg}{suffix}"
        except (OSError, ValueError):
            continue
    names = [str(d) for d in dirs] + [f"bundled {kind}s"]
    raise ServedfloorError(f"no {kind} {arg!r}: not a file and not in {names}")


class Model:
    """Roles, sections and served formats from a model TOML (docs/model-spec.md) applied to a grouped inventory."""

    def __init__(self, spec_path: str | Path, scenario: str | None = None):
        spec_path = _resolve(spec_path, "model", ".toml")
        self.path = spec_path
        try:
            self.spec = tomllib.loads(spec_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
            raise ServedfloorError(f"model spec {spec_path}: {e}") from None
        missing = [k for k in ("inventory", "roles", "parallel", "hidden_size") if k not in self.spec]
        if missing:
            raise ServedfloorError(f"model spec {spec_path}: missing {', '.join(missing)} (see docs/model-spec.md)")
        if not isinstance(self.spec["inventory"], str) or not self.spec["inventory"]:
            raise ServedfloorError(f"model spec {spec_path}: 'inventory' must be a non-empty string")
        if not _is_int(self.spec["hidden_size"]) or self.spec["hidden_size"] < 1:
            raise ServedfloorError(f"model spec {spec_path}: 'hidden_size' must be an integer >= 1")
        if "name" in self.spec and not isinstance(self.spec["name"], str):
            raise ServedfloorError(f"model spec {spec_path}: 'name' must be a string")
        self.spec.setdefault("name", spec_path.stem)
        layers = self.spec.get("layers")
        if not isinstance(layers, dict) or not _is_int(layers.get("target")) or layers["target"] < 1:
            raise ServedfloorError(f"model spec {spec_path}: [layers] requires integer 'target' >= 1")
        for tname in ("roles", "parallel", "sections", "section_alias", "packed", "served", "compute_format",
                      "gemm", "gemm_overrides", "fold", "kernels", "activations", "sampling"):
            if tname in self.spec and not isinstance(self.spec[tname], dict):
                raise ServedfloorError(f"model spec {spec_path}: {tname!r} must be a table")
        self.scenario = scenario or self.spec.get("default_scenario")
        inv_path = (spec_path.parent / self.spec["inventory"]).resolve()
        self.inventory = _read_json(inv_path, "inventory", expect_dict=True)
        if not isinstance(self.inventory.get("groups"), list):
            raise ServedfloorError(f"inventory {inv_path}: missing 'groups' list")
        if not all(isinstance(self.spec["parallel"].get(k), list) for k in ("tp_split", "replicated")):
            raise ServedfloorError(f"model spec {spec_path}: [parallel] needs 'tp_split' and 'replicated' lists")
        try:
            roles = [(re.compile(p), r) for p, r in self.spec["roles"].items()]
            sections = [(re.compile(p), s) for p, s in self.spec.get("sections", {}).items()]
            alias = self.spec.get("section_alias", {})
            self.packed = [(re.compile(p), int(f)) for p, f in self.spec.get("packed", {}).items()]
            qscale = self.spec.get("quant_scale", r"(?!)")
            if not isinstance(qscale, str):
                raise ServedfloorError(f"model spec {spec_path}: 'quant_scale' must be a string")
            self.scale_re = re.compile(qscale)
        except (re.error, TypeError, ValueError) as e:
            raise ServedfloorError(f"model spec {spec_path}: invalid regex or packed factor ({e})") from None
        served = dict(self.spec.get("served", {}))
        if self.scenario:
            for sc in self._scenario_chain(spec_path):
                served |= sc.get("served", {})
                for table in ("compute_format", "gemm", "gemm_overrides", "fold", "parallel", "kernels",
                              "activations", "sampling"):
                    if table in sc:
                        self.spec[table] = dict(self.spec.get(table, {})) | sc[table]
                if "calibrated_on" in sc:  # a scenario that re-declares counts names its own source, whole
                    self.spec["calibrated_on"] = dict(sc["calibrated_on"])
                if "kv_groups" in sc:
                    self.spec["kv_groups"] = list(sc["kv_groups"])
                if "bmm_ops" in sc:
                    self.spec["bmm_ops"] = list(sc["bmm_ops"])
                if "diagnose_rules" in sc:
                    self.spec["diagnose_rules"] = list(sc["diagnose_rules"])
        self.served = served
        # Layers a step runs more than once (a looped model): their tensors are read, and their kernels launched, every
        # time. The groups below count executions; `stored` keeps the checkpoint's count for params().
        repeats = self._repeats(spec_path)
        merged: dict[tuple, dict] = {}
        unmatched = []
        for g in self.inventory["groups"]:
            name = g["template"]
            role = next((r for p, r in roles if p.search(name)), None)
            if role is None:
                unmatched.append(name)
                continue
            sec = alias.get(g.get("section"), g.get("section")) or next(
                (s for p, s in sections if p.search(name)), "target")
            factor = next((f for p, f in self.packed if p.search(name)), 1)
            runs, keep = repeats.get(g.get("section"), (1, ()))
            runs = 1 if role in keep else runs
            row = g | {"role": role, "sec": sec, "factor": factor, "is_scale": bool(self.scale_re.search(name)),
                       "n": g["n"] * runs, "bytes": g["bytes"] * runs, "stored": g["n"]}
            # one tensor template of one section is one kernel, whichever source sections its layers came from
            key = (sec, name, g["dtype"], tuple(g["shape"]))
            if key in merged:
                for f in ("n", "bytes", "stored"):
                    merged[key][f] += row[f]
            else:
                merged[key] = row
        self.groups: list[dict] = list(merged.values())
        if repeats and not unmatched:
            self._check_repeats(spec_path)
        if unmatched:
            raise ServedfloorError(f"{spec_path}: {len(unmatched)} tensor groups match no role, e.g. {unmatched[:3]}")
        known = set(self.spec["parallel"]["tp_split"]) | set(self.spec["parallel"]["replicated"]) | set(
            self.spec["parallel"].get("lookup", [])) | set(self.spec["parallel"].get("unread", [])) | {"expert"}
        stray = {g["role"] for g in self.groups} - known
        if stray:
            raise ServedfloorError(f"{spec_path}: roles {sorted(stray)} have no parallel class")
        for sec, pats in self.spec.get("fold", {}).items():  # a fold pattern that folds nothing is a typo, not a no-op
            if sec == "decode_only":
                continue
            names = [g["template"] for g in self.groups if g["sec"] == sec and not g["is_scale"]]
            for pat in pats:
                rx = re.compile(pat)
                if not any(rx.search(nm) for nm in names):
                    warnings.warn(f"{spec_path.name}: [fold] {sec} pattern {pat!r} matches no tensor group in that "
                                  f"section (scenario {self.scenario!r}); nothing is folded by it", stacklevel=2)

    def _repeats(self, spec_path) -> dict[str, tuple[int, tuple]]:
        """`[[repeat]]`: {inventory section: (runs per step, roles that still run once)}."""
        out: dict[str, tuple[int, tuple]] = {}
        entries = self.spec.get("repeat", [])
        have = {g.get("section") for g in self.inventory["groups"]}
        roles = set(self.spec["roles"].values())
        if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
            raise ServedfloorError(f"model spec {spec_path}: 'repeat' must be an array of tables ([[repeat]])")
        for e in entries:
            sec, runs, once = e.get("section"), e.get("runs"), e.get("once", [])
            if sec not in have or sec is None or sec in out:
                raise ServedfloorError(f"model spec {spec_path}: [[repeat]] section {sec!r} is not an inventory section, or is given twice")
            if not _is_int(runs) or runs < 1:
                raise ServedfloorError(f"model spec {spec_path}: [[repeat]] runs must be an integer >= 1 (got {runs!r})")
            if not isinstance(once, list) or set(once) - roles:
                raise ServedfloorError(f"model spec {spec_path}: [[repeat]] once must list roles of this spec (got {once!r})")
            out[sec] = (runs, tuple(once))
        return out

    def _check_repeats(self, spec_path) -> None:
        """With [[repeat]] the hand-written moe_layers must be the executed count."""
        for sec, e in self.spec.get("experts", {}).items():
            per_tensor = [g["n"] for g in self.groups if g["sec"] == sec and g["role"] == "expert" and not g["is_scale"]]
            want = int(e["num_experts"]) * int(e["moe_layers"])
            if per_tensor and max(per_tensor) == min(per_tensor) and per_tensor[0] % int(e["num_experts"]) == 0 \
                    and per_tensor[0] != want:
                raise ServedfloorError(f"model spec {spec_path}: [experts.{sec}] moe_layers = {e['moe_layers']}, but the inventory "
                                       f"with [[repeat]] runs {per_tensor[0] // int(e['num_experts'])} MoE layers")

    def _scenario_chain(self, spec_path) -> list[dict]:
        """The selected scenario preceded by the scenarios it `extends` (parents first)."""
        chain, name = [], self.scenario
        while name:
            sc = self.spec.get("scenarios", {}).get(name)
            if sc is None or any(sc is c for c in chain):
                raise ServedfloorError(f"{spec_path}: no scenario {name!r}" if sc is None
                                       else f"{spec_path}: scenario {name!r} extends itself")
            chain.insert(0, sc)
            name = sc.get("extends")
        return chain

    def compute_format(self, role: str, sec: str, default: str | None = None) -> str | None:
        cf = self.spec.get("compute_format", {})
        return cf.get(f"{sec}.{role}", cf.get(role, default))

    def group_served_bytes(self, g: dict) -> int:
        fmt = self.served.get(f"{g['sec']}.{g['role']}", self.served.get(g["role"], "checkpoint"))
        if fmt == "checkpoint":
            return g["bytes"]
        if g["is_scale"]:  # recomputed together with its weight
            return 0
        return served_bytes(fmt, g["shape"], g["factor"], g["n"])

    def role_bytes(self, role: str, sec: str | None = None, served: bool = True) -> int:
        return sum((self.group_served_bytes(g) if served else g["bytes"]) for g in self.groups
                   if g["role"] == role and (sec is None or g["sec"] == sec))

    def matmul_elems(self, role: str, sec: str) -> int:
        return sum(_elems(g["shape"], g["factor"]) * g["n"] for g in self.groups
                   if g["role"] == role and g["sec"] == sec and len(g["shape"]) >= 2 and not g["is_scale"])

    def expert_cfg(self, sec: str) -> dict | None:
        return self.spec.get("experts", {}).get(sec)

    def expert_dims(self, sec: str) -> tuple[int, int] | None:
        """(intermediate width, hidden size) of one routed expert, from its 2-D weight shapes."""
        h = int(self.spec["hidden_size"])
        dims = {d for g in self.groups if g["role"] == "expert" and g["sec"] == sec and not g["is_scale"]
                and len(g["shape"]) == 2 for d in (g["shape"][0], g["shape"][1] * g["factor"])}
        other = sorted(dims - {h})
        return (other[0], h) if other and h in dims else None

    def fused_shared_count(self, sec: str) -> int:
        """Number of shared experts fused inside the MoE kernel for `sec` (0 when shared experts run separately)."""
        e = self.expert_cfg(sec)
        if not e:
            return 0
        inc = self.spec.get("kernels", {}).get("moe_includes", [])
        if "shared" not in inc:
            return 0
        has_shared = any(g["role"] == "shared" and g["sec"] == sec and not g["is_scale"] for g in self.groups)
        if not has_shared:
            return 0
        return int(e.get("shared_experts", 1))

    def per_expert_bytes(self, sec: str) -> float:
        e = self.expert_cfg(sec)
        return self.role_bytes("expert", sec) / (int(e["num_experts"]) * int(e["moe_layers"]))

    def params(self) -> dict:
        lookup = set(self.spec["parallel"].get("lookup", [])) | set(self.spec["parallel"].get("unread", []))
        total = expert_active = expert = skipped = 0.0
        for g in self.groups:
            if g["is_scale"]:
                continue
            n = _elems(g["shape"], g["factor"]) * g["stored"]
            total += n
            if g["role"] == "expert":
                e = self.expert_cfg(g["sec"])
                expert += n
                expert_active += n * int(e["top_k"]) / int(e["num_experts"])
            elif g["role"] in lookup:
                skipped += n
        return {"total": total, "active_excl_lookup": total - expert + expert_active - skipped,
                "expert": expert, "lookup_or_unread": skipped}


def expert_touch(num_experts: int, top_k: int, tokens: float) -> float:
    """Expected distinct experts per layer under independent uniform top-k routing: E·[1−(1−k/E)^M]."""
    return num_experts * (1.0 - (1.0 - top_k / num_experts) ** tokens)


def _logits_traffic(g: dict, queries: float, keys_per_q: float, read_keys: float, per_tok: float,
                    cached: int | None = None) -> tuple[float, float, int]:
    """Score-matrix and key re-read bytes per layer of an index group that declares `logits_bytes`.

    A sparse-attention indexer writes one score per (query, visible key) and its top-k kernel reads them back:
    2 x queries x keys_per_q x logits_bytes per layer, on vLLM's path, where the scores are materialised at full key
    granularity. In prefill (`cached` given), `logits_budget_mb` (vLLM's VLLM_SPARSE_INDEXER_MAX_LOGITS_MB, 512 MiB by
    default) splits the chunk on the query axis when queries x read_keys scores exceed it; each sub-chunk but the last
    reads the keys visible to its last query again.
    Returns (score bytes, key re-read bytes, sub-chunks).
    """
    lb = float(g.get("logits_bytes", 0))
    if lb <= 0 or queries <= 0:
        return 0.0, 0.0, 1
    scores = 2.0 * queries * keys_per_q * lb
    if cached is None or "logits_budget_mb" not in g or read_keys <= 0:
        return scores, 0.0, 1
    max_q = max(1, int(float(g["logits_budget_mb"]) * 1024 * 1024 // lb // read_keys))
    n_sub = math.ceil(queries / max_q)
    div = int(g.get("ctx_div", 1))
    reread = sum(math.ceil((cached + (j + 1) * max_q) / div) for j in range(n_sub - 1)) * per_tok
    return scores, reread, n_sub


def kv_bytes(model: Model, sec: str, ctx: int, tp: int, requests: int, rows: int, per: str | None,
             device: dict | None = None) -> tuple[float, list, float, float]:
    """KV/index bytes read per rank, plus attention FLOPs and their time at the group's compute peak.

    Bytes follow `per` (row = every verified query reads, request = reused across a request's query block); FLOPs are
    always per query row: rows x layers x span x heads-per-rank x flops_per_head_token.
    """
    total, detail, flops, t_comp = 0.0, [], 0.0, 0.0
    for g in model.spec.get("kv_groups", []):
        if g.get("section", "target") != sec:
            continue
        if "span" in g:
            span = min(ctx, int(g["span"]))
        elif "ctx_div" in g:
            span = math.ceil(ctx / int(g["ctx_div"]))
        else:
            span = ctx
        if "kv_heads" in g:
            heads_per_rank = max(1, math.ceil(int(g["kv_heads"]) / tp))
            per_tok = 2 * heads_per_rank * int(g["head_dim"]) * float(g.get("kv_bytes", 2))
        else:  # raw bytes/token/layer, replicated on every rank (MLA latent rows, index keys)
            per_tok = float(g["bytes_per_token"])
        mode = per or g.get("per", "request")
        readers = requests * (rows if mode == "row" else 1)
        b = readers * int(g["layers"]) * span * per_tok
        sc, _, _ = _logits_traffic(g, requests * rows, span, span, per_tok)
        b += int(g["layers"]) * sc
        f = 0.0
        if "q_heads" in g:
            qh = int(g["q_heads"])
            heads = max(1, math.ceil(qh / tp)) if g.get("q_heads_split", True) else qh
            fpht = float(g.get("flops_per_head_token", 4 * int(g.get("head_dim", 0))))
            f = requests * rows * int(g["layers"]) * span * heads * fpht
            if device is not None and f:
                t_comp += f / (_peak_tflops(device, COMPUTE_FAMILY[g.get("attn_format", "bf16")]) * 1e12)
        detail.append({"section": sec, "group": g.get("name", ""), "layers": g["layers"], "span": span,
                       "compute_family": COMPUTE_FAMILY[g.get("attn_format", "bf16")] if f else None,
                       "readers": readers, "bytes": b, "flops": f, "score_bytes": int(g["layers"]) * sc})
        total += b
        flops += f
    return total, detail, flops, t_comp


def _pass_bytes(model: Model, sec: str, *, tp: int, ep: int, tokens: float, touch: float | None,
                rank_touch: float | None, pairs: float | None, reread: list[str]) -> dict:
    par = model.spec["parallel"]
    split, repl = set(par["tp_split"]), set(par["replicated"])
    out: dict[str, float] = defaultdict(float)
    for g in model.groups:
        if g["sec"] != sec or g["role"] == "expert":
            continue
        b = model.group_served_bytes(g)
        if g["role"] in split:
            out[g["role"]] += b / tp
        elif g["role"] in repl:
            out[g["role"]] += b
        elif g["role"] in par.get("lookup", []):
            if g["shape"] and len(g["shape"]) >= 2:
                out[g["role"]] += min(g["shape"][0], tokens) * b / (g["shape"][0] * g["n"])
    for role in reread:  # e.g. the shared LM head scanned again by a draft pass
        b = model.role_bytes(role)
        out[f"{role}(reread)"] += b / tp if role in split else b
    e = model.expert_cfg(sec)
    if not e:
        if touch is not None or rank_touch is not None or pairs is not None:
            raise ServedfloorError(f"model {model.spec['name']} has no {sec} MoE experts for measured routing")
    if e:
        per = model.per_expert_bytes(sec)
        shard = ep if ep > 1 else tp  # EP: whole experts on ep ranks; else each expert TP-sharded
        layers = int(e["moe_layers"])
        num_exp = int(e["num_experts"])
        local_exp = max(1, num_exp // (ep if ep > 1 else 1))
        if touch is not None and touch > num_exp:
            raise ServedfloorError(f"expert_touch ({touch}) exceeds {sec} num_experts ({num_exp})")
        if rank_touch is not None and rank_touch > local_exp:
            raise ServedfloorError(f"rank_touch ({rank_touch}) exceeds {sec} experts per rank ({local_exp})")
        if pairs is not None and pairs > layers * num_exp + 1e-9:
            raise ServedfloorError(f"touch_pairs ({pairs}) exceeds {sec} layers * num_experts ({layers * num_exp})")
        if rank_touch is not None:  # busiest rank's distinct experts per layer (measured), whole experts
            out["expert"] = per * layers * rank_touch * (1 if ep > 1 else 1 / tp)
        elif pairs is not None:  # measured distinct expert-layer pairs over the pass
            out["expert"] = per * pairs / shard
        else:
            t = touch if touch is not None else expert_touch(num_exp, int(e["top_k"]), tokens)
            out["expert"] = per * layers * t / shard
        out["_touch"] = touch if touch is not None else (
            expert_touch(num_exp, int(e["top_k"]), tokens) if pairs is None and rank_touch is None else -1)
    return dict(out)


def _logits_roles(model: Model) -> set:
    return set(model.spec.get("logits_roles", ["lm_head"]))


def _matmul_work(model: Model, sec: str, tokens: float, tp: int, ep: int, logits_rows: float | None, *,
                 decode: bool = False):
    """Yield role, modeled compute family and useful FLOPs for one rank and pass."""
    split = set(model.spec["parallel"]["tp_split"])
    # Absorbed MLA: two BF16 BMMs replace a single FP8 kv_b_proj. Only transfer work when the
    # declared replacement covers the exact per-rank shape. An incomplete scenario retains the role format.
    replacements = defaultdict(lambda: defaultdict(float))
    if decode and model.spec.get("bmm_ops"):
        ops = [op for op in _bmm_ops(model, sec, tp) if op["replaces"]]
        for group in model.groups:
            if group["sec"] != sec or group["is_scale"] or len(group["shape"]) != 2 or group["role"] == "expert":
                continue
            matched = [op for op in ops if re.search(op["replaces"], group["template"])]
            if not matched:
                continue
            role = group["role"]
            original = _elems(group["shape"], group["factor"]) * group["n"] / (tp if role in split else 1)
            sizes = [op["b"] * op["n"] * op["k"] * op["calls"] for op in matched]
            if sum(sizes) == original and all(op["dtype"] in COMPUTE_FAMILY for op in matched):
                for op, size in zip(matched, sizes):
                    replacements[role][COMPUTE_FAMILY[op["dtype"]]] += size
    for role in dict.fromkeys(k.split(".", 1)[-1] for k in model.spec.get("compute_format", {})):
        fmt = model.compute_format(role, sec)
        if fmt is None:
            continue
        el = model.matmul_elems(role, sec)
        if not el:
            continue
        if role == "expert":
            e = model.expert_cfg(sec)
            el = el / int(e["num_experts"]) * int(e["top_k"]) / (ep if ep > 1 else tp)
        elif role in split:
            el /= tp
        rows = logits_rows if (logits_rows is not None and role in _logits_roles(model)) else tokens
        for family, size in replacements.get(role, {}).items():
            el -= size
            yield role, family, 2.0 * rows * size
        if el:
            yield role, COMPUTE_FAMILY[fmt], 2.0 * rows * el


def _compute_s(model: Model, device: dict, sec: str, tokens: float, tp: int, ep: int,
               logits_rows: float | None = None, *, decode: bool = False) -> tuple[float, float]:
    flops = t = 0.0
    for _, family, f in _matmul_work(model, sec, tokens, tp, ep, logits_rows, decode=decode):
        flops += f
        t += f / (_peak_tflops(device, family) * 1e12)
    return flops, t


def decode_step(model: Model, device: dict, *, tp: int, ep: int, batch: int, ctx: int, rows: int | float = 1,
                yield_: float | None = None, touch: float | None = None, rank_touch: float | None = None,
                touch_pairs: float | None = None, draft_touch_pairs: float | None = None,
                draft_touch: float | None = None, draft_rank_touch: float | None = None,
                kv_per: str | None = None, board: bool = False, stream: bool = False,
                ar_us: float | None = None) -> dict:
    """One engine step: a target pass verifying `rows` token rows per request, then the spec's draft passes."""
    _need_positive(tp=tp, ep=ep, batch=batch, ctx=ctx)
    if not _is_finite(rows) or rows < 1:
        raise ServedfloorError(f"--rows must be >= 1 (got {rows!r})")
    rows = int(rows) if float(rows).is_integer() else float(rows)
    _check_yield(yield_, rows)
    _need_nonneg_finite(ar_us=ar_us, touch_pairs=touch_pairs, draft_touch_pairs=draft_touch_pairs)
    _need_pos_finite(expert_touch=touch, rank_touch=rank_touch,
                     draft_expert_touch=draft_touch, draft_rank_touch=draft_rank_touch)
    if kv_per not in (None, "row", "request"):
        raise ServedfloorError(f"kv_per must be 'row' or 'request' (got {kv_per!r})")
    spec = model.spec
    parts: dict[str, float] = defaultdict(float)
    kv_detail: list = []
    flops = t_comp = 0.0
    tok_t = batch * rows
    tgt = _pass_bytes(model, "target", tp=tp, ep=ep, tokens=tok_t, touch=touch, rank_touch=rank_touch,
                      pairs=touch_pairs, reread=[])
    touched = tgt.pop("_touch", None)
    for k, v in tgt.items():
        parts[k] += v
    kv, det, af, at = kv_bytes(model, "target", ctx, tp, batch, rows, kv_per, device)
    for x in det:
        x["pass"] = 0
    parts["kv:target"] += kv
    kv_detail += det
    f, t = _compute_s(model, device, "target", tok_t, tp, ep)
    flops, t_comp, t_attn = flops + f + af, t_comp + t + at, at

    d = spec.get("draft")
    draft_rows, draft_pass_bytes = [], []
    # logits_rows = "request": a draft pass needs logits for one row per request (sequential MTP drafts one token from
    # the last row), not for every row it runs over (a pass that drafts several tokens at once).
    draft_logits = batch if (d or {}).get("logits_rows") == "request" else None
    if (draft_touch is not None or draft_rank_touch is not None or draft_touch_pairs is not None) and not model.expert_cfg("draft"):
        raise ServedfloorError(f"model {model.spec['name']} has no draft MoE experts for draft measured routing")
    if d:
        passes = int(d["passes"])
        first = rows if d.get("first_rows") == "target" else int(d.get("first_rows", d.get("rows", 1)))
        rest = int(d.get("rows", 1))
        draft_rows = [first] + [rest] * (passes - 1)
        for i, r in enumerate(draft_rows):
            pairs = None
            if draft_touch_pairs is not None:
                pairs = draft_touch_pairs / passes
            pb = _pass_bytes(model, "draft", tp=tp, ep=ep, tokens=batch * r,
                             touch=draft_touch if draft_touch_pairs is None else None,
                             rank_touch=draft_rank_touch if draft_touch_pairs is None else None,
                             pairs=pairs, reread=list(d.get("reread", [])))
            pb.pop("_touch", None)
            draft_pass_bytes.append(dict(pb))
            for k, v in pb.items():
                parts[f"draft:{k}"] += v
            kv, det, af, at = kv_bytes(model, "draft", ctx, tp, batch, r, kv_per, device)
            for x in det:
                x["pass"] = i
            parts["kv:draft"] += kv
            kv_detail += det
            f, t = _compute_s(model, device, "draft", batch * r, tp, ep, logits_rows=draft_logits)
            flops, t_comp, t_attn = flops + f + af, t_comp + t + at, t_attn + at
    if draft_touch_pairs is not None:
        parts["draft:expert"] = model.per_expert_bytes("draft") * draft_touch_pairs / (ep if ep > 1 else tp)

    total = sum(parts.values())
    bw = _read_gbps(device, board, stream) * 1e9
    bw_mfma = _read_gbps_for_op(device, "mfma", board=board, stream=stream) * 1e9
    bw_stream = _read_gbps_for_op(device, "stream", board=board, stream=stream) * 1e9
    t_mem = total / bw
    stream_roles = {"small", "embedding", "markov_w1", "mhc"}
    stream_bytes = sum(
        v for k, v in parts.items()
        if k.startswith("kv:") or k.split(":", 1)[-1] in stream_roles
    )
    t_mem_op_aware = (total - stream_bytes) / bw_mfma + stream_bytes / bw_stream

    ar_t, ar_d = _allreduce_count(spec)
    n_ar = ar_t + ar_d * len(draft_rows)
    hidden = int(spec["hidden_size"])
    ar_bytes = tok_t * hidden * 2
    ar_src = "given"
    if ar_us is not None:
        t_comm = n_ar * ar_us * 1e-6
    elif tp > 1 and n_ar:  # each pass's all-reduces carry that pass's rows
        ar_us, ar_src = collective_us(device, "allreduce", tp, ar_bytes)
        if ar_us is None:
            _warn_no_collectives(device, tp)
        t_comm = ar_t * (ar_us or 0.0) * 1e-6
        for r in draft_rows:
            a_i = collective_us(device, "allreduce", tp, batch * r * hidden * 2)[0] if ar_d else 0.0
            t_comm += ar_d * (a_i or 0.0) * 1e-6
    else:
        ar_us, ar_src, t_comm = 0.0, "none", 0.0

    t_roofline = max(t_mem, t_comp)
    out_tokens = batch * (yield_ if yield_ is not None else rows)
    out_dict = {
        "tp": tp, "ep": ep, "batch": batch, "rows": rows, "ctx": ctx, "scenario": model.scenario,
        "draft_rows": draft_rows, "draft_pass_bytes": draft_pass_bytes, "yield": yield_ if yield_ is not None else rows,
        "logits_rows": [None] + [draft_logits] * len(draft_rows),
        "pass_tokens": [tok_t] + [batch * r for r in draft_rows], "out_tokens": out_tokens,
        "experts_touched_per_layer": None if touched in (None, -1) else round(touched, 2),
        "bytes_per_rank": {k: round(v) for k, v in sorted(parts.items())},
        "kv_groups": kv_detail,
        "total_gb_per_rank": total / 1e9,
        "flops_per_rank": flops,
        "bandwidth_gbps": bw / 1e9,
        "bandwidth_mfma_gbps": bw_mfma / 1e9,
        "bandwidth_stream_gbps": bw_stream / 1e9,
        "t_mem_ms": t_mem * 1e3, "t_mem_op_aware_ms": t_mem_op_aware * 1e3,
        "t_compute_ms": t_comp * 1e3, "t_attention_compute_ms": t_attn * 1e3,
        "allreduce": {"per_step": n_ar, "bytes": ar_bytes, "us_each": ar_us, "source": ar_src},
        "t_comm_ms": t_comm * 1e3,
        "roofline_ms": t_roofline * 1e3,
        "roofline_plus_comm_ms": (t_roofline + t_comm) * 1e3,
        "binding": "memory" if t_mem >= t_comp else "compute",
        "tok_per_s_at_roofline": out_tokens / t_roofline if t_roofline else None,
        "tok_per_s_at_roofline_plus_comm": out_tokens / (t_roofline + t_comm) if t_roofline + t_comm else None,
    }
    if model.expert_cfg("draft"):
        out_dict["draft_routing"] = ("measured" if any(x is not None for x in (draft_touch, draft_rank_touch, draft_touch_pairs))
                                     else "uniform")
    return out_dict


def _mean_capped(cached: int, chunk: int, span: int) -> float:
    """Mean over the chunk's queries i = 1..chunk of min(cached + i, span) (causal, window or top-k capped)."""
    if chunk <= 0:
        return 0.0
    if cached >= span:
        return float(span)
    free = min(chunk, span - cached)  # queries whose full causal history fits in the span
    total = free * cached + free * (free + 1) / 2 + (chunk - free) * span
    return total / chunk


def _q_split(g: dict, q_split: bool | None) -> bool:
    """Whether a prefill chunk's queries of this group are split across the TP ranks (`prefill_q_split`).

    Only a group whose heads are not split (`q_heads_split = false`, e.g. a replicated sparse-attention indexer) can
    split its queries instead; `q_split` (the `prefill --prefill-q-split` switch) overrides the group's own field.
    """
    if g.get("q_heads_split", True):
        return False
    return bool(g.get("prefill_q_split", False)) if q_split is None else q_split


def prefill_kv(model: Model, sec: str, chunk: int, cached: int, tp: int,
               device: dict | None = None, q_split: bool | None = None) -> tuple[float, list, float, float]:
    """KV/index bytes and attention FLOPs of one prefill chunk of `chunk` new tokens after `cached` cached tokens.

    Reads every cached key the chunk can see once (lower bound for tiled attention), writes the chunk's own rows, and
    charges causal attention: each new token attends to on average cached + (chunk + 1) / 2 keys, capped by the
    group's span (window / top-k) or divided by ctx_div. A group that splits its queries across the TP ranks
    (`_q_split`) scores ceil(chunk / tp) of them per rank with all its heads, and still reads every visible key.
    """
    total, detail, flops, t_comp = 0.0, [], 0.0, 0.0
    for g in model.spec.get("kv_groups", []):
        if g.get("section", "target") != sec:
            continue
        seen = cached + chunk
        avg = cached + (chunk + 1) / 2
        if "span" in g:
            read_keys, keys_per_q, written = min(seen, int(g["span"]) + chunk), _mean_capped(cached, chunk, int(g["span"])), chunk
        elif "ctx_div" in g:
            div = int(g["ctx_div"])
            read_keys, keys_per_q, written = math.ceil(seen / div), avg / div, math.ceil(chunk / div)
        else:
            read_keys, keys_per_q, written = seen, avg, chunk
        if "kv_heads" in g:
            heads_per_rank = max(1, math.ceil(int(g["kv_heads"]) / tp))
            per_tok = 2 * heads_per_rank * int(g["head_dim"]) * float(g.get("kv_bytes", 2))
        else:
            per_tok = float(g["bytes_per_token"])
        split_q = _q_split(g, q_split)
        queries = math.ceil(chunk / tp) if split_q else chunk
        sc, rr, n_sub = _logits_traffic(g, queries, keys_per_q, read_keys, per_tok, cached)
        b = int(g["layers"]) * ((read_keys + written) * per_tok + sc + rr)
        f = 0.0
        if "q_heads" in g:
            qh = int(g["q_heads"])
            heads = max(1, math.ceil(qh / tp)) if g.get("q_heads_split", True) else qh
            fpht = float(g.get("flops_per_head_token", 4 * int(g.get("head_dim", 0))))
            f = queries * int(g["layers"]) * keys_per_q * heads * fpht
            if device is not None and f:
                t_comp += f / (_peak_tflops(device, COMPUTE_FAMILY[g.get("attn_format", "bf16")]) * 1e12)
        d = {"section": sec, "group": g.get("name", ""), "layers": g["layers"], "span": keys_per_q,
             "readers": chunk, "bytes": b, "flops": f, "written_tokens": written,
             "score_bytes": int(g["layers"]) * sc, "logits_subchunks": n_sub,
             # looked up in a measured prefill-indexer table by kernel_estimate; prefill_bytes / prefill_flops are the
             # part such a lookup replaces once decode rows are merged into the group (_merge_kv)
             "queries": queries, "read_keys": read_keys, "prefill_bytes": b, "prefill_flops": f}
        if split_q:
            d["q_split"] = True
        detail.append(d)
        total += b
        flops += f
    return total, detail, flops, t_comp


def prefill_step(model: Model, device: dict, *, tp: int, ep: int, chunk: int, cached: int = 0,
                 decode_batch: int = 0, decode_rows: int = 1, decode_ctx: int | None = None,
                 decode_yield: float | None = None, kv_per: str | None = None, touch: float | None = None,
                 draft_touch: float | None = None, ar_us: float | None = None,
                 q_split: bool | None = None) -> dict:
    """One scheduler step that prefills `chunk` new tokens after `cached` cached tokens, optionally together with
    `decode_batch` requests each verifying `decode_rows` rows (chunked prefill mixes both in one forward).
    `q_split` overrides every index group's `prefill_q_split` (prefill_kv).

    The draft model runs once over the same tokens; with decode rows, its later passes run over those rows only.
    The returned dict has the decode_step fields that kernel_estimate needs.
    """
    _need_positive(tp=tp, ep=ep, chunk=chunk, decode_rows=decode_rows)
    if not _is_int(cached) or cached < 0 or not _is_int(decode_batch) or decode_batch < 0:
        raise ServedfloorError(f"prefill needs cached >= 0, decode_batch >= 0, decode_rows >= 1 "
                               f"(got cached={cached}, decode_batch={decode_batch}, decode_rows={decode_rows})")
    if decode_ctx is not None and (not _is_int(decode_ctx) or decode_ctx < 1):
        raise ServedfloorError(f"--decode-ctx must be >= 1 (got {decode_ctx})")
    _check_yield(decode_yield, decode_rows, "--decode-yield")
    _need_nonneg_finite(ar_us=ar_us)
    _need_pos_finite(expert_touch=touch, draft_expert_touch=draft_touch)
    if kv_per not in (None, "row", "request"):
        raise ServedfloorError(f"kv_per must be 'row' or 'request' (got {kv_per!r})")
    if draft_touch is not None and not model.expert_cfg("draft"):
        raise ServedfloorError(f"model {model.spec['name']} has no draft MoE experts for draft measured routing")
    spec = model.spec
    parts: dict[str, float] = defaultdict(float)
    kv_detail: list = []
    dctx = decode_ctx if decode_ctx is not None else cached + chunk
    m_t = chunk + decode_batch * decode_rows
    tgt = _pass_bytes(model, "target", tp=tp, ep=ep, tokens=m_t, touch=touch, rank_touch=None, pairs=None, reread=[])
    touched = tgt.pop("_touch", None)
    for k, v in tgt.items():
        parts[k] += v
    kv, det, af, at = prefill_kv(model, "target", chunk, cached, tp, device, q_split)
    if decode_batch:
        kv2, det2, af2, at2 = kv_bytes(model, "target", dctx, tp, decode_batch, decode_rows, kv_per, device)
        kv, det, af, at = kv + kv2, _merge_kv(det, det2), af + af2, at + at2
    for x in det:
        x["pass"] = 0
    parts["kv:target"] += kv
    kv_detail += det
    logits = decode_batch * decode_rows + 1
    f, t = _compute_s(model, device, "target", m_t, tp, ep, logits_rows=logits)
    flops, t_comp, t_attn = f + af, t + at, at

    d = spec.get("draft")
    draft_tokens, draft_pass_bytes = [], []
    if d:
        rest = int(d.get("rows", 1))
        draft_tokens = [m_t] + ([decode_batch * rest] * (int(d["passes"]) - 1) if decode_batch else [])
        per_req = d.get("logits_rows") == "request"
        d_logits = [decode_batch + 1 if per_req else logits] + [decode_batch if per_req else None] * (len(draft_tokens) - 1)
        for i, mt in enumerate(draft_tokens):
            pb = _pass_bytes(model, "draft", tp=tp, ep=ep, tokens=mt, touch=draft_touch, rank_touch=None, pairs=None,
                             reread=list(d.get("reread", [])))
            pb.pop("_touch", None)
            draft_pass_bytes.append(dict(pb))
            for k, v in pb.items():
                parts[f"draft:{k}"] += v
            if i == 0:
                kv, det, af, at = prefill_kv(model, "draft", chunk, cached, tp, device, q_split)
                if decode_batch:
                    kv2, det2, af2, at2 = kv_bytes(model, "draft", dctx, tp, decode_batch, decode_rows, kv_per, device)
                    kv, det, af, at = kv + kv2, _merge_kv(det, det2), af + af2, at + at2
            else:
                kv, det, af, at = kv_bytes(model, "draft", dctx, tp, decode_batch, rest, kv_per, device)
            for x in det:
                x["pass"] = i
            parts["kv:draft"] += kv
            kv_detail += det
            f, t = _compute_s(model, device, "draft", mt, tp, ep, logits_rows=d_logits[i])
            flops, t_comp, t_attn = flops + f + af, t_comp + t + at, t_attn + at

    total = sum(parts.values())
    t_mem = total / (device["hbm_read_gbps"] * 1e9)
    ar_t, ar_d = _allreduce_count(spec)
    n_ar = ar_t + ar_d * len(draft_tokens)
    ar_bytes = m_t * int(spec["hidden_size"]) * 2
    ar_src = "given"
    if ar_us is not None:
        t_comm = n_ar * ar_us * 1e-6
    else:  # each pass's all-reduces carry that pass's rows, as in decode_step
        ar_us, ar_src = collective_us(device, "allreduce", tp, ar_bytes) if tp > 1 and n_ar else (0.0, "none")
        if tp > 1 and n_ar and ar_us is None:
            _warn_no_collectives(device, tp)
        t_comm = ar_t * (ar_us or 0.0) * 1e-6
        for mt in draft_tokens:
            a_i = collective_us(device, "allreduce", tp, mt * int(spec["hidden_size"]) * 2)[0] if tp > 1 and ar_d else 0.0
            t_comm += ar_d * (a_i or 0.0) * 1e-6
    t_roofline = max(t_mem, t_comp)
    dec_out = decode_batch * (decode_yield if decode_yield is not None else decode_rows)
    return {
        "tp": tp, "ep": ep, "batch": decode_batch, "rows": decode_rows, "ctx": cached + chunk, "scenario": model.scenario,
        "chunk": chunk, "cached": cached, "decode_batch": decode_batch, "decode_ctx": dctx if decode_batch else None,
        # Prefill passes are sized by pass_tokens; draft_rows only carries the number of draft passes. kernel_estimate
        # reads its length, and its values only for attention-table lookups, which prefill turns off (tables=False).
        "draft_rows": [1] * len(draft_tokens), "draft_pass_bytes": draft_pass_bytes,
        "pass_tokens": [m_t] + draft_tokens,
        "logits_rows": [logits] + (d_logits if draft_tokens else []),
        "yield": decode_yield if decode_yield is not None else decode_rows,
        "out_tokens": chunk + dec_out, "prefill_tokens": chunk, "decode_out_tokens": dec_out,
        "experts_touched_per_layer": None if touched in (None, -1) else round(touched, 2),
        "bytes_per_rank": {k: round(v) for k, v in sorted(parts.items())},
        "kv_groups": kv_detail,
        "total_gb_per_rank": total / 1e9,
        "flops_per_rank": flops,
        "bandwidth_gbps": device["hbm_read_gbps"],
        "t_mem_ms": t_mem * 1e3, "t_compute_ms": t_comp * 1e3, "t_attention_compute_ms": t_attn * 1e3,
        "allreduce": {"per_step": n_ar, "bytes": ar_bytes, "us_each": ar_us, "source": ar_src},
        "t_comm_ms": t_comm * 1e3,
        "roofline_ms": t_roofline * 1e3,
        "roofline_plus_comm_ms": (t_roofline + t_comm) * 1e3,
        "binding": "memory" if t_mem >= t_comp else "compute",
    }


def _merge_kv(a: list, b: list) -> list:
    """Sum prefill and decode KV details of the same group (one attention kernel per group and layer)."""
    out = {x["group"]: dict(x) for x in a}
    for x in b:
        if x["group"] in out:
            o = out[x["group"]]
            o["bytes"] += x["bytes"]
            o["flops"] = o.get("flops", 0.0) + x.get("flops", 0.0)
            o["score_bytes"] = o.get("score_bytes", 0.0) + x.get("score_bytes", 0.0)
        else:
            out[x["group"]] = dict(x)
    return list(out.values())


def _replay_cfg(model: Model) -> dict:
    """The spec's `[prefill_replay]`, checked: vLLM's SWA bounded replay (DeepSeek-V4), off unless asked for."""
    rp = model.spec.get("prefill_replay")
    if not rp:
        raise ServedfloorError(f"{model.spec['name']}: --replay needs a [prefill_replay] table in the model spec "
                               "(docs/model-spec.md)")
    n = int(model.spec["layers"]["target"])
    if "start_layer" not in rp or "rows" not in rp:
        raise ServedfloorError(f"{model.spec['name']}: [prefill_replay] needs start_layer and rows")
    if not 0 < int(rp["start_layer"]) < n or int(rp["rows"]) < 1:
        raise ServedfloorError(f"{model.spec['name']}: [prefill_replay] needs 0 < start_layer < {n} and rows >= 1")
    for g in model.spec.get("kv_groups", []):
        if not 0 <= int(g.get("replay_layers", 0)) <= int(g["layers"]):
            raise ServedfloorError(f"kv group {g.get('name')}: replay_layers must lie in 0..layers ({g['layers']})")
    return rp


def _replay_active(rp: dict, chunk: int, step_tokens: int) -> bool:
    """A step replays its later layers over its last `rows` rows only when the chunk is longer than that and the step
    is not too small: at least `min_tokens` tokens, or more than `graph_max_tokens` (an eager step always trims)."""
    if chunk <= int(rp["rows"]):
        return False
    gmax = rp.get("graph_max_tokens")
    return step_tokens >= int(rp.get("min_tokens", 0)) or (gmax is not None and step_tokens > int(gmax))


def _group_ms(ops: list[dict], sec: str = "target") -> dict:
    out: dict[str, float] = defaultdict(float)
    for d in ops:
        if d["section"] == sec and d.get("pass", 0) == 0:
            out[d["group"]] += d["us_each"] * d["layers"] / 1e3
    return out


def _replay_blend(model: Model, device: dict, rp: dict, a: tuple[dict, dict], b: tuple[dict, dict], *, tp: int,
                  ep: int, logits_rows: int) -> dict:
    """Blend a step run over every row (`a`) and the same step run over its last `rows` rows only (`b`, positioned at
    the end of the chunk): target layers from `start_layer` on, and `replay_layers` of each attention group, take `b`.
    The draft passes take `a`. Returns the step fields prefill_run reports."""
    (ra, sa), (rb, sb) = a, b
    spec = model.spec
    f = 1.0 - int(rp["start_layer"]) / int(spec["layers"]["target"])
    frac = {g.get("name", ""): int(g.get("replay_layers", 0)) / int(g["layers"]) for g in spec.get("kv_groups", [])
            if g.get("section", "target") == "target"}

    def lin_bytes(r):
        return sum(v for k, v in r["bytes_per_rank"].items() if not k.startswith(("draft:", "kv:")))

    def kv_by_group(r, key):
        return {d["group"]: d.get(key, 0.0) for d in r["kv_groups"] if d["section"] == "target" and d.get("pass", 0) == 0}

    draft_b = sum(v for k, v in ra["bytes_per_rank"].items() if k.startswith("draft:") or k == "kv:draft")
    kva, kvb = kv_by_group(ra, "bytes"), kv_by_group(rb, "bytes")
    total = ((1 - f) * lin_bytes(ra) + f * lin_bytes(rb) + draft_b
             + sum((1 - frac[g]) * kva[g] + frac[g] * kvb.get(g, 0.0) for g in kva))
    t_mem = total / (device["hbm_read_gbps"] * 1e9) * 1e3

    def attn_ms(r):
        out = {}
        for d in r["kv_groups"]:
            if d["section"] == "target" and d.get("pass", 0) == 0:
                g = next(x for x in spec["kv_groups"] if x.get("name", "") == d["group"])
                out[d["group"]] = d.get("flops", 0.0) / (
                    _peak_tflops(device, COMPUTE_FAMILY[g.get("attn_format", "bf16")]) * 1e9)
        return out

    def lin_ms(r):
        return _compute_s(model, device, "target", r["pass_tokens"][0], tp, ep, logits_rows=logits_rows)[1] * 1e3

    ata, atb = attn_ms(ra), attn_ms(rb)
    d_attn = sum(frac[g] * (atb.get(g, 0.0) - ata[g]) for g in ata)
    t_comp = ra["t_compute_ms"] + f * (lin_ms(rb) - lin_ms(ra)) + d_attn
    ar_t = _allreduce_count(spec)[0]
    comm = ra["t_comm_ms"] + f * ar_t * ((rb["allreduce"]["us_each"] or 0.0) - (ra["allreduce"]["us_each"] or 0.0)) / 1e3

    classes = {}
    for c in sorted(set(sa["classes"]) | set(sb["classes"])):
        ca, cb = sa["classes"].get(c, {"calls": 0.0, "ms": 0.0}), sb["classes"].get(c, {"calls": 0.0, "ms": 0.0})
        if c == "draft":
            classes[c] = dict(ca)
        else:
            classes[c] = {"calls": round((1 - f) * ca["calls"] + f * cb["calls"], 1),
                          "ms": (1 - f) * ca["ms"] + f * cb["ms"]}
    ga, gb = _group_ms(sa["attn_ops"]), _group_ms(sb["attn_ops"])
    if "attention" in classes:
        classes["attention"]["ms"] += sum((f - frac[g]) * (ga[g] - gb.get(g, 0.0)) for g in ga)
    for c in classes:
        classes[c]["ms"] = round(classes[c]["ms"], 4)
    moe = defaultdict(float)
    for w, ops in ((1 - f, sa["moe_ops"]), (f, sb["moe_ops"])):
        for d in ops:
            if d["section"] == "target":
                moe[d["source"]] += w * d["us_each"] * d["layers"] / 1e3
    for d in sa["moe_ops"]:
        if d["section"] != "target":
            moe[d["source"]] += d["us_each"] * d["layers"] / 1e3
    gemm_src: dict[str, float] = defaultdict(float)
    for w, ops in ((1 - f, sa["gemm_ops"]), (f, sb["gemm_ops"])):
        for d in ops:
            if d["section"] == "target":
                gemm_src[d["source"]] += w * d["us_each"] * d["calls"] / 1e3
    for d in sa["gemm_ops"]:
        if d["section"] != "target":
            gemm_src[d["source"]] += d["us_each"] * d["calls"] / 1e3
    gemm_sh = _source_shares(gemm_src)
    roof = max(t_mem, t_comp)
    return {"roofline_ms": roof, "binding": "memory" if t_mem >= t_comp else "compute", "t_mem_ms": t_mem,
            "t_compute_ms": t_comp, "t_attention_compute_ms": ra["t_attention_compute_ms"] + d_attn, "comm_ms": comm,
            "kernel_est_ms": sum(v["ms"] for v in classes.values()), "classes": classes,
            "moe_ms_by_source": {k: round(v, 4) for k, v in sorted(moe.items())},
            "gemm_ms_by_source": {k: round(v, 4) for k, v in sorted(gemm_src.items())},
            "gemm_measured_share": gemm_sh.get("measured", 0.0),
            "attn_ops": [d | {"layers": d["layers"] * (1 - frac[d["group"]])} if d["section"] == "target" else d
                         for d in sa["attn_ops"]]
                        + [d | {"layers": d["layers"] * frac[d["group"]]} for d in sb["attn_ops"]
                           if d["section"] == "target"]}


MAX_PREFILL_CHUNKS = 100_000


def prefill_run(model: Model, device: dict, *, tp: int, ep: int, new: int, chunk: int, cached: int = 0,
                decode_batch: int = 0, decode_rows: int = 1, decode_ctx: int | None = None,
                kv_per: str | None = None, ar_us: float | None = None, q_split: bool | None = None,
                replay: bool = False, indexer_tables: bool = False) -> dict:
    """Prefill `new` tokens after `cached` cached ones in chunks of `chunk`: per-chunk steps and the totals.

    `q_split` overrides the index groups' `prefill_q_split` (prefill_kv); `replay` applies the spec's
    `[prefill_replay]` (vLLM's SWA bounded replay) to every step long enough to trim (_replay_active);
    `indexer_tables` prices index groups from the device's measured prefill tables where they cover the step.
    """
    _need_positive(tp=tp, ep=ep)
    if (not _is_int(chunk) or chunk < 1 or not _is_int(new) or new < 1
            or not _is_int(cached) or cached < 0 or not _is_int(decode_batch) or decode_batch < 0
            or not _is_int(decode_rows) or decode_rows < 1):
        raise ServedfloorError(f"prefill needs chunk >= 1, new >= 1, cached >= 0, decode_batch >= 0, decode_rows >= 1 "
                         f"(got chunk={chunk}, new={new}, cached={cached}, decode_batch={decode_batch}, "
                         f"decode_rows={decode_rows})")
    if -(-new // chunk) > MAX_PREFILL_CHUNKS:
        raise ServedfloorError(f"prefill of {new} tokens in chunks of {chunk} is more than {MAX_PREFILL_CHUNKS} chunks")
    if decode_ctx is not None and (not _is_int(decode_ctx) or decode_ctx < 1):
        raise ServedfloorError(f"--decode-ctx must be >= 1 (got {decode_ctx})")
    _need_nonneg_finite(ar_us=ar_us)
    rp = _replay_cfg(model) if replay else None
    kw = dict(tp=tp, ep=ep, decode_batch=decode_batch, decode_rows=decode_rows, decode_ctx=decode_ctx, kv_per=kv_per,
              ar_us=ar_us, q_split=q_split)
    steps = []
    ar_srcs: set[str] = set()
    done = 0
    while done < new:
        c = min(chunk, new - done)
        res = prefill_step(model, device, chunk=c, cached=cached + done, **kw)
        st = kernel_estimate(model, device, res, tp=tp, ep=ep, batch=decode_batch, rows=decode_rows, ar_us=ar_us,
                             tables=False, moe_measured_only=True, indexer_tables=indexer_tables)
        ar_srcs.add(st["allreduce_source"])
        step = {"cached": cached + done, "chunk": c, "roofline_ms": res["roofline_ms"], "binding": res["binding"],
                "t_mem_ms": res["t_mem_ms"], "t_compute_ms": res["t_compute_ms"],
                "t_attention_compute_ms": res["t_attention_compute_ms"], "comm_ms": res["t_comm_ms"],
                "kernel_est_ms": st["kernel_est_ms"], "classes": st["classes"],
                "moe_ms_by_source": st["moe_ms_by_source"],
                "gemm_ms_by_source": st["gemm_ms_by_source"],
                "gemm_measured_share": st["gemm_measured_share"], "attn_ops": st["attn_ops"]}
        if rp is not None:
            step["replay_trimmed"] = _replay_active(rp, c, c + decode_batch * decode_rows)
            if step["replay_trimmed"]:
                r = int(rp["rows"])
                res_b = prefill_step(model, device, chunk=r, cached=cached + done + c - r, **kw)
                st_b = kernel_estimate(model, device, res_b, tp=tp, ep=ep, batch=decode_batch, rows=decode_rows,
                                       ar_us=ar_us, tables=False, moe_measured_only=True,
                                       indexer_tables=indexer_tables)
                ar_srcs.add(st_b["allreduce_source"])
                step |= _replay_blend(model, device, rp, (res, st), (res_b, st_b), tp=tp, ep=ep,
                                      logits_rows=decode_batch * decode_rows + 1)
        steps.append(step)
        done += c
    attn_src: dict[str, float] = defaultdict(float)
    pattn_src: dict[str, float] = defaultdict(float)
    gather_src: dict[str, float] = defaultdict(float)
    gemm_src: dict[str, float] = defaultdict(float)
    for x in steps:
        for src_k, val in x.pop("gemm_ms_by_source", {}).items():
            gemm_src[src_k] += val
        for d in x.pop("attn_ops"):
            if d.get("part") == "gather":
                gather_src[d["source"]] += d["us_each"] * d["layers"] / 1e3
            elif "part" in d:
                attn_src[d["source"]] += d["us_each"] * d["layers"] / 1e3
            else:
                pattn_src[d["source"]] += d["us_each"] * d["layers"] / 1e3
    kernel_est = sum(x["kernel_est_ms"] for x in steps)
    roofline = sum(x["roofline_ms"] for x in steps)
    comm_total = sum(x["comm_ms"] for x in steps)
    gemm_sh = _source_shares(gemm_src)
    out = {"tp": tp, "ep": ep, "new": new, "chunk": chunk, "cached": cached, "decode_batch": decode_batch,
           "steps": steps, "chunks": len(steps), "kernel_est_ms": kernel_est, "roofline_ms": roofline,
           "roofline_plus_comm_ms": roofline + comm_total,
           "ttft_kernel_est_s": kernel_est / 1e3, "allreduce_sources": sorted(ar_srcs),
           "gemm_ms_by_source": {k: round(v, 4) for k, v in sorted(gemm_src.items())},
           "gemm_shares": gemm_sh,
           "gemm_measured_share": gemm_sh.get("measured", 0.0),
           "gemm_nearest_share": gemm_sh.get("nearest-shape", 0.0),
           "gemm_analytical_share": gemm_sh.get("analytical", 0.0),
           "input_tok_per_s_kernel_est": new / (kernel_est / 1e3) if kernel_est else None,
           "input_tok_per_s_roofline": new / (roofline / 1e3) if roofline else None}
    if attn_src:  # index groups priced from measured prefill tables, over the whole run (ms)
        out["indexer_ms_by_source"] = {k: round(v, 3) for k, v in sorted(attn_src.items())}
    if set(pattn_src) - {"analytical"}:  # attention priced from the measured prefill attention table (ms)
        out["attention_ms_by_source"] = {k: round(v, 3) for k, v in sorted(pattn_src.items())}
    if gather_src:  # prefix gathers priced from the measured gather table, over the whole run (ms)
        out["gather_ms_by_source"] = {k: round(v, 3) for k, v in sorted(gather_src.items())}
    if q_split is not None:
        out["q_split"] = q_split
    if rp is not None:
        out["replay_trimmed_chunks"] = sum(1 for x in steps if x["replay_trimmed"])
    return out


def _allreduce_count(spec: dict) -> tuple[int, int]:
    """All-reduces in the target pass and in each draft pass: `allreduce_per_layer` per layer, with
    `target_allreduce_per_layer` replacing it for the target layers when the target path differs from the draft layers."""
    par = spec["parallel"]
    per = par.get("allreduce_per_layer", 0)
    layers = spec["layers"]
    return int(par.get("target_allreduce_per_layer", per)) * int(layers["target"]), per * int(layers.get("draft", 0))


def _bmm_ops(model: Model, sec: str, tp: int) -> list[dict]:
    """Batched GEMM ops (`[[bmm_ops]]`) for one pass of `sec` (e.g. absorbed MLA W_UK and W_UV)."""
    out = []
    for entry in model.spec.get("bmm_ops", []):
        if entry.get("section", "target") != sec:
            continue
        bh = int(entry["batch_heads"])
        b = max(1, math.ceil(bh / tp)) if entry.get("split_heads", True) else bh
        dtype = entry.get("dtype", "bf16")
        out.append({
            "name": entry["name"],
            "b": b,
            "n": int(entry["n"]),
            "k": int(entry["k"]),
            "dtype": dtype,
            "family": entry.get("family", f"bmm_{dtype}"),
            "calls": int(entry.get("layers", model.spec["layers"].get(sec, 1))),
            "class": entry.get("class", "gemm"),
            "replaces": entry.get("replaces"),
        })
    return out


def _gemm_ops(model: Model, sec: str, tp: int, only_roles: set | None = None) -> list[dict]:
    """GEMM kernels of one pass of a section: one per tensor instance, fused groups summed along N."""
    spec = model.spec
    fam_of = spec.get("gemm", {})
    fam_overrides = [(re.compile(p), fam) for p, fam in spec.get("gemm_overrides", {}).items()]
    split = set(spec["parallel"]["tp_split"])
    fuse = [(re.compile(p), key) for p, key in spec.get("fuse", {}).items()]
    split_k = [re.compile(p) for p in spec.get("split_k", [])]
    per_tensor = [(re.compile(p), int(c)) for p, c in spec.get("kernels_per_tensor", {}).items()]
    fold = [re.compile(p) for p in spec.get("fold", {}).get(sec, [])]
    bmm_replaces = [re.compile(op["replaces"]) for op in _bmm_ops(model, sec, tp) if op.get("replaces")]
    acc: dict[str, dict] = {}
    for g in model.groups:
        sec_ok = g["sec"] == sec or (only_roles is not None)
        if not sec_ok or g["role"] not in fam_of or g["role"] == "expert" or g["is_scale"] or len(g["shape"]) != 2:
            continue  # routed experts are priced by the MoE term ([gemm].expert only names their family)
        if only_roles is not None and g["role"] not in only_roles:
            continue
        name = g["template"]
        if any(rx.search(name) for rx in bmm_replaces):
            continue  # priced by [[bmm_ops]] instead of 2-D GEMM
        key = next((kk for pat, kk in fuse if pat.search(name)), name)
        n_out, k_in = g["shape"][0], g["shape"][1] * g["factor"]
        fam = next((f for rx, f in fam_overrides if rx.search(key) or rx.search(name)), fam_of[g["role"]])
        op = acc.setdefault(key, {"name": key, "role": g["role"], "family": fam, "count": g["n"],
                                  "n": 0, "k": k_in, "bytes": 0.0, "split": g["role"] in split,
                                  "split_k": any(pt.search(name) for pt in split_k),
                                  "folded": any(pt.search(name) for pt in fold),
                                  "per_tensor": next((c for pt, c in per_tensor if pt.search(name)), 1)})
        op["n"] += n_out
        op["bytes"] += model.group_served_bytes(g) / g["n"]
        op["count"] = max(op["count"], g["n"])
    out = []
    for op in acc.values():
        n, k, b = op["n"], op["k"], op["bytes"]
        if op["split"] and tp > 1:
            if op["split_k"]:
                k = max(1, k // tp)
            else:
                n = max(1, n // tp)
            b /= tp
        c = op["per_tensor"]
        out.append(op | {"n": max(1, n // c), "k": k, "bytes": b / c, "calls": op["count"] * c})
    return out


def _prefill_indexer_parts(device: dict, spec_g: dict, g: dict, tp: int, bw: float, peak: float, kn: float,
                           tau: float) -> list[tuple[str, float, str]] | None:
    """One layer of an index group in a prefill step, priced from measured prefill tables: (part, us, source).

    Used when the group names a `prefill_family` in the device's `prefill_indexer_table` and the step's scoring
    (queries x visible keys) lies inside its measured points. Top-k comes from `prefill_topk_table` (family
    `prefill_topk_family`, the group's `topk`) inside its points, else from the score read at the device's read rate;
    the group's other kernels are charged the minimum kernel time; decode rows merged into the step stay analytical.
    None when no table covers the scoring: the whole group keeps its formula.
    """
    pfam = spec_g.get("prefill_family")
    hd = spec_g.get("prefill_head_dim", spec_g.get("attn_head_dim", spec_g.get("head_dim")))
    if not pfam or "queries" not in g or "q_heads" not in spec_g or not hd:
        return None
    if spec_g.get("logits_budget_mb") != device.get("prefill_logits_budget_mb", spec_g.get("logits_budget_mb")):
        return None  # timed through another budget's loop of calls
    qh = int(spec_g["q_heads"])
    heads = max(1, math.ceil(qh / tp)) if spec_g.get("q_heads_split", True) else qh
    budget, lb = spec_g.get("logits_budget_mb"), float(spec_g.get("logits_bytes", 4))
    score = prefill_indexer_us(device, pfam, g["queries"], g["read_keys"], heads, int(hd),
                               bool(spec_g.get("clean_logits", True)), budget, lb)
    if score is None:
        return None
    parts = [("scores", score + max(0.0, kn - 2) * tau, "measured")]
    tfam, k = spec_g.get("prefill_topk_family"), spec_g.get("topk")
    tk = prefill_topk_us(device, tfam, g["queries"], g["read_keys"], g["span"], int(k), budget, lb) if tfam and k \
        else None
    if tk is not None:
        parts.append(("top-k", tk, "measured"))
    elif spec_g.get("logits_bytes"):
        parts.append(("top-k", max(g["queries"] * g["span"] * float(spec_g["logits_bytes"]) / bw, tau), "analytical"))
    n_l = int(g["layers"])
    rem_b, rem_f = (g["bytes"] - g["prefill_bytes"]) / n_l, (g.get("flops", 0.0) - g["prefill_flops"]) / n_l
    if rem_b > 0 or rem_f > 0:
        parts.append(("decode rows", max(rem_b / bw, rem_f / peak), "analytical"))
    return parts


def _parse_regime_table(val, what: str) -> list[tuple[float, object]]:
    """Parse a piecewise regime lookup from a dict (`{"1": v1, "8": v2}`) or list (`[[1, v1], [8, v2]]` or
    `[{"min": 1, "value": v1}]`) into sorted `(threshold, value)` pairs."""
    pairs: list[tuple[float, object]] = []
    if isinstance(val, dict):
        if not val:
            raise ServedfloorError(f"{what}: regime table must not be empty")
        for k, v in val.items():
            try:
                t = float(k)
            except (TypeError, ValueError):
                raise ServedfloorError(f"{what}: regime threshold key {k!r} must be numeric") from None
            if not math.isfinite(t) or t < 0:
                raise ServedfloorError(f"{what}: regime threshold {k!r} must be finite and >= 0")
            pairs.append((t, v))
    elif isinstance(val, list):
        if not val:
            raise ServedfloorError(f"{what}: regime table must not be empty")
        for item in val:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                tk, v = item
            elif isinstance(item, dict) and "value" in item:
                tk = next((item[k] for k in ("min", "min_batch", "min_m", "threshold") if k in item), None)
                v = item["value"]
            elif isinstance(item, dict) and "family" in item:
                tk = next((item[k] for k in ("min", "min_m", "threshold") if k in item), None)
                v = item["family"]
            else:
                raise ServedfloorError(f"{what}: regime entry {item!r} must be [threshold, value] or {{min, value}}")
            if isinstance(tk, bool) or not isinstance(tk, (int, float)) or not math.isfinite(tk) or tk < 0:
                raise ServedfloorError(f"{what}: regime threshold {tk!r} must be finite and >= 0")
            pairs.append((float(tk), v))
    else:
        raise ServedfloorError(f"{what}: expected scalar or regime table, got {type(val).__name__}")
    pairs.sort(key=lambda kv: kv[0])
    for (t0, _), (t1, _) in zip(pairs, pairs[1:]):
        if t0 == t1:
            raise ServedfloorError(f"{what}: duplicate regime threshold {t0:g}")
    return pairs


def _regime_pick(val, x: float, what: str):
    pairs = _parse_regime_table(val, what)
    chosen = pairs[0][1]
    for t, v in pairs:
        if x >= t:
            chosen = v
        else:
            break
    return chosen


def _regime_float(val, x: float, what: str) -> float:
    """Resolve a scalar or piecewise regime-aware numeric spec field (e.g. `small_per_layer`, `kernels`) at `x`."""
    raw = val if (isinstance(val, (int, float)) and not isinstance(val, bool)) else _regime_pick(val, x, what)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or raw < 0:
        raise ServedfloorError(f"{what}: resolved value {raw!r} must be finite and >= 0")
    return float(raw)


def _regime_family(val, m: float, what: str) -> str:
    """Resolve a string GEMM family or an M-dependent piecewise family rule at token count `m`."""
    raw = val if isinstance(val, str) else _regime_pick(val, m, what)
    if not isinstance(raw, str) or not raw:
        raise ServedfloorError(f"{what}: resolved GEMM family must be a non-empty string (got {raw!r})")
    return raw


def _regime_families(val, what: str = "gemm family") -> list[str]:
    """Return all unique GEMM family names referenced by a scalar string or piecewise regime table."""
    if isinstance(val, str):
        if not val:
            raise ServedfloorError(f"{what}: GEMM family must be a non-empty string")
        return [val]
    fams: list[str] = []
    for _, v in _parse_regime_table(val, what):
        if not isinstance(v, str) or not v:
            raise ServedfloorError(f"{what}: regime GEMM family must be a non-empty string (got {v!r})")
        if v not in fams:
            fams.append(v)
    return fams


def _source_shares(by_src: dict[str, float]) -> dict[str, float]:
    """Normalise `{source: cost}` to shares summing to 1.0 (empty dict when total cost is 0)."""
    total = sum(v for v in by_src.values() if v > 0)
    if total <= 0:
        return {}
    return {k: v / total for k, v in sorted(by_src.items()) if v > 0}


def _ms_by_source(detail: list[dict]) -> dict:
    return {src: round(sum(d["layers"] * d["us_each"] for d in detail if d["source"] == src) / 1e3, 4)
            for src in sorted({d["source"] for d in detail})}


def kernel_estimate(model: Model, device: dict, res: dict, *, tp: int, ep: int, batch: int, rows: int,
                ar_us: float | None = None, board: bool = False, stream: bool = False, tables: bool = True,
                    moe_measured_only: bool = False, indexer_tables: bool = False) -> dict:
    """Kernel-level estimate (not a bound): sum over kernels of max(bytes / read, FLOPs / peak, measured kernel time).

    `res` is the decode_step / prefill_step result whose passes, bytes and KV details are priced; `board` divides
    bytes by the board HBM figure instead of the measured read, as in decode_step.

    GEMMs use the device's measured table for their family and per-rank shape.  MoE and attention use the device's
    measured `moe_table` / `attn_table` when the spec names a family in it (`[kernels] moe_family`, per kv group
    `attn_family`; decode only, `tables=False` for prefill), else bytes, FLOPs and the device's minimum kernel time.
    A prefill step prices a GQA group's causal attention from the device's `prefill_attn_table` when it holds one of
    the group's families (prefill_attn_us), whatever `tables` says.
    `moe_measured_only` (prefill) keeps the MoE table on with `tables=False`, but takes a value only when it is
    ``measured``: the pass's expert pairs inside the measured range of the same shape, expert count and top-k;
    `indexer_tables` (prefill) prices index groups from the device's measured prefill tables (_prefill_indexer_parts);
    small kernels are declared per layer in the spec ([kernels]) and charged the
    minimum kernel time; collectives use measured engine collectives when present, else RCCL.
    """
    _need_nonneg_finite(ar_us=ar_us)
    spec = model.spec
    kspec = spec.get("kernels", {})
    tau = device.get("kernel_min_us") or 0.0
    bw = _read_gbps_for_op(device, "mfma", board=board, stream=stream) * 1e3  # bytes per us (MFMA weights)
    bw_stream = _read_gbps_for_op(device, "stream", board=board, stream=stream) * 1e3  # bytes per us (non-MFMA streaming)
    # The small kernels' activation traffic runs at their own achieved rate when the device has one (activation_gbps).
    bw_act = bw_stream if (board or stream or not device.get("activation_gbps")) else float(device["activation_gbps"]) * 1e3
    prefill_chunk = bool(res.get("prefill_tokens"))
    fold_decode_only = bool(spec.get("fold", {}).get("decode_only", False))
    regime_b = float(batch if (batch > 0 and not prefill_chunk) else 1)
    # Small kernels cost the device's shortest kernel unless the spec gives their measured time per call (`small_us`,
    # from the same trace as its counts).
    tau_small = max(tau, _regime_float(kspec.get("small_us", 0), regime_b, "kernels.small_us"))
    cls: dict[str, dict] = defaultdict(lambda: {"calls": 0.0, "us": 0.0})
    gemm_detail, bmm_detail, moe_detail, attn_detail = [], [], [], []
    activation_floor_us = 0.0
    sampling_us = 0.0
    host_bubble_us = 0.0

    gclass = spec.get("gemm_class", {})

    def add(c, calls, us, sec="target"):
        c = "draft" if sec == "draft" else c
        cls[c]["calls"] += calls
        cls[c]["us"] += us

    toks = res.get("pass_tokens") or [batch * rows] + [batch * r for r in res["draft_rows"]]
    passes = [("target", 0, [])] + [("draft", i, list(spec.get("draft", {}).get("reread", [])))
                                    for i in range(len(res["draft_rows"]))]
    layers = spec["layers"]
    act_spec = spec.get("activations", {})
    samp_spec = spec.get("sampling", {})
    for sec, pass_i, reread in passes:
        m = toks[pass_i if sec == "target" else pass_i + 1]
        ops = _gemm_ops(model, sec, tp)
        if reread:
            ops += [o | {"name": o["name"] + "(reread)"} for o in _gemm_ops(model, "target", tp, set(reread))]
        lr = (res.get("logits_rows") or [None] * len(toks))[pass_i if sec == "target" else pass_i + 1]
        for o in ops:
            mo = lr if (lr is not None and o["role"] in _logits_roles(model)) else m
            ofam = _regime_family(o["family"], mo, f"gemm.{o['role']}")
            rfam, rtable = _resolve_gemm_family(device, ofam)
            if o["folded"] and not (prefill_chunk and fold_decode_only):  # runs inside another kernel: no launch, no per-kernel floor, speed of light of its bytes
                us, src = _gemm_sol_us(device, _family_peak(rtable), rfam, mo, o["n"], o["k"], o["bytes"],
                                       bw / 1e3), "folded"
                add(gclass.get(o["role"], "gemm"), 0, o["calls"] * us, sec)
            else:
                us, src = gemm_us(device, rfam, mo, o["n"], o["k"], o["bytes"], read_gbps=bw / 1e3)
                add(gclass.get(o["role"], "gemm"), o["calls"], o["calls"] * us, sec)
            gemm_detail.append({"section": sec, "op": o["name"], "family": rfam, "m": mo, "n": o["n"],
                                "k": o["k"], "calls": o["calls"], "us_each": round(us, 2), "source": src})
        for bo in _bmm_ops(model, sec, tp):
            hit = bmm_us(device, bo["family"], bo["b"], m, bo["n"], bo["k"]) if tables else None
            if hit:
                us, src = hit
            else:
                sol = _bmm_sol_us(device, bo["family"], bo["b"], m, bo["n"], bo["k"], bw / 1e3)
                us, src = max(sol, tau), "analytical"
            add(bo["class"], bo["calls"], bo["calls"] * us, sec)
            bmm_detail.append({"section": sec, "op": bo["name"], "family": bo["family"], "b": bo["b"], "m": m,
                               "n": bo["n"], "k": bo["k"], "calls": bo["calls"], "us_each": round(us, 2), "source": src})
        e = model.expert_cfg(sec)
        if e:
            key = "expert" if sec == "target" else "draft:expert"
            dpb = res.get("draft_pass_bytes") or []
            if sec == "draft" and pass_i < len(dpb):  # this draft pass's own bytes (passes may differ in rows)
                exp_pass = dpb[pass_i].get("expert", 0.0)
                fused = sum(dpb[pass_i].get(role, 0.0) for role in kspec.get("moe_includes", []))
            else:
                div = max(1, len(res["draft_rows"])) if sec == "draft" else 1
                exp_pass = res["bytes_per_rank"].get(key, 0) / div
                fused = sum(res["bytes_per_rank"].get(("draft:" if sec == "draft" else "") + role, 0)
                            for role in kspec.get("moe_includes", [])) / div
            n_moe = int(e["moe_layers"])
            per_layer_b = (exp_pass + fused) / n_moe
            fmt = model.compute_format("expert", sec, "bf16") or "bf16"
            el = model.matmul_elems("expert", sec) / int(e["num_experts"]) * int(e["top_k"]) / n_moe
            fl = 2.0 * m * el / (ep if ep > 1 else tp)
            k_moe = float(kspec.get("moe_per_layer", 1))
            raw_efam = spec.get("gemm", {}).get("expert")
            efam = _regime_family(raw_efam, m, "gemm.expert") if raw_efam is not None else None
            etable = None
            if efam:
                try:
                    _, etable = _resolve_gemm_family(device, efam)
                except ServedfloorError:
                    etable = None
            if etable:  # grouped GEMM at its own family's best measured rate
                epeak = _family_peak(etable) / 1e6  # FLOP per us
            else:
                epeak = _peak_tflops(device, COMPUTE_FAMILY[fmt]) * 1e6
            t_fl = fl / epeak
            split_roles = set(spec["parallel"]["tp_split"])
            for role in kspec.get("moe_includes", []):
                r_el = model.matmul_elems(role, sec)
                if not r_el:
                    continue
                if role in split_roles:
                    r_el /= tp
                r_fl = 2.0 * m * (r_el / n_moe)
                r_fmt = model.compute_format(role, sec, fmt) or fmt
                r_peak = epeak if COMPUTE_FAMILY[r_fmt] == COMPUTE_FAMILY[fmt] else _peak_tflops(device, COMPUTE_FAMILY[r_fmt]) * 1e6
                t_fl += r_fl / r_peak
            us, src = max(per_layer_b / bw, t_fl, k_moe * tau), "analytical"
            mfam = kspec.get("moe_family")
            use_moe = tables or moe_measured_only
            ok_src = ("measured", "extrapolated") if tables else ("measured",)
            dims = model.expert_dims(sec) if use_moe and mfam in device.get("moe_table", {}) else None
            shared_in_table = False
            if dims:  # measured routed-expert layer; shared experts the table already fuses are not counted again
                exp_b = exp_pass / int(e["moe_layers"])
                per_exp_rank = model.per_expert_bytes(sec) / (1 if ep > 1 else tp)
                local_experts = max(1, int(e["num_experts"]) // (ep if ep > 1 else 1))
                n_shared = model.fused_shared_count(sec)
                routed_distinct = exp_b / per_exp_rank
                hit = None
                if n_shared > 0:
                    fused_hit = moe_us(
                        device, mfam,
                        m * (int(e["top_k"]) + n_shared) / (ep if ep > 1 else 1),
                        routed_distinct + n_shared,
                        dims[0] // (1 if ep > 1 else tp), dims[1],
                        local_experts + n_shared, int(e["top_k"]) + n_shared,
                    )
                    if fused_hit and fused_hit[1] in ok_src:
                        hit = fused_hit
                        shared_in_table = True
                if hit is None:
                    hit = moe_us(device, mfam, m * int(e["top_k"]) / (ep if ep > 1 else 1), routed_distinct,
                                 dims[0] // (1 if ep > 1 else tp), dims[1], local_experts, int(e["top_k"]))
                if hit and not tables and hit[1] not in ok_src:
                    hit = None
                if hit:
                    if shared_in_table:
                        us, src = hit[0], hit[1]
                    else:
                        us, src = hit[0] + max(fused / n_moe / bw, t_fl - fl / epeak), hit[1]
            moe_detail.append({"section": sec, "layers": int(e["moe_layers"]), "us_each": round(us, 2), "source": src,
                               "shared_in_table": shared_in_table})
            add("moe", k_moe * int(e["moe_layers"]), us * int(e["moe_layers"]), sec)
        for g in res["kv_groups"]:
            if g["section"] != sec or g.get("pass", 0) != pass_i:
                continue
            spec_g = next(x for x in spec["kv_groups"] if x.get("name", "") == g["group"]
                          and x.get("section", "target") == sec)
            n_l = int(g["layers"])
            b_l = g["bytes"] / n_l
            f_l = g.get("flops", 0.0) / n_l
            fam = COMPUTE_FAMILY[spec_g.get("attn_format", "bf16")]
            kn = _regime_float(spec_g.get("kernels", 1), regime_b, f"kv_groups[{g['group'] or '0'}].kernels")
            # The top-k pass over an indexer's scores is its own kernel after the scoring one: its read does not overlap.
            # Non-MFMA KV/score streaming reads use bw_stream (hbm_read_stream_gbps) rather than the MFMA NT-load rate.
            topk_l = g.get("score_bytes", 0.0) / 2 / n_l
            us = max((b_l - topk_l) / bw_stream, f_l / (_peak_tflops(device, fam) * 1e6), kn * tau) + topk_l / bw_stream
            src = "analytical"
            afam = next((f for f in attn_families(spec_g) if f in device.get("attn_table", {})), None)
            hd = spec_g.get("head_dim", spec_g.get("attn_head_dim"))
            pq = g.get("queries") if prefill_chunk and g.get("prefill_flops") and "kv_heads" in spec_g and hd else 0
            if pq and device.get("prefill_attn_table"):
                # Causal prefill attention from the measured prefill table; whatever the step adds beyond the prefill
                # part (decode rows merged into the group) stays analytical on top.
                qh = int(spec_g["q_heads"])
                qh = max(1, math.ceil(qh / tp)) if spec_g.get("q_heads_split", True) else qh
                kvh = max(1, math.ceil(int(spec_g["kv_heads"]) / tp))
                fph = float(spec_g.get("flops_per_head_token", 4 * int(hd)))
                kpq = g["prefill_flops"] / (pq * n_l * qh * fph)
                hit = prefill_attn_us(device, attn_families(spec_g), pq, kpq, qh, kvh, int(hd), fph)
                if hit:
                    rest_b = max(0.0, g["bytes"] - g.get("prefill_bytes", g["bytes"])) / n_l
                    rest_f = max(0.0, g.get("flops", 0.0) - g["prefill_flops"]) / n_l
                    us = max(hit[0] + max(rest_b / bw_stream, rest_f / (_peak_tflops(device, fam) * 1e6)), kn * tau)
                    src = hit[1]
            elif (prefill_chunk and g.get("prefill_flops") and device.get("prefill_sparse_attn_table") and hd
                  and spec_g.get("per") == "row" and "span" in spec_g and "q_heads" in spec_g):
                # Sparse attention: every prefill query reads its own selected keys. Decode rows merged in stay analytical.
                qh = int(spec_g["q_heads"])
                qh = max(1, math.ceil(qh / tp)) if spec_g.get("q_heads_split", True) else qh
                fph = float(spec_g.get("flops_per_head_token", 4 * int(hd)))
                kpq = g["prefill_flops"] / (g["queries"] * n_l * qh * fph)
                hit = prefill_sparse_attn_us(device, attn_families(spec_g), g["queries"], kpq, qh, int(hd))
                if hit:
                    rest_b = max(0.0, g["bytes"] - g.get("prefill_bytes", g["bytes"])) / n_l
                    rest_f = max(0.0, g.get("flops", 0.0) - g["prefill_flops"]) / n_l
                    us = max(hit[0] + max(rest_b / bw_stream, rest_f / (_peak_tflops(device, fam) * 1e6)), kn * tau)
                    src = hit[1]
            elif tables and afam and hd and "q_heads" in spec_g:
                qh = int(spec_g["q_heads"])
                qh = max(1, math.ceil(qh / tp)) if spec_g.get("q_heads_split", True) else qh
                kvh = max(1, math.ceil(int(spec_g["kv_heads"]) / tp)) if "kv_heads" in spec_g else 1
                per_tok = (2 * kvh * int(hd) * float(spec_g.get("kv_bytes", 2))) if "kv_heads" in spec_g \
                    else float(spec_g["bytes_per_token"])
                fph = float(spec_g.get("flops_per_head_token", 4 * int(hd)))
                q_rows = rows if sec == "target" else res["draft_rows"][pass_i]
                # Per-row sparse attention (each query row selects its own KV indices) flattens (batch, rows)
                # into batch * rows independent single-row queries (qseqlen=1), matching vLLM's sparse MLA dispatch.
                if spec_g.get("per", "request") == "row" and q_rows > 1:
                    hit = attn_us(device, afam, batch * q_rows, 1, g["span"], qh, kvh, int(hd), per_tok, fph)
                else:
                    hit = attn_us(device, afam, batch, q_rows, g["span"], qh, kvh, int(hd), per_tok, fph)
                if hit:
                    us, src = hit
            parts = _prefill_indexer_parts(device, spec_g, g, tp, bw_stream, _peak_tflops(device, fam) * 1e6, kn, tau) \
                if indexer_tables and res.get("prefill_tokens") else None
            if parts:
                us = sum(p_us for _, p_us, _ in parts)
                for part, p_us, p_src in parts:
                    attn_detail.append({"section": sec, "group": g["group"], "pass": pass_i, "part": part,
                                        "layers": n_l, "us_each": round(p_us, 2), "source": p_src})
            elif indexer_tables and res.get("prefill_tokens") and spec_g.get("prefill_family"):
                # Asked for tables, but none covers this step (fewer queries or more keys than measured): say so.
                attn_detail.append({"section": sec, "group": g["group"], "pass": pass_i, "part": "all",
                                    "layers": n_l, "us_each": round(us, 2), "source": "off-table"})
            else:
                attn_detail.append({"section": sec, "group": g["group"], "pass": pass_i, "layers": n_l,
                                    "us_each": round(us, 2), "source": src})
            add("attention", kn * n_l, us * n_l, sec)
            if indexer_tables and res.get("prefill_tokens") and pass_i == 0 and spec_g.get("prefill_gather"):
                # Kernels that gather the request's cached prefix again in every prefill step (the sparse MLA and
                # indexer paths of the profiled vLLM build): priced per layer from the measured gather table.
                seen = res["cached"] + res["prefill_tokens"]
                for gx in spec_g["prefill_gather"]:
                    n_g = int(gx.get("layers", n_l))
                    hit = prefill_gather_us(device, gx["family"], math.ceil(seen / int(gx.get("ctx_div", 1))),
                                            gx.get("block_size"))
                    if hit:
                        attn_detail.append({"section": sec, "group": g["group"], "pass": pass_i, "part": "gather",
                                            "family": gx["family"], "layers": n_g, "us_each": round(hit[0], 2),
                                            "source": hit[1]})
                        add("attention", n_g, hit[0] * n_g, sec)
        s_key = "small_per_layer" if sec == "target" else "small_per_draft_layer"
        small = _regime_float(kspec.get(s_key, 0), regime_b, f"kernels.{s_key}")
        n_layers = int(layers["target"] if sec == "target" else layers.get("draft", 0))
        pre = "" if sec == "target" else "draft_"
        act_bpt = float(act_spec.get(f"{pre}bytes_per_token_layer", 0)) \
            + float(act_spec.get(f"{pre}sharded_bytes_per_token_layer", 0)) / tp
        small_layer_us = max(small * tau_small, m * act_bpt / bw_act) if act_bpt > 0 else small * tau_small
        if act_bpt > 0:
            activation_floor_us += max(0.0, small_layer_us - small * tau_small) * n_layers
        add("other", small * n_layers, small_layer_us * n_layers, sec)
        if samp_spec and (sec == "target" or samp_spec.get("per_draft_pass", False)):
            vocab = int(samp_spec.get("vocab_size", 0))
            s_kern = float(samp_spec.get("kernels", 1))
            s_db = float(samp_spec.get("dtype_bytes", 4))
            s_rows = lr if lr is not None else max(1, batch if sec == "draft" else m)
            s_bw_us = (s_rows * vocab * s_db / bw_stream) if vocab > 0 else 0.0
            s_us = float(samp_spec["us_each"]) if "us_each" in samp_spec else max(s_bw_us, s_kern * tau)
            sampling_us += s_us
            add("other", s_kern, s_us, sec)
    small_step = _regime_float(kspec.get("small_per_step", 0), regime_b, "kernels.small_per_step")
    add("other", small_step, small_step * tau_small)
    # Graph replays and the host bubble between them belong to decode steps; a step carrying a prefill chunk runs
    # eagerly (its launches are already priced per kernel).
    g_launch = 0.0 if prefill_chunk else float(kspec.get("graph_launch_us", 0.0)) * float(kspec.get("graphs_per_step", 0))
    h_bubble = 0.0 if prefill_chunk else float(kspec.get("host_bubble_ms", 0.0)) * 1e3
    if g_launch + h_bubble > 0:
        host_bubble_us = g_launch + h_bubble
        add("other", 0.0, host_bubble_us, "target")

    hidden = int(spec["hidden_size"])
    ar_t, ar_d = _allreduce_count(spec)

    def ar_each(tokens):
        if ar_us is not None:
            return ar_us, "given"
        return collective_us(device, "allreduce", tp, tokens * hidden * 2) if tp > 1 else (0.0, "none")

    ar, ar_src = ar_each(toks[0])
    ar_srcs = {ar_src}
    if tp > 1 and ar is None and (ar_t or ar_d) and ar_us is None:
        _warn_no_collectives(device, tp)
    add("comm", ar_t, ar_t * (ar or 0.0))
    for i in range(len(res["draft_rows"])):
        a_i, a_src = ar_each(toks[i + 1])
        if ar_d:
            ar_srcs.add(a_src)
        add("comm", ar_d, ar_d * (a_i or 0.0), "draft")

    total_us = sum(v["us"] for v in cls.values())
    out_tokens = res.get("out_tokens", batch * res["yield"])
    gemm_us_by_src = {src: sum(d["calls"] * d["us_each"] for d in gemm_detail if d["source"] == src)
                      for src in sorted({d["source"] for d in gemm_detail})}
    gemm_shares = _source_shares(gemm_us_by_src)
    return {
        "classes": {k: {"calls": round(v["calls"], 1), "ms": round(v["us"] / 1e3, 4)} for k, v in sorted(cls.items())},
        "kernel_est_ms": total_us / 1e3,
        "tok_per_s": out_tokens / (total_us * 1e-6) if total_us else None,
        "tok_per_s_at_estimate": out_tokens / (total_us * 1e-6) if total_us else None,
        "kernel_min_us": tau, "allreduce_us_each": ar, "allreduce_source": ar_src,
        "allreduce_sources": sorted(ar_srcs),
        "bandwidth_mfma_gbps": bw / 1e3,
        "bandwidth_stream_gbps": bw_stream / 1e3,
        "bandwidth_activation_gbps": bw_act / 1e3,
        "gemm_ops": gemm_detail,
        "bmm_ops": bmm_detail,
        "gemm_ms_by_source": {src: round(v / 1e3, 4) for src, v in gemm_us_by_src.items()},
        "bmm_ms_by_source": {src: round(sum(d["calls"] * d["us_each"] for d in bmm_detail if d["source"] == src) / 1e3, 4)
                             for src in sorted({d["source"] for d in bmm_detail})},
        "moe_ms_by_source": _ms_by_source(moe_detail),
        "attn_ms_by_source": _ms_by_source(attn_detail),
        "attn_ops": attn_detail,
        "moe_ops": moe_detail,
        "activation_floor_ms": round(activation_floor_us / 1e3, 4),
        "sampling_ms": round(sampling_us / 1e3, 4),
        "host_bubble_ms": round(host_bubble_us / 1e3, 4),
        "gemm_shares": gemm_shares,
        "gemm_measured_share": gemm_shares.get("measured", 0.0),
        "gemm_nearest_share": gemm_shares.get("nearest-shape", 0.0),
        "gemm_analytical_share": gemm_shares.get("analytical", 0.0),
    }


COUNT_DRIFT = 0.10  # measured calls per step this far from the model's: the declared kernel structure is off


def _row_flags(est_ms: float, meas_ms: float, model_calls: float, meas_calls: float) -> str:
    flags = []
    if est_ms and meas_ms and meas_ms < 0.9 * est_ms:
        flags.append("BELOW_ESTIMATE")
    elif meas_ms and not est_ms:
        flags.append("NOT_MODELLED")
    if model_calls and meas_calls and abs(meas_calls / model_calls - 1) > COUNT_DRIFT:
        flags.append("COUNT_DRIFT")
    return " ".join(flags)


FLAG_MEANING = {
    "BELOW_ESTIMATE": "measured below 90% of the estimate: bytes, routing or ceiling overstated for that class",
    "NOT_MODELLED": "measured time in a class the model has no kernels for",
    "COUNT_DRIFT": f"measured calls per step differ from the model's by more than {COUNT_DRIFT:.0%}: the declared "
                   "kernel structure (fusions, kernels per layer, which class a kernel lands in) does not match this "
                   "measurement",
}


def stack_notes(m: "Model", case: dict, device: dict) -> list[str]:
    """Where the case's engine or device differs from the stack the model's kernel counts were calibrated on."""
    cal, stack = m.spec.get("calibrated_on") or {}, case.get("stack") or {}
    if not cal:
        return []
    if not isinstance(stack, dict):
        raise ServedfloorError(f"case 'stack' must be an object with engine / version / build, not {type(stack).__name__}")
    notes = []
    ran = dict(stack, device=device.get("name"))
    diff = [k for k in ("engine", "version", "device")
            if cal.get(k) and ran.get(k) and str(cal[k]).lower() != str(ran[k]).lower()]
    if diff:
        def show(d):
            return " ".join(str(d[k]) for k in ("engine", "version") if d.get(k)) + (f" on {d['device']}" if d.get("device") else "")
        notes.append(f"kernel counts of {Path(m.path).stem}{' (' + m.scenario + ')' if m.scenario else ''} were calibrated "
                     f"on {show(cal)}; this case ran {show(ran)}: read call counts and the small-kernel class with care")
    elif ran.get("version") and not cal.get("version"):
        notes.append(f"kernel counts of {Path(m.path).stem}{' (' + m.scenario + ')' if m.scenario else ''} record no engine "
                     f"version ({cal.get('trace') or 'no trace named'}); this case ran {ran.get('engine', '')} "
                     f"{ran['version']}: read call counts and the small-kernel class with care")
    return notes


def _check_case_warnings(m: Model, *, prefill: bool, gemm_shares: dict[str, float], moe_srcs: set[str],
                         attn_srcs: set[str], cancel: float | None, draft_uniform_with_target_route: bool,
                         complete_cancel_ms: float | None = None) -> list[str]:
    warns: list[str] = []
    if gemm_shares and gemm_shares.get("measured", 0.0) == 0.0:
        warns.append("gemm_measured_share is 0%: all GEMM times are borrowed (nearest-shape) or analytical")
    if complete_cancel_ms is not None:
        warns.append(f"error cancellation is complete (|sum(est-meas)| ~= 0 while sum|est-meas| = "
                     f"{complete_cancel_ms:.2f} ms): opposing per-class errors cancel exactly")
    elif cancel is not None and cancel > 2.0:
        warns.append(f"error cancellation factor is {cancel:.2f}x (> 2x): total accuracy hides opposing per-class errors")
    if m.expert_cfg("target") and moe_srcs and "measured" not in moe_srcs:
        warns.append("no measured MoE table used (priced from analytical/extrapolated/nearest-shape)")
    if not prefill and m.spec.get("kv_groups") and attn_srcs and all(s == "analytical" for s in attn_srcs):
        warns.append("no measured attention table used (priced analytically)")
    if draft_uniform_with_target_route:
        warns.append("measured target routing supplied without draft routing; draft MoE uses uniform routing")
    return warns


def check_case(case: dict, device: dict) -> dict:
    """Compare the roofline bound and kernel-level estimate with a measured case (per-class kernel time of one step;
    docs/validation-case.md)."""
    if not isinstance(case, dict) or not isinstance(case.get("model"), str) or not isinstance(case.get("layout"), dict):
        raise ServedfloorError("validation case must be a JSON object with string 'model' and object 'layout'")
    if case.get("scenario") is not None and not isinstance(case.get("scenario"), str):
        raise ServedfloorError(f"case 'scenario' must be a string, not {type(case['scenario']).__name__}")
    kind = case.get("kind")
    if kind not in (None, "decode", "prefill"):
        raise ServedfloorError(f"case 'kind' must be 'decode' or 'prefill' (got {kind!r})")
    lay = case["layout"]
    tp, ep = _req_int(lay, "tp", "case layout"), _req_int(lay, "ep", "case layout")
    m = Model(case["model"], case.get("scenario"))
    if case.get("kind") == "prefill":
        new = _req_int(lay, "new", "case layout")
        chunk = _req_int(lay, "chunk", "case layout", default=8192)
        cached = _req_int(lay, "cached", "case layout", min_val=0, default=0)
        ttft = case.get("measured_ttft_s")
        _need_pos_finite(measured_ttft_s=ttft)
        run = prefill_run(m, device, tp=tp, ep=ep, new=new, chunk=chunk, cached=cached)
        cls: dict[str, float] = defaultdict(float)
        moe_srcs: set[str] = set()
        for st in run["steps"]:
            moe_srcs.update(st.get("moe_ms_by_source", {}))
            for k, v in st["classes"].items():
                cls[k] += v["ms"]
        rpc = run["roofline_plus_comm_ms"]
        gsh = run["gemm_shares"]
        warns = _check_case_warnings(m, prefill=True, gemm_shares=gsh, moe_srcs=moe_srcs,
                                     attn_srcs=set(), cancel=None, draft_uniform_with_target_route=False)
        return {"label": case.get("label"), "kind": "prefill", "chunks": run["chunks"],
                "roofline_ms": run["roofline_ms"], "roofline_plus_comm_ms": rpc, "kernel_est_ms": run["kernel_est_ms"],
                "measured_step_ms": ttft * 1e3 if ttft else None, "measured_kernel_ms": None,
                "measured_to_model": round(ttft * 1e3 / run["kernel_est_ms"], 2) if ttft else None,
                "roofline_gap": round(ttft * 1e3 / run["roofline_ms"], 2) if ttft else None,
                "roofline_plus_comm_gap": round(ttft * 1e3 / rpc, 2) if ttft and rpc else None,
                "gemm_measured_share": round(run["gemm_measured_share"], 6),
                "nearest_share": round(run["gemm_nearest_share"], 6),
                "analytical_share": round(run["gemm_analytical_share"], 6),
                "gemm_shares": {k: round(v, 6) for k, v in gsh.items()},
                "cancellation_factor": None,
                "classes": [{"class": k, "model_calls": 0.0, "measured_calls": 0.0, "kernel_est_ms": round(v, 2),
                             "measured_ms": 0.0, "error_ms": None, "measured_to_model": None, "flag": ""}
                            for k, v in sorted(cls.items())],
                "warnings": warns, "notes": stack_notes(m, case, device), "kernel_est": run}
    batch = _req_int(lay, "batch", "case layout")
    ctx = _req_int(lay, "ctx", "case layout")
    rows = _req_int(lay, "rows", "case layout")
    route_raw = case.get("routing")
    route = {} if route_raw is None else route_raw
    if not isinstance(route, dict):
        raise ServedfloorError(f"case 'routing' must be an object, not {type(route).__name__}")
    step = case.get("measured_step_ms")
    _need_pos_finite(measured_step_ms=step)
    res = decode_step(m, device, tp=tp, ep=ep, batch=batch, ctx=ctx, rows=rows,
                      yield_=lay.get("yield"), touch=route.get("touch"), touch_pairs=route.get("touch_pairs"),
                      draft_touch_pairs=route.get("draft_touch_pairs"), rank_touch=route.get("rank_touch"),
                      draft_touch=route.get("draft_touch"), draft_rank_touch=route.get("draft_rank_touch"),
                      kv_per=lay.get("kv_per"))
    st = kernel_estimate(m, device, res, tp=tp, ep=ep, batch=batch, rows=rows)
    meas = defaultdict(lambda: {"calls": 0.0, "ms": 0.0})
    mcls_raw = case.get("measured_classes")
    cmap_raw = case.get("class_map")
    mcls = [] if mcls_raw is None else mcls_raw
    cmap = {} if cmap_raw is None else cmap_raw
    if not isinstance(mcls, list) or not isinstance(cmap, dict):
        raise ServedfloorError("case 'measured_classes' must be a list and 'class_map' must be an object")
    if not all(isinstance(v, str) for v in cmap.values()):
        raise ServedfloorError("case 'class_map' values must all be strings")
    for part in mcls:
        if not isinstance(part, dict) or not isinstance(part.get("ms"), dict):
            raise ServedfloorError("each entry in 'measured_classes' must be an object with an 'ms' object")
        calls_raw = part.get("calls")
        calls = {} if calls_raw is None else calls_raw
        if not isinstance(calls, dict):
            raise ServedfloorError("each 'measured_classes' entry's 'calls' must be an object")
        for k, ms in part["ms"].items():
            if not _is_finite(ms) or ms < 0:
                raise ServedfloorError(f"measured_classes ms[{k!r}] must be a finite number >= 0 (got {ms!r})")
            cv = calls.get(k, 0.0)
            if not _is_finite(cv) or cv < 0:
                raise ServedfloorError(f"measured_classes calls[{k!r}] must be a finite number >= 0 (got {cv!r})")
            c = cmap.get(k, k)
            meas[c]["ms"] += ms
            meas[c]["calls"] += cv
    has_meas = bool(mcls) and any(v["ms"] > 0 for v in meas.values())
    rows_out = []
    for c in sorted(set(st["classes"]) | set(meas)):
        f = st["classes"].get(c, {"calls": 0.0, "ms": 0.0})
        mm = meas.get(c, {"calls": 0.0, "ms": 0.0})
        rows_out.append({"class": c, "model_calls": f["calls"], "measured_calls": round(mm["calls"], 1),
                         "kernel_est_ms": f["ms"], "measured_ms": round(mm["ms"], 4),
                         "error_ms": round(f["ms"] - mm["ms"], 4) if has_meas else None,
                         "measured_to_model": round(mm["ms"] / f["ms"], 2) if f["ms"] else None,
                         "flag": _row_flags(f["ms"], mm["ms"], f["calls"], mm["calls"])})
    cancel = None
    complete_cancel_ms = None
    if has_meas:
        diffs = [x["kernel_est_ms"] - x["measured_ms"] for x in rows_out
                 if x["model_calls"] or x["measured_calls"] or x["kernel_est_ms"] or x["measured_ms"]]
        gross = sum(abs(d) for d in diffs)
        net = abs(sum(diffs))
        if net > 1e-9:
            cancel = round(gross / net, 4)
        elif gross <= 1e-9:
            cancel = 1.0
        else:
            complete_cancel_ms = gross
    gsh = st["gemm_shares"]
    has_target_route = any(route.get(k) is not None for k in ("touch", "touch_pairs", "rank_touch"))
    warns = _check_case_warnings(
        m, prefill=False, gemm_shares=gsh, moe_srcs=set(st["moe_ms_by_source"]),
        attn_srcs=set(st["attn_ms_by_source"]), cancel=cancel,
        draft_uniform_with_target_route=has_target_route and res.get("draft_routing") == "uniform",
        complete_cancel_ms=complete_cancel_ms,
    )
    rpc = res["roofline_plus_comm_ms"]
    r_bw = _roofline_by_bandwidth(device, res["total_gb_per_rank"] * 1e9, res["t_compute_ms"], res["t_comm_ms"], step)
    out = {"label": case.get("label"), "roofline_ms": res["roofline_ms"], "roofline_plus_comm_ms": rpc,
           "kernel_est_ms": st["kernel_est_ms"],
           "measured_step_ms": step, "measured_kernel_ms": round(sum(x["measured_ms"] for x in rows_out), 4),
           "measured_to_model": round(step / st["kernel_est_ms"], 2) if step else None,
           "roofline_gap": round(step / res["roofline_ms"], 2) if step else None,
           "roofline_plus_comm_gap": round(step / rpc, 2) if step and rpc else None,
           "gemm_measured_share": round(st["gemm_measured_share"], 6),
           "nearest_share": round(st["gemm_nearest_share"], 6),
           "analytical_share": round(st["gemm_analytical_share"], 6),
           "gemm_shares": {k: round(v, 6) for k, v in gsh.items()},
           "cancellation_factor": cancel,
           "classes": rows_out, "warnings": warns, "notes": stack_notes(m, case, device), "kernel_est": st}
    if r_bw:
        out["roofline_by_bandwidth"] = r_bw
    return out


# ------------------------------------------------------------------------------------------------ validate
def _validation_dir() -> Path:
    """Resolve the default validation-case directory: $SERVEDFLOOR_CASES, else ./examples/validation
    (the current clone root, including after non-editable `pip install .`), else next to the package."""
    env = os.environ.get("SERVEDFLOOR_CASES")
    if env:
        return Path(env)
    cwd = Path.cwd() / "examples" / "validation"
    try:
        if cwd.is_dir():
            return cwd
    except OSError:
        pass
    pkg = Path(__file__).resolve().parents[1] / "examples" / "validation"
    return pkg


def check_step_growth(rows: list[dict], *, ratio_tol: float = 0.20) -> list[dict]:
    """Flag decode batch transitions where measured step growth diverges from estimated step growth
    (a signal of an unmodelled kernel-selection or launch-count regime shift)."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("phase") != "decode" or not r.get("batch") or not r.get("measured_ms") or not r.get("kernel_est_ms"):
            continue
        groups[(r.get("device"), r.get("model"), r.get("layout"), r.get("rows"))].append(r)
    flags: list[dict] = []
    for (dev, model, layout, qrows), items in sorted(
            groups.items(), key=lambda kv: tuple("" if x is None else str(x) for x in kv[0])):
        # Cluster items with similar context (within 20%) so cross-context rows are not compared.
        clusters: list[list[dict]] = []
        for it in sorted(items, key=lambda x: (x.get("ctx") or 0, x["batch"])):
            placed = False
            for cl in clusters:
                ref_ctx = cl[0].get("ctx") or 0
                cur_ctx = it.get("ctx") or 0
                if ref_ctx and cur_ctx and abs(cur_ctx - ref_ctx) / ref_ctx <= 0.20:
                    cl.append(it)
                    placed = True
                    break
            if not placed:
                clusters.append([it])
        for cl in clusters:
            by_b: dict[int, list[dict]] = defaultdict(list)
            for it in cl:
                by_b[int(it["batch"])].append(it)
            bs = sorted(by_b)
            for b0, b1 in zip(bs, bs[1:]):
                m0 = statistics.median(x["measured_ms"] for x in by_b[b0])
                m1 = statistics.median(x["measured_ms"] for x in by_b[b1])
                e0 = statistics.median(x["kernel_est_ms"] for x in by_b[b0])
                e1 = statistics.median(x["kernel_est_ms"] for x in by_b[b1])
                mg, eg = m1 / m0, e1 / e0
                div = mg / eg
                if div > 1.0 + ratio_tol or div < 1.0 / (1.0 + ratio_tol):
                    rtag = f" rows={qrows}" if qrows is not None else ""
                    flags.append({
                        "flag": "REGIME_SHIFT", "device": dev, "model": model, "layout": layout, "rows": qrows,
                        "batch_from": b0, "batch_to": b1,
                        "measured_growth": round(mg - 1.0, 4), "estimate_growth": round(eg - 1.0, 4),
                        "growth_ratio": round(div, 4),
                        "message": (f"REGIME_SHIFT ({model} on {dev} {layout}{rtag} B{b0}->B{b1}): "
                                    f"measured grew {mg - 1:+.1%} vs estimate {eg - 1:+.1%} (ratio {div:.2f}x)"),
                    })
    return flags


def validate_cases(paths: list[Path], device: dict) -> dict:
    """Run every validation case and summarise: one row per case, plus per-class rows for cases with measured classes.

    `device` is the default; a case that names its own `"device"` (bundled name or path) is run on that device.
    """
    rows, classes, loaded, tput, skipped = [], [], {}, [], []
    cases = {}
    for path in sorted(paths):
        _need_file(path, "validation case")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as e:
            raise ServedfloorError(f"{path.name}: not readable JSON ({e})") from None
        # A cases directory can also hold other JSON (saved results, receipts): skip it, and say so.
        if not isinstance(data, dict):
            skipped.append({"file": path.name, "reason": f"a JSON {type(data).__name__}, not a case object"})
        elif data.get("kind") != "throughput" and not (isinstance(data.get("model"), str)
                                                       and isinstance(data.get("layout"), dict)):
            skipped.append({"file": path.name, "reason": "no 'model' and 'layout'"})
        else:
            cases[path] = data
    if not cases:
        raise ServedfloorError(f"no validation cases among {len(paths)} JSON file(s)")
    siblings = {p.stem: c for p, c in cases.items()}
    for path, case in cases.items():
        dname = case.get("device")
        if dname is not None and not isinstance(dname, str):
            raise ServedfloorError(f"{path.name}: 'device' must be a string, not {type(dname).__name__}")
        if dname and dname not in loaded:
            loaded[dname] = load_device(dname)
        dev = loaded[dname] if dname else device
        if case.get("kind") == "throughput":
            from . import throughput as tp_mod
            tput.append(tp_mod.validate_throughput(path, case, dev, siblings))
            continue
        r = check_case(case, dev)
        lay = case["layout"]
        m = Model(case["model"], case.get("scenario"))
        prefill = case.get("kind") == "prefill"
        meas = r["measured_step_ms"]
        rows.append({
            "case": path.stem, "device": dev["name"], "model": m.spec["name"] + (f" ({m.scenario})" if m.scenario else ""),
            "phase": "prefill" if prefill else "decode", "layout": f"TP{lay['tp']}/EP{lay['ep']}",
            "batch": None if prefill else lay["batch"], "ctx": lay.get("cached", 0) + lay["new"] if prefill else lay["ctx"],
            "basis": case.get("measured_basis"), "roofline_ms": r["roofline_ms"],
            "roofline_plus_comm_ms": r["roofline_plus_comm_ms"], "kernel_est_ms": r["kernel_est_ms"],
            "measured_ms": meas, "measured_to_model": r["measured_to_model"],
            "roofline_gap": r["roofline_gap"], "roofline_plus_comm_gap": r["roofline_plus_comm_gap"],
            "gemm_measured_share": r["gemm_measured_share"], "nearest_share": r["nearest_share"],
            "analytical_share": r["analytical_share"], "cancellation_factor": r["cancellation_factor"],
            "warnings": r["warnings"], "label": case.get("label"), "notes": r["notes"]})
        if not prefill and case.get("measured_classes"):
            classes += [{"case": path.stem} | x for x in r["classes"]
                        if x["model_calls"] or x["measured_calls"] or x["kernel_est_ms"] or x["measured_ms"]]
    out = {"device": device["name"], "devices": sorted({r["device"] for r in rows}), "cases": rows, "classes": classes}
    rows_by_case = {p.stem: None if c.get("kind") == "prefill" else c["layout"].get("rows")
                    for p, c in cases.items() if c.get("kind") != "throughput"}
    regime_flags = check_step_growth([r | {"rows": rows_by_case.get(r["case"])} for r in rows])
    if regime_flags:
        out["regime_flags"] = regime_flags
    if skipped:
        out["skipped"] = skipped
    if tput:
        from . import throughput as tp_mod
        out["throughput"] = tput
        out["throughput_summary"] = tp_mod.throughput_summary(tput)
    return out


def _print_flag_legend(flags) -> None:
    seen = {t for f in flags for t in f.split()}
    for t in FLAG_MEANING:
        if t in seen:
            print(f"  {t}: {FLAG_MEANING[t]}")


def _print_validate(res: dict) -> None:
    devs = res["devices"]
    print(f"servedfloor validate, device {', '.join(devs) if len(devs) > 1 else res['device']}: roofline bound and kernel-level "
          "estimate vs measured, one row per case (ms)")
    print(f"{'case':<26} {'model':<37} {'device':<7} {'phase':<7} {'layout':<7} {'B':>2} {'ctx':>7} | {'roofline':>8} {'kernel est':>10} "
          f"{'measured':>9} | {'meas/model':>10} {'gap':>6} {'gemm%':>6}  measured basis")
    for r in res["cases"]:
        b = "-" if r["batch"] is None else r["batch"]
        meas = "-" if r["measured_ms"] is None else f"{r['measured_ms']:.1f}"
        rs = "-" if r["measured_to_model"] is None else f"{r['measured_to_model']:.2f}"
        rb = "-" if r["roofline_gap"] is None else f"{r['roofline_gap']:.2f}"
        gs = "-" if r.get("gemm_measured_share") is None else f"{r['gemm_measured_share']:.0%}"
        cf = r.get("cancellation_factor")
        cf_note = f"  [cancel {cf:.2f}x]" if cf is not None and cf > 2.0 else ""
        print(f"{r['case']:<26} {r['model']:<37} {r['device']:<7} {r['phase']:<7} {r['layout']:<7} {b:>2} {r['ctx']:>7} | "
              f"{r['roofline_ms']:>8.1f} {r['kernel_est_ms']:>10.1f} {meas:>9} | "
              f"{rs:>10} {rb:>6} {gs:>6}  {r['basis'] or ''}{cf_note}")
    if res["classes"]:
        print("\nper class, for the cases with measured kernel durations (calls per step; ms per step)")
        print(f"{'case':<26} {'class':<10} {'calls model':>11} {'calls meas':>10} {'est ms':>8} {'meas ms':>8} "
              f"{'meas/model':>10}  flag")
        for x in res["classes"]:
            ratio = "-" if x["measured_to_model"] is None else f"{x['measured_to_model']:.2f}"
            print(f"{x['case']:<26} {x['class']:<10} {x['model_calls']:>11.0f} {x['measured_calls']:>10.0f} "
                  f"{x['kernel_est_ms']:>8.2f} {x['measured_ms']:>8.2f} {ratio:>10}  {x['flag']}")
        _print_flag_legend(x["flag"] for x in res["classes"])
    notes = [(r["case"], n) for r in res["cases"] for n in r.get("notes", [])]
    if notes:
        print("\nstack: cases run on another engine or device than the model's kernel counts were calibrated on")
        for case, n in notes:
            print(f"  {case}: {n}")
    for rf in res.get("regime_flags", []):
        print(f"warning: {rf['message']}")
    if res.get("throughput"):
        from . import throughput as tp_mod
        tp_mod.print_throughput_validation(res["throughput"])
    if res.get("loso"):
        from . import throughput as tp_mod
        tp_mod.print_loso_validation(res["loso"])
    for x in res.get("skipped", []):
        print(f"skipped {x['file']}: {x['reason']}")


# ------------------------------------------------------------------------------------------------ kernel tag
def _board_reference(device: dict) -> tuple[dict, str | None]:
    """Display only. Keep arithmetic upper limits out of the measured device and cost model."""
    if "board_peak_tflops" in device:
        board = device["board_peak_tflops"]
        references = {fmt: rate for fmt, rate in board.items()
                      if _is_finite(rate) and rate > 0} if isinstance(board, dict) else {}
        return references, "device profile" if references else None
    if device.get("device") == "AMD Instinct MI308X" and device.get("cu") == 80:
        # Clock assumption from docs/bundled-data.md, dense operations/CU/cycle from the AMD table in docs/diagnose.md.
        return {"fp8": 80 * 1420 * 4096 / 1e6, "bf16": 80 * 1420 * 2048 / 1e6}, "CDNA 3 dense estimate, 80 CU at 1420 MHz"
    return {}, None


def _weighted_peak(work: dict, rates: dict) -> float | None:
    """Harmonic mean weighted by FLOPs. Every active format must have a reference."""
    if not work or not isinstance(rates, dict):
        return None
    for family, flops in work.items():
        if not math.isfinite(flops) or flops <= 0:
            return None
        value = rates.get(family)
        if not _is_finite(value) or value <= 0:
            return None
    return sum(work.values()) / sum(f / rates[k] for k, f in work.items())


def _compute_metrics(work: dict, ms: float, measured: dict, board: dict, reason: str | None = None) -> dict:
    """Per rank. Expert routing changes modeled reads independently of useful top-k FLOPs."""
    total = sum(work.values())
    peak = _weighted_peak(work, measured)
    theoretical = _weighted_peak(work, board)
    rate = None
    if not work:
        reason = "no_modeled_flops"
    elif not reason:
        if not math.isfinite(ms) or ms <= 0:
            reason = "missing_duration"
        elif peak is None:
            reason = "missing_compute_reference"
        elif theoretical is not None and total / (ms * 1e9) > theoretical:
            reason = "above_theoretical_peak"
        else:
            rate = total / (ms * 1e9)
    return {
        "flops_per_rank": total if work else None, "flops_by_format": work,
        "useful_tflops": rate, "measured_peak_tflops": peak, "board_peak_tflops": theoretical,
        "pct_of_measured_peak": 100 * rate / peak if rate is not None else None,
        "pct_of_board_peak": 100 * rate / theoretical if rate is not None and theoretical else None,
        "above_measured_reference": rate > peak if rate is not None else None,
        "withheld_reason": reason,
    }


def kernel_tag(device: dict, us: float, nbytes: float, flops: float, fmt: str | None = None,
               latency_pct: float = 10.0) -> dict:
    """Binding tag for one kernel: share of the measured stream-read and GEMM ceilings it reached.

    `latency` means neither share reaches `latency_pct`, or the kernel's own roofline time (bytes / FLOPs) is below twice the
    device's minimum kernel time: the kernel is too small or too serial to load the machine, so bandwidth or FLOP
    work will not move it; launch count, fusion or occupancy will.
    """
    for key, value in (("us", us), ("bytes", nbytes), ("flops", flops)):
        if not _is_finite(value) or value < 0 or (key == "us" and value == 0):
            raise ServedfloorError(f"invalid {key}: {value!r}")
    if fmt is not None and not isinstance(fmt, str):
        raise ServedfloorError(f"unknown compute format {fmt!r}")
    fam = COMPUTE_FAMILY.get(fmt, fmt)
    have = sorted(device["gemm_peak_tflops"])
    if fam is not None and fam not in COMPUTE_FAMILY.values() and fam not in have:
        raise ServedfloorError(f"unknown compute format {fmt!r}; use one of {sorted(COMPUTE_FAMILY)} or a peak family "
                               f"in the device ({have})")
    if fam is not None and fam not in have:
        raise ServedfloorError(f"device {device.get('name')} has no measured {fam} peak (has: {', '.join(have)})")

    # A FLOP count and time suffice for throughput. A reference comparison also needs an explicit format.
    board, source = _board_reference(device)
    measured = {k: v["tflops"] for k, v in device["gemm_peak_tflops"].items()}
    metrics = _compute_metrics({fam: flops} if flops and fam else {}, us / 1e3, measured, board)
    if flops and fam is None:
        metrics.update(flops_per_rank=flops, useful_tflops=flops / (us * 1e6), withheld_reason="missing_dtype")
    gbps = nbytes / (us * 1e3)
    hbm_kind = "stream" if flops == 0 else "mfma"
    hbm_ref_gbps = _read_gbps_for_op(device, hbm_kind)
    mem_pct = 100 * gbps / hbm_ref_gbps
    comp_pct = metrics["pct_of_measured_peak"] if flops else 0.0
    if flops and comp_pct is None:
        tag, roofline_us = "unknown", None
    else:
        compute_us = flops / (metrics["measured_peak_tflops"] * 1e6) if flops else 0.0
        roofline_us = max(nbytes / (hbm_ref_gbps * 1e3), compute_us)
        tau = device.get("kernel_min_us") or 0.0
        if max(mem_pct, comp_pct or 0.0) < latency_pct or (tau and roofline_us < 2 * tau):
            tag = "latency"
        else:
            tag = "memory" if mem_pct >= (comp_pct or 0.0) else "compute"
    return {"gbps": gbps, "tflops": flops / (us * 1e6),
            "mem_pct": mem_pct, "compute_pct": comp_pct, "tag": tag,
            "hbm_read_kind": hbm_kind, "hbm_read_gbps_ref": hbm_ref_gbps,
            "roofline_us": roofline_us, "roofline_gap": us / roofline_us if roofline_us else None,
            "compute_family": fam, "board_peak_source": source if metrics["board_peak_tflops"] else None,
            **metrics}


# --------------------------------------------------------------------------------------------------------- CLI
def load_device(path: str | Path) -> dict:
    p = _resolve(path, "device", ".json")
    dev = _read_json(p, "device profile", expect_dict=True)
    if (not isinstance(dev.get("name"), str) or not isinstance(dev.get("gemm_peak_tflops"), dict)
            or not _is_finite(dev.get("hbm_read_gbps")) or dev["hbm_read_gbps"] <= 0):
        raise ServedfloorError(f"device profile {p}: requires string 'name', positive 'hbm_read_gbps', "
                               "and object 'gemm_peak_tflops'")
    for fmt, entry in dev["gemm_peak_tflops"].items():
        tf = entry.get("tflops") if isinstance(entry, dict) else None
        if not _is_finite(tf) or tf <= 0:
            raise ServedfloorError(f"device profile {p}: gemm_peak_tflops[{fmt!r}].tflops must be finite and > 0")
    for bkey in ("board_hbm_gbps", "hbm_read_microbench_gbps", "hbm_read_mfma_gbps", "hbm_read_stream_gbps",
                 "activation_gbps"):
        bv = dev.get(bkey)
        if bv is not None and (not _is_finite(bv) or bv <= 0):
            raise ServedfloorError(f"device profile {p}: {bkey!r} must be finite and > 0")
    for tkey in ("gemm_table", "moe_table", "attn_table", "prefill_attn_table", "prefill_sparse_attn_table", "bmm_table",
                 "prefill_indexer_table", "prefill_topk_table", "prefill_gather_table"):
        if dev.get(tkey) is not None and not isinstance(dev[tkey], dict):
            raise ServedfloorError(f"device profile {p}: {tkey!r} must be a JSON object")
    for fam, rows in (dev.get("prefill_attn_table") or {}).items():  # [q, cached, qh, kvh, hd, us, fph]
        for r in rows if isinstance(rows, list) else [None]:
            if not (isinstance(r, list) and len(r) == 7 and all(_is_finite(x) for x in r)
                    and r[0] > 0 and r[1] >= 0 and min(r[2:]) > 0):
                raise ServedfloorError(f"device profile {p}: prefill_attn_table[{fam!r}] rows must be "
                                       f"[queries > 0, cached >= 0, q_heads, kv_heads, head_dim, us, flops_per_head_token > 0], got {r!r}")
    for lkey in ("collectives", "rccl"):
        if dev.get(lkey) is not None and not isinstance(dev[lkey], list):
            raise ServedfloorError(f"device profile {p}: {lkey!r} must be a JSON list")
    return dev


def _print_kernel_estimate(results: list[dict]) -> None:
    print(f"{'TP/EP':>6} {'B':>3} {'rows':>4} {'ctx':>7} | {'roofline ms':>11} {'kernel est ms':>13} {'tok/s at est':>12} {'tok/s/GPU':>9} |"
          f" {'gemm':>6} {'moe':>6} {'attn':>6} {'comm':>6} {'other':>6} {'draft':>6}  (ms per step, per rank)")
    for r in results:
        st = r["kernel_est"]
        c = {k: v["ms"] for k, v in st["classes"].items()}
        gpus = r["tp"] if r["ep"] <= r["tp"] else r["ep"]
        rows_s = f"{r['rows']:g}" if isinstance(r["rows"], float) else str(r["rows"])
        print(f"{r['tp']:>3}/{r['ep']:<2} {r['batch']:>3} {rows_s:>4} {r['ctx']:>7} | {r['roofline_ms']:>11.2f} "
              f"{st['kernel_est_ms']:>13.2f} {st['tok_per_s']:>12.0f} {st['tok_per_s'] / gpus:>9.1f} | "
              + " ".join(f"{c.get(k, 0):>6.2f}" for k in ("gemm", "moe", "attention", "comm", "other", "draft")))
    for key, label in (("gemm_ms_by_source", "gemm"), ("moe_ms_by_source", "moe"), ("attn_ms_by_source", "attention")):
        srcs = sorted({x for r in results for x in r["kernel_est"].get(key, {})})
        if srcs:
            print(f"  {label} priced from: " + ", ".join(
                f"{'measured table (' + x + ')' if x in ('measured', 'extrapolated', 'nearest-shape') else x}"
                for x in srcs) + ("" if srcs != ["analytical"] else " (no measured table in this device / spec)"))


_AR_SOURCES = {"measured": "measured engine all-reduce", "extrapolated": "measured engine all-reduce (extrapolated)",
               "rccl": "RCCL table", "given": "--ar-us", "none": "none (TP1 or no collective data)"}


def _f2(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def _read_label(dev: dict, board: bool, stream: bool = False) -> str:
    if board:
        return "(board)"
    if stream:
        return "(stream micro-benchmark)"
    if not dev.get("hbm_read_note"):
        return "(measured micro-benchmark)"
    mb = dev.get("hbm_read_microbench_gbps")
    return f"(read rate from an extra measurement record; micro-benchmark {mb:.0f} GB/s)" if mb else "(read rate from an extra measurement record)"


def _scenario_tag(model: Model) -> str:
    return f" scenario={model.scenario}" if model.scenario else ""


def _print_decode(model: Model, results: list[dict]) -> None:
    p = model.params()
    print(f"{model.spec['name']}{_scenario_tag(model)}  params {p['total']/1e9:.1f}B, active "
          f"{p['active_excl_lookup']/1e9:.1f}B (excl. lookup/unread {p['lookup_or_unread']/1e9:.1f}B), "
          f"checkpoint {model.inventory['weight_bytes']/1e9:.1f} GB")
    print(f"{'TP/EP':>6} {'B':>3} {'rows':>4} {'ctx':>7} {'GB/rank':>8} {'kv GB':>6} {'mem ms':>7} {'cmp ms':>7} "
          f"{'bind':>7} {'tok/s at bound':>14} {'AR ms':>6} {'+AR at bound':>12}")
    for r in results:
        kv = sum(v for k, v in r["bytes_per_rank"].items() if k.startswith("kv:"))
        rows_s = f"{r['rows']:g}" if isinstance(r["rows"], float) else str(r["rows"])
        print(f"{r['tp']:>3}/{r['ep']:<2} {r['batch']:>3} {rows_s:>4} {r['ctx']:>7} {r['total_gb_per_rank']:>8.2f} "
              f"{kv/1e9:>6.2f} {r['t_mem_ms']:>7.2f} {r['t_compute_ms']:>7.2f} {r['binding']:>7} "
              f"{r['tok_per_s_at_roofline']:>14.0f} {r['t_comm_ms']:>6.2f} {r['tok_per_s_at_roofline_plus_comm']:>12.0f}")


def main(argv: list[str] | None = None) -> int:
    warnings.formatwarning = lambda msg, *_a, **_k: f"servedfloor: note: {msg}\n"
    ap = argparse.ArgumentParser(prog="servedfloor", description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", action="version", version=__version__)
    dev_default = os.environ.get("SERVEDFLOOR_DEVICE")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("device", help="build a device profile from micro-benchmark measurement records")
    d.add_argument("--records", required=True, type=Path)
    d.add_argument("--rccl", type=Path)
    d.add_argument("--board-hbm-gbps", type=float)
    d.add_argument("--name", required=True)
    d.add_argument("--extra", type=Path, nargs="*", default=[],
                   help="extra records: kernel_min (minimum kernel duration) / collective / hbm (read rate)")
    d.add_argument("--out", type=Path)

    i = sub.add_parser("inventory", help="grouped tensor dtype/shape/bytes from safetensors headers")
    src = i.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf", metavar="REPO")
    src.add_argument("--weights-dir", type=Path)
    src.add_argument("--raw", type=Path, help="raw header dump {shards: {shard: {name: [dtype, shape, bytes]}}}")
    i.add_argument("--revision", default="main")
    i.add_argument("--hf-base", default="https://huggingface.co")
    i.add_argument("--section", action="append", default=[], metavar="NAME=FIRST[-LAST]",
                   help="group these decoder layers apart under a section name, e.g. mtp=78 for an MTP layer or loop=26-53 "
                        "for layers the model runs twice ([section_alias] and [[repeat]] in the model spec); repeatable")
    i.add_argument("--out", type=Path, required=True)

    c = sub.add_parser("decode", help="roofline bound and kernel-level estimate per decode step for a model spec")
    c.add_argument("--model", required=True, help="model TOML path or bundled name (e.g. ergo)")
    c.add_argument("--scenario")
    c.add_argument("--device", default=dev_default, required=dev_default is None,
                   help="device JSON path or name; default $SERVEDFLOOR_DEVICE")
    c.add_argument("--tp", type=int, default=8)
    c.add_argument("--ep", type=int, default=1)
    c.add_argument("--batch", type=int, nargs="+", default=[1, 4, 8])
    c.add_argument("--ctx", type=int, nargs="+", default=[8192])
    c.add_argument("--rows", type=float, default=1, help="token rows verified per request in the target pass (int or float)")
    c.add_argument("--yield", dest="yield_", type=float, help="output tokens per request per step (accepted + 1)")
    c.add_argument("--expert-touch", type=float, help="distinct experts per layer (default: uniform routing)")
    c.add_argument("--rank-touch", type=float, help="busiest rank's distinct experts per layer (measured routing)")
    c.add_argument("--draft-expert-touch", type=float, help="distinct draft experts per layer per pass (measured routing)")
    c.add_argument("--draft-rank-touch", type=float, help="busiest rank's distinct draft experts per layer per pass")
    c.add_argument("--kv-per", choices=("row", "request"), help="override every KV group's reader unit")
    c.add_argument("--board", action="store_true",
                   help="use the board HBM figure instead of the measured read (roofline bound, plus analytical and "
                        "folded terms in the kernel-level estimate; measured table lookups are unchanged)")
    c.add_argument("--stream", action="store_true",
                   help="use the device's stream micro-benchmark read rate instead of hbm_read_gbps (a reference "
                        "rate: lower than a fitted record moves the bound up, not to safer ground; only --board is a "
                        "hard bound on the bandwidth term; measured table lookups are unchanged)")
    c.add_argument("--ar-us", type=float,
                   help="per all-reduce time in us; default: the device's measured engine collective, else RCCL")
    c.add_argument("--roofline-only", action="store_true", help="print only the whole-step roofline table")
    c.add_argument("--json", type=Path, metavar="PATH", help="write full results as JSON to this path")

    pf = sub.add_parser("prefill", help="chunked prefill: per-chunk roofline bound, kernel-level estimate and TTFT")
    pf.add_argument("--model", required=True)
    pf.add_argument("--scenario")
    pf.add_argument("--device", default=dev_default, required=dev_default is None)
    pf.add_argument("--tp", type=int, default=8)
    pf.add_argument("--ep", type=int, default=1)
    pf.add_argument("--new", type=int, nargs="+", required=True, help="new (uncached) prompt tokens")
    pf.add_argument("--cached", type=int, nargs="+", default=[0], help="prefix tokens already in the KV cache")
    pf.add_argument("--chunk", type=int, default=8192, help="tokens per prefill step (max-num-batched-tokens)")
    pf.add_argument("--decode-batch", type=int, default=0, help="decode requests sharing each prefill step")
    pf.add_argument("--decode-rows", type=int, default=1)
    pf.add_argument("--decode-ctx", type=int)
    pf.add_argument("--kv-per", choices=("row", "request"))
    pf.add_argument("--ar-us", type=float)
    pf.add_argument("--prefill-q-split", action=argparse.BooleanOptionalAction, default=None,
                    help="split each chunk's queries of replicated index groups across the TP ranks (a vLLM build with "
                         "query-split indexers, not stock vLLM 0.34); "
                         "default: each group's prefill_q_split, false unless the spec says so")
    pf.add_argument("--replay", action="store_true",
                    help="vLLM's SWA bounded replay: layers from [prefill_replay] start_layer run only the last rows "
                         "of each chunk")
    pf.add_argument("--indexer-tables", action="store_true",
                    help="price index groups that name a prefill_family from the device's measured prefill indexer "
                         "and top-k tables, inside their measured points, and the prefix gathers a group lists under "
                         "prefill_gather from the gather table")
    pf.add_argument("--json", type=Path, metavar="PATH", help="write full results as JSON to this path")

    sp = sub.add_parser("steps", help="per-step times from an engine's iteration log (vLLM "
                                      "--enable-logging-iteration-details): decode, prefill and mixed steps, slope over "
                                      "position, and the estimate beside them")
    sp.add_argument("log", type=Path)
    sp.add_argument("--chunk", type=int, help="a full chunk (default: the largest context-token count in the log)")
    sp.add_argument("--model", help="estimate every step that carries context tokens with this model")
    sp.add_argument("--scenario")
    sp.add_argument("--device", default=dev_default)
    sp.add_argument("--tp", type=int, default=8)
    sp.add_argument("--ep", type=int, default=1)
    sp.add_argument("--ctx", type=int, default=8192,
                    help="context length used when estimating decode buckets with --model (default 8192)")
    sp.add_argument("--prefill-q-split", action=argparse.BooleanOptionalAction, default=None)
    sp.add_argument("--replay", action="store_true")
    sp.add_argument("--indexer-tables", action="store_true")
    sp.add_argument("--json", type=Path, metavar="PATH")

    ce = sub.add_parser("ceiling", help="closed-loop output tok/s at the board's and the measured hardware limits, "
                                        "beside a measured rate (docs/throughput.md)")
    ce.add_argument("--model", required=True)
    ce.add_argument("--scenario")
    ce.add_argument("--device", default=dev_default, required=dev_default is None)
    ce.add_argument("--tp", type=int, default=8)
    ce.add_argument("--ep", type=int, default=1)
    ce.add_argument("--rows", type=float, default=1, help="token rows verified per request (1 + draft tokens)")
    ce.add_argument("--yield", dest="yield_", type=float,
                    help="output tokens per request per verify step (1 + accepted / drafts); required with --rows > 1")
    ce.add_argument("--concurrency", type=int, nargs="+", required=True, help="requests in flight (closed loop)")
    ce.add_argument("--input", type=int, required=True, help="prompt tokens per request")
    ce.add_argument("--cached", type=int, default=0, help="prompt tokens served from the prefix cache")
    ce.add_argument("--output", type=int, required=True, help="output tokens per request")
    ce.add_argument("--chunk", type=int, default=8192, help="tokens per prefill step (max-num-batched-tokens)")
    ce.add_argument("--expert-touch", type=float, help="measured distinct experts per layer and decode step")
    ce.add_argument("--prefill-q-split", action=argparse.BooleanOptionalAction, default=None,
                    help="as in prefill: index queries split across the TP ranks")
    ce.add_argument("--replay", action="store_true", help="as in prefill: SWA bounded replay")
    ce.add_argument("--indexer-tables", action="store_true", help="as in prefill (kernel-estimate row only)")
    ce.add_argument("--measured-tok-s", type=float, nargs="+", metavar="TOK_S",
                    help="measured output tok/s, one per --concurrency: prints it as a share of each limit")
    ce.add_argument("--json", type=Path, metavar="PATH", help="write full results as JSON to this path")

    tq = sub.add_parser("throughput", help="closed-loop output tok/s, E2E and TPOT of a fixed-shape workload, "
                                           "calibrated with measured cases (docs/throughput.md)")
    tq.add_argument("--model", required=True)
    tq.add_argument("--scenario")
    tq.add_argument("--device", default=dev_default, required=dev_default is None)
    tq.add_argument("--tp", type=int, default=8)
    tq.add_argument("--ep", type=int, default=1)
    tq.add_argument("--rows", type=int, default=1, help="token rows verified per request (1 + draft tokens)")
    tq.add_argument("--concurrency", type=int, nargs="+", required=True, help="requests in flight (closed loop)")
    tq.add_argument("--input", type=int, required=True, help="prompt tokens per request")
    tq.add_argument("--cached", type=int, default=0, help="prompt tokens served from the prefix cache")
    tq.add_argument("--output", type=int, required=True, help="output tokens per request")
    tq.add_argument("--yield", dest="yield_", type=float,
                    help="output tokens per request per verify step (1 + accepted / drafts); required with --rows > 1")
    tq.add_argument("--yield-range", type=float, nargs=2, metavar=("LO", "HI"), help="widen the interval (tok/s and TPOT) over this yield range")
    tq.add_argument("--yield-grid", type=float, nargs="+", metavar="Y", help="also evaluate output tok/s across these yield values (by_yield)")
    tq.add_argument("--chunk", type=int, default=8192, help="tokens per prefill step (max-num-batched-tokens)")
    tq.add_argument("--prefill-q-split", action=argparse.BooleanOptionalAction, default=None,
                    help="forward --prefill-q-split to prefill_run for replicated index groups")
    tq.add_argument("--replay", action="store_true",
                    help="enable [prefill_replay] SWA bounded replay when pricing prefill chunks")
    tq.add_argument("--indexer-tables", action="store_true",
                    help="use measured prefill indexer/top-k/gather tables when pricing prefill chunks")
    tq.add_argument("--calibrate", type=Path, nargs="+", metavar="CASE",
                    help="measured decode-step cases (decode ratio per batch) and prefill TTFT cases (prefill ratio)")
    tq.add_argument("--decode-ratio", nargs="+", action="extend", metavar="B:K",
                    help="measured / estimated decode step at batch B (repeat same B to report/propagate spread)")
    tq.add_argument("--prefill-ratio", type=float, action="append", metavar="K",
                    help="measured / estimated prefill time (repeat flag to report/propagate spread)")
    tq.add_argument("--bias", type=float, default=0.0, metavar="B",
                    help="prior-fitted signed median error (P/M - 1) from earlier runs to report bias-adjusted output "
                         "alongside raw (P_adj = P / (1 + B)); never tune on the scoring set")
    tq.add_argument("--bench", nargs="+", action="extend", metavar="SPEC",
                    help="measured benchmark cell c=,input=,cached=,output=,yield=,tok_s=: fits the prefill ratio "
                         "(with decode ratios) or one ratio for both phases")
    tq.add_argument("--json", type=Path, metavar="PATH", help="write full results as JSON to this path")

    sc = sub.add_parser("selfcheck", help="leave-one-out error of the device's GEMM, MoE and attention interpolation")
    sc.add_argument("--device", default=dev_default, required=dev_default is None)
    sc.add_argument("--json", type=Path, metavar="PATH", help="write full results as JSON to this path")

    ck = sub.add_parser("check", help="kernel-level estimate vs a measured step (per-class kernel time)")
    ck.add_argument("cases", nargs="+", type=Path)
    ck.add_argument("--device", default=dev_default,
                    help="device JSON path or name; default: each case's own `device`, else $SERVEDFLOOR_DEVICE "
                         "(a --device that differs from a case's `device` is used, with a warning)")
    ck.add_argument("--trace-census", action="store_true",
                    help="derive piecewise batch-keyed small_per_layer and kv_groups[].kernels tables from multi-batch decode cases")
    ck.add_argument("--json", type=Path, metavar="PATH", help="write full results as JSON to this path")

    va = sub.add_parser("validate", help="run every validation case in a directory and print roofline bound and kernel-level estimate vs measured")
    va.add_argument("--cases", type=Path, default=None, metavar="DIR",
                    help="directory of validation cases (default: $SERVEDFLOOR_CASES, ./examples/validation, or checkout)")
    va.add_argument("--device", default=dev_default or "mi308x", help="default device JSON path or name for cases that do not name one (default mi308x)")
    va.add_argument("--loso", action="store_true", help="also run leave-one-session-out cross-validation on throughput cases")
    va.add_argument("--json", type=Path, metavar="PATH", help="write full results as JSON to this path")

    k = sub.add_parser(
        "kernel",
        help="binding tag per kernel from duration + bytes + flops",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Tag each JSONL kernel record as memory-bound, compute-bound, or launch-bound.\n\n"
            "Input JSONL schema (one JSON object per line):\n"
            "  kernel  (string, required)  kernel label/name (not 'name')\n"
            "  us      (float,  required)  measured kernel duration in microseconds (> 0)\n"
            "  bytes   (float,  optional)  HBM bytes transferred (default 0)\n"
            "  flops   (float,  optional)  FLOPs performed (default 0)\n"
            "  dtype   (string, optional)  compute format when flops > 0: bf16 | fp8 | a16w4 | a8w4 (not 'format')\n"
        ),
    )
    k.add_argument("--in", dest="inp", required=True, type=Path, help="JSONL kernel records file (see schema above)")
    k.add_argument("--device", default=dev_default, required=dev_default is None)

    dg = sub.add_parser("diagnose", help="diagnose multi-rank Kineto traces against hardware roofline and kernel floor")
    dg.add_argument("traces", nargs="+", type=Path, help="trace directory or rank*.pt.trace.json[.gz] files")
    dg.add_argument("--model", help="model TOML path or bundled name (for hardware roofline and kernel-floor comparison)")
    dg.add_argument("--scenario", help="model scenario name")
    dg.add_argument("--device", default=dev_default, help="device JSON path or name (default $SERVEDFLOOR_DEVICE)")
    dg.add_argument("--tp", type=int, default=8)
    dg.add_argument("--ep", type=int, default=1)
    dg.add_argument("--batch", type=int, default=1)
    dg.add_argument("--ctx", type=int, default=8192)
    dg.add_argument("--rows", type=float, default=6, help="verified token rows per request (int or float; default 6)")
    dg.add_argument("--tokens", type=float, help="total verified tokens in the step (overrides --rows as tokens / batch)")
    dg.add_argument("--unprofiled-ms", type=float,
                    help="unprofiled step reference (ms); flags profiler amplification when de-skewed step > 1.5x")
    dg.add_argument("--include-memops", action="store_true",
                    help="include gpu_memcpy / gpu_memset trace events alongside GPU kernels")
    dg.add_argument("--phase", choices=("decode", "prefill"), default="decode",
                    help="trace phase to extract: pure decode steps (default) or prefill bursts")
    dg.add_argument("--new", type=int, help="with --phase prefill and --model: prompt tokens each burst prefills, to "
                                            "compare its classes with the estimate")
    dg.add_argument("--cached", type=int, default=0, help="with --new: prefix tokens already in the KV cache")
    dg.add_argument("--chunk", type=int, default=8192, help="with --new: tokens per prefill step (max-num-batched-tokens)")
    dg.add_argument("--prefill-q-split", action=argparse.BooleanOptionalAction, default=None, help="with --new: as in prefill")
    dg.add_argument("--replay", action="store_true", help="with --new: as in prefill")
    dg.add_argument("--indexer-tables", action="store_true", help="with --new: as in prefill")
    dg.add_argument("--expert-touch", type=float, help="measured distinct experts per layer (overrides uniform routing)")
    dg.add_argument("--rank-touch", type=float, help="busiest rank's distinct experts per layer (measured routing)")
    dg.add_argument("--pmc", type=Path, help="optional rocprofv3 PMC summary (JSON, JSONL, or CSV)")
    dg.add_argument("--rules", type=Path, help="kernel-class rule file (TOML), tried before the built-in classes")
    dg.add_argument("--top", type=int, default=15, help="number of top bottleneck kernels to display (default 15)")
    dg.add_argument("--max-steps", type=int, help="cap number of pure-decode steps analyzed per rank")
    dg.add_argument("--json", type=Path, metavar="PATH", help="write full diagnostic report as JSON")

    df = sub.add_parser("diff", help="de-skewed A/B waterfall comparing baseline vs candidate multi-rank Kineto traces")
    df.add_argument("base", type=Path, help="baseline trace file or directory")
    df.add_argument("cand", type=Path, help="candidate trace file or directory")
    df.add_argument("--model", help="model TOML path or bundled name (for hardware roofline gap-closed calculation)")
    df.add_argument("--scenario", help="baseline model scenario name")
    df.add_argument("--cand-scenario", help="candidate model scenario name (defaults to --scenario)")
    df.add_argument("--device", default=dev_default, help="device JSON path or name (default $SERVEDFLOOR_DEVICE)")
    df.add_argument("--tp", type=int, default=8)
    df.add_argument("--ep", type=int, default=1)
    df.add_argument("--batch", type=int, default=1)
    df.add_argument("--ctx", type=int, default=8192)
    df.add_argument("--rows", type=float, default=6)
    df.add_argument("--tokens", type=float, help="total verified tokens in the step (overrides --rows as tokens / batch)")
    df.add_argument("--base-unprofiled-ms", type=float, help="unprofiled step reference (ms) for base trace")
    df.add_argument("--cand-unprofiled-ms", type=float, help="unprofiled step reference (ms) for cand trace")
    df.add_argument("--include-memops", action="store_true",
                    help="include gpu_memcpy / gpu_memset trace events alongside GPU kernels")
    df.add_argument("--phase", choices=("decode", "prefill"), default="decode",
                    help="trace phase to compare: pure decode steps (default) or prefill bursts")
    df.add_argument("--expert-touch", type=float)
    df.add_argument("--rank-touch", type=float)
    df.add_argument("--rules", type=Path, help="kernel-class rule file (TOML), tried before the built-in classes")
    df.add_argument("--top", type=int, default=15)
    df.add_argument("--max-steps", type=int)
    df.add_argument("--json", type=Path, metavar="PATH", help="write full diff report as JSON")

    ar = sub.add_parser("arrival", help="multi-rank collective arrival skew vs wire overlap in Kineto traces (prefill or decode)")
    ar.add_argument("traces", nargs="+", type=Path, help="trace directory or rank*.pt.trace.json[.gz] files")
    ar.add_argument("--ar-pattern", help="regex matching collective kernels to align (default: built-in comm regex)")
    ar.add_argument("--mode", choices=("auto", "graph", "eager"), default="auto",
                    help="alignment mode: graph launches, eager collective order, or auto (default)")
    ar.add_argument("--max-end-spread-us", type=float, default=1000.0,
                    help="max cross-rank completion spread (us) for a coherent collective barrier (default 1000)")
    ar.add_argument("--unprofiled-ms", type=float,
                    help="optional unprofiled per-step duration (ms) to check profiler amplification")
    ar.add_argument("--strict", action="store_true",
                    help="fail on metadata mismatch or misaligned collective sites instead of warning")
    ar.add_argument("--top", type=int, default=10, help="top collective sites by arrival skew to display (default 10)")
    ar.add_argument("--json", type=Path, metavar="PATH", help="write full arrival report as JSON")

    w = sub.add_parser("window", help="sample an engine's /metrics; judge a profiled window by steps/s against its unprofiled neighbours")
    wsub = w.add_subparsers(dest="window_cmd", required=True)
    ws = wsub.add_parser("sample", help="append one /metrics sample per period to a JSONL file")
    ws.add_argument("--url", required=True, help="the engine's Prometheus endpoint, e.g. http://127.0.0.1:8000/metrics")
    ws.add_argument("--seconds", type=float, required=True)
    ws.add_argument("--out", required=True, type=Path)
    ws.add_argument("--period", type=float, default=1.0)
    from .window import VLLM_METRICS
    for key, name in VLLM_METRICS.items():
        ws.add_argument(f"--{key.replace('_', '-')}-metric", dest=f"{key}_metric", metavar="NAME", help=f"default {name}")
    wj = wsub.add_parser("judge", help="verdict on a profiled window; exit 1 when its wall and step time are not usable")
    wj.add_argument("samples", type=Path, help="JSONL from `window sample`")
    wj.add_argument("--t0", type=float, required=True, help="window start, epoch seconds")
    wj.add_argument("--t1", type=float, required=True, help="window end, epoch seconds")
    wj.add_argument("--guard-t0", type=float, help="when the start-profile request was sent")
    wj.add_argument("--guard-t1", type=float, help="when the stop-profile request returned")
    wj.add_argument("--window-s", type=float, default=20.0, help="length of each neighbour window (default 20)")
    wj.add_argument("--max-slowdown", type=float, default=0.05, help="allowed steps/s shortfall (default 0.05)")
    wj.add_argument("--min-running", type=float, default=1.0, help="fewest running requests in every window (default 1)")
    wj.add_argument("--allow-mixed", action="store_true",
                    help="permit prompt_tokens increases inside judged windows (default: flag PREFILL_CONTAMINATION)")
    wj.add_argument("--max-waiting", type=float, default=0.0,
                    help="maximum allowed waiting requests in any window (default 0)")
    wj.add_argument("--json", type=Path, metavar="PATH", help="write the verdict as JSON (read by `export case --window`)")

    rp = sub.add_parser("rocprof", help="rocprofv3 kernel-trace JSON (one file per process) -> kernel time and calls by class")
    rp.add_argument("trace_dir", type=Path, help="directory of rocprofv3 --kernel-trace --output-format json files")
    rp.add_argument("--expect-ranks", type=int, default=0, help="processes that must have kernel records (exit 1 otherwise)")
    rp.add_argument("--rules", type=Path, help="kernel-class rule file (TOML), tried before the built-in classes")
    rp.add_argument("--json", type=Path, metavar="PATH", help="write the full summary as JSON (read by `export`)")

    ex = sub.add_parser("export", help="`device --extra` records or a `check` validation case from a `rocprof` summary")
    xsub = ex.add_subparsers(dest="export_cmd", required=True)
    xe = xsub.add_parser("extra", help="extra records (kernel_min, collective) as JSON lines")
    xe.add_argument("summary", type=Path)
    xe.add_argument("--what", required=True, help="where the numbers come from (node, engine, workload)")
    xe.add_argument("--min-calls", type=int, default=20, help="ignore a class with fewer calls on a rank (default 20)")
    xe.add_argument("--ranks", type=int, help="ranks of the collective (default: processes in the summary)")
    xe.add_argument("--collective-bytes", type=int, help="all-reduce message size; without it no collective record")
    xe.add_argument("--impl", default="engine", help="name of the collective implementation")
    xe.add_argument("--out", type=Path)
    xc = xsub.add_parser("case", help="validation case JSON for `servedfloor check`")
    xc.add_argument("summary", type=Path)
    xc.add_argument("--window", type=Path, help="verdict JSON from `window judge --json`")
    xc.add_argument("--steps", type=float, help="engine steps inside the profiled window (default: from --window)")
    xc.add_argument("--step-ms", type=float, help="unprofiled step time (default: from the --window neighbours)")
    xc.add_argument("--model", required=True, help="model TOML path or bundled name")
    xc.add_argument("--scenario", help="model scenario name")
    xc.add_argument("--device", help="device JSON path or name to record in the case")
    xc.add_argument("--label", default="")
    xc.add_argument("--engine", help="serving engine, e.g. vLLM (recorded as the case's stack)")
    xc.add_argument("--engine-version", help="engine version, e.g. 0.34 (`check` notes a model calibrated on another)")
    xc.add_argument("--build", help="engine build description")
    xc.add_argument("--tp", type=int, required=True)
    xc.add_argument("--ep", type=int, default=1)
    xc.add_argument("--batch", type=int, required=True)
    xc.add_argument("--rows", type=int, default=1, help="token rows verified per request (1 + drafts)")
    xc.add_argument("--ctx", type=int, required=True)
    xc.add_argument("--out", type=Path)

    a = ap.parse_args(argv)
    try:
        return _run(a)
    except ServedfloorError as e:
        raise SystemExit(f"servedfloor: {e}") from None


def _run(a: argparse.Namespace) -> int:
    if a.cmd == "device":
        prof = build_device(a.records, a.rccl, a.board_hbm_gbps, a.name, extra=a.extra)
        try:
            text = json.dumps(prof, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        except ValueError as e:
            raise ServedfloorError(f"cannot serialize device profile: {e}") from None
        (_write_text(a.out, text, "device profile") if a.out else sys.stdout.write(text))
    elif a.cmd == "inventory":
        secs = parse_sections(a.section)
        inv = (inventory_from_hf(a.hf, a.revision, a.hf_base, secs) if a.hf else
               inventory_from_dir(a.weights_dir, secs) if a.weights_dir else inventory_from_raw(a.raw, secs))
        if inv.get("index_total_size") not in (None, inv["weight_bytes"]):
            print(f"warning: tensor bytes {inv['weight_bytes']} != index total_size {inv['index_total_size']}",
                  file=sys.stderr)
        _write_text(a.out, json.dumps(inv, indent=1) + "\n", "inventory")
        print(f"{inv['tensor_count']} tensors in {len(inv['groups'])} groups, {inv['weight_bytes']} bytes -> {a.out}")
    elif a.cmd == "decode":
        model, dev = Model(a.model, a.scenario), load_device(a.device)
        res = [decode_step(model, dev, tp=a.tp, ep=a.ep, batch=b, ctx=x, rows=a.rows, yield_=a.yield_,
                           touch=a.expert_touch, rank_touch=a.rank_touch,
                           draft_touch=a.draft_expert_touch, draft_rank_touch=a.draft_rank_touch,
                           kv_per=a.kv_per, board=a.board, stream=a.stream,
                           ar_us=a.ar_us) for x in a.ctx for b in a.batch]
        _print_decode(model, res)
        if not a.roofline_only:
            for r in res:
                r["kernel_est"] = kernel_estimate(model, dev, r, tp=r["tp"], ep=r["ep"], batch=r["batch"], rows=r["rows"],
                                          ar_us=a.ar_us, board=a.board, stream=a.stream)
            print("kernel-level estimate = sum over kernels of max(bytes/read, FLOPs/peak, measured kernel time); "
                  "an estimate, not a bound (micro-benchmark GEMM times can exceed in-graph ones):")
            _print_kernel_estimate(res)
        srcs = sorted({r["kernel_est"]["allreduce_source"] if "kernel_est" in r else r["allreduce"]["source"] for r in res})
        print(f"device {dev['name']}: read {res[0]['bandwidth_gbps']:.0f} GB/s {_read_label(dev, a.board, a.stream)}; peaks "
              + ", ".join(f"{k} {v['tflops']} TF" for k, v in dev["gemm_peak_tflops"].items())
              + "; all-reduce: " + "/".join(_AR_SOURCES.get(x, x) for x in srcs))
        if a.json:
            _write_text(a.json, json.dumps({"model": str(a.model), "device": dev["name"], "results": res}, indent=2) + "\n", "JSON output")
    elif a.cmd == "prefill":
        model, dev = Model(a.model, a.scenario), load_device(a.device)
        runs = [prefill_run(model, dev, tp=a.tp, ep=a.ep, new=new, chunk=a.chunk, cached=cached,
                            decode_batch=a.decode_batch, decode_rows=a.decode_rows, decode_ctx=a.decode_ctx,
                            kv_per=a.kv_per, ar_us=a.ar_us, q_split=a.prefill_q_split, replay=a.replay,
                            indexer_tables=a.indexer_tables)
                for cached in a.cached for new in a.new]
        print(f"{model.spec['name']}{_scenario_tag(model)}  TP{a.tp}/EP{a.ep}  chunk {a.chunk}"
              + (f"  + {a.decode_batch} decode requests x {a.decode_rows} rows per step" if a.decode_batch else "")
              + ("  queries split across ranks" if a.prefill_q_split else "")
              + (f"  replay from layer {model.spec['prefill_replay']['start_layer']}: last "
                 f"{model.spec['prefill_replay']['rows']} rows" if a.replay else ""))
        print(f"{'cached':>8} {'new':>8} {'chunks':>6} | {'roofline s':>10} {'kernel est s':>12} {'in tok/s':>9} | "
              f"{'1st chunk ms':>12} {'last chunk ms':>13} {'last bind':>9} {'gemm/measured':>13}")
        for r in runs:
            first, last = r["steps"][0], r["steps"][-1]
            print(f"{r['cached']:>8} {r['new']:>8} {r['chunks']:>6} | {r['roofline_ms'] / 1e3:>10.2f} {r['ttft_kernel_est_s']:>12.2f} "
                  f"{r['input_tok_per_s_kernel_est']:>9.0f} | {first['kernel_est_ms']:>12.1f} {last['kernel_est_ms']:>13.1f} "
                  f"{last['binding']:>9} {last['gemm_measured_share']:>13.2f}")
        last = runs[-1]["steps"][-1]
        print("last chunk by class (ms): " + ", ".join(f"{k} {v['ms']:.1f}" for k, v in last["classes"].items()))
        srcs = last["moe_ms_by_source"]
        if srcs:
            print("last chunk moe, target and draft, priced from (ms): " + ", ".join(
                f"{'measured table' if k == 'measured' else 'formula (no table covers this step)'} {v:.1f}"
                for k, v in sorted(srcs.items(), reverse=True)))
        idx = runs[-1].get("indexer_ms_by_source")
        if a.indexer_tables and not idx:
            print("note: --indexer-tables priced nothing: no index group names a prefill_family this device has a "
                  "table for, at a matching budget, heads and head size, or no step falls inside the table")
        if idx:
            names = {"measured": "measured", "analytical": "formula (top-k or decode rows no table covers)",
                     "off-table": "formula (whole group: the step is outside the tables)"}
            print("last run's index groups priced (ms): " + ", ".join(
                f"{names.get(k, k)} {v:.1f}" for k, v in sorted(idx.items(), key=lambda kv: kv[0] != "measured")))
        gat = runs[-1].get("gather_ms_by_source")
        if gat:
            print("last run's prefix gathers (ms): " + ", ".join(
                f"{'measured' if k == 'measured' else 'scaled past the largest point'} {v:.1f}"
                for k, v in sorted(gat.items())))
        if a.replay:
            print("replay: " + ", ".join(f"{r['replay_trimmed_chunks']}/{r['chunks']}" for r in runs)
                  + " chunks trimmed")
        ar_srcs = sorted({s for r in runs for s in r.get("allreduce_sources", ())})
        if "extrapolated" in ar_srcs:
            print("all-reduce: " + "/".join(_AR_SOURCES.get(s, s) for s in ar_srcs))
        print("kernel est = sum over kernels of max(bytes/read, FLOPs/peak, measured kernel time); attention FLOPs are "
              "causal over cached + chunk/2 keys; an estimate, not a bound")
        if a.json:
            _write_text(a.json, json.dumps({"model": a.model, "device": dev["name"], "runs": runs}, indent=2) + "\n", "JSON output")
    elif a.cmd == "throughput":
        from . import throughput as tp_mod
        return tp_mod.run_cli(a)
    elif a.cmd == "ceiling":
        from . import ceiling as ceiling_mod
        return ceiling_mod.run_cli(a)
    elif a.cmd == "steps":
        from . import steplog
        _need_file(a.log, "iteration log")
        return steplog.run_cli(a)
    elif a.cmd == "selfcheck":
        dev = load_device(a.device)
        res = gemm_selfcheck(dev)
        print(f"{dev['name']}: leave-one-out GEMM prediction error (predicted / measured - 1), by family and source")
        print(f"{'family':<26} {'left out':<8} {'source':<14} {'n':>4} {'median |err|':>12} {'p90 |err|':>10} "
              f"{'M<=128 med':>10}")
        for fam, rows in res.items():
            for mode in ("point", "shape"):
                for src in sorted({x["source"] for x in rows if x["mode"] == mode}):
                    sel = [x for x in rows if x["mode"] == mode and x["source"] == src]
                    errs = sorted(abs(x["err"]) for x in sel)
                    small = sorted(abs(x["err"]) for x in sel if x["m"] <= 128)
                    p90 = errs[min(len(errs) - 1, int(0.9 * len(errs)))]
                    sm = f"{statistics.median(small):.1%}" if small else "-"
                    print(f"{fam:<26} {mode:<8} {src:<14} {len(errs):>4} {statistics.median(errs):>12.1%} {p90:>10.1%} "
                          f"{sm:>10}")
        kres = kernel_selfcheck(dev)
        for fam, rws in kres.items():
            for mode in ("point", "shape"):
                for src in sorted({x["source"] for x in rws if x["mode"] == mode}):
                    errs = sorted(abs(x["err"]) for x in rws if x["mode"] == mode and x["source"] == src)
                    p90 = errs[min(len(errs) - 1, int(0.9 * len(errs)))]
                    print(f"{fam:<26} {mode:<8} {src:<14} {len(errs):>4} {statistics.median(errs):>12.1%} {p90:>10.1%} "
                          f"{'-':>10}")
        res.update(kres)
        cliffs = [c for fam, table in dev.get("moe_table", {}).items() for c in moe_regime_cliffs(table, dev, fam)]
        if cliffs:
            print(f"\nregime cliffs detected in moe_table ({len(cliffs)} transitions — check FMoE CSV / quant_type):")
            for c in cliffs:
                print(f"  {c['family']} E={c['experts']} k={c['top_k']} n={c['n']}x{c['k']}: "
                      f"T={c['t0']}->{c['t1']} ({c['us0']:.1f}->{c['us1']:.1f} us, util {c['u0']:.3f}->{c['u1']:.3f}, "
                      f"{c['kind']}, {c['util_ratio']:.2f}x)")
            res["regime_cliffs"] = cliffs
        if a.json:
            _write_text(a.json, json.dumps(res, indent=1) + "\n", "JSON output")
    elif a.cmd == "check":
        if getattr(a, "trace_census", False):
            from . import export as export_mod
            parsed = [(_need_file(p, "validation case"), _read_json(p, "validation case", expect_dict=True)) for p in a.cases]
            census = export_mod.derive_census(parsed)
            export_mod.print_census(census)
            if a.json:
                _write_text(a.json, json.dumps(census, indent=2) + "\n", "JSON output")
            return 0
        allres, step_rows, loaded = [], [], {}
        for path in a.cases:
            _need_file(path, "validation case")
            case = _read_json(path, "validation case", expect_dict=True)
            cdev = case.get("device")
            if cdev is not None and not isinstance(cdev, str):
                raise ServedfloorError(f"{path.name}: 'device' must be a string, not {type(cdev).__name__}")
            if a.device and cdev and Path(a.device).stem != Path(cdev).stem:
                print(f"warning: {path.name} names device {cdev!r} but --device {a.device!r} is used", file=sys.stderr)
            name = a.device or cdev
            if not name:
                raise ServedfloorError(f"{path.name} names no device; pass --device or set $SERVEDFLOOR_DEVICE")
            if name not in loaded:
                loaded[name] = load_device(name)
            dev = loaded[name]
            if case.get("kind") == "throughput":
                # a throughput case is scored against the decode/prefill cases it names, found next to it (as validate does);
                # only those files are read, so unrelated JSON in the folder cannot break it
                from . import throughput as tp_mod
                sib = {}
                cal_from_raw = case.get("calibrate_from")
                cal_from = [] if cal_from_raw is None else cal_from_raw
                if not isinstance(cal_from, list) or not all(isinstance(n, str) for n in cal_from):
                    raise ServedfloorError(f"{path.name}: 'calibrate_from' must be a list of strings")
                for n in cal_from:
                    if not n or "/" in n or "\\" in n or Path(n).name != n or n in (".", ".."):
                        raise ServedfloorError(f"{path.name}: invalid calibration case name {n!r}")
                    sp = path.parent / f"{n}.json"
                    if sp.is_file():
                        try:
                            sib[n] = _read_json(sp, sp.name, expect_dict=True)
                        except ServedfloorError as e:
                            raise ServedfloorError(f"{path.name}: calibration case {sp.name} is not readable JSON: {e}") from None
                tres = tp_mod.validate_throughput(path, case, dev, sib)
                tp_mod.print_throughput_validation([tres])
                allres.append(tres)
                continue
            r = check_case(case, dev)
            allres.append(r)
            if r.get("kind") != "prefill":
                lay = case["layout"]
                cm = Model(case["model"], case.get("scenario"))
                step_rows.append({"device": dev["name"],
                                  "model": cm.spec["name"] + (f" ({cm.scenario})" if cm.scenario else ""),
                                  "phase": "decode", "layout": f"TP{lay['tp']}/EP{lay['ep']}",
                                  "batch": lay["batch"], "rows": lay["rows"], "ctx": lay["ctx"],
                                  "measured_ms": r["measured_step_ms"], "kernel_est_ms": r["kernel_est_ms"]})
            print(f"\n{r['label']}")
            mk = "n/a" if r["measured_kernel_ms"] is None else f"{r['measured_kernel_ms']:.2f} ms"
            rpc = r.get("roofline_plus_comm_ms")
            comm_note = (f" (+AR {rpc:.2f} ms, gap {_f2(r.get('roofline_plus_comm_gap'))})"
                         if rpc and rpc > r["roofline_ms"] else "")
            print(f"  roofline {r['roofline_ms']:.2f} ms | kernel est {r['kernel_est_ms']:.2f} ms | measured kernels "
                  f"{mk} | measured {'TTFT' if r.get('kind') == 'prefill' else 'step'} {_f2(r['measured_step_ms'])} ms | measured/model "
                  f"{_f2(r['measured_to_model'])} | roofline gap {_f2(r['roofline_gap'])}{comm_note}")
            if "roofline_by_bandwidth" in r and "stream" in r["roofline_by_bandwidth"]:
                parts = []
                for lbl, info in r["roofline_by_bandwidth"].items():
                    gap_s = f", gap {info['roofline_gap']:.2f}" if info["roofline_gap"] is not None else ""
                    parts.append(f"{lbl} {info['gbps']:.0f} GB/s -> {info['roofline_ms']:.2f} ms{gap_s}")
                print("  roofline by read rate: " + " | ".join(parts))
            print(f"  {'class':<10} {'calls model':>11} {'calls meas':>10} {'est ms':>9} {'meas ms':>8} {'meas/model':>10}")
            for x in r["classes"]:
                if not (x["model_calls"] or x["measured_calls"] or x["kernel_est_ms"] or x["measured_ms"]):
                    continue
                print(f"  {x['class']:<10} {x['model_calls']:>11.0f} {x['measured_calls']:>10.0f} {x['kernel_est_ms']:>9.2f} "
                      f"{x['measured_ms']:>8.2f} {_f2(x['measured_to_model']):>10}  {x['flag']}")
            _print_flag_legend(x["flag"] for x in r["classes"])
            ke = r["kernel_est"]
            scope = " (all passes)" if (ke.get("classes") or {}).get("draft", {}).get("ms") else ""
            for key, label in (("gemm_ms_by_source", "gemm"), ("moe_ms_by_source", "moe"), ("attn_ms_by_source", "attention")):
                by_src = ke.get(key) or {}
                if any(s not in ("measured", "folded") for s in by_src):
                    parts = ", ".join(f"{s} {v:.2f} ms" for s, v in by_src.items())
                    print(f"  {label} source{scope}: {parts}")
            if r["gemm_shares"]:
                cf_s = f" | cancellation {r['cancellation_factor']:.2f}x" if r["cancellation_factor"] is not None else ""
                extras = "".join(f", {k} {v:.0%}" for k, v in r["gemm_shares"].items()
                                 if k not in ("measured", "nearest-shape", "analytical") and v > 0)
                print(f"  gemm shares: measured {r['gemm_measured_share']:.0%}, nearest-shape {r['nearest_share']:.0%}, "
                      f"analytical {r['analytical_share']:.0%}{extras}{cf_s}")
            ar_srcs = ke.get("allreduce_sources") or ([ke["allreduce_source"]] if ke.get("allreduce_source") else [])
            if any(s not in ("measured", "none") for s in ar_srcs):
                print("  all-reduce source: " + ", ".join(_AR_SOURCES.get(s, s) for s in ar_srcs))
            for wmsg in r.get("warnings", []):
                print(f"  warning: {wmsg}")
            for n in r.get("notes", []):
                print(f"  note: {n}")
        for rf in check_step_growth(step_rows):
            print(f"\nwarning: {rf['message']}")
        if a.json:
            _write_text(a.json, json.dumps(allres, indent=2) + "\n", "JSON output")
    elif a.cmd == "validate":
        dev, cdir = load_device(a.device), a.cases or _validation_dir()
        if not cdir.is_dir():
            if a.cases is not None or os.environ.get("SERVEDFLOOR_CASES"):
                raise ServedfloorError(f"no validation-case directory '{cdir}'")
            raise ServedfloorError(f"no validation-case directory '{cdir}' (nor ./examples/validation); run from a "
                                   "clone root, set SERVEDFLOOR_CASES, or pass --cases DIR (the cases ship in a clone "
                                   "or sdist, not in the wheel)")
        cases = sorted(cdir.glob("*.json"))
        if not cases:
            raise ServedfloorError(f"no *.json validation cases in {str(cdir)!r}")
        res = validate_cases(cases, dev)
        if a.loso:
            from . import throughput as tp_mod
            res["loso"] = tp_mod.loso_throughput(cases, dev)
        _print_validate(res)
        if a.json:
            _write_text(a.json, json.dumps(res, indent=2) + "\n", "JSON output")
    elif a.cmd == "kernel":
        dev = load_device(a.device)
        _need_file(a.inp, "kernel records")
        rows_in = _read_jsonl(a.inp, "kernel records file")
        schema_hint = 'expected JSONL fields: {"kernel": str, "us": float, "bytes": float, "flops": float, "dtype": "bf16"|"fp8"|"a16w4"|"a8w4"}'
        for idx, r in enumerate(rows_in, 1):
            if not isinstance(r.get("kernel"), str) or not r["kernel"].strip():
                alias = " (found 'name' instead of 'kernel')" if "name" in r else ""
                raise ServedfloorError(f"{a.inp}: line {idx}: missing required string field 'kernel'{alias}; {schema_hint}")
            if "us" not in r or not _is_finite(r["us"]):
                raise ServedfloorError(
                    f"{a.inp}: line {idx}: missing or non-numeric required field 'us' (got {r.get('us')!r}); {schema_hint}"
                )
            if "format" in r and "dtype" not in r:
                raise ServedfloorError(
                    f"{a.inp}: line {idx}: found 'format' instead of 'dtype'; {schema_hint}"
                )
        for r in rows_in:
            try:
                t = kernel_tag(dev, r["us"], r.get("bytes", 0), r.get("flops", 0), r.get("dtype"))
            except KeyError as e:
                print(json.dumps({"kernel": r.get("kernel"), "error": f"missing field {e}"}))
                continue
            except ServedfloorError as e:
                print(json.dumps({"kernel": r.get("kernel"), "error": str(e)}))
                continue
            # Two decimals for these six; the other fields (sub-0.01 rates, reference figures) keep their precision.
            for key in ("gbps", "tflops", "mem_pct", "compute_pct", "roofline_us", "roofline_gap"):
                if t[key] is not None:
                    t[key] = round(t[key], 2)
            print(json.dumps({"kernel": r.get("kernel")} | t))
    elif a.cmd == "diagnose":
        from . import diagnose as diag_mod
        dev = load_device(a.device) if a.device else None
        if a.model and dev is None:
            print("note: no --device given; pricing against the bundled mi308x profile", file=sys.stderr)
            dev = load_device("mi308x")
        model = Model(a.model, a.scenario) if a.model else None
        if model and a.phase == "prefill" and a.new is None:
            print("note: --model prices a prefill burst only with --new (the prompt tokens it prefills); "
                  "showing measured times alone", file=sys.stderr)
        report = diag_mod.diagnose_traces(
            a.traces, model=model, device=dev, tp=a.tp, ep=a.ep, batch=a.batch, ctx=a.ctx, rows=a.rows,
            tokens=a.tokens, expert_touch=a.expert_touch, rank_touch=a.rank_touch,
            pmc_path=a.pmc, rules_path=a.rules, top_n=a.top, max_steps=a.max_steps,
            unprofiled_ms=a.unprofiled_ms, include_memops=a.include_memops, phase=a.phase,
            prefill=None if a.new is None else {"new": a.new, "cached": a.cached, "chunk": a.chunk, "q_split": a.prefill_q_split,
                                                "replay": a.replay, "indexer_tables": a.indexer_tables},
        )
        diag_mod.print_report(report, top_n=a.top)
        if a.json:
            _write_text(a.json, json.dumps(report, indent=2) + "\n", "JSON output")
    elif a.cmd == "diff":
        from . import diagnose as diag_mod
        dev = load_device(a.device) if a.device else None
        if a.model and dev is None:
            print("note: no --device given; pricing against the bundled mi308x profile", file=sys.stderr)
            dev = load_device("mi308x")
        base_model = Model(a.model, a.scenario) if a.model else None
        cand_model = Model(a.model, a.cand_scenario or a.scenario) if a.model else None
        diff = diag_mod.diff_traces(
            [a.base], [a.cand], model=base_model, cand_model=cand_model, device=dev,
            tp=a.tp, ep=a.ep, batch=a.batch, ctx=a.ctx, rows=a.rows, tokens=a.tokens,
            expert_touch=a.expert_touch, rank_touch=a.rank_touch,
            rules_path=a.rules, top_n=a.top, max_steps=a.max_steps,
            base_unprofiled_ms=a.base_unprofiled_ms, cand_unprofiled_ms=a.cand_unprofiled_ms,
            include_memops=a.include_memops, phase=a.phase,
        )
        diag_mod.print_diff_report(diff, top_n=a.top)
        if a.json:
            _write_text(a.json, json.dumps(diff, indent=2) + "\n", "JSON output")
    elif a.cmd == "arrival":
        from . import arrival as arrival_mod
        return arrival_mod.run(a)
    elif a.cmd == "window":
        from . import window as window_mod
        return window_mod.run(a)
    elif a.cmd == "rocprof":
        from . import rocprof as rocprof_mod
        return rocprof_mod.run(a)
    elif a.cmd == "export":
        from . import export as export_mod
        return export_mod.run(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
