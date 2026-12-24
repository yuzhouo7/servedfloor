"""Write the published copies of the profiler traces: python3 sanitize_traces.py TRACEDIR OUTDIR

Kept: every GPU kernel, copy and graph-launch event with its name, times, thread, correlation id, device and stream; the clock
base and the rank. Removed: everything else (other runtime calls, flow and metadata events, host name, trace id, build strings,
driver versions, temporary paths). servedfloor diagnose and arrival read nothing they need from what is removed.
"""
import gzip
import hashlib
import json
import sys
from pathlib import Path

WINDOWS = ("decode-b1", "decode-b16", "prefill-8192", "prefill-16384")  # the order they were profiled in


def clean(doc: dict) -> dict:
    events = []
    for e in doc["traceEvents"]:
        launch = e.get("cat") == "cuda_runtime" and "GraphLaunch" in str(e.get("name"))
        if e.get("ph") == "X" and (launch or e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")):
            args = {k: e["args"][k] for k in ("device", "stream", "correlation") if k in e.get("args", {})}
            events.append({k: e[k] for k in ("ph", "cat", "name", "pid", "tid", "ts", "dur")} | {"args": args})
    dist = {k: v for k, v in doc["distributedInfo"].items() if k in ("rank", "world_size")}
    return {"baseTimeNanoseconds": doc["baseTimeNanoseconds"], "distributedInfo": dist, "traceEvents": events}


def main(src: str, dst: str) -> None:
    for rank in range(4):
        files = sorted(Path(src).glob(f"rank{rank}.*.pt.trace.json.gz"))
        if len(files) != len(WINDOWS):
            raise SystemExit(f"rank {rank}: {len(files)} traces, expected {len(WINDOWS)}")
        for name, f in zip(WINDOWS, files):
            raw = f.read_bytes()
            out = Path(dst) / name / f"rank{rank}.pt.trace.json.gz"
            out.parent.mkdir(parents=True, exist_ok=True)
            body = json.dumps(clean(json.loads(gzip.decompress(raw))), separators=(",", ":")).encode()
            out.write_bytes(gzip.compress(body, 9, mtime=0))
            print(f"{hashlib.sha256(raw).hexdigest()}  {name}/{out.name}")


if __name__ == "__main__":
    main(*sys.argv[1:])
