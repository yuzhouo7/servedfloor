#!/usr/bin/env python3
"""qwen3-32b-mi308x pre-registration: the measurement, frozen with the protocol (../protocol.md). Scoring is offline.

Runs inside the image on an 8-GPU MI308X node, from a copy of the servedfloor tree at the freeze commit (the
`window` CLI module may be left out: nothing here imports it). Environment:
  SF_EVIDENCE_DIR  where everything is written (default /evidence)
  SF_DEADLINE      ISO-8601 time by which the run must end (default: one hour per phase plan, see PHASE_MIN)
  SF_MODEL_DIR     Qwen3-32B at the pinned revision (default /app/models/Qwen3-32B)

Phases (each starts only if its estimate fits before SF_DEADLINE; a skipped phase is recorded, never faked):
  gate_before  model config/index sha256 against the pinned revision; every GPU's VRAM idle; sha256 of the tree used
  collect      servedfloor-collect on GPUs 0-3 (the frozen command), then make_predictions.py --device: the collect
               tier, hashed and timed in the receipt before the engine starts
  timed        unprofiled engine, TP4 on GPUs 0-3: decode cells, then cold prefill cells
  profiled     separate engine with the torch profiler (diagnostic, no claim): decode B1/B16 at 2,450, prefill 8K/16K
  gate_after   every GPU's VRAM idle again once the engine is gone
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # the servedfloor tree: examples/prereg/qwen3-32b-mi308x/measure/run.py
EV = Path(os.environ.get("SF_EVIDENCE_DIR") or "/evidence")
MODEL_DIR = os.environ.get("SF_MODEL_DIR") or "/app/models/Qwen3-32B"
PORT = 8100
BASE = f"http://127.0.0.1:{PORT}"
GPUS = "0,1,2,3"
# Qwen/Qwen3-32B at revision 9216db5781bf21249d130ec9da846c4624c16137
PINNED = {
    "config.json": "97e295b63283935788fac5e4f8860862a56d4089538cafc93f0431f2ebe483bb",
    "model.safetensors.index.json": "bed42c6c55274bc08a1f616bceb3bcb84b3f02cb6584c573bd18c6519291ecd0",
}
ENGINE_ARGS = [
    MODEL_DIR, "--served-model-name", "q", "--dtype", "bfloat16", "--tensor-parallel-size", "4",
    "--max-model-len", "20480", "--max-num-batched-tokens", "8192", "--enable-prefix-caching", "--seed", "17",
    "--compilation-config", json.dumps({"cudagraph_mode": "FULL_AND_PIECEWISE"}),
    "--host", "127.0.0.1", "--port", str(PORT),
]
PROFILER = {
    "profiler": "torch",
    "torch_profiler_dir": str(EV / "traces"),
    "torch_profiler_activities": ["CUDA"],
    "ignore_frontend": True,
    "torch_profiler_with_stack": False,
    "torch_profiler_record_shapes": False,
    "torch_profiler_with_flops": False,
    "torch_profiler_with_memory": False,
    "torch_profiler_use_gzip": True,
    "torch_profiler_dump_cuda_time_total": False,
}
COLLECT = [
    "--out", str(EV / "collect"), "--name", "mi308x-node", "--model", "qwen3-32b", "--tp", "4", "--tp-sizes", "4",
    "--gpus", "4", "--vllm-ar", "--families", "bf16", "wvsplitk_bf16", "--gemm-repeats", "3",
    "--bench-impl", "vllm_rocm", "--graph-replay",
    "--attn-batch", "1", "2", "4", "8", "16", "32", "--attn-ctx", "1024", "2048", "4096", "8192", "16384",
    "--attn-rows", "1", "--attn-prefill-tokens", "512", "2048", "8192", "16384", "--attn-prefill-cached", "0", "8192",
    "--bench-time-cap", "900",
]
# (prompt tokens, batches): context = prompt + 450 at the window midpoint
DECODE = [(2000, (1, 2, 4, 8, 16, 32)), (8000, (1, 2, 4, 8, 16, 32)), (16000, (1, 4, 16))]
WAVES = 3
GEN = 900
PREFILL = (1024, 2048, 4096, 8192, 16384)
# Minutes per phase, for deadline gating.
PHASE_MIN = {"gate_before": 2, "collect": 40, "boot": 20, "decode": 32, "prefill": 3, "retire": 2, "profile": 8,
             "gate_after": 2}
TIMED = ["boot", "decode", "prefill", "retire", "gate_after"]
IDLE_FREE_FRAC = 0.97


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)


def deadline() -> float:
    d = os.environ.get("SF_DEADLINE")
    if d:
        return datetime.fromisoformat(d.replace("Z", "+00:00")).timestamp()
    return time.time() + 60 * (sum(PHASE_MIN.values()) + PHASE_MIN["boot"] + PHASE_MIN["retire"])


def fits(phases: list[str]) -> bool:
    return time.time() + 60 * sum(PHASE_MIN[p] for p in phases) <= deadline()


def gpu_memory() -> list[dict]:
    """Free/total VRAM of every visible GPU, from a short-lived process (its contexts go away with it)."""
    code = ("import json,torch;print(json.dumps([dict(zip(('free','total'),torch.cuda.mem_get_info(i)))"
            " for i in range(torch.cuda.device_count())]))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def idle_gate(tag: str) -> dict:
    mem = gpu_memory()
    rec = {"tag": tag, "t": utc(), "gpus": len(mem), "free_frac": [round(m["free"] / m["total"], 4) for m in mem]}
    rec["ok"] = len(mem) == 8 and all(f >= IDLE_FREE_FRAC for f in rec["free_frac"])
    smi = subprocess.run(["bash", "-c", "amd-smi process --json 2>&1 || rocm-smi --showpids 2>&1"],
                         capture_output=True, text=True, timeout=120)
    (EV / f"smi-{tag}.txt").write_text(smi.stdout, encoding="utf-8")
    return rec


def model_gate() -> dict:
    got = {n: sha256(Path(MODEL_DIR) / n) for n in PINNED}
    return {"sha256": got, "ok": got == PINNED}


def tree_sha256() -> dict[str, str]:
    """Every file of the servedfloor package and of this pre-registration that the run can execute or read."""
    files = [p for d in (ROOT / "servedfloor", HERE.parent) for p in d.rglob("*")
             if p.is_file() and "__pycache__" not in p.parts]
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(files)}


def engine_env() -> dict:
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = GPUS  # the measured GPUs; the run sees all eight so the idle gate can check them
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update({"VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "PYTHONDONTWRITEBYTECODE": "1"})
    return env


def collect() -> dict:
    """The collect tier: measure this node at the model's shapes, then price the cells with that profile."""
    env = engine_env() | {"PYTHONPATH": str(ROOT)}
    out: dict = {}
    t0 = time.time()
    with (EV / "collect.log").open("w", encoding="utf-8") as f:
        p = subprocess.run([sys.executable, "-u", "-B", "-m", "servedfloor.collect", *COLLECT], stdout=f,
                           stderr=subprocess.STDOUT, env=env, timeout=60 * PHASE_MIN["collect"] + 600)
    out |= {"rc": p.returncode, "s": round(time.time() - t0, 1)}
    dev = EV / "collect" / "mi308x-node.json"
    if p.returncode != 0 or not dev.exists():
        return out | {"ok": False, "why": "collector failed or wrote no device profile"}
    out |= {"profile_sha256": sha256(dev), "profile_written": datetime.fromtimestamp(dev.stat().st_mtime, timezone.utc).isoformat()}
    tier = EV / "collect-tier.json"
    with (EV / "collect-tier.log").open("w", encoding="utf-8") as f:
        q = subprocess.run([sys.executable, "-B", str(HERE.parent / "make_predictions.py"), "--device", str(dev),
                            "--out", str(tier)], stdout=f, stderr=subprocess.STDOUT, env=env, timeout=600)
    if q.returncode != 0 or not tier.exists():
        return out | {"ok": False, "why": f"make_predictions --device exited {q.returncode}"}
    return out | {"ok": True, "tier_sha256": sha256(tier),
                  "tier_written": datetime.fromtimestamp(tier.stat().st_mtime, timezone.utc).isoformat()}


def healthy() -> bool:
    try:
        with urllib.request.urlopen(f"{BASE}/health", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def boot(tag: str, profiled: bool) -> tuple[subprocess.Popen, list[str]]:
    argv = ["vllm", "serve", *ENGINE_ARGS]
    if profiled:
        (EV / "traces").mkdir(parents=True, exist_ok=True)
        argv += ["--profiler-config", json.dumps(PROFILER)]
    p = subprocess.Popen(argv, stdout=(EV / f"engine-{tag}.log").open("w", encoding="utf-8"), stderr=subprocess.STDOUT,
                         start_new_session=True, env=engine_env())
    t0 = time.time()
    while not healthy():
        if p.poll() is not None:
            raise RuntimeError(f"{tag}: engine exited rc={p.returncode} before /health")
        if time.time() - t0 > 60 * PHASE_MIN["boot"]:
            raise RuntimeError(f"{tag}: engine not healthy after {PHASE_MIN['boot']} min")
        time.sleep(3)
    return p, argv


def retire(p: subprocess.Popen) -> None:
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    for _ in range(90):  # the next engine / the gate only once VRAM is released
        if all(m["free"] / m["total"] >= IDLE_FREE_FRAC for m in gpu_memory()[:4]):
            return
        time.sleep(2)


def client(name: str, *args: str) -> None:
    with (EV / f"{name}.log").open("w", encoding="utf-8") as f:
        subprocess.run([sys.executable, "-u", "-B", str(HERE / "client.py"), *args], stdout=f, stderr=subprocess.STDOUT,
                       check=True, timeout=3600)


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    rec: dict = {"schema": "sf-prereg-qwen3-32b-mi308x/v1", "complete": False, "verdict": "INCONCLUSIVE",
                 "started": utc(), "phases": [], "skipped": []}
    engine = None
    try:
        rec["model_gate"] = model_gate()
        rec["idle_before"] = idle_gate("before")
        rec["tree_sha256"] = tree_sha256()
        rec["phases"].append({"phase": "gate_before", "t": utc()})
        if not rec["model_gate"]["ok"]:
            raise RuntimeError("model files differ from the pinned revision")
        if not rec["idle_before"]["ok"]:
            raise RuntimeError(f"a GPU is not idle before the run: {rec['idle_before']['free_frac']}")
        rec["env"] = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("VLLM_", "AITER_", "HIP_", "HSA_"))}

        if fits(["collect", *TIMED]):
            rec["collect"] = collect()
            rec["phases"].append({"phase": "collect", "t": utc()})
        else:
            rec["skipped"].append({"phase": "collect", "reason": "does not fit before the deadline"})

        if not fits(TIMED):
            raise RuntimeError("the timed engine does not fit before the deadline")
        rec["phases"].append({"phase": "boot_timed_start", "t": utc()})
        engine, rec["engine_argv_timed"] = boot("timed", False)
        rec["phases"].append({"phase": "boot_timed", "t": utc()})
        for plen, bs in DECODE:
            client(f"decode-{plen + GEN // 2}", "decode", str(plen), str(GEN), str(WAVES), *map(str, bs))
            rec["phases"].append({"phase": f"decode-{plen + GEN // 2}", "t": utc()})
        client("prefill", "prefill", str(WAVES), *map(str, PREFILL))
        rec["phases"].append({"phase": "prefill", "t": utc()})
        retire(engine)
        engine = None
        rec["timed_complete"] = True

        if fits(["boot", "profile", "retire", "gate_after"]):
            engine, rec["engine_argv_profiled"] = boot("profiled", True)
            client("profile-b1", "profile", "2000", str(GEN), "1")
            time.sleep(5)
            client("profile-b16", "profile", "2000", str(GEN), "16")
            time.sleep(5)
            for n in (8192, 16384):
                client(f"profile-prefill-{n}", "profile-prefill", str(n))
                time.sleep(5)
            retire(engine)
            engine = None
            rec["phases"].append({"phase": "profile", "t": utc()})
        else:
            rec["skipped"].append({"phase": "profile", "reason": "does not fit before the deadline (diagnostic only)"})

        rec["idle_after"] = idle_gate("after")
        rec["complete"] = bool(rec.get("timed_complete")) and rec["idle_after"]["ok"]
        rec["verdict"] = "MEASURED" if rec["complete"] else "INCONCLUSIVE"
    except Exception as e:  # recorded, never hidden: the scorer reads the receipt
        rec["error"] = f"{type(e).__name__}: {e}"
    finally:
        if engine is not None:
            retire(engine)
        rec["ended"] = utc()
        write_json(EV / "receipt.json", rec)
    return 0 if rec["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
