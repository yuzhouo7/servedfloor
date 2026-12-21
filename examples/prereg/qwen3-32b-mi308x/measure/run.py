#!/usr/bin/env python3
"""qwen3-32b-mi308x pre-registration: the measurement (../protocol.md). Scoring is offline.

Two cards on the same 8-GPU MI308X node, in this order:
  run.py collect  servedfloor-collect on GPUs 0-3 with the registered command, then make_predictions.py --device:
                  the collect tier. Its outputs are committed into ../collect/ and frozen with the zero-shot tier.
  run.py serve    the serving measurement. It refuses to start unless ../collect/ holds a collect tier whose sha256
                  equals the one in the collect card's receipt, so no serving number exists before both tiers do.

Each runs inside the image from a copy of the servedfloor tree (the `window` CLI module may be left out: nothing
here imports it). Environment:
  SF_EVIDENCE_DIR  where everything is written (default /evidence)
  SF_DEADLINE      ISO-8601 time by which the card must end (default: the sum of its phases' minutes)
  SF_MODEL_DIR     Qwen3-32B at the pinned revision (default /app/models/Qwen3-32B)

The receipt is rewritten after every phase. A phase starts only if its minutes fit before SF_DEADLINE; a skipped
phase is recorded, never faked. In serve, the timed phase and the idle gate after it decide whether the run is
complete; the profiled engine runs after that verdict is written and cannot change it.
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
FROZEN = HERE.parent / "collect"  # the collect card's outputs, committed before the freeze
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
    "--gpus", "4", "--vllm-ar", "--hidden", "5120", "--ar-prefill-tokens", "1024", "2048", "4096", "8192",
    "--families", "bf16", "wvsplitk_bf16", "--gemm-repeats", "3",
    "--bench-impl", "vllm_rocm", "--graph-replay",
    "--attn-batch", "1", "2", "4", "8", "16", "32", "--attn-ctx", "1024", "2048", "4096", "8192", "16384", "32768",
    "--attn-rows", "1", "--attn-prefill-tokens", "512", "2048", "8192", "16384", "--attn-prefill-cached", "0", "8192",
    "--bench-time-cap", "1800",
]
PROFILE_NAME = "mi308x-node.json"
# (prompt tokens, batches): context = prompt + 450 at the window midpoint
DECODE = [(2000, (1, 2, 4, 8, 16, 32)), (8000, (1, 2, 4, 8, 16, 32)), (16000, (1, 4, 16))]
WAVES = 3
GEN = 900
PREFILL = (1024, 2048, 4096, 8192, 16384)
# Minutes per phase, for deadline gating.
PHASE_MIN = {"gate": 2, "collect": 50, "tier": 2, "boot": 20, "decode": 32, "prefill": 3, "retire": 2, "profile": 8}
CARD = {"collect": ["gate", "collect", "tier", "gate"],
        "serve": ["gate", "boot", "decode", "prefill", "retire", "gate", "boot", "profile", "retire"]}
IDLE_FREE_FRAC = 0.97
T0 = time.time()


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)


def deadline(mode: str) -> float:
    d = os.environ.get("SF_DEADLINE")
    if d:
        return datetime.fromisoformat(d.replace("Z", "+00:00")).timestamp()
    return T0 + 60 * sum(PHASE_MIN[p] for p in CARD[mode])


def fits(mode: str, phases: list[str]) -> bool:
    return time.time() + 60 * sum(PHASE_MIN[p] for p in phases) <= deadline(mode)


def gpu_memory() -> list[dict]:
    """Free/total VRAM and the UUID of every visible GPU, from a short-lived process (its contexts go away with it)."""
    code = ("import json,torch;p=torch.cuda.get_device_properties;print(json.dumps([dict(zip(('free','total'),"
            "torch.cuda.mem_get_info(i)),uuid=str(getattr(p(i),'uuid',''))) for i in range(torch.cuda.device_count())]))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def idle_gate(tag: str) -> dict:
    mem = gpu_memory()
    uuids = [m["uuid"] for m in mem[:4]]
    rec = {"tag": tag, "t": utc(), "gpus": len(mem), "free_frac": [round(m["free"] / m["total"], 4) for m in mem],
           # the measured GPUs' identity, to show both cards ran on the same ones without publishing the UUIDs;
           # null when the platform gives no distinct UUIDs (a hash of blanks would match any node)
           "node_fingerprint": hashlib.sha256(",".join(uuids).encode()).hexdigest()[:16]
           if len(uuids) == 4 and all(uuids) and len(set(uuids)) == 4 else None}
    rec["ok"] = len(mem) == 8 and all(f >= IDLE_FREE_FRAC for f in rec["free_frac"])
    try:  # the process list explains a failed gate; it is not the gate
        smi = subprocess.run(["bash", "-c", "amd-smi process --json 2>&1 || rocm-smi --showpids 2>&1"],
                             capture_output=True, text=True, timeout=120).stdout
    except Exception as e:
        smi = f"process list failed: {type(e).__name__}: {e}"
    (EV / f"smi-{tag}.txt").write_text(smi, encoding="utf-8")
    return rec


def model_gate() -> dict:
    got = {n: sha256(Path(MODEL_DIR) / n) for n in PINNED}
    return {"sha256": got, "ok": got == PINNED}


def tree_sha256() -> dict[str, str]:
    """Every file of the servedfloor package and of this pre-registration that the card can execute or read."""
    files = [p for d in (ROOT / "servedfloor", HERE.parent) for p in d.rglob("*")
             if p.is_file() and "__pycache__" not in p.parts]
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(files)}


def public_version(v: str) -> dict:
    """A version without its local build suffix (+g<hash>...), which is replaced by a sha256 prefix: two cards' builds
    can still be told apart without publishing the local identifier."""
    base, plus, _ = str(v).partition("+")
    return {"version": base} | ({"local_sha256": hashlib.sha256(str(v).encode()).hexdigest()[:16]} if plus else {})


# each package under the distribution names it ships as (the ROCm wheels rename some)
PACKAGES = {"vllm": ("vllm",), "torch": ("torch",), "aiter": ("amd-aiter", "aiter"),
            "triton": ("triton", "pytorch-triton-rocm")}


def versions() -> dict:
    """The stack's versions, each looked up on its own: a missing one is null, not the end of the others."""
    code = ("import importlib.metadata as m,json\n"
            "def v(names):\n"
            "    for n in names:\n"
            "        try:\n"
            "            return m.version(n)\n"
            "        except m.PackageNotFoundError:\n"
            "            pass\n"
            f"o={{k:v(n) for k,n in {PACKAGES!r}.items()}}\n"
            "try:\n"
            "    import torch\n"
            "    o['hip']=torch.version.hip\n"
            "except Exception:\n"
            "    o['hip']=None\n"
            "print(json.dumps(o))")
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=True)
        got = json.loads(out.stdout.strip().splitlines()[-1])
    except Exception as e:  # recorded, not fatal: the versions explain a result, they are not a gate
        return {"error": f"{type(e).__name__}: {e}"[:300]}
    return {k: public_version(v) if v else None for k, v in got.items()}


def engine_env() -> dict:
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = GPUS  # the measured GPUs; the card sees all eight so the idle gate can check them
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update({"VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "PYTHONDONTWRITEBYTECODE": "1"})
    return env


def kill_group(p: subprocess.Popen) -> None:
    if p.poll() is not None:
        return
    os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(timeout=120)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def run_group(argv: list[str], log: Path, timeout_s: float, env: dict) -> int:
    """Run argv in its own session; on timeout the whole process group (ranks, workers) is killed, not orphaned."""
    with log.open("w", encoding="utf-8") as f:
        p = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            return p.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            kill_group(p)
            return -9


def skipped(out: Path) -> list[dict]:
    """The collector's bench_skipped records: a hole in an attention grid would be interpolated across, unmeasured."""
    got = []
    for p in sorted(out.glob("*.jsonl")):
        for x in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(x) if x.startswith("{") else {}
            if r.get("type") == "bench_skipped":
                got.append({k: r.get(k) for k in ("section", "what", "reason")})
    return got


def collect_card(rec: dict, save) -> None:
    """The collect tier: measure this node at the model's shapes, then price the cells with that profile."""
    env = engine_env() | {"PYTHONPATH": str(ROOT)}
    if not fits("collect", ["collect", "tier", "gate"]):
        raise RuntimeError("the collector does not fit before the deadline")
    t0 = time.time()
    rc = run_group([sys.executable, "-u", "-B", "-m", "servedfloor.collect", *COLLECT], EV / "collect.log",
                   60 * PHASE_MIN["collect"] + 900, env)
    dev = EV / "collect" / PROFILE_NAME
    rec["collect"] = {"rc": rc, "s": round(time.time() - t0, 1), "skipped": skipped(EV / "collect")}
    rec["phases"].append({"phase": "collect", "t": utc()})
    save()
    if rc != 0 or not dev.exists():
        raise RuntimeError(f"the collector exited {rc} or wrote no device profile")
    holes = [x["what"] for x in rec["collect"]["skipped"] if x["section"] in ("attention", "attn_prefill")]
    if holes:
        raise RuntimeError(f"the attention grid has unmeasured points: {holes[:5]}")
    rec["collect"]["profile_sha256"] = sha256(dev)
    tier = EV / "collect-tier.json"
    rc = run_group([sys.executable, "-B", str(HERE.parent / "make_predictions.py"), "--device", str(dev),
                    "--out", str(tier)], EV / "collect-tier.log", 600, env)
    rec["phases"].append({"phase": "tier", "t": utc()})
    if rc != 0 or not tier.exists():
        raise RuntimeError(f"make_predictions.py --device exited {rc}: the profile cannot price the collect tier "
                           f"(collect-tier.log says why)")
    rec["collect"]["tier_sha256"] = sha256(tier)
    rec["collect_ok"] = True


def frozen_tier() -> dict:
    """The collect tier in the bundle, checked against the collect card's receipt before any engine starts."""
    t, r = FROZEN / "collect-tier.json", FROZEN / "receipt.json"
    if not (t.exists() and r.exists() and (HERE.parent / "predictions.json").exists()):
        raise RuntimeError("no frozen collect tier or predictions in the bundle: run the collect card and freeze first")
    receipt = json.loads(r.read_text(encoding="utf-8"))
    if not receipt.get("complete") or (receipt.get("collect") or {}).get("tier_sha256") != sha256(t):
        raise RuntimeError("the bundle's collect-tier.json is not the one the complete collect card wrote")
    return {"tier_sha256": sha256(t), "collect_receipt_sha256": sha256(r),
            "collect_node_fingerprint": (receipt.get("idle_before") or {}).get("node_fingerprint")}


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
    with (EV / f"engine-{tag}.log").open("w", encoding="utf-8") as log:
        p = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=engine_env())
    t0 = time.time()
    while not healthy():
        if p.poll() is not None:
            raise RuntimeError(f"{tag}: engine exited rc={p.returncode} before /health")
        if time.time() - t0 > 60 * PHASE_MIN["boot"]:
            kill_group(p)
            raise RuntimeError(f"{tag}: engine not healthy after {PHASE_MIN['boot']} min")
        time.sleep(3)
    return p, argv


def retire(p: subprocess.Popen) -> None:
    kill_group(p)
    for _ in range(90):  # the next engine / the gate only once VRAM is released; the gate itself judges
        try:
            if all(m["free"] / m["total"] >= IDLE_FREE_FRAC for m in gpu_memory()[:4]):
                return
        except Exception:
            pass
        time.sleep(2)


def client(name: str, *args: str, timeout_s: float = 3600) -> int:
    """One client call; its rows go to <name>.log. A failure is recorded and the card goes on to the next call."""
    return run_group([sys.executable, "-u", "-B", str(HERE / "client.py"), *args], EV / f"{name}.log", timeout_s,
                     dict(os.environ) | {"SF_PORT": str(PORT)})


def serve_card(rec: dict, save) -> None:
    rec["model_gate"] = model_gate()
    if not rec["model_gate"]["ok"]:
        raise RuntimeError("model files differ from the pinned revision")
    rec["frozen_tier"] = frozen_tier()
    if not fits("serve", ["boot", "decode", "prefill", "retire", "gate"]):
        raise RuntimeError("the timed engine does not fit before the deadline")
    rec["phases"].append({"phase": "boot_timed_start", "t": utc()})
    engine, rec["engine_argv_timed"] = boot("timed", False)
    rec["client_rc"] = {}
    try:
        rec["phases"].append({"phase": "boot_timed", "t": utc()})
        save()
        for plen, bs in DECODE:
            name = f"decode-{plen + GEN // 2}"
            rec["client_rc"][name] = client(name, "decode", str(plen), str(GEN), str(WAVES), *map(str, bs))
            rec["phases"].append({"phase": name, "t": utc()})
            save()
        rec["client_rc"]["prefill"] = client("prefill", "prefill", str(WAVES), *map(str, PREFILL))
        rec["phases"].append({"phase": "prefill", "t": utc()})
    finally:
        retire(engine)
    rec["timed_complete"] = True
    rec["idle_after"] = idle_gate("after")
    rec["complete"] = rec["idle_after"]["ok"]
    rec["verdict"] = "MEASURED" if rec["complete"] else "INCONCLUSIVE"
    save()

    # Diagnostics, no claim: nothing below can change the verdict above.
    if not fits("serve", ["boot", "profile", "retire"]):
        rec["skipped"].append({"phase": "profile", "reason": "does not fit before the deadline (diagnostic only)"})
        return
    try:
        engine, rec["engine_argv_profiled"] = boot("profiled", True)
        rec["profile_rc"] = {}
        try:
            calls = [("profile-b1", ("profile", "2000", str(GEN), "1")),
                     ("profile-b16", ("profile", "2000", str(GEN), "16")),
                     *((f"profile-prefill-{n}", ("profile-prefill", str(n))) for n in (8192, 16384))]
            for name, args in calls:
                rec["profile_rc"][name] = client(name, *args, timeout_s=600)
                time.sleep(5)
        finally:
            retire(engine)
        rec["phases"].append({"phase": "profile", "t": utc()})
    except Exception as e:
        rec["profile_error"] = f"{type(e).__name__}: {e}"[:500]


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0] not in CARD:
        raise SystemExit("usage: run.py collect|serve")
    mode = argv[0]
    EV.mkdir(parents=True, exist_ok=True)
    rec: dict = {"schema": "sf-prereg-qwen3-32b-mi308x/v2", "mode": mode, "complete": False, "verdict": "INCONCLUSIVE",
                 "started": utc(), "phases": [], "skipped": []}

    def save() -> None:
        rec["updated"] = utc()
        write_json(EV / "receipt.json", rec)

    try:
        rec["tree_sha256"] = tree_sha256()
        rec["versions"] = versions()
        rec["env"] = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("VLLM_", "AITER_", "HIP_", "HSA_"))}
        rec["idle_before"] = idle_gate("before")
        rec["phases"].append({"phase": "gate_before", "t": utc()})
        save()
        if not rec["idle_before"]["ok"]:
            raise RuntimeError(f"a GPU is not idle before the card: {rec['idle_before']['free_frac']}")
        if mode == "collect":
            collect_card(rec, save)
            rec["idle_after"] = idle_gate("after")
            rec["complete"] = bool(rec.get("collect_ok")) and rec["idle_after"]["ok"]
            rec["verdict"] = "COLLECTED" if rec["complete"] else "INCONCLUSIVE"
        else:
            serve_card(rec, save)
    except Exception as e:  # recorded, never hidden: the scorer reads the receipt
        rec["error"] = f"{type(e).__name__}: {e}"[:1000]
    finally:
        rec["ended"] = utc()
        save()
    return 0 if rec["complete"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
