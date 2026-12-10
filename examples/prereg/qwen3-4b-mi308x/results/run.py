"""servedfloor pre-registration qwen3-4b-mi308x: measurement only (scoring is offline, at the pinned commit).

Protocol (frozen on GitHub before this script existed): servedfloor examples/prereg/qwen3-4b-mi308x/README.md.
Qwen3-4B BF16 at revision 1cfa9a72, TP1 on GPU 0, the other seven GPUs idle, image defaults (stock AITER), full graphs,
prefix caching on, max-num-batched-tokens 8192, no speculative decoding.

Phases (each starts only if its estimate fits before SF_DEADLINE; a skipped phase is recorded, never faked):
  gate_before  model config/index sha256 against the pinned revision; every GPU's VRAM idle
  timed        unprofiled engine: decode B1/B4/B8/B16 (2,000-token distinct prompts, 900 out, 5 waves),
               then cold prefill 2,048 and 8,192 (3 distinct prompts each)
  profiled     separate engine with the torch profiler: one window at B1, one at B16
  gate_after   every GPU's VRAM idle again once the engine is gone
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
EV = Path(os.environ.get("EVIDENCE_DIR") or "/evidence")
MODEL_DIR = "/app/models/Qwen3-4B"
PORT = 8100
BASE = f"http://127.0.0.1:{PORT}"
# servedfloor/models/qwen3-4b.inventory.json (revision 1cfa9a7208912126459214e8b04321603b3df60c)
PINNED = {
    "config.json": "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a",
    "model.safetensors.index.json": "6dc0981b8829fead746441f68f38f24c5ca4a3a66351f652c26c6df0efc43ab2",
}
ENGINE_ARGS = [
    MODEL_DIR, "--served-model-name", "q", "--dtype", "bfloat16", "--tensor-parallel-size", "1",
    "--max-model-len", "16384", "--max-num-batched-tokens", "8192", "--enable-prefix-caching", "--seed", "17",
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
PROFILE_S = "3"
# Minutes per phase, for deadline gating.
PHASE_MIN = {"gate_before": 2, "boot": 12, "decode": 8, "prefill": 2, "retire": 2, "profile": 4, "gate_after": 2}
PLAN = ["gate_before", "boot", "decode", "prefill", "retire", "boot", "profile", "retire", "gate_after"]
IDLE_FREE_FRAC = 0.97


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))
    os.replace(tmp, path)


def deadline() -> float:
    d = os.environ.get("SF_DEADLINE")
    return datetime.fromisoformat(d.replace("Z", "+00:00")).timestamp() if d else time.time() + 3600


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
    rec = {"tag": tag, "t": utc(), "gpus": len(mem),
           "free_frac": [round(m["free"] / m["total"], 4) for m in mem]}
    rec["ok"] = len(mem) == 8 and all(f >= IDLE_FREE_FRAC for f in rec["free_frac"])
    smi = subprocess.run(["bash", "-c", "amd-smi process --json 2>&1 || rocm-smi --showpids 2>&1"],
                         capture_output=True, text=True, timeout=120)
    (EV / f"smi-{tag}.txt").write_text(smi.stdout)
    return rec


def model_gate() -> dict:
    got = {n: hashlib.sha256((Path(MODEL_DIR) / n).read_bytes()).hexdigest() for n in PINNED}
    return {"sha256": got, "ok": got == PINNED}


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
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = "0"  # the measured GPU; the job sees all eight so the idle gate can check them
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update({"VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    p = subprocess.Popen(argv, stdout=(EV / f"engine-{tag}.log").open("w"), stderr=subprocess.STDOUT,
                         start_new_session=True, env=env)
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
            p.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    for _ in range(60):  # the next engine / the gate only once VRAM is released
        m = gpu_memory()[0]
        if m["free"] / m["total"] >= IDLE_FREE_FRAC:
            return
        time.sleep(2)


def client(name: str, *args: str) -> None:
    env = dict(os.environ, SF_PROFILE_S=PROFILE_S)
    with (EV / f"{name}.log").open("w") as f:
        subprocess.run([sys.executable, "-u", str(HERE / "sfbench2.py"), *args], stdout=f, stderr=subprocess.STDOUT,
                       check=True, env=env, timeout=1800)


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    rec: dict = {"schema": "sf-prereg-qwen3-4b-mi308x/v1", "complete": False, "verdict": "INCONCLUSIVE",
                 "started": utc(), "phases": [], "skipped": []}
    engine = None
    try:
        rec["model_gate"] = model_gate()
        rec["idle_before"] = idle_gate("before")
        rec["phases"].append({"phase": "gate_before", "t": utc()})
        if not rec["model_gate"]["ok"]:
            raise RuntimeError("model files differ from the pinned revision")
        if not rec["idle_before"]["ok"]:
            raise RuntimeError(f"a GPU is not idle before the run: {rec['idle_before']['free_frac']}")
        rec["env"] = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("VLLM_", "AITER_", "HIP_", "HSA_"))}

        if not fits(PLAN[1:]):
            raise RuntimeError("the timed and profiled engines do not fit before the deadline")
        engine, rec["engine_argv_timed"] = boot("timed", False)
        rec["phases"].append({"phase": "boot_timed", "t": utc()})
        client("decode", "decode", "2000", "900", "5", "1", "4", "8", "16")
        rec["phases"].append({"phase": "decode", "t": utc()})
        client("prefill", "prefill", "3", "2048", "8192")
        rec["phases"].append({"phase": "prefill", "t": utc()})
        retire(engine)
        engine = None

        if fits(["boot", "profile", "retire", "gate_after"]):
            engine, rec["engine_argv_profiled"] = boot("profiled", True)
            client("profile-b1", "profile", "2000", "900", "1")
            time.sleep(5)
            client("profile-b16", "profile", "2000", "900", "16")
            time.sleep(5)
            retire(engine)
            engine = None
            rec["phases"].append({"phase": "profile", "t": utc()})
        else:
            rec["skipped"].append({"phase": "profile", "reason": "does not fit before the deadline"})

        rec["idle_after"] = idle_gate("after")
        rec["complete"] = not rec["skipped"]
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
