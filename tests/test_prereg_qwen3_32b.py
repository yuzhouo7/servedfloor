"""The qwen3-32b-mi308x pre-registration before its freeze: the spec, the predictions script, the frozen measurement
code (collect command, engine flags, client against a fake engine) and the scorer on synthetic runs."""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from servedfloor import collect, core

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "examples" / "prereg" / "qwen3-32b-mi308x"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Spec(unittest.TestCase):
    def test_inventory_and_shapes(self):
        m = core.Model("qwen3-32b")
        inv = json.loads((ROOT / "servedfloor" / "models" / "qwen3-32b.inventory.json").read_text(encoding="utf-8"))
        self.assertEqual(inv["source"]["revision"], "9216db5781bf21249d130ec9da846c4624c16137")
        self.assertEqual(inv["weight_bytes"], 65524246528)
        g = m.spec["kv_groups"][0]
        self.assertEqual((g["q_heads"], g["kv_heads"], g["head_dim"], g["layers"]), (64, 8, 128, 64))

    def test_rocm_gemm_dispatch_follows_vllm_034(self):
        """wvSplitK for 1-5 tokens, hipBLASLt from 6; the LM head (above 256 MiB per rank) only at 1 token."""
        gemm = core.Model("qwen3-32b").spec["gemm"]
        for role in ("attn_proj", "ffn"):
            self.assertEqual(gemm[role], {"1": "wvsplitk_bf16", "6": "bf16"})
        self.assertEqual(gemm["lm_head"], {"1": "wvsplitk_bf16", "2": "bf16"})

    def test_small_kernels_priced_at_their_measured_time(self):
        dev = core.load_device("mi308x")
        m = core.Model("qwen3-32b")
        ds = core.decode_step(m, dev, tp=4, ep=1, batch=1, ctx=2450, rows=1)
        ke = core.kernel_estimate(m, dev, ds, tp=4, ep=1, batch=1, rows=1)
        other = ke["classes"]["other"]
        self.assertAlmostEqual(other["ms"] * 1000 / other["calls"], 5.03, delta=0.01)  # not the 2.3 us device floor


class Predictions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mp = _load("prereg32_make_predictions", DIR / "make_predictions.py")
        cls.tmp = Path(tempfile.mkdtemp())
        with contextlib.redirect_stdout(io.StringIO()):
            cls.mp.main(["--out", str(cls.tmp / "p.json")])
        cls.p = json.loads((cls.tmp / "p.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_twenty_cells_with_baselines(self):
        self.assertEqual(len(self.p["cells"]), 20)
        self.assertEqual(set(self.p["estimates"]), set(self.p["cells"]))
        self.assertEqual(sum(1 for c in self.p["cells"] if c.startswith("decode")), 15)
        for name, est in self.p["baselines"].items():
            self.assertEqual(set(est), set(self.p["cells"]), name)
        for c, e in self.p["estimates"].items():
            self.assertGreater(e["kernel_est_ms"], e["roofline_ms"], c)

    def test_baseline_rows_are_public_mi308x_measurements(self):
        rows = self.p["baseline_rows"]
        self.assertTrue(rows)
        self.assertEqual(sum(1 for r in rows if r["case"].startswith("qwen3-4b-mi308x/")), 6)
        self.assertFalse([r for r in rows if "32b" in r["case"].lower()])

    def test_collect_tier_has_the_same_cells_and_version(self):
        out = self.tmp / "c.json"
        with contextlib.redirect_stdout(io.StringIO()):
            self.mp.main(["--device", str(ROOT / "servedfloor" / "devices" / "mi308x.json"), "--out", str(out)])
        t = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(t["tier"], "collect")
        self.assertEqual(set(t["estimates"]), set(self.p["cells"]))
        self.assertEqual(t["servedfloor"], self.p["servedfloor"])
        for c in self.p["cells"]:  # the bundled profile priced both ways gives the same numbers
            self.assertAlmostEqual(t["estimates"][c]["kernel_est_ms"], self.p["estimates"][c]["kernel_est_ms"], places=3)


class FrozenMeasurement(unittest.TestCase):
    def setUp(self):
        self.run = _load("prereg32_run", DIR / "measure" / "run.py")
        self.score = _load("prereg32_score", DIR / "score.py")

    def test_collect_command_parses_as_registered(self):
        seen = {}
        real = argparse.ArgumentParser.parse_args

        def grab(ap, argv=None, namespace=None):
            seen["a"] = real(ap, argv, namespace)
            raise KeyboardInterrupt
        with mock.patch.object(argparse.ArgumentParser, "parse_args", grab), self.assertRaises(KeyboardInterrupt):
            collect._main(list(self.run.COLLECT))
        a = seen["a"]
        self.assertEqual((a.model, a.tp, a.gpus, a.tp_sizes, a.vllm_ar), (["qwen3-32b"], 4, 4, [4], True))
        self.assertEqual(a.families, ["bf16", "wvsplitk_bf16"])
        self.assertEqual(a.bench_impl, ["vllm_rocm"])
        self.assertTrue(a.graph_replay)
        self.assertEqual(a.attn_ctx, [1024, 2048, 4096, 8192, 16384])
        self.assertEqual(a.attn_prefill_cached, [0, 8192])
        self.assertEqual(a.skip, [])
        protocol = (DIR / "protocol.md").read_text(encoding="utf-8")
        for flag in ("--vllm-ar", "--families bf16 wvsplitk_bf16", "--attn-prefill-cached 0 8192", "--bench-time-cap 900"):
            self.assertIn(flag, protocol)

    def test_engine_flags_match_scorer_and_protocol(self):
        self.assertEqual(self.run.ENGINE_ARGS[1:], self.score.FLAGS)
        protocol = (DIR / "protocol.md").read_text(encoding="utf-8")
        for flag in ("--tensor-parallel-size 4", "--max-model-len 20480", "--max-num-batched-tokens 8192"):
            self.assertIn(flag, protocol)

    def test_cells_match_predictions_script(self):
        mp = _load("prereg32_mp2", DIR / "make_predictions.py")
        run_cells = {(b, plen + self.run.GEN // 2) for plen, bs in self.run.DECODE for b in bs}
        self.assertEqual(run_cells, set(mp.DECODE))
        self.assertEqual(tuple(self.run.PREFILL), tuple(mp.PREFILL))
        self.assertEqual(mp.TP, 4)


class _FakeEngine(BaseHTTPRequestHandler):
    STEP_S = 0.003
    steps = 0

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = (f'vllm:iteration_tokens_total_count{{model_name="q"}} {type(self).steps}\n'
                'vllm:num_preemptions_total{model_name="q"} 0\n').encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        self.send_response(200)
        self.end_headers()
        if self.path != "/v1/completions":
            return
        time.sleep(len(req["prompt"]) * 1e-6)
        for _ in range(req["max_tokens"]):
            self.wfile.write(b'data: {"choices": [{"text": "x"}]}\n\n')
            self.wfile.flush()
            time.sleep(self.STEP_S)
        u = {"choices": [], "usage": {"prompt_tokens": len(req["prompt"]), "completion_tokens": req["max_tokens"]}}
        self.wfile.write(b"data: " + json.dumps(u).encode() + b"\n\ndata: [DONE]\n\n")


class Client(unittest.TestCase):
    """The frozen client against a fake engine whose iteration counter ticks every 3 ms."""

    @classmethod
    def setUpClass(cls):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        cls.port = s.getsockname()[1]
        s.close()
        cls.srv = ThreadingHTTPServer(("127.0.0.1", cls.port), _FakeEngine)
        cls.stop = threading.Event()
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

        def tick():
            while not cls.stop.is_set():
                _FakeEngine.steps += 1
                time.sleep(_FakeEngine.STEP_S)
        threading.Thread(target=tick, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.stop.set()
        cls.srv.shutdown()
        cls.srv.server_close()

    def _run(self, *args):
        env = dict(os.environ, SF_PORT=str(self.port))
        out = subprocess.run([sys.executable, "-B", str(DIR / "measure" / "client.py"), *args], capture_output=True,
                             text=True, encoding="utf-8", env=env, timeout=120, check=True).stdout
        return [json.loads(x) for x in out.splitlines() if x.startswith("{")]

    def test_decode_wave_and_prefill(self):
        rows = self._run("decode", "100", "1500", "1", "3")
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertTrue(r["gate"]["ok"], r)
        self.assertNotIn("short_window", r["gate"])
        # the counter and the tokens tick at the same pace, whatever the platform's sleep granularity
        self.assertTrue(0.5 <= r["step_ms"] / r["gate"]["per_request_step_ms"] <= 2.0, r)
        self.assertTrue(100 + 300 <= r["ctx_mid"] <= 100 + 1200, r)
        pre = self._run("prefill", "2", "64", "128")
        self.assertEqual([(x["prompt_tokens"], x["ok"]) for x in pre], [(64, True), (64, True), (128, True), (128, True)])

    def test_prompts_never_share_a_prefix(self):
        cl = _load("prereg32_client", DIR / "measure" / "client.py")
        keys = [f"decode-{p}-{b}-{w}-{i}" for p in (2000, 8000, 16000) for b in (1, 2, 4, 8, 16, 32)
                for w in range(3) for i in range(b)] + [f"prefill-{n}-{w}" for n in (1024, 2048) for w in range(3)]
        heads = {tuple(cl.prompt(k, 8)) for k in keys}
        self.assertEqual(len(heads), len(keys))


class Scorer(unittest.TestCase):
    """score.py on synthetic runs, from a copy of the bundle with freshly made predictions."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.bundle = cls.tmp / "examples" / "prereg" / "qwen3-32b-mi308x"
        cls.bundle.mkdir(parents=True)
        shutil.copy(DIR / "score.py", cls.bundle)
        with contextlib.redirect_stdout(io.StringIO()):
            _load("prereg32_mp3", DIR / "make_predictions.py").main(["--out", str(cls.bundle / "predictions.json")])
        cls.P = json.loads((cls.bundle / "predictions.json").read_text(encoding="utf-8"))
        cls.score = _load("prereg32_score_copy", cls.bundle / "score.py")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def _run(self, name, factor, *, tier_factor=1.0, gate_ok=True, tamper=False, late_tier=False):
        """A run where every cell measures `factor` x its collect-tier estimate (a dict overrides per cell)."""
        raw = self.tmp / name / "raw"
        raw.mkdir(parents=True)
        tier = {"schema": "servedfloor-prereg-tier/v1", "tier": "collect", "servedfloor": self.P["servedfloor"],
                "estimates": {c: {"kernel_est_ms": e["kernel_est_ms"] * tier_factor}
                              for c, e in self.P["estimates"].items()}}
        tp = raw / "collect-tier.json"
        tp.write_text(json.dumps(tier), encoding="utf-8")
        t0 = datetime(2026, 12, 22, 1, 0, tzinfo=timezone.utc)
        written = t0 + timedelta(minutes=50 if late_tier else 30)
        sha = hashlib.sha256(tp.read_bytes()).hexdigest()
        if tamper:
            tp.write_text(json.dumps(tier) + " ", encoding="utf-8")
        receipt = {"model_gate": {"ok": True}, "idle_before": {"ok": True}, "idle_after": {"ok": gate_ok},
                   "timed_complete": True, "engine_argv_timed": ["vllm", "serve", "/m", *self.score.FLAGS],
                   "collect": {"ok": True, "tier_sha256": sha, "tier_written": written.isoformat()},
                   "phases": [{"phase": "boot_timed_start", "t": (t0 + timedelta(minutes=40)).isoformat()}]}
        (raw / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
        dec, pre = [], []
        for c, e in self.P["estimates"].items():
            f = factor.get(c, 1.0) if isinstance(factor, dict) else factor
            m = tier["estimates"][c]["kernel_est_ms"] * f
            for w in range(3):
                if e["phase"] == "decode":
                    dec.append({"B": e["batch"], "plen": e["ctx"] - 450, "wave": w, "step_ms": m, "ctx_mid": e["ctx"] - 3,
                                "gate": {"ok": True}})
                else:
                    pre.append({"prompt_tokens": e["new"], "wave": w, "ttft_ms": m, "ok": True})
        (raw / "decode-x.log").write_text("".join(json.dumps(r) + "\n" for r in dec), encoding="utf-8")
        (raw / "prefill.log").write_text("".join(json.dumps(r) + "\n" for r in pre), encoding="utf-8")
        with mock.patch("sys.stdout"):
            self.score.main([str(raw), "--no-tree-check"])
        return json.loads((raw.parent / "score.json").read_text(encoding="utf-8"))

    def test_pass(self):
        s = self._run("pass", 1.05)
        self.assertEqual(s["primary"]["verdict"], "PASS")
        self.assertEqual(s["primary"]["within_15pct"], 20)
        self.assertAlmostEqual(s["primary"]["median_abs_err"], 0.05, places=6)
        self.assertFalse(s["tree_check"])

    def test_fail_on_median(self):
        cells = self.P["cells"]
        s = self._run("median", {c: (1.12 if i < 12 else 1.0) for i, c in enumerate(cells)})
        self.assertEqual(s["primary"]["within_15pct"], 20)
        self.assertAlmostEqual(s["primary"]["median_abs_err"], 0.12, places=6)
        self.assertEqual(s["primary"]["verdict"], "FAIL")

    def test_fail_on_count(self):
        cells = self.P["cells"]
        s = self._run("count", {c: (1.30 if i < 5 else 1.02) for i, c in enumerate(cells)})
        self.assertEqual((s["primary"]["within_15pct"], s["primary"]["verdict"]), (15, "FAIL"))

    def test_gate_failure_makes_the_run_inconclusive(self):
        s = self._run("gate", 1.0, gate_ok=False)
        self.assertEqual(s["primary"]["verdict"], "INCONCLUSIVE")
        self.assertIn("idle_after did not pass", s["run_problems"])

    def test_tampered_or_late_collect_tier_is_inconclusive(self):
        for name, kw in (("tamper", {"tamper": True}), ("late", {"late_tier": True})):
            s = self._run(name, 1.0, **kw)
            self.assertEqual(s["primary"]["verdict"], "INCONCLUSIVE", name)
            self.assertIn("why", s["primary"], name)
            self.assertNotEqual(s["S1_zero_shot"]["verdict"], "INCONCLUSIVE", name)

    def test_zero_shot_and_baselines_are_scored_against_the_same_measurements(self):
        s = self._run("tiers", 1.0, tier_factor=0.8)
        self.assertEqual(s["primary"]["verdict"], "PASS")
        self.assertAlmostEqual(s["S1_zero_shot"]["median_abs_err"], 0.2, places=6)
        self.assertEqual(s["S1_zero_shot"]["verdict"], "FAIL")
        self.assertEqual(set(s["S2_baselines"]["by_baseline"]), set(self.P["baselines"]))

    def test_tree_check_against_the_freeze_commit(self):
        repo = self.tmp / "repo"
        bundle = repo / "examples" / "prereg" / "qwen3-32b-mi308x"
        (repo / "servedfloor").mkdir(parents=True)
        bundle.mkdir(parents=True)
        (repo / "servedfloor" / "core.py").write_text("x = 1\n", encoding="utf-8")
        (repo / "servedfloor" / "window.py").write_text("w = 1\n", encoding="utf-8")
        shutil.copy(DIR / "score.py", bundle)
        git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run([*git, "commit", "-qm", "freeze"], check=True)
        head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()
        (bundle / "freeze-manifest.json").write_text(json.dumps({"git_head": head}), encoding="utf-8")
        sc = _load("prereg32_score_repo", bundle / "score.py")
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
        ran = {p.relative_to(repo).as_posix(): sha(p) for p in (repo / "servedfloor" / "core.py", bundle / "score.py",
                                                                 bundle / "freeze-manifest.json")}
        self.assertEqual(sc.tree_problems({"tree_sha256": ran}), [])  # window.py may be left out
        self.assertEqual(sc.tree_problems({"tree_sha256": ran | {"servedfloor/core.py": "0" * 64}}),
                         ["servedfloor/core.py: differs from the freeze"])
        self.assertEqual(sc.tree_problems({"tree_sha256": ran | {"servedfloor/extra.py": "0" * 64}}),
                         ["servedfloor/extra.py: not in the freeze"])
        short = {k: v for k, v in ran.items() if k != "servedfloor/core.py"}
        self.assertEqual(sc.tree_problems({"tree_sha256": short}), ["servedfloor/core.py: missing from the run"])
