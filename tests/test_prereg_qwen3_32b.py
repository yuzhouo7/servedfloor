"""The qwen3-32b-mi308x pre-registration: the spec, the predictions script, the measurement code (collect command,
engine flags, client against a fake engine, the serving card's refusal without a frozen tier) and the scorer on
synthetic runs."""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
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


def _rmtree(path):
    """Remove a temp tree including read-only .git/objects files on Windows."""
    def _clear_ro(func, target, _exc):
        os.chmod(target, stat.S_IWRITE)
        func(target)

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_clear_ro)
    else:
        shutil.rmtree(path, onerror=_clear_ro)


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
        _rmtree(cls.tmp)

    def test_twenty_cells_with_baselines(self):
        self.assertEqual(len(self.p["cells"]), 20)
        self.assertEqual(set(self.p["estimates"]), set(self.p["cells"]))
        self.assertEqual(sum(1 for c in self.p["cells"] if c.startswith("decode")), 15)
        for name, est in self.p["baselines"].items():
            self.assertEqual(set(est), set(self.p["cells"]), name)
        for c, e in self.p["estimates"].items():
            self.assertGreater(e["kernel_est_ms"], e["roofline_ms"], c)
            self.assertEqual(set(e["sources"]), {"gemm", "attention", "allreduce"}, c)

    def test_baseline_rows_are_public_mi308x_measurements(self):
        rows = self.p["baseline_rows"]
        self.assertTrue(rows)
        self.assertEqual(sum(1 for r in rows if r["case"].startswith("qwen3-4b-mi308x/")), 6)
        self.assertFalse([r for r in rows if "32b" in r["case"].lower()])

    def test_collect_tier_refuses_a_profile_not_measured_at_these_shapes(self):
        """The bundled profile prices this model from borrowed GEMM shapes and analytical attention: no collect tier."""
        out = self.tmp / "refused.json"
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = self.mp.main(["--device", str(ROOT / "servedfloor" / "devices" / "mi308x.json"), "--out", str(out)])
        self.assertEqual(rc, 2)
        self.assertFalse(out.exists())
        self.assertIn("decode-b1-ctx2450: gemm priced from ['nearest-shape']", err.getvalue())

    def test_collect_tier_has_the_same_cells_and_version(self):
        out = self.tmp / "c.json"
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(self.mp, "tier_problems", return_value=[]):
            self.mp.main(["--device", str(ROOT / "servedfloor" / "devices" / "mi308x.json"), "--out", str(out)])
        t = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(t["tier"], "collect")
        self.assertEqual(set(t["estimates"]), set(self.p["cells"]))
        self.assertEqual(t["servedfloor"], self.p["servedfloor"])
        for c in self.p["cells"]:  # the bundled profile priced both ways gives the same numbers
            self.assertAlmostEqual(t["estimates"][c]["kernel_est_ms"], self.p["estimates"][c]["kernel_est_ms"], places=3)

    def test_frozen_collect_tier_reproduces_from_its_profile(self):
        """From the freeze on, anyone can rebuild the primary tier from the collected profile in the bundle."""
        frozen = DIR / "collect" / "collect-tier.json"
        if not frozen.exists():
            self.skipTest("the collect card has not run yet")
        out = self.tmp / "reproduced.json"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.mp.main(["--device", str(DIR / "collect" / "mi308x-node.json"), "--out", str(out)]), 0)
        # Frozen make_predictions.py uses platform-default newlines (CRLF on Windows), while .gitattributes keeps
        # collect-tier.json LF; normalize CRLF so reproducibility holds on both Linux and Windows without touching
        # any frozen file.
        self.assertEqual(out.read_bytes().replace(b"\r\n", b"\n"), frozen.read_bytes())

    def test_tier_problems(self):
        cells = {"decode-b1-ctx2450": {"sources": {"gemm": ["measured"], "attention": ["measured"],
                                                   "allreduce": ["measured"]}}}
        ar = [{"op": "allreduce", "ranks": 4, "impl": "vllm-aiter-custom-graph", "bytes": 4096, "us": 5.0}]
        dev = {"attn_table": {"attn_vllm_rocm": []}, "prefill_attn_table": {"attn_vllm_rocm": []}, "collectives": ar,
               "kernel_min_us": 2.0, "hbm_read_gbps": 4000.0}
        self.assertEqual(self.mp.tier_problems(dev, cells), [])
        self.assertEqual(self.mp.tier_problems(dev | {"kernel_min_us": 0.0}, cells), ["kernel_min_us: not measured"])
        flash = dev | {"attn_table": {"attn_vllm_fa": [], "attn_vllm_rocm": []}}  # the spec tries FA first
        self.assertEqual(self.mp.tier_problems(flash, cells),
                         ["attn_table: attention priced from ['attn_vllm_fa'], not attn_vllm_rocm"])
        # RCCL above the largest size vLLM's own path took is where vLLM itself falls back: that is the engine's path
        above = dev | {"collectives": ar + [ar[0] | {"impl": "rccl-graph", "bytes": 1 << 27}]}
        self.assertEqual(self.mp.tier_problems(above, cells), [])
        below = dev | {"collectives": [ar[0] | {"bytes": 1 << 20}, ar[0] | {"impl": "rccl-graph"}]}
        self.assertEqual(self.mp.tier_problems(below, cells), ["all-reduce at 4 ranks: [('rccl-graph', 4096)] where "
                                                               "vLLM's own path was not measured or did not fall back"])
        eager = dev | {"collectives": ar + [ar[0] | {"impl": "vllm-aiter-custom", "bytes": 1 << 27}]}
        self.assertIn("vllm-aiter-custom", self.mp.tier_problems(eager, cells)[0])
        none = dev | {"collectives": [ar[0] | {"impl": "rccl-graph"}]}
        self.assertEqual(self.mp.tier_problems(none, cells),
                         ["all-reduce at 4 ranks: no measurement of vLLM's own all-reduce in a graph"])
        extra = {"decode-b1-ctx2450": {"sources": cells["decode-b1-ctx2450"]["sources"] | {"allreduce": ["extrapolated"]}}}
        self.assertEqual(self.mp.tier_problems(dev, extra), ["decode-b1-ctx2450: allreduce priced from ['extrapolated']"])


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
        self.assertEqual(a.attn_ctx, [1024, 2048, 4096, 8192, 16384, 32768])
        self.assertEqual(a.attn_prefill_cached, [0, 8192])
        self.assertEqual((a.hidden, a.ar_prefill_tokens), ([5120], [1024, 2048, 4096, 8192]))
        self.assertEqual(a.bench_time_cap, 1800)
        self.assertEqual(a.skip, [])
        protocol = (DIR / "protocol.md").read_text(encoding="utf-8")
        for flag in ("--vllm-ar", "--hidden 5120 --ar-prefill-tokens 1024 2048 4096 8192",
                     "--families bf16 wvsplitk_bf16", "--attn-ctx 1024 2048 4096 8192 16384 32768",
                     "--attn-prefill-cached 0 8192", "--bench-time-cap 1800"):
            self.assertIn(flag, protocol)

    def test_collected_allreduce_sizes_include_every_prefill_chunk(self):
        """A chunk's all-reduce is tokens x 5,120 x 2 bytes; the 8,192-token chunk's 80 MiB is past AITER's custom
        all-reduce limit (64 MiB), where vLLM switches to RCCL, so each chunk size is measured, not interpolated."""
        sizes = collect.collective_sizes([5120], False, [1024, 2048, 4096, 8192])
        for t in (1024, 2048, 4096, 8192):
            self.assertIn(t * 5120 * 2, sizes)
        self.assertGreater(max(sizes), 8192 * 5120 * 2)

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

    def test_serving_card_refuses_without_the_frozen_collect_tier(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        with mock.patch.object(self.run, "FROZEN", tmp):
            with self.assertRaisesRegex(RuntimeError, "run the collect card and freeze first"):
                self.run.frozen_tier()
            (tmp / "collect-tier.json").write_text("{}", encoding="utf-8")
            (tmp / "receipt.json").write_text(json.dumps({"complete": True, "collect": {"tier_sha256": "0" * 64}}),
                                              encoding="utf-8")
            with mock.patch.object(self.run, "HERE", tmp / "measure"):
                (tmp / "predictions.json").write_text("{}", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "not the one the complete collect card wrote"):
                    self.run.frozen_tier()
                sha = hashlib.sha256(b"{}").hexdigest()
                (tmp / "receipt.json").write_text(json.dumps({"complete": True, "collect": {"tier_sha256": sha},
                                                              "idle_before": {"node_fingerprint": "ab"}}),
                                                  encoding="utf-8")
                self.assertEqual(self.run.frozen_tier()["collect_node_fingerprint"], "ab")

    def test_versions_drop_the_local_build_identifier(self):
        v = self.run.public_version("0.34.0rc2.dev7+gabcdef012.rocm")
        self.assertEqual(v["version"], "0.34.0rc2.dev7")
        self.assertEqual(len(v["local_sha256"]), 16)
        self.assertNotIn("abcdef012", json.dumps(v))
        self.assertEqual(self.run.public_version("2.13.0"), {"version": "2.13.0"})

    def test_versions_are_looked_up_one_by_one(self):
        out = mock.Mock(stdout='{"vllm": "0.34.0rc2+gabc", "torch": null, "aiter": "0.1.30.dev0", "triton": null, '
                               '"hip": "7.0.1"}\n')
        with mock.patch.object(self.run.subprocess, "run", return_value=out):
            v = self.run.versions()
        self.assertEqual((v["torch"], v["triton"], v["aiter"], v["hip"]),
                         (None, None, {"version": "0.1.30.dev0"}, {"version": "7.0.1"}))
        self.assertEqual(v["vllm"]["version"], "0.34.0rc2")
        with mock.patch.object(self.run.subprocess, "run", side_effect=OSError("no python")):
            self.assertIn("no python", self.run.versions()["error"])

    def test_node_fingerprint_needs_four_distinct_uuids(self):
        ev = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, ev)

        def gate(uuids):
            mem = [{"free": 99, "total": 100, "uuid": u} for u in uuids + ["x"] * 4]
            with mock.patch.object(self.run, "EV", ev), mock.patch.object(self.run, "gpu_memory", return_value=mem), \
                    mock.patch.object(self.run.subprocess, "run", side_effect=OSError("no smi")):
                return self.run.idle_gate("t")
        g = gate(["a", "b", "c", "d"])
        self.assertEqual((len(g["node_fingerprint"]), g["ok"]), (16, True))
        self.assertIn("no smi", (ev / "smi-t.txt").read_text(encoding="utf-8"))
        self.assertIsNone(gate(["", "", "", ""])["node_fingerprint"])
        self.assertIsNone(gate(["a", "a", "b", "c"])["node_fingerprint"])

    def test_usage(self):
        with self.assertRaises(SystemExit):
            self.run.main(["timed"])

    def _card(self, mode, group, **patches):
        """run.py MODE with the GPU, the collector, the engine and the client replaced; returns (rc, receipt)."""
        ev = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, ev)
        done = mock.Mock(stdout='{"vllm": "0.34.0rc2+gdeadbeef1", "torch": "2.13.0"}\n')
        free = [{"free": 99, "total": 100, "uuid": f"u{i}"} for i in range(8)]
        with contextlib.ExitStack() as st:
            st.enter_context(mock.patch.object(self.run, "EV", ev))
            st.enter_context(mock.patch.object(self.run, "gpu_memory", return_value=free))
            st.enter_context(mock.patch.object(self.run.subprocess, "run", return_value=done))
            st.enter_context(mock.patch.object(self.run, "run_group", side_effect=lambda argv, *a: group(ev, argv)))
            for k, v in patches.items():
                st.enter_context(mock.patch.object(self.run, k, v))
            rc = self.run.main([mode])
        return rc, json.loads((ev / "receipt.json").read_text(encoding="utf-8"))

    def test_collect_card(self):
        def group(ev, argv):
            if "servedfloor.collect" in argv:
                (ev / "collect").mkdir()
                (ev / "collect" / "mi308x-node.json").write_text("{}", encoding="utf-8")
            else:
                Path(argv[argv.index("--out") + 1]).write_text('{"tier": "collect"}', encoding="utf-8")
            return 0
        rc, r = self._card("collect", group)
        self.assertEqual((rc, r["mode"], r["complete"], r["verdict"]), (0, "collect", True, "COLLECTED"))
        self.assertEqual(r["collect"]["tier_sha256"], hashlib.sha256(b'{"tier": "collect"}').hexdigest())
        self.assertEqual(r["versions"]["vllm"]["version"], "0.34.0rc2")
        self.assertNotIn("deadbeef1", json.dumps(r))
        self.assertIn("examples/prereg/qwen3-32b-mi308x/make_predictions.py", r["tree_sha256"])
        rc, r = self._card("collect", lambda ev, argv: 0 if "servedfloor.collect" in argv else 2)
        self.assertEqual((rc, r["complete"]), (1, False))
        self.assertIn("wrote no device profile", r["error"])

        def holed(ev, argv):
            group(ev, argv)
            if "servedfloor.collect" in argv:
                (ev / "collect" / "attn.jsonl").write_text(json.dumps(
                    {"type": "bench_skipped", "section": "attn_prefill", "what": "attn_vllm_rocm tokens=16384 cached=8192",
                     "reason": "time cap"}) + "\n", encoding="utf-8")
            return 0
        rc, r = self._card("collect", holed)  # a skipped attention point is a hole, not something to interpolate
        self.assertEqual((rc, r["complete"]), (1, False))
        self.assertIn("unmeasured points", r["error"])

    def test_serving_card_verdict_is_written_before_the_diagnostics(self):
        engine = mock.Mock()
        boots = iter([(engine, ["vllm", "serve"]), RuntimeError("profiled engine did not start")])

        def boot(tag, profiled):
            b = next(boots)
            if isinstance(b, Exception):
                raise b
            return b
        rc, r = self._card("serve", lambda ev, argv: 0, model_gate=mock.Mock(return_value={"ok": True}),
                           frozen_tier=mock.Mock(return_value={"tier_sha256": "ab"}), boot=boot, retire=mock.Mock())
        self.assertEqual((rc, r["complete"], r["verdict"], r["timed_complete"]), (0, True, "MEASURED", True))
        self.assertEqual(set(r["client_rc"]), {"decode-2450", "decode-8450", "decode-16450", "prefill"})
        self.assertIn("profiled engine did not start", r["profile_error"])
        empty = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, empty)
        rc, r = self._card("serve", lambda ev, argv: 0, model_gate=mock.Mock(return_value={"ok": True}), FROZEN=empty)
        self.assertEqual((rc, r["complete"]), (1, False))
        self.assertIn("run the collect card and freeze first", r["error"])  # no engine ever started
        self.assertNotIn("engine_argv_timed", r)


class _FakeEngine(BaseHTTPRequestHandler):
    STEP_S = 0.003
    FAIL_TOKENS = 7  # a request for this many output tokens gets HTTP 500
    FAIL_PROMPT = 77  # and so does a prompt of this many tokens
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
        if self.path == "/v1/completions" and (req["max_tokens"] == self.FAIL_TOKENS
                                               or len(req["prompt"]) == self.FAIL_PROMPT):
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"boom")
            return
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

    def test_failed_requests_fail_their_gate_and_the_client_goes_on(self):
        rows = self._run("decode", "100", str(_FakeEngine.FAIL_TOKENS), "1", "2", "3")
        self.assertEqual([(r["B"], r["gate"]["ok"], r["step_ms"]) for r in rows], [(2, False, None), (3, False, None)])
        self.assertIn("HTTP 500", rows[0]["gate"]["errors"][0])
        pre = self._run("prefill", "1", str(_FakeEngine.FAIL_PROMPT), "64")
        self.assertEqual([(x["prompt_tokens"], x["ok"]) for x in pre], [(77, False), (64, True)])
        self.assertIsNone(pre[0]["ttft_ms"])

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
        (cls.bundle / "collect").mkdir(parents=True)
        shutil.copy(DIR / "score.py", cls.bundle)
        with contextlib.redirect_stdout(io.StringIO()):
            _load("prereg32_mp3", DIR / "make_predictions.py").main(["--out", str(cls.bundle / "predictions.json")])
        cls.P = json.loads((cls.bundle / "predictions.json").read_text(encoding="utf-8"))
        cls.score = _load("prereg32_score_copy", cls.bundle / "score.py")

    @classmethod
    def tearDownClass(cls):
        _rmtree(cls.tmp)

    def _run(self, name, factor, *, tier_factor=1.0, gate_ok=True, tamper=False, collect_ok=True, serve_sha=None,
             receipt=True, inconclusive=(), extra_log=""):
        """A run where every cell measures `factor` x its collect-tier estimate (a dict overrides per cell); the cells
        in `inconclusive` have every wave fail its gate."""
        raw = self.tmp / name / "raw"
        raw.mkdir(parents=True)
        tier = {"schema": "servedfloor-prereg-tier/v1", "tier": "collect", "servedfloor": self.P["servedfloor"],
                "estimates": {c: {"kernel_est_ms": e["kernel_est_ms"] * tier_factor}
                              for c, e in self.P["estimates"].items()}}
        tp = self.bundle / "collect" / "collect-tier.json"
        tp.write_text(json.dumps(tier), encoding="utf-8")
        sha = hashlib.sha256(tp.read_bytes()).hexdigest()
        (self.bundle / "collect" / "receipt.json").write_text(json.dumps(
            {"mode": "collect", "complete": collect_ok, "collect": {"tier_sha256": sha},
             "idle_before": {"ok": True, "node_fingerprint": "f00d"}}), encoding="utf-8")
        if tamper:
            tp.write_text(json.dumps(tier) + " ", encoding="utf-8")
        if receipt:
            rec = {"mode": "serve", "model_gate": {"ok": True}, "idle_before": {"ok": True, "node_fingerprint": "f00d"},
                   "idle_after": {"ok": gate_ok}, "timed_complete": True,
                   "engine_argv_timed": ["vllm", "serve", "/m", *self.score.FLAGS],
                   "frozen_tier": {"tier_sha256": serve_sha or hashlib.sha256(tp.read_bytes()).hexdigest(),
                                   "collect_node_fingerprint": "f00d"}}
            (raw / "receipt.json").write_text(json.dumps(rec), encoding="utf-8")
        dec, pre = [], []
        for c, e in self.P["estimates"].items():
            f = factor.get(c, 1.0) if isinstance(factor, dict) else factor
            m = tier["estimates"][c]["kernel_est_ms"] * f
            ok = c not in inconclusive
            for w in range(3):
                if e["phase"] == "decode":
                    dec.append({"B": e["batch"], "plen": e["ctx"] - 450, "wave": w, "step_ms": m if ok else None,
                                "ctx_mid": e["ctx"] - 3, "gate": {"ok": ok}})
                else:
                    pre.append({"prompt_tokens": e["new"], "wave": w, "ttft_ms": m if ok else None, "ok": ok})
        (raw / "decode-x.log").write_text("".join(json.dumps(r) + "\n" for r in dec) + extra_log, encoding="utf-8")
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
        self.assertTrue(s["same_gpus_as_collect"])
        self.assertEqual((s["run_problems"], s["unparsed_lines"]), ([], []))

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

    def test_a_miss_count_that_inconclusive_cells_cannot_rescue_is_a_fail(self):
        cells = self.P["cells"]
        s = self._run("determined", {c: 1.30 for c in cells[:5]}, inconclusive=cells[5:10])
        self.assertEqual((s["primary"]["conclusive"], s["primary"]["within_15pct"]), (15, 10))
        self.assertEqual(s["primary"]["verdict"], "FAIL")
        s = self._run("undetermined", {c: 1.30 for c in cells[:1]}, inconclusive=cells[5:10])
        self.assertEqual(s["primary"]["verdict"], "INCONCLUSIVE")

    def test_secondary_aggregates_put_fail_before_inconclusive(self):
        pre = [c for c in self.P["cells"] if c.startswith("prefill")]
        dec = [c for c in self.P["cells"] if c.startswith("decode")]
        s = self._run("agg", {c: 1.30 for c in dec[:4]}, inconclusive=pre[:2])
        self.assertEqual((s["S3_by_phase"]["decode"]["verdict"], s["S3_by_phase"]["prefill"]["verdict"]),
                         ("FAIL", "INCONCLUSIVE"))
        self.assertEqual(s["S3_by_phase"]["verdict"], "FAIL")

    def test_gate_failure_makes_the_run_inconclusive(self):
        s = self._run("gate", 1.0, gate_ok=False)
        self.assertEqual(s["primary"]["verdict"], "INCONCLUSIVE")
        self.assertIn("idle_after did not pass", s["run_problems"])

    def test_missing_receipt_and_truncated_lines(self):
        s = self._run("noreceipt", 1.0, receipt=False, extra_log='{"B": 1, "plen": 2000, "wa\n')
        self.assertEqual(s["primary"]["verdict"], "INCONCLUSIVE")
        self.assertIn("no receipt.json", s["run_problems"][0])
        self.assertEqual(s["unparsed_lines"], ["decode-x.log:46"])

    def test_collect_tier_not_vouched_for_is_inconclusive(self):
        for name, kw in (("tamper", {"tamper": True}), ("collect-failed", {"collect_ok": False})):
            s = self._run(name, 1.0, **kw)
            self.assertEqual(s["primary"]["verdict"], "INCONCLUSIVE", name)
            self.assertIn("why", s["primary"], name)
            self.assertNotEqual(s["S1_zero_shot"]["verdict"], "INCONCLUSIVE", name)
            self.assertEqual((s["S2_baselines"]["verdict"], s["S3_by_phase"]["verdict"]),
                             ("INCONCLUSIVE", "INCONCLUSIVE"), name)
            self.assertEqual(s["S4_roofline"]["verdict"], "PASS", name)

    def test_baselines_and_roofline_need_enough_cells(self):
        cells = self.P["cells"]
        s = self._run("few", 1.0, inconclusive=cells[:5])
        self.assertEqual({v["verdict"] for v in s["S2_baselines"]["by_baseline"].values()}, {"INCONCLUSIVE"})
        self.assertEqual({v["cells"] for v in s["S2_baselines"]["by_baseline"].values()}, {15})
        self.assertEqual((s["S4_roofline"]["verdict"], s["S4_roofline"]["cells"]), ("INCONCLUSIVE", 15))
        low = min(e["roofline_ms"] / e["kernel_est_ms"] for e in self.P["estimates"].values()) * 0.5
        s = self._run("under", {cells[-1]: low}, inconclusive=cells[:5])  # one cell under the roofline fails it
        self.assertEqual((s["S4_roofline"]["verdict"], s["S4_roofline"]["below_roofline"]), ("FAIL", [cells[-1]]))

    def test_serving_card_against_another_tier_is_a_run_problem(self):
        s = self._run("othertier", 1.0, serve_sha="1" * 64)
        self.assertIn("the serving card did not run against the bundle's collect tier", s["run_problems"])
        self.assertEqual(s["primary"]["verdict"], "INCONCLUSIVE")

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
        (repo / "servedfloor" / "core.py").write_text("x = 1\n", encoding="utf-8", newline="\n")
        (repo / "servedfloor" / "window.py").write_text("w = 1\n", encoding="utf-8", newline="\n")
        (bundle / "make_predictions.py").write_text("m = 1\n", encoding="utf-8", newline="\n")
        (bundle / "measure").mkdir()
        (bundle / "measure" / "run.py").write_text("r = 1\n", encoding="utf-8", newline="\n")
        shutil.copy(DIR / "score.py", bundle)
        git = ["git", "-C", str(repo), "-c", "core.autocrlf=false", "-c", "user.name=t",
               "-c", "user.email=t@example.invalid"]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run([*git, "commit", "-qm", "freeze"], check=True)
        head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
        (bundle / "freeze-manifest.json").write_text(json.dumps(
            {"git_head": head, "files_sha256": {"make_predictions.py": sha(bundle / "make_predictions.py"),
                                                "measure/run.py": sha(bundle / "measure" / "run.py")}}),
            encoding="utf-8", newline="\n")
        sc = _load("prereg32_score_repo", bundle / "score.py")
        self.assertEqual(sc.manifest_problems(), [])
        (bundle / "measure" / "run.py").write_text("r = 2\n", encoding="utf-8", newline="\n")
        self.assertEqual(sc.manifest_problems(), ["measure/run.py: differs from the freeze manifest"])
        (bundle / "measure" / "run.py").write_text("r = 1\n", encoding="utf-8", newline="\n")
        ran = {p.relative_to(repo).as_posix(): sha(p) for p in (repo / "servedfloor" / "core.py", bundle / "score.py",
                                                                 bundle / "make_predictions.py",
                                                                 bundle / "measure" / "run.py",
                                                                 bundle / "freeze-manifest.json")}
        self.assertEqual(sc.tree_problems({"tree_sha256": ran}), [])  # window.py may be left out
        self.assertEqual(sc.tree_problems({"tree_sha256": ran | {"servedfloor/core.py": "0" * 64}}),
                         ["servedfloor/core.py: differs from the freeze"])
        self.assertEqual(sc.tree_problems({"tree_sha256": ran | {"servedfloor/extra.py": "0" * 64}}),
                         ["servedfloor/extra.py: not in the freeze"])
        short = {k: v for k, v in ran.items() if k != "servedfloor/core.py"}
        self.assertEqual(sc.tree_problems({"tree_sha256": short}), ["servedfloor/core.py: missing from the run"])
        # the collect card ran before the freeze: only the files that make its tier are compared
        pre = {k: v for k, v in ran.items() if not k.endswith(("score.py", "freeze-manifest.json"))}
        pre["examples/prereg/qwen3-32b-mi308x/README.md"] = "0" * 64
        self.assertEqual(sc.tree_problems({"tree_sha256": pre}, sc.in_tier_scope), [])
        self.assertEqual(sc.tree_problems({"tree_sha256": pre | {f"{sc.REL}/make_predictions.py": "0" * 64}},
                                          sc.in_tier_scope),
                         ["examples/prereg/qwen3-32b-mi308x/make_predictions.py: differs from the freeze"])
        self.assertEqual(sc.tree_problems({"tree_sha256": pre | {f"{sc.REL}/measure/run.py": "0" * 64}},
                                          sc.in_tier_scope),
                         ["examples/prereg/qwen3-32b-mi308x/measure/run.py: differs from the freeze"])
