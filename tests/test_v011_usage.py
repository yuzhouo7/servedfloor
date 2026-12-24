"""0.11.0: hardware ceilings, prefill bursts against the model, looped models, layer sections, sparse prefill attention."""
import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from servedfloor import ceiling, core, diagnose, kernelbench
from servedfloor.core import Model, ServedfloorError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_v010_audit_fixes import _ev, _graph_step, _write_trace  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MI = core.load_device("mi308x")


def _cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = core.main(list(args))
    return rc, out.getvalue(), err.getvalue()


class Ceiling(unittest.TestCase):
    KW = dict(tp=4, ep=4, concurrency=8, input_len=8192, output=1024, rows=6, yield_=3.66, replay=True, q_split=True,
              indexer_tables=True)

    def setUp(self):
        self.m = Model("dsv41", "fp8_attention_mono")

    def test_tiers_are_the_step_functions_at_those_limits(self):
        r = ceiling.ceiling(self.m, MI, measured_tok_s=582.26, **self.KW)
        self.assertEqual([t["tier"] for t in r["tiers"]], ["board", "profile", "stream"])
        board = r["tiers"][0]
        self.assertEqual(board["read_gbps"], 5325.0)
        self.assertAlmostEqual(board["peak_tflops"]["fp8"], 465.3056)
        self.assertAlmostEqual(board["prefill_ms_per_request"], 115.849, places=2)
        d = core.decode_step(self.m, MI, tp=4, ep=4, batch=8, ctx=8192, rows=6, yield_=3.66, board=True)
        self.assertAlmostEqual(board["decode_ms_per_step"], d["roofline_ms"], places=6)
        serial = 8 * board["prefill_ms_per_request"] + 1023 / 3.66 * board["decode_ms_per_step"]
        self.assertAlmostEqual(board["serial_tok_s"], 8 * 1024 / serial * 1e3, places=6)
        self.assertAlmostEqual(board["measured_pct_of_serial"], 100 * 582.26 / board["serial_tok_s"])

    def test_bound_is_never_below_serial_and_limits_are_ordered(self):
        for c in (1, 8, 64):
            tiers = ceiling.ceiling(self.m, MI, **(self.KW | {"concurrency": c}))["tiers"]
            self.assertTrue(all(t["bound_tok_s"] >= t["serial_tok_s"] >= t["serial_plus_comm_tok_s"] for t in tiers))
            self.assertEqual(sorted((t["bound_tok_s"] for t in tiers), reverse=True), [t["bound_tok_s"] for t in tiers])

    def test_the_device_is_not_modified_and_no_datasheet_means_no_hard_limit(self):
        before = copy.deepcopy(MI)
        ceiling.ceiling(self.m, MI, **self.KW)
        self.assertEqual(MI, before)
        r = ceiling.ceiling(Model("qwen3-4b"), core.load_device("a30"), tp=1, ep=1, concurrency=1, input_len=2048, output=64)
        self.assertNotIn("board", [t["tier"] for t in r["tiers"]])
        self.assertTrue(any("measured rates are not limits" in n for n in r["notes"]))
        # a board figure that lacks a format the profile has cannot price the model at board peaks
        r = ceiling.ceiling(self.m, MI | {"board_peak_tflops": {"bf16": 232.0}}, **self.KW)
        self.assertEqual(r["tiers"][0]["tier"], "profile")
        self.assertTrue(any("board_peak_tflops for fp8" in n for n in r["notes"]))

    def test_work_an_engine_may_skip_is_said(self):
        on = ceiling.ceiling(self.m, MI, **self.KW)
        off = ceiling.ceiling(self.m, MI, **(self.KW | {"replay": False}))
        self.assertFalse(any("prefill_replay" in n for n in on["notes"]))
        self.assertTrue(any("prefill_replay" in n for n in off["notes"]))
        kw = dict(tp=8, ep=1, concurrency=8, input_len=131072, output=64, rows=6, yield_=3.0)
        whole, split = (ceiling.ceiling(Model("glm53"), MI, q_split=q, **kw) for q in (None, True))
        self.assertGreater(split["tiers"][0]["bound_tok_s"], 1.3 * whole["tiers"][0]["bound_tok_s"])
        self.assertTrue(any("--prefill-q-split" in n for n in whole["notes"]))
        self.assertFalse(any("--prefill-q-split" in n for n in split["notes"]))

    def test_cached_tokens_are_not_prefilled(self):
        r = ceiling.ceiling(self.m, MI, **(self.KW | {"cached": 7168}))
        want = core.prefill_run(self.m, ceiling.tier_devices(MI)[0][0][1], tp=4, ep=4, new=1024, cached=7168, chunk=8192, replay=True,
                                q_split=True)
        self.assertAlmostEqual(r["tiers"][0]["prefill_ms_per_request"], want["roofline_ms"], places=6)

    def test_inputs(self):
        for bad in ({"yield_": None}, {"output": 1}, {"cached": 8192}, {"yield_": 7.0}, {"measured_tok_s": 0.0}):
            with self.assertRaises(ServedfloorError):
                ceiling.ceiling(self.m, MI, **(self.KW | bad))
        with self.assertRaises(SystemExit):
            _cli("ceiling", "--model", "qwen3-4b", "--device", "a30", "--tp", "1", "--concurrency", "1", "8", "--input", "64",
                 "--output", "8", "--measured-tok-s", "3")

    def test_cli_and_json(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "c.json"
            rc, out, _ = _cli("ceiling", "--model", "glm54", "--device", "mi308x", "--tp", "8", "--rows", "4.5", "--yield", "3",
                              "--concurrency", "8", "--input", "8192", "--output", "128", "--json", str(p))
            self.assertEqual(rc, 0)
            self.assertIn("no kernel-estimate row", out)
            self.assertIsNone(json.loads(p.read_text(encoding="utf-8"))["results"][0]["kernel_estimate_tok_s"])


class PrefillBurst(unittest.TestCase):
    def _trace(self, d, other_us):
        t, evs = 10_000.0, []
        for name, us in (("Cijk_Ailk_Bljk_BBS_BH_MT128x128x64", 600_000.0), ("_fwd_kernel", 180_000.0),
                         ("triton_red_fused_fused_add_rms_norm", other_us)):
            evs.append(_ev(name, t, us, tid=6, corr=len(evs) + 1))
            t += us + 5
        return _write_trace(d / "rank0.json", evs)

    def test_classes_against_the_run_and_the_implied_activation_rate(self):
        m = Model("qwen3-4b")
        act = m.spec["activations"]
        nbytes = (act.get("bytes_per_token_layer", 0) + act.get("sharded_bytes_per_token_layer", 0)) * 16384 * m.spec["layers"]["target"]
        with tempfile.TemporaryDirectory() as td:
            p = self._trace(Path(td), nbytes / 1500e9 * 1e6)
            rep = diagnose.diagnose_traces([p], model=m, device=MI, tp=1, phase="prefill", prefill={"new": 16384})
            run = core.prefill_run(m, MI, tp=1, ep=1, new=16384, chunk=8192)
            ref = rep["model_reference"]
            self.assertEqual((ref["chunks"], ref["new"]), (2, 16384))
            self.assertAlmostEqual(ref["kernel_est_ms"], run["kernel_est_ms"], places=2)
            gemm = next(c for c in rep["classes"] if c["class"] == "gemm")
            self.assertAlmostEqual(gemm["kernel_est_ms"], sum(s["classes"]["gemm"]["ms"] for s in run["steps"]), places=2)
            self.assertAlmostEqual(ref["activation"]["gbps"], 1500, delta=15)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                diagnose.print_report(rep)
            self.assertIn('"type": "activation"', buf.getvalue())
            self.assertNotIn("rows=", buf.getvalue())

    def test_no_rate_when_launches_or_replay_set_the_time(self):
        m, run = Model("qwen3-4b"), {"new": 16384}
        self.assertIsNone(diagnose._implied_activation_rate(m, MI, 1, run | {"replay_trimmed_chunks": 1}, 90.0, 90.0))
        est = core.prefill_run(m, MI, tp=1, ep=1, new=16384, chunk=8192)
        o = sum(s["classes"]["other"]["ms"] for s in est["steps"])
        self.assertIsNotNone(diagnose._implied_activation_rate(m, MI, 1, run, o, o))
        self.assertIsNone(diagnose._implied_activation_rate(m, MI, 1, run, o, 0.0))
        self.assertIsNone(diagnose._implied_activation_rate(m, MI, 1, run, o / 2, o))
        self.assertIsNone(diagnose._implied_activation_rate(Model("ergo"), MI, 1, run, o, o))

    def test_new_needs_prefill_and_a_model_alone_says_what_is_missing(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._trace(Path(td), 1000.0)
            with self.assertRaises(ServedfloorError):
                diagnose.diagnose_traces([p], model=Model("qwen3-4b"), device=MI, prefill={"new": 8192})
            _, out, err = _cli("diagnose", str(p), "--phase", "prefill", "--model", "qwen3-4b", "--device", "mi308x", "--tp", "1")
            self.assertIn("--new", err)
            self.assertNotIn("model:", out)


class FloorAdvice(unittest.TestCase):
    def _report(self, gemm_us, **dev):
        m = Model("qwen3-4b")
        with tempfile.TemporaryDirectory() as td:
            p = _write_trace(Path(td) / "rank0.json",
                             _graph_step(10_000.0, [("Cijk_Ailk_Bljk_BBS_BH_MT128x128x64", 0.0, gemm_us, 6),
                                                    ("paged_attention_ll4mi_QKV", gemm_us, 3000.0, 6),
                                                    ("triton_red_fused_add_rms_norm", gemm_us + 3000.0, 1000.0, 6)], corr=1))
            rep = diagnose.diagnose_traces([p], model=m, device=MI | dev, tp=1, batch=1, ctx=2450, rows=1)
        return diagnose._floor_advice(rep), next(c for c in rep["classes"] if c["class"] == "gemm")

    def test_a_soft_read_rate_is_named_and_a_real_mismatch_is_not_excused(self):
        gb = self._report(10_000.0)[1]["bytes_mb"] / 1e3
        advice, gemm = self._report(gb / 3300 * 1e6, hbm_read_gbps=3130.0)
        self.assertTrue(gemm["below_model_floor"])
        self.assertIn("within the board's 5325", advice)
        self.assertIn("not a hard limit", self._report(gb / 3300 * 1e6, hbm_read_gbps=3130.0, board_hbm_gbps=None)[0])
        self.assertIn("kernels of the class are missing", self._report(gb / 5000 * 1e6, hbm_read_gbps=3130.0)[0])
        self.assertEqual(self._report(gb / 9000 * 1e6)[0], "Check shapes, routing and classification.")


class LoopedModel(unittest.TestCase):
    def test_glm54_counts_executions_and_keeps_the_checkpoint_size(self):
        m = Model("glm54")
        n = {(g["sec"], g["template"].rsplit("layers.#.", 1)[-1]): g["n"] for g in m.groups}
        self.assertEqual(n["target", "self_attn.q_b_proj.weight"], 50 + 2 * 28)
        self.assertEqual(n["target", "mlp.gate.weight"], m.expert_cfg("target")["moe_layers"])
        self.assertEqual(n["target", "self_attn.indexer.wk.weight"], 21)  # the second run reuses the selection
        self.assertEqual(n["draft", "self_attn.q_b_proj.weight"], 1)
        self.assertAlmostEqual(m.params()["total"] / 1e9, 754.0, delta=0.5)
        glm53 = Model("glm53")
        self.assertAlmostEqual(m.per_expert_bytes("target"), glm53.per_expert_bytes("target"), delta=1e4)
        # the per-step GEMM launches of one MLA projection follow the executions, at one layer's N
        op = next(o for o in core._gemm_ops(m, "target", 8) if o["name"].endswith("q_b_proj.weight"))
        self.assertEqual((op["calls"], op["n"]), (106, 16384 // 8))

    def test_repeat_is_checked(self):
        src = (ROOT / "servedfloor" / "models" / "glm54.toml").read_text(encoding="utf-8")
        inv = ROOT / "servedfloor" / "models" / "glm54.inventory.json"
        for a, b in (('section = "loop"', 'section = "lop"'), ("runs = 2", "runs = 0"), ('once = ["indexer"]', 'once = ["idx"]'),
                     ("moe_layers = 103", "moe_layers = 75")):
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "m.toml"
                p.write_text(src.replace(a, b, 1).replace("glm54.inventory.json", inv.as_posix()), encoding="utf-8")
                with self.assertRaises(ServedfloorError):
                    Model(p)


class Inventory(unittest.TestCase):
    T = {f"model.layers.{i}.mlp.up_proj.weight": ("BF16", [4, 4], 32) for i in range(4)} | {
        "model.visual.layers.3.w": ("BF16", [2, 2], 8), "lm_head.weight": ("BF16", [4, 4], 32)}

    def test_sections_split_decoder_layers_only(self):
        inv = core.finish_inventory(self.T, {}, None, core.parse_sections(["loop=1-2", "mtp=3"]))
        got = {(g["section"], g["template"]): g["n"] for g in inv["groups"]}
        self.assertEqual(got, {("main", "lm_head.weight"): 1, ("main", "model.layers.#.mlp.up_proj.weight"): 1,
                               ("main", "model.visual.layers.#.w"): 1, ("loop", "model.layers.#.mlp.up_proj.weight"): 2,
                               ("mtp", "model.layers.#.mlp.up_proj.weight"): 1})
        self.assertEqual(inv["source"]["sections"], {"loop": [1, 2], "mtp": [3, 3]})
        self.assertNotIn("section", core.finish_inventory(self.T, {}, None)["groups"][0])

    def test_bad_sections(self):
        for bad in (["a"], ["a=3-1"], ["main=1"], ["a=1-3", "b=3"], ["a=1", "a=2"]):
            with self.assertRaises(ServedfloorError):
                core.parse_sections(bad)
        with self.assertRaises(ServedfloorError):
            core.finish_inventory(self.T, {}, None, {"mtp": (78, 78)})

    def test_shard_fetch_retries_a_dropped_connection_but_not_a_404(self):
        body = json.dumps({"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode()
        for first, calls in ((OSError("reset"), 3), (urllib.error.HTTPError("u", 404, "no", None, None), 1)):
            replies = [first, io.BytesIO(len(body).to_bytes(8, "little")), io.BytesIO(body)]
            with mock.patch("urllib.request.urlopen", side_effect=replies) as op, mock.patch("time.sleep"):
                if calls == 3:
                    self.assertIn("w", core._header_from_url("https://h/x"))
                else:
                    with self.assertRaises(ServedfloorError):
                        core._header_from_url("https://h/x")
                self.assertEqual(op.call_count, calls)


class SparsePrefillAttention(unittest.TestCase):
    FAM = "attn_aiter_mla_fp8"

    def _dev(self, us_per_mpair=350.0):
        recs = []
        for q in (512, 2048, 8192, 16384):
            for c in (0, 8192):
                k = kernelbench.sparse_prefill_keys(q, c, 2048)[1]
                recs.append({"type": "attn_prefill_sparse", "family": self.FAM, "queries": q, "cached": c, "span": 2048,
                             "keys_per_query": k, "q_heads": 8, "head_dim": 576, "us": q * k / 1e6 * us_per_mpair})
        out = {}
        core._add_kernel_tables(out, recs)
        return copy.deepcopy(MI) | out

    def test_keys_match_the_models_mean(self):
        for q, c in ((8192, 0), (512, 0), (4096, 1000), (100, 9000)):
            self.assertAlmostEqual(kernelbench.sparse_prefill_keys(q, c, 2048)[1], core._mean_capped(c, q, 2048), delta=0.6)

    def test_each_query_reads_distinct_visible_keys(self):
        try:
            import torch
        except ImportError:
            self.skipTest("needs torch")
        b = mock.Mock(torch=torch, dev="cpu", cuda=False)
        for q, c, span in ((300, 7, 64), (512, 0, 2048), (256, 4096, 2048)):
            with mock.patch.object(kernelbench, "_aiter_mla_fp8_call") as call:
                kernelbench._aiter_mla_fp8_sparse_prefill_fn(b, {}, q, c, span)
            (_, _, batch, rows, kv, ptr, idx), kw = call.call_args
            self.assertEqual((batch, rows, kv, kw["sparse"], kw["max_split"]), (q, 1, c + q, True, max(1, span // 128)))
            for i in (0, 1, q // 2, q - 1):
                mine = idx[ptr[i]:ptr[i + 1]].tolist()
                self.assertEqual(len(mine), min(span, c + i + 1))
                self.assertEqual(mine, sorted(set(mine)))
                self.assertLessEqual(mine[-1], c + i)

    def test_merged_decode_rows_and_replay_keep_the_table_price(self):
        m = Model("glm53")
        kw = dict(tp=8, ep=1, new=8192, chunk=8192)
        alone, mixed = (core.prefill_run(m, self._dev(), decode_batch=n, decode_rows=6, **kw)["attention_ms_by_source"]["measured"]
                        for n in (0, 4))
        self.assertGreaterEqual(mixed, alone)
        self.assertLess(mixed, 1.1 * alone)

    def test_prices_the_sparse_group_and_only_inside_the_table(self):
        dev, m = self._dev(), Model("glm53")
        ops = core.prefill_run(m, dev, tp=8, ep=1, new=8192, chunk=8192)
        base = core.prefill_run(m, MI, tp=8, ep=1, new=8192, chunk=8192)
        want = 78 * 8192 * core._mean_capped(0, 8192, 2048) / 1e6 * 350.0 / 1e3
        sol = base["steps"][0]["classes"]["attention"]["ms"]
        gain = ops["steps"][0]["classes"]["attention"]["ms"] - sol
        self.assertGreater(gain, 0.7 * want)
        self.assertLess(gain, want)
        self.assertIn("measured", ops["attention_ms_by_source"])
        self.assertIsNone(core.prefill_sparse_attn_us(dev, [self.FAM], 64, 2048, 8, 576))
        self.assertIsNone(core.prefill_sparse_attn_us(dev, [self.FAM], 8192, 2048, 16, 576))
        # decode does not read the prefill table
        d = core.decode_step(m, MI, tp=8, ep=1, batch=8, ctx=8192, rows=6)
        self.assertEqual(*(core.kernel_estimate(m, x, d, tp=8, ep=1, batch=8, rows=6)["kernel_est_ms"] for x in (MI, dev)))


if __name__ == "__main__":
    unittest.main()
