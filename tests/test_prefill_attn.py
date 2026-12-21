"""Measured causal prefill attention: records -> prefill_attn_table, the lookup, and how a prefill step uses it."""
import copy
import unittest
from unittest import mock

from servedfloor import core
from servedfloor import kernelbench as K

FAM = "attn_vllm_rocm"
SHAPE = (32, 8, 128)  # Qwen3-4B, TP1


def _sol(dev, q, c, shape=SHAPE):
    return core._prefill_attn_sol_us(dev, q, c + (q + 1) / 2, *shape, 4.0 * shape[2])


def _device(slowdown=4.0, shape=SHAPE):
    dev = copy.deepcopy(core.load_device("mi308x"))
    rows = [[q, c, *shape, round(slowdown * _sol(dev, q, c, shape), 3), 4.0 * shape[2]]
            for q in (512, 2048, 8192, 16384) for c in (0, 8192)]
    dev["prefill_attn_table"] = {FAM: rows}
    return dev


class Table(unittest.TestCase):
    def test_records_to_table_take_the_median_of_repeats(self):
        recs = [{"type": "attn_prefill", "family": FAM, "queries": 2048, "cached": 0, "q_heads": 32, "kv_heads": 8,
                 "head_dim": 128, "flops_per_head_token": 512.0, "us": us} for us in (100.0, 130.0, 110.0)]
        out = {}
        core._add_kernel_tables(out, recs)
        self.assertEqual(out["prefill_attn_table"], {FAM: [[2048, 0, 32, 8, 128, 110.0, 512.0]]})


class Lookup(unittest.TestCase):
    def setUp(self):
        self.dev = _device()

    def test_measured_point_returns_itself(self):
        us, src, fam = core.prefill_attn_us(self.dev, ["attn_vllm_fa", FAM], 8192, 4096.5, *SHAPE, 512.0)
        self.assertEqual((src, fam), ("measured", FAM))
        self.assertAlmostEqual(us, 4.0 * _sol(self.dev, 8192, 0), delta=0.01)

    def test_constant_slowdown_carries_between_and_beyond_points(self):
        for q, c in ((4096, 0), (3000, 4000), (32768, 0)):
            us, src, _ = core.prefill_attn_us(self.dev, [FAM], q, c + (q + 1) / 2, *SHAPE, 512.0)
            self.assertAlmostEqual(us / _sol(self.dev, q, c), 4.0, places=2)
        self.assertEqual(core.prefill_attn_us(self.dev, [FAM], 32768, 16384.5, *SHAPE, 512.0)[1], "extrapolated")

    def test_nearest_shape_within_two_octaves_else_none(self):
        hit = core.prefill_attn_us(self.dev, [FAM], 8192, 4096.5, 16, 2, 128, 512.0)  # Qwen3-32B at TP4: 1 + 2 octaves
        self.assertIsNone(hit)
        us, src, _ = core.prefill_attn_us(self.dev, [FAM], 8192, 4096.5, 16, 4, 128, 512.0)
        self.assertEqual(src, "nearest-shape")
        self.assertAlmostEqual(us / _sol(self.dev, 8192, 0, (16, 4, 128)), 4.0, places=2)
        self.assertIsNone(core.prefill_attn_us(self.dev, ["attn_vllm_fa"], 8192, 4096.5, *SHAPE, 512.0))

    def test_equally_near_shapes_give_the_geometric_mean_whatever_their_order(self):
        a, b = _device(2.0, (8, 2, 128)), _device(8.0, (16, 4, 128))
        both = copy.deepcopy(a)
        both["prefill_attn_table"][FAM] = b["prefill_attn_table"][FAM] + a["prefill_attn_table"][FAM]
        q, kpq = 8192, 4096.5
        ua, ub = (core.prefill_attn_us(d, [FAM], q, kpq, 16, 2, 128, 512.0)[0] for d in (a, b))
        us, src, _ = core.prefill_attn_us(both, [FAM], q, kpq, 16, 2, 128, 512.0)
        self.assertEqual(src, "nearest-shape")
        self.assertAlmostEqual(us, (ua * ub) ** 0.5, delta=1e-6 * us)
        both["prefill_attn_table"][FAM].reverse()
        self.assertAlmostEqual(core.prefill_attn_us(both, [FAM], q, kpq, 16, 2, 128, 512.0)[0], us, delta=1e-6 * us)

    def test_selfcheck_scores_the_table(self):
        res = core.kernel_selfcheck(self.dev)[f"prefill_attn:{FAM}"]
        self.assertTrue(res)
        self.assertLess(max(abs(r["err"]) for r in res), 1e-3)


class PrefillStep(unittest.TestCase):
    def test_qwen3_4b_prefill_prices_attention_from_the_table(self):
        model = core.Model("qwen3-4b")
        bare = {k: v for k, v in core.load_device("mi308x").items() if k != "prefill_attn_table"}
        base = core.prefill_run(model, bare, tp=1, ep=1, new=8192, chunk=8192)
        run = core.prefill_run(model, _device(), tp=1, ep=1, new=8192, chunk=8192)
        a0 = base["steps"][0]["classes"]["attention"]["ms"]
        a1 = run["steps"][0]["classes"]["attention"]["ms"]
        self.assertAlmostEqual(a1 / a0, 4.0, delta=0.1)
        self.assertEqual(set(run["attention_ms_by_source"]), {"measured"})
        self.assertNotIn("attention_ms_by_source", base)
        self.assertEqual(run["steps"][0]["classes"]["gemm"], base["steps"][0]["classes"]["gemm"])

    def test_decode_steps_do_not_read_the_prefill_table(self):
        model = core.Model("qwen3-4b")
        bare = {k: v for k, v in core.load_device("mi308x").items() if k != "prefill_attn_table"}
        est = []
        for dev in (bare, _device()):
            ds = core.decode_step(model, dev, tp=1, ep=1, batch=8, ctx=2450, rows=1)
            est.append(core.kernel_estimate(model, dev, ds, tp=1, ep=1, batch=8, rows=1)["classes"])
        self.assertEqual(est[0], est[1])


class SmallKernels(unittest.TestCase):
    def test_spec_small_us_prices_small_kernels_never_below_the_shortest_kernel(self):
        dev = core.load_device("mi308x")
        model = core.Model("qwen3-4b")
        spec = copy.deepcopy(model.spec)
        ds = core.decode_step(model, dev, tp=1, ep=1, batch=1, ctx=2450, rows=1)
        base = core.kernel_estimate(model, dev, ds, tp=1, ep=1, batch=1, rows=1)["classes"]["other"]
        for small_us, want in ((5.0, 5.0), (1.0, dev["kernel_min_us"])):
            model.spec = spec | {"kernels": spec["kernels"] | {"small_us": small_us}}
            got = core.kernel_estimate(model, dev, ds, tp=1, ep=1, batch=1, rows=1)["classes"]["other"]
            small_calls = 36 * core._regime_float(spec["kernels"]["small_per_layer"], 1.0, "x") + \
                core._regime_float(spec["kernels"].get("small_per_step", 0), 1.0, "x")
            self.assertAlmostEqual(got["ms"] - base["ms"], small_calls * (want - dev["kernel_min_us"]) / 1e3, places=3)


class Bench(unittest.TestCase):
    def test_run_attn_prefill_records_and_skips(self):
        b = mock.MagicMock()
        b.cuda = False
        b.time.return_value = (0.002, 10)
        shapes = [{"kind": "gqa", "q_heads": 32, "kv_heads": 8, "head_dim": 128, "flops_per_head_token": 512.0,
                   "label": "q"}, {"kind": "mla", "q_heads": 16, "kv_heads": 1, "head_dim": 576, "label": "m"}]
        recs = K.run_attn_prefill(b, shapes, [512, 2048], [0, 8192], 60.0)
        pts = [r for r in recs if r["type"] == "attn_prefill"]
        self.assertEqual([(r["family"], r["queries"], r["cached"], r["us"]) for r in pts],
                         [("attn_sdpa", 512, 0, 2000.0), ("attn_sdpa", 2048, 0, 2000.0),
                          ("attn_sdpa", 512, 8192, 2000.0)])
        # SDPA's score matrix (2048 x 10240 x 32 heads, FP32) exceeds a quarter of the CPU's assumed 4 GB: skipped
        self.assertIn("free memory", [r for r in recs if r["type"] == "bench_skipped"][0]["reason"])
        recs = K.run_attn_prefill(b, shapes[1:], [512], [0], 60.0)
        self.assertEqual([r["type"] for r in recs], ["bench_skipped"])


if __name__ == "__main__":
    unittest.main()
