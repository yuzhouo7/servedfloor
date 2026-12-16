"""Collector robustness (incremental records, fair time budget, one shuffle) and table / CLI behaviours: no torch needed."""

import contextlib
import io
import json
import tempfile
import time
import unittest
import warnings
from pathlib import Path
from unittest import mock

from servedfloor import core
from servedfloor import kernelbench as K
from tests.test_core import TINY_SPEC, _dev_with_tables, tiny_inventory


class FakeBench:
    cuda = False
    dev = "cpu"
    torch = mock.MagicMock()

    def sync(self):
        pass

    def time(self, fn):
        fn()
        return 1e-5, None


def _shape(label="s", experts=8, n=64):
    return {"experts": experts, "top_k": 2, "n": n, "k": 128, "label": label}


class Collector(unittest.TestCase):
    def setUp(self):
        for name, val in (("routing", lambda b, t, e, k: (None, None, None, 3)),
                          ("_moe_weights", lambda b, s, f: (1, 2, None, None)),
                          ("_free_bytes", lambda b: 1e15)):
            p = mock.patch.object(K, name, val)
            p.start()
            self.addCleanup(p.stop)

    def _impls(self, fail_on=None, calls=None):
        def build(shape, x, lg, ids, w, w1, w2, s1, s2):
            if fail_on and shape["label"] == fail_on:
                raise MemoryError("boom")
            return lambda: calls.append(shape["label"]) if calls is not None else None
        return [("moe_a", "bf16", build), ("moe_b", "bf16", build)]

    def test_records_are_emitted_as_produced_and_a_failing_unit_does_not_stop_the_rest(self):
        got = []
        with mock.patch.object(K, "moe_impls", lambda b, *_: self._impls("bad")), \
                mock.patch.object(K, "_skipped", K._skipped):
            def emit(r):
                got.append(r)
            recs = K.run_moe(FakeBench(), [_shape("bad"), _shape("good")], [1, 2], 60.0, emit=emit)
        self.assertEqual(got, recs)  # every record went through emit, in order
        self.assertEqual({r["label"] for r in recs if r["type"] == "moe"}, {"good"})
        self.assertTrue(any(r["type"] == "bench_skipped" and "probe failed" in r["reason"] for r in recs))
        self.assertEqual(sum(r["type"] == "moe" for r in recs), 4)  # 2 impls x 2 tokens on the good shape

    def test_unit_exception_is_recorded_and_next_unit_runs(self):
        def build(shape, *a):
            return lambda: None
        with mock.patch.object(K, "moe_impls", lambda b, *_: [("moe_a", "bf16", build)]), \
                mock.patch.object(K, "_moe_weights", side_effect=[RuntimeError("x"), (1, 2, None, None)]):
            recs = K.run_moe(FakeBench(), [_shape("a"), _shape("b")], [1], 60.0)
        self.assertEqual([r["type"] for r in recs], ["bench_skipped", "moe"])

    def test_each_shape_gets_a_fair_share_of_the_cap(self):
        slow = lambda shape, *a: (lambda: time.sleep(0.02))  # noqa: E731
        fb = FakeBench()
        fb.time = lambda fn: (fn(), (0.02, None))[1]
        with mock.patch.object(K, "moe_impls", lambda b, *_: [("moe_a", "bf16", slow)]):
            # 6 shapes, 0.6 s: the first shape alone could take all of it with 40 token counts at 20 ms
            recs = K.run_moe(fb, [_shape(str(i), n=64 + i) for i in range(6)], list(range(1, 41)), 0.6)
        measured = {r["label"] for r in recs if r["type"] == "moe"}
        self.assertEqual(measured, {str(i) for i in range(6)})  # nobody starved
        first = sum(r["type"] == "moe" and r["label"] == "0" for r in recs)
        self.assertLess(first, 20)

    def test_budget_rolls_unused_time_forward(self):
        b = K._Budget(10.0, 4)
        d1 = b.unit() - time.perf_counter()
        d2 = b.unit() - time.perf_counter()
        self.assertAlmostEqual(d1, 2.5, delta=0.1)
        self.assertAlmostEqual(d2, 10 / 3, delta=0.1)  # the first unit used no time: its share rolls forward

    def test_aiter_shuffle_once_per_shape_not_per_token_count(self):
        shuffles = []
        fake_shuffle = lambda w, layout=None: shuffles.append(w) or w  # noqa: E731
        mods = {"aiter": mock.MagicMock(), "aiter.ops": mock.MagicMock(),
                "aiter.ops.shuffle": mock.MagicMock(shuffle_weight=fake_shuffle)}
        build = lambda shape, *a: (lambda: None)  # noqa: E731
        with mock.patch.dict("sys.modules", mods), \
                mock.patch.object(K, "moe_impls", lambda b, *_: [("moe_aiter_fp8", "fp8", build)]):
            K.run_moe(FakeBench(), [_shape()], [1, 6, 24, 48], 60.0)
        self.assertEqual(len(shuffles), 2)  # w1 and w2, once

class Weights(unittest.TestCase):
    def test_weights_are_never_float32_whole_tensors(self):
        calls = []

        class T:  # records every allocation's dtype and element count
            float32, bfloat16, float8 = "f32", "bf16", "f8"

            def empty(self, *shape, device=None, dtype=None):
                calls.append((dtype, shape))
                return mock.MagicMock()

            def ones(self, *shape, device=None, dtype=None):
                return mock.MagicMock()
        fb = FakeBench()
        fb.torch = T()
        fb.fp8 = lambda: "f8"
        K._moe_weights(fb, {"experts": 384, "n": 2304, "k": 7168}, "fp8")
        big = [(d, s) for d, s in calls if d == "f32"]
        self.assertEqual(big, [])
        # the staging slices stay well below one expert-count-wide tensor
        staged = [s for d, s in calls if d == "bf16"]
        self.assertTrue(staged and all(s[0] < 384 for s in staged))


class Tables(unittest.TestCase):
    def test_moe_lookup_keys_on_experts_and_top_k(self):
        dev = _dev_with_tables()
        fam = "moe_aiter_fp8"
        rows = dev["moe_table"][fam]
        # a second curve: 128 experts / top-3, twice as slow per pair
        draft = [[r[0], 3, 128, r[3], r[4], core.expert_touch(128, 3, r[0]), r[6] * 2] for r in rows if r[2] == 256]
        dev["moe_table"][fam] = rows + draft
        a = core.moe_us(dev, fam, 6 * 8, core.expert_touch(256, 8, 6), 256, 6144, 256, 8)
        b = core.moe_us(dev, fam, 6 * 3, core.expert_touch(128, 3, 6), 256, 6144, 128, 3)
        self.assertEqual(a[1], "measured")
        self.assertEqual(b[1], "measured")
        self.assertNotAlmostEqual(a[0], b[0], delta=0.1 * a[0])  # different curves, not merged
        # an expert count the table never saw cannot be called measured
        c = core.moe_us(dev, fam, 6 * 6, core.expert_touch(384, 6, 6), 256, 6144, 384, 6)
        self.assertEqual(c[1], "nearest-shape")
        # without experts / top_k the old behaviour (all rows) is kept
        self.assertEqual(core.moe_us(dev, fam, 6 * 8, core.expert_touch(256, 8, 6), 256, 6144)[1], "measured")

    def test_dsv41_spec_names_the_moe_family_and_target_draft_use_their_own_expert_counts(self):
        m = core.Model("dsv41")
        self.assertEqual(m.spec["kernels"]["moe_family"], "moe_aiter_fp8")
        self.assertEqual((m.expert_cfg("target")["num_experts"], m.expert_cfg("draft")["num_experts"]), (384, 128))

    def test_ep4_kernel_estimate_looks_up_local_expert_count_not_ep1_unsharded(self):
        m = core.Model("dsv41", "fp8_attention_mono")
        dev_ep1 = core.load_device("mi308x")
        fam = "moe_aiter_fp8"
        # Populate only unsharded EP1 (E=384) rows: EP4 must NOT treat them as "measured"
        dev_ep1["moe_table"] = {
            fam: [[t, 6, 384, 2304, 5120, core.expert_touch(384, 6, t), 400.0 * t] for t in (1, 6, 24, 48, 96)]
        }
        res = core.decode_step(m, dev_ep1, tp=4, ep=4, batch=8, ctx=8192, rows=6)
        st_ep1 = core.kernel_estimate(m, dev_ep1, res, tp=4, ep=4, batch=8, rows=6)
        self.assertNotIn("measured", st_ep1["moe_ms_by_source"])
        self.assertIn("nearest-shape", st_ep1["moe_ms_by_source"])

        # Populate true EP4 local-expert (E=96 target, E=32 draft) rows: EP4 matches as "measured"
        dev_ep4 = core.load_device("mi308x")
        rows = []
        for e_loc, tk in ((96, 6), (32, 3)):
            for t in (1, 2, 6, 12, 24, 48):
                d = core.expert_touch(e_loc, tk, t)
                rows.append([t, tk, e_loc, 2304, 5120, d, core._moe_sol_us(dev_ep4, fam, t * tk, d, 2304, 5120) / 0.6])
        dev_ep4["moe_table"] = {fam: rows}
        st_ep4 = core.kernel_estimate(m, dev_ep4, res, tp=4, ep=4, batch=8, rows=6)
        self.assertIn("measured", st_ep4["moe_ms_by_source"])
        self.assertNotIn("nearest-shape", st_ep4["moe_ms_by_source"])


class Cli(unittest.TestCase):
    def _case(self, d, device=None):
        case = json.loads(next(Path(__file__).resolve().parents[1].joinpath("examples/validation").glob("dsv41-8k-b1*.json")).read_text(encoding="utf-8"))
        if device:
            case["device"] = device
        p = Path(d) / "c.json"
        p.write_text(json.dumps(case), encoding="utf-8")
        return p

    def test_check_uses_the_case_device_and_warns_on_a_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._case(d, "mi308x")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                core.main(["check", str(p)])  # no --device: the case's own
            self.assertEqual(err.getvalue(), "")
            p2 = self._case(d, "a30")
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                core.main(["check", str(p2), "--device", "mi308x"])
            self.assertIn("names device 'a30'", err.getvalue())

    def test_unmatched_fold_pattern_warns(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "t.toml").write_text(TINY_SPEC + '\n[scenarios.x.fold]\ntarget = [\'nothing\\.matches\\.this\']\n', encoding="utf-8")
            (d / "tiny.inventory.json").write_text(json.dumps(tiny_inventory()), encoding="utf-8")
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                core.Model(d / "t.toml", "x")
            self.assertTrue(any("matches no tensor group" in str(x.message) for x in w))

    def test_decode_prints_where_moe_and_attention_come_from(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            core.main(["decode", "--model", "dsv41", "--device", "mi308x", "--tp", "4", "--ep", "4", "--rows", "6",
                       "--batch", "1"])
        self.assertIn("moe priced from: measured table (measured)", out.getvalue())
        self.assertIn("attention priced from: analytical", out.getvalue())


if __name__ == "__main__":
    unittest.main()
