"""Prefill prices a MoE layer from the device's moe_table only inside its measured range; decode is unchanged."""

import contextlib
import copy
import io
import unittest

from servedfloor import core as sf


def _moe(model, dev, chunk, **kw):
    r = sf.prefill_step(model, dev, tp=8, ep=1, chunk=chunk)
    return sf.kernel_estimate(model, dev, r, tp=8, ep=1, batch=0, rows=1, **kw)["moe_ms_by_source"]


class PrefillMoeTable(unittest.TestCase):
    def setUp(self):
        self.m, self.dev = sf.Model("glm53"), sf.load_device("mi308x")

    def test_inside_the_measured_range_is_measured(self):
        for chunk in (300, 4344, 8192, 16384):
            self.assertEqual(list(_moe(self.m, self.dev, chunk, tables=False, moe_measured_only=True)), ["measured"])

    def test_an_8k_chunk_stays_measured_with_decode_rows_in_the_step(self):
        # 8,192 + 7 x 6 tokens: a table ending at T=8192 priced this step by the formula and the chunk alone by the table.
        us = {}
        for b in (0, 7):
            r = sf.prefill_step(self.m, self.dev, tp=8, ep=1, chunk=8192, decode_batch=b, decode_rows=6)
            k = sf.kernel_estimate(self.m, self.dev, r, tp=8, ep=1, batch=b, rows=6, tables=False, moe_measured_only=True)
            self.assertEqual(list(k["moe_ms_by_source"]), ["measured"])
            us[b] = k["classes"]["moe"]["ms"]
        self.assertAlmostEqual(us[7] / us[0], 1.0, delta=0.01)

    def test_beyond_the_range_is_analytical_not_extrapolated(self):
        self.assertEqual(list(_moe(self.m, self.dev, 32768, tables=False, moe_measured_only=True)), ["analytical"])
        self.assertEqual(list(_moe(self.m, self.dev, 32768)), ["extrapolated"])  # decode-style lookup would extrapolate

    def test_off_by_default_with_tables_off(self):
        self.assertEqual(list(_moe(self.m, self.dev, 8192, tables=False)), ["analytical"])

    def test_prefill_run_uses_it_and_a_table_without_large_m_rows_does_not(self):
        ms = sf.prefill_run(self.m, self.dev, tp=8, ep=1, new=8192, chunk=8192)["steps"][0]["classes"]["moe"]["ms"]
        dev = copy.deepcopy(self.dev)
        dev["moe_table"]["moe_aiter_fp8"] = [r for r in dev["moe_table"]["moe_aiter_fp8"] if r[0] <= 192]
        ms_small = sf.prefill_run(self.m, dev, tp=8, ep=1, new=8192, chunk=8192)["steps"][0]["classes"]["moe"]["ms"]
        # 75 target layers at the measured 3,618.55 us per T=8192 layer (the MTP layer is booked under draft)
        self.assertAlmostEqual(ms, 75 * 3.61855, delta=0.5)
        self.assertGreater(ms_small, ms)  # the analytical value it falls back to

    def test_prefill_prints_where_moe_comes_from(self):
        for chunk, want in ((8192, "measured table"), (32768, "formula (no table covers this step)")):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                sf.main(["prefill", "--model", "glm53", "--device", "mi308x", "--tp", "8", "--chunk", str(chunk), "--new", str(chunk)])
            self.assertIn(f"priced from (ms): {want}", out.getvalue())


class DeepSeekEp4Table(unittest.TestCase):
    def setUp(self):
        self.m, self.dev = sf.Model("dsv41"), sf.load_device("mi308x")

    def test_decode_and_prefill_are_measured_for_target_and_draft(self):
        r = sf.decode_step(self.m, self.dev, tp=4, ep=4, batch=8, rows=6, ctx=8192)
        k = sf.kernel_estimate(self.m, self.dev, r, tp=4, ep=4, batch=8, rows=6)
        self.assertEqual(list(k["moe_ms_by_source"]), ["measured"])
        r = sf.prefill_step(self.m, self.dev, tp=4, ep=4, chunk=8192)
        k = sf.kernel_estimate(self.m, self.dev, r, tp=4, ep=4, batch=0, rows=1, tables=False, moe_measured_only=True)
        self.assertEqual(list(k["moe_ms_by_source"]), ["measured"])

    def test_8k_chunk_is_the_t2048_point(self):
        # Uniform routing at EP4: 8,192 tokens x top-6 / 4 ranks = 12,288 pairs on a rank = the table's T=2048 row.
        ms = sf.prefill_run(self.m, self.dev, tp=4, ep=4, new=8192, chunk=8192)["steps"][0]["classes"]["moe"]["ms"]
        self.assertAlmostEqual(ms, 40 * 5.46253, delta=0.5)

    def test_target_and_draft_curves_stay_apart(self):
        t = [r for r in self.dev["moe_table"]["moe_aiter_fp8"] if r[3] == 2304]
        self.assertEqual({(r[2], r[1]) for r in t}, {(96, 6), (32, 3)})


if __name__ == "__main__":
    unittest.main()
