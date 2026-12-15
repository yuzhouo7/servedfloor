"""Prefill prices a MoE layer from the device's moe_table only inside its measured range; decode is unchanged."""

import copy
import unittest

from servedfloor import core as sf


def _moe(model, dev, chunk, **kw):
    r = sf.prefill_step(model, dev, tp=8, ep=1, chunk=chunk)
    return sf.kernel_estimate(model, dev, r, tp=8, ep=1, batch=0, rows=1, **kw)["moe_ms_by_source"]


class PrefillMoeTable(unittest.TestCase):
    def setUp(self):
        self.m, self.dev = sf.Model("glm53"), sf.load_device("mi308x")

    def test_inside_the_measured_range_is_measured(self):
        for chunk in (300, 4344, 8192):
            self.assertEqual(list(_moe(self.m, self.dev, chunk, tables=False, moe_measured_only=True)), ["measured"])

    def test_beyond_the_range_is_analytical_not_extrapolated(self):
        self.assertEqual(list(_moe(self.m, self.dev, 16384, tables=False, moe_measured_only=True)), ["analytical"])
        self.assertEqual(list(_moe(self.m, self.dev, 16384)), ["extrapolated"])  # decode-style lookup would extrapolate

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


if __name__ == "__main__":
    unittest.main()
