import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "examples" / "prereg" / "baselines"


def _mod():
    spec = importlib.util.spec_from_file_location("prereg_baselines", DIR / "baselines.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PreregBaselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = _mod().compare(ROOT)

    def test_snapshot_matches_bundled_measurements(self):
        snap = json.loads((DIR / "insample-4a8c669.json").read_text(encoding="utf-8"))["rows"]
        self.assertEqual(len(snap), 16)
        for row in snap:
            case = json.loads((ROOT / "examples" / "validation" / f"{row['case']}.json").read_text(encoding="utf-8"))
            meas = case.get("measured_step_ms") or 1000.0 * case["measured_ttft_s"]
            self.assertAlmostEqual(meas / row["measured_ms"], 1.0, places=9, msg=row["case"])

    def test_servedfloor_column_is_the_frozen_prereg_score(self):
        m = self.res["methods"]["servedfloor"]
        self.assertEqual(m["n"], 15)
        self.assertAlmostEqual(m["med_abs"], 0.146, delta=0.0005)
        self.assertAlmostEqual(m["max_abs"], 0.351, delta=0.0005)
        self.assertEqual((m["le10"], m["gt20"]), (6, 5))

    def test_headline_comparison(self):
        m, best = self.res["methods"], self.res["best_baseline"]
        self.assertEqual(best["all"], "roofline affine(device, phase)")
        self.assertLess(m[best["all"]]["med_abs"], m["servedfloor"]["med_abs"])
        for dev in ("a30", "mi308x"):
            self.assertGreater(m[best[dev]][dev]["med_abs"], m["servedfloor"][dev]["med_abs"], dev)
        self.assertGreater(m[best["mi308x"]]["mi308x"]["med_abs"], 1.5 * m["servedfloor"]["mi308x"]["med_abs"])

    def test_every_cell_has_every_method(self):
        for c in self.res["cells"]:
            self.assertEqual(set(c["errors"]), set(_mod().METHODS))


if __name__ == "__main__":
    unittest.main()
