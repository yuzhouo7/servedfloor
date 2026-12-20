"""servedfloor throughput: closed-loop model, calibration tiers and the held-out validation cases."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import servedfloor as sf
from servedfloor import throughput as tq

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "examples" / "validation"
DEV = sf.load_device("mi308x")
STEPFIT = [CASES / f"glm53-hot8k-b{b}-stepfit.json" for b in (1, 4, 8)]


def glm_workload(**kw):
    args = dict(tp=8, ep=1, rows=6, input_len=8192, cached=0, output=1024)
    return tq.Workload(sf.Model("glm53"), DEV, **(args | kw))


class ClosedLoop(unittest.TestCase):
    def test_c1_is_prefill_plus_decode(self):
        r = tq._closed_loop(t_dec=30.0, t_mix=900.0, chunks=1, c=1, output=1001, yld=5.0)
        self.assertAlmostEqual(r["engine_ms_per_request"], 900 + 200 * 30)
        self.assertAlmostEqual(r["tpot_ms"]["decode_only"], r["tpot_ms"]["interleaved"])

    def test_prefill_heavy_has_no_pure_decode_steps(self):
        r = tq._closed_loop(t_dec=30.0, t_mix=900.0, chunks=4, c=8, output=101, yld=5.0)
        self.assertEqual(r["decode_steps"], 0.0)
        self.assertAlmostEqual(r["prefill_share"], 1.0)

    def test_ratio_interpolates_and_holds_outside(self):
        k = {1: 1.1, 4: 0.95, 8: 1.05}
        self.assertAlmostEqual(tq.ratio_at(k, 6)[0], 1.0)
        self.assertEqual(tq.ratio_at(k, 16), (1.05, True))
        self.assertEqual(tq.ratio_at(k, 1), (1.1, False))


class Calibration(unittest.TestCase):
    def test_tiers(self):
        m = sf.Model("glm53")
        kw = dict(tp=8, ep=1, rows=6)
        self.assertEqual(tq.calibration(m, DEV, **kw)["tier"], "uncalibrated")
        cases = tq.load_cases(STEPFIT)
        self.assertEqual(tq.calibration(m, DEV, cases=cases, **kw)["tier"], "decode-calibrated")
        full = tq.calibration(m, DEV, cases=cases + tq.load_cases([CASES / "glm53-cold8k-prefill.json"]), **kw)
        self.assertEqual(full["tier"], "calibrated")
        self.assertAlmostEqual(full["k_dec"][1], 1.171, places=2)
        self.assertAlmostEqual(full["k_pf"], 1.641, places=2)

    def test_bench_cell_fits_one_ratio_and_reproduces_it(self):
        m, w = sf.Model("glm53"), glm_workload()
        cell = {"concurrency": 8, "input": 8192, "cached": 0, "output": 1024, "yield": 3.5, "output_tok_s": 300.0}
        cal = tq.calibration(m, DEV, tp=8, ep=1, rows=6, bench=[cell])
        self.assertEqual(cal["tier"], "bench-calibrated")
        self.assertAlmostEqual(tq.predict(w, cal, [8], 3.5)[0]["output_tok_s"]["point"], 300.0, delta=0.5)

    def test_prefill_ratio_alone_is_refused(self):
        with self.assertRaises(sf.ServedfloorError):
            tq.calibration(sf.Model("glm53"), DEV, tp=8, ep=1, rows=6, prefill_ratio=1.5)

    def test_other_model_is_refused(self):
        with self.assertRaises(sf.ServedfloorError):
            tq.calibration(sf.Model("ergo"), DEV, tp=8, ep=1, rows=6, cases=tq.load_cases(STEPFIT[:1]))

    def test_yield_bounds(self):
        w, cal = glm_workload(), tq.calibration(sf.Model("glm53"), DEV, tp=8, ep=1, rows=6)
        for bad in (0, 7):
            with self.assertRaises(sf.ServedfloorError):
                tq.predict(w, cal, [4], bad)
        with self.assertRaises(sf.ServedfloorError):
            tq.predict(w, cal, [4], 3.5, (5.0, 2.0))

    def test_bench_cell_without_prefill_cannot_fit_prefill_ratio(self):
        cases = tq.load_cases(STEPFIT)
        hot = {"concurrency": 8, "input": 8192, "cached": 7616, "output": 1024, "yield": 3.42, "output_tok_s": 479.2}
        cal = tq.calibration(sf.Model("glm53"), DEV, tp=8, ep=1, rows=6, cases=cases, bench=[hot])
        self.assertEqual(cal["tier"], "decode-calibrated")
        self.assertTrue(any("not used" in x for x in cal["warnings"]))

    def test_scenario_mismatch_is_refused(self):
        with self.assertRaises(sf.ServedfloorError):
            tq.calibration(sf.Model("dsv41", "bf16_attention"), DEV, tp=4, ep=4, rows=6,
                           cases=tq.load_cases([CASES / "dsv41-hot50k-b8-fp8attn.json"]))

    def test_prefill_bound_is_flagged(self):
        w = glm_workload(input_len=131072, output=64)
        cal = tq.calibration(sf.Model("glm53"), DEV, tp=8, ep=1, rows=6, cases=tq.load_cases(STEPFIT))
        self.assertTrue(any("prefill-bound" in x for x in tq.predict(w, cal, [8], 3.5)[0]["warnings"]))

    def test_uncalibrated_has_no_interval(self):
        r = tq.predict(glm_workload(), tq.calibration(sf.Model("glm53"), DEV, tp=8, ep=1, rows=6), [4], 3.5)[0]
        self.assertIsNone(r["output_tok_s"]["low"])
        self.assertEqual(r["output_tok_s"]["point"], r["at_estimate_tok_s"])


class HeldOut(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = sf.validate_cases(sorted(CASES.glob("*.json")), DEV)

    def test_error_within_the_documented_band(self):
        s = self.res["throughput_summary"]
        self.assertEqual(s["cells"], 40)
        self.assertLess(s["median_abs_error"], 0.05)
        self.assertLess(s["max_abs_error"], 0.15)
        self.assertEqual(s["within_band"], s["cells"])
        self.assertGreater(s["at_estimate_median_abs_error"], 0.2)  # calibration is what makes it a prediction
        d = s["decode_only"]
        self.assertLess(d["max_error"], 1 / 0.70 - 1)
        self.assertGreater(d["min_error"], 1 / 1.20 - 1)

    def test_calibration_cells_are_not_scored(self):
        dsv = next(t for t in self.res["throughput"] if t["case"] == "dsv41-tput-8k-50k-100k-c8")
        self.assertEqual({c["cell"] for c in dsv["cells"]}, {"hot50k-c8", "hot100k-c8"})

    def test_case_cannot_calibrate_from_itself(self):
        case = json.loads((CASES / "glm53-tput-8k1k-b.json").read_text(encoding="utf-8"))
        case["calibrate_from"].append("glm53-tput-8k1k-b")
        with self.assertRaises(sf.ServedfloorError):
            tq.validate_throughput(CASES / "glm53-tput-8k1k-b.json", case, DEV, {})


class Cli(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "servedfloor", "throughput", "--model", "glm53", "--device",
                               "mi308x", "--tp", "8", "--rows", "6", "--input", "8192", "--output", "1024", *args],
                              capture_output=True, text=True, encoding="utf-8", cwd=ROOT,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"})

    def test_bad_ratios_and_bench_refused(self):
        m = sf.Model("glm53")
        for kw in ({"decode_ratio": {8: 0.0}}, {"decode_ratio": {8: -1.0}}, {"decode_ratio": {0: 1.0}},
                   {"decode_ratio": {8: float("nan")}}, {"decode_ratio": {8: 1.0}, "prefill_ratio": 0.0},
                   {"decode_ratio": {8: 1.0}, "prefill_ratio": float("inf")}):
            with self.assertRaises(sf.ServedfloorError, msg=kw):
                tq.calibration(m, DEV, tp=8, ep=1, rows=6, **kw)
        with self.assertRaises(sf.ServedfloorError):
            tq.parse_bench("c=8,input=8192,output=1024,yield=3.5,tok_s=300,c=4")

    def test_repeated_bench_flags_accumulate_and_same_shape_is_refused(self):
        spec = "c=8,input=8192,cached=0,output=1024,yield=3.5,tok_s={}"
        r = self.run_cli("--concurrency", "8", "--yield", "3.5", "--bench", spec.format(300), "--bench", spec.format(310))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("two cells describe the same shape", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        other = "c=4,input=8192,cached=0,output=1024,yield=3.5,tok_s=230"
        r = self.run_cli("--concurrency", "8", "--yield", "3.5", "--bench", spec.format(300), "--bench", other)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertRegex(r.stdout, r"bench -> one ratio +C8 in 8192 cached 0 +ratio \d\.\d{3}")  # the first cell fits
        self.assertIn("benchmark cell C4 in 8192 cached 0 not used", r.stdout)
        self.assertIn("not a confidence interval", r.stdout)

    def test_check_scores_a_throughput_case(self):
        r = subprocess.run([sys.executable, "-m", "servedfloor", "check", "--device", "mi308x",
                            str(CASES / "glm53-tput-8k1k-a.json")], capture_output=True, encoding="utf-8",
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"}, cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("throughput cases:", r.stdout)
        self.assertIn("glm53-tput-8k1k-a", r.stdout)
        with tempfile.TemporaryDirectory() as d:  # unrelated broken JSON next to the case is not read
            case = json.loads((CASES / "glm53-tput-8k1k-a.json").read_text(encoding="utf-8"))
            for n in case["calibrate_from"]:
                shutil.copy(CASES / f"{n}.json", d)
            shutil.copy(CASES / "glm53-tput-8k1k-a.json", d)
            (Path(d) / "notes.json").write_bytes(b"\xff{not json")
            r = subprocess.run([sys.executable, "-m", "servedfloor", "check", "--device", "mi308x",
                                str(Path(d) / "glm53-tput-8k1k-a.json")], capture_output=True, encoding="utf-8",
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"}, cwd=ROOT)
            self.assertEqual(r.returncode, 0, r.stderr)
            (Path(d) / f"{case['calibrate_from'][0]}.json").write_text("{broken", encoding="utf-8")
            r = subprocess.run([sys.executable, "-m", "servedfloor", "check", "--device", "mi308x",
                                str(Path(d) / "glm53-tput-8k1k-a.json")], capture_output=True, encoding="utf-8",
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"}, cwd=ROOT)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("is not readable JSON", r.stderr)
            self.assertNotIn("Traceback", r.stderr)

    def test_yield_required_with_draft_rows(self):
        r = self.run_cli("--concurrency", "4")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--yield is required", r.stderr)

    def test_calibrated_run_and_json(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "t.json"
            r = self.run_cli("--concurrency", "1", "8", "--yield", "3.5", "--calibrate", *map(str, STEPFIT),
                             str(CASES / "glm53-cold8k-prefill.json"), "--json", str(out))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("calibration: calibrated", r.stdout)
            res = json.loads(out.read_text(encoding="utf-8"))["results"]
        c8 = res[1]["output_tok_s"]
        self.assertAlmostEqual(c8["low"] / c8["point"], 0.85, places=6)
        self.assertTrue(250 < c8["point"] < 350)  # measured 298-315 tok/s at yield 3.4-3.5
        self.assertIn("[0.85P, 1.15P]", r.stdout)

    def test_uncalibrated_range_and_signed_summary_match_backtest(self):
        import contextlib
        import io
        v = sf.validate_cases(sorted(CASES.glob("*.json")), DEV)
        s = v["throughput_summary"]
        cells = [c for r in v["throughput"] for c in r["cells"]]
        ratios = [c["measured_tok_s"] / c["at_estimate_tok_s"] for c in cells]
        expected_range = f"{min(ratios):.2f}-{max(ratios):.2f}x"
        r = self.run_cli("--concurrency", "4", "--yield", "3.5")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("calibrated_profile:", r.stdout)
        self.assertNotIn(expected_range, r.stdout)
        self.assertEqual(s["positive_errors"], sum(c["error"] > 0 for c in cells))
        self.assertAlmostEqual(s["mean_error"], sum(c["error"] for c in cells) / len(cells), places=9)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            tq.print_throughput_validation(v["throughput"])
        val_out = buf.getvalue()
        self.assertIn(f"signed median {s['median_error']:+.1%}, mean {s['mean_error']:+.1%}, "
                      f"{s['positive_errors']}/{s['cells']} positive", val_out)
        rc = self.run_cli("--concurrency", "4", "--yield", "3.5",
                          "--decode-ratio", "4:1.0", "--prefill-ratio", "1.0")
        self.assertEqual(rc.returncode, 0, rc.stderr)
        self.assertIn(f"{s['positive_errors']}/{s['cells']} positive, signed median {s['median_error']:+.1%}, "
                      f"mean {s['mean_error']:+.1%}", rc.stdout)


if __name__ == "__main__":
    unittest.main()
