"""Tests for evidence cards/gen_docs, error/band coordinate unity, bias, quantiles, repeatability,
LOSO, sealed evaluation, prereg freeze, error budget, regime-aware specs, and SERVEDFLOOR_CASES."""
from __future__ import annotations

import base64
import contextlib
import importlib.util
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import servedfloor as sf
from servedfloor import collect, constants, core
from servedfloor import throughput as tq

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "examples" / "validation"
MI308X = sf.load_device("mi308x")
A30 = sf.load_device("a30")


def _load(name: str, rel: str):
    p = ROOT / rel
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CoordinateBiasQuantilesRepeatability(unittest.TestCase):
    def test_error_in_band_matches_rate_band_exactly(self):
        band = (0.15, 0.15)
        elo, ehi = tq.band_error_bounds(band)
        self.assertAlmostEqual(elo, 1.0 / 1.15 - 1.0, places=15)
        self.assertAlmostEqual(ehi, 1.0 / 0.85 - 1.0, places=15)
        self.assertAlmostEqual(ehi, 0.17647058823529416, places=15)
        # +17.4% is inside ±15% rate band; +17.7% is outside.
        self.assertTrue(tq.error_in_band(0.174, band))
        self.assertFalse(tq.error_in_band(0.177, band))
        self.assertTrue(tq.error_in_band(-0.1304, band))
        self.assertFalse(tq.error_in_band(-0.131, band))
        # Exact boundary equality against rate-space M in [0.85P, 1.15P]
        for p in (93.0, 227.78, 300.0, 299.0):
            self.assertTrue(tq.error_in_band(tq.error_from_rates(p, 0.85 * p), band))
            self.assertTrue(tq.error_in_band(tq.error_from_rates(p, 1.15 * p), band))
            self.assertFalse(tq.error_in_band(tq.error_from_rates(p, 0.8499 * p), band))
            self.assertFalse(tq.error_in_band(tq.error_from_rates(p, 1.1501 * p), band))
        self.assertAlmostEqual(tq.log_error_from_rates(200.0, 100.0), math.log(2.0), places=15)
        with self.assertRaises(sf.ServedfloorError):
            tq.band_error_bounds((1.0, 0.1))
        with self.assertRaises(sf.ServedfloorError):
            tq.band_error_bounds((0.1, -1.0))
        with self.assertRaises(sf.ServedfloorError):
            tq.band_error_bounds((0.5, -0.6))  # inverted: 1 - 0.5 > 1 - 0.6

    def test_error_quantiles(self):
        self.assertEqual(tq.error_quantiles([]), {"n": 0})
        q1 = tq.error_quantiles([0.05])
        self.assertEqual((q1["n"], q1["min"], q1["p50"], q1["max"], q1["positive"]), (1, 0.05, 0.05, 0.05, 1))
        q = tq.error_quantiles([-0.10, -0.02, 0.0, 0.04, 0.08, 0.20])
        self.assertEqual(q["n"], 6)
        self.assertEqual(q["positive"], 3)
        self.assertAlmostEqual(q["p50"], 0.02, places=9)
        self.assertAlmostEqual(q["max_abs"], 0.20, places=9)
        self.assertGreater(q["p90_abs"], q["p50_abs"])

    def test_bias_adjustment_and_provenance_metadata(self):
        m = sf.Model("glm53")
        w = tq.Workload(m, MI308X, tp=8, ep=1, rows=6, input_len=8192, cached=0, output=1024)
        cal = tq.calibration(m, MI308X, tp=8, ep=1, rows=6, decode_ratio={4: 1.05}, prefill_ratio=1.65)
        raw = tq.predict(w, cal, [4], 3.5)[0]
        adj = tq.predict(w, cal, [4], 3.5, bias=0.05)[0]
        self.assertEqual(raw["output_tok_s"]["point"], adj["output_tok_s"]["point"])
        self.assertAlmostEqual(adj["output_tok_s_bias_adjusted"]["point"], raw["output_tok_s"]["point"] / 1.05, places=9)
        self.assertAlmostEqual(adj["output_tok_s_bias_adjusted"]["low"], raw["output_tok_s"]["low"] / 1.05, places=9)
        self.assertEqual(adj["bias"]["applied"], 0.05)
        self.assertEqual(raw["interval"]["type"], "empirical_backtest_envelope")
        self.assertEqual(raw["interval"]["n"], constants.BACKTEST_N)
        self.assertEqual(raw["interval"]["error_band"], list(tq.band_error_bounds(constants.BANDS["calibrated"])))
        self.assertIn("empirical_error_quantiles", raw["interval"])
        # Three tiers are populated when calibrated.
        self.assertIsNotNone(raw["tiers"]["uncalibrated_tok_s"])
        self.assertIsNotNone(raw["tiers"]["decode_calibrated_tok_s"])
        self.assertAlmostEqual(raw["tiers"]["calibrated_tok_s"], raw["output_tok_s"]["point"], places=9)
        for bad in (-1.0, -2.0, float("nan"), float("inf")):
            with self.assertRaises(sf.ServedfloorError):
                tq.predict(w, cal, [4], 3.5, bias=bad)

    def test_repeatability_propagation_and_yield_range_tpot_and_grid(self):
        m = sf.Model("glm53")
        w = tq.Workload(m, MI308X, tp=8, ep=1, rows=6, input_len=8192, cached=0, output=1024)
        cal1 = tq.calibration(m, MI308X, tp=8, ep=1, rows=6, decode_ratio={4: 1.0}, prefill_ratio=1.6)
        self.assertIsNotNone(cal1["repeatability"]["single_sample_warning"])
        self.assertFalse(cal1["repeatability"]["has_repeats"])

        cal3 = tq.calibration(m, MI308X, tp=8, ep=1, rows=6,
                              decode_ratio={4: [0.9, 1.0, 1.1]}, prefill_ratio=[1.5, 1.6, 1.7])
        self.assertIsNone(cal3["repeatability"]["single_sample_warning"])
        self.assertTrue(cal3["repeatability"]["has_repeats"])
        self.assertAlmostEqual(cal3["k_dec_repeats"][4]["spread"], 0.2, places=9)
        self.assertAlmostEqual(cal3["k_pf_repeats"]["spread"], 0.2, places=9)
        self.assertAlmostEqual(cal3["k_dec"][4], 1.0, places=9)

        r1 = tq.predict(w, cal1, [4], 3.5)[0]
        r3 = tq.predict(w, cal3, [4], 3.5)[0]
        self.assertAlmostEqual(r1["output_tok_s"]["point"], r3["output_tok_s"]["point"], places=9)
        self.assertLess(r3["output_tok_s"]["low"], r1["output_tok_s"]["low"])
        self.assertGreater(r3["output_tok_s"]["high"], r1["output_tok_s"]["high"])
        self.assertLess(r3["tpot_ms"]["decode_only"], r1["tpot_ms"]["decode_only"])
        self.assertGreater(r3["tpot_ms"]["interleaved"], r1["tpot_ms"]["interleaved"])
        self.assertIn("calibration_spread", r3)

        # --yield-range widens TPOT as well as tok/s, and populates by_yield.
        ry = tq.predict(w, cal1, [4], 3.5, yield_range=(2.5, 4.5))[0]
        self.assertLess(ry["tpot_ms"]["decode_only"], r1["tpot_ms"]["decode_only"])
        self.assertGreater(ry["tpot_ms"]["interleaved"], r1["tpot_ms"]["interleaved"])
        self.assertEqual([e["yield"] for e in ry["by_yield"]], [2.5, 3.5, 4.5])

        # Explicit yield_grid + CLI repeated flags + --bias + calibration cost + tiers.
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "out.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = core.main([
                    "throughput", "--model", "glm53", "--device", "mi308x", "--tp", "8", "--rows", "6",
                    "--concurrency", "4", "--input", "8192", "--output", "1024", "--yield", "3.5",
                    "--decode-ratio", "4:0.9", "4:1.1", "--prefill-ratio", "1.5", "--prefill-ratio", "1.7",
                    "--bias", "0.05", "--yield-grid", "2.0", "3.5", "5.0", "--json", str(out_p),
                ])
            self.assertEqual(rc, 0)
            txt = buf.getvalue()
            self.assertIn("calibration cost: 4 measurement(s) -> 1 cell(s)", txt)
            self.assertIn("repeatability spread (propagated):", txt)
            self.assertIn("tiers (point tok/s, zero-shot | decode-only | calibrated):", txt)
            self.assertIn("bias-adj", txt)
            self.assertIn("by yield", txt)
            doc = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual([e["yield"] for e in doc["results"][0]["by_yield"]], [2.0, 3.5, 5.0])
            self.assertEqual(doc["calibration_cost"]["measurements"], 4)

    def test_widened_interval_labels_and_empirical_tok_s(self):
        m = sf.Model("glm53")
        w = tq.Workload(m, MI308X, tp=8, ep=1, rows=6, input_len=8192, cached=0, output=1024)
        cal1 = tq.calibration(m, MI308X, tp=8, ep=1, rows=6, decode_ratio={4: 1.0}, prefill_ratio=1.6)
        cal_eq = tq.calibration(m, MI308X, tp=8, ep=1, rows=6, decode_ratio={4: [1.0, 1.0]}, prefill_ratio=[1.6, 1.6])
        cal_sp = tq.calibration(m, MI308X, tp=8, ep=1, rows=6, decode_ratio={4: [0.9, 1.1]}, prefill_ratio=[1.5, 1.7])

        def render(cal, **kw):
            rows = tq.predict(w, cal, [4], 3.5, **kw)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                tq.print_prediction(w, cal, rows)
            return rows[0], buf.getvalue()

        rq = constants.BACKTEST_RATE_REL_QUANTILES
        r_plain, t_plain = render(cal1)
        p = r_plain["output_tok_s"]["point"]
        self.assertAlmostEqual(r_plain["output_tok_s"]["low"], 0.85 * p, places=9)
        self.assertAlmostEqual(r_plain["output_tok_s"]["high"], 1.15 * p, places=9)
        self.assertNotIn("widened_by", r_plain["interval"])
        self.assertEqual(r_plain["interval"]["empirical_p10_p90_tok_s"], [p * (1.0 + rq["p10"]), p * (1.0 + rq["p90"])])
        self.assertEqual(r_plain["interval"]["empirical_minmax_tok_s"], [p * (1.0 + rq["min"]), p * (1.0 + rq["max"])])
        self.assertIn("output tok/s (±15%)", t_plain)
        self.assertIn("[0.85P, 1.15P] around point P", t_plain)
        self.assertIn(f"P10..P90 [{1 + rq['p10']:.2f}P, {1 + rq['p90']:.2f}P]", t_plain)
        self.assertIn(f"min..max [{1 + rq['min']:.2f}P, {1 + rq['max']:.2f}P]", t_plain)

        # Zero-spread repeats and degenerate yield_range do not mark the interval as widened.
        r_eq, t_eq = render(cal_eq, yield_range=(3.5, 3.5))
        self.assertNotIn("widened_by", r_eq["interval"])
        self.assertIn("output tok/s (±15%)", t_eq)
        self.assertNotIn("widened", t_eq)

        # Widened by calibration spread only.
        r_sp, t_sp = render(cal_sp, bias=0.05)
        self.assertEqual(r_sp["interval"]["widened_by"], ["calibration_spread"])
        self.assertIn("output tok/s (±15%, widened)", t_sp)
        self.assertNotIn("output tok/s (±15%)", t_sp)
        self.assertNotIn("[0.85P, 1.15P] around point P", t_sp)
        self.assertIn("widened in the table above by calibration spread", t_sp)
        self.assertNotIn("and yield range", t_sp)
        self.assertEqual(r_sp["interval"]["empirical_p10_p90_tok_s"], [p * (1.0 + rq["p10"]), p * (1.0 + rq["p90"])])

        # Widened by yield range only.
        r_yr, t_yr = render(cal1, yield_range=(2.5, 4.5))
        self.assertEqual(r_yr["interval"]["widened_by"], ["yield_range"])
        self.assertIn("output tok/s (±15%, widened)", t_yr)
        self.assertIn("widened in the table above by yield range", t_yr)
        self.assertNotIn("calibration spread", t_yr)

        # Widened by both calibration spread and yield range (by_yield notes spread widening too).
        r_both, t_both = render(cal_sp, yield_range=(2.5, 4.5))
        self.assertEqual(r_both["interval"]["widened_by"], ["calibration_spread", "yield_range"])
        self.assertIn("widened in the table above by calibration spread and yield range", t_both)
        self.assertIn("by yield (output tok/s point [low-high], widened by calibration spread):", t_both)

        # Mixed widening names only the widened concurrency; external dicts without widened_by still get flagged.
        cal_mix = tq.calibration(m, MI308X, tp=8, ep=1, rows=6, decode_ratio={1: [0.9, 1.1], 8: 1.0}, prefill_ratio=1.6)
        rows_mix = tq.predict(w, cal_mix, [1, 8], 3.5)
        mbuf = io.StringIO()
        with contextlib.redirect_stdout(mbuf):
            tq.print_prediction(w, cal_mix, rows_mix)
        mtxt = mbuf.getvalue()
        self.assertIn("widened in the table above for C1 by calibration spread", mtxt)
        ext_row = json.loads(json.dumps(r_sp))
        ext_row["interval"].pop("widened_by", None)
        ebuf = io.StringIO()
        with contextlib.redirect_stdout(ebuf):
            tq.print_prediction(w, cal_sp, [ext_row])
        self.assertIn("output tok/s (±15%, widened)", ebuf.getvalue())

        # Non-calibrated tiers and prefill-bound rows omit calibrated empirical tok/s intervals.
        cal_dec = tq.calibration(m, MI308X, tp=8, ep=1, rows=6, decode_ratio={4: 1.0})
        self.assertNotIn("empirical_p10_p90_tok_s", tq.predict(w, cal_dec, [4], 3.5)[0]["interval"])
        w_pb = tq.Workload(m, MI308X, tp=8, ep=1, rows=6, input_len=65536, cached=0, output=8)
        r_pb = tq.predict(w_pb, cal_sp, [8], 3.5)[0]
        self.assertNotIn("empirical_p10_p90_tok_s", r_pb["interval"])
        self.assertNotIn("widened_by", r_pb["interval"])

    def test_calibration_override_prunes_sources_and_prefill_bound_validation(self):
        m = sf.Model("glm53")
        dec = json.loads((CASES / "glm53-hot8k-b1-stepfit.json").read_text(encoding="utf-8"))
        pf = json.loads((CASES / "glm53-cold8k-prefill.json").read_text(encoding="utf-8"))
        cal = tq.calibration(m, MI308X, tp=8, ep=1, rows=6,
                             cases=[("b1", dec), ("pf", pf)], decode_ratio={1: 1.5}, prefill_ratio=2.0)
        self.assertEqual(len(cal["sources"]), 2)
        self.assertEqual([s["case"] for s in cal["sources"]], ["--decode-ratio", "--prefill-ratio"])
        # Empty concurrency print does not crash.
        w = tq.Workload(m, MI308X, tp=8, ep=1, rows=6, input_len=8192, cached=0, output=1024)
        with contextlib.redirect_stdout(io.StringIO()):
            tq.print_prediction(w, cal, [])
        # Uncalibrated and decode-calibrated outputs include calibration cost, interval type/source/n, and bias.
        uncal = tq.calibration(m, MI308X, tp=8, ep=1, rows=6)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            tq.print_prediction(w, uncal, tq.predict(w, uncal, [1], 3.5))
        utxt = buf.getvalue()
        self.assertIn("calibration cost: 0 measurement(s) -> 1 cell(s)", utxt)
        self.assertIn("type=none", utxt)
        self.assertIn("bias=", utxt)
        dec_cal = tq.calibration(m, MI308X, tp=8, ep=1, rows=6, decode_ratio={1: 1.1})
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            tq.print_prediction(w, dec_cal, tq.predict(w, dec_cal, [1], 3.5))
        self.assertIn("tiers (point tok/s, zero-shot | decode-only | calibrated):", buf2.getvalue())
        self.assertIn("bias=", buf2.getvalue())
        # Prefill-bound cells have no interval and must NOT be counted as inside_band.
        pb_case = {
            "kind": "throughput", "model": "glm53",
            "layout": {"tp": 8, "ep": 1, "rows": 6, "chunk": 8192},
            "calibrate_from": ["b1", "pf"],
            "cells": [{"label": "pb", "concurrency": 8, "input": 65536, "cached": 0,
                       "output": 8, "yield": 3.5, "output_tok_s": 0.6}],
        }
        vt = tq.validate_throughput(Path("pb.json"), pb_case, MI308X, {"b1": dec, "pf": pf})
        self.assertIsNone(vt["cells"][0]["band"])
        self.assertIsNone(vt["cells"][0]["inside_band"])
        self.assertEqual(tq.throughput_summary([vt])["within_band"], 0)
        # yield_range straddling prefill-bound warns.
        we = tq.Workload(m, MI308X, tp=8, ep=1, rows=6, input_len=8192, cached=0, output=30, chunk=8192)
        re_row = tq.predict(we, cal, [8], 3.0, yield_range=(2.0, 6.0))[0]
        self.assertTrue(any("yield range" in x and "prefill-bound" in x for x in re_row["warnings"]))


class LosoAndSealedAndPrereg(unittest.TestCase):
    def test_loso_folds_and_no_session_leakage(self):
        loso = tq.loso_throughput(sorted(CASES.glob("*.json")), MI308X)
        ov = loso["overall"]
        self.assertEqual(ov["folds"], 6)
        self.assertEqual(ov["cells"], 38)
        self.assertEqual(ov["skipped_sessions"], 1)
        self.assertEqual(loso["skipped"][0]["session"], "dsv41-c8")
        by_s = {f["session"]: f for f in loso["folds"]}
        self.assertEqual(by_s["glm53-8k1k"]["cells"], 11)
        self.assertEqual(len(by_s["glm53-8k1k"]["arms"]), 2)
        self.assertEqual(len(by_s["glm53-c8-fixed-yield"]["arms"]), 2)

        # Mutating glm53-cold8k-prefill (tagged session=glm53-8k1k) and the held-out glm53-8k1k cells
        # must NOT move the glm53-8k1k fold's k_pf, train_bias, or train_asym_rate_band.
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td)
            for p in CASES.glob("*.json"):
                shutil.copy(p, dst / p.name)
            pf = dst / "glm53-cold8k-prefill.json"
            pfd = json.loads(pf.read_text(encoding="utf-8"))
            pfd["measured_ttft_s"] = 5.0
            pf.write_text(json.dumps(pfd), encoding="utf-8")
            a = dst / "glm53-tput-8k1k-a.json"
            ad = json.loads(a.read_text(encoding="utf-8"))
            ad["cells"][0]["output_tok_s"] *= 0.5
            a.write_text(json.dumps(ad), encoding="utf-8")
            loso2 = tq.loso_throughput(sorted(dst.glob("*.json")), MI308X)
            f1 = by_s["glm53-8k1k"]
            f2 = next(f for f in loso2["folds"] if f["session"] == "glm53-8k1k")
            self.assertAlmostEqual(f1["k_pf"], f2["k_pf"], places=12)
            self.assertAlmostEqual(f1["train_bias"], f2["train_bias"], places=12)
            self.assertEqual(f1["train_asym_rate_band"], f2["train_asym_rate_band"])
            # Meanwhile another fold (which trains on glm53-8k1k) DOES change its training band/bias.
            n1_a = by_s["glm53-c8-node1"]
            n1_b = next(f for f in loso2["folds"] if f["session"] == "glm53-c8-node1")
            self.assertNotEqual(n1_a["train_asym_rate_band"], n1_b["train_asym_rate_band"])

        # CLI --loso emits summary cleanly.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = core.main(["validate", "--device", "mi308x", "--loso"])
        self.assertEqual(rc, 0)
        self.assertIn("leave-one-session-out", buf.getvalue())
        self.assertIn("skipped dsv41-c8", buf.getvalue())

    def test_loso_edge_cases_and_by_arm_decode_isolation(self):
        dec = json.loads((CASES / "glm53-hot8k-b1-stepfit.json").read_text(encoding="utf-8"))
        pf = json.loads((CASES / "glm53-cold8k-prefill.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Empty train_cells / empty held-out scored cells -> skipped cleanly (no ValueError/KeyError).
            d1 = d / "d1"
            d1.mkdir()
            (d1 / "dec.json").write_text(json.dumps(dec), encoding="utf-8")
            (d1 / "pf.json").write_text(json.dumps(dict(pf, session="ext")), encoding="utf-8")
            s1 = {"kind": "throughput", "model": "glm53", "session": "s1",
                  "layout": {"tp": 8, "ep": 1, "rows": 6, "chunk": 8192},
                  "calibrate_from": ["dec", "pf"], "calibrate_cells": ["c1"],
                  "cells": [{"label": "c1", "concurrency": 1, "input": 8192, "cached": 0,
                             "output": 1024, "yield": 3.5, "output_tok_s": 95.0}]}
            s2 = {"kind": "throughput", "model": "glm53", "session": "s2",
                  "layout": {"tp": 8, "ep": 1, "rows": 6, "chunk": 8192},
                  "calibrate_from": ["dec", "pf"],
                  "cells": [{"label": "c2", "concurrency": 1, "input": 8192, "cached": 7000,
                             "output": 1024, "yield": 3.5, "output_tok_s": 105.0}]}
            (d1 / "s1.json").write_text(json.dumps(s1), encoding="utf-8")
            (d1 / "s2.json").write_text(json.dumps(s2), encoding="utf-8")
            r1 = tq.loso_throughput(sorted(d1.glob("*.json")), MI308X)
            self.assertEqual(len(r1["folds"]), 0)
            self.assertEqual(len(r1["skipped"]), 2)
            with contextlib.redirect_stdout(io.StringIO()):
                tq.print_loso_validation(r1)

            # sym_half >= 1.0 (extreme training cell M > 2P) must not crash band_error_bounds.
            d2 = d / "d2"
            d2.mkdir()
            (d2 / "dec.json").write_text(json.dumps(dec), encoding="utf-8")
            (d2 / "pf.json").write_text(json.dumps(dict(pf, session="ext")), encoding="utf-8")
            x1 = dict(s2, session="x1", cells=[{"label": "h1", "concurrency": 1, "input": 8192, "cached": 7000,
                                                "output": 1024, "yield": 3.5, "output_tok_s": 500.0}])
            x2 = dict(s2, session="x2")
            (d2 / "x1.json").write_text(json.dumps(x1), encoding="utf-8")
            (d2 / "x2.json").write_text(json.dumps(x2), encoding="utf-8")
            r2 = tq.loso_throughput(sorted(d2.glob("*.json")), MI308X)
            self.assertEqual(len(r2["folds"]), 2)

            # by_arm=True must exclude external decode cases tagged with the held-out arm's session.
            d3 = d / "d3"
            d3.mkdir()
            dec_a = dict(dec, session="shared_s", measured_step_ms=33.0)
            dec_b = dict(dec, session="other_s", measured_step_ms=33.0)
            (d3 / "dec_a.json").write_text(json.dumps(dec_a), encoding="utf-8")
            (d3 / "dec_b.json").write_text(json.dumps(dec_b), encoding="utf-8")
            (d3 / "pf.json").write_text(json.dumps(dict(pf, session="ext")), encoding="utf-8")
            (d3 / "a1.json").write_text(json.dumps(dict(s2, session="shared_s", calibrate_from=["dec_a", "dec_b", "pf"])), encoding="utf-8")
            (d3 / "a2.json").write_text(json.dumps(dict(s2, session="other_s", calibrate_from=["dec_a", "dec_b", "pf"])), encoding="utf-8")
            ra = next(f for f in tq.loso_throughput(sorted(d3.glob("*.json")), MI308X, by_arm=True)["folds"] if f["session"] == "a1")
            (d3 / "dec_a.json").write_text(json.dumps(dict(dec_a, measured_step_ms=99.0)), encoding="utf-8")
            rb = next(f for f in tq.loso_throughput(sorted(d3.glob("*.json")), MI308X, by_arm=True)["folds"] if f["session"] == "a1")
            self.assertAlmostEqual(ra["raw"]["p50"], rb["raw"]["p50"], places=12)

            # Malformed direct inputs raise ServedfloorError (not TypeError/KeyError).
            d4 = d / "d4"
            d4.mkdir()
            (d4 / "bad.json").write_text('{"kind":"throughput","model":"glm53","session":["x"],"layout":{"tp":8,"ep":1,"rows":1},"cells":[]}', encoding="utf-8")
            with self.assertRaises(sf.ServedfloorError):
                tq.loso_throughput(sorted(d4.glob("*.json")), MI308X)

    def test_eval_sealed_ledger_and_b64_and_traversal(self):
        script = ROOT / "scripts" / "eval_sealed.py"
        if not script.is_file():
            self.skipTest("scripts/eval_sealed.py not present")
        mod = _load("eval_sealed", "scripts/eval_sealed.py")
        case = json.loads((CASES / "glm53-tput-8k-50k-100k-c8-node1.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            sfile = d / "sealed.json"
            sfile.write_text(json.dumps(case), encoding="utf-8")
            ledger = d / "ledger.json"
            report = d / "report.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = mod.main(["--labels", str(sfile), "--release", "0.8.0", "--bias", "0.025",
                               "--ledger", str(ledger), "--out", str(report)])
            self.assertEqual(rc, 0)
            rep = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(rep["entry"]["cells"], 3)
            self.assertFalse(rep["entry"]["repeat"])
            self.assertIsNotNone(rep["entry"]["bias_adjusted"])
            # Second run for same release is refused.
            with self.assertRaises(SystemExit):
                mod.main(["--labels", str(sfile), "--release", "0.8.0", "--ledger", str(ledger)])
            # --allow-repeat records repeat=True.
            with contextlib.redirect_stdout(io.StringIO()):
                rc2 = mod.main(["--labels", str(sfile), "--release", "0.8.0", "--ledger", str(ledger), "--allow-repeat"])
            self.assertEqual(rc2, 0)
            led = json.loads(ledger.read_text(encoding="utf-8"))
            self.assertEqual(len(led["runs"]), 2)
            self.assertTrue(led["runs"][1]["repeat"])
            # SERVEDFLOOR_SEALED_JSON_B64 works in dry-run.
            b64 = base64.b64encode(json.dumps({"sealed.json": case}).encode("utf-8")).decode("ascii")
            with mock.patch.dict(os.environ, {"SERVEDFLOOR_SEALED_JSON_B64": b64}, clear=False):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(mod.main(["--release", "0.9.0", "--ledger", str(ledger), "--dry-run"]), 0)
            # Path traversal and NUL bytes rejected (forward, backslash, embedded NUL).
            for bad_name in ("../evil.json", r"sub\evil.json", "evil\x00.json"):
                bad_b64 = base64.b64encode(json.dumps({bad_name: case}).encode("utf-8")).decode("ascii")
                with mock.patch.dict(os.environ, {"SERVEDFLOOR_SEALED_JSON_B64": bad_b64}, clear=False):
                    with self.assertRaises(SystemExit):
                        mod.main(["--release", "0.9.1", "--ledger", str(ledger), "--dry-run"])
            # Malformed ledger and 0-scored-cell bundle exit cleanly via SystemExit (no traceback).
            bad_led = d / "bad_led.json"
            bad_led.write_text("{bad", encoding="utf-8")
            with self.assertRaises(SystemExit):
                mod.main(["--labels", str(sfile), "--release", "0.9.2", "--ledger", str(bad_led)])
            huge_led = d / "huge_led.json"
            huge_led.write_text('{"runs":' + "9" * 5000 + "}", encoding="utf-8")
            with self.assertRaises(SystemExit):
                mod.main(["--labels", str(sfile), "--release", "0.9.2", "--ledger", str(huge_led)])
            empty_t = d / "empty_t.json"
            empty_t.write_text('{"kind":"throughput","model":"glm53","layout":{"tp":8,"ep":1,"rows":1},"cells":[]}', encoding="utf-8")
            with self.assertRaises(SystemExit):
                mod.main(["--labels", str(empty_t), "--release", "0.9.3", "--ledger", str(ledger), "--dry-run"])
            # Broken symlink, directory named *.json, and OSError on read exit cleanly (no raw OSError traceback).
            sdir = d / "sdir"
            sdir.mkdir()
            try:
                (sdir / "broken.json").symlink_to(d / "does-not-exist.json")
            except OSError:  # Windows without symlink privilege
                pass
            else:
                with self.assertRaises(SystemExit) as cm_bs:
                    mod.main(["--labels", str(sdir), "--release", "0.9.4", "--ledger", str(ledger), "--dry-run"])
                self.assertIn("cannot read", str(cm_bs.exception))
            sdir2 = d / "sdir2"
            (sdir2 / "sub.json").mkdir(parents=True)
            with self.assertRaises(SystemExit) as cm_sd:
                mod.main(["--labels", str(sdir2), "--release", "0.9.5", "--ledger", str(ledger), "--dry-run"])
            self.assertIn("cannot read", str(cm_sd.exception))
            with mock.patch.object(Path, "read_bytes", side_effect=PermissionError("denied")):
                with self.assertRaises(SystemExit) as cm_pr:
                    mod.main(["--labels", str(sfile), "--release", "0.9.6", "--ledger", str(ledger), "--dry-run"])
                self.assertIn("cannot read", str(cm_pr.exception))
            if hasattr(os, "geteuid") and os.geteuid() != 0:
                unrd = d / "unrd"
                unrd.mkdir()
                (unrd / "a.json").write_text("{}", encoding="utf-8")
                unrd.chmod(0o000)
                try:
                    with self.assertRaises(SystemExit) as cm_ud:
                        mod.main(["--labels", str(unrd), "--release", "0.9.7", "--ledger", str(ledger), "--dry-run"])
                    self.assertIn("cannot read", str(cm_ud.exception))
                finally:
                    unrd.chmod(0o700)

    def test_prereg_freeze_and_verify(self):
        script = ROOT / "scripts" / "prereg_freeze.py"
        if not script.is_file():
            self.skipTest("scripts/prereg_freeze.py not present")
        mod = _load("prereg_freeze", "scripts/prereg_freeze.py")
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            pred = d / "predictions.json"
            scorer = d / "score.py"
            pred.write_text('{"a": 1}\n', encoding="utf-8")
            scorer.write_text("print('ok')\n", encoding="utf-8")
            # Multiple primary endpoints refused.
            with self.assertRaises(SystemExit) as cm:
                mod.main(["freeze", "--dir", str(d), "--primary", "ep1", "--primary", "ep2", "--allow-unclean", str(pred)])
            self.assertIn("exactly ONE", str(cm.exception))
            # Non-git / unclean refused without --allow-unclean.
            with self.assertRaises(SystemExit) as cm2:
                mod.main(["freeze", "--dir", str(d), "--primary", "median <= 10%", str(pred)])
            self.assertIn("clean working tree", str(cm2.exception))
            with contextlib.redirect_stdout(io.StringIO()):
                rc = mod.main(["freeze", "--dir", str(d), "--primary", "median <= 10%",
                               "--secondary", "roofline", "--allow-unclean", str(pred), str(scorer)])
            self.assertEqual(rc, 0)
            manifest = d / "freeze-manifest.json"
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(mod.main(["verify", str(manifest)]), 0)
            # --strict rejects draft/unclean manifest.
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(mod.main(["verify", "--strict", str(manifest)]), 1)
            # Post-freeze tamper detected.
            pred.write_text('{"a": 2}\n', encoding="utf-8")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(mod.main(["verify", str(manifest)]), 1)
            self.assertIn("post-freeze modification", err.getvalue())
            # Path traversal / absolute paths and malformed JSON rejected without reading outside dir.
            trav = d / "trav.json"
            trav.write_text(json.dumps({"schema": "servedfloor.prereg.v1", "primary_endpoint": "x",
                                        "files_sha256": {"../../etc/passwd": "00", "/etc/hosts": "00"}}), encoding="utf-8")
            terr = io.StringIO()
            with contextlib.redirect_stderr(terr):
                self.assertEqual(mod.main(["verify", str(trav)]), 1)
            self.assertNotIn("post-freeze modification", terr.getvalue())
            badm = d / "badm.json"
            badm.write_text("{", encoding="utf-8")
            with self.assertRaises(SystemExit):
                mod.main(["verify", str(badm)])
            # Unreadable files during freeze and verify emit clean errors rather than raw OSError tracebacks.
            with mock.patch.object(Path, "read_bytes", side_effect=PermissionError("denied")):
                with self.assertRaises(SystemExit) as cm_pf:
                    mod.main(["freeze", "--dir", str(d), "--primary", "ep", "--allow-unclean", str(pred)])
                self.assertIn("cannot read", str(cm_pf.exception))
                verr = io.StringIO()
                with contextlib.redirect_stderr(verr):
                    self.assertEqual(mod.main(["verify", str(manifest)]), 1)
                self.assertIn("cannot read frozen file", verr.getvalue())
            if hasattr(os, "geteuid") and os.geteuid() != 0:
                pred.chmod(0o000)
                try:
                    with self.assertRaises(SystemExit) as cm_pf2:
                        mod.main(["freeze", "--dir", str(d), "--primary", "ep", "--allow-unclean", str(pred)])
                    self.assertIn("cannot read", str(cm_pf2.exception))
                    verr2 = io.StringIO()
                    with contextlib.redirect_stderr(verr2):
                        self.assertEqual(mod.main(["verify", str(manifest)]), 1)
                    self.assertIn("cannot read frozen file", verr2.getvalue())
                finally:
                    pred.chmod(0o600)
            # NUL byte in files_sha256 key, NUL CLI paths, 5000-digit manifest, and missing provenance under --strict.
            nulm = d / "nulm.json"
            nulm.write_text(json.dumps({"schema": "servedfloor.prereg.v1", "primary_endpoint": "x",
                                        "files_sha256": {"a\x00b": "00"}}), encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(mod.main(["verify", str(nulm)]), 1)
            for bad_argv in (["verify", "a\x00b"], ["freeze", "--dir", "a\x00b", "--primary", "x", "--allow-unclean", "a"]):
                with self.assertRaises(SystemExit):
                    mod.main(bad_argv)
            hugem = d / "hugem.json"
            hugem.write_text('{"x":' + "9" * 5000 + "}", encoding="utf-8")
            with self.assertRaises(SystemExit):
                mod.main(["verify", str(hugem)])
            miss_prov = d / "miss_prov.json"
            miss_prov.write_text(json.dumps({
                "schema": "servedfloor.prereg.v1", "primary_endpoint": "x",
                "files_sha256": {"score.py": mod._sha256(scorer)},
            }), encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(mod.main(["verify", "--strict", str(miss_prov)]), 1)
            # docs/prereg-template.md verify example includes --strict.
            tpl = (ROOT / "docs" / "prereg-template.md").read_text(encoding="utf-8")
            self.assertIn("prereg_freeze.py verify --strict ", tpl)


class ErrorBudgetAndRegimeAndDocs(unittest.TestCase):
    def test_error_budget_a30_and_glm53_and_warnings(self):
        a30_b1 = json.loads((CASES / "qwen3-4b-a30-decode-b1.json").read_text(encoding="utf-8"))
        # Bundled A30 now has exact Qwen3-4B GEMMs and measured attn_vllm_fa (100% measured GEMM share).
        chk = sf.check_case(a30_b1, A30)
        self.assertEqual(chk["gemm_measured_share"], 1.0)
        self.assertEqual(chk["nearest_share"], 0.0)
        self.assertEqual(chk["analytical_share"], 0.0)
        self.assertAlmostEqual(sum(chk["gemm_shares"].values()), 1.0, places=5)
        self.assertFalse(any("0%" in w for w in chk["warnings"]))
        self.assertFalse(any("no measured attention table" in w for w in chk["warnings"]))
        # Rebuilding A30 from records.jsonl + extra.jsonl only (without qwen3-attn.jsonl) verifies the
        # 0% measured GEMM, analytical LM head, cancellation, and no-attn warnings.
        rec_a30 = ROOT / "examples/records-a30"
        a30_unmeas = sf.build_device(rec_a30 / "records.jsonl", None, 933.0, "a30", base=ROOT,
                                     extra=[rec_a30 / "extra.jsonl"])
        uchk = sf.check_case(a30_b1, a30_unmeas)
        self.assertEqual(uchk["gemm_measured_share"], 0.0)
        self.assertGreater(uchk["nearest_share"], 0.9)
        self.assertGreater(uchk["analytical_share"], 0.05)
        self.assertAlmostEqual(sum(uchk["gemm_shares"].values()), 1.0, places=5)
        self.assertTrue(any("0%" in w for w in uchk["warnings"]))
        self.assertTrue(any("cancellation" in w for w in uchk["warnings"]))
        self.assertTrue(any("no measured attention table" in w for w in uchk["warnings"]))
        # CLI prints shares & cancellation on bundled A30.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            core.main(["check", str(CASES / "qwen3-4b-a30-decode-b1.json")])
        out = buf.getvalue()
        self.assertIn("gemm shares: measured 100%", out)

        glm_b1 = json.loads((CASES / "glm53-hot8k-b1-census.json").read_text(encoding="utf-8"))
        gchk = sf.check_case(glm_b1, MI308X)
        self.assertEqual(gchk["gemm_measured_share"], 1.0)
        self.assertAlmostEqual(gchk["cancellation_factor"], 1.5667, places=2)
        self.assertFalse(any("cancellation" in w for w in gchk["warnings"]))
        self.assertTrue(any("draft MoE uses uniform" in w for w in gchk["warnings"]))
        # Prefill case exposes gemm_measured_share too.
        a30_pf = json.loads((CASES / "qwen3-4b-a30-prefill-2k.json").read_text(encoding="utf-8"))
        pchk = sf.check_case(a30_pf, A30)
        self.assertEqual(pchk["gemm_measured_share"], 1.0)
        upchk = sf.check_case(a30_pf, a30_unmeas)
        self.assertEqual(upchk["gemm_measured_share"], 0.0)
        self.assertTrue(any("0%" in w for w in upchk["warnings"]))
        # Exact opposing cancellation (net == 0, gross > 0) warns and exact match gives 1.0.
        exact = json.loads(json.dumps(a30_b1))
        est_map = {x["class"]: x["kernel_est_ms"] for x in chk["classes"]}
        exact["measured_classes"] = [{"part": "exact", "ms": dict(est_map)}]
        echk = sf.check_case(exact, A30)
        self.assertEqual(echk["cancellation_factor"], 1.0)
        canc = json.loads(json.dumps(a30_b1))
        canc_ms = dict(est_map)
        canc_ms["gemm"] = round(canc_ms["gemm"] - 1.0, 4)
        canc_ms["other"] = round(canc_ms["other"] + 1.0, 4)
        canc["measured_classes"] = [{"part": "canc", "ms": canc_ms}]
        cchk = sf.check_case(canc, A30)
        self.assertIsNone(cchk["cancellation_factor"])
        self.assertTrue(any("complete" in w for w in cchk["warnings"]))

    def test_regime_aware_counts_family_and_step_growth_flag(self):
        m = sf.Model("qwen3-4b")
        m.spec["kernels"]["small_per_layer"] = {"1": 5.0, "8": 10.0, "16": 20.0}
        m.spec["kernels"]["small_per_step"] = [[1, 4.0], [16, 12.0]]
        m.spec["kv_groups"][0]["kernels"] = {"1": 2, "16": 1}
        dev = json.loads(json.dumps(A30))
        dev["gemm_table"]["bf16_skinny"] = [[1, n, k, us * 0.5] for _, n, k, us in dev["gemm_table"]["bf16"][:20]]
        m.spec["gemm"]["attn_proj"] = [[1, "bf16_skinny"], [4, "bf16"]]
        r1 = sf.decode_step(m, dev, tp=1, ep=1, batch=1, ctx=2048, rows=1)
        r16 = sf.decode_step(m, dev, tp=1, ep=1, batch=16, ctx=2048, rows=1)
        k1 = sf.kernel_estimate(m, dev, r1, tp=1, ep=1, batch=1, rows=1)
        k16 = sf.kernel_estimate(m, dev, r16, tp=1, ep=1, batch=16, rows=1)
        self.assertEqual(k1["classes"]["attention"]["calls"], 72)
        self.assertEqual(k16["classes"]["attention"]["calls"], 36)
        self.assertEqual(k1["classes"]["other"]["calls"], 36 * 5 + 4)
        self.assertEqual(k16["classes"]["other"]["calls"], 36 * 20 + 12)
        qkv1 = next(g for g in k1["gemm_ops"] if "qkv" in g["op"])
        qkv16 = next(g for g in k16["gemm_ops"] if "qkv" in g["op"])
        self.assertEqual(qkv1["family"], "bf16_skinny")
        self.assertEqual(qkv16["family"], "bf16")
        # _regime_families expands all unique families (used by collect.model_shapes).
        self.assertEqual(core._regime_families([[1, "bf16_skinny"], [4, "bf16"], [16, "bf16"]]),
                         ["bf16_skinny", "bf16"])
        # collect.model_shapes smoke with regime TOML
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            shutil.copy(ROOT / "servedfloor/models/qwen3-4b.inventory.json", d / "qwen3-4b.inventory.json")
            toml_text = (ROOT / "servedfloor/models/qwen3-4b.toml").read_text(encoding="utf-8")
            toml_text = toml_text.replace('attn_proj = {"1" = "wvsplitk_bf16", "9" = "bf16"}',
                                          'attn_proj = [[1, "bf16_skinny"], [4, "bf16"]]')
            tp_path = d / "q.toml"
            tp_path.write_text(toml_text, encoding="utf-8")
            shapes = collect.model_shapes(str(tp_path), tp=1)
            fams = {s["family"] for s in shapes}
            self.assertEqual(fams, {"bf16", "bf16_skinny", "wvsplitk_bf16"})
        # check_step_growth flags MI308X Qwen3-4B prereg B1->B4 jump (+54.5% vs +2.8%).
        rows = [
            {"device": "mi308x", "model": "Qwen/Qwen3-4B", "layout": "TP1/EP1", "phase": "decode",
             "batch": 1, "ctx": 2450, "measured_ms": 4.001, "kernel_est_ms": 5.282},
            {"device": "mi308x", "model": "Qwen/Qwen3-4B", "layout": "TP1/EP1", "phase": "decode",
             "batch": 4, "ctx": 2435, "measured_ms": 6.180, "kernel_est_ms": 5.430},
            # Different context (15K) must not be compared against 2.4K.
            {"device": "mi308x", "model": "Qwen/Qwen3-4B", "layout": "TP1/EP1", "phase": "decode",
             "batch": 8, "ctx": 15000, "measured_ms": 20.0, "kernel_est_ms": 6.0},
        ]
        flags = core.check_step_growth(rows)
        self.assertEqual(len(flags), 1)
        self.assertEqual((flags[0]["batch_from"], flags[0]["batch_to"]), (1, 4))
        self.assertEqual(flags[0]["flag"], "REGIME_SHIFT")
        # Duplicate regime thresholds are rejected.
        with self.assertRaises(sf.ServedfloorError):
            core._regime_float([[4, 2.0], [4, 5.0]], 4, "x")
        # Mixed rows (e.g. rows=1 no-spec vs rows=6 MTP) must NOT be compared together.
        mixed = [
            {"device": "mi308x", "model": "GLM-5.3", "layout": "TP8/EP1", "phase": "decode",
             "batch": 1, "rows": 1, "ctx": 8192, "measured_ms": 15.0, "kernel_est_ms": 20.0},
            {"device": "mi308x", "model": "GLM-5.3", "layout": "TP8/EP1", "phase": "decode",
             "batch": 4, "rows": 6, "ctx": 8192, "measured_ms": 40.0, "kernel_est_ms": 30.0},
        ]
        self.assertEqual(core.check_step_growth(mixed), [])
        # check --trace-census derives batch-keyed tables from A30 Qwen3-4B multi-batch cases.
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "census.json"
            cbuf = io.StringIO()
            with contextlib.redirect_stdout(cbuf):
                rc = core.main([
                    "check", "--trace-census",
                    str(CASES / "qwen3-4b-a30-decode-b1.json"),
                    str(CASES / "qwen3-4b-a30-decode-b8.json"),
                    str(CASES / "qwen3-4b-a30-decode-b16.json"),
                    "--json", str(out_p),
                ])
            self.assertEqual(rc, 0)
            cdoc = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(cdoc["small_per_layer"], {"1": 7.94, "8": 8.94, "16": 9.94})
            self.assertEqual(cdoc["kv_group_kernels"], {"1": 2.0, "16": 1.0})

    def test_servedfloor_cases_env_var(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"SERVEDFLOOR_CASES": td}, clear=False):
                self.assertEqual(core._validation_dir(), Path(td))
            # cwd/examples/validation takes precedence over package checkout when SERVEDFLOOR_CASES is unset.
            alt = Path(td) / "alt_clone"
            alt_cases = alt / "examples" / "validation"
            alt_cases.mkdir(parents=True)
            with mock.patch.dict(os.environ, {}, clear=False), mock.patch.object(Path, "cwd", return_value=alt):
                os.environ.pop("SERVEDFLOOR_CASES", None)
                self.assertEqual(core._validation_dir(), alt_cases)
            missing = str(Path(td) / "nope")
            with mock.patch.dict(os.environ, {"SERVEDFLOOR_CASES": missing}, clear=False):
                with self.assertRaises(SystemExit) as cm:
                    core.main(["validate"])
                self.assertIn(missing, str(cm.exception))
                self.assertNotIn("nor ./examples/validation", str(cm.exception))

    def test_gen_docs_check_and_svg_excluded(self):
        script = ROOT / "scripts" / "gen_docs.py"
        if not script.is_file():
            self.skipTest("scripts/gen_docs.py not present")
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        r = subprocess.run([sys.executable, "-B", str(script), "--check"],
                           capture_output=True, text=True, encoding="utf-8", cwd=ROOT, env=env)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        tput_md = (ROOT / "docs" / "throughput.md").read_text(encoding="utf-8")
        self.assertNotIn("fitted strictly before seeing", tput_md)
        self.assertNotIn("Prior-bias-adj", tput_md)
        self.assertNotIn("prior-bias-adjusted", tput_md)
        self.assertIn("fitted strictly on the bundled 40-cell backtest", tput_md)
        self.assertIn("0.5.0", tput_md)
        svg_mod = _load("make_validation_svg_test", "docs/img/make_validation_svg.py")
        svg_mod.EXCLUDED = {"glm53-cold8k-prefill": "test overlap"}
        with self.assertRaises(SystemExit):
            svg_mod.render_svg({"cases": [{"case": k, "measured_ms": 1.0, "roofline_ms": 0.5, "kernel_est_ms": 0.8}
                                          for _, rs in svg_mod.GROUPS for k, _ in rs]})


if __name__ == "__main__":
    unittest.main()
