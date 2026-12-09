"""Unit tests: fused shared-expert MoE non-double-counting, regime-cliff diagnostics,
BMM primitive, activation-traffic floor, sampling op, host/graph bubble floor, config SHA-256 provenance, and
GLM-5.3 rocm_stock / rocm_tuned scenarios.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from servedfloor import collect as C
from servedfloor import core
from servedfloor import kernelbench as K


class FusedSharedExpertAndCliffs(unittest.TestCase):
    def test_fused_shared_table_does_not_double_count_shared_bytes(self):
        m = core.Model("glm53")
        self.assertEqual(m.fused_shared_count("target"), 1)
        self.assertEqual(m.fused_shared_count("draft"), 1)
        self.assertEqual(core.Model("dsv41").fused_shared_count("target"), 0)

        dev_fused = core.load_device("mi308x")
        # Populate an exact E=257, top_k=9 fused-shared MoE table with 200 us flat
        dev_fused["moe_table"] = {
            "moe_aiter_fp8": [
                [t, 9, 257, 256, 6144, core.expert_touch(256, 8, t) + 1.0, 200.0]
                for t in (1, 2, 6, 12, 24, 48, 96)
            ]
        }
        res = core.decode_step(m, dev_fused, tp=8, ep=1, batch=1, ctx=8192, rows=6)
        st = core.kernel_estimate(m, dev_fused, res, tp=8, ep=1, batch=1, rows=6)
        # 75 target MoE layers * 200 us = exactly 15.0 ms (NO extra shared bytes added on top!)
        self.assertAlmostEqual(st["classes"]["moe"]["ms"], 15.0, places=2)

        # Contrast with legacy E=256, top_k=8 routed-only table: adds shared bytes / bw on top
        dev_routed = core.load_device("mi308x")
        dev_routed["moe_table"] = {
            "moe_aiter_fp8": [
                [t, 8, 256, 256, 6144, core.expert_touch(256, 8, t), 200.0]
                for t in (1, 2, 6, 12, 24, 48, 96)
            ]
        }
        st_routed = core.kernel_estimate(m, dev_routed, res, tp=8, ep=1, batch=1, rows=6)
        self.assertGreater(st_routed["classes"]["moe"]["ms"], 15.0)

    def test_regime_cliff_detection_and_lookup_guard(self):
        # The live 2026-12-06 HIP-graph E=257 k=9 per_1x128 table in mi308x.json has ZERO non-monotonic cliffs.
        live_dev = core.load_device("mi308x")
        live_cliffs = core.moe_regime_cliffs(live_dev["moe_table"]["moe_aiter_fp8"], live_dev, "moe_aiter_fp8")
        self.assertEqual([c for c in live_cliffs if c["kind"] == "non-monotonic-drop"], [])

        # Verify cliff detection and conservative guard against the archived buggy per_128x128 reference table.
        ref_path = Path(__file__).resolve().parents[1] / "examples/records-mi308x/moe-per128x128-reference.jsonl"
        ref_rows = [json.loads(line) for line in ref_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        dev = dict(live_dev)
        dev["moe_table"] = {
            "moe_aiter_fp8": [
                [r["tokens"], r["top_k"], r["experts"], r["n"], r["k"], r["distinct"], r["us"]] for r in ref_rows
            ]
        }
        cliffs = core.moe_regime_cliffs(dev["moe_table"]["moe_aiter_fp8"], dev, "moe_aiter_fp8")
        non_mono = [c for c in cliffs if c["kind"] == "non-monotonic-drop"]
        self.assertTrue(non_mono)
        self.assertEqual((non_mono[0]["t0"], non_mono[0]["t1"]), (2, 6))

        # Querying strictly inside the T=2..6 cliff triggers the conservative cliff guard & warning
        core._CLIFF_WARNED.clear()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            us, src = core.moe_us(dev, "moe_aiter_fp8", 4 * 8, core.expert_touch(256, 8, 4), 256, 6144, 256, 8)
        self.assertEqual(src, "extrapolated")
        self.assertGreater(us, 400.0)  # holds conservative slower-side utilisation rather than optimistic 160 us interp
        self.assertTrue(any("non-monotonic regime cliff" in str(x.message) for x in w))


class BmmActivationsSamplingAndScenarios(unittest.TestCase):
    def test_bmm_table_lookup_and_kernel_estimate(self):
        dev = core.load_device("mi308x")
        dev["bmm_table"] = {
            "bmm_bf16": [
                [8, 1, 512, 192, 20.0],
                [8, 6, 512, 192, 25.0],
                [8, 48, 512, 192, 35.0],
                [8, 1, 256, 512, 10.0],
                [8, 6, 256, 512, 12.0],
                [8, 48, 256, 512, 18.0],
            ]
        }
        us_uk, src_uk = core.bmm_us(dev, "bmm_bf16", 8, 6, 512, 192)
        self.assertEqual((us_uk, src_uk), (25.0, "measured"))
        m = core.Model("glm53")
        res = core.decode_step(m, dev, tp=8, ep=1, batch=1, ctx=8192, rows=6)
        st = core.kernel_estimate(m, dev, res, tp=8, ep=1, batch=1, rows=6)
        self.assertIn("measured", st["bmm_ms_by_source"])
        bmm_names = {b["op"] for b in st["bmm_ops"]}
        self.assertEqual(bmm_names, {"mla_w_uk", "mla_w_uv", "mtp_mla_w_uk", "mtp_mla_w_uv"})
        # kv_b_proj must NOT also appear in 2-D gemm_ops
        self.assertFalse(any("kv_b_proj" in g["op"] for g in st["gemm_ops"]))

    def test_activation_floor_scales_at_large_m_and_sampling_present(self):
        dev = core.load_device("mi308x")
        m = core.Model("glm53")
        dec = core.decode_step(m, dev, tp=8, ep=1, batch=1, ctx=8192, rows=6)
        est_dec = core.kernel_estimate(m, dev, dec, tp=8, ep=1, batch=1, rows=6)
        pre = core.prefill_step(m, dev, tp=8, ep=1, chunk=8192, cached=0)
        est_pre = core.kernel_estimate(m, dev, pre, tp=8, ep=1, batch=0, rows=1)
        # Small decode is launch-floor bound (activation_floor_ms == 0); large prefill chunk hits activation BW floor!
        self.assertEqual(est_dec["activation_floor_ms"], 0.0)
        self.assertGreater(est_pre["activation_floor_ms"], 5.0)
        self.assertGreater(est_dec["sampling_ms"], 0.0)

    def test_glm53_rocm_stock_and_tuned_scenarios(self):
        dev = core.load_device("mi308x")
        stock = core.Model("glm53", "rocm_stock")
        clean = core.Model("glm53", "rocm_tuned")
        # Both scenarios use fp8 MLA attn_format and declare host/graph bubble floor
        self.assertTrue(all(g["attn_format"] == "fp8" for g in stock.spec["kv_groups"]))
        r_s = core.decode_step(stock, dev, tp=8, ep=1, batch=1, ctx=8192, rows=6)
        r_c = core.decode_step(clean, dev, tp=8, ep=1, batch=1, ctx=8192, rows=6)
        e_s = core.kernel_estimate(stock, dev, r_s, tp=8, ep=1, batch=1, rows=6)
        e_c = core.kernel_estimate(clean, dev, r_c, tp=8, ep=1, batch=1, rows=6)
        self.assertAlmostEqual(e_s["host_bubble_ms"], 0.9, places=3)
        self.assertAlmostEqual(e_c["host_bubble_ms"], 0.9, places=3)
        # A prefill chunk runs eagerly: no decode graph replays, with or without decode rows mixed in.
        for db in (0, 4):
            pre = core.prefill_step(stock, dev, tp=8, ep=1, chunk=8192, cached=0, decode_batch=db, decode_rows=6)
            self.assertEqual(core.kernel_estimate(stock, dev, pre, tp=8, ep=1, batch=db, rows=6)["host_bubble_ms"], 0.0)
        # Clean stack moves fused_qkv_a onto blockscale_bpreshuffle and trims small kernels
        qkv_s = next(g for g in e_s["gemm_ops"] if g["op"] == "fused_qkv_a" and g["section"] == "target")
        qkv_c = next(g for g in e_c["gemm_ops"] if g["op"] == "fused_qkv_a" and g["section"] == "target")
        self.assertEqual(qkv_s["family"], "blockscale_ck")
        self.assertEqual(qkv_c["family"], "blockscale_bpreshuffle")
        self.assertLess(e_c["classes"]["other"]["ms"], e_s["classes"]["other"]["ms"])
        # When device has measured 2624x6144 bpreshuffle (e.g. 20 us vs 35.8 us CK), clean stack beats stock total
        dev_tuned = core.load_device("mi308x")
        dev_tuned["gemm_table"]["blockscale_bpreshuffle"].extend([[1, 2624, 6144, 19.0], [6, 2624, 6144, 20.0], [48, 2624, 6144, 24.0]])
        e_s2 = core.kernel_estimate(stock, dev_tuned, r_s, tp=8, ep=1, batch=1, rows=6)
        e_c2 = core.kernel_estimate(clean, dev_tuned, r_c, tp=8, ep=1, batch=1, rows=6)
        self.assertLess(e_c2["kernel_est_ms"], e_s2["kernel_est_ms"])


class ConfigProvenanceAndGraphReplay(unittest.TestCase):
    def test_config_provenance_sha256_in_device_profile(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fmoe_csv = root / "tuned_fmoe.csv"
            gemm_csv = root / "tuned_gemm.csv"
            fmoe_csv.write_text("col1,col2\n1,2\n", encoding="utf-8")
            gemm_csv.write_text("m,n,k\n1,2,3\n", encoding="utf-8")
            prov = C.config_provenance(fmoe_csv, gemm_csv)
            self.assertEqual(prov["fmoe"]["file"], "tuned_fmoe.csv")
            self.assertEqual(prov["fmoe"]["sha256"], hashlib.sha256(fmoe_csv.read_bytes()).hexdigest())
            self.assertEqual(prov["gemm"]["file"], "tuned_gemm.csv")
            self.assertEqual(prov["gemm"]["sha256"], hashlib.sha256(gemm_csv.read_bytes()).hexdigest())

            rec = root / "records.jsonl"
            rows = [
                {"type": "info", "device": "TEST", "cu": 80, "configs": prov, "graph_replay": True},
                {"type": "hbm", "op": "read", "gib": 1, "gbps": 4000.0},
                {"type": "gemm", "family": "bf16", "m": 1, "n": 128, "k": 128, "us": 5.0, "tflops": 1.0},
                {"type": "bmm", "family": "bmm_bf16", "b": 8, "m": 6, "n": 512, "k": 192, "us": 20.0},
            ]
            rec.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            dev = core.build_device(rec, None, None, "test", base=root)
            self.assertEqual(dev["configs"], prov)
            self.assertTrue(dev["graph_replay"])
            self.assertEqual(dev["bmm_table"]["bmm_bf16"], [[8, 6, 512, 192, 20.0]])

    def test_graph_replay_time_fn_captures_and_divides_by_chain(self):
        fb = mock.MagicMock()
        fb.cuda = True
        fb.time.return_value = (0.0008, 10)  # 800 us for chain=8 -> 100 us per call
        calls = []
        sec = K._time_fn(fb, lambda: calls.append(1), graph_replay=True, chain=8)
        self.assertAlmostEqual(sec, 0.0001, places=9)
        self.assertEqual(len(calls), 3 + 8)  # 3 warmups + 8 captured calls

    def test_attn_lookup_2d_batch_ctx_no_collision(self):
        # (B=1, ctx=32768) and (B=4, ctx=8192) share batch*ctx=32768 but have very different CU parallelism.
        dev = core.load_device("mi308x")
        us_b1, src_b1 = core.attn_us(dev, "attn_indexer_fp8", 1, 6, 32768, 32, 1, 128, 132.0, 256.0)
        us_b4, src_b4 = core.attn_us(dev, "attn_indexer_fp8", 4, 6, 8192, 32, 1, 128, 132.0, 256.0)
        self.assertEqual(src_b1, "measured")
        self.assertEqual(src_b4, "measured")
        self.assertAlmostEqual(us_b1, 53.96, delta=0.5)
        self.assertAlmostEqual(us_b4, 37.84, delta=0.5)
        # Leave-one-out on interior (B=4, rows=6, ctx=8192) must be within 15% under 2D interpolation
        rows = [r for r in dev["attn_table"]["attn_indexer_fp8"] if not (r[0] == 4 and r[1] == 6 and r[2] == 8192)]
        pred, src = core.attn_lookup(rows, dev, "attn_indexer_fp8", 4, 6, 8192, 32, 1, 128, 132.0, 256.0)
        self.assertEqual(src, "measured")
        self.assertLess(abs(pred / 37.84 - 1.0), 0.15)

    def test_weight_bytes_follow_the_family_format(self):
        self.assertEqual(core._elem_bytes("bf16"), 2.0)
        self.assertEqual(core._elem_bytes("blockscale_ck"), 1.0)
        self.assertEqual(core._elem_bytes("moe_aiter_mxfp4", default=2.0), 0.53125)
        self.assertEqual(core._elem_bytes("moe_torch", default=2.0), 2.0)  # an unnamed format keeps the caller's default
        dev = core.load_device("mi308x")
        fp4, bf16 = (core._moe_sol_us(dev, f, 8, 64, 2048, 6144) for f in ("moe_x_a16w4", "moe_x_bf16"))
        self.assertAlmostEqual(fp4 / bf16, 0.53125 / 2.0)  # memory-bound at 8 pairs: bytes set it

    def test_board_read_reaches_the_analytical_bmm(self):
        m, dev = core.Model("glm53"), core.load_device("mi308x")
        dev = dict(dev, bmm_table={}, kernel_min_us=0.0)  # no BMM table and no per-kernel floor: priced from bytes
        res = core.decode_step(m, dev, tp=8, ep=1, batch=1, ctx=8192, rows=6)
        fit, board = (core.kernel_estimate(m, dev, res, tp=8, ep=1, batch=1, rows=6, board=b) for b in (False, True))
        us = {b: next(x["us_each"] for x in e["bmm_ops"] if x["op"] == "mla_w_uk") for b, e in ((0, fit), (1, board))}
        self.assertLess(us[1], us[0])  # the board figure is the faster read

    def test_draft_passes_keep_their_own_rows(self):
        # GLM-5.3 MTP5: the first draft pass runs over the 6 verified rows, the other four over 1 row each.
        m, dev = core.Model("glm53"), core.load_device("mi308x")
        res = core.decode_step(m, dev, tp=8, ep=1, batch=8, ctx=8192, rows=6)
        self.assertEqual(res["draft_rows"], [6, 1, 1, 1, 1])
        exp = [pb["expert"] for pb in res["draft_pass_bytes"]]
        self.assertGreater(exp[0], exp[1])  # 48 tokens touch more experts than 8
        self.assertAlmostEqual(sum(exp), res["bytes_per_rank"]["draft:expert"], delta=5)
        est = core.kernel_estimate(m, dev, res, tp=8, ep=1, batch=8, rows=6)
        self.assertEqual(set(est["moe_ms_by_source"]), {"measured"})  # no pass is averaged off the table
        lm = [g for g in est["gemm_ops"] if g["section"] == "draft" and g["op"].startswith("lm_head")]
        self.assertEqual({g["m"] for g in lm}, {8})  # one row per request in every draft pass, the 48-row pass too
        self.assertEqual(core.decode_step(core.Model("dsv41"), dev, tp=4, ep=4, batch=8, ctx=8192)["logits_rows"],
                         [None, None])  # DeepSeek's one-pass draft needs logits for all of its rows

    def test_attn_lookup_fits_a_fixed_per_call_time(self):
        # A table that is exactly T = 20 us + speed of light / 0.5 is reproduced off its measured range, where a
        # utilisation-only fit would scale the 20 us with the work.
        dev = core.load_device("mi308x")
        fam, qh, kvh, hd, kb, fph = "attn_x", 64, 1, 576, 576.0, 2176.0
        rows = [[b, 1, c, qh, kvh, hd, 20.0 + core._attn_sol_us(dev, fam, b, 1, c, qh, kb, fph) / 0.5, kb, fph]
                for b in (1, 4, 8) for c in (2048, 8192, 32768)]
        for b, c in ((1, 131072), (8, 1024), (4, 16384)):
            want = 20.0 + core._attn_sol_us(dev, fam, b, 1, c, qh, kb, fph) / 0.5
            pred, _ = core.attn_lookup(rows, dev, fam, b, 1, c, qh, kvh, hd, kb, fph)
            self.assertAlmostEqual(pred / want, 1.0, places=3)

    def test_gemm_extrapolation_keeps_a_fixed_per_call_time(self):
        # Compute-bound points that are exactly T = 15 us + speed of light / 0.6 are reproduced outside their M range
        # (on either side); scaling the edge point's utilisation alone would carry the 15 us along with the work.
        dev = core.load_device("mi308x")

        def sol(m):
            return core._gemm_sol_us(dev, 5e14, "bf16", m, 8192, 8192, None)

        # Two far shapes: a small one lowers the fastest-kernel floor, a large one runs at 5e14 FLOP/s and sets the peak.
        big = [8192, 32768, 32768, 2.0 * 8192 * 32768 * 32768 / 5e14 * 1e6]
        table = [[m, 8192, 8192, 15.0 + sol(m) / 0.6] for m in (1024, 2048, 4096)] + [[16, 512, 512, 5.0], big]
        dev = dict(dev, gemm_table={"bf16": table})
        for m in (512, 16384):
            us, how = core.gemm_us(dev, "bf16", m, 8192, 8192, None)
            self.assertEqual(how, "extrapolated")
            self.assertAlmostEqual(us / (15.0 + sol(m) / 0.6), 1.0, places=3)
        # Without the fast shape this table's own best point is the peak, and far above it the fit would run faster
        # than any kernel measured: the speed of light holds it.
        dev = dict(dev, gemm_table={"bf16": table[:-1]})
        peak = core._family_peak(table[:-1])
        far = core._gemm_sol_us(dev, peak, "bf16", 65536, 8192, 8192, None)
        self.assertEqual(core.gemm_us(dev, "bf16", 65536, 8192, 8192, None), (far, "extrapolated"))

    def test_a_gemm_shape_measured_twice_is_one_point(self):
        with tempfile.TemporaryDirectory() as d:
            rec = Path(d) / "records.jsonl"
            rows = [{"type": "hbm", "op": "read", "gib": 1, "gbps": 1000.0}] + [
                {"type": "gemm", "family": "bf16", "m": m, "n": 1024, "k": 1024, "us": us, "tflops": 1.0}
                for m, us in ((16, 10.0), (16, 12.0), (16, 14.0), (256, 30.0))]
            rec.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            dev = core.build_device(rec, None, None, "x")
            self.assertEqual(dev["gemm_table"]["bf16"], [[16, 1024, 1024, 12.0], [256, 1024, 1024, 30.0]])
            old = dict(dev, gemm_table={"bf16": [[16, 1024, 1024, 10.0], [16, 1024, 1024, 14.0], [256, 1024, 1024, 30.0]]})
            self.assertEqual(core.gemm_us(old, "bf16", 16, 1024, 1024, None), (12.0, "measured"))  # a pre-0.3.0 profile

    def test_build_device_extra_overrides_gemm_and_dedups_tables(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base = root / "base.jsonl"
            extra = root / "extra.jsonl"
            base.write_text(
                "".join(
                    json.dumps(r) + "\n"
                    for r in (
                        {"type": "info", "device": "TEST", "cu": 80},
                        {"type": "hbm", "op": "read", "gib": 1, "gbps": 4000.0},
                        {"type": "gemm", "family": "bf16", "m": 6, "n": 2624, "k": 6144, "us": 40.0, "tflops": 1.0},
                    )
                )
            , encoding="utf-8")
            extra.write_text(
                "".join(
                    json.dumps(r) + "\n"
                    for r in (
                        {"type": "gemm", "family": "bf16", "m": 6, "n": 2624, "k": 6144, "us": 26.0, "tflops": 2.0},
                        {"type": "bmm", "family": "bmm_bf16", "b": 8, "m": 6, "n": 512, "k": 192, "us": 9.0},
                        {"type": "bmm", "family": "bmm_bf16", "b": 8, "m": 6, "n": 512, "k": 192, "us": 8.5},
                    )
                )
            , encoding="utf-8")
            dev = core.build_device(base, None, None, "test", base=root, extra=[extra])
            self.assertEqual(dev["gemm_table"]["bf16"], [[6, 2624, 6144, 26.0]])
            self.assertEqual(dev["bmm_table"]["bmm_bf16"], [[8, 6, 512, 192, 8.5]])


if __name__ == "__main__":
    unittest.main()
