"""Mathematical invariants, provenance guards, routing bounds, and roofline read-rate tests."""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import servedfloor as sf
from servedfloor import core

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "examples" / "validation"
MI308X = sf.load_device("mi308x")
A30 = sf.load_device("a30")


def _expected_compute_ms(model: core.Model, device: dict, res: dict) -> float:
    peaks = device["gemm_peak_tflops"]
    t_s = 0.0
    toks = res["pass_tokens"]
    lrows = res["logits_rows"]
    secs = ["target"] + ["draft"] * len(res["draft_rows"])
    for sec, mt, lr in zip(secs, toks, lrows):
        for _, fam, fl in core._matmul_work(model, sec, mt, res["tp"], res["ep"], lr):
            t_s += fl / (peaks[fam]["tflops"] * 1e12)
    for g in res["kv_groups"]:
        fl = g.get("flops", 0.0)
        if not fl:
            continue
        fam = g.get("compute_family")
        if fam is None:
            sg = next(x for x in model.spec["kv_groups"] if x.get("name", "") == g["group"]
                      and x.get("section", "target") == g["section"])
            fam = core.COMPUTE_FAMILY[sg.get("attn_format", "bf16")]
        t_s += fl / (peaks[fam]["tflops"] * 1e12)
    return t_s * 1e3


class Invariants(unittest.TestCase):
    def test_decode_invariants_across_bundled_models(self):
        configs = [
            ("glm53", None, MI308X, 8, 1, 6, (1, 4, 8)),
            ("dsv41", "fp8_attention", MI308X, 4, 4, 6, (1, 8)),
            ("dsv41", "bf16_attention", MI308X, 4, 4, 6, (1, 8)),
            ("dsv41", "fp8_attention_mono", MI308X, 4, 4, 6, (8,)),
            ("qwen3-4b", None, A30, 1, 1, 1, (1, 8, 16)),
            ("qwen3-1.7b", None, A30, 1, 1, 1, (1, 16)),
            ("ergo", None, MI308X, 8, 8, 1, (1, 8)),
        ]
        for name, scen, dev, tp, ep, rows, batches in configs:
            m = sf.Model(name, scen)
            for b in batches:
                with self.subTest(model=name, scenario=scen, batch=b):
                    res = sf.decode_step(m, dev, tp=tp, ep=ep, batch=b, ctx=8192, rows=rows)
                    st = sf.kernel_estimate(m, dev, res, tp=tp, ep=ep, batch=b, rows=rows)
                    # t_compute_ms == sum FLOPs / peak
                    want_cmp = _expected_compute_ms(m, dev, res)
                    self.assertAlmostEqual(res["t_compute_ms"], want_cmp, places=9)
                    # roofline and +AR monotonicity
                    self.assertAlmostEqual(res["roofline_ms"], max(res["t_mem_ms"], res["t_compute_ms"]), places=12)
                    self.assertGreaterEqual(res["roofline_plus_comm_ms"], res["roofline_ms"])
                    self.assertAlmostEqual(res["roofline_plus_comm_ms"], res["roofline_ms"] + res["t_comm_ms"], places=12)
                    # non-negative all-reduce
                    self.assertGreaterEqual(res["t_comm_ms"], 0.0)
                    if res["allreduce"]["us_each"] is not None:
                        self.assertGreaterEqual(res["allreduce"]["us_each"], 0.0)
                    # sum of class ms == kernel_est_ms (within 4-decimal rounding per class)
                    cls_sum = sum(v["ms"] for v in st["classes"].values())
                    self.assertAlmostEqual(cls_sum, st["kernel_est_ms"], delta=len(st["classes"]) * 1e-4 + 1e-9)
                    # gemm_shares sum to 1.0 whenever GEMMs contribute non-zero time
                    gsh = st["gemm_shares"]
                    if st["gemm_ms_by_source"]:
                        self.assertAlmostEqual(sum(gsh.values()), 1.0, places=9)
                        for v in gsh.values():
                            self.assertGreaterEqual(v, 0.0)
                            self.assertLessEqual(v, 1.0)
                        self.assertAlmostEqual(st["gemm_measured_share"], gsh.get("measured", 0.0), places=12)
                        self.assertAlmostEqual(st["gemm_nearest_share"], gsh.get("nearest-shape", 0.0), places=12)
                        self.assertAlmostEqual(st["gemm_analytical_share"], gsh.get("analytical", 0.0), places=12)

    def test_prefill_invariants(self):
        for name, scen, dev, tp, ep in [
            ("glm53", None, MI308X, 8, 1),
            ("dsv41", "fp8_attention", MI308X, 4, 4),
            ("qwen3-4b", None, A30, 1, 1),
        ]:
            m = sf.Model(name, scen)
            res = sf.prefill_step(m, dev, tp=tp, ep=ep, chunk=4096, cached=4096)
            self.assertAlmostEqual(res["t_compute_ms"], _expected_compute_ms(m, dev, res), places=8)
            self.assertGreaterEqual(res["roofline_plus_comm_ms"], res["roofline_ms"])
            self.assertGreaterEqual(res["t_comm_ms"], 0.0)
            run = sf.prefill_run(m, dev, tp=tp, ep=ep, new=16384, chunk=8192, cached=0)
            self.assertGreaterEqual(run["roofline_plus_comm_ms"], run["roofline_ms"])
            if run["gemm_shares"]:
                self.assertAlmostEqual(sum(run["gemm_shares"].values()), 1.0, places=9)
            for step in run["steps"]:
                cls_sum = sum(v["ms"] for v in step["classes"].values())
                self.assertAlmostEqual(cls_sum, step["kernel_est_ms"], delta=len(step["classes"]) * 1e-4 + 1e-9)

    def test_pinned_glm53_b1_roofline_three_read_rates(self):
        case = json.loads((CASES / "glm53-hot8k-b1-census.json").read_text(encoding="utf-8"))
        chk = sf.check_case(case, MI308X)
        self.assertAlmostEqual(chk["roofline_ms"], 3.9807, places=3)
        self.assertAlmostEqual(chk["roofline_plus_comm_ms"], 5.5168, places=3)
        self.assertEqual(chk["roofline_gap"], 8.50)
        self.assertEqual(chk["roofline_plus_comm_gap"], 6.13)
        rbw = chk["roofline_by_bandwidth"]
        self.assertAlmostEqual(rbw["stream"]["roofline_ms"], 6.2741, places=3)
        self.assertAlmostEqual(rbw["stream"]["roofline_gap"], 5.39, places=2)
        self.assertAlmostEqual(rbw["fitted"]["roofline_gap"], 8.50, places=2)
        self.assertAlmostEqual(rbw["board"]["roofline_gap"], 9.19, places=2)
        # --stream mode matches stream micro-benchmark bandwidth strictly.
        m = sf.Model("glm53")
        rs = sf.decode_step(m, MI308X, tp=8, ep=1, batch=1, ctx=8192, rows=6,
                            touch_pairs=case["routing"]["touch_pairs"], stream=True)
        self.assertAlmostEqual(rs["bandwidth_gbps"], MI308X["hbm_read_microbench_gbps"], places=3)
        self.assertAlmostEqual(rs["roofline_ms"], 6.2741, places=3)
        with self.assertRaises(sf.ServedfloorError):
            sf.decode_step(m, MI308X, tp=8, ep=1, batch=1, ctx=8192, board=True, stream=True)

    def test_single_batch_attention_table_never_marks_other_batch_measured(self):
        # Single-batch (B=4) table covering ctx 1024..32768 -> batch*ctx in [4096, 131072].
        # Querying B=8, ctx=4096 has batch*ctx = 32768 (inside product range), yet B=8 was never measured.
        rows = [
            [4, 1, 1024, 32, 8, 128, 15.0, 2048.0, 512.0],
            [4, 1, 32768, 32, 8, 128, 200.0, 2048.0, 512.0],
        ]
        _, src_same = core.attn_lookup(rows, A30, "attn_x", 4, 1, 8192, 32, 8, 128, 2048.0, 512.0)
        _, src_diff = core.attn_lookup(rows, A30, "attn_x", 8, 1, 4096, 32, 8, 128, 2048.0, 512.0)
        _, src_b1 = core.attn_lookup(rows, A30, "attn_x", 1, 1, 16384, 32, 8, 128, 2048.0, 512.0)
        self.assertEqual(src_same, "measured")
        self.assertEqual(src_diff, "extrapolated")
        self.assertEqual(src_b1, "extrapolated")

    def test_draft_measured_routing_and_upper_bounds(self):
        m = sf.Model("glm53")
        r_unif = sf.decode_step(m, MI308X, tp=8, ep=1, batch=4, ctx=8192, rows=6)
        r_draft = sf.decode_step(m, MI308X, tp=8, ep=1, batch=4, ctx=8192, rows=6, draft_touch=16.0)
        r_drank = sf.decode_step(m, MI308X, tp=8, ep=1, batch=4, ctx=8192, rows=6, draft_rank_touch=16.0)
        self.assertEqual(r_unif["draft_routing"], "uniform")
        self.assertEqual(r_draft["draft_routing"], "measured")
        self.assertEqual(r_drank["draft_routing"], "measured")
        self.assertEqual(r_draft["bytes_per_rank"]["draft:expert"], r_drank["bytes_per_rank"]["draft:expert"])
        self.assertNotEqual(r_unif["bytes_per_rank"]["draft:expert"], r_draft["bytes_per_rank"]["draft:expert"])
        # Prefill draft_touch works too.
        p_unif = sf.prefill_step(m, MI308X, tp=8, ep=1, chunk=128, cached=0)
        p_draft = sf.prefill_step(m, MI308X, tp=8, ep=1, chunk=128, cached=0, draft_touch=16.0)
        self.assertLess(p_draft["bytes_per_rank"]["draft:expert"], p_unif["bytes_per_rank"]["draft:expert"])
        # Upper bounds rejected cleanly (target and draft, TP and EP).
        with self.assertRaises(sf.ServedfloorError):
            sf.decode_step(m, MI308X, tp=8, ep=1, batch=1, ctx=8192, rows=6, touch=999999)
        with self.assertRaises(sf.ServedfloorError):
            sf.decode_step(m, MI308X, tp=8, ep=1, batch=1, ctx=8192, rows=6, draft_touch=257)
        dsv = sf.Model("dsv41")
        with self.assertRaises(sf.ServedfloorError):
            sf.decode_step(dsv, MI308X, tp=4, ep=4, batch=1, ctx=8192, rows=6, rank_touch=97)  # 384/4 = 96
        with self.assertRaises(sf.ServedfloorError):
            sf.decode_step(dsv, MI308X, tp=4, ep=4, batch=1, ctx=8192, rows=6, draft_rank_touch=33)  # 128/4 = 32
        with self.assertRaises(sf.ServedfloorError):
            sf.decode_step(m, MI308X, tp=8, ep=1, batch=1, ctx=8192, rows=6, touch_pairs=75 * 256 + 1)
        # Dense model rejects routing arguments cleanly.
        dense = sf.Model("qwen3-4b")
        with self.assertRaises(sf.ServedfloorError):
            sf.decode_step(dense, A30, tp=1, ep=1, batch=1, ctx=1024, touch=8)
        with self.assertRaises(sf.ServedfloorError):
            sf.decode_step(dense, A30, tp=1, ep=1, batch=1, ctx=1024, draft_touch=8)
        # check_case passes routing.draft_touch through and removes the draft-uniform warning.
        c = json.loads((CASES / "glm53-hot8k-b1-census.json").read_text(encoding="utf-8"))
        c["routing"]["draft_touch"] = 12.0
        chk = sf.check_case(c, MI308X)
        self.assertFalse(any("draft MoE uses uniform" in w for w in chk["warnings"]))
        # Sanity: no NaN/Inf in any bundled validate row.
        val = sf.validate_cases(sorted(CASES.glob("*.json")), MI308X)
        for row in val["cases"]:
            for k in ("roofline_ms", "roofline_plus_comm_ms", "kernel_est_ms",
                      "gemm_measured_share", "nearest_share", "analytical_share"):
                self.assertTrue(math.isfinite(row[k]), f"{row['case']}.{k}={row[k]}")


if __name__ == "__main__":
    unittest.main()
