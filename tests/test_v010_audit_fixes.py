"""Comprehensive regression & edge-case tests for all 18 v0.10.0 MI308X audit fixes (P0-1..P0-9, P1-1..P1-9)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import servedfloor as sf
from servedfloor import arrival, collect, core, diagnose, kernelbench, rocprof, steplog, window
from servedfloor import throughput as tq

ROOT = Path(__file__).resolve().parents[1]
MI308X = sf.load_device("mi308x")


def _ev(name: str, ts: float, dur: float, *, tid: int = 1, cat: str = "kernel", corr: int = 1) -> dict:
    return {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "pid": 0, "tid": tid, "args": {"correlation": corr}}


def _graph_step(
    step_t0: float,
    kernels: list[tuple[str, float, float, int]],
    *,
    corr: int = 1,
    launch_t0: float | None = None,
    draft_kernels: list[tuple[str, float, float, int]] | None = None,
) -> list[dict]:
    """Build one HIP-graph-launched step: CPU hipGraphLaunch + device kernels (name, rel_ts, dur, tid)."""
    lt = step_t0 - 20.0 if launch_t0 is None else launch_t0
    evs = [
        {"ph": "X", "cat": "cuda_runtime", "name": "hipGraphLaunch", "ts": lt, "dur": 10.0,
         "pid": 1, "tid": 1, "args": {"correlation": corr}},
    ]
    for name, rel_ts, dur, tid in kernels:
        evs.append(_ev(name, step_t0 + rel_ts, dur, tid=tid, corr=corr))
    if draft_kernels:
        dcorr = corr + 1000
        d0 = step_t0 + min(r for _, r, _, _ in draft_kernels)
        evs.append({"ph": "X", "cat": "cuda_runtime", "name": "hipGraphLaunch", "ts": d0 - 15.0, "dur": 10.0,
                    "pid": 1, "tid": 1, "args": {"correlation": dcorr}})
        for name, rel_ts, dur, tid in draft_kernels:
            evs.append(_ev(name, step_t0 + rel_ts, dur, tid=tid, corr=dcorr))
    return evs


def _write_trace(path: Path, events: list[dict], *, base_ns: int | None = None) -> Path:
    doc: dict = {"traceEvents": events}
    if base_ns is not None:
        doc["baseTimeNanoseconds"] = base_ns
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


class P0DiagnoseAndArrivalFixes(unittest.TestCase):
    """P0-1, P0-2, P0-3, P0-4, P0-5, P1-1, P1-2, P1-3, P1-9."""

    def test_p0_1_rotating_slow_rank_comm_and_fused_sync_and_boundary_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            paths = []
            # 4 ranks, 3 steps. On each of 4 AllReduce calls, a DIFFERENT rank is slow by 5 ms
            # so every rank sums to ~5.04 ms, while true concurrent wire time is 4 * 10 us = 0.04 ms!
            # Also include fused_attn_decode (fused internal sync) and 1 extra boundary AR on rank 1 ([4,5,4,4]).
            for r in range(4):
                evs: list[dict] = []
                for s in range(3):
                    t0 = 100_000.0 + s * 30_000.0
                    k: list[tuple[str, float, float, int]] = []
                    t = 0.0
                    for call in range(4):
                        slow = 5000.0 if call == r else 0.0
                        k.append(("aiter::fused_attn_decode_k2_s6_tp4", t, 50.0, 6))
                        k.append(("lamportAllReduceWaveSplit", t + 50.0 + (5000.0 - slow), 10.0 + slow, 6))
                        t += 5070.0
                    if r == 1:
                        k.append(("lamportAllReduceWaveSplit", t + 20.0, 12.0, 6))
                    k.append(("ck::kernel_moe_gemm_bf16", t + 50.0, 200.0, 6))
                    evs.extend(_graph_step(t0, k, corr=s + 1))
                paths.append(_write_trace(d / f"rank{r}.json", evs))

            rep = diagnose.diagnose_traces(paths)
            cls = {c["class"]: c for c in rep["classes"]}
            # True wire AR is 4 * 10 us = 0.04 ms, NOT 5.04 ms!
            self.assertAlmostEqual(cls["comm"]["deskewed_ms"], 0.04, delta=0.02)
            self.assertAlmostEqual(rep["step_summary"]["wire_comm_ms"], 0.04, delta=0.02)
            # Class sum equals deskewed kernel sum (P0-2 invariant)
            cls_sum = sum(c["deskewed_ms"] for c in rep["classes"])
            self.assertAlmostEqual(cls_sum, rep["step_summary"]["deskewed_kernel_ms"], places=3)

    def test_p0_1_base_time_nanoseconds_epoch_alignment(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            r0 = _write_trace(
                d / "rank0.json",
                _graph_step(10_000.0, [
                    ("ck::kernel_moe_gemm_bf16", 0.0, 100.0, 6),
                    ("lamportAllReduceWaveSplit", 100.0, 5015.0, 6),
                ], corr=1),
                base_ns=1_000_000_000,
            )
            r1 = _write_trace(
                d / "rank1.json",
                _graph_step(9_000.0, [
                    ("ck::kernel_moe_gemm_bf16", 0.0, 5100.0, 6),
                    ("lamportAllReduceWaveSplit", 5100.0, 15.0, 6),
                ], corr=1),
                base_ns=1_001_000_000,
            )
            rep = diagnose.diagnose_traces([r0, r1])
            self.assertAlmostEqual(rep["step_summary"]["wire_comm_ms"], 0.015, delta=0.005)

    def test_p0_2_target_vs_draft_comm_separation_and_sum_invariant(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            paths = []
            for r in range(2):
                evs: list[dict] = []
                for s in range(3):
                    t0 = 10_000.0 + s * 10_000.0
                    wait_t = 200.0 if r == 0 else 0.0
                    wait_d = 300.0 if r == 1 else 0.0
                    target_k = [
                        ("ck::kernel_moe_gemm_bf16", 0.0, 100.0 + (200.0 - wait_t), 6),
                        ("ck::kernel_moe_gemm_bf16", 310.0, 100.0, 6),
                        ("lamportAllReduceWaveSplit", 410.0 + (200.0 - wait_t), 30.0 + wait_t, 6),
                        ("act_and_mul_kernel", 650.0, 50.0, 6),
                        ("act_and_mul_kernel", 700.0, 50.0, 6),
                    ]
                    draft_k = [
                        ("ck::kernel_moe_gemm_draft", 800.0, 50.0 + (300.0 - wait_d), 6),
                        ("lamportAllReduceWaveSplit", 850.0 + (300.0 - wait_d), 20.0 + wait_d, 6),
                    ]
                    evs.extend(_graph_step(t0, target_k, corr=s + 1, draft_kernels=draft_k))
                paths.append(_write_trace(d / f"rank{r}.json", evs))

            rep = diagnose.diagnose_traces(paths)
            cls = {c["class"]: c for c in rep["classes"]}
            self.assertAlmostEqual(rep["step_summary"]["wire_comm_ms"], cls["comm"]["deskewed_ms"], places=4)
            self.assertAlmostEqual(rep["step_summary"]["wire_comm_ms"], 0.03, delta=0.005)
            self.assertAlmostEqual(rep["step_summary"]["draft_wire_comm_ms"], 0.02, delta=0.005)
            cls_sum = sum(c["deskewed_ms"] for c in rep["classes"])
            self.assertAlmostEqual(cls_sum, rep["step_summary"]["deskewed_kernel_ms"], places=3)

    def test_p0_3_builtin_and_model_diagnose_rules_and_user_precedence(self):
        for attn_name in (
            "aiter::fused_attn_decode_k1_s6_tp4",
            "aiter::fused_attn_decode_k2_s24_tp4",
            "topk942::topK512CompactRegs",
            "sparse_attn_decode_bf16",
            "paged_attn_bf16_v2",
        ):
            self.assertEqual(diagnose.classify_kernel(attn_name), "attention", attn_name)
        for moe_name in ("topkGatingSoftplusSqrt", "opus_moe_sorting_kernel"):
            self.assertEqual(diagnose.classify_kernel(moe_name), "moe", moe_name)

        dsv = sf.Model("dsv41", "fp8_attention_mono")
        cls_dsv = diagnose.load_diagnose_rules(None, model=dsv)
        for other_name in (
            "Cijk_Ailk_Bljk_BBS_BH_MT16x16x512",
            "wvSplitK_hf_sml_<__hip_bfloat16>",
            "kernel_gemm_xdl_cshuffle_v3",
            "fp8gemm_blockscale_tn",
            "act_and_mul_kernel",
            "dynamic_per_group_scaled_quant_kernel",
        ):
            self.assertEqual(cls_dsv(other_name), "other", other_name)

        glm = sf.Model("glm53")
        cls_glm = diagnose.load_diagnose_rules(None, model=glm)
        self.assertEqual(cls_glm("Cijk_Ailk_Bljk_BBS_BH_MT16x16x512"), "gemm")

        with tempfile.TemporaryDirectory() as td:
            rpath = Path(td) / "user.toml"
            rpath.write_text('[[rule]]\nclass = "gemm"\npattern = "Cijk_"\n', encoding="utf-8")
            cls_user = diagnose.load_diagnose_rules(rpath, model=dsv)
            self.assertEqual(cls_user("Cijk_Ailk_Bljk_BBS_BH_MT16x16x512"), "gemm")

    def test_p0_4_diagnose_unprofiled_amplification_and_arrival_step_norm_and_skew_split(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            paths = []
            # 2 ranks, 5 steps in span; host submit differs by 15 ms, device arrival differs by 4 us!
            # Each step takes ~10 ms profiled vs 5 ms unprofiled -> ~2.0x > 1.5x -> profiler_amplified.
            for r in range(2):
                evs: list[dict] = []
                for s in range(5):
                    t0 = 100_000.0 + s * 12_000.0
                    lt = t0 - (15_000.0 if r == 0 else 20.0)
                    k = [
                        ("ck::kernel_moe_gemm_bf16", 0.0, 9950.0, 6),
                        ("lamportAllReduceWaveSplit", 9950.0 + (4.0 if r == 1 else 0.0), 50.0 - (4.0 if r == 1 else 0.0), 6),
                    ]
                    evs.extend(_graph_step(t0, k, corr=s + 1, launch_t0=lt))
                paths.append(_write_trace(d / f"rank{r}.json", evs))

            rep = diagnose.diagnose_traces(paths, unprofiled_ms=5.0)
            self.assertTrue(rep["step_summary"]["profiler_amplified"])
            self.assertTrue(rep["step_summary"]["wire_comm_withheld"])
            self.assertGreater(rep["step_summary"]["profile_over_unprofiled"], 1.5)

            rep_ok = diagnose.diagnose_traces(paths, unprofiled_ms=9.5)
            self.assertFalse(rep_ok["step_summary"]["profiler_amplified"])
            self.assertFalse(rep_ok["step_summary"]["wire_comm_withheld"])

            with self.assertRaises(sf.ServedfloorError):
                diagnose.diagnose_traces(paths, unprofiled_ms=0.0)

            arr = arrival.analyze_arrival(paths, unprofiled_ms=5.0)
            amp = arr["profiler_amplification"]
            self.assertEqual(amp["steps_in_span"], 5)
            self.assertLess(amp["profile_over_unprofiled"], 3.0)
            self.assertGreater(amp["profile_over_unprofiled"], 1.8)
            split = arr["skew_split"]
            self.assertGreater(split["host_submit_skew"]["median_us"], 10_000.0)
            self.assertLess(split["device_arrival_skew"]["median_us"], 50.0)
            self.assertTrue(split["host_skew_absorbed"])

    def test_p0_5_diff_withholds_untrusted_waterfall_and_passes_clean_ab(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            a_clean = [_write_trace(d / f"a{r}.json", _graph_step(10_000.0, [("ck::kernel_moe_gemm_bf16", 0.0, 2000.0, 6)], corr=1)) for r in range(2)]
            b_clean = [_write_trace(d / f"b{r}.json", _graph_step(10_000.0, [("ck::kernel_moe_gemm_bf16", 0.0, 1500.0, 6)], corr=1)) for r in range(2)]
            diff_ok = diagnose.diff_traces(a_clean, b_clean)
            self.assertFalse(diff_ok["summary"]["withheld"])
            self.assertAlmostEqual(diff_ok["summary"]["delta_ms"], -0.5, delta=0.02)
            self.assertIsNotNone(diff_ok["summary"]["speedup_pct"])

            a_skew = [
                _write_trace(d / "as0.json", _graph_step(10_000.0, [
                    ("ck::kernel_moe_gemm_bf16", 0.0, 200.0, 6),
                    ("lamportAllReduceWaveSplit", 200.0, 10020.0, 6),
                ], corr=1)),
                _write_trace(d / "as1.json", _graph_step(10_000.0, [
                    ("ck::kernel_moe_gemm_bf16", 0.0, 10200.0, 6),
                    ("lamportAllReduceWaveSplit", 10200.0, 20.0, 6),
                ], corr=1)),
            ]
            diff_skew = diagnose.diff_traces(a_skew, b_clean)
            self.assertTrue(diff_skew["summary"]["withheld"])
            self.assertTrue(any("skew_dominated" in r for r in diff_skew["summary"]["withheld_reasons"]))
            self.assertIsNone(diff_skew["summary"]["speedup_pct"])
            self.assertTrue(all(c["share_of_gain_pct"] is None for c in diff_skew["waterfall"]))

            diff_amp = diagnose.diff_traces(a_clean, b_clean, base_unprofiled_ms=0.5)
            self.assertTrue(diff_amp["summary"]["withheld"])
            self.assertTrue(any("profiler_amplified" in r for r in diff_amp["summary"]["withheld_reasons"]))

    def test_p1_1_float_rows_and_tokens_and_fused_mla_tables(self):
        dsv_mono = sf.Model("dsv41", "fp8_attention_mono")
        r_flt = core.decode_step(dsv_mono, MI308X, tp=4, ep=4, batch=4, ctx=98304, rows=4.25)
        self.assertEqual(r_flt["rows"], 4.25)
        k_flt = core.kernel_estimate(dsv_mono, MI308X, r_flt, tp=4, ep=4, batch=4, rows=4.25)
        self.assertGreater(k_flt["classes"]["attention"]["ms"], 5.5)

        with self.assertRaises(sf.ServedfloorError) as cm:
            core.decode_step(dsv_mono, MI308X, tp=4, ep=4, batch=4, ctx=8192, rows=0.5)
        self.assertIn("--rows must be >= 1", str(cm.exception))

        pf = core.prefill_run(dsv_mono, MI308X, tp=4, ep=4, new=8192, chunk=8192)
        self.assertGreater(pf["gemm_measured_share"], 0.70)

        sc = core.kernel_selfcheck(MI308X)["attn:attn_fused_mla_fp8"]
        self.assertEqual(len(sc), 3)
        self.assertLess(max(abs(x["err"]) for x in sc), 0.10)

        with tempfile.TemporaryDirectory() as td:
            p = _write_trace(Path(td) / "rank0.json", _graph_step(10_000.0, [("ck::kernel_moe_gemm_bf16", 0.0, 5000.0, 6)], corr=1))
            rep = diagnose.diagnose_traces([p], model=dsv_mono, device=MI308X, tp=4, ep=4, batch=4, ctx=98304, tokens=17)
            self.assertEqual(rep["model_reference"]["rows"], 4.25)
            with self.assertRaises(sf.ServedfloorError):
                diagnose.diagnose_traces([p], model=dsv_mono, device=MI308X, tp=4, ep=4, batch=4, ctx=98304, tokens=2)

    def test_p1_2_include_memops_and_phase_prefill(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            dec_evs = _graph_step(10_000.0, [("ck::kernel_moe_gemm_bf16", 0.0, 500.0, 6)], corr=1)
            dec_evs.append(_ev("__amd_rocclr_copyBuffer.kd", 10_520.0, 180.0, tid=6, cat="gpu_memcpy", corr=1))
            p_dec = _write_trace(d / "dec_rank0.json", dec_evs)

            r_no = diagnose.diagnose_traces([p_dec], include_memops=False)
            r_yes = diagnose.diagnose_traces([p_dec], include_memops=True)
            self.assertEqual(r_no["memops_included"], 0)
            self.assertGreaterEqual(r_yes["memops_included"], 1)
            self.assertGreater(r_yes["step_summary"]["deskewed_kernel_ms"], r_no["step_summary"]["deskewed_kernel_ms"] + 0.15)

            pf_evs = [
                _ev("Cijk_Ailk_Bljk_BBS_BH_MT128x128x64", 10_000.0, 6_000.0, tid=6, corr=1),
                _ev("flydsl_fp8_mqa_logits_prefill", 16_010.0, 4_000.0, tid=6, corr=2),
                _ev("ck::kernel_moe_gemm_bf16", 20_020.0, 5_000.0, tid=6, corr=3),
            ]
            p_pf = _write_trace(d / "pf_rank0.json", pf_evs)
            r_pf = diagnose.diagnose_traces([p_pf], phase="prefill")
            self.assertEqual(r_pf["phase"], "prefill")
            self.assertGreaterEqual(r_pf["step_summary"]["deskewed_kernel_ms"], 14.9)

            with self.assertRaises(sf.ServedfloorError):
                diagnose.diagnose_traces([p_dec], phase="bogus")

    def test_p1_3_hints_use_untruncated_full_name(self):
        long_preshuf = "aiter::gemm_a8w8_extremely_long_prefix_padding_0123456789_blockscale_b_preshuffle_kernel"
        h_preshuf = diagnose._hint_for_kernel(long_preshuf[:50], "gemm", 25.0, 2.3, raw_name=long_preshuf)
        self.assertIn("pre-shuffled", h_preshuf)
        self.assertNotIn("try pre-shuffled", h_preshuf)

        wv = "wvSplitK_hf_sml_<__hip_bfloat16>"
        h_wv = diagnose._hint_for_kernel(wv, "other", 60.0, 2.3, raw_name=wv)
        self.assertIn("BF16", h_wv)
        self.assertNotIn("FP8", h_wv)

        wuk = "_fused_wuk_bf16_k128"
        h_wuk = diagnose._hint_for_kernel(wuk, "other", 15.0, 2.3, raw_name=wuk)
        self.assertIn("BF16", h_wuk)
        self.assertNotIn("FP8", h_wuk)

        topk = "topk_per_row_decode_k2048"
        h_topk = diagnose._hint_for_kernel(topk, "attention", 40.0, 2.3, raw_name=topk)
        self.assertIn("indexer top-k", h_topk)

        # Non-GEMM kernels templated on BFloat16 in `other` must NOT be mislabeled as BF16 GEMM/BMM!
        act_raw = "_ZN4vllm18act_and_mul_kernelIN3c108BFloat16E"
        h_act = diagnose._hint_for_kernel("vllm::act_and_mul_kernel", "other", 6.3, 2.3, raw_name=act_raw)
        self.assertNotIn("BF16 GEMM", h_act)
        self.assertNotIn("FP8 GEMM", h_act)
        self.assertIn("SiLU-and-mul", h_act)

        ew_raw = "void at::native::vectorized_elementwise_kernel<8, c10::BFloat16>"
        h_ew = diagnose._hint_for_kernel("at::native::vectorized_elementwise_kernel", "other", 12.0, 2.3, raw_name=ew_raw)
        self.assertNotIn("BF16 GEMM", h_ew)
        self.assertNotIn("FP8 GEMM", h_ew)
        self.assertIn("elementwise", h_ew)

    def test_p1_9_multi_stream_overlap_and_critical_path(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p_conc = _write_trace(d / "conc_rank0.json", _graph_step(10_000.0, [
                ("ck::kernel_moe_gemm_bf16", 0.0, 1000.0, 6),
                ("act_and_mul_kernel", 100.0, 400.0, 4),
            ], corr=1))
            r_conc = diagnose.diagnose_traces([p_conc])
            ms = r_conc["multi_stream"]
            self.assertAlmostEqual(ms["multi_stream_overlap_ms"], 0.4, delta=0.01)
            self.assertAlmostEqual(ms["deskewed_critical_path_ms"], 1.0, delta=0.01)
            self.assertTrue(any(h["class"] == "other" for h in ms["high_overlap_classes"]))

            p_ser = _write_trace(d / "ser_rank0.json", _graph_step(10_000.0, [
                ("ck::kernel_moe_gemm_bf16", 0.0, 1000.0, 6),
                ("act_and_mul_kernel", 1000.0, 400.0, 6),
            ], corr=1))
            r_ser = diagnose.diagnose_traces([p_ser])
            self.assertAlmostEqual(r_ser["multi_stream"]["multi_stream_overlap_ms"], 0.0, delta=0.001)
            self.assertEqual(r_ser["multi_stream"]["high_overlap_classes"], [])

            # Same class (`other`) overlapping itself across 2 streams must NOT double-count overlap!
            p_self = _write_trace(d / "self_rank0.json", _graph_step(10_000.0, [
                ("act_and_mul_kernel", 0.0, 500.0, 6),
                ("dynamic_per_group_scaled_quant_kernel", 0.0, 500.0, 4),
            ], corr=1))
            r_self = diagnose.diagnose_traces([p_self])
            ms_self = r_self["multi_stream"]
            self.assertAlmostEqual(ms_self["multi_stream_overlap_ms"], 0.5, delta=0.01)
            self.assertLessEqual(ms_self["per_class_overlap"]["other"]["overlap_ms"], ms_self["multi_stream_overlap_ms"] + 0.001)
            self.assertAlmostEqual(ms_self["per_class_overlap"]["other"]["overlap_ms"], 0.5, delta=0.01)

    def test_p0_1_and_p1_2_ep_moe_imbalance_not_fused_sync_and_hybrid_piecewise_prefill(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 1) Synchronized 2-rank trace: coherent AR barrier + imbalanced EP MoE compute (5 ms vs 2 ms).
            # EP MoE imbalance is real compute, NOT fused-sync skew!
            ep_paths = [
                _write_trace(d / "ep_rank0.json", _graph_step(10_000.0, [
                    ("ck::kernel_moe_gemm_bf16", 0.0, 5000.0, 6),
                    ("lamportAllReduceWaveSplit", 5000.0, 20.0, 6),
                ], corr=1)),
                _write_trace(d / "ep_rank1.json", _graph_step(10_000.0, [
                    ("ck::kernel_moe_gemm_bf16", 0.0, 2000.0, 6),
                    ("lamportAllReduceWaveSplit", 2000.0, 3020.0, 6),
                ], corr=1)),
            ]
            rep_ep = diagnose.diagnose_traces(ep_paths)
            cls_ep = {c["class"]: c for c in rep_ep["classes"]}
            # Median of (5.0, 2.0) = 3.5 ms (NOT stripped down to 2.0 ms min/overlap as fake fused-sync!)
            self.assertAlmostEqual(cls_ep["moe"]["deskewed_ms"], 3.5, delta=0.05)
            self.assertAlmostEqual(rep_ep["step_summary"]["fused_sync_rank_skew_ms"], 0.0, delta=0.01)
            self.assertAlmostEqual(rep_ep["step_summary"]["wire_comm_ms"], 0.02, delta=0.005)

            # 2) Hybrid eager + piecewise-graph prefill (like DSV4.1 SWA bounded replay) where rank 0 has
            # 15 ms internal profiler host pauses between eager kernels and rank 1 does not.
            pf_paths = []
            for r in range(2):
                evs: list[dict] = []
                t = 10_000.0
                for chunk in range(2):
                    # Large eager segment (110 kernels) with 15 ms internal host pauses on rank 0
                    for i in range(110):
                        evs.append(_ev("Cijk_Alik_Bljk_BBS_MT128x128x64", t, 600.0, tid=6, corr=1000 + chunk * 200 + i))
                        t += 600.0 + (15_000.0 if (r == 0 and i in (30, 70)) else 5.0)
                    # Small piecewise replay graph (20 kernels)
                    g_corr = 5000 + chunk
                    evs.append({"ph": "X", "cat": "cuda_runtime", "name": "hipGraphLaunch", "ts": t - 10.0, "dur": 10.0,
                                "pid": 1, "tid": 1, "args": {"correlation": g_corr}})
                    for _ in range(20):
                        evs.append(_ev("ck::kernel_moe_gemm_bf16", t, 500.0, tid=6, corr=g_corr))
                        t += 505.0
                    t += 200_000.0
                pf_paths.append(_write_trace(d / f"pf_rank{r}.json", evs))

            dsv = sf.Model("dsv41", "fp8_attention_mono")
            rep_pf = diagnose.diagnose_traces(pf_paths, model=dsv, device=MI308X, tp=4, ep=4, phase="prefill")
            self.assertEqual(rep_pf["steps_aligned"], 2)
            cls_pf = {c["class"]: c for c in rep_pf["classes"]}
            # Decode-only Cijk_->other rule is skipped in prefill, so dense GEMMs stay in `gemm` (~66 ms)
            # AND piecewise graph MoE (~10 ms) is preserved rather than dropped!
            self.assertAlmostEqual(cls_pf["gemm"]["deskewed_ms"], 66.0, delta=0.5)
            self.assertAlmostEqual(cls_pf["moe"]["deskewed_ms"], 10.0, delta=0.5)

            # 3) Eager prefill arrival step count: 1 step with 20 ms of compute between collectives must count as 1 step!
            eager_arr_paths = []
            for r in range(2):
                evs = []
                t = 10_000.0
                for layer in range(5):
                    evs.append(_ev("ck::kernel_moe_gemm_bf16", t, 20_000.0, tid=6, corr=layer * 2 + 1))
                    t += 20_000.0
                    evs.append(_ev("ncclDevKernel_AllReduce", t + (50.0 if r == 1 else 0.0), 500.0 - (50.0 if r == 1 else 0.0),
                                   tid=6, corr=layer * 2 + 2))
                    t += 500.0
                eager_arr_paths.append(_write_trace(d / f"arr_pf_rank{r}.json", evs))
            arr_pf = arrival.analyze_arrival(eager_arr_paths, unprofiled_ms=80.0)
            self.assertEqual(arr_pf["mode"], "eager")
            self.assertEqual(arr_pf["steps_aligned"], 1)
            self.assertEqual(arr_pf["profiler_amplification"]["steps_in_span"], 1)
            self.assertGreater(arr_pf["profiler_amplification"]["profile_over_unprofiled"], 1.2)
            self.assertTrue(arr_pf["profiler_amplification"]["amplified"])


class P0CollectThroughputRocprofModelFixes(unittest.TestCase):
    """P0-6, P0-7, P0-8, P0-9, P1-4, P1-5, P1-6, P1-7, P1-8."""

    def test_p0_6_mtp5_grid_ep_metadata_cold_mall_slots_and_ep_masks(self):
        mtp5 = {6, 12, 18, 24, 30, 36, 42}
        self.assertTrue(mtp5 <= set(collect.DEFAULT_M))
        self.assertTrue(mtp5 <= set(collect.MOE_TOKENS))
        self.assertTrue(mtp5 <= set(collect.BMM_M))

        shapes = collect.moe_shapes("dsv41", tp=4, ep=4)
        tgt = next(s for s in shapes if "target" in s["label"])
        self.assertEqual(tgt["ep"], 4)
        self.assertEqual(tgt["global_experts"], 384)
        self.assertEqual(tgt["experts"], 96)

        parsed = collect.parse_moe_shape("96,6,1536,5120,fp8,0,4")
        self.assertEqual(parsed["ep"], 4)
        self.assertEqual(parsed["global_experts"], 384)

        self.assertEqual(kernelbench._moe_weight_slot_count(64 * 1024 * 1024, 160 * 1024**3, 384.0, False), 1)
        slots = kernelbench._moe_weight_slot_count(64 * 1024 * 1024, 160 * 1024**3, 384.0, True)
        self.assertGreaterEqual(slots, 6)
        tight = kernelbench._moe_weight_slot_count(100 * 1024 * 1024, 256 * 1024**2, 384.0, True)
        self.assertEqual(tight, 1)

        # Small-T cold-MALL chain length scales up so active bytes across chained rotated calls exceed 384 MiB.
        self.assertGreaterEqual(kernelbench._moe_cold_chain_len(38 * 1024 * 1024, 384.0, 2, True), 11)
        self.assertEqual(kernelbench._moe_cold_chain_len(38 * 1024 * 1024, 384.0, 2, False), 8)

        # Balanced Zipf ranks under EP4 give local rank [0, 96) ~25% of total probability mass (not 85%!).
        z_ranks = kernelbench._balanced_zipf_ranks(384, 96, 1.1)
        self.assertEqual(sorted(z_ranks), list(range(1, 385)))
        local_mass = sum(r ** (-1.1) for r in z_ranks[:96])
        total_mass = sum(r ** (-1.1) for r in z_ranks)
        self.assertAlmostEqual(local_mass / total_mass, 0.25, delta=0.05)

        fake_b = mock.MagicMock()
        self.assertEqual(kernelbench._ep_masks(fake_b, {"experts": 96, "ep": 1}, ep_mask=True), (None, None, None))
        self.assertEqual(kernelbench._ep_masks(fake_b, {"experts": 96, "ep": 4}, ep_mask=False), (None, None, None))

        # Pure-Python verification of _shift_local_routed_ids (works even without torch installed).
        class _Arr(list):
            def __lt__(self, other):
                return [x < other for x in self]

            def __add__(self, other):
                return _Arr([x + other for x in self])

            def __mod__(self, other):
                return _Arr([x % other for x in self])

        class _FakeTorch:
            @staticmethod
            def where(cond, a, b):
                return _Arr([x if c else y for c, x, y in zip(cond, a, b)])

        fake_b.torch = _FakeTorch()
        # local_routed=64, fused shared=64, remote=[65..256]
        sample_ids = _Arr([0, 60, 63, 64, 65, 200])
        shifted_py = kernelbench._shift_local_routed_ids(fake_b, sample_ids, 7, 64)
        self.assertEqual(list(shifted_py), [7, 3, 6, 64, 65, 200])
        self.assertIs(kernelbench._shift_local_routed_ids(fake_b, sample_ids, 0, 64), sample_ids)

        # Test real CPU torch routing if torch is installed: EP4 + Zipf + shared_fused keeps shared experts local!
        try:
            import torch
        except ImportError:
            torch = None
        if torch is not None:
            b_cpu = collect.Bench("cpu")
            _, ids_z, _, _ = kernelbench.routing(b_cpu, 64, 384, 6, distribution="zipf", zipf_alpha=1.1, local_experts=96)
            local_frac = float((ids_z < 96).float().mean().item())
            self.assertGreater(local_frac, 0.15)
            self.assertLess(local_frac, 0.40)

            _, ids_sf, _, dist_sf = kernelbench.routing(b_cpu, 16, 257, 9, shared_fused=1, local_experts=65)
            # Fused shared expert sits at slot 64 (inside local [0, 65)), never masked out at slot 256!
            self.assertTrue(bool((ids_sf[:, -1] == 64).all().item()))
            self.assertGreaterEqual(dist_sf, 1)

            shifted = kernelbench._shift_local_routed_ids(b_cpu, ids_sf, 7, 64)
            self.assertTrue(bool((shifted[:, -1] == 64).all().item()))
            self.assertTrue(bool(((shifted >= 65) == (ids_sf >= 65)).all().item()))

    def test_p0_7_throughput_replay_and_calibrated_profile_and_no_inverted_disclaimer(self):
        dsv = sf.Model("dsv41", "fp8_attention_mono")
        pf_std, _ = tq.prefill_est(dsv, MI308X, tp=4, ep=4, new=8192, cached=0, chunk=8192, replay=False)
        pf_rep, _ = tq.prefill_est(dsv, MI308X, tp=4, ep=4, new=8192, cached=0, chunk=8192, replay=True, indexer_tables=True)
        self.assertLess(pf_rep, pf_std * 0.70)

        w_rep = tq.Workload(dsv, MI308X, tp=4, ep=4, rows=6, input_len=8192, cached=0, output=1024, replay=True, indexer_tables=True)
        cal = tq.calibration(dsv, MI308X, tp=4, ep=4, rows=6, replay=True, indexer_tables=True)
        rows = tq.predict(w_rep, cal, [1], 3.5)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            tq.print_prediction(w_rep, cal, rows)
        out = buf.getvalue()
        self.assertIn("calibrated_profile:", out)
        self.assertNotIn("0.68-0.93x", out)

    def test_p0_8_rocprof_stratified_comm_wait_preserves_long_legitimate_collectives(self):
        def _rocprof_doc(dispatches: list[dict]) -> dict:
            return {
                "rocprofiler-sdk-tool": [{
                    "metadata": {"pid": 100},
                    "kernel_symbols": [
                        {"kernel_id": 1, "formatted_kernel_name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL"},
                        {"kernel_id": 2, "formatted_kernel_name": "lamportAllReduceWaveSplit"},
                    ],
                    "buffer_records": {"kernel_dispatch": dispatches},
                }]
            }

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 100 legitimate 1.8 ms AllReduces + 1 short 20 us barrier -> must NOT strip 178 ms!
            dispatches = []
            t = 1_000_000
            for _ in range(100):
                dispatches.append({"dispatch_info": {"kernel_id": 1}, "start_timestamp": t, "end_timestamp": t + 1_800_000})
                t += 2_000_000
            dispatches.append({"dispatch_info": {"kernel_id": 1}, "start_timestamp": t, "end_timestamp": t + 20_000})
            f1 = d / "long_ok.json"
            f1.write_text(json.dumps(_rocprof_doc(dispatches)), encoding="utf-8")
            s = rocprof.summarize_file(f1)
            self.assertAlmostEqual(s["comm_wait_ms"], 0.0, delta=0.01)
            self.assertAlmostEqual(s["class_ms"]["comm"], 180.02, delta=0.05)

            # Bimodal staggered waits (10x 15 us + 2x 25 ms spin-waits) ARE still stripped!
            waits = []
            t = 1_000_000
            for _ in range(10):
                waits.append({"dispatch_info": {"kernel_id": 2}, "start_timestamp": t, "end_timestamp": t + 15_000})
                t += 100_000
            for _ in range(2):
                waits.append({"dispatch_info": {"kernel_id": 2}, "start_timestamp": t, "end_timestamp": t + 25_000_000})
                t += 30_000_000
            f2 = d / "waits.json"
            f2.write_text(json.dumps(_rocprof_doc(waits)), encoding="utf-8")
            sw = rocprof.summarize_file(f2)
            self.assertGreater(sw["comm_wait_ms"], 45.0)

            # 100x 12 ms RDMA ARs + 6x 20 us barriers AND 50x 1.8 ms + 20x 20 us must BOTH be preserved!
            disps_12ms = [{"dispatch_info": {"kernel_id": 1}, "start_timestamp": i * 15_000_000, "end_timestamp": i * 15_000_000 + 12_000_000} for i in range(100)]
            disps_12ms += [{"dispatch_info": {"kernel_id": 1}, "start_timestamp": (100 + i) * 15_000_000, "end_timestamp": (100 + i) * 15_000_000 + 20_000} for i in range(6)]
            f3 = d / "rdma_12ms.json"
            f3.write_text(json.dumps(_rocprof_doc(disps_12ms)), encoding="utf-8")
            s3 = rocprof.summarize_file(f3)
            self.assertAlmostEqual(s3["comm_wait_ms"], 0.0, delta=0.01)
            self.assertAlmostEqual(s3["class_ms"]["comm"], 1200.12, delta=0.1)

            disps_mix = [{"dispatch_info": {"kernel_id": 1}, "start_timestamp": i * 3_000_000, "end_timestamp": i * 3_000_000 + 1_800_000} for i in range(50)]
            disps_mix += [{"dispatch_info": {"kernel_id": 1}, "start_timestamp": (50 + i) * 3_000_000, "end_timestamp": (50 + i) * 3_000_000 + 20_000} for i in range(20)]
            f4 = d / "mix_1p8ms.json"
            f4.write_text(json.dumps(_rocprof_doc(disps_mix)), encoding="utf-8")
            s4 = rocprof.summarize_file(f4)
            self.assertAlmostEqual(s4["comm_wait_ms"], 0.0, delta=0.01)
            self.assertAlmostEqual(s4["class_ms"]["comm"], 90.4, delta=0.1)

            # Incomplete rank set (2 of expect_ranks=4) both spinning 25 ms for an untraced rank MUST NOT protect waits!
            sub_inc = d / "incomplete_wait"
            sub_inc.mkdir()
            (sub_inc / "rank0.json").write_text(json.dumps(_rocprof_doc(waits)), encoding="utf-8")
            (sub_inc / "rank1.json").write_text(json.dumps(_rocprof_doc(waits)), encoding="utf-8")
            s_inc = rocprof.summarize_dir(sub_inc, expect_ranks=4)
            self.assertFalse(s_inc["complete"])
            self.assertGreater(s_inc["ranks"][0]["comm_wait_ms"], 45.0)

            # All-stalled wide-spread stratum (e.g. single-rank staggered-window excerpt: 17x cross_device_reduce
            # spanning 2.57..224.3 ms + 1 fast 36 us / 1 waited 21 ms allgather) MUST strip waits cleanly!
            stalled_doc = {
                "rocprofiler-sdk-tool": [{
                    "metadata": {"pid": 101},
                    "kernel_symbols": [
                        {"kernel_id": 1, "formatted_kernel_name": "_ZN5aiter26cross_device_reduce_2stageEv"},
                        {"kernel_id": 2, "formatted_kernel_name": "ddaAllGatherIpc"},
                    ],
                    "buffer_records": {"kernel_dispatch": []},
                }]
            }
            st_disps = stalled_doc["rocprofiler-sdk-tool"][0]["buffer_records"]["kernel_dispatch"]
            t = 1_000_000
            st_disps.append({"dispatch_info": {"kernel_id": 2, "grid_size": 12288}, "start_timestamp": t, "end_timestamp": t + 36_000})
            t += 100_000
            st_disps.append({"dispatch_info": {"kernel_id": 2, "grid_size": 4608}, "start_timestamp": t, "end_timestamp": t + 21_020_000})
            t += 22_000_000
            for dur_ms in (2.57, 23.3, 23.5, 23.7, 24.2, 24.6, 46.8, 47.0, 47.6, 47.6, 47.8, 47.8, 47.8, 47.8, 54.9, 166.8, 224.3):
                dur_ns = int(dur_ms * 1_000_000)
                st_disps.append({"dispatch_info": {"kernel_id": 1, "grid_size": 30720}, "start_timestamp": t, "end_timestamp": t + dur_ns})
                t += dur_ns + 500_000
            f_st = d / "all_stalled.json"
            f_st.write_text(json.dumps(stalled_doc), encoding="utf-8")
            s_st = rocprof.summarize_file(f_st)
            self.assertEqual(s_st["comm_wait_calls"], 18)
            self.assertGreater(s_st["comm_wait_ms"], 10 * s_st["class_ms"]["comm"])
            self.assertLess(s_st["comm_median_ms"], 1.0)

    def test_p0_9_dsv41_engram_proj_is_tp_split(self):
        dsv = sf.Model("dsv41")
        self.assertIn("engram_proj", dsv.spec["parallel"]["tp_split"])
        self.assertNotIn("engram_proj", dsv.spec["parallel"]["replicated"])
        r1 = core.decode_step(dsv, MI308X, tp=1, ep=1, batch=1, ctx=8192, rows=1)
        r4 = core.decode_step(dsv, MI308X, tp=4, ep=4, batch=1, ctx=8192, rows=1)
        b1 = r1["bytes_per_rank"]["engram_proj"]
        b4 = r4["bytes_per_rank"]["engram_proj"]
        self.assertAlmostEqual(b1 / b4, 4.0, places=5)

    def test_p1_4_and_p1_8_glm53_sharded_and_fused_mtp_scenarios(self):
        est_by_scen = {}
        attn_256k = {}
        for scen in ("rocm_stock", "rocm_tuned", "rocm_sharded_indexer", "rocm_fused_mtp", "rocm_fused_mtp_topk"):
            m = sf.Model("glm53", scen)
            est_by_scen[scen] = []
            for b in (1, 4, 8):
                r = core.decode_step(m, MI308X, tp=8, ep=1, batch=b, ctx=8192, rows=6)
                k = core.kernel_estimate(m, MI308X, r, tp=8, ep=1, batch=b, rows=6)
                est_by_scen[scen].append(k["kernel_est_ms"])
            r256 = core.decode_step(m, MI308X, tp=8, ep=1, batch=8, ctx=262144, rows=6)
            k256 = core.kernel_estimate(m, MI308X, r256, tp=8, ep=1, batch=8, rows=6)
            attn_256k[scen] = k256["classes"]["attention"]["ms"]

        for i in range(3):
            self.assertLess(est_by_scen["rocm_fused_mtp_topk"][i], est_by_scen["rocm_fused_mtp"][i])
            self.assertLess(est_by_scen["rocm_fused_mtp"][i], est_by_scen["rocm_tuned"][i])
            self.assertLess(est_by_scen["rocm_tuned"][i], est_by_scen["rocm_stock"][i])

        self.assertEqual(sf.Model("glm53", "rocm_stock").spec["kernels"]["graphs_per_step"], 6)
        self.assertEqual(sf.Model("glm53", "rocm_fused_mtp").spec["kernels"]["graphs_per_step"], 2)
        self.assertEqual(sf.Model("glm53", "rocm_fused_mtp_topk").spec["kernels"]["graphs_per_step"], 2)

        self.assertGreater(attn_256k["rocm_tuned"], 25.0)
        self.assertLess(attn_256k["rocm_sharded_indexer"], 10.0)

    def test_p1_5_mi308x_mfma_vs_stream_hbm_split(self):
        self.assertAlmostEqual(MI308X["hbm_read_mfma_gbps"], 4924.3, places=1)
        self.assertAlmostEqual(MI308X["hbm_read_stream_gbps"], 3124.3, places=1)
        t_stream = core.kernel_tag(MI308X, us=100.0, nbytes=100e6, flops=0.0, fmt=None)
        t_mfma = core.kernel_tag(MI308X, us=100.0, nbytes=100e6, flops=1e12, fmt="bf16")
        self.assertAlmostEqual(t_stream["hbm_read_gbps_ref"], 3124.3, places=1)
        self.assertEqual(t_stream["hbm_read_kind"], "stream")
        self.assertAlmostEqual(t_mfma["hbm_read_gbps_ref"], 4924.3, places=1)
        self.assertEqual(t_mfma["hbm_read_kind"], "mfma")

        r = core.decode_step(sf.Model("glm53"), MI308X, tp=8, ep=1, batch=4, ctx=8192, rows=6)
        self.assertGreater(r["t_mem_op_aware_ms"], r["t_mem_ms"])

    def test_p1_6_steplog_decode_bucketing_multiprompt_and_replay_warning(self):
        rows = [
            {"idx": 0, "ctx_reqs": 1, "ctx_tokens": 8192, "gen_reqs": 0, "gen_tokens": 0, "ms": 535.0},
            {"idx": 1, "ctx_reqs": 1, "ctx_tokens": 8192, "gen_reqs": 0, "gen_tokens": 0, "ms": 545.0},
            *[{"idx": 2 + i, "ctx_reqs": 0, "ctx_tokens": 0, "gen_reqs": 1, "gen_tokens": 6, "ms": 14.4} for i in range(10)],
            {"idx": 12, "ctx_reqs": 1, "ctx_tokens": 8192, "gen_reqs": 0, "gen_tokens": 0, "ms": 538.0},
            {"idx": 13, "ctx_reqs": 1, "ctx_tokens": 8192, "gen_reqs": 0, "gen_tokens": 0, "ms": 548.0},
            *[{"idx": 14 + i, "ctx_reqs": 0, "ctx_tokens": 0, "gen_reqs": 4, "gen_tokens": 24, "ms": 21.5} for i in range(10)],
        ]
        rep = steplog.analyse(rows)
        dsv = sf.Model("dsv41", "fp8_attention_mono")
        steplog.estimate(rows, dsv, MI308X, tp=4, ep=4, replay=True)
        cmp = steplog.compare(rows, rep, replay=True)

        buckets = {(b["gen_reqs"], b["gen_tokens"]): b for b in cmp["decode"]["buckets"]}
        self.assertIn((1, 6), buckets)
        self.assertIn((4, 24), buckets)
        self.assertIsNotNone(buckets[(1, 6)]["est_ms"])
        self.assertIsNotNone(buckets[(4, 24)]["est_ms"])
        self.assertTrue(rep["multi_prompt_detected"])
        self.assertNotIn("slope_ms_per_kpos", rep["by_kind"]["prefill"])
        self.assertEqual(rep["by_kind"]["prefill"].get("slope_withheld_reason"), "multi_prompt_no_continuous_segment")
        self.assertTrue(any("--replay prefill estimate" in w and "diverges" in w for w in rep["warnings"]))

        # Partial/corrupt pure-decode row with gen_tokens < gen_reqs must not crash decode_step.
        edge_rows = [{"idx": 0, "ctx_reqs": 0, "ctx_tokens": 0, "gen_reqs": 4, "gen_tokens": 2, "ms": 18.0}]
        steplog.analyse(edge_rows)
        steplog.estimate(edge_rows, dsv, MI308X, tp=4, ep=4)
        self.assertGreater(edge_rows[0]["est_ms"], 0.0)

    def test_p1_7_window_judge_prefill_contamination_and_queueing(self):
        # Clean decode window with before (0..20) and after (30..50)
        clean = [
            {"t": 0.0, "steps": 0, "running": 4, "waiting": 0, "prompt_tokens": 1000, "preemptions": 0},
            {"t": 20.0, "steps": 500, "running": 4, "waiting": 0, "prompt_tokens": 1000, "preemptions": 0},
            {"t": 25.0, "steps": 625, "running": 4, "waiting": 0, "prompt_tokens": 1000, "preemptions": 0},
            {"t": 30.0, "steps": 750, "running": 4, "waiting": 0, "prompt_tokens": 1000, "preemptions": 0},
            {"t": 50.0, "steps": 1250, "running": 4, "waiting": 0, "prompt_tokens": 1000, "preemptions": 0},
        ]
        dirty = [
            {"t": 0.0, "steps": 0, "running": 4, "waiting": 0, "prompt_tokens": 1000, "preemptions": 0},
            {"t": 20.0, "steps": 500, "running": 4, "waiting": 0, "prompt_tokens": 1000, "preemptions": 0},
            {"t": 25.0, "steps": 625, "running": 4, "waiting": 2, "prompt_tokens": 1000, "preemptions": 0},
            {"t": 30.0, "steps": 750, "running": 4, "waiting": 2, "prompt_tokens": 1000, "preemptions": 0},
            {"t": 50.0, "steps": 1250, "running": 4, "waiting": 2, "prompt_tokens": 101000, "preemptions": 0},
        ]
        res_clean = window.judge(clean, t0=20.0, t1=30.0, window_s=20.0)
        self.assertTrue(res_clean["usable"], res_clean)

        res_dirty = window.judge(dirty, t0=20.0, t1=30.0, window_s=20.0)
        self.assertFalse(res_dirty["usable"])
        self.assertTrue(any("PREFILL_CONTAMINATION" in p for p in res_dirty["problems"]))
        self.assertTrue(any("QUEUEING_DETECTED" in p for p in res_dirty["problems"]))

        res_waived = window.judge(dirty, t0=20.0, t1=30.0, window_s=20.0, allow_mixed=True, max_waiting=2)
        self.assertTrue(res_waived["usable"], res_waived)

        # Mid-window counter reset after a prefill jump must still flag PREFILL_CONTAMINATION.
        reset_after = [
            {"t": 0.0, "steps": 0, "running": 4, "waiting": 0, "prompt_tokens": 1000},
            {"t": 20.0, "steps": 500, "running": 4, "waiting": 0, "prompt_tokens": 1000},
            {"t": 25.0, "steps": 625, "running": 4, "waiting": 0, "prompt_tokens": 1000},
            {"t": 30.0, "steps": 750, "running": 4, "waiting": 0, "prompt_tokens": 1000},
            {"t": 40.0, "steps": 1000, "running": 4, "waiting": 0, "prompt_tokens": 51000},
            {"t": 50.0, "steps": 1250, "running": 4, "waiting": 0, "prompt_tokens": 0},
        ]
        res_reset = window.judge(reset_after, t0=20.0, t1=30.0, window_s=20.0)
        self.assertFalse(res_reset["usable"])
        self.assertTrue(any("PREFILL_CONTAMINATION" in p for p in res_reset["problems"]))

    def test_p1_8_kernel_cli_help_schema_and_strict_validation(self):
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        h = subprocess.run([sys.executable, "-B", "-m", "servedfloor", "kernel", "--help"],
                           capture_output=True, text=True, encoding="utf-8", cwd=ROOT, env=env)
        self.assertEqual(h.returncode, 0)
        self.assertIn("kernel", h.stdout)
        self.assertIn("dtype", h.stdout)
        self.assertIn("not 'name'", h.stdout)
        self.assertIn("not 'format'", h.stdout)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            bad_name = d / "bad_name.jsonl"
            bad_name.write_text('{"name": "gemm1", "us": 100, "bytes": 1e6, "flops": 1e9, "dtype": "fp8"}\n', encoding="utf-8")
            r1 = subprocess.run([sys.executable, "-B", "-m", "servedfloor", "kernel", "--in", str(bad_name), "--device", "mi308x"],
                                capture_output=True, text=True, encoding="utf-8", cwd=ROOT, env=env)
            self.assertNotEqual(r1.returncode, 0)
            self.assertIn("'name' instead of 'kernel'", r1.stderr)

            bad_fmt = d / "bad_fmt.jsonl"
            bad_fmt.write_text('{"kernel": "gemm1", "us": 100, "bytes": 1e6, "flops": 1e9, "format": "fp8"}\n', encoding="utf-8")
            r2 = subprocess.run([sys.executable, "-B", "-m", "servedfloor", "kernel", "--in", str(bad_fmt), "--device", "mi308x"],
                                capture_output=True, text=True, encoding="utf-8", cwd=ROOT, env=env)
            self.assertNotEqual(r2.returncode, 0)
            self.assertIn("'format' instead of 'dtype'", r2.stderr)


if __name__ == "__main__":
    unittest.main()
