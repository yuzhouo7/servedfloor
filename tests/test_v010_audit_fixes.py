"""Comprehensive regression & edge-case tests for all 18 v0.10.0 MI308X audit fixes (P0-1..P0-9, P1-1..P1-9)."""
from __future__ import annotations

import contextlib
import io
import json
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
            # Also include dsv41_mono_k2 (fused internal sync) and 1 extra boundary AR on rank 1 ([4,5,4,4]).
            for r in range(4):
                evs: list[dict] = []
                for s in range(3):
                    t0 = 100_000.0 + s * 30_000.0
                    k: list[tuple[str, float, float, int]] = []
                    t = 0.0
                    for call in range(4):
                        slow = 5000.0 if call == r else 0.0
                        k.append(("aiter::dsv41_mono_k2_s6_tp4", t, 50.0, 6))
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
            "aiter::dsv41_mono_k1_s6_tp4_r1_tl0_f1_i0_m0",
            "aiter::dsv41_mono_k2_s24_tp4_r1_tl0_i0_m0",
            "topk942::topK512CompactRegs",
            "sparse_attn_decode_gfx950_bf16",
            "paged_attn_bf16_v2",
        ):
            self.assertEqual(diagnose.classify_kernel(attn_name), "attention", attn_name)
        for moe_name in ("dsv41_front_kernel", "_dsv41_router_reduce_top6"):
            self.assertEqual(diagnose.classify_kernel(moe_name), "moe", moe_name)

        dsv = sf.Model("dsv41", "fp8_attention_mono")
        cls_dsv = diagnose.load_diagnose_rules(None, model=dsv)
        for other_name in (
            "Cijk_Ailk_Bljk_BBS_BH_MT16x16x512",
            "wvSplitK_hf_sml_<__hip_bfloat16>",
            "_dsv41_router_gemm_splitk",
            "_se_gu_splitk",
            "_se_swiglu_reduce",
            "_se_down_fused_add",
            "_markov_vec_step_kernel",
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

    def test_p1_1_float_rows_and_tokens_and_dsv41_mono_tables(self):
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

        sc = core.kernel_selfcheck(MI308X)["attn:attn_dsv41_mono_fp8"]
        self.assertEqual(len(sc), 3)
        self.assertLess(max(abs(x["err"]) for x in sc), 0.10)

        with tempfile.TemporaryDirectory() as td:
            p = _write_trace(Path(td) / "rank0.json", _graph_step(10_000.0, [("ck::kernel_moe_gemm_bf16", 0.0, 5000.0, 6)], corr=1))
            rep = diagnose.diagnose_traces([p], model=dsv_mono, device=MI308X, tp=4, ep=4, batch=4, ctx=98304, tokens=17)
            self.assertEqual(rep["model_reference"]["rows"], 4.25)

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

        parsed = collect.parse_moe_shape("96,1024,5120,6,fp8,0,4")
        self.assertEqual(parsed["ep"], 4)
        self.assertEqual(parsed["global_experts"], 384)

        self.assertEqual(kernelbench._moe_weight_slot_count(64 * 1024 * 1024, 160 * 1024**3, 384.0, False), 1)
        slots = kernelbench._moe_weight_slot_count(64 * 1024 * 1024, 160 * 1024**3, 384.0, True)
        self.assertGreaterEqual(slots, 6)
        tight = kernelbench._moe_weight_slot_count(100 * 1024 * 1024, 256 * 1024**2, 384.0, True)
        self.assertEqual(tight, 1)

        fake_b = mock.MagicMock()
        self.assertEqual(kernelbench._ep_masks(fake_b, {"experts": 96, "ep": 1}, ep_mask=True), (None, None, None))
        self.assertEqual(kernelbench._ep_masks(fake_b, {"experts": 96, "ep": 4}, ep_mask=False), (None, None, None))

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

    def test_p0_9_dsv41_engram_proj_is_tp_split(self):
        dsv = sf.Model("dsv41")
        self.assertIn("engram_proj", dsv.spec["parallel"]["tp_split"])
        self.assertNotIn("engram_proj", dsv.spec["parallel"]["replicated"])
        r1 = core.decode_step(dsv, MI308X, tp=1, ep=1, batch=1, ctx=8192, rows=1)
        r4 = core.decode_step(dsv, MI308X, tp=4, ep=4, batch=1, ctx=8192, rows=1)
        b1 = r1["bytes_per_rank"]["engram_proj"]
        b4 = r4["bytes_per_rank"]["engram_proj"]
        self.assertAlmostEqual(b1 / b4, 4.0, places=5)

    def test_p1_4_and_p1_8_glm53_fq2_fq3_and_c2_sharded_scenarios(self):
        est_by_scen = {}
        attn_256k = {}
        for scen in ("rocm_stock", "rocm_tuned", "rocm_c2_sharded", "rocm_fq2", "rocm_fq3"):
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
            self.assertLess(est_by_scen["rocm_fq3"][i], est_by_scen["rocm_fq2"][i])
            self.assertLess(est_by_scen["rocm_fq2"][i], est_by_scen["rocm_tuned"][i])
            self.assertLess(est_by_scen["rocm_tuned"][i], est_by_scen["rocm_stock"][i])

        self.assertEqual(sf.Model("glm53", "rocm_stock").spec["kernels"]["graphs_per_step"], 6)
        self.assertEqual(sf.Model("glm53", "rocm_fq2").spec["kernels"]["graphs_per_step"], 2)
        self.assertEqual(sf.Model("glm53", "rocm_fq3").spec["kernels"]["graphs_per_step"], 2)

        self.assertGreater(attn_256k["rocm_tuned"], 25.0)
        self.assertLess(attn_256k["rocm_c2_sharded"], 10.0)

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
        self.assertIsNone(rep.get("fit"))
        self.assertTrue(any("--replay prefill estimate" in w and "diverges" in w for w in rep["warnings"]))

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

    def test_p1_8_kernel_cli_help_schema_and_strict_validation(self):
        env = {"PYTHONPATH": str(ROOT)}
        h = subprocess.run([sys.executable, "-B", "-m", "servedfloor", "kernel", "--help"],
                           capture_output=True, text=True, cwd=ROOT, env=env)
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
                                capture_output=True, text=True, cwd=ROOT, env=env)
            self.assertNotEqual(r1.returncode, 0)
            self.assertIn("'name' instead of 'kernel'", r1.stderr)

            bad_fmt = d / "bad_fmt.jsonl"
            bad_fmt.write_text('{"kernel": "gemm1", "us": 100, "bytes": 1e6, "flops": 1e9, "format": "fp8"}\n', encoding="utf-8")
            r2 = subprocess.run([sys.executable, "-B", "-m", "servedfloor", "kernel", "--in", str(bad_fmt), "--device", "mi308x"],
                                capture_output=True, text=True, cwd=ROOT, env=env)
            self.assertNotEqual(r2.returncode, 0)
            self.assertIn("'format' instead of 'dtype'", r2.stderr)


if __name__ == "__main__":
    unittest.main()
