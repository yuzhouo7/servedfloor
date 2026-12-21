"""Unit tests for servedfloor.diagnose (multi-rank skew separation, prefill filtering, PMC ingestion, CLI)."""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import tempfile
import unittest
from pathlib import Path

import servedfloor as sf
from servedfloor import core
from servedfloor import diagnose as D


def _make_trace(rank: int, *, ar_dur_us: float, mono_dur_us: float, host_gap_us: float,
                include_prefill: bool = False, n_steps: int = 3, gemm_us: float = 0, draft_us: float = 200) -> dict:
    """Synthetic Kineto trace: target and draft graphs, optional prefill burst, rank skew."""
    events = []
    t = 1_000_000.0
    corr = 100
    for step in range(n_steps):
        # Optional prefill burst between step 0 and step 1; diagnose must drop it.
        if include_prefill and step == 1:
            t += 20_000.0
            for _ in range(120):
                corr += 1
                events.append({"ph": "X", "cat": "cuda_runtime", "name": "hipLaunchKernel",
                               "ts": t, "dur": 1.0, "args": {"correlation": corr}})
                events.append({"ph": "X", "cat": "kernel", "name": "ck::kernel_gemm_prefill",
                               "ts": t, "dur": 500.0, "args": {"correlation": corr}})
                t += 500.0
            t += 20_000.0

        # Target decode graph (10 kernels)
        corr += 1
        events.append({"ph": "X", "cat": "cuda_runtime", "name": "hipGraphLaunch",
                       "ts": t, "dur": 50.0, "args": {"correlation": corr}})
        for _ in range(4):
            events.append({"ph": "X", "cat": "kernel",
                           "name": "_ZN5aiter50fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_ps_32x256E.kd",
                           "ts": t, "dur": 1000.0, "args": {"correlation": corr}})
            t += 1000.0
        for _ in range(2):
            events.append({"ph": "X", "cat": "kernel",
                           "name": "_ZN5aiter34fused_attn_k2_s48_tp4_r2_tl0_i0_m0E.kd",
                           "ts": t, "dur": mono_dur_us, "args": {"correlation": corr}})
            t += mono_dur_us
        for _ in range(2):
            events.append({"ph": "X", "cat": "kernel",
                           "name": "_ZN5aiter32lamportAllReduceTwoShotWaveSplitIDF16bLi4EEEv",
                           "ts": t, "dur": ar_dur_us, "args": {"correlation": corr}})
            t += ar_dur_us
        for _ in range(2):
            events.append({"ph": "X", "cat": "kernel",
                           "name": "_ZN5aiter37dynamic_per_group_scaled_quant_kernelIDF16bEv",
                           "ts": t, "dur": 25.0, "args": {"correlation": corr}})
            t += 25.0

        if gemm_us:
            events.append({"ph": "X", "cat": "kernel", "name": "_bf16_splitk_gemm_kernel.kd",
                           "ts": t, "dur": gemm_us, "args": {"correlation": corr}})
            t += gemm_us

        # Host gap before the draft graph (a single-rank profiler stall goes here)
        t += host_gap_us

        # Draft graph (2 kernels)
        corr += 1
        events.append({"ph": "X", "cat": "cuda_runtime", "name": "hipGraphLaunch",
                       "ts": t, "dur": 20.0, "args": {"correlation": corr}})
        events.append({"ph": "X", "cat": "kernel",
                       "name": "_ZN2ck15kernel_moe_gemm_draftEv",
                       "ts": t, "dur": draft_us, "args": {"correlation": corr}})
        t += draft_us
        events.append({"ph": "X", "cat": "kernel",
                       "name": "_ZN5aiter32lamportAllReduceTwoShotWaveSplitIDF16bLi4EEEv",
                       "ts": t, "dur": 20.0, "args": {"correlation": corr}})
        t += 20.0
        t += 5000.0
    return {"traceEvents": events}


class DiagnoseUnitTests(unittest.TestCase):
    def test_demangle_and_classify(self):
        self.assertEqual(D.normalize_kernel_name("_ZN5aiter34fused_attn_k2_s48_tp4_r2_tl0_i0_m0E.kd"),
                         "aiter::fused_attn_k2_s48_tp4_r2_tl0_i0_m0")
        self.assertEqual(D.normalize_kernel_name("_ZN2ck15kernel_moe_gemmINS_1XEEEv"), "ck::kernel_moe_gemm")
        self.assertEqual(D.classify_kernel("_ZN5aiter32lamportAllReduceTwoShotWaveSplitIDF16bLi8EEEv"), "comm")
        self.assertEqual(D.classify_kernel("_ZN5aiter50fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_ps_32x256E.kd"), "moe")
        self.assertEqual(D.classify_kernel("_ZN5aiter36mla_a8w8_qh16_qseqlen1_gqaratio16_psE.kd"), "attention")
        self.assertEqual(D.classify_kernel("_ZN5aiter34fused_attn_k2_s48_tp4_r2_tl0_i0_m0E.kd"), "attention")
        self.assertEqual(D.classify_kernel("fused_attn_fwd"), "attention")
        for n in ("_fwd_kernel", "_fwd_kernel.kd", "_fwd_kernel_alibi", "_fwd_kernel_stage1", "_fwd_grouped_kernel_stage1",
                  "_fwd_kernel_stage2", "_attn_fwd"):
            self.assertEqual(D.classify_kernel(n), "attention", n)
        for n in ("_fwd_kernel_ep_scatter_1", "_fwd_kernel_ep_gather"):  # vLLM's EP MoE scatter/gather
            self.assertNotEqual(D.classify_kernel(n), "attention", n)
        # Sparse-attention top-k for prefill chunks is attention, like its decode form; MoE gating top-k stays MoE.
        for n in ("vllm::top_k_per_row_prefill", "topk_per_row_prefill_kernel", "radix_topk_one_block_prefill_kernel",
                  "radix_topk_one_block_decode_kernel", "vllm::topKPerRowDecode"):
            self.assertEqual(D.classify_kernel(n), "attention", n)
        self.assertEqual(D.classify_kernel("topkGatingSoftmax"), "moe")
        for name in ("MoeSortingMultiPhaseKernel_P0_v2", "opus_moe_sorting_entry"):
            self.assertEqual(D.classify_kernel(name), "moe", name)
        # KV-cache writes stay with the small kernels ("other"), as core books them; not a prefill-only class.
        self.assertEqual(D.classify_kernel("reshape_and_cache_flash_kernel"), "other")
        self.assertEqual(D.classify_kernel("swap_blocks"), "other")
        self.assertEqual(D.classify_kernel("void wvSplitK_hf_sml_<__hip_bfloat16, 64, 2, 16, 8, 2, 1>(int, int, int)"), "gemm")
        self.assertEqual(D.classify_kernel("void wvSplitKQ_hf_sml_<__hip_fp8_e4m3, 64, 2>(int)"), "gemm")
        self.assertEqual(D.classify_kernel("void LLGemm1_kernel<__hip_bfloat16, 16>(...)"), "gemm")
        self.assertEqual(D.classify_kernel("Cijk_attn_proj_MT64x64x64"), "gemm")  # an attention projection GEMM stays a GEMM
        self.assertEqual(D.classify_kernel("Cijk_Ailk_Bljk_BBS_MT384x48x64_MI16x16x1"), "gemm")
        self.assertEqual(D.classify_kernel("_ZN5aiter37dynamic_per_group_scaled_quant_kernelEv"), "other")
        # Absorbed-MLA W_UK / W_UV batched GEMMs fused with their rope / quantise epilogues are GEMMs.
        self.assertEqual(D.classify_kernel("_fused_wuk_rope_quant_pad16_kernel.kd"), "gemm")
        self.assertEqual(D.classify_kernel("_fused_wuv_fp8_quant_1x128_col_kernel.kd"), "gemm")
        # CUDA (vLLM on an A30): cuBLAS GEMMs, FlashAttention split-KV and its combine, cuBLASLt split-K reduce, KV write
        self.assertEqual(D.classify_kernel("ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn"), "gemm")
        self.assertEqual(D.classify_kernel("void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64>>"), "attention")
        self.assertEqual(D.classify_kernel("void flash::flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128>>"), "attention")
        self.assertEqual(D.classify_kernel("void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16>"), "other")
        self.assertEqual(D.classify_kernel("void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16>"), "other")
        # Indexer top-2048 per row is attention under any of its names; the router's top-k is not.
        for name in ("void vllm::topKPerRowDecode<1024, true, false, true>(float const*)",
                     "topk_per_row_decode_k2048_w64_v0_s0", "radix_topk_one_block_decode_mixed_k2048_b1024_w64_v0_s0"):
            self.assertEqual(D.classify_kernel(name), "attention", name)
        self.assertEqual(D.classify_kernel("void aiter::topk_reg_kernel<float, 4, true>"), "moe")
        self.assertEqual(D.classify_kernel("_sigmoid_bias_flat_topk_kernel"), "other")

    def test_rocm_preshuffled_and_split_k_gemms(self):
        from servedfloor.rocprof import load_rules

        raw = "_ZN5aiter42fp8gemm_bf16_blockscale_BpreShuffle_48x128E.kd"
        for classify in (D.classify_kernel, load_rules()[0]):
            for name in (raw, D.normalize_kernel_name(raw), raw.replace("48x128", "32x128"),
                         "_bf16_splitk_gemm_kernel.kd"):
                self.assertEqual(classify(name), "gemm", name)
            self.assertEqual(classify("_bf16_splitk_reduce_kernel.kd"), "other")
            self.assertEqual(classify("_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle.kd"), "attention")
            self.assertEqual(classify("moe_gemm_fp8gemm_bf16_blockscale"), "moe")
            self.assertEqual(classify("allreduce_splitk_gemm_kernel"), "comm")

    def test_below_roof_does_not_report_utilization(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rank0.pt.trace.json"
            p.write_text(json.dumps(_make_trace(0, ar_dur_us=100, mono_dur_us=300, host_gap_us=200)), encoding="utf-8")
            for touch in (None, 200):
                rep = D.diagnose_traces([p], model=sf.Model("glm53"), device=sf.load_device("mi308x"),
                                        tp=8, batch=8, rows=6, rank_touch=touch)
                moe = next(c for c in rep["classes"] if c["class"] == "moe")
                self.assertLess(moe["above_roofline_ms"], 0)
                self.assertTrue(moe["below_model_floor"])
                self.assertIsNone(moe["roofline_eff_pct"])
                self.assertIsNone(moe["achieved_gbps"])
                self.assertIsNone(rep["model_reference"]["roofline_eff_pct"])
                self.assertIsNone(rep["gap_waterfall"])
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    D.print_report(rep)
                self.assertIn("below model floor", buf.getvalue())
                self.assertEqual("--rank-touch" in buf.getvalue(), touch is None)
                self.assertNotIn("Zipfian", buf.getvalue())

    def test_family_medians_cannot_override_class_mismatch(self):
        # Per-step MoE totals 3, 3, 4 ms: median 3 ms, but the two family medians add to 4 ms.
        events = []
        for step, durations in enumerate(((3000, 0), (0, 3000), (2000, 2000))):
            t = step * 50_000
            for name, dur in zip(("moe_gemm_a", "moe_gemm_b", "kernel_gemm"), (*durations, 5000)):
                if dur:
                    events.append({"cat": "kernel", "name": name, "ts": t, "dur": dur})
                    t += dur
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rank0.pt.trace.json"
            p.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
            rep = D.diagnose_traces([p], model=sf.Model("glm53"), device=sf.load_device("mi308x"), batch=1)
        self.assertFalse(rep["model_reference"]["below_model_floor"])
        self.assertIsNone(rep["model_reference"]["achieved_step_gbps"])
        moe = next(c for c in rep["classes"] if c["class"] == "moe")
        self.assertEqual(moe["deskewed_ms"], 3.0)
        self.assertTrue(moe["below_model_floor"])
        kernels = [k for k in rep["all_kernels"] if k["class"] == "moe"]
        self.assertEqual(sum(k["deskewed_ms"] for k in kernels), 4.0)
        self.assertTrue(all(k["roofline_share_ms"] is None for k in kernels))

    def test_multirank_skew_separation_and_prefill_drop(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            # Ranks 0 and 1 wait 500 ms inside AR and 20 ms inside the fused attention kernel for rank 2, which has a 500 ms host stall
            specs = [
                (0, 500_000.0, 20_000.0, 100.0),
                (1, 500_000.0, 20_000.0, 100.0),
                (2, 15.0, 250.0, 500_000.0),
            ]
            for rid, ar_us, mono_us, gap_us in specs:
                rdir = root / f"rank{rid}"
                rdir.mkdir()
                with gzip.open(rdir / "step.pt.trace.json.gz", "wt", encoding="utf-8") as f:
                    json.dump(_make_trace(rid, ar_dur_us=ar_us, mono_dur_us=mono_us,
                                          host_gap_us=gap_us, include_prefill=True, n_steps=3), f)

            # Optional rocprofv3 PMC CSV summary
            pmc = root / "pmc.csv"
            pmc.write_text(
                "Kernel_Name,VALUUtilization,L2CacheHit\n"
                "_ZN5aiter50fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_ps_32x256E.kd,64.5,41.2\n"
            , encoding="utf-8")

            dev = sf.load_device("mi308x")
            rep = D.diagnose_traces([root], model=sf.Model("glm53"), device=dev, tp=8, ep=1,
                                    batch=1, ctx=8192, rows=6, pmc_path=pmc, top_n=10)

            self.assertEqual(rep["ranks"], 3)
            self.assertEqual(rep["steps_aligned"], 3)
            self.assertEqual(rep["prefill_chunks_dropped"], 1)

            ss = rep["step_summary"]
            # Wire AR is target comm only (2*15 us = 0.03 ms); draft AR (20 us = 0.02 ms) is reported separately
            # in draft_wire_comm_ms and booked in the draft class bucket without double counting.
            self.assertAlmostEqual(ss["wire_comm_ms"], 0.03, places=2)
            self.assertAlmostEqual(ss["draft_wire_comm_ms"], 0.02, places=2)
            self.assertGreater(ss["comm_rank_skew_ms"], 900.0)
            # Fused-sync attention-kernel skew (~39.5 ms) stripped out
            self.assertGreater(ss["fused_sync_rank_skew_ms"], 35.0)
            # Host gap min_rank = 0.1 ms, max_rank = 500 ms
            self.assertAlmostEqual(ss["min_rank_host_gap_ms"], 0.1, places=2)
            self.assertAlmostEqual(ss["max_rank_host_gap_ms"], 500.0, places=1)
            # De-skewed step: ~4.9 ms (4.0 MoE + 0.5 mono + 0.05 AR + 0.05 quant + 0.2 draft + 0.1 host gap)
            self.assertAlmostEqual(ss["deskewed_step_ms"], 4.9, delta=0.2)

            # PMC attached to MoE kernel
            top_by_name = {k["kernel"]: k for k in rep["top_bottlenecks"]}
            moe_k = top_by_name["aiter::fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_ps_32x256"]
            self.assertEqual(moe_k["pmc"]["VALUUtilization"], 64.5)
            self.assertEqual(moe_k["pmc"]["L2CacheHit"], 41.2)

            # CLI round-trip with --json
            out_json = root / "diag.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = core.main(["diagnose", str(root), "--model", "glm53", "--device", "mi308x",
                                "--pmc", str(pmc), "--json", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertIn("skew separation:", buf.getvalue())
            self.assertIn("PMC(L2CacheHit=41.2", buf.getvalue())
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8"))["schema"], "servedfloor-diagnose/v1")

    def test_single_rank_and_eager_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rank0.pt.trace.json"
            ev = [
                {"ph": "X", "cat": "kernel", "name": "ck::kernel_gemm_xdl", "ts": 100.0, "dur": 500.0},
                {"ph": "X", "cat": "kernel", "name": "ck::kernel_gemm_xdl", "ts": 610.0, "dur": 500.0},
                {"ph": "X", "cat": "kernel", "name": "ck::kernel_gemm_xdl", "ts": 50_000.0, "dur": 500.0},
                {"ph": "X", "cat": "kernel", "name": "ck::kernel_gemm_xdl", "ts": 50_510.0, "dur": 500.0},
            ]
            p.write_text(json.dumps({"traceEvents": ev}), encoding="utf-8")
            rep = D.diagnose_traces([p])
            self.assertEqual(rep["ranks"], 1)
            self.assertEqual(rep["steps_aligned"], 2)
            self.assertAlmostEqual(rep["step_summary"]["deskewed_kernel_ms"], 1.0, places=2)

    def test_eager_trace_keeps_step_ratios_with_a_draft_model(self):
        # No graphs: the draft pass is not separable, so its zero is not a class below its floor.
        events = []
        for step in range(3):
            t = step * 100_000
            for name, dur in (("moe_gemm_a", 12_000), ("kernel_gemm", 8000), ("mla_a8w8_qh16", 5000), ("sampler", 3000)):
                events.append({"cat": "kernel", "name": name, "ts": t, "dur": dur})
                t += dur
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rank0.pt.trace.json"
            p.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
            rep = D.diagnose_traces([p], model=sf.Model("glm53"), device=sf.load_device("mi308x"), tp=8, batch=1, rows=6)
        draft = next(c for c in rep["classes"] if c["class"] == "draft")
        self.assertGreater(draft["roofline_ms"], 0)
        self.assertFalse(draft["below_model_floor"])
        self.assertIsNotNone(rep["model_reference"]["roofline_eff_pct"])
        self.assertIsNotNone(rep["gap_waterfall"])

    def test_empty_trace_raises_clean_error(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rank0.pt.trace.json"
            p.write_text(json.dumps({"traceEvents": []}), encoding="utf-8")
            with self.assertRaises(core.ServedfloorError):
                D.diagnose_traces([p])

    def test_diff_traces_waterfall_and_cli(self):
        with tempfile.TemporaryDirectory() as d:
            base_dir = Path(d) / "base"
            cand_dir = Path(d) / "cand"
            base_dir.mkdir()
            cand_dir.mkdir()
            # Base: 2 ranks with skew on AR; Cand: faster MoE + eliminated quant kernel + shorter host gap.
            for r, ar_b, hg_b in ((0, 100.0, 200.0), (1, 500.0, 900.0)):
                (base_dir / f"tp{r}_rank{r}.pt.trace.json.gz").write_bytes(
                    gzip.compress(json.dumps(_make_trace(r, ar_dur_us=ar_b, mono_dur_us=300.0, host_gap_us=hg_b)).encode())
                )
            for r, ar_c, hg_c in ((0, 80.0, 50.0), (1, 400.0, 300.0)):
                tr = _make_trace(r, ar_dur_us=ar_c, mono_dur_us=200.0, host_gap_us=hg_c)
                # cand has no dynamic_per_group_scaled_quant_kernel: status ELIMINATED.
                tr["traceEvents"] = [
                    e for e in tr["traceEvents"]
                    if "dynamic_per_group_scaled_quant_kernel" not in e.get("name", "")
                ]
                (cand_dir / f"tp{r}_rank{r}.pt.trace.json.gz").write_bytes(
                    gzip.compress(json.dumps(tr).encode())
                )
            out_json = Path(d) / "diff.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = core.main([
                    "diff", str(base_dir), str(cand_dir),
                    "--model", "glm53", "--device", "mi308x",
                    "--tp", "8", "--batch", "8", "--rows", "6", "--ctx", "8192",
                    "--json", str(out_json),
                ])
            self.assertEqual(rc, 0)
            diff = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(diff["schema"], "servedfloor-diff/v1")
            self.assertGreater(diff["summary"]["saved_ms"], 0.3)
            self.assertGreater(diff["summary"]["speedup_pct"], 0.0)
            statuses = {k["kernel"]: k["status"] for k in diff["top_kernel_deltas"]}
            self.assertEqual(statuses.get("aiter::dynamic_per_group_scaled_quant_kernel"), "ELIMINATED")
            self.assertIn("per-component ablation waterfall", buf.getvalue())
            self.assertFalse(diff["summary"]["profiler_dominated"])
            self.assertTrue(any(w["share_of_gain_pct"] is not None for w in diff["waterfall"]))
            # a regression (candidate slower) still gets shares when the profiler did not dominate
            rev = D.diff_traces([cand_dir], [base_dir], model=sf.Model("glm53"), device=sf.load_device("mi308x"),
                                tp=8, batch=8, rows=6, ctx=8192)
            self.assertLess(rev["summary"]["saved_ms"], 0)
            self.assertTrue(any(w["share_of_gain_pct"] is not None for w in rev["waterfall"]))

    def test_diff_profiler_dominated_drops_shares(self):
        """When host gaps dominate the step (a stalled profiler), % gain and gap closed are withheld."""
        with tempfile.TemporaryDirectory() as d:
            dirs = {side: Path(d) / side for side in ("base", "cand")}
            for side, mono in (("base", 300.0), ("cand", 200.0)):
                dirs[side].mkdir()
                for r in (0, 1):
                    tr = _make_trace(r, ar_dur_us=100 if side == "base" else 500, mono_dur_us=mono, host_gap_us=80_000.0)
                    (dirs[side] / f"tp{r}_rank{r}.pt.trace.json.gz").write_bytes(gzip.compress(json.dumps(tr).encode()))
            diff = D.diff_traces([dirs["base"]], [dirs["cand"]], model=sf.Model("glm53"), device=sf.load_device("mi308x"),
                                 tp=8, batch=8, rows=6, ctx=8192)
            rep = D.diagnose_traces([dirs["base"]], model=sf.Model("glm53"), device=sf.load_device("mi308x"))
            self.assertTrue(rep["step_summary"]["profiler_dominated"])
            self.assertIsNone(rep["gap_waterfall"])
            self.assertFalse(any(k["class"] == "comm" for k in rep["top_bottlenecks"]))
            self.assertTrue(any(k["class"] == "comm" for k in rep["all_kernels"]))
            for key in ("roofline_eff_pct", "roofline_plus_comm_eff_pct", "achieved_step_gbps",
                        "roofline_gap", "measured_to_model"):
                self.assertIsNone(rep["model_reference"][key])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                D.print_report(rep)
            self.assertIn("step ratios withheld", buf.getvalue())
            self.assertNotIn("recoverable", buf.getvalue())
            s = diff["summary"]
            self.assertTrue(s["profiler_dominated"])
            self.assertFalse(any(k["class"] == "comm" for k in diff["top_kernel_deltas"]))
            self.assertTrue(any(w["component"] == "comm" and w["delta_ms"] > 0 for w in diff["waterfall"]))
            self.assertGreater(min(s["waiting_share"].values()), 0.5)
            self.assertIsNone(s["gap_closed_pct"])
            self.assertIsNone(s["speedup_pct"])  # the JSON summary carries no stalled-step ratio either
            self.assertTrue(all(w["share_of_gain_pct"] is None for w in diff["waterfall"]))
            att = {w["component"]: w for w in diff["waterfall"]}["attention"]
            self.assertAlmostEqual(att["delta_ms"], -0.2, places=2)  # class deltas are still reported
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                D.print_diff_report(diff)
            self.assertIn("profiler stalling graph replay", buf.getvalue())

    def test_diagnose_efficiency_and_bmm_scenario(self):
        dev = core.load_device("mi308x")
        stock = core.Model("glm53", "rocm_stock")
        tuned = core.Model("glm53", "rocm_tuned")
        with tempfile.TemporaryDirectory() as t:
            spec = Path(t) / "glm53.toml"
            src = Path(core.__file__).resolve().parent / "models"
            (Path(t) / "glm53.inventory.json").write_text((src / "glm53.inventory.json").read_text(encoding="utf-8"), encoding="utf-8")
            spec.write_text((src / "glm53.toml").read_text(encoding="utf-8") + """
[scenarios.bmm_split]
extends = "rocm_tuned"

[[scenarios.bmm_split.bmm_ops]]
name = "mla_w_uk"
batch_heads = 64
n = 512
k = 192
dtype = "bf16"
family = "bmm_bf16"
layers = 78
class = "gemm"
replaces = 'kv_b_proj\\.weight$'
""", encoding="utf-8")
            split = core.Model(spec, "bmm_split")
        for b in (1, 8):
            r_s = core.decode_step(stock, dev, tp=8, ep=1, batch=b, ctx=8192, rows=6)
            k_s = core.kernel_estimate(stock, dev, r_s, tp=8, ep=1, batch=b, rows=6)
            r_c = core.decode_step(tuned, dev, tp=8, ep=1, batch=b, ctx=8192, rows=6)
            k_c = core.kernel_estimate(tuned, dev, r_c, tp=8, ep=1, batch=b, rows=6)
            r_h = core.decode_step(split, dev, tp=8, ep=1, batch=b, ctx=8192, rows=6)
            k_h = core.kernel_estimate(split, dev, r_h, tp=8, ep=1, batch=b, rows=6)
            self.assertLess(k_c["kernel_est_ms"], k_s["kernel_est_ms"])
            self.assertEqual({o["family"] for o in k_h["bmm_ops"]}, {"bmm_bf16"})
            self.assertNotEqual(k_h["kernel_est_ms"], k_c["kernel_est_ms"])

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rank0.pt.trace.json"
            trace = _make_trace(0, ar_dur_us=100, mono_dur_us=300, host_gap_us=200, gemm_us=1200, draft_us=800)
            p.write_text(json.dumps(trace), encoding="utf-8")
            rep = D.diagnose_traces([p], model=stock, device=dev, tp=8, batch=1, rows=6, ctx=8192)
            gemm = next(c for c in rep["classes"] if c["class"] == "gemm")
            self.assertEqual(gemm["deskewed_ms"], 1.2)
            self.assertIsNotNone(rep["model_reference"]["roofline_eff_pct"])
            self.assertIsNotNone(rep["model_reference"]["achieved_step_gbps"])
            moe_row = next(c for c in rep["classes"] if c["class"] == "moe")
            self.assertIsNotNone(moe_row["roofline_eff_pct"])
            self.assertIsNotNone(moe_row["achieved_gbps"])
            gw = rep.get("gap_waterfall")
            self.assertIsNotNone(gw)
            self.assertGreater(gw["irreducible_floor_ms"], 0.0)
            self.assertGreater(gw["total_kernel_calls"], 0.0)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                D.print_report(rep, top_n=5)
            self.assertIn("hardware-limit gap waterfall", buf.getvalue())


class EagerKernelCountedOnce(unittest.TestCase):
    def test_lm_head_just_before_the_next_graph_belongs_to_one_step(self):
        """CUDA-graph decode with the LM head eager, 0.5 ms before the next step's graph (the A30 trace's shape)."""
        ev, corr, t = [], 0, 0.0
        for _ in range(6):
            corr += 1  # one graph replay: 3 kernels
            ev.append({"cat": "cuda_runtime", "name": "cudaGraphLaunch", "ts": t, "dur": 1.0, "args": {"correlation": corr}})
            for i in range(3):
                ev.append({"cat": "kernel", "name": f"ampere_bf16_s16816gemm_{i}", "ts": t + 10 + 100 * i, "dur": 90.0,
                           "args": {"correlation": corr}})
            corr += 1  # eager LM head
            ev.append({"cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": t + 400, "dur": 1.0, "args": {"correlation": corr}})
            ev.append({"cat": "kernel", "name": "ampere_bf16_s16816gemm_lmhead", "ts": t + 500, "dur": 900.0,
                       "args": {"correlation": corr}})
            t += 1900.0  # next graph starts 0.5 ms after the LM head ends
        steps = D.extract_decode_steps(ev)["steps"]
        self.assertEqual(len(steps), 6)
        self.assertEqual([st["total_kernels"] for st in steps], [4] * 6)


if __name__ == "__main__":
    unittest.main()
