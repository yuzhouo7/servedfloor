"""Unit tests for v0.9.0 additions: servedfloor arrival, diagnose fused-draft/skew/rules, hbm copy, and GEMM fallback."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from servedfloor import arrival, core, diagnose, export, rocprof, window


def _make_rank_trace(
    rank: int,
    *,
    world_size: int = 4,
    host: str = "node0",
    base_ns: int = 1_700_000_000_000_000_000,
    vllm_version: str = "0.16.0",
    graph_lags_us: list[float] | None = None,
    pre_ar_us: float = 50.0,
    ar_wire_us: float = 20.0,
    ar_name: str = "cross_device_reduce_2stage",
    eager: bool = False,
    n_graphs: int = 3,
    launch_cpu_us: float = 15.0,
    drop_first_graph: bool = False,
) -> dict:
    """Build a synthetic multi-rank Kineto trace with controllable launch lag and in-graph compute time."""
    events: list[dict] = []
    lags = graph_lags_us if graph_lags_us is not None else [0.0] * n_graphs
    for gi in range(n_graphs):
        if drop_first_graph and gi == 0:
            continue
        t_base = gi * 1000.0
        lag = lags[gi]
        corr = gi + 1
        # All ranks exit the collective barrier together at max(arrival) + ar_wire_us.
        # Caller picks rank-specific lag <= max_lag; here barrier ends at t_base + 500.0 + ar_wire_us
        # so every rank overlaps cleanly regardless of lag (for lag + pre_ar_us <= 500.0).
        launch_ts = t_base + lag
        first_k_ts = launch_ts + 5.0
        ar_ts = first_k_ts + pre_ar_us
        ar_end = t_base + 500.0 + ar_wire_us
        ar_dur = ar_end - ar_ts
        if not eager:
            events.append({
                "ph": "X", "cat": "cuda_runtime", "name": "hipGraphLaunch",
                "ts": launch_ts, "dur": launch_cpu_us, "args": {"correlation": corr},
            })
        events.append({
            "ph": "X", "cat": "kernel", "name": "ck::kernel_gemm",
            "ts": first_k_ts, "dur": pre_ar_us, "args": {"correlation": corr, "stream": 7},
        })
        events.append({
            "ph": "X", "cat": "kernel", "name": ar_name,
            "ts": ar_ts, "dur": ar_dur, "args": {"correlation": corr, "stream": 7},
        })
    return {
        "host_name": host,
        "baseTimeNanoseconds": base_ns,
        "vllm_version": vllm_version,
        "distributedInfo": {"rank": rank, "world_size": world_size},
        "traceEvents": events,
    }


class TestHbmCopyAndGemmFallback(unittest.TestCase):
    def test_hbm_copy_record_accepted_and_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rec.jsonl"
            p.write_text(
                "\n".join([
                    json.dumps({"type": "info", "device": "Test GPU", "cu": 80}),
                    json.dumps({"type": "hbm", "op": "read", "gib": 4.0, "gbps": 3100.0}),
                    json.dumps({"type": "hbm", "op": "write", "gib": 4.0, "gbps": 2900.0}),
                    json.dumps({"type": "hbm", "op": "copy", "gib": 4.0, "gbps": 2700.0}),
                    json.dumps({"type": "gemm", "family": "bf16", "m": 4096, "n": 4096, "k": 4096, "us": 600.0, "tflops": 229.0}),
                ]) + "\n",
                encoding="utf-8",
            )
            dev = core.build_device(p, None, 4000.0, "test-gpu")
            self.assertEqual(dev["hbm_read_gbps"], 3100.0)
            self.assertEqual(dev["hbm_write_gbps"], 2900.0)

    def test_gemm_family_fallback_wvsplitk_to_bf16(self):
        a30 = core.load_device("a30")
        self.assertNotIn("wvsplitk_bf16", a30["gemm_table"])
        us_fb, src_fb = core.gemm_us(a30, "wvsplitk_bf16", 1, 4096, 4096, None)
        us_bf, src_bf = core.gemm_us(a30, "bf16", 1, 4096, 4096, None)
        self.assertEqual(us_fb, us_bf)
        self.assertEqual(src_fb, src_bf)
        with self.assertRaises(core.ServedfloorError):
            core.gemm_us(a30, "nonexistent_family", 1, 4096, 4096, None)

    def test_hf_header_and_flatten_errors_wrapped(self):
        with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
            with self.assertRaises(core.ServedfloorError):
                core.inventory_from_hf("org/model", "main", "https://huggingface.co")
        with self.assertRaises(core.ServedfloorError):
            core._flatten([{"bad.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [10, 5]}}])


class TestDiagnoseV09Fixes(unittest.TestCase):
    def _build_fused_draft_trace(self, root: Path, *, draft_graphs: int = 2, calls_per_dg: int = 120, n_steps: int = 2) -> Path:
        events = []
        t = 0.0
        corr = 1
        for _ in range(n_steps):
            # Target graph (must have >= ~1.5x more kernels than each draft graph so target detection selects it)
            events.append({"ph": "X", "cat": "cuda_runtime", "name": "hipGraphLaunch",
                           "ts": t, "dur": 10.0, "args": {"correlation": corr}})
            for name, dur in [("moe_gemm", 15_000.0), ("kernel_gemm", 8_000.0), ("mla_a8w8", 5_000.0),
                              ("allreduce", 100.0)] + [("norm", 5.0)] * 250:
                events.append({"ph": "X", "cat": "kernel", "name": name, "ts": t, "dur": dur, "args": {"correlation": corr}})
                t += dur
            corr += 1
            for _dg in range(draft_graphs):
                events.append({"ph": "X", "cat": "cuda_runtime", "name": "hipGraphLaunch",
                               "ts": t, "dur": 5.0, "args": {"correlation": corr}})
                for ci in range(calls_per_dg):
                    kname = "moe_gemm" if ci == 0 else "norm"
                    dur = 1500.0 if ci == 0 else 10.0
                    events.append({"ph": "X", "cat": "kernel", "name": kname, "ts": t, "dur": dur, "args": {"correlation": corr}})
                    t += dur
                corr += 1
        path = root / "rank0.pt.trace.json"
        path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
        return path

    def test_fused_draft_graphs_compute_not_withheld(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._build_fused_draft_trace(Path(td), draft_graphs=2, calls_per_dg=120, n_steps=3)
            rep = diagnose.diagnose_traces([p], model=core.Model("glm53"), device=core.load_device("mi308x"),
                                           tp=8, batch=8, rows=6)
            ref = rep["model_reference"]
            self.assertTrue(ref["draft_graphs_fused"])
            self.assertEqual(ref["draft_graphs_median"], 2.0)
            self.assertEqual(ref["draft_passes_expected"], 5)
            draft_row = next(c for c in rep["classes"] if c["class"] == "draft")
            self.assertIsNotNone(draft_row["compute"]["useful_tflops"])
            self.assertIsNone(draft_row["compute"]["withheld_reason"])
            self.assertIsNotNone(rep["step_summary"]["compute"]["useful_tflops"])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                diagnose.print_report(rep)
            self.assertIn("fused multi-pass draft graph", buf.getvalue())

    def test_truncated_and_inconsistent_draft_graphs_still_withheld(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Missing 2 of 5 single-pass draft graphs (~43 calls each -> 129 calls = 60% of 216) must NOT
            # be treated as fused capture!
            p_trunc = self._build_fused_draft_trace(root, draft_graphs=3, calls_per_dg=43, n_steps=3)
            rep_trunc = diagnose.diagnose_traces([p_trunc], model=core.Model("glm53"), device=core.load_device("mi308x"),
                                                 tp=8, batch=8, rows=6)
            self.assertFalse(rep_trunc["model_reference"]["draft_graphs_fused"])
            draft_t = next(c for c in rep_trunc["classes"] if c["class"] == "draft")
            self.assertEqual(draft_t["compute"]["withheld_reason"], "draft_pass_mismatch")
            self.assertIsNone(rep_trunc["step_summary"]["compute"]["useful_tflops"])

            # passes == 0 (rows=1) with 40% of steps unexpectedly having draft graphs must still withhold.
            events = []
            t, corr = 0.0, 1
            for si in range(5):
                events.append({"ph": "X", "cat": "cuda_runtime", "name": "hipGraphLaunch",
                               "ts": t, "dur": 10.0, "args": {"correlation": corr}})
                for name, dur in [("moe_gemm", 15_000.0), ("kernel_gemm", 8_000.0), ("mla_a8w8", 5_000.0),
                                  ("allreduce", 100.0)] + [("norm", 5.0)] * 250:
                    events.append({"ph": "X", "cat": "kernel", "name": name, "ts": t, "dur": dur, "args": {"correlation": corr}})
                    t += dur
                corr += 1
                if si < 2:  # 2/5 = 40% unexpected draft graphs
                    events.append({"ph": "X", "cat": "cuda_runtime", "name": "hipGraphLaunch",
                                   "ts": t, "dur": 5.0, "args": {"correlation": corr}})
                    events.append({"ph": "X", "cat": "kernel", "name": "moe_gemm",
                                   "ts": t, "dur": 1_000.0, "args": {"correlation": corr}})
                    t += 1_000.0
                    corr += 1
            p_zero = root / "rank0.pt.trace.json"
            p_zero.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
            rep_z = diagnose.diagnose_traces([p_zero], model=core.Model("glm53"), device=core.load_device("mi308x"),
                                             tp=8, batch=8, rows=1)
            self.assertEqual(rep_z["step_summary"]["compute"]["withheld_reason"], "incomplete_classes")

    def test_diagnose_custom_rules_and_skew_warning(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rules = root / "rules.toml"
            rules.write_text('[[rule]]\nclass = "attention"\npattern = "custom_fused_attn_kernel"\n', encoding="utf-8")
            # Two ranks with severe comm skew (>50% of deskewed step and >2x raw kernel sum ratio)
            for rid, comm_us in ((0, 200.0), (1, 50_000.0)):
                events = [
                    {"ph": "X", "cat": "cuda_runtime", "name": "hipGraphLaunch", "ts": 0.0, "dur": 10.0, "args": {"correlation": 1}},
                    {"ph": "X", "cat": "kernel", "name": "custom_fused_attn_kernel", "ts": 10.0, "dur": 5_000.0, "args": {"correlation": 1}},
                    {"ph": "X", "cat": "kernel", "name": "cross_device_reduce_2stage", "ts": 5_010.0, "dur": comm_us, "args": {"correlation": 1}},
                ]
                (root / f"rank{rid}.pt.trace.json").write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
            rep = diagnose.diagnose_traces([root], rules_path=rules)
            attn_row = next(c for c in rep["classes"] if c["class"] == "attention")
            self.assertEqual(attn_row["calls"], 1.0)
            self.assertTrue(rep["step_summary"]["skew_dominated"])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                diagnose.print_report(rep)
            self.assertIn("severe cross-rank skew", buf.getvalue())
            self.assertIn("servedfloor arrival", buf.getvalue())

            bad_rules = root / "bad_rules.toml"
            bad_rules.write_text('[[rule]]\nclass = "bogus"\npattern = "foo"\n', encoding="utf-8")
            with self.assertRaises(core.ServedfloorError):
                diagnose.load_diagnose_rules(bad_rules)


class TestArrivalSubcommand(unittest.TestCase):
    def test_arrival_graph_host_launch_skew(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Rank 0 always launches 200 us late; all ranks have identical 50 us in-graph pre-AR compute.
            for rid in range(4):
                lag = 200.0 if rid == 0 else 0.0
                doc = _make_rank_trace(rid, graph_lags_us=[lag, lag, lag], pre_ar_us=50.0, ar_wire_us=25.0)
                (root / f"rank{rid}.pt.trace.json").write_text(json.dumps(doc), encoding="utf-8")
            # 3 graphs with ~2.52 ms total span -> ~0.84 ms/step; comparing against unprofiled 0.5 ms flags amplification.
            rep = arrival.analyze_arrival([root], unprofiled_ms=0.5)
            self.assertEqual(rep["mode"], "graph")
            self.assertEqual(rep["graphs_aligned"], 3)
            self.assertEqual(rep["collectives_aligned"], 3)
            self.assertAlmostEqual(rep["arrival_spread"]["median_us"], 200.0, places=1)
            self.assertAlmostEqual(rep["overlap_exec"]["median_us"], 270.0, places=1)  # 500 + 25 - (200+5+50) = 270
            self.assertEqual(rep["dominant_late_rank"]["rank"], 0)
            self.assertAlmostEqual(rep["graph_timing"]["host_launch_spread"]["median_us"], 200.0, places=1)
            self.assertAlmostEqual(rep["graph_timing"]["pre_ar_compute_spread"]["median_us"], 0.0, places=1)
            self.assertIn("host launch skew dominates", rep["diagnosis"])
            self.assertTrue(rep["profiler_amplification"]["amplified"])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                arrival.print_arrival_report(rep)
            self.assertIn("servedfloor arrival:", buf.getvalue())
            self.assertIn("AMPLIFIED", buf.getvalue())

    def test_arrival_in_graph_compute_skew_and_staggered_boundary(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # All ranks launch simultaneously, but rank 2 spends 150 us more in-graph before AR, and rank 3 drops graph 0.
            for rid in range(4):
                pre = 200.0 if rid == 2 else 50.0
                doc = _make_rank_trace(rid, graph_lags_us=[0.0, 0.0, 0.0], pre_ar_us=pre, ar_wire_us=20.0,
                                       drop_first_graph=(rid == 3))
                (root / f"rank{rid}.pt.trace.json").write_text(json.dumps(doc), encoding="utf-8")
            rep = arrival.analyze_arrival([root])
            self.assertEqual(rep["graphs_aligned"], 2)
            self.assertEqual(rep["dominant_late_rank"]["rank"], 2)
            self.assertAlmostEqual(rep["graph_timing"]["pre_ar_compute_spread"]["median_us"], 150.0, places=1)
            self.assertIn("in-graph GPU compute imbalance dominates", rep["diagnosis"])

    def test_arrival_eager_mode_and_cli_json(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rid in range(2):
                lag = 80.0 if rid == 1 else 0.0
                doc = _make_rank_trace(rid, world_size=2, eager=True, graph_lags_us=[lag, lag], n_graphs=2)
                (root / f"rank{rid}.pt.trace.json").write_text(json.dumps(doc), encoding="utf-8")
            out_json = root / "arrival.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = core.main(["arrival", str(root), "--json", str(out_json)])
            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["schema"], arrival.SCHEMA)
            self.assertEqual(data["mode"], "eager")
            self.assertEqual(data["collectives_aligned"], 2)
            self.assertEqual(data["dominant_late_rank"]["rank"], 1)

    def test_arrival_epoch_shift_no_double_shift_and_shifted_same_count_and_ties(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Rank 1 has baseTimeNanoseconds 500 us later (so its local ts is 500 us earlier for the exact same instant).
            # After epoch normalization, both ranks arrive simultaneously (all tied, 0 us arrival spread, 0 us pre-AR spread).
            base0 = 1_700_000_000_000_000_000
            doc0 = _make_rank_trace(0, world_size=2, base_ns=base0, graph_lags_us=[0.0, 0.0], pre_ar_us=50.0, ar_wire_us=25.0, n_graphs=2)
            doc1 = _make_rank_trace(1, world_size=2, base_ns=base0 + 500_000, graph_lags_us=[-500.0, -500.0], pre_ar_us=50.0, ar_wire_us=25.0, n_graphs=2)
            # Adjust doc1's barrier end by -500 us so wall-clock end matches doc0 identically.
            for e in doc1["traceEvents"]:
                if e["name"] == "cross_device_reduce_2stage":
                    e["dur"] -= 500.0
            (root / "rank0.pt.trace.json").write_text(json.dumps(doc0), encoding="utf-8")
            (root / "rank1.pt.trace.json").write_text(json.dumps(doc1), encoding="utf-8")
            rep = arrival.analyze_arrival([root])
            self.assertEqual(rep["collectives_aligned"], 2)
            self.assertAlmostEqual(rep["arrival_spread"]["median_us"], 0.0, places=2)
            self.assertAlmostEqual(rep["graph_timing"]["pre_ar_compute_spread"]["median_us"], 0.0, places=2)
            self.assertIsNone(rep["dominant_late_rank"]["rank"])
            self.assertEqual(rep["tied_latest_count"], 2)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                arrival.print_arrival_report(rep)
            self.assertIn("all tied", buf.getvalue())

            # Shifted equal-count windows: rank0 has graphs [0, 1], rank1 has graphs [1, 2] -> aligns graph 1 cleanly.
            root2 = root / "shifted"
            root2.mkdir()
            d0 = _make_rank_trace(0, world_size=2, n_graphs=3)
            d1 = _make_rank_trace(1, world_size=2, n_graphs=3)
            d0["traceEvents"] = [e for e in d0["traceEvents"] if e["args"]["correlation"] in (1, 2)]
            d1["traceEvents"] = [e for e in d1["traceEvents"] if e["args"]["correlation"] in (2, 3)]
            (root2 / "rank0.pt.trace.json").write_text(json.dumps(d0), encoding="utf-8")
            (root2 / "rank1.pt.trace.json").write_text(json.dumps(d1), encoding="utf-8")
            rep2 = arrival.analyze_arrival([root2])
            self.assertEqual(rep2["graphs_aligned"], 1)
            self.assertEqual(rep2["collectives_aligned"], 1)
            with self.assertRaises(core.ServedfloorError):
                arrival.analyze_arrival([root2], strict=True)

    def test_arrival_bad_inputs_clean_errors(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            doc = _make_rank_trace(0, world_size=1)
            (root / "rank0.pt.trace.json").write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(core.ServedfloorError):
                arrival.analyze_arrival([root])  # single rank
            with self.assertRaises(core.ServedfloorError):
                arrival.analyze_arrival([root], ar_pattern="[unclosed")
            with self.assertRaises(core.ServedfloorError):
                arrival.analyze_arrival([root], max_end_spread_us=0)
            with self.assertRaises(core.ServedfloorError):
                arrival.analyze_arrival([root], unprofiled_ms=float("nan"))

    def test_rocprof_export_window_hardening(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad_rules = root / "bad.toml"
            bad_rules.write_text("rule = 123\n", encoding="utf-8")
            with self.assertRaises(core.ServedfloorError):
                rocprof.load_rules(bad_rules)
            # bool is rejected by core._is_finite in export / window
            summary = {"classes": ["gemm"], "processes": [{"class_ms": {"gemm": 10.0}, "class_calls": {"gemm": 10}}]}
            with self.assertRaises(core.ServedfloorError):
                export.validation_case(summary, model="glm53", layout={"tp": 8, "ep": 1, "batch": 1, "rows": 1, "ctx": 8192},
                                       steps=True, step_ms=10.0)
            samples = [{"t": 0.0, "steps": 0.0, "running": 1.0}, {"t": 10.0, "steps": 100.0, "running": 1.0},
                       {"t": 20.0, "steps": 200.0, "running": 1.0}, {"t": 30.0, "steps": 300.0, "running": 1.0}]
            v = window.judge(samples, 10.0, 20.0, window_s=10.0)
            self.assertTrue(v["usable"])


if __name__ == "__main__":
    unittest.main()
