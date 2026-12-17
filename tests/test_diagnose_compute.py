"""Useful per-rank compute rates must reconcile to decode work, including draft passes."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from servedfloor import core
from servedfloor import diagnose as d


class ModelCompute(unittest.TestCase):
    def test_partition_conserves_flops_and_compute_time(self):
        for name, tp, ep in (("glm53", 8, 1), ("dsv41", 4, 4), ("qwen3-4b", 1, 1), ("ergo", 8, 1)):
            with self.subTest(name=name):
                device = core.load_device("mi308x")
                model = core.Model(name)
                step = core.decode_step(model, device, tp=tp, ep=ep, batch=8, ctx=8192, rows=6)
                work = d._class_work(model, step)
                measured = {k: v["tflops"] for k, v in device["gemm_peak_tflops"].items()}
                self.assertEqual(sum(work["step"].values()), step["flops_per_rank"])
                if name != "glm53":  # the bound keeps the FP8 kv_b_proj that GLM's absorbed MLA replaces
                    self.assertAlmostEqual(step["flops_per_rank"] / (core._weighted_peak(work["step"], measured) * 1e9),
                                           step["t_compute_ms"])
                if name == "glm53":
                    self.assertEqual(work["moe"]["fp8"], 2 * 3 * 6144 * 256 * 9 * 75 * 48)
                    self.assertEqual(set(work["gemm"]), {"bf16", "fp8"})
                    self.assertEqual(work["attention"]["fp8"], 48 * (78 * 2048 * 8 * 2176 + 21 * 8192 * 32 * 256))
                    self.assertGreater(work["draft"]["fp8"], 0)
                elif name == "ergo":
                    self.assertEqual(set(work["moe"]), {"bf16"})

    def test_absorbed_mla_decode_only(self):
        model = core.Model("glm53", "rocm_tuned")
        dev = core.load_device("mi308x")
        config = dict(tp=8, ep=1, batch=8, rows=6, ctx=8192)
        decoded = core.decode_step(model, dev, **config)
        actual = d._class_work(model, decoded)
        prefill = core.prefill_step(model, dev, tp=8, ep=1, chunk=8192)
        model.spec.pop("bmm_ops")
        baseline = core.decode_step(model, dev, **config)
        prior = d._class_work(model, baseline)
        self.assertEqual(prefill, core.prefill_step(model, dev, tp=8, ep=1, chunk=8192))
        self.assertEqual(decoded["flops_per_rank"], baseline["flops_per_rank"])
        for key, positions in (("gemm", 78 * 48), ("draft", 48 + 4 * 8)):
            changed = positions * 2 * 8 * (512 * 192 + 256 * 512)
            self.assertEqual(actual[key]["bf16"] - prior[key]["bf16"], changed)
            self.assertEqual(prior[key]["fp8"] - actual[key]["fp8"], changed)
        self.assertEqual(decoded["t_compute_ms"], baseline["t_compute_ms"])  # the bound is unchanged

    def test_board_source_and_priority(self):
        device = core.load_device("mi308x")
        before = dict(device)
        board, source = core._board_reference(device)
        self.assertEqual(before, device)
        self.assertEqual(board, {"bf16": 232.6528, "fp8": 465.3056})
        self.assertIn("1420 MHz", source)
        self.assertEqual(core._board_reference(dict(device, cu=81)), ({}, None))
        self.assertEqual(core._board_reference(dict(device, device="another GPU")), ({}, None))
        explicit = {"bf16": 400, "fp8": float("nan")}
        self.assertEqual(core._board_reference(dict(device, board_peak_tflops=explicit)), ({"bf16": 400}, "device profile"))

    def test_mixed_and_missing_reference(self):
        work = {"fp8": 200e9, "bf16": 100e9}
        measured = {"fp8": 200, "bf16": 100}
        result = core._compute_metrics(work, 4, measured, {"fp8": 240})
        self.assertEqual(result["useful_tflops"], 75)
        self.assertEqual(result["measured_peak_tflops"], 150)
        self.assertEqual(result["pct_of_measured_peak"], 50)
        self.assertIsNone(result["board_peak_tflops"])
        self.assertIsNone(result["pct_of_board_peak"])
        self.assertIsNone(core._compute_metrics(work, 4, {}, measured)["useful_tflops"])
        above = core._compute_metrics(work, 1, measured, {})
        self.assertEqual(above["pct_of_measured_peak"], 200)
        self.assertIsNone(above["pct_of_board_peak"])
        self.assertTrue(above["above_measured_reference"])
        for ms in (0, -1, 1, float("nan")):
            result = core._compute_metrics(work, ms, measured, {"fp8": 240, "bf16": 120})
            self.assertIsNone(result["useful_tflops"])
            self.assertIsNone(result["pct_of_measured_peak"])
            self.assertTrue(result["withheld_reason"])

    def report(self, *, gap=0, passes=5, omit=None, moe_us=12_000):
        events = []
        t = 0
        for corr in range(1 + passes):
            events.append({"ph": "X", "cat": "cuda_runtime", "name": "hipGraphLaunch",
                           "ts": t, "dur": 1, "args": {"correlation": corr + 1}})
            kernels = [("moe_gemm", 2_000)] if corr else [
                ("moe_gemm", moe_us), ("kernel_gemm", 8_000), ("mla_a8w8", 5_000), ("norm", 1_000), ("allreduce", 100)]
            for name, dur in kernels:
                if name != omit:
                    events.append({"ph": "X", "cat": "kernel", "name": name, "ts": t,
                                   "dur": dur, "args": {"correlation": corr + 1}})
                    t += dur
            t += gap
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "rank0.pt.trace.json"
            path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
            return d.diagnose_traces([path], model=core.Model("glm53"), device=core.load_device("mi308x"),
                                     tp=8, batch=8, rows=6)

    def test_output_and_profiler_wait(self):
        report = self.report(moe_us=11_000)
        result = {row["class"]: row["compute"] for row in report["classes"]}
        self.assertAlmostEqual(result["moe"]["useful_tflops"], 305764761600 / 11e9)
        self.assertIsNone(result["comm"]["useful_tflops"])
        self.assertIsNone(result["other"]["useful_tflops"])
        self.assertIsNotNone(result["draft"]["useful_tflops"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            d.print_report(report)
        self.assertIn("useful TFLOP/s per rank", buf.getvalue())
        self.assertIn("465.31", buf.getvalue())
        self.assertIn("bf16+fp8", buf.getvalue())
        stalled = self.report(gap=100_000)
        self.assertEqual(stalled["step_summary"]["compute"]["withheld_reason"], "profiler_dominated")
        classes = {c["class"]: c["compute"] for c in stalled["classes"]}
        self.assertEqual(classes["draft"]["withheld_reason"], "profiler_dominated")
        self.assertIsNotNone(classes["gemm"]["useful_tflops"])

    def test_step_and_incomplete_graphs(self):
        report = self.report(moe_us=21_000)
        step = report["step_summary"]
        self.assertAlmostEqual(step["compute"]["useful_tflops"],
                               step["compute"]["flops_per_rank"] / (step["deskewed_step_ms"] * 1e9))
        partial = self.report(passes=4)
        self.assertIsNone(partial["step_summary"]["compute"]["useful_tflops"])
        self.assertEqual(next(c for c in partial["classes"] if c["class"] == "draft")["compute"]["withheld_reason"],
                         "draft_pass_mismatch")
        missing = self.report(omit="kernel_gemm")
        self.assertIsNone(missing["step_summary"]["compute"]["useful_tflops"])
        self.assertEqual(next(c for c in missing["classes"] if c["class"] == "gemm")["compute"]["withheld_reason"],
                         "missing_kernels")

    def test_report_can_exceed_measured_reference(self):
        report = self.report(moe_us=740)
        moe = next(c for c in report["classes"] if c["class"] == "moe")
        self.assertTrue(moe["compute"]["above_measured_reference"])
        self.assertGreater(moe["compute"]["pct_of_measured_peak"], 100)
        self.assertLess(moe["compute"]["pct_of_board_peak"], 100)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            d.print_report(report)
        self.assertIn("above measured reference", out.getvalue())


class KernelCompute(unittest.TestCase):
    def test_json_lines_are_independent(self):
        rows = [
            {"kernel": "faster", "us": 100, "flops": 40e9, "dtype": "a8w4"},
            {"kernel": "bad timing", "us": 0, "dtype": "fp8"},
            {"kernel": "too fast", "us": 100, "flops": 50e9, "dtype": "fp8"},
            {"kernel": "uncertain", "us": 100, "flops": 30e9},
            {"kernel": "load", "us": 100, "bytes": 3e8},
            {"kernel": "small", "us": 100, "flops": 16000, "dtype": "bf16"},
        ]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "kernels.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                core.main(["kernel", "--device", "mi308x", "--in", str(path)])
        faster, bad, impossible, uncertain, load, small = map(json.loads, out.getvalue().splitlines())
        self.assertEqual(faster["tflops"], 400)
        self.assertEqual(faster["compute_family"], "fp8")
        self.assertGreater(faster["pct_of_measured_peak"], 100)
        self.assertAlmostEqual(faster["pct_of_board_peak"], 100 * 400 / 465.3056)
        self.assertTrue(faster["above_measured_reference"])
        self.assertIn("invalid us", bad["error"])
        self.assertEqual(impossible["tflops"], 500)
        self.assertIsNone(impossible["useful_tflops"])
        self.assertEqual(impossible["withheld_reason"], "above_theoretical_peak")
        self.assertIsNone(uncertain["compute_pct"])
        self.assertEqual(uncertain["tflops"], 300)
        self.assertIsNone(uncertain["board_peak_tflops"])
        self.assertEqual(uncertain["tag"], "unknown")
        self.assertEqual(load["tag"], "memory")
        self.assertIsNone(load["useful_tflops"])
        self.assertAlmostEqual(small["useful_tflops"], 0.00016)

    def test_no_board_reference_and_bad_inputs(self):
        device = core.load_device("a30")
        record = core.kernel_tag(device, us=100, nbytes=0, flops=14e9, fmt="a16w4")
        self.assertIsNone(record["pct_of_board_peak"])
        self.assertTrue(record["above_measured_reference"])
        self.assertEqual(record["compute_family"], "bf16")
        for value in (float("nan"), -1, None, True, "100"):
            with self.assertRaises(core.ServedfloorError):
                core.kernel_tag(device, us=1, nbytes=0, flops=value)
