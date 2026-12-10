"""`window judge`, `rocprof` and `export` on synthetic inputs, and the exported files read back by `device` and `check`.

Every input is generated here (deterministic; no number was measured): /metrics samples at 1 Hz with a 10 s window
whose step rate falls to 5% and a 3 s profiler flush after it, and a rocprofv3 kernel-trace JSON per rank for a
made-up 2-layer model, 12 steps, where ranks 1-3 wait inside collectives for rank 0.
"""

from __future__ import annotations

import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

from servedfloor import core, export, rocprof, window

ROOT = Path(__file__).resolve().parent.parent
T0 = 1_700_000_000.0
WINDOW = (T0 + 30.0, T0 + 40.0)
GUARD = (T0 + 29.5, T0 + 43.0)
STEPS, LAYERS, RANKS = 12, 2, 4
LAYOUT = {"tp": 8, "ep": 8, "batch": 1, "rows": 1, "ctx": 8192}

KERNELS = [  # (kernel name as a profiler reports it, mean us, calls per layer)
    ("Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x64x16_MI16x16x1_SN_K1", 38.0, 4),
    ("fused_moe_kernel", 95.0, 1),
    ("void vllm::moe::topkGatingSoftmax<float, 8, 64>(float const*, float*, int*, int*, int)", 9.0, 1),
    ("paged_attention_ll4mi_QKV_mfma16_kernel", 21.0, 1),
    ("void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<float, float, float, "
     "at::native::binary_internal::MulFunctor<float> >, std::array<char*, 3ul> >(int)", 6.0, 5),
    ("ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)", 14.0, 2),
]
PER_STEP = [("__amd_rocclr_copyBuffer", 8.0, 1)]


def make_samples(profiled: bool) -> list[dict]:
    rng = random.Random(1 if profiled else 2)
    steps, tokens, rows = 1000.0, 20000.0, []
    for i in range(81):
        t = T0 + i
        rows.append({"t": t, "steps": float(int(steps)), "gen_tokens": float(int(tokens)), "running": 8.0, "waiting": 0.0})
        rate = 20.0 * (1 + rng.uniform(-0.01, 0.01))
        if profiled and WINDOW[0] <= t < WINDOW[1]:
            rate *= 0.05
        if profiled and WINDOW[1] <= t < GUARD[1]:
            rate = 0.0  # the profiler flushes its traces
        steps += rate
        tokens += rate * 8 * rng.uniform(1.7, 2.3)  # tokens per step drift; the step rate does not
    return rows


def make_rank(rank: int) -> dict:
    rng = random.Random(100 + rank)
    names = [k[0] for k in KERNELS + PER_STEP]
    symbols = [{"kernel_id": i + 1, "kernel_name": f"k{i + 1}.kd", "formatted_kernel_name": n} for i, n in enumerate(names)]
    t, records = 5_000_000_000 + rank * 1000, []

    def emit(index: int, us: float):
        nonlocal t
        dur = int(us * 1000 * rng.uniform(0.95, 1.05))
        records.append({"start_timestamp": t, "end_timestamp": t + dur, "dispatch_info": {"kernel_id": index + 1}})
        t += dur + 2000

    for step in range(STEPS):
        for _ in range(LAYERS):
            for index, (name, us, calls) in enumerate(KERNELS):
                for _ in range(calls):
                    waits = rank > 0 and name.startswith("nccl") and step < 6
                    emit(index, 25_000.0 if waits else us)
        emit(len(KERNELS), PER_STEP[0][1])
    return {"rocprofiler-sdk-tool": [{"metadata": {"pid": 1000 + rank, "note": "SYNTHETIC example"},
                                      "kernel_symbols": symbols, "buffer_records": {"kernel_dispatch": records}}]}


def write_inputs(tmp: Path) -> None:
    (tmp / "traces").mkdir()
    for r in range(RANKS):
        (tmp / "traces" / f"rank{r}.json").write_text(json.dumps(make_rank(r)), encoding="utf-8")
    for name, profiled in (("samples-profiled.jsonl", True), ("samples-unprofiled.jsonl", False)):
        (tmp / name).write_text("".join(json.dumps(r) + "\n" for r in make_samples(profiled)), encoding="utf-8")


def cli(*argv) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = core.main([str(x) for x in argv])
    return rc, buf.getvalue()


def counter(rate_at, seconds=81, running=8.0):
    """1 Hz samples whose step counter advances by rate_at(second) each second."""
    rows, steps = [], 0.0
    for i in range(seconds):
        rows.append({"t": float(i), "steps": steps, "gen_tokens": steps * 16, "running": running, "waiting": 0.0})
        steps += rate_at(i)
    return rows


class Judge(unittest.TestCase):
    def test_profiled_window_is_rejected_but_gives_the_unprofiled_step_time(self):
        v = window.judge(make_samples(True), *WINDOW, guard_t0=GUARD[0], guard_t1=GUARD[1])
        self.assertFalse(v["usable"])
        self.assertAlmostEqual(v["steps_ratio_during_over_neighbours"], 0.05, delta=0.01)
        self.assertTrue(v["problems"][0].startswith("SLOWDOWN"))
        self.assertAlmostEqual(v["unprofiled_step_ms"], 50.0, delta=1.0)

    def test_unprofiled_window_is_usable(self):
        v = window.judge(make_samples(False), *WINDOW, min_running=7)
        self.assertTrue(v["usable"], v["problems"])
        self.assertAlmostEqual(v["steps_ratio_during_over_neighbours"], 1.0, delta=0.03)

    def test_profiler_flush_is_never_a_neighbour(self):
        # Without the guard the 3 s flush after the window lands in the "after" neighbour and the two
        # neighbours disagree; with the guard the neighbour starts when the stop call returned.
        samples = make_samples(True)
        adjacent = window.judge(samples, *WINDOW)
        self.assertTrue(any(p.startswith("NEIGHBOURS_DIFFER") for p in adjacent["problems"]))
        guarded = window.judge(samples, *WINDOW, guard_t0=GUARD[0], guard_t1=GUARD[1])
        self.assertGreater(guarded["steps_ratio_slower_over_faster_neighbour"], 0.95)
        self.assertEqual(guarded["windows"]["after"]["t0"], GUARD[1])

    def test_no_samples_is_not_usable(self):
        v = window.judge([], 0, 10)
        self.assertFalse(v["usable"])
        self.assertTrue(any(p.startswith("NO_STEP_RATE") for p in v["problems"]))
        self.assertIsNone(v["unprofiled_step_ms"])

    def test_one_good_neighbour_cannot_stand_in_for_a_missing_one(self):
        samples = counter(lambda i: 20.0)
        for missing in ("before", "after"):
            with self.subTest(missing=missing):
                def outside(row, missing=missing):
                    return row["t"] < 30 if missing == "before" else row["t"] > 40
                filtered = [dict(row, steps=None) if outside(row) else row for row in samples]
                v = window.judge(filtered, 30, 40)
                self.assertFalse(v["usable"])
                self.assertTrue(any(p.startswith("NO_STEP_RATE") for p in v["problems"]))

    def test_mean_of_neighbours_cannot_hide_a_one_sided_slowdown(self):
        # before 19.8/s, window 19.2/s, after 20.6/s: neighbours agree within 5% and the window is within 5% of
        # their mean, but it is 6.8% slower than the "after" neighbour.
        samples = counter(lambda i: 19.8 if i < 30 else (19.2 if i < 40 else 20.6))
        v = window.judge(samples, 30, 40)
        self.assertGreater(v["steps_ratio_during_over_neighbours"], 0.95)
        self.assertGreater(v["steps_ratio_slower_over_faster_neighbour"], 0.95)
        self.assertLess(v["steps_ratio_during_over_each"]["after"], 0.95)
        self.assertFalse(v["usable"])

    def test_a_neighbour_must_be_sampled_over_its_length(self):
        # sampling started 3 s before the window: the "before" neighbour has 3 s of data, not 20
        samples = [r for r in counter(lambda i: 20.0) if r["t"] >= 27]
        v = window.judge(samples, 30, 40)
        self.assertFalse(v["usable"])
        self.assertTrue(any(p.startswith("NO_STEP_RATE (before") for p in v["problems"]), v["problems"])
        self.assertIsNone(v["unprofiled_step_ms"])
        self.assertTrue(window.judge(counter(lambda i: 20.0), 30, 40)["usable"])

    def test_an_engine_without_a_running_metric(self):
        samples = [dict(r, running=None) for r in counter(lambda i: 20.0)]
        v = window.judge(samples, 30, 40)
        self.assertTrue(any("no running-requests metric" in p for p in v["problems"]), v["problems"])
        self.assertTrue(window.judge(samples, 30, 40, min_running=0)["usable"])

    def test_sample_counts_only_successful_scrapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "s.jsonl"
            n = window.sample("http://127.0.0.1:9/metrics", 0.05, out, period=0.01)  # nothing listens on port 9
            self.assertEqual(n, 0)
            self.assertTrue(out.read_text(encoding="utf-8").strip())  # the failed scrapes are still recorded

    def test_load_must_be_steady(self):
        samples = counter(lambda i: 20.0)
        samples[50]["running"] = 0.0
        v = window.judge(samples, 30, 40)
        self.assertTrue(any(p.startswith("LOAD_NOT_STEADY") for p in v["problems"]))

    def test_invalid_bounds_raise(self):
        with self.assertRaises(core.ServedfloorError):
            window.judge([], 10, 5)
        with self.assertRaises(core.ServedfloorError):
            window.judge([], 0, 10, guard_t0=1)


class Metrics(unittest.TestCase):
    TEXT = ('# HELP vllm:iteration_tokens_total Histogram of number of tokens per engine_step.\n'
            'vllm:iteration_tokens_total_bucket{engine="0",le="1.0",model_name="m"} 3.0\n'
            'vllm:iteration_tokens_total_count{engine="0",model_name="m"} 41.0\n'
            'vllm:iteration_tokens_total_count{engine="1",model_name="m"} 1.0\n'
            'vllm:generation_tokens_total{engine="0",model_name="m"} 1.5e+03\n'
            'vllm:num_requests_running{engine="0",model_name="m"} 8.0\n')

    def test_parse_sums_label_sets_and_reports_absent_metrics_as_none(self):
        m = window.parse_metrics(self.TEXT)
        self.assertEqual(m["steps"], 42.0)
        self.assertEqual(m["gen_tokens"], 1500.0)
        self.assertEqual(m["running"], 8.0)
        self.assertIsNone(m["waiting"])

    def test_other_metric_names(self):
        self.assertEqual(window.parse_metrics("my_steps_total 7\n", {"steps": "my_steps_total"}), {"steps": 7.0})

    def test_failed_scrapes_are_dropped_and_a_row_without_time_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.jsonl"
            p.write_text('{"t": 1.0, "steps": 2.0}\n{"t": 2.0, "error": "refused"}\n', encoding="utf-8")
            self.assertEqual(len(window.load_samples(p)), 1)
            p.write_text('{"steps": 2.0}\n', encoding="utf-8")
            with self.assertRaises(core.ServedfloorError):
                window.load_samples(p)


class Rocprof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        write_inputs(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_rank0_has_no_waits(self):
        r = rocprof.summarize_file(self.tmp / "traces" / "rank0.json")
        self.assertEqual(r["pid"], 1000)
        self.assertEqual(r["kernels"], 12 * (2 * 14) + 12)
        self.assertEqual(r["comm_wait_calls"], 0)
        self.assertEqual(r["class_calls"], {"comm": 48, "moe": 48, "attention": 24, "gemm": 96, "memcpy": 12, "other": 120})
        self.assertFalse(any(k["name"].startswith("kernel_id:") for k in r["top_kernels"]))

    def test_collective_waits_are_split_from_communication_work(self):
        r0 = rocprof.summarize_file(self.tmp / "traces" / "rank0.json")
        r1 = rocprof.summarize_file(self.tmp / "traces" / "rank1.json")
        self.assertEqual(r1["comm_wait_calls"], 6 * 2 * 2)  # 6 steps x 2 layers x 2 collectives
        self.assertGreater(r1["comm_wait_ms"], 100 * r1["class_ms"]["comm"])
        self.assertAlmostEqual(r1["class_ms"]["comm"], r0["class_ms"]["comm"], delta=0.05 * r0["class_ms"]["comm"])
        self.assertLess(r1["comm_median_ms"], 0.02)

    def test_directory_summary(self):
        s = rocprof.summarize_dir(self.tmp / "traces", expect_ranks=4)
        self.assertTrue(s["complete"])
        self.assertEqual(s["class_calls_median"]["gemm"], 96)
        self.assertEqual(s["trace_dir"], "traces")  # the directory's name, not the path it was read from
        self.assertFalse(rocprof.summarize_dir(self.tmp / "traces", expect_ranks=8)["complete"])
        with self.assertRaises(core.ServedfloorError):
            rocprof.summarize_dir(self.tmp / "missing")

    def test_rule_file_is_tried_before_the_built_in_classes(self):
        rules = self.tmp / "r.toml"
        rules.write_text('[[rule]]\nclass = "elementwise"\npattern = \'vectorized_elementwise\'\n'
                         '[[rule]]\nclass = "gemm"\npattern = \'fused_moe_kernel\'\n', encoding="utf-8")
        classify, classes = rocprof.load_rules(rules)
        self.assertEqual(classes, ("comm", "moe", "attention", "gemm", "memcpy", "elementwise", "other"))
        r = rocprof.summarize_file(self.tmp / "traces" / "rank0.json", (classify, classes))
        self.assertEqual((r["class_calls"]["elementwise"], r["class_calls"]["other"]), (120, 0))
        self.assertEqual((r["class_calls"]["gemm"], r["class_calls"]["moe"]), (96 + 24, 24))

    def test_bad_rule_files_are_one_line_errors(self):
        for text in ("[[rule]]\nclass = 1\npattern = 'x'\n", "[[rule]]\nclass = 'a'\npattern = '('\n", "not toml ="):
            with self.subTest(text=text):
                p = self.tmp / "bad.toml"
                p.write_text(text, encoding="utf-8")
                with self.assertRaises(core.ServedfloorError):
                    rocprof.load_rules(p)

    def test_names_from_the_string_table_and_records_without_timestamps(self):
        doc = {"rocprofiler-sdk-tool": [{
            "metadata": {"pid": 7}, "strings": {"kernel_names": {"3": "my_gemm_xdl_kernel"}},
            "buffer_records": {"kernel_dispatch": [
                {"start_timestamp": 0, "end_timestamp": 2_000_000, "kernel_id": 3},
                {"start_timestamp": 5, "dispatch_info": {"kernel_id": 3}},
                {"start_timestamp": 10, "end_timestamp": 1_000_010, "dispatch_info": {"kernel_id": 9}}]}}]}
        path = self.tmp / "p.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        r = rocprof.summarize_file(path)
        self.assertEqual(r["kernels"], 2)
        self.assertAlmostEqual(r["class_ms"]["gemm"], 2.0)
        self.assertAlmostEqual(r["class_ms"]["other"], 1.0)
        self.assertEqual(r["top_kernels"][1]["name"], "kernel_id:9")


class Export(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            write_inputs(Path(tmp))
            cls.summary = rocprof.summarize_dir(Path(tmp) / "traces", expect_ranks=4)
        cls.verdict = window.judge(make_samples(True), *WINDOW, guard_t0=GUARD[0], guard_t1=GUARD[1])

    def test_kernel_min_is_the_smallest_class_mean_and_skips_comm_and_memcpy(self):
        records = export.extra_records(self.summary, "SYNTHETIC")
        self.assertEqual([r["type"] for r in records], ["kernel_min"])
        self.assertAlmostEqual(records[0]["us"], 6.0, delta=0.2)  # the elementwise kernels, not the 8 us copy
        self.assertIn("class other", records[0]["what"])

    def test_collective_record_uses_unwaited_calls(self):
        records = export.extra_records(self.summary, "SYNTHETIC", collective_bytes=65536, impl="x")
        self.assertEqual(records[1]["type"], "collective")
        self.assertEqual((records[1]["ranks"], records[1]["bytes"], records[1]["impl"]), (4, 65536, "x"))
        self.assertAlmostEqual(records[1]["us"], 14.0, delta=0.5)  # not the 25 ms waits of ranks 1-3
        self.assertLessEqual(set(records[1]) - {"type"}, set(core.COLLECTIVE_KEYS))

    def test_too_few_calls(self):
        with self.assertRaises(core.ServedfloorError):
            export.extra_records(self.summary, "x", min_calls=10_000)

    def test_step_time_comes_from_the_unprofiled_neighbours(self):
        case = export.validation_case(self.summary, model="ergo", layout=LAYOUT, steps=12, verdict=self.verdict)
        self.assertAlmostEqual(case["measured_step_ms"], 50.0, delta=1.0)
        part = case["measured_classes"][0]
        self.assertEqual(part["calls"]["gemm"], 8.0)
        self.assertAlmostEqual(part["ms"]["moe"], 2 * (95 + 9) / 1000, delta=0.01)
        self.assertEqual(case["class_map"]["memcpy"], "other")
        self.assertEqual(case["class_map"]["gemm"], "gemm")

    def test_steps_default_to_the_window_step_count(self):
        warnings = []
        case = export.validation_case(self.summary, model="ergo", layout=LAYOUT, verdict=self.verdict, warnings=warnings)
        self.assertIn("10 steps", case["measured_classes"][0]["part"])  # 1 step/s x 10 s in the profiled window
        self.assertTrue(any("10.0 steps" in w for w in warnings), warnings)  # too few for per-step counts

    def test_a_trace_longer_than_the_judged_window_is_warned_about(self):
        summary = json.loads(json.dumps(self.summary))
        for r in summary["ranks"]:
            r["span_ms"] = 60_000.0
        warnings = []
        export.validation_case(summary, model="ergo", layout=LAYOUT, verdict=self.verdict, warnings=warnings)
        self.assertTrue(any("collection period" in w for w in warnings), warnings)

    def test_a_verdict_without_a_reference_gives_no_step_time(self):
        for problem in ("NEIGHBOURS_DIFFER 15.0% > 5%", "LOAD_NOT_STEADY (x)"):
            with self.subTest(problem=problem):
                verdict = dict(self.verdict, problems=[problem])
                with self.assertRaises(core.ServedfloorError):
                    export.validation_case(self.summary, model="ergo", layout=LAYOUT, steps=12, verdict=verdict)
                case = export.validation_case(self.summary, model="ergo", layout=LAYOUT, steps=12, verdict=verdict,
                                              step_ms=50.0)
                self.assertEqual(case["measured_step_ms"], 50.0)

    def test_stack_is_recorded(self):
        case = export.validation_case(self.summary, model="ergo", layout=LAYOUT, steps=12, step_ms=50.0,
                                      stack={"engine": "vLLM", "version": "0.34"})
        self.assertEqual(case["stack"], {"engine": "vLLM", "version": "0.34"})

    def test_missing_step_information_is_an_error(self):
        with self.assertRaises(core.ServedfloorError):
            export.validation_case(self.summary, model="ergo", layout=LAYOUT)
        with self.assertRaises(core.ServedfloorError):
            export.validation_case(self.summary, model="ergo", layout=LAYOUT, steps=12)
        with self.assertRaises(core.ServedfloorError):
            export.validation_case({"ranks": []}, model="ergo", layout=LAYOUT, steps=12, step_ms=50.0)


class EndToEnd(unittest.TestCase):
    """Synthetic trace -> window judge -> rocprof -> export -> the files are read by `device --extra` and `check`."""

    def test_cli_chain(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            write_inputs(tmp)
            rc, out = cli("window", "judge", tmp / "samples-profiled.jsonl", "--t0", WINDOW[0], "--t1", WINDOW[1],
                          "--guard-t0", GUARD[0], "--guard-t1", GUARD[1], "--json", tmp / "window.json")
            self.assertEqual(rc, 1)  # the profiled window ran at 5% of its neighbours
            self.assertIn("NOT USABLE", out)
            self.assertIn("SLOWDOWN", out)
            self.assertEqual(json.loads((tmp / "window.json").read_text(encoding="utf-8"))["schema"], window.SCHEMA)
            rc, out = cli("window", "judge", tmp / "samples-unprofiled.jsonl", "--t0", WINDOW[0], "--t1", WINDOW[1])
            self.assertEqual(rc, 0)
            self.assertIn("USABLE: ", out)

            rc, out = cli("rocprof", tmp / "traces", "--expect-ranks", 8)
            self.assertEqual(rc, 1)
            self.assertIn("INCOMPLETE", out)
            rc, out = cli("rocprof", tmp / "traces", "--expect-ranks", RANKS, "--json", tmp / "summary.json")
            self.assertEqual(rc, 0)
            self.assertIn("gemm", out)
            self.assertEqual(json.loads((tmp / "summary.json").read_text(encoding="utf-8"))["schema"], rocprof.SCHEMA)

            rc, _ = cli("export", "extra", tmp / "summary.json", "--what", "SYNTHETIC", "--ranks", 8,
                        "--collective-bytes", 65536, "--impl", "synthetic-ar", "--out", tmp / "extra.jsonl")
            self.assertEqual(rc, 0)
            rc, text = cli("export", "case", tmp / "summary.json", "--window", tmp / "window.json", "--steps", STEPS,
                           "--model", "ergo", "--tp", 8, "--ep", 8, "--batch", 1, "--ctx", 8192)
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(text)["layout"], LAYOUT)
            (tmp / "case.json").write_text(text, encoding="utf-8")

            # `device --extra` takes the minimum kernel duration and the engine collective from the exported records
            rec = ROOT / "examples" / "records-synthetic"
            rc, _ = cli("device", "--records", rec / "records.jsonl", "--rccl", rec / "rccl.jsonl", "--name", "synth",
                        "--extra", tmp / "extra.jsonl", "--out", tmp / "synth.json")
            self.assertEqual(rc, 0)
            dev = json.loads((tmp / "synth.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(dev["kernel_min_us"], 6.0, delta=0.2)
            self.assertIn("SYNTHETIC", dev["kernel_min_note"])
            self.assertEqual([(c["impl"], c["op"], c["ranks"], c["bytes"]) for c in dev["collectives"]],
                             [("synthetic-ar", "allreduce", 8, 65536)])
            us, source = core.collective_us(dev, "allreduce", 8, 65536)
            self.assertAlmostEqual(us, 14.0, delta=0.5)
            self.assertNotIn("rccl", source.lower())

            # `check` reads the exported case against that profile: unprofiled step, per-class calls and time
            rc, out = cli("check", "--device", tmp / "synth.json", tmp / "case.json", "--json", tmp / "check.json")
            self.assertEqual(rc, 0)
            self.assertIn("measured step 50", out)
            res = json.loads((tmp / "check.json").read_text(encoding="utf-8"))[0]
            self.assertAlmostEqual(res["measured_step_ms"], 50.0, delta=1.0)
            got = {x["class"]: x for x in res["classes"]}
            self.assertEqual(got["gemm"]["measured_calls"], 8.0)
            self.assertEqual(got["comm"]["measured_calls"], 4.0)
            self.assertAlmostEqual(got["other"]["measured_ms"], (10 * 6 + 8) / 1000, delta=0.01)  # memcpy folded into other
            self.assertNotIn("memcpy", got)
            self.assertEqual(res["kernel_est"]["kernel_min_us"], dev["kernel_min_us"])

    def test_export_refuses_a_file_that_is_not_a_summary(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            p.write_text("[]", encoding="utf-8")
            with self.assertRaises(SystemExit) as cm:
                cli("export", "extra", p, "--what", "x")
            self.assertIn("no rank with kernel records", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
