"""python3 -B -m unittest discover -s tests"""

import json
import os
import tempfile
import unittest
from pathlib import Path

import servedfloor as sf
from servedfloor import core

ROOT = Path(__file__).resolve().parents[1]
DEVICE = sf.load_device("example-synthetic")


class Device(unittest.TestCase):
    def test_bundled_example_rebuilds_from_measurement_records(self):
        rec = ROOT / "examples/records-synthetic"
        built = sf.build_device(rec / "records.jsonl", rec / "rccl.jsonl", None, "example-synthetic", base=ROOT,
                                 extra=[rec / "extra.jsonl"])
        self.assertEqual(built, DEVICE)
        self.assertIn("SYNTHETIC", DEVICE["device"])

    def test_best_cases(self):
        self.assertEqual(DEVICE["hbm_read_gbps"], 4000.0)
        self.assertEqual(DEVICE["gemm_peak_tflops"]["bf16"]["tflops"], 450.0)
        self.assertEqual(DEVICE["gemm_peak_tflops"]["fp8"]["tflops"], 900.0)

    def test_collective_interpolation(self):
        self.assertEqual(sf.rccl_us(DEVICE, "allreduce", 8, 1), 20.0)  # below range: smallest size's time
        mid = sf.rccl_us(DEVICE, "allreduce", 8, 65536)
        self.assertTrue(20.0 < mid < 24.0)
        self.assertIsNone(sf.rccl_us(DEVICE, "allreduce", 3, 1024))

    def test_malformed_prefill_attention_rows_are_a_clean_error(self):
        good = [512, 0, 16, 2, 128, 40.0, 512]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "d.json"
            for rows in ([good], [good[:6]], [good[:5] + [float("nan"), 512]], [[0] + good[1:]], "x"):
                p.write_text(json.dumps(DEVICE | {"prefill_attn_table": {"attn_vllm_rocm": rows}}), encoding="utf-8")
                if rows == [good]:
                    self.assertEqual(sf.load_device(p)["prefill_attn_table"]["attn_vllm_rocm"], [good])
                    continue
                with self.assertRaisesRegex(core.ServedfloorError, "prefill_attn_table"):
                    sf.load_device(p)


class BundledMI308X(unittest.TestCase):
    def test_profile_and_ergo_roofline(self):
        d = sf.load_device("mi308x")
        self.assertEqual((d["cu"], d["hbm_read_gbps"], d["board_hbm_gbps"]), (80, 4924.3, 5325.0))
        self.assertEqual((d["hbm_read_microbench_gbps"], d["kernel_min_us"]), (3124.3, 2.323))
        r = sf.decode_step(sf.Model("ergo"), d, tp=8, ep=8, batch=1, ctx=8192)
        self.assertAlmostEqual(r["t_mem_ms"], 7.81e9 / 4924.3e9 * 1e3, places=2)
        self.assertEqual(r["binding"], "memory")


class ServedBytes(unittest.TestCase):
    def test_formats(self):
        # packed FP4 [2304, 2560] -> logical [2304, 5120]
        e = 2304 * 5120
        self.assertEqual(sf.served_bytes("bf16", [2304, 2560], 2, 1), 2 * e)
        self.assertEqual(sf.served_bytes("fp8_block128", [2304, 2560], 2, 1), e + 18 * 40 * 4)
        self.assertEqual(sf.served_bytes("fp8_block32_e8m0", [2304, 2560], 2, 1), e + 72 * 160)
        self.assertEqual(sf.served_bytes("mxfp4", [2304, 2560], 2, 1), e // 2 + 2304 * 160)
        self.assertEqual(sf.served_bytes("skip", [2304, 2560], 2, 7), 0)
        # three projections of a 5120 x 2304 expert served as block-128 FP8 (a DeepSeek-V4-shaped expert)
        self.assertEqual(3 * sf.served_bytes("fp8_block128", [2304, 5120], 1, 1), 35_398_080)
        with self.assertRaises(core.ServedfloorError):
            sf.served_bytes("int3", [4, 4], 1, 1)


class Ergo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = sf.Model("ergo")

    def test_inventory_matches_hf_index(self):
        inv = self.m.inventory
        self.assertEqual(inv["weight_bytes"], inv["index_total_size"])
        self.assertEqual(inv["weight_bytes"], 625_993_710_592)
        self.assertEqual(inv["tensor_count"], 1275)

    def test_params_match_model_card(self):
        p = self.m.params()
        self.assertAlmostEqual(p["total"] / 1e12, 1.1, delta=0.05)
        self.assertAlmostEqual(p["active_excl_lookup"] / 1e9, 55, delta=1.5)

    def test_expert_bytes(self):
        self.assertEqual(self.m.per_expert_bytes("target"), 2 * (4096 * 8192 // 2 + 4096 * 8192 // 32) + 8192 * 4)

    def test_decode_b1(self):
        r = sf.decode_step(self.m, DEVICE, tp=8, ep=8, batch=1, ctx=8192)
        self.assertAlmostEqual(r["experts_touched_per_layer"], 8.0)
        self.assertEqual(r["bytes_per_rank"]["expert"], 35_684_352 * 63)
        self.assertEqual(r["binding"], "memory")
        self.assertEqual(r["allreduce"]["per_step"], 128)
        self.assertAlmostEqual(r["t_mem_ms"], r["total_gb_per_rank"] / 4.0, places=9)

    def test_kv_window(self):
        short = sf.decode_step(self.m, DEVICE, tp=8, ep=8, batch=1, ctx=256)
        long = sf.decode_step(self.m, DEVICE, tp=8, ep=8, batch=1, ctx=4096)
        g, loc = 16 * 2 * 128 * 2, 48 * 2 * 128 * 2  # 1 KV head per rank at TP8
        self.assertEqual(short["bytes_per_rank"]["kv:target"], (g + loc) * 256)
        self.assertEqual(long["bytes_per_rank"]["kv:target"], g * 4096 + loc * 512)


TINY_SPEC = """
name = "tiny"
inventory = "tiny.inventory.json"
hidden_size = 64
quant_scale = '\\.scale$'
default_scenario = "fp8"

[layers]
target = 2
draft = 1

[sections]
'^mtp\\.' = "draft"

[roles]
'\\.experts\\.#\\.' = "expert"
'^head\\.' = "lm_head"
'^embed\\.' = "embedding"
'\\.attn\\.' = "attn"
'norm' = "small"

[experts.target]
num_experts = 4
top_k = 2
moe_layers = 2

[experts.draft]
num_experts = 4
top_k = 1
moe_layers = 1

[draft]
passes = 3
first_rows = "target"
rows = 1
reread = ["lm_head"]

[served]
"draft.attn" = "bf16"

[scenarios.fp8.served]
attn = "checkpoint"

[scenarios.bf16.served]
attn = "bf16"

[compute_format]
expert = "fp8"
attn = "fp8"

[gemm]
attn = "bf16"
lm_head = "bf16"

[kernels]
small_per_layer = 3
small_per_step = 2

[parallel]
tp_split = ["attn", "lm_head"]
replicated = ["small"]
lookup = ["embedding"]
allreduce_per_layer = 2

[[kv_groups]]
name = "rows"
layers = 2
bytes_per_token = 10
per = "row"

[[kv_groups]]
name = "window"
layers = 2
bytes_per_token = 1
span = 16
per = "request"

[[kv_groups]]
name = "draft"
section = "draft"
layers = 1
bytes_per_token = 10
per = "row"
"""


def tiny_inventory():
    t = {}
    for sec, n in (("layers", 2), ("mtp", 1)):
        for i in range(n):
            t[f"{sec}.{i}.attn.w.weight"] = ("F8_E4M3", [64, 64], 64 * 64)
            t[f"{sec}.{i}.attn.w.scale"] = ("F8_E8M0", [2, 2], 4)
            t[f"{sec}.{i}.norm.weight"] = ("BF16", [64], 128)
            for e in range(4):
                t[f"{sec}.{i}.experts.{e}.w.weight"] = ("F8_E4M3", [32, 64], 32 * 64)
    t["head.weight"] = ("BF16", [100, 64], 100 * 64 * 2)
    t["embed.weight"] = ("BF16", [100, 64], 100 * 64 * 2)
    return core.finish_inventory(t, {"synthetic": True}, None)


class SpecMechanics(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        (d / "tiny.toml").write_text(TINY_SPEC, encoding="utf-8")
        (d / "tiny.inventory.json").write_text(json.dumps(tiny_inventory()), encoding="utf-8")
        self.path = d / "tiny.toml"

    def tearDown(self):
        self.tmp.cleanup()

    def test_grouping(self):
        groups = {g["template"]: g for g in tiny_inventory()["groups"]}
        self.assertEqual(groups["layers.#.experts.#.w.weight"]["n"], 8)
        self.assertEqual(groups["mtp.#.attn.w.weight"]["n"], 1)

    def test_step(self):
        import contextlib
        import io
        core._WARNED.clear()
        m = sf.Model(self.path)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):  # the tiny device has no all-reduce data: one expected warning
            r = sf.decode_step(m, DEVICE, tp=2, ep=1, batch=2, ctx=100, rows=3, touch_pairs=6, draft_touch_pairs=3)
        self.assertEqual(err.getvalue().count("warning:"), 1)
        p = r["bytes_per_rank"]
        self.assertEqual(r["draft_rows"], [3, 1, 1])
        self.assertEqual(p["attn"], 2 * (4096 + 4) / 2)  # FP8 checkpoint (scale kept), TP-split
        self.assertEqual(p["draft:attn"], 3 * 2 * 4096 / 2)  # served BF16, scale dropped, once per pass
        self.assertEqual(p["draft:lm_head(reread)"], 3 * 12800 / 2)
        self.assertEqual(p["expert"], 2048 * 6 / 2)
        self.assertEqual(p["draft:expert"], 2048 * 3 / 2)
        self.assertEqual(p["embedding"], 6 * 128)  # 6 row lookups
        # per-row group: 2 req x 3 rows x 2 layers x 100 x 10; window group: 2 req x 2 layers x 16 x 1
        self.assertEqual(p["kv:target"], 2 * 3 * 2 * 100 * 10 + 2 * 2 * 16)
        self.assertEqual(p["kv:draft"], (2 * 3 + 2 + 2) * 100 * 10)
        self.assertEqual(r["allreduce"]["per_step"], 2 * (2 + 1 * 3))

    def test_scenario_and_kv_override(self):
        fp8 = sf.decode_step(sf.Model(self.path), DEVICE, tp=1, ep=1, batch=1, ctx=10)
        bf16 = sf.decode_step(sf.Model(self.path, "bf16"), DEVICE, tp=1, ep=1, batch=1, ctx=10)
        self.assertEqual(bf16["bytes_per_rank"]["attn"], 2 * 2 * 4096)
        self.assertGreater(bf16["total_gb_per_rank"], fp8["total_gb_per_rank"])
        req = sf.decode_step(sf.Model(self.path), DEVICE, tp=1, ep=1, batch=1, ctx=10, rows=4, kv_per="request")
        self.assertEqual(req["bytes_per_rank"]["kv:target"], 2 * 10 * 10 + 2 * 10)

    def test_unmatched_tensor_is_an_error(self):
        self.path.write_text(TINY_SPEC.replace("'norm' = \"small\"\n", ""), encoding="utf-8")
        with self.assertRaises(core.ServedfloorError):
            sf.Model(self.path)

    def test_lookup_by_name_from_env(self):
        os.environ["SERVEDFLOOR_MODELS"] = str(self.path.parent)
        try:
            self.assertEqual(sf.Model("tiny").spec["name"], "tiny")
        finally:
            del os.environ["SERVEDFLOOR_MODELS"]


class SelfCheck(unittest.TestCase):
    def test_leave_one_out_on_bundled_mi308x(self):
        res = core.gemm_selfcheck(sf.load_device("mi308x"))
        import statistics as st
        for fam, rows in res.items():
            pts = [abs(x["err"]) for x in rows if x["mode"] == "point" and x["source"] == "measured" and x["m"] <= 128]
            if pts:  # decode-size interpolation within a measured shape stays tight (wvSplitK switches variants M=1..8)
                self.assertLess(st.median(pts), 0.08 if fam == "wvsplitk_bf16" else 0.05, fam)
        self.assertTrue(any(x["source"] == "nearest-shape" for rows in res.values() for x in rows))


class KernelEstimate(unittest.TestCase):
    def test_gemm_us(self):
        # same (N, K) measured at M 8 and 64: flat below, linear between, FLOP-scaled above
        self.assertEqual(sf.gemm_us(DEVICE, "bf16", 1, 4096, 4096, 0)[0], 12.0)
        self.assertEqual(sf.gemm_us(DEVICE, "bf16", 30, 4096, 4096, 0), (12.0, "measured"))
        # beyond the largest measured M of this shape: keep that point's utilisation (SOL / measured time)
        us, src = sf.gemm_us(DEVICE, "bf16", 128, 4096, 4096, None)
        sol = lambda m: max(2 * m * 4096 * 4096 / (2 * 16384 * 8192 * 8192 / 4886.72e-6) * 1e6,  # noqa: E731
                            (4096 * 4096 * 2 + 2 * m * 8192) / 4000e3)
        self.assertEqual(src, "extrapolated")
        self.assertAlmostEqual(us, sol(128) / (sol(64) / 12.0), places=6)
        # (8192, 8192) is measured only at M >= 4096, far from M=1: borrow the utilisation of (4096, 4096), which is
        # measured at small M, instead of extrapolating a large-M utilisation down
        us, src = sf.gemm_us(DEVICE, "bf16", 1, 8192, 8192, 8192 * 8192 * 2)
        self.assertEqual(src, "nearest-shape")
        peak = 2 * 16384 * 8192 * 8192 / 4886.72e-6  # family peak = best measured point
        sol = lambda m, n, k, w=None: max(2 * m * n * k / peak * 1e6,  # noqa: E731
                                          ((w if w else n * k * 2) + 2 * m * (n + k)) / 4000e3)
        util = sol(1, 4096, 4096) / 12.0
        self.assertAlmostEqual(us, max(sol(1, 8192, 8192, 8192 * 8192 * 2) / util, 12.0), places=6)
        # an unmeasured shape two octaves away borrows the utilisation of (4096, 4096) at the same M
        us, src = sf.gemm_us(DEVICE, "bf16", 8, 2048, 8192, None)
        self.assertEqual(src, "nearest-shape")
        self.assertGreaterEqual(us, 12.0)
        # far from every measured shape: speed of light or the fastest measured kernel
        self.assertEqual(sf.gemm_us(DEVICE, "bf16", 8, 64, 64, None), (12.0, "analytical"))
        with self.assertRaises(core.ServedfloorError):
            sf.gemm_us(DEVICE, "int4", 1, 8, 8, 0)

    def test_expert_family_does_not_create_gemm_ops(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "tiny.toml").write_text(TINY_SPEC.replace('[gemm]\nattn = "bf16"', '[gemm]\nattn = "bf16"\nexpert = "bf16"'), encoding="utf-8")
            (d / "tiny.inventory.json").write_text(json.dumps(tiny_inventory()), encoding="utf-8")
            m = sf.Model(d / "tiny.toml")
            ops = core._gemm_ops(m, "target", 1)
            self.assertFalse(any(o["role"] == "expert" for o in ops))

    def test_scenario_extends_fold_and_target_allreduce(self):
        extra = ('\n[scenarios.mono]\nextends = "fp8"\n[scenarios.mono.fold]\ntarget = [\'\\.attn\\.w\\.weight$\']\n'
                 '[scenarios.mono.parallel]\ntarget_allreduce_per_layer = 1\n')
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        (d / "mono.toml").write_text(TINY_SPEC + extra, encoding="utf-8")
        (d / "tiny.inventory.json").write_text(json.dumps(tiny_inventory()), encoding="utf-8")
        def run(m):
            res = sf.decode_step(m, DEVICE, tp=8, ep=1, batch=1, ctx=10, rows=1)
            return res, core.kernel_estimate(m, DEVICE, res, tp=8, ep=1, batch=1, rows=1)
        base_res, base = run(sf.Model(d / "mono.toml", "fp8"))
        mono_res, mono = run(sf.Model(d / "mono.toml", "mono"))
        self.assertEqual(sf.Model(d / "mono.toml", "mono").served, sf.Model(d / "mono.toml", "fp8").served)  # inherited
        # target layers (2) do 1 all-reduce instead of 2; the 1 draft layer per pass keeps 2
        self.assertEqual(base_res["allreduce"]["per_step"] - mono_res["allreduce"]["per_step"], 2)
        self.assertEqual(base["classes"]["comm"]["calls"] - mono["classes"]["comm"]["calls"], 2)
        self.assertEqual(base["classes"]["draft"]["calls"], mono["classes"]["draft"]["calls"])
        # the 2 target attention GEMMs are folded: no launches, and priced below a kernel with the family's floor
        self.assertEqual(base["classes"]["gemm"]["calls"] - mono["classes"]["gemm"]["calls"], 2)
        folded = [g for g in mono["gemm_ops"] if g["source"] == "folded" and g["section"] == "target"]
        self.assertEqual([g["calls"] for g in folded], [2])
        self.assertLess(folded[0]["us_each"], 12.0)
        self.assertLess(mono["classes"]["gemm"]["ms"], base["classes"]["gemm"]["ms"])
        self.assertEqual(mono_res["roofline_ms"], base_res["roofline_ms"])  # bytes and FLOPs are unchanged

    def test_scenario_extends_cycle_and_unknown_parent(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        (d / "tiny.inventory.json").write_text(json.dumps(tiny_inventory()), encoding="utf-8")
        (d / "cyc.toml").write_text(TINY_SPEC + '\n[scenarios.a]\nextends = "b"\n[scenarios.b]\nextends = "a"\n', encoding="utf-8")
        with self.assertRaises(core.ServedfloorError):
            sf.Model(d / "cyc.toml", "a")
        (d / "cyc.toml").write_text(TINY_SPEC + '\n[scenarios.a]\nextends = "nope"\n', encoding="utf-8")
        with self.assertRaises(core.ServedfloorError):
            sf.Model(d / "cyc.toml", "a")

    def test_collective_prefers_measured(self):
        self.assertEqual(core.collective_us(DEVICE, "allreduce", 8, 1024), (10.0, "measured"))
        self.assertEqual(core.collective_us(DEVICE, "allreduce", 4, 1024), (20.0, "rccl"))

    def test_kernel_estimate_tiny(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "tiny.toml").write_text(TINY_SPEC, encoding="utf-8")
            (d / "tiny.inventory.json").write_text(json.dumps(tiny_inventory()), encoding="utf-8")
            m = sf.Model(d / "tiny.toml")
            res = sf.decode_step(m, DEVICE, tp=1, ep=1, batch=1, ctx=10, rows=1)
            st = core.kernel_estimate(m, DEVICE, res, tp=1, ep=1, batch=1, rows=1)
            c = st["classes"]
            self.assertEqual(c["gemm"]["calls"], 2 + 1)  # attn per target layer + LM head
            # per draft pass: attn GEMM + re-read LM head, 1 MoE, 1 attention, 2 all-reduces; three passes
            self.assertEqual(c["draft"]["calls"], 3 * (2 + 1 + 1 + 2))
            self.assertEqual(c["other"]["calls"], 3 * 2 + 2)
            self.assertAlmostEqual(c["other"]["ms"], (3 * 2 + 2) * 4.0 / 1e3)
            self.assertEqual(st["allreduce_source"], "none")  # TP1: no collective
            case = {"model": str(d / "tiny.toml"), "layout": {"tp": 1, "ep": 1, "batch": 1, "rows": 1, "ctx": 10},
                    "measured_step_ms": 1.0, "class_map": {"k": "gemm"},
                    "measured_classes": [{"ms": {"k": 0.01, "other": 0.5}, "calls": {"k": 3}}]}
            r = core.check_case(case, DEVICE)
            g = next(x for x in r["classes"] if x["class"] == "gemm")
            self.assertEqual(g["measured_calls"], 3)
            self.assertIn("BELOW_ESTIMATE", g["flag"])
            self.assertLess(g["measured_to_model"], 0.9)


class CountDriftAndStack(unittest.TestCase):
    """COUNT_DRIFT on call counts, and the note for a case run on another stack than the model's counts."""

    @staticmethod
    def case(name):
        return json.loads((ROOT / "examples" / name).read_text(encoding="utf-8"))

    def by_class(self, r):
        return {x["class"]: x for x in r["classes"]}

    def test_census_flags_the_classes_whose_calls_miss(self):
        r = core.check_case(self.case("validation/glm53-hot8k-b1-census.json"), core.load_device("mi308x"))
        c = self.by_class(r)
        self.assertEqual((c["attention"]["model_calls"], round(c["attention"]["measured_calls"])), (219, 265))
        self.assertIn("COUNT_DRIFT", c["attention"]["flag"])
        self.assertIn("COUNT_DRIFT", c["draft"]["flag"])  # 239 against 216: 10.6%
        self.assertEqual(c["gemm"]["flag"], "BELOW_ESTIMATE")  # 514 against 514
        self.assertEqual(c["comm"]["flag"], "")  # 158 against 156
        self.assertEqual(r["notes"], [])  # vLLM 0.33 on mi308x, as calibrated

    def test_no_drift_without_measured_calls(self):
        r = core.check_case(self.case("validation/dsv41-8k-b8-bf16attn.json"), core.load_device("mi308x"))
        self.assertFalse(any("COUNT_DRIFT" in x["flag"] for x in r["classes"]))

    def test_note_for_another_engine_version_or_device(self):
        case = self.case("validation/glm53-hot8k-b1-census.json")
        case["stack"] = {"engine": "vLLM", "version": "0.34"}
        notes = core.check_case(case, core.load_device("mi308x"))["notes"]
        self.assertEqual(len(notes), 1)
        self.assertIn("vLLM 0.33 on mi308x", notes[0])
        self.assertIn("vLLM 0.34 on mi308x", notes[0])
        qwen = self.case("validation/qwen3-4b-a30-decode-b1.json")
        self.assertEqual(core.check_case(qwen, core.load_device("a30"))["notes"], [])
        self.assertIn("on mi308x", core.check_case(qwen, core.load_device("mi308x"))["notes"][0])

    def test_scenario_calibrated_on_replaces_the_models(self):
        m = sf.Model("glm53", "rocm_tuned")
        self.assertNotIn("version", m.spec["calibrated_on"])
        self.assertEqual(sf.Model("glm53", "rocm_stock").spec["calibrated_on"]["version"], "0.33")
        tuned = self.case("case-study/glm53-mi308x-tuned-b1.json")
        notes = core.check_case(tuned, core.load_device("mi308x"))["notes"]
        self.assertEqual(len(notes), 1)
        self.assertIn("record no engine version", notes[0])

    def test_stack_must_be_an_object(self):
        case = self.case("validation/glm53-hot8k-b1-census.json")
        case["stack"] = "vLLM 0.34"
        with self.assertRaises(core.ServedfloorError):
            core.check_case(case, core.load_device("mi308x"))


class Prefill(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        (d / "tiny.toml").write_text(TINY_SPEC, encoding="utf-8")
        (d / "tiny.inventory.json").write_text(json.dumps(tiny_inventory()), encoding="utf-8")
        self.m = sf.Model(d / "tiny.toml")

    def tearDown(self):
        self.tmp.cleanup()

    def test_kv_and_attention_math(self):
        # group "rows": 2 layers, 10 B/token, full context; TINY_SPEC has no q_heads, so bytes only
        b, det, f, _ = core.prefill_kv(self.m, "target", chunk=100, cached=300, tp=1)
        g = {x["group"]: x for x in det}
        self.assertEqual(g["rows"]["bytes"], 2 * ((300 + 100) + 100) * 10)  # read every visible key once + write
        self.assertEqual(g["window"]["bytes"], 2 * (min(400, 16 + 100) + 100) * 1)
        self.assertEqual(g["rows"]["span"], 300 + 50.5)
        self.assertEqual(f, 0.0)

    def test_attention_flops_causal(self):
        e = sf.Model("ergo")
        _, det, f, _ = core.prefill_kv(e, "target", chunk=1024, cached=0, tp=8)
        glob = next(x for x in det if x["group"] == "global")
        # 16 layers x 1024 queries x (1024+1)/2 keys x 8 heads/rank x 4*128 FLOP
        self.assertAlmostEqual(glob["flops"], 16 * 1024 * 512.5 * 8 * 512)
        loc = next(x for x in det if x["group"] == "local-512")
        # mean over queries of min(i, 512): (512*513/2 + 512*512) / 1024 = 384.25 keys
        self.assertAlmostEqual(loc["flops"], 48 * 1024 * 384.25 * 8 * 512)

    def test_mean_capped_closed_form(self):
        for cached, chunk, span in ((0, 1024, 512), (100, 300, 256), (600, 50, 512), (10, 5, 100)):
            brute = sum(min(cached + i, span) for i in range(1, chunk + 1)) / chunk
            self.assertAlmostEqual(core._mean_capped(cached, chunk, span), brute)

    def test_invalid_inputs(self):
        for kw in ({"chunk": 0}, {"chunk": -1}, {"cached": -5}, {"new": -1}, {"new": 0}):
            args = {"tp": 1, "ep": 1, "new": 10, "chunk": 4, "cached": 0} | kw
            with self.assertRaises(core.ServedfloorError):
                core.prefill_run(self.m, DEVICE, **args)

    def test_new_zero_is_a_clean_cli_error(self):
        with self.assertRaises(SystemExit) as cm:
            core.main(["prefill", "--model", "ergo", "--device", "mi308x", "--tp", "8", "--ep", "8", "--new", "0"])
        self.assertIn("new >= 1", str(cm.exception))

    def test_kv_when_cached_covers_the_span(self):
        # window group (span 16): every query already sees a full window, so keys per query == span
        _, det, _, _ = core.prefill_kv(self.m, "target", chunk=100, cached=300, tp=1)
        win = next(x for x in det if x["group"] == "window")
        self.assertEqual(win["span"], 16.0)
        self.assertEqual(win["bytes"], 2 * (16 + 100 + 100) * 1)  # min(seen, span + chunk) read + chunk written
        _, det, _, _ = core.prefill_kv(self.m, "target", chunk=4, cached=16, tp=1)  # cached == span
        self.assertEqual(next(x for x in det if x["group"] == "window")["span"], 16.0)

    def test_kv_ctx_div(self):
        spec = TINY_SPEC + '\n[[kv_groups]]\nname = "sparse"\nlayers = 2\nbytes_per_token = 10\nctx_div = 4\nper = "row"\n'
        d = Path(self.tmp.name)
        (d / "div.toml").write_text(spec.replace('name = "tiny"', 'name = "div"').replace("tiny.inventory", "tiny.inventory"), encoding="utf-8")
        m = sf.Model(d / "div.toml")
        _, det, _, _ = core.prefill_kv(m, "target", chunk=100, cached=300, tp=1)
        g = next(x for x in det if x["group"] == "sparse")
        self.assertEqual(g["bytes"], 2 * (100 + 25) * 10)  # ceil(400 / 4) keys read + ceil(100 / 4) rows written
        self.assertEqual(g["span"], (300 + 50.5) / 4)
        self.assertEqual(g["written_tokens"], 25)

    def test_logits_only_on_needed_rows(self):
        res = core.prefill_step(self.m, DEVICE, tp=1, ep=1, chunk=64, cached=0)
        st = core.kernel_estimate(self.m, DEVICE, res, tp=1, ep=1, batch=0, rows=1)
        heads = [g for g in st["gemm_ops"] if "head" in g["op"]]
        self.assertTrue(heads)
        self.assertTrue(all(g["m"] == 1 for g in heads))  # target LM head and its draft re-read: last token only
        attn = [g for g in st["gemm_ops"] if "attn" in g["op"]]
        self.assertTrue(all(g["m"] == 64 for g in attn))

    def test_mixed_step_comm_per_pass(self):
        res = core.prefill_step(self.m, DEVICE, tp=8, ep=1, chunk=64, cached=0, decode_batch=2, decode_rows=3,
                                decode_ctx=500)
        st = core.kernel_estimate(self.m, DEVICE, res, tp=8, ep=1, batch=2, rows=3)
        # later draft passes carry only decode rows: their all-reduce is the small-message time
        small, _ = core.collective_us(DEVICE, "allreduce", 8, 2 * 64 * 2)
        self.assertGreater(st["classes"]["comm"]["ms"], 0)
        self.assertAlmostEqual(st["classes"]["draft"]["calls"] > 0, True)
        self.assertEqual(small, 10.0)

    def test_run_chunks_and_grows_cache(self):
        r = core.prefill_run(self.m, DEVICE, tp=1, ep=1, new=250, chunk=100, cached=50)
        self.assertEqual([x["chunk"] for x in r["steps"]], [100, 100, 50])
        self.assertEqual([x["cached"] for x in r["steps"]], [50, 150, 250])
        self.assertAlmostEqual(r["kernel_est_ms"], sum(x["kernel_est_ms"] for x in r["steps"]))
        self.assertGreater(r["input_tok_per_s_kernel_est"], 0)

    def test_mixed_step_adds_decode_rows(self):
        alone = core.prefill_step(self.m, DEVICE, tp=1, ep=1, chunk=64, cached=0)
        mixed = core.prefill_step(self.m, DEVICE, tp=1, ep=1, chunk=64, cached=0, decode_batch=2, decode_rows=3,
                                  decode_ctx=500)
        self.assertEqual(alone["pass_tokens"][0], 64)
        self.assertEqual(mixed["pass_tokens"][0], 64 + 6)
        self.assertEqual(len(mixed["draft_rows"]), 3)  # one draft pass over the step + two decode-only passes
        self.assertGreater(mixed["bytes_per_rank"]["kv:target"], alone["bytes_per_rank"]["kv:target"])
        self.assertEqual(mixed["out_tokens"], 64 + 2 * 3)

    def test_large_messages_use_rccl(self):
        us, src = core.collective_us(DEVICE, "allreduce", 8, 64 * 1024 * 1024)
        self.assertEqual(src, "rccl")
        self.assertEqual(core.collective_us(DEVICE, "allreduce", 8, 65536)[1], "measured")

    def test_prefill_check_case(self):
        case = {"kind": "prefill", "model": "ergo", "label": "illustrative",
                "layout": {"tp": 8, "ep": 8, "new": 16384, "chunk": 8192}, "measured_ttft_s": 3.0}
        r = core.check_case(case, DEVICE)
        self.assertEqual(r["chunks"], 2)
        self.assertAlmostEqual(r["measured_to_model"], round(3000 / r["kernel_est_ms"], 2))
        self.assertAlmostEqual(sum(x["kernel_est_ms"] for x in r["classes"]), r["kernel_est_ms"], places=0)

    def test_cli(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = core.main(["prefill", "--model", "ergo", "--device", "mi308x", "--tp", "8", "--ep", "8",
                            "--new", "16384", "--cached", "0", "--json", str(Path(d) / "p.json")])
            r = json.loads((Path(d) / "p.json").read_text(encoding="utf-8"))["runs"][0]
        self.assertEqual(rc, 0)
        self.assertEqual(r["chunks"], 2)
        self.assertEqual(r["steps"][-1]["binding"], "compute")
        self.assertIn("in tok/s", buf.getvalue())


class Formulas(unittest.TestCase):
    def test_expert_touch(self):
        self.assertAlmostEqual(sf.expert_touch(256, 8, 1), 8.0)
        self.assertLess(sf.expert_touch(256, 8, 10_000), 256.0 + 1e-9)

    def test_kernel_tag(self):
        mem = sf.kernel_tag(DEVICE, us=1000.0, nbytes=2.0e9, flops=0)  # 2000 GB/s for 1 ms
        self.assertAlmostEqual(mem["mem_pct"], 50.0)
        self.assertEqual(mem["tag"], "memory")
        self.assertEqual(sf.kernel_tag(DEVICE, us=1000.0, nbytes=1e6, flops=0)["tag"], "latency")
        comp = sf.kernel_tag(DEVICE, us=1000.0, nbytes=1e6, flops=300e9, fmt="bf16")
        self.assertEqual(comp["tag"], "compute")
        self.assertAlmostEqual(comp["roofline_gap"], 1.5)


class PublicRecords(unittest.TestCase):
    def test_equally_near_decode_attention_shapes_give_the_geometric_mean(self):
        dev = sf.load_device("mi308x")
        rows = dev["attn_table"]["attn_vllm_rocm"]
        one = {s: [r for r in rows if (r[3], r[4], r[5]) == s] for s in ((8, 2, 128), (16, 4, 128))}
        args = ("attn_vllm_rocm", 16, 1, 8450, 16, 2, 128, 512.0, 512.0)
        ua, ub = (core.attn_lookup(r, dev, *args)[0] for r in one.values())
        us, src = core.attn_lookup(rows, dev, *args)
        self.assertEqual(src, "nearest-shape")
        self.assertAlmostEqual(us, (ua * ub) ** 0.5, delta=1e-6 * us)
        self.assertAlmostEqual(core.attn_lookup(rows[::-1], dev, *args)[0], us, delta=1e-6 * us)

    def test_bundled_mi308x_rebuilds_from_published_measurement_records(self):
        rec = ROOT / "examples/records-mi308x"
        built = sf.build_device(rec / "records.jsonl", rec / "rccl.jsonl", 5325.0, "mi308x", base=ROOT,
                                extra=[rec / "extra.jsonl", rec / "graph-replay.jsonl", rec / "moe-largem.jsonl",
                                       rec / "moe-dsv-ep4.jsonl", rec / "prefill-indexer.jsonl",
                                       rec / "wvsplitk.jsonl", rec / "mla-longctx.jsonl", rec / "attn-rocm.jsonl",
                                       rec / "activation.jsonl"])
        self.assertEqual(built, sf.load_device("mi308x"))


class KernelMinAlias(unittest.TestCase):
    def test_kernel_floor_record_type_is_read_as_kernel_min(self):
        import tempfile
        rec = ROOT / "examples/records-synthetic"
        with tempfile.TemporaryDirectory() as t:
            x = Path(t) / "x.jsonl"
            x.write_text('{"type": "kernel_floor", "us": 3.5, "what": "old name"}\n', encoding="utf-8")
            dev = sf.build_device(rec / "records.jsonl", rec / "rccl.jsonl", None, "s", base=ROOT, extra=[x])
        self.assertEqual(dev["kernel_min_us"], 3.5)


class ActivationTraffic(unittest.TestCase):
    def test_activation_record_sets_the_rate(self):
        import tempfile
        rec = ROOT / "examples/records-synthetic"
        with tempfile.TemporaryDirectory() as t:
            x = Path(t) / "x.jsonl"
            x.write_text('{"type": "activation", "gbps": 1000.0, "what": "slope"}\n', encoding="utf-8")
            dev = sf.build_device(rec / "records.jsonl", rec / "rccl.jsonl", None, "s", base=ROOT, extra=[x])
            self.assertEqual((dev["activation_gbps"], dev["activation_note"]), (1000.0, "slope"))
            x.write_text('{"type": "activation", "gbps": 0}\n', encoding="utf-8")
            with self.assertRaises(sf.ServedfloorError):
                sf.build_device(rec / "records.jsonl", rec / "rccl.jsonl", None, "s", base=ROOT, extra=[x])

    def test_prefill_small_kernels_move_their_bytes_at_the_activation_rate(self):
        model = sf.Model("qwen3-32b")
        act = model.spec["activations"]
        dev = sf.load_device("mi308x")
        for tp in (2, 4):
            per_tok = act["bytes_per_token_layer"] + act["sharded_bytes_per_token_layer"] / tp
            for d, gbps in ((dev, dev["activation_gbps"]),
                            ({k: v for k, v in dev.items() if k != "activation_gbps"}, dev["hbm_read_stream_gbps"])):
                ps = sf.prefill_step(model, d, tp=tp, ep=1, chunk=8192)
                ke = sf.kernel_estimate(model, d, ps, tp=tp, ep=1, batch=1, rows=8192, tables=False)
                want = 64 * 8192 * per_tok / (gbps * 1e3)
                self.assertGreater(ke["classes"]["other"]["ms"] * 1e3, want)  # plus the per-step kernels
                self.assertLess(ke["classes"]["other"]["ms"] * 1e3, want + 200)
        ps = sf.prefill_step(model, dev, tp=4, ep=1, chunk=8192)
        other = {flag: sf.kernel_estimate(model, dev, ps, tp=4, ep=1, batch=1, rows=8192, tables=False,
                                          **({flag: True} if flag else {}))["classes"]["other"]["ms"]
                 for flag in (None, "stream", "board")}
        self.assertGreater(other[None], 2.5 * other["stream"])  # --stream / --board price them at those rates
        self.assertGreater(other["stream"], other["board"])
        ds = sf.decode_step(model, dev, tp=4, ep=1, batch=8, ctx=2450, rows=1)  # decode: launch-bound, unchanged
        bare = sf.Model("qwen3-32b")
        bare.spec.pop("activations")
        self.assertEqual(sf.kernel_estimate(model, dev, ds, tp=4, ep=1, batch=8, rows=1)["kernel_est_ms"],
                         sf.kernel_estimate(bare, dev, ds, tp=4, ep=1, batch=8, rows=1)["kernel_est_ms"])


class BundledA30(unittest.TestCase):
    def test_rebuilds_from_published_measurement_records(self):
        rec = ROOT / "examples/records-a30"
        built = sf.build_device(rec / "records.jsonl", None, 933.0, "a30", base=ROOT,
                                extra=[rec / "extra.jsonl", rec / "qwen3-attn.jsonl"])
        self.assertEqual(built, sf.load_device("a30"))
        self.assertEqual(built["gemm_peak_tflops"]["bf16"]["tflops"], 119.19)
        self.assertEqual(built["hbm_read_gbps"], 874.7)


class ExtraRead(unittest.TestCase):
    def test_achieved_read_from_serving_wins_and_keeps_microbench(self):
        rec = ROOT / "examples/records-synthetic"
        with tempfile.TemporaryDirectory() as d:
            x = Path(d) / "x.jsonl"
            x.write_text(json.dumps({"type": "hbm", "op": "read", "gbps": 4500.0, "what": "regression"}) + "\n", encoding="utf-8")
            dev = sf.build_device(rec / "records.jsonl", rec / "rccl.jsonl", None, "s", base=ROOT, extra=[x])
            self.assertEqual((dev["hbm_read_gbps"], dev["hbm_read_microbench_gbps"]), (4500.0, 4000.0))
            x.write_text(json.dumps({"type": "hbm", "op": "read", "gbps": 100.0, "what": "slow"}) + "\n", encoding="utf-8")
            dev = sf.build_device(rec / "records.jsonl", rec / "rccl.jsonl", None, "s", base=ROOT, extra=[x])
            self.assertEqual(dev["hbm_read_gbps"], 4000.0)


class ReadRecords(unittest.TestCase):
    def test_two_reads_per_size_keep_the_best_and_the_detail(self):
        rec = ROOT / "examples/records-synthetic"
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rows = [json.loads(x) for x in (rec / "records.jsonl").read_text(encoding="utf-8").splitlines()]
            rows.append({"type": "hbm", "op": "read", "gib": 4, "gbps": 4300.0, "via": "gemv_m8_bf16"})
            rows.append({"type": "hbm", "op": "read", "gib": 1, "gbps": 100.0, "via": "gemv_m8_bf16"})
            (d / "r.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            dev = sf.build_device(d / "r.jsonl", None, None, "two", base=d)
            self.assertEqual(dev["hbm_read_by_gib"], {"1": 3600.0, "4": 4300.0, "16": 3950.0})
            self.assertEqual(dev["hbm_read_by_via"]["4"], {"read": 4000.0, "gemv_m8_bf16": 4300.0})
            self.assertEqual((dev["hbm_read_gbps"], dev["hbm_read_at_gib"]), (4300.0, 4))

    def test_extra_read_clears_the_size(self):
        rec = ROOT / "examples/records-synthetic"
        with tempfile.TemporaryDirectory() as d:
            x = Path(d) / "x.jsonl"
            x.write_text(json.dumps({"type": "hbm", "op": "read", "gbps": 4500.0, "what": "regression"}) + "\n", encoding="utf-8")
            dev = sf.build_device(rec / "records.jsonl", None, None, "s", base=ROOT, extra=[x])
            self.assertIsNone(dev["hbm_read_at_gib"])
            self.assertEqual(dev["hbm_read_by_gib"]["4"], 4000.0)


class Resolve(unittest.TestCase):
    def test_same_named_directory_in_cwd_is_not_a_model(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "ergo").mkdir()
            old = os.getcwd()
            os.chdir(d)
            try:
                self.assertEqual(core._resolve("ergo", "model", ".toml").name, "ergo.toml")
                self.assertEqual(sf.Model("ergo").spec["name"], "Amazon-FMR/Ergo")
            finally:
                os.chdir(old)


class Warnings(unittest.TestCase):
    def test_tp_without_collective_data_warns_once(self):
        import contextlib
        import io
        core._WARNED.clear()
        m = sf.Model("ergo")
        dev = sf.load_device("a30")  # no collectives at all
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            res = sf.decode_step(m, dev, tp=2, ep=1, batch=1, ctx=1024)
            st = sf.kernel_estimate(m, dev, res, tp=2, ep=1, batch=1, rows=1)
            sf.decode_step(m, dev, tp=2, ep=1, batch=2, ctx=1024)
        self.assertEqual(st["allreduce_source"], "none")
        self.assertEqual(buf.getvalue().count("warning:"), 1)
        self.assertIn("TP2", buf.getvalue())
        buf = io.StringIO()
        core._WARNED.clear()
        with contextlib.redirect_stderr(buf):  # the kernel-estimate path warns on its own too
            core.kernel_estimate(m, dev, res, tp=2, ep=1, batch=1, rows=1)
        self.assertEqual(buf.getvalue().count("warning:"), 1)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):  # an explicit --ar-us is not a gap
            core._WARNED.clear()
            sf.decode_step(m, dev, tp=2, ep=1, batch=1, ctx=1024, ar_us=5.0)
        self.assertEqual(buf.getvalue(), "")


class BoardKernelEstimate(unittest.TestCase):
    def test_board_applies_to_the_kernel_estimate(self):
        m, dev = sf.Model("ergo"), sf.load_device("mi308x")
        res = sf.decode_step(m, dev, tp=8, ep=8, batch=1, ctx=8192, board=True)
        measured = sf.kernel_estimate(m, dev, res, tp=8, ep=8, batch=1, rows=1)
        board = sf.kernel_estimate(m, dev, res, tp=8, ep=8, batch=1, rows=1, board=True)
        self.assertLess(board["kernel_est_ms"], measured["kernel_est_ms"])
        with self.assertRaises(core.ServedfloorError):
            sf.kernel_estimate(m, DEVICE, res, tp=8, ep=8, batch=1, rows=1, board=True)

    def test_board_prices_analytical_gemms_but_not_measured_ones(self):
        fam = next(iter(DEVICE["gemm_table"]))
        m0, n0, k0, us0 = DEVICE["gemm_table"][fam][0]
        board = DEVICE["hbm_read_gbps"] * 4
        self.assertEqual(sf.gemm_us(DEVICE, fam, m0, n0, k0, None, read_gbps=board),
                         sf.gemm_us(DEVICE, fam, m0, n0, k0, None))
        far = (m0, n0 * 64, k0 * 64)  # beyond two octaves of every shape: analytical speed of light
        slow, src = sf.gemm_us(DEVICE, fam, *far, None)
        fast, src_b = sf.gemm_us(DEVICE, fam, *far, None, read_gbps=board)
        self.assertEqual((src, src_b), ("analytical", "analytical"))
        self.assertLess(fast, slow)


class Errors(unittest.TestCase):
    def test_bad_model_toml_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.toml"
            p.write_text("roles = {", encoding="utf-8")
            with self.assertRaisesRegex(core.ServedfloorError, "bad.toml"):
                sf.Model(p)
            p.write_text('hidden_size = 8\n[roles]\n"x" = "attn"\n', encoding="utf-8")
            with self.assertRaisesRegex(core.ServedfloorError, "missing inventory, parallel"):
                sf.Model(p)

    def test_missing_records_is_a_clean_error(self):
        with self.assertRaises(SystemExit) as cm:
            core.main(["device", "--records", "/nonexistent/records.jsonl", "--name", "x"])
        self.assertIn("no records file", str(cm.exception))
        with self.assertRaises(core.ServedfloorError):
            sf.build_device(Path("/nonexistent/records.jsonl"), None, None, "x")

    def test_unknown_scenario_and_format(self):
        with self.assertRaises(core.ServedfloorError):
            sf.Model("ergo", "nope")
        with self.assertRaises(core.ServedfloorError):
            sf.served_bytes("int3", [4, 4], 1, 1)

    def test_board_without_figure(self):
        with self.assertRaises(core.ServedfloorError):
            sf.decode_step(sf.Model("ergo"), DEVICE, tp=8, ep=8, batch=1, ctx=8192, board=True)

    def test_unknown_kernel_dtype(self):
        with self.assertRaises(core.ServedfloorError):
            sf.kernel_tag(DEVICE, us=10.0, nbytes=1e6, flops=0, fmt="int3")

    def test_kernel_family_missing_from_device(self):
        a30 = sf.load_device("a30")
        with self.assertRaises(core.ServedfloorError) as cm:
            sf.kernel_tag(a30, us=10.0, nbytes=1e6, flops=1e9, fmt="fp8")
        self.assertEqual(str(cm.exception), "device a30 has no measured fp8 peak (has: bf16)")
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            core.main(["kernel", "--device", "a30", "--in", str(ROOT / "examples/kernels.jsonl")])
        rows = [json.loads(line) for line in buf.getvalue().splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertIn("tag", rows[0])
        self.assertEqual(rows[1]["error"], "device a30 has no measured fp8 peak (has: bf16)")
        self.assertIn("tag", rows[2])

    def test_input_validation_is_one_line(self):
        base = ["--model", "ergo", "--device", "mi308x", "--tp", "8", "--ep", "8", "--batch", "1", "--ctx", "1024"]

        def fails(argv, needle):
            with self.assertRaises(SystemExit) as cm:
                core.main(argv)
            self.assertIsInstance(cm.exception.code, str)
            self.assertIn(needle, cm.exception.code)
            self.assertNotIn("\n", cm.exception.code)

        def swap(args, flag, val):
            i = args.index(flag)
            return args[:i + 1] + [val] + args[i + 2:]

        for flag in ("--tp", "--ep", "--batch", "--ctx"):
            fails(["decode"] + swap(base, flag, "0"), f"{flag} must be >= 1")
        fails(["decode"] + base + ["--rows", "0"], "--rows must be >= 1")
        pre = ["prefill", "--model", "ergo", "--device", "mi308x", "--new", "100"]
        fails(pre + ["--tp", "0"], "--tp must be >= 1")
        fails(pre + ["--ep", "0"], "--ep must be >= 1")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            bad = d / "records.jsonl"
            bad.write_text('{"type": "info"}\nthis is not json\n', encoding="utf-8")
            fails(["device", "--records", str(bad), "--name", "x"], "line 2 is not a JSON object")
            bad.write_text("[1, 2]\n", encoding="utf-8")
            fails(["device", "--records", str(bad), "--name", "x"], "line 1 is not a JSON object")
            fails(["inventory", "--weights-dir", str(d / "missing"), "--out", str(d / "i.json")], "not a directory")
            fails(["inventory", "--weights-dir", str(d), "--out", str(d / "i.json")], "no *.safetensors")

    def test_missing_input_files(self):
        with self.assertRaises(SystemExit):
            core.main(["check", "--device", "mi308x", "/nonexistent/case.json"])
        with self.assertRaises(SystemExit):
            core.main(["kernel", "--device", "mi308x", "--in", "/nonexistent/k.jsonl"])

    def test_sources_never_absolute(self):
        self.assertEqual(core._rel(Path("/elsewhere/records.jsonl"), ROOT), "records.jsonl")

    def test_missing_model_or_device(self):
        with self.assertRaises(core.ServedfloorError):
            sf.Model("no-such-model")
        with self.assertRaises(core.ServedfloorError):
            sf.load_device("no-such-device")


class CLICommands(unittest.TestCase):
    def run_cli(self, *argv):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = core.main(list(argv))
        return rc, buf.getvalue()

    def test_device_inventory_check_kernel(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rec = ROOT / "examples/records-synthetic"
            rc, _ = self.run_cli("device", "--records", str(rec / "records.jsonl"), "--rccl", str(rec / "rccl.jsonl"),
                                 "--extra", str(rec / "extra.jsonl"), "--name", "x", "--out", str(d / "x.json"))
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads((d / "x.json").read_text(encoding="utf-8"))["kernel_min_us"], 4.0)
            raw = {"dir": "synthetic", "shards": {"a.safetensors": {"layers.0.w.weight": ["BF16", [4, 4], 32],
                                                                     "layers.1.w.weight": ["BF16", [4, 4], 32]}}}
            import gzip
            with gzip.open(d / "raw.json.gz", "wt", encoding="utf-8") as f:
                json.dump(raw, f)
            rc, out = self.run_cli("inventory", "--raw", str(d / "raw.json.gz"), "--out", str(d / "inv.json"))
            inv = json.loads((d / "inv.json").read_text(encoding="utf-8"))
            self.assertEqual((inv["tensor_count"], inv["weight_bytes"], inv["groups"][0]["n"]), (2, 64, 2))
            rc, out = self.run_cli("check", "--device", "mi308x", str(ROOT / "examples/check/ergo-illustrative.json"),
                                   "--json", str(d / "c.json"))
            res = json.loads((d / "c.json").read_text(encoding="utf-8"))[0]
            other = next(x for x in res["classes"] if x["class"] == "other")
            self.assertEqual(other["flag"], "NOT_MODELLED")
            self.assertIn("kernel est", out)
            rc, out = self.run_cli("kernel", "--device", "mi308x", "--in", str(ROOT / "examples/kernels.jsonl"))
            tags = [json.loads(line)["tag"] for line in out.splitlines()]
            self.assertEqual(tags, ["latency", "memory", "compute"])

    def test_version(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit):
            core.main(["--version"])
        self.assertEqual(buf.getvalue().strip(), sf.__version__)

class CLI(unittest.TestCase):
    def test_selfcheck_cli(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = core.main(["selfcheck", "--device", "mi308x", "--json", str(Path(d) / "s.json")])
            res = json.loads((Path(d) / "s.json").read_text(encoding="utf-8"))
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("mi308x: leave-one-out GEMM prediction error", out)
        self.assertIn("blockscale_bpreshuffle", out)
        self.assertIn("bf16", res)

    def test_decode_labels(self):
        import contextlib
        import io
        for dev, label in (("mi308x", "(read rate from an extra measurement record; micro-benchmark 3124 GB/s)"),
                           ("a30", "(measured micro-benchmark)")):
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                core.main(["decode", "--model", "ergo", "--device", dev, "--tp", "1", "--batch", "1", "--ctx", "1024"])
            self.assertIn(label.rstrip(), buf.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            core.main(["decode", "--model", "ergo", "--device", "mi308x", "--tp", "8", "--ep", "8", "--batch", "1",
                       "--ctx", "1024", "--board"])
        self.assertIn("(board)", buf.getvalue())
        self.assertIn("all-reduce: measured engine all-reduce", buf.getvalue())

    def test_decode_runs(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            out = Path(d) / "r.json"
            rc = core.main(["decode", "--model", "ergo", "--device", "example-synthetic", "--tp", "8", "--ep", "8",
                            "--batch", "1", "--ctx", "8192", "--json", str(out)])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["results"][0]["batch"], 1)


def _dev_with_tables(util: float = 0.5) -> dict:
    """mi308x plus synthetic MoE and attention tables whose times are the speed of light divided by `util`."""
    dev = {k: v for k, v in core.load_device("mi308x").items() if k != "prefill_attn_table"}
    fam = "moe_aiter_fp8"
    moe = []
    for n, k in ((256, 6144), (2048, 6144)):
        for t in (1, 6, 24, 96, 192):
            d = core.expert_touch(256, 8, t)
            moe.append([t, 8, 256, n, k, d, core._moe_sol_us(dev, fam, t * 8, d, n, k) / util])
    dev["moe_table"] = {fam: moe}
    att = []
    for b in (1, 4, 16):
        for ctx in (1024, 8192, 32768):
            for rows in (1, 6):
                kb, fp = 576.0, 2176.0
                att.append([b, rows, ctx, 8, 1, 576, core._attn_sol_us(dev, "attn_aiter_mla_fp8", b, rows, ctx, 8, kb, fp) / util,
                            kb, fp])
    dev["attn_table"] = {"attn_aiter_mla_fp8": att}
    return dev


class KernelTables(unittest.TestCase):
    def test_moe_provenance_and_interpolation(self):
        dev = _dev_with_tables()
        fam = "moe_aiter_fp8"
        sol = lambda t, n: core._moe_sol_us(dev, fam, t * 8, core.expert_touch(256, 8, t), n, 6144)  # noqa: E731
        us, src = core.moe_us(dev, fam, 12 * 8, core.expert_touch(256, 8, 12), 256, 6144)
        self.assertEqual(src, "measured")
        self.assertAlmostEqual(us, sol(12, 256) / 0.5, delta=sol(12, 256) * 0.06)  # utilisation constant => time = sol / 0.5
        self.assertEqual(core.moe_us(dev, fam, 6 * 8, core.expert_touch(256, 8, 6), 256, 6144)[1], "measured")
        self.assertEqual(core.moe_us(dev, fam, 1024 * 8, 256.0, 256, 6144)[1], "extrapolated")
        self.assertEqual(core.moe_us(dev, fam, 12 * 8, 5.0, 256, 6144)[1], "extrapolated")  # far fewer distinct experts
        self.assertEqual(core.moe_us(dev, fam, 24 * 8, core.expert_touch(256, 8, 24), 384, 6144)[1], "nearest-shape")
        self.assertIsNone(core.moe_us(dev, fam, 24 * 8, 100.0, 16, 6144))
        self.assertIsNone(core.moe_us(dev, "moe_other", 8, 8.0, 256, 6144))

    def test_attn_provenance(self):
        dev = _dev_with_tables()
        fam = "attn_aiter_mla_fp8"
        args = (8, 1, 576, 576.0, 2176.0)
        us, src = core.attn_us(dev, fam, 4, 6, 8192, *args)
        self.assertEqual(src, "measured")
        sol = core._attn_sol_us(dev, fam, 4, 6, 8192, 8, 576.0, 2176.0)
        self.assertAlmostEqual(us, sol / 0.5, delta=sol * 0.01)
        self.assertEqual(core.attn_us(dev, fam, 4, 6, 400000, *args)[1], "extrapolated")
        self.assertEqual(core.attn_us(dev, fam, 4, 3, 8192, *args)[1], "nearest-shape")  # rows borrowed
        self.assertEqual(core.attn_us(dev, fam, 4, 1, 8192, 16, 1, 576, 576.0, 2176.0)[1], "nearest-shape")  # heads borrowed
        self.assertIsNone(core.attn_us(dev, fam, 4, 1, 8192, 8, 1, 64, 128.0, 256.0))

    def test_kernel_estimate_uses_tables(self):
        dev = _dev_with_tables(util=0.25)
        no_tables = {k: v for k, v in core.load_device("mi308x").items() if k not in ("moe_table", "attn_table")}
        m = core.Model("glm53")
        res = core.decode_step(m, dev, tp=8, ep=1, batch=4, ctx=8192, rows=1)
        with_t = core.kernel_estimate(m, dev, res, tp=8, ep=1, batch=4, rows=1)
        base = core.kernel_estimate(m, no_tables, res, tp=8, ep=1, batch=4, rows=1)
        self.assertEqual(set(base["moe_ms_by_source"]), {"analytical"})  # includes the draft pass's layer
        self.assertEqual(set(base["attn_ms_by_source"]), {"analytical"})
        self.assertGreaterEqual(base["moe_ms_by_source"]["analytical"], base["classes"]["moe"]["ms"])
        self.assertIn("measured", with_t["moe_ms_by_source"])
        self.assertNotEqual(with_t["classes"]["moe"]["ms"], base["classes"]["moe"]["ms"])
        self.assertTrue(any(k != "analytical" for k in with_t["attn_ms_by_source"]))
        self.assertEqual(with_t["classes"]["gemm"], base["classes"]["gemm"])  # other classes unchanged
        pre = core.prefill_run(m, dev, tp=8, ep=1, new=4096, chunk=4096)
        pre0 = core.prefill_run(m, no_tables, tp=8, ep=1, new=4096, chunk=4096)
        self.assertEqual(pre["kernel_est_ms"], pre0["kernel_est_ms"])  # prefill never uses the decode tables

    def test_absent_tables_leave_profile_and_selfcheck_alone(self):
        syn = core.load_device("example-synthetic")
        self.assertNotIn("moe_table", syn)
        self.assertNotIn("attn_table", syn)
        self.assertNotIn("bmm_table", syn)
        self.assertEqual(core.kernel_selfcheck(syn), {})
        dev = core.load_device("a30")
        self.assertNotIn("moe_table", dev)
        self.assertIn("attn_table", dev)
        self.assertNotIn("bmm_table", dev)
        self.assertEqual(set(core.kernel_selfcheck(dev)), {"attn:attn_vllm_fa"})
        mi = core.load_device("mi308x")
        self.assertIn("moe_table", mi)
        self.assertIn("attn_table", mi)
        self.assertIn("bmm_table", mi)
        self.assertTrue({"moe:moe_aiter_fp8", "moe:moe_aiter_bf16", "attn:attn_aiter_mla_fp8", "attn:attn_indexer_fp8"} <= set(core.kernel_selfcheck(mi)))

    def test_moe_skips_kept_with_reason(self):
        out = {}
        core._add_kernel_tables(out, [
            {"type": "bench_skipped", "section": "moe", "what": "moe_vllm_fp8 E=384 n=576 k=5120 T=256",
             "reason": "probe failed at T=256: n not divisible by group_size 128"},
            {"type": "bench_skipped", "section": "moe", "what": "free text", "reason": "time cap",
             "family": "moe_aiter_fp8", "experts": 999, "n": 576, "k": 5120},
            {"type": "bench_skipped", "section": "moe", "what": "all", "reason": "no expert shape"},
            {"type": "bench_skipped", "section": "attention", "what": "x", "reason": "ignored"},
        ])
        self.assertEqual(out["moe_skipped"], {
            "moe_vllm_fp8": [{"experts": 384, "n": 576, "k": 5120,
                              "reason": "probe failed at T=256: n not divisible by group_size 128"}],
            "moe_aiter_fp8": [{"experts": 999, "n": 576, "k": 5120, "reason": "time cap"}]})
        out = {}
        core._add_kernel_tables(out, [{"type": "bench_skipped", "section": "attention", "what": "x", "reason": "r"}])
        self.assertNotIn("moe_skipped", out)

    def test_moe_skip_records_carry_identity(self):
        from servedfloor import kernelbench
        rec = kernelbench._skipped("moe", "t", "r", family="moe_torch", experts=8, n=None)
        self.assertEqual(rec, {"type": "bench_skipped", "section": "moe", "what": "t", "reason": "r",
                               "family": "moe_torch", "experts": 8})

    def test_selfcheck_and_device_build(self):
        dev = _dev_with_tables()
        res = core.kernel_selfcheck(dev)
        self.assertEqual(set(res), {"moe:moe_aiter_fp8", "attn:attn_aiter_mla_fp8"})
        for rows in res.values():
            self.assertTrue(rows)
            self.assertTrue({"point", "shape"} >= {r["mode"] for r in rows})
            pts = [abs(r["err"]) for r in rows if r["mode"] == "point"]
            self.assertLess(sorted(pts)[len(pts) // 2], 0.10)  # constant utilisation interpolates well
        with tempfile.TemporaryDirectory() as d:
            rec = Path(d) / "r.jsonl"
            rows = [{"type": "hbm", "op": "read", "gib": 1, "gbps": 3000}, {"type": "gemm", "family": "bf16", "m": 1,
                    "n": 8, "k": 8, "us": 5.0, "tflops": 1.0},
                    {"type": "moe", "family": "moe_torch", "tokens": 1, "top_k": 2, "experts": 8, "n": 64, "k": 128,
                     "distinct": 2, "us": 10.0},
                    {"type": "attn", "family": "attn_sdpa", "batch": 1, "rows": 1, "ctx": 256, "q_heads": 4, "kv_heads": 2,
                     "head_dim": 32, "us": 20.0}]
            rec.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            prof = core.build_device(rec, None, None, "t", base=Path(d))
        self.assertEqual(prof["moe_table"]["moe_torch"], [[1, 2, 8, 64, 128, 2, 10.0]])
        self.assertEqual(prof["attn_table"]["attn_sdpa"], [[1, 1, 256, 4, 2, 32, 20.0, None, None]])
        # a row without kv_bytes uses 2 (K and V) x kv_heads x head_dim x BF16
        self.assertEqual(core._attn_defaults(prof["attn_table"]["attn_sdpa"][0]), (4.0 * 2 * 32, 4.0 * 32))


class RobustnessAndFixes(unittest.TestCase):
    def test_collective_extrapolates_linearly_above_largest_point(self):
        dev = {"collectives": [
            {"op": "allreduce", "ranks": 8, "bytes": 1000, "us": 10.0},
            {"op": "allreduce", "ranks": 8, "bytes": 2000, "us": 30.0},
            {"op": "allreduce", "ranks": 8, "bytes": 2000, "us": 30.0},  # duplicate bytes deduplicated
        ]}
        self.assertEqual(core.collective_us(dev, "allreduce", 8, 500), (10.0, "measured"))
        self.assertEqual(core.collective_us(dev, "allreduce", 8, 2000), (30.0, "measured"))
        us, src = core.collective_us(dev, "allreduce", 8, 3000)
        self.assertEqual(src, "extrapolated")
        self.assertAlmostEqual(us, 50.0, places=6)
        # Single-point table clamps flat but still tags extrapolated above the point.
        single = {"collectives": [{"op": "allreduce", "ranks": 8, "bytes": 1000, "us": 12.0}]}
        self.assertEqual(core.collective_us(single, "allreduce", 8, 2000), (12.0, "extrapolated"))
        # Bundled MI308X 96 MiB (GLM-5.3 8K prefill) extrapolates above 64 MiB (425.178 us) instead of clamping.
        mi = sf.load_device("mi308x")
        us96, src96 = core.collective_us(mi, "allreduce", 8, 8192 * 6144 * 2)
        self.assertEqual(src96, "extrapolated")
        self.assertAlmostEqual(us96, 425.178 + (425.178 - 223.653), places=3)
        # Past 4x the largest measured point (256 MiB), stay on the extrapolated engine curve when RCCL has no larger
        # measured point (avoids a non-monotonic drop/jump on MI308X where both tables stop at 64 MiB).
        for ranks in (2, 4, 8):
            at_256, s256 = core.collective_us(mi, "allreduce", ranks, 256 * 1024 * 1024)
            past_256, spast = core.collective_us(mi, "allreduce", ranks, 256 * 1024 * 1024 + 1024)
            self.assertEqual((s256, spast), ("extrapolated", "extrapolated"))
            self.assertGreaterEqual(past_256, at_256)

    def test_scenario_compute_format_and_dsv41_bf16_attention(self):
        mi = sf.load_device("mi308x")
        fp8 = sf.Model("dsv41", "fp8_attention")
        bf16 = sf.Model("dsv41", "bf16_attention")
        self.assertEqual(fp8.compute_format("attn_split", "target"), "fp8")
        self.assertEqual(fp8.compute_format("attn_split", "draft"), "bf16")
        self.assertEqual(fp8.compute_format("attn_repl", "draft"), "bf16")
        self.assertEqual(bf16.compute_format("attn_split", "target"), "bf16")
        self.assertEqual(bf16.compute_format("attn_repl", "target"), "bf16")
        r_fp8 = sf.decode_step(fp8, mi, tp=4, ep=4, batch=8, ctx=8192, rows=6)
        r_bf16 = sf.decode_step(bf16, mi, tp=4, ep=4, batch=8, ctx=8192, rows=6)
        self.assertAlmostEqual(r_fp8["t_compute_ms"], 1.5833, places=3)
        self.assertAlmostEqual(r_bf16["t_compute_ms"], 1.9273, places=3)
        self.assertGreater(r_bf16["t_compute_ms"], r_fp8["t_compute_ms"])
        from servedfloor import diagnose
        # Dotted section.role key (draft.attn_split) must not break or override target roofline computation.
        cr = diagnose._class_roofline_ms(fp8, mi, r_fp8, tp=4, ep=4, batch=8, rows=6)
        self.assertIn("attention", cr)

    def test_analytical_moe_includes_fused_shared_flops(self):
        # Compute-bound analytical MoE (huge bandwidth, modest compute, no moe_table): shared FLOPs must add to time.
        mi = sf.load_device("mi308x")
        dev = json.loads(json.dumps(mi))
        dev["hbm_read_gbps"] = 1e9
        dev["moe_table"] = {}
        dev["kernel_min_us"] = 0.0
        m_with = sf.Model("glm53")
        m_without = sf.Model("glm53")
        m_without.spec["kernels"]["moe_includes"] = []
        r1 = sf.prefill_step(m_with, dev, tp=8, ep=1, chunk=8192, cached=0)
        r2 = sf.prefill_step(m_without, dev, tp=8, ep=1, chunk=8192, cached=0)
        k1 = sf.kernel_estimate(m_with, dev, r1, tp=8, ep=1, batch=0, rows=1, tables=False)
        k2 = sf.kernel_estimate(m_without, dev, r2, tp=8, ep=1, batch=0, rows=1, tables=False)
        self.assertEqual(k1["moe_ops"][0]["source"], "analytical")
        # GLM-5.3 has 8 routed + 1 shared expert of identical size -> 9/8 = 1.125x FLOPs.
        self.assertAlmostEqual(k1["classes"]["moe"]["ms"] / k2["classes"]["moe"]["ms"], 9 / 8, places=3)
        # Unfused routed-only moe_table hit (E=256, top_k=8) when compute-bound must also charge shared-expert FLOPs.
        dev["moe_table"] = {"moe_aiter_fp8": [[8192, 8, 256, 256, 6144, 256, 100.0]]}
        k_unfused = sf.kernel_estimate(m_with, dev, r1, tp=8, ep=1, batch=0, rows=1, tables=False, moe_measured_only=True)
        self.assertEqual(k_unfused["moe_ops"][0]["source"], "measured")
        self.assertFalse(k_unfused["moe_ops"][0]["shared_in_table"])
        shared_only_ms = k1["classes"]["moe"]["ms"] - k2["classes"]["moe"]["ms"]
        self.assertGreater(k_unfused["classes"]["moe"]["ms"], 75 * 0.1 + 0.9 * shared_only_ms)

    def test_boundary_inputs_and_bad_json_or_paths_are_clean_errors(self):
        import contextlib
        import io
        import subprocess
        import sys

        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}

        def run(*args):
            return subprocess.run([sys.executable, "-B", "-m", "servedfloor", *args],
                                  capture_output=True, text=True, encoding="utf-8", cwd=ROOT, env=env)

        for argv, needle in [
            (["decode", "--model", "ergo", "--device", "mi308x", "--ar-us", "-5"], "--ar-us"),
            (["decode", "--model", "ergo", "--device", "mi308x", "--ar-us", "inf"], "--ar-us"),
            (["decode", "--model", "ergo", "--device", "mi308x", "--rows", "6", "--yield", "0"], "--yield"),
            (["decode", "--model", "ergo", "--device", "mi308x", "--rows", "6", "--yield", "7"], "--yield"),
            (["decode", "--model", "ergo", "--device", "mi308x", "--rows", "6", "--yield", "nan"], "--yield"),
            (["decode", "--model", "ergo", "--device", "mi308x", "--expert-touch", "0"], "--expert-touch"),
            (["prefill", "--model", "ergo", "--device", "mi308x", "--new", "1024", "--ar-us", "-1"], "--ar-us"),
            (["prefill", "--model", "ergo", "--device", "mi308x", "--new", "1024", "--decode-batch", "0", "--decode-ctx", "-1"], "--decode-ctx"),
            (["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "8192", "--output", "1024", "--rows", "0"], "--rows"),
            (["device", "--records", str(ROOT / "examples/records-synthetic/records.jsonl"),
              "--name", "x", "--board-hbm-gbps", "0"], "--board-hbm-gbps"),
        ]:
            with self.subTest(argv=argv):
                r = run(*argv)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("servedfloor:", r.stderr)
                self.assertIn(needle, r.stderr)
                self.assertNotIn("Traceback", r.stderr)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            bad = d / "bad.json"
            bad.write_text("{broken", encoding="utf-8")
            arr = d / "arr.json"
            arr.write_text("[]", encoding="utf-8")
            empty = d / "empty.json"
            empty.write_text("{}", encoding="utf-8")
            missing_out = d / "no_such_dir" / "out.json"
            for name, payload in [
                ("c1.json", '{"model": "glm53", "layout": {}}'),
                ("c2.json", '{"model": "glm53", "kind": "prefill", "layout": {}}'),
                ("c3.json", '{"kind": "throughput"}'),
                ("c4.json", '{"model": "glm53", "layout": {"tp": 8, "ep": 1, "batch": 1, "ctx": 100, "rows": 1}, "measured_classes": [{}]}'),
                ("c5.json", '{"model": "glm53", "layout": {"tp": true, "ep": 1, "batch": 1, "ctx": 100, "rows": 1}}'),
                ("c6.json", '{"model": "glm53", "layout": {"tp": "8", "ep": 1, "batch": 1, "ctx": 100, "rows": 1}}'),
                ("c7.json", '{"model": "glm53", "layout": {"tp": 8, "ep": 1, "batch": 1, "ctx": 100, "rows": 1}, "routing": "bad"}'),
                ("c8.json", '{"model": "glm53", "layout": {"tp": 8, "ep": 1, "batch": 1, "ctx": 100, "rows": 1}, "measured_step_ms": -5}'),
                ("raw_bad.json", '{"shards": {"a": []}}'),
            ]:
                (d / name).write_text(payload, encoding="utf-8")
            (d / "m.toml").write_text("inventory = 'empty.json'\nroles = {}\nparallel = {}\nhidden_size = 1\n", encoding="utf-8")
            st_dir = d / "st"
            st_dir.mkdir()
            (st_dir / "a.safetensors").write_bytes(b"x")
            log_ok = d / "iter.log"
            log_ok.write_text("Iteration(1): 0 context requests, 0 context tokens, 1 generation requests, 1 generation tokens, iteration elapsed time: 10.0 ms\n", encoding="utf-8")
            for argv in [
                ["decode", "--model", "ergo", "--device", str(bad)],
                ["decode", "--model", "ergo", "--device", str(arr)],
                ["decode", "--model", "ergo", "--device", str(empty)],
                ["decode", "--model", str(d / "m.toml"), "--device", "mi308x"],
                ["selfcheck", "--device", str(empty)],
                ["check", "--device", "mi308x", str(bad)],
                ["check", "--device", "mi308x", str(arr)],
                *([["check", "--device", "mi308x", str(d / f"c{i}.json")] for i in range(1, 9)]),
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1",
                 "--input", "8192", "--output", "1024", "--calibrate", str(bad)],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1",
                 "--input", "8192", "--output", "1024", "--calibrate", str(empty)],
                ["decode", "--model", "ergo", "--device", "mi308x", "--json", str(missing_out)],
                ["decode", "--model", "ergo", "--device", "mi308x", "--json", str(d)],
                ["selfcheck", "--device", "example-synthetic", "--json", str(missing_out)],
                ["window", "sample", "--url", "http://127.0.0.1:1/m", "--seconds", "0.1", "--out", str(missing_out)],
                ["steps", str(log_ok), "--chunk", "-1"],
                ["inventory", "--raw", str(d / "raw_bad.json"), "--out", str(d / "o.json")],
                ["inventory", "--weights-dir", str(st_dir), "--out", str(d / "o.json")],
            ]:
                with self.subTest(argv=argv):
                    with self.assertRaises(SystemExit) as cm:
                        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                            core.main(argv)
                    self.assertIn("servedfloor:", str(cm.exception))
            # Verify actual subprocess exit code and lack of Traceback on bad JSON and bad --json path.
            for argv in [
                ["check", "--device", "mi308x", str(bad)],
                ["decode", "--model", "ergo", "--device", "mi308x", "--json", str(missing_out)],
            ]:
                r = run(*argv)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("servedfloor:", r.stderr)
                self.assertNotIn("Traceback", r.stderr)
            # Bad PMC JSON -> ServedfloorError rather than raw JSONDecodeError.
            from servedfloor import diagnose
            with self.assertRaises(core.ServedfloorError):
                diagnose.load_pmc_summary(bad)
            # Prefill case omitting optional 'cached' works in validate_cases just as in check_case.
            pf_dir = d / "pf"
            pf_dir.mkdir()
            (pf_dir / "pf.json").write_text('{"model": "glm53", "kind": "prefill", "layout": {"tp": 8, "ep": 1, "new": 1024}}', encoding="utf-8")
            vr = sf.validate_cases([pf_dir / "pf.json"], sf.load_device("mi308x"))
            self.assertEqual(vr["cases"][0]["ctx"], 1024)
            # Incomplete throughput case fails cleanly in validate_cases.
            tp_dir = d / "tp"
            tp_dir.mkdir()
            (tp_dir / "t.json").write_text('{"kind": "throughput"}', encoding="utf-8")
            with self.assertRaises(core.ServedfloorError):
                sf.validate_cases([tp_dir / "t.json"], sf.load_device("mi308x"))
            # Explicit --cases DIR does not falsely mention "(nor ./examples/validation)".
            with self.assertRaises(SystemExit) as cm:
                core.main(["validate", "--cases", str(d / "nope")])
            self.assertNotIn("./examples/validation", str(cm.exception))

        # --ar-us 0 is valid (ignore collective time).
        r0 = sf.decode_step(sf.Model("ergo"), DEVICE, tp=8, ep=8, batch=1, ctx=1024, ar_us=0.0)
        self.assertEqual(r0["t_comm_ms"], 0.0)
        # check_case exposes roofline_plus_comm_ms and gap; CLI prints +AR and source line when non-measured.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            core.main(["check", "--device", "mi308x", str(ROOT / "examples/validation/glm53-hot8k-b1-census.json")])
        out = buf.getvalue()
        self.assertIn("(+AR 5.52 ms, gap 6.13)", out)
        # Sparse per-row MLA at B1 rows=6 flattens to (6, 1) which is measured; B8 rows=6 (48, 1) extrapolates.
        self.assertNotIn("attention source (all passes):", out)
        buf8 = io.StringIO()
        with contextlib.redirect_stdout(buf8):
            core.main(["check", "--device", "mi308x", str(ROOT / "examples/validation/glm53-hot8k-b8-stepfit.json")])
        self.assertIn("attention source (all passes):", buf8.getvalue())
        # Prefill check past 64 MiB notes extrapolated all-reduce source.
        pbuf = io.StringIO()
        with contextlib.redirect_stdout(pbuf):
            core.main(["check", "--device", "mi308x", str(ROOT / "examples/validation/glm53-cold8k-prefill.json")])
        self.assertIn("all-reduce source: measured engine all-reduce (extrapolated)", pbuf.getvalue())


if __name__ == "__main__":
    unittest.main()
