"""Collector tests. Planning runs everywhere; the end-to-end smoke runs only where PyTorch is importable."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import servedfloor as sf
from servedfloor import collect as C

HAS_TORCH = importlib.util.find_spec("torch") is not None


class Planning(unittest.TestCase):
    def test_m_grid(self):
        self.assertEqual(C.m_grid(True), C.QUICK_M)
        self.assertIn(6, C.m_grid(False, [6]))
        self.assertEqual(C.m_grid(False), sorted(set(C.DEFAULT_M)))

    def test_model_shapes_match_kernel_estimate_ops(self):
        shapes = C.model_shapes("ergo", 8)
        fams = {s["family"] for s in shapes}
        self.assertEqual(fams, {"bf16"})
        nk = {(s["n"], s["k"]) for s in shapes}
        self.assertIn((1280, 8192), nk)  # wqkv split 8 ways on N
        self.assertIn((8192, 1024), nk)  # wo split on K (row-parallel)

    def test_plan_dedup_and_peak(self):
        jobs = C.plan(["bf16"], True, [("ergo", 8)])
        keys = [(j["family"], j["m"], j["n"], j["k"]) for j in jobs]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertIn(("bf16", 16384, 8192, 8192), keys)
        self.assertTrue(any(j["label"].startswith("Amazon-FMR/Ergo") for j in jobs))
        self.assertEqual({j["m"] for j in jobs if j["label"] != "peak"}, set(C.QUICK_M))

    def test_plan_wvsplitk_takes_bf16_shapes_at_skinny_m(self):
        jobs = C.plan(["bf16", "wvsplitk_bf16"], True, [("qwen3-4b", 1)])
        wv = [j for j in jobs if j["family"] == "wvsplitk_bf16"]
        bf = {(j["n"], j["k"]) for j in jobs if j["family"] == "bf16" and j["label"] != "peak"}
        self.assertEqual({j["m"] for j in wv}, {1, 2, 3, 4})
        self.assertEqual({(j["n"], j["k"]) for j in wv}, bf)
        self.assertFalse(any(j["label"] == "peak" for j in wv))
        only = C.plan(["wvsplitk_bf16"], True, [("qwen3-4b", 1)])
        self.assertTrue(any(j["label"] != "generic" for j in only))
        ext = C.plan(["wvsplitk_bf16"], True, [("qwen3-4b", 1)], extra_m=[5, 8])
        self.assertEqual({j["m"] for j in ext}, {1, 2, 3, 4, 5, 8})
        self.assertIs(C._is_wvsplitk_fallback(["void wvSplitK_hf_sml_<...>()"]), False)
        self.assertIs(C._is_wvsplitk_fallback(["void LLGemm1_kernel<bf16>(...)"]), False)
        self.assertIs(C._is_wvsplitk_fallback(["Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_User"]), True)
        self.assertIsNone(C._is_wvsplitk_fallback("profiler failed: ..."))

    def test_collective_sizes(self):
        s = C.collective_sizes([6144], True)
        self.assertIn(6 * 6144 * 2, s)
        self.assertIn(1 << 12, s)
        self.assertEqual(s, sorted(set(s)))
        p = C.collective_sizes([5120], False, [2048, 8192])
        self.assertTrue({2048 * 5120 * 2, 8192 * 5120 * 2} <= set(p) - set(C.collective_sizes([5120], False)))

    def test_stats_and_preference(self):
        st = C.stats([float(x) for x in range(1, 102)])
        self.assertEqual((st["us"], st["p10"], st["p90"], st["n"]), (51.0, 11.0, 91.0, 101))
        recs = [{"type": "collective", "op": "allreduce", "ranks": 8, "bytes": 1024, "impl": i, "us": u, "backend": bk}
                for i, u, bk in (("rccl", 50.0, None), ("rccl-graph", 20.0, None), ("vllm-graph", 12.0, "aiter_custom"))]
        recs.append({"type": "unsupported", "op": "allreduce", "ranks": 8, "bytes": 2048, "impl": "rccl-graph"})
        # a vLLM measurement that fell back to its NCCL/RCCL path is not an engine custom all-reduce
        recs += [{"type": "collective", "op": "allreduce", "ranks": 4, "bytes": 1024, "impl": i, "us": u, "backend": bk}
                 for i, u, bk in (("rccl", 50.0, None), ("vllm-graph", 45.0, "pynccl"))]
        best = C.preferred_collectives(recs)
        self.assertEqual([(b["ranks"], b["bytes"], b["impl"]) for b in best], [(4, 1024, "rccl"), (8, 1024, "vllm-graph")])

    def test_engine_impl_names_with_backend(self):
        recs = [{"type": "collective", "op": "allreduce", "ranks": 8, "bytes": 1024, "impl": i, "us": u, "backend": bk}
                for i, u, bk in (("rccl-graph", 20.0, None), ("vllm-aiter-custom-graph", 12.0, "aiter_custom"),
                                 ("vllm-aiter-custom-eager", 5.0, "aiter_custom"))]
        best = C.preferred_collectives(recs)
        self.assertEqual([(b["impl"], b["backend"]) for b in best], [("vllm-aiter-custom-graph", "aiter_custom")])


class KernelPlanning(unittest.TestCase):
    def test_model_moe_and_attention_shapes(self):
        moe = C.moe_shapes("glm53", 8)
        # GLM-5.3 fuses 1 shared expert inside MoE (moe_includes=["shared"]): E=256+1=257, top_k=8+1=9
        self.assertEqual({(s["experts"], s["top_k"], s["n"], s["k"]) for s in moe}, {(257, 9, 2048, 6144), (257, 9, 256, 6144)})
        self.assertTrue(all(s.get("shared_fused") == 1 for s in moe))
        # EP4 shards experts across ranks (whole expert width n=2304, local experts E // ep = 96 target, 32 draft)
        dsv_ep4 = C.moe_shapes("dsv41", 4, ep=4)
        self.assertEqual({(s["experts"], s["top_k"], s["n"], s["k"]) for s in dsv_ep4},
                         {(96, 6, 2304, 5120), (32, 3, 2304, 5120)})
        self.assertTrue(all(not s.get("shared_fused") for s in dsv_ep4))
        bmm = C.bmm_shapes("glm53", 8)
        self.assertEqual({(s["b"], s["n"], s["k"], s["fmt"]) for s in bmm},
                         {(8, 512, 192, "bf16"), (8, 256, 512, "bf16")})
        att = {s["kind"]: s for s in C.attn_shapes("glm53", 8)}
        self.assertEqual((att["mla"]["q_heads"], att["mla"]["head_dim"], att["mla"]["v_dim"]), (8, 576, 512))
        self.assertEqual(att["mla"]["flops_per_head_token"], 2176.0)  # same as the spec's absorbed-MLA figure
        self.assertEqual((att["indexer"]["q_heads"], att["indexer"]["head_dim"]), (32, 128))
        gqa = C.attn_shapes("ergo", 8)[0]
        self.assertEqual((gqa["kind"], gqa["q_heads"], gqa["kv_heads"], gqa["head_dim"]), ("gqa", 8, 1, 128))

    def test_shape_flags(self):
        self.assertEqual(C.parse_moe_shape("8,2,64,128")["fmt"], "bf16")
        self.assertEqual(C.parse_attn_shape("8,1,576,mla")["v_dim"], 512)
        with self.assertRaises(SystemExit):
            C.parse_moe_shape("8,2")

    def test_moe_shapes_rejects_nonpositive_tp_or_ep(self):
        for bad_tp, bad_ep in ((0, 1), (-1, 1), (4, 0), (4, -2)):
            with self.assertRaises(sf.ServedfloorError):
                C.moe_shapes("dsv41", tp=bad_tp, ep=bad_ep)
        for bad_tp in (0, -1):
            with self.assertRaises(sf.ServedfloorError):
                C.model_shapes("dsv41", tp=bad_tp)
            with self.assertRaises(sf.ServedfloorError):
                C.attn_shapes("dsv41", tp=bad_tp)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class CPUKernelBench(unittest.TestCase):
    def test_portable_moe_and_attention_references(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "k"
            rc = C.main(["--out", str(out), "--name", "k", "--device", "cpu", "--quick", "--skip", "gemm", "collectives",
                         "hbm", "--moe-shape", "8,2,32,64", "--attn-shape", "4,2,16", "--attn-shape", "4,1,48,mla,32",
                         "--attn-shape", "4,1,16,indexer", "--moe-tokens", "1", "6", "--attn-batch", "1", "2",
                         "--attn-ctx", "64", "256", "--attn-rows", "1", "6"])
            self.assertEqual(rc, 0)
            rows = [json.loads(x) for x in (out / "records.jsonl").read_text(encoding="utf-8").splitlines()]
            moe = [r for r in rows if r["type"] == "moe"]
            self.assertEqual({(r["family"], r["tokens"]) for r in moe}, {("moe_torch", 1), ("moe_torch", 6)})
            self.assertTrue(all(r["us"] > 0 and 1 <= r["distinct"] <= 8 and r["top_k"] == 2 for r in moe))
            att = [r for r in rows if r["type"] == "attn"]
            self.assertEqual({r["family"] for r in att}, {"attn_sdpa", "attn_indexer_torch"})
            self.assertEqual(len(att), 3 * 2 * 2 * 2)  # three shapes x batch x ctx x rows
            # records feed a device profile that prices them
            gem = [{"type": "hbm", "op": "read", "gib": 1, "gbps": 100.0},
                   {"type": "gemm", "family": "bf16", "m": 1, "n": 8, "k": 8, "us": 5.0, "tflops": 1.0}]
            (out / "p.jsonl").write_text("".join(json.dumps(r) + "\n" for r in gem + moe + att), encoding="utf-8")
            prof = sf.build_device(out / "p.jsonl", None, None, "k", base=out)
            self.assertEqual(len(prof["moe_table"]["moe_torch"]), 2)
            self.assertIsNotNone(sf.core.moe_us(prof, "moe_torch", 4, 3.0, 32, 64))
            self.assertIsNotNone(sf.core.attn_us(prof, "attn_sdpa", 2, 1, 128, 4, 2, 16, 128.0, 64.0))

    def test_unavailable_section_is_recorded_not_fatal(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "k"
            C.main(["--out", str(out), "--name", "k", "--device", "cpu", "--skip", "gemm", "collectives", "hbm", "--moe",
                    "--attention"])
            rows = [json.loads(x) for x in (out / "records.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual({r["section"] for r in rows if r["type"] == "bench_skipped"}, {"moe", "attention"})


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class CPUSmoke(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "smoke"
            rc = C.main(["--out", str(out), "--name", "smoke", "--device", "cpu", "--quick", "--hbm-gib", "0.0625",
                         "--hidden", "512", "--tp-sizes", "2", "--shape", "256,256", "--families", "bf16"])
            self.assertEqual(rc, 0)
            prof = sf.load_device(out / "smoke.json")
            self.assertGreater(prof["hbm_read_gbps"], 0)
            self.assertIn("bf16", prof["gemm_table"])
            self.assertIsNotNone(prof["kernel_min_us"])
            coll = [json.loads(x) for x in (out / "collectives-all.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertTrue(any(c["type"] == "collective" and c["impl"] == "gloo" for c in coll))
            self.assertTrue(any(c["type"] == "unsupported" and c["impl"] == "gloo-graph" for c in coll))
            # all eager measurements come before any graph attempt
            impls = [c["impl"] for c in coll if c.get("impl", "").startswith("gloo")]
            self.assertEqual(impls, sorted(impls, key=lambda i: i.endswith("graph")))
            floors = [json.loads(x) for x in (out / "extra.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(floors[0]["type"], "kernel_min")
            self.assertEqual(sum(1 for f in floors if f["type"] == "kernel_min"), 1)
            res = sf.decode_step(sf.Model("ergo"), prof, tp=2, ep=2, batch=1, ctx=1024)
            self.assertGreater(res["roofline_ms"], 0)
