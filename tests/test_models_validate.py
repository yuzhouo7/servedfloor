"""Bundled GLM-5.3 and DeepSeek-V4.1-Flash specs and the `validate` command."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import servedfloor as sf
from servedfloor import core

ROOT = Path(__file__).resolve().parents[1]
DEVICE = sf.load_device("mi308x")
CASES = ROOT / "examples" / "validation"

# Hugging Face reports the parameter count of the safetensors files (zai-org/GLM-5.3, deepseek-ai/DeepSeek-V4.1-Flash).
HF_PARAMS = {"glm53": 753_329_940_480, "dsv41": 763_205_315_794}
INDEX_TOTAL = {"glm53": 755_617_140_416, "dsv41": 510_286_023_000}


def run_cli(*args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = core.main(list(args))
    return rc, out.getvalue()


class BundledModels(unittest.TestCase):
    def test_params_match_the_model_cards(self):
        for name, total in HF_PARAMS.items():
            p = sf.Model(name).params()
            self.assertAlmostEqual(p["total"] / total, 1.0, delta=1e-4, msg=name)
        glm = sf.Model("glm53").params()
        self.assertAlmostEqual(glm["active_excl_lookup"] / 1e9, 41.0, delta=0.5)  # card: ~41B active
        dsv = sf.Model("dsv41").params()
        self.assertGreater(dsv["active_excl_lookup"] / 1e9, 16.0)  # card: 16B per decode token
        self.assertLess(dsv["active_excl_lookup"] / 1e9, 18.0)
        self.assertGreater(dsv["lookup_or_unread"] / 1e9, 190)  # 196B Engram table + vision, not read per token

    def test_inventory_total_equals_index_total(self):
        for name, total in INDEX_TOTAL.items():
            inv = sf.Model(name).inventory
            self.assertEqual(inv["weight_bytes"], total, name)
            self.assertEqual(inv["index_total_size"], total, name)
            self.assertEqual(sum(g["bytes"] for g in inv["groups"]), total, name)
            self.assertEqual(sum(g["n"] for g in inv["groups"]), inv["tensor_count"], name)
            self.assertRegex(inv["source"]["index_sha256"], "^[0-9a-f]{64}$")
            self.assertRegex(inv["source"]["config_sha256"], "^[0-9a-f]{64}$")

    def test_dsv41_scenarios(self):
        self.assertEqual(sf.Model("dsv41").scenario, "fp8_attention")
        fp8, bf16 = sf.Model("dsv41", "fp8_attention"), sf.Model("dsv41", "bf16_attention")
        self.assertLess(fp8.role_bytes("attn_split", "target"), bf16.role_bytes("attn_split", "target"))
        with self.assertRaises(sf.ServedfloorError):
            sf.Model("dsv41", "u1_mono")

    def test_decode_and_prefill_smoke(self):
        for name, tp, ep, rows in (("glm53", 8, 1, 6), ("dsv41", 4, 4, 6)):
            m = sf.Model(name)
            r = sf.decode_step(m, DEVICE, tp=tp, ep=ep, batch=4, ctx=8192, rows=rows)
            st = sf.kernel_estimate(m, DEVICE, r, tp=tp, ep=ep, batch=4, rows=rows)
            self.assertGreater(r["roofline_ms"], 0)
            self.assertGreater(st["kernel_est_ms"], r["roofline_ms"], name)
            self.assertEqual(set(st["classes"]) - {"gemm", "moe", "attention", "comm", "other", "draft"}, set())
            run = sf.prefill_run(m, DEVICE, tp=tp, ep=ep, new=16384, chunk=8192, cached=0)
            self.assertEqual(run["chunks"], 2)
            self.assertGreater(run["kernel_est_ms"], run["roofline_ms"])
            self.assertGreater(run["ttft_kernel_est_s"], 0.5)

    def test_cli_examples(self):
        _, out = run_cli("decode", "--model", "glm53", "--device", "mi308x", "--tp", "8", "--rows", "6",
                         "--batch", "1", "--ctx", "8192")
        self.assertIn("GLM-5.3", out)
        _, out = run_cli("prefill", "--model", "dsv41", "--device", "mi308x", "--tp", "4", "--ep", "4",
                         "--new", "8192")
        self.assertIn("DeepSeek-V4.1-Flash scenario=fp8_attention", out)


class Qwen3(unittest.TestCase):
    def test_spec_matches_checkpoint_and_census(self):
        m = sf.Model("qwen3-4b")
        self.assertEqual(m.inventory["weight_bytes"], 8044936192)  # = index total_size
        self.assertAlmostEqual(m.params()["total"] / 1e9, 4.02, delta=0.01)  # model card: 4.0B including the tied head
        dev = sf.load_device("a30")
        res = sf.decode_step(m, dev, tp=1, ep=1, batch=1, rows=1, ctx=2444)
        est = sf.kernel_estimate(m, dev, res, tp=1, ep=1, batch=1, rows=1)
        self.assertEqual(est["classes"]["gemm"]["calls"], 145)  # 4 fused GEMMs x 36 layers + LM head, as profiled
        self.assertEqual(est["classes"]["attention"]["calls"], 72)
        self.assertEqual(round(est["classes"]["other"]["calls"]), 295)


class Validate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = sf.validate_cases(sorted(CASES.glob("*.json")), DEVICE)

    def test_runs_every_case(self):
        ran = {r["case"] for r in self.res["cases"]} | {t["case"] for t in self.res["throughput"]}
        self.assertEqual(ran, {p.stem for p in CASES.glob("*.json")})
        self.assertEqual(len(self.res["cases"]), 16)
        self.assertEqual(len(self.res["throughput"]), 9)
        self.assertEqual(self.res["devices"], ["a30", "mi308x"])

    def test_other_json_in_the_directory_is_skipped_by_name(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "case.json").write_text((CASES / "glm53-cold8k-prefill.json").read_text(encoding="utf-8"), encoding="utf-8")
            (d / "results.json").write_text("[1, 2]", encoding="utf-8")
            (d / "receipt.json").write_text('{"ok": true}', encoding="utf-8")
            res = sf.validate_cases(sorted(d.glob("*.json")), DEVICE)
            self.assertEqual([r["case"] for r in res["cases"]], ["case"])
            self.assertEqual([x["file"] for x in res["skipped"]], ["receipt.json", "results.json"])
            rc, out = run_cli("validate", "--cases", str(d))
            self.assertEqual(rc, 0)
            self.assertIn("skipped results.json: a JSON list, not a case object", out)
            (d / "broken.json").write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(sf.ServedfloorError, "broken.json: not readable JSON"):
                sf.validate_cases(sorted(d.glob("*.json")), DEVICE)
            for f in ("case.json", "broken.json"):
                (d / f).unlink()
            with self.assertRaisesRegex(sf.ServedfloorError, "no validation cases among 2"):
                sf.validate_cases(sorted(d.glob("*.json")), DEVICE)

    def test_case_names_its_own_device(self):
        by = {r["case"]: r["device"] for r in self.res["cases"]}
        self.assertEqual(by["glm53-hot8k-b1-stepfit"], "mi308x")  # no "device" key: the default
        self.assertEqual({v for k, v in by.items() if k.startswith("qwen3-4b-")}, {"a30"})

    def test_a30_rows(self):
        a30 = [r for r in self.res["cases"] if r["device"] == "a30"]
        self.assertEqual(len(a30), 6)
        for r in a30:
            self.assertGreater(r["kernel_est_ms"], r["roofline_ms"], r["case"])
            self.assertGreater(r["roofline_gap"], 1.0, r["case"])  # nothing beats the bound
            self.assertLess(r["roofline_gap"], 1.6, r["case"])
            self.assertGreater(r["measured_to_model"], 0.8, r["case"])  # the estimate may sit above the in-graph step
            self.assertLess(r["measured_to_model"], 1.4, r["case"])

    def test_ratios_within_loose_bounds(self):
        for r in (r for r in self.res["cases"] if r["device"] == "mi308x"):
            self.assertGreater(r["measured_to_model"], 1.0, r["case"])  # the estimate is below the measurement
            self.assertLess(r["measured_to_model"], 2.5, r["case"])
            self.assertGreater(r["roofline_gap"], 2.5, r["case"])
            self.assertLess(r["roofline_gap"], 9.0, r["case"])
            self.assertGreater(r["kernel_est_ms"], r["roofline_ms"], r["case"])

    def test_prefill_row_and_decode_rows(self):
        rows = [r for r in self.res["cases"] if r["device"] == "mi308x"]
        self.assertEqual({r["phase"] for r in rows}, {"decode", "prefill"})
        pre = [r for r in rows if r["phase"] == "prefill"]
        self.assertEqual(sorted(r["ctx"] for r in pre), [8192, 131072])
        big = next(r for r in pre if r["ctx"] == 131072)
        self.assertIsNone(big["batch"])
        self.assertAlmostEqual(big["measured_ms"] / 1e3, 36.6, delta=0.1)
        decode_models = {r["model"] for r in rows if r["phase"] == "decode"}
        self.assertEqual(len(decode_models), 3)  # GLM-5.3 and DeepSeek-V4.1-Flash in two scenarios

    def test_class_table_only_for_cases_with_measured_classes(self):
        cases = {x["case"] for x in self.res["classes"]}
        self.assertIn("glm53-hot8k-b1-census", cases)
        self.assertNotIn("glm53-hot8k-b4-stepfit", cases)
        self.assertNotIn("glm53-cold128k-prefill", cases)
        gemm = next(x for x in self.res["classes"] if x["case"] == "glm53-hot8k-b1-census" and x["class"] == "gemm")
        self.assertEqual(gemm["model_calls"] - 1, 513)  # 513 in-graph GEMM launches + 1 LM head outside the graph
        self.assertEqual(gemm["measured_calls"], 514)

    def test_cli_prints_table_and_writes_json(self):
        with tempfile.TemporaryDirectory() as d:
            out_json = Path(d) / "v.json"
            rc, out = run_cli("validate", "--device", "mi308x", "--json", str(out_json))
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8")), json.loads(json.dumps(self.res)))
        self.assertIn("glm53-cold128k-prefill", out)
        self.assertIn("prefill", out)
        self.assertIn("per class", out)

    def test_missing_directory_is_one_line_error(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit) as cm:
            run_cli("validate", "--cases", str(Path(d) / "nope"))
        self.assertIn("no validation-case directory", str(cm.exception))

    def test_validation_dir_falls_back_to_cwd_for_non_editable_install(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as fake_pkg:
            fake_file = Path(fake_pkg) / "servedfloor" / "core.py"
            fake_file.parent.mkdir()
            fake_file.write_text("", encoding="utf-8")
            with mock.patch.object(core, "__file__", str(fake_file)):
                with mock.patch.object(Path, "cwd", return_value=ROOT):
                    self.assertEqual(core._validation_dir(), CASES)
                with mock.patch.object(Path, "cwd", return_value=Path(fake_pkg)):
                    self.assertFalse(core._validation_dir().is_dir())

    def test_validation_svg_groups_cover_every_step_case(self):
        import importlib.util
        script = ROOT / "docs" / "img" / "make_validation_svg.py"
        if not script.is_file():
            self.skipTest("docs/img/make_validation_svg.py not present")
        spec = importlib.util.spec_from_file_location("make_validation_svg", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        listed = [k for _, rows in mod.GROUPS for k, _ in rows]
        self.assertEqual(len(listed), len(set(listed)), "duplicate case in make_validation_svg.GROUPS")
        self.assertEqual(set(listed), {r["case"] for r in self.res["cases"]})

    def test_reproduce_script_offline_and_readme_check_snippet(self):
        import contextlib
        import importlib.util
        import io
        import os
        import re
        import shutil
        import subprocess
        import sys
        rep = ROOT / "examples" / "reproduce.py"
        if rep.is_file():
            env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
            r = subprocess.run([sys.executable, "-B", "-O", str(rep), "--skip-validate"],
                               capture_output=True, text=True, encoding="utf-8", cwd=ROOT, env=env)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("M/P - 1: median -4.9%, min -14.8%", r.stdout)
            # A tampered score.json must report FAILED (not "verified") and record an error.
            spec = importlib.util.spec_from_file_location("reproduce_mod", rep)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            with tempfile.TemporaryDirectory() as td:
                fake_root = Path(td)
                src = ROOT / "examples" / "independent" / "glm53-mi308x-8k1k"
                dst = fake_root / "examples" / "independent" / "glm53-mi308x-8k1k"
                shutil.copytree(src, dst)
                sc_p = dst / "score.json"
                sc = json.loads(sc_p.read_text(encoding="utf-8"))
                sc["scores"]["nospec"]["cold8k-c6"]["interval_tok_s"][0] += 1.0
                sc_p.write_text(json.dumps(sc), encoding="utf-8")
                errs: list[str] = []
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    mod.check_independent(errs, root=fake_root)
                self.assertTrue(errs)
                self.assertIn("FAILED", buf.getvalue())
                self.assertNotIn("20 cells verified", buf.getvalue())
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        m = re.search(r"## Reading a check.*?```text\n(.*?)```", readme, flags=re.S)
        self.assertIsNotNone(m)
        _, out = run_cli("check", "--device", "mi308x", str(CASES / "glm53-hot8k-b1-census.json"))
        self.assertEqual(out.lstrip("\n"), m.group(1))


if __name__ == "__main__":
    unittest.main()
