"""Long-context prefill switches: query split across ranks, SWA bounded replay, measured prefill indexer tables."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import servedfloor as sf
from servedfloor import core

ROOT = Path(__file__).resolve().parents[1]
DEV = sf.load_device("mi308x")


def _run(model, **kw):
    kw = {"tp": 4, "ep": 4, "chunk": 8192} | kw
    return sf.prefill_run(model, DEV, **kw)


class QuerySplit(unittest.TestCase):
    def test_glm_971k_bound_falls_below_the_measured_run_only_with_the_split(self):
        glm = sf.Model("glm53")
        base = _run(glm, tp=8, ep=1, new=971000)
        split = _run(glm, tp=8, ep=1, new=971000, q_split=True)
        self.assertGreater(base["roofline_ms"] / 1e3, 233.5)  # without the split the bound sits above the measured 233.5 s
        self.assertLess(split["roofline_ms"] / 1e3, 233.5)
        self.assertNotIn("q_split", base)
        self.assertEqual(_run(glm, tp=8, ep=1, new=971000, q_split=False)["roofline_ms"], base["roofline_ms"])

    def test_split_divides_index_queries_and_flops_by_tp_and_leaves_head_split_groups_alone(self):
        glm = sf.Model("glm53")
        _, a, _, _ = core.prefill_kv(glm, "target", 8192, 500000, 8, DEV)
        _, b, _, _ = core.prefill_kv(glm, "target", 8192, 500000, 8, DEV, q_split=True)
        a, b = {d["group"]: d for d in a}, {d["group"]: d for d in b}
        self.assertEqual(b["indexer-scan"]["queries"], 1024)
        self.assertAlmostEqual(b["indexer-scan"]["flops"], a["indexer-scan"]["flops"] / 8)
        self.assertTrue(b["indexer-scan"]["q_split"])
        self.assertEqual(a["sparse-latent"], b["sparse-latent"])  # heads already split: nothing to split

    def test_spec_field_turns_it_on_and_the_switch_overrides_it(self):
        g = {"q_heads_split": False, "prefill_q_split": True}
        self.assertTrue(core._q_split(g, None))
        self.assertFalse(core._q_split(g, False))
        self.assertFalse(core._q_split({"q_heads_split": True}, True))


class Replay(unittest.TestCase):
    def setUp(self):
        self.dsv = sf.Model("dsv41")

    def test_trims_every_full_chunk_and_cuts_the_bound(self):
        base = _run(self.dsv, new=65536)
        rp = _run(self.dsv, new=65536, replay=True)
        self.assertEqual(rp["replay_trimmed_chunks"], 8)
        self.assertLess(rp["roofline_ms"], 0.6 * base["roofline_ms"])
        self.assertLess(rp["kernel_est_ms"], base["kernel_est_ms"])
        self.assertEqual(rp["steps"][0]["classes"]["draft"], base["steps"][0]["classes"]["draft"])

    def test_small_steps_replay_in_full_unless_eager(self):
        r = _run(self.dsv, new=8192, chunk=512, replay=True)
        self.assertEqual(r["replay_trimmed_chunks"], 0)  # 512 < min_tokens 768, inside the captured graphs
        rp = self.dsv.spec["prefill_replay"]
        self.assertFalse(core._replay_active(rp, 512, 512))
        self.assertTrue(core._replay_active(rp | {"min_tokens": 2048, "graph_max_tokens": 512}, 700, 700))
        self.assertFalse(core._replay_active(rp, 128, 4000))  # nothing left to trim

    def test_blending_a_step_with_itself_changes_nothing(self):
        res = sf.prefill_step(self.dsv, DEV, tp=4, ep=4, chunk=8192, cached=100000)
        st = sf.kernel_estimate(self.dsv, DEV, res, tp=4, ep=4, batch=0, rows=1, tables=False, moe_measured_only=True)
        out = core._replay_blend(self.dsv, DEV, self.dsv.spec["prefill_replay"], (res, st), (res, st), tp=4, ep=4,
                                 logits_rows=1)
        self.assertAlmostEqual(out["roofline_ms"], res["roofline_ms"], places=6)
        self.assertAlmostEqual(out["kernel_est_ms"], st["kernel_est_ms"], places=3)
        self.assertAlmostEqual(out["t_mem_ms"], res["t_mem_ms"], places=6)

    def test_a_spec_without_the_table_is_refused(self):
        with self.assertRaises(sf.ServedfloorError):
            _run(sf.Model("glm53"), tp=8, ep=1, new=16384, replay=True)


class IndexerTables(unittest.TestCase):
    def test_bundled_points_and_the_edges(self):
        hit = core.prefill_indexer_us(DEV, "flydsl_fp8_mqa_logits", 1024, 131072, 32, 128, True)
        self.assertAlmostEqual(hit, 6067.49, places=2)
        mid = core.prefill_indexer_us(DEV, "flydsl_fp8_mqa_logits", 768, 131072, 32, 128, True)
        self.assertTrue(3081.65 < mid < 6067.49)
        self.assertIsNone(core.prefill_indexer_us(DEV, "flydsl_fp8_mqa_logits", 64, 131072, 32, 128, True))
        self.assertIsNone(core.prefill_indexer_us(DEV, "flydsl_fp8_mqa_logits", 1024, 4096, 32, 128, True))
        self.assertIsNone(core.prefill_indexer_us(DEV, "flydsl_fp8_mqa_logits", 1024, 131072, 64, 128, True))
        self.assertAlmostEqual(core.prefill_topk_us(DEV, "top_k_per_row_prefill", 1024, 32768, 32256.5, 2048), 323.52)
        self.assertAlmostEqual(core.prefill_topk_us(DEV, "top_k_per_row_prefill", 1024, 32768, 32256.5, 512), 199.17)
        self.assertIsNone(core.prefill_topk_us(DEV, "top_k_per_row_prefill", 1024, 32768, 32256.5, 1024))

    def test_more_rows_than_measured_scale_only_where_the_budget_splits_both_into_calls(self):
        t2048 = core.prefill_indexer_us(DEV, "flydsl_fp8_mqa_logits", 2048, 491520, 32, 128, True, 512, 4)
        t8192 = core.prefill_indexer_us(DEV, "flydsl_fp8_mqa_logits", 8192, 491520, 32, 128, True, 512, 4)
        self.assertAlmostEqual(t8192, 4 * t2048, places=6)
        # 8192 rows are measured up to 131K keys; past that, the 2048-row points scale (4096 stop at 131K too)
        self.assertAlmostEqual(core.prefill_indexer_us(DEV, "flydsl_fp8_mqa_logits", 8192, 8192, 32, 128, True, 512, 4),
                               1566.26)
        # 16384 x 8192 fp32 scores fit the 512 MiB budget in one call: not a loop of measured calls, so no table
        self.assertIsNone(core.prefill_indexer_us(DEV, "flydsl_fp8_mqa_logits", 16384, 8192, 32, 128, True, 512, 4))
        self.assertIsNone(core.prefill_indexer_us(DEV, "flydsl_fp8_mqa_logits", 8192, 491520, 32, 128, True))

    def test_records_build_both_tables_and_repeats_take_their_median(self):
        rows = [{"type": "prefill_indexer", "family": "f", "q_rows": 128, "ctx": 8192, "q_heads": 32, "head_dim": 128,
                 "clean_logits": False, "us": u} for u in (10.0, 30.0, 20.0)]
        rows += [{"type": "prefill_topk", "family": "t", "q_rows": 128, "ctx": 8192, "k": 512, "us": 5.0}]
        out: dict = {}
        core._add_kernel_tables(out, rows)
        self.assertEqual(out["prefill_indexer_table"], {"f": [[128, 8192, 32, 128, False, 20.0]]})
        self.assertEqual(out["prefill_topk_table"], {"t": [[128, 8192, 512, 5.0]]})

    def test_off_by_default_and_dsv_983k_scores_match_the_measured_logits(self):
        dsv = sf.Model("dsv41", "fp8_attention_mono")
        self.assertNotIn("indexer_ms_by_source", _run(dsv, new=16384))
        on = _run(dsv, new=980655, replay=True, indexer_tables=True)
        src = on["indexer_ms_by_source"]
        self.assertGreater(src["measured"], 100 * sum(v for k, v in src.items() if k != "measured"))
        # past the most keys measured (983,040) the tables stop, and the run says how much fell outside them
        past = _run(sf.Model("glm53"), tp=8, ep=1, new=8192, cached=983040, indexer_tables=True)
        self.assertGreater(past["indexer_ms_by_source"]["off-table"], 0)
        # A profiled 983K run spent about 561 ms more in the scoring kernel on an 8192 step at 946K than at 0;
        # the tables give the 3 half-context layers at every row and the 5 replayed layers at 128 rows.
        res = sf.prefill_step(dsv, DEV, tp=4, ep=4, chunk=8192, cached=946176)
        st = sf.kernel_estimate(dsv, DEV, res, tp=4, ep=4, batch=0, rows=1, tables=False, moe_measured_only=True,
                                indexer_tables=True)
        half = sum(d["us_each"] * d["layers"] for d in st["attn_ops"]
                   if d["group"] == "index-half" and d.get("part") == "scores")
        self.assertTrue(450e3 < half < 600e3, half)


class PrefixGathers(unittest.TestCase):
    def test_table_lookup_scales_only_past_the_top(self):
        rows = [{"type": "prefill_gather", "family": "g", "tokens": n, "block_size": 64, "us": u}
                for n, u in ((1024, 30.0), (4096, 30.0), (4096, 50.0), (65536, 400.0))]
        out: dict = {}
        core._add_kernel_tables(out, rows)
        self.assertEqual(out["prefill_gather_table"], {"g": [[1024, 64, 30.0], [4096, 64, 40.0], [65536, 64, 400.0]]})
        self.assertEqual(core.prefill_gather_us(out, "g", 4096), (40.0, "measured"))
        self.assertEqual(core.prefill_gather_us(out, "g", 131072), (800.0, "scaled"))
        self.assertIsNone(core.prefill_gather_us(out, "g", 512))
        self.assertIsNone(core.prefill_gather_us(out, "g", 4096, block_size=128))

    def test_dsv_946k_step_against_the_profiled_increments(self):
        # A profiled 983K run: an 8K step at 946K spent 88 ms more in the compressed-K gather and 29 ms more in the
        # indexer-K gather than one at 0 (one call per layer; 38 and 8 layers). Off without --indexer-tables.
        dsv = sf.Model("dsv41")

        def gathers(cached, on=True):
            res = sf.prefill_step(dsv, DEV, tp=4, ep=4, chunk=8192, cached=cached)
            st = sf.kernel_estimate(dsv, DEV, res, tp=4, ep=4, batch=0, rows=1, tables=False,
                                    moe_measured_only=True, indexer_tables=on)
            out = {}
            for d in st["attn_ops"]:
                if d.get("part") == "gather":
                    out[d["family"]] = out.get(d["family"], 0.0) + d["us_each"] * d["layers"] / 1e3
            return out

        self.assertEqual(gathers(946176, on=False), {})
        a, b = gathers(0), gathers(946176)
        self.assertAlmostEqual(b["dequantize_and_gather_k_cache"] - a["dequantize_and_gather_k_cache"], 88, delta=9)
        # 3 half-prefix and 5 whole-prefix calls; each call in the trace is 13-15% slower than the table's (4.42 / 3.86 ms)
        self.assertAlmostEqual(b["cp_gather_indexer_k_quant_cache"] - a["cp_gather_indexer_k_quant_cache"], 25, delta=1)
        self.assertNotIn("gather_ms_by_source", _run(dsv, new=16384))

    def test_draft_passes_after_the_first_carry_no_gather(self):
        glm = sf.Model("glm53")
        res = sf.prefill_step(glm, DEV, tp=8, ep=1, chunk=8192, cached=131072, decode_batch=8, decode_rows=6)
        st = sf.kernel_estimate(glm, DEV, res, tp=8, ep=1, batch=8, rows=6, tables=False, moe_measured_only=True,
                                indexer_tables=True)
        passes = {d["pass"] for d in st["attn_ops"] if d.get("part") == "gather" and d["section"] == "draft"}
        self.assertEqual(passes, {0})


class Guards(unittest.TestCase):
    def test_prefill_only_fields_do_not_reach_the_decode_collector(self):
        from servedfloor import collect
        self.assertEqual(collect.attn_shapes("dsv41", 4), [])

    def test_a_table_timed_through_another_budget_is_not_used(self):
        self.assertEqual(DEV["prefill_logits_budget_mb"], 512.0)
        g = {"queries": 1024, "read_keys": 131072, "span": 65000.0, "layers": 1, "bytes": 1.0, "prefill_bytes": 1.0,
             "flops": 0.0, "prefill_flops": 0.0}
        spec = {"prefill_family": "flydsl_fp8_mqa_logits", "q_heads": 32, "q_heads_split": False,
                "prefill_head_dim": 128, "logits_bytes": 4, "logits_budget_mb": 512}
        args = (DEV, spec, g, 8, 4.9e3, 1e6, 3.0, 2.3)
        self.assertIsNotNone(core._prefill_indexer_parts(*args))
        self.assertIsNone(core._prefill_indexer_parts(DEV, spec | {"logits_budget_mb": 256}, *args[2:]))
        rows = [{"type": "prefill_indexer", "family": "f", "q_rows": 128, "ctx": 8192, "q_heads": 32,
                 "head_dim": 128, "us": 1.0, "max_logits_mb": mb} for mb in (512, 256)]
        with self.assertRaises(sf.ServedfloorError):
            core._add_kernel_tables({}, rows)

    def test_replay_table_without_its_keys_is_refused(self):
        m = sf.Model("dsv41")
        m.spec = dict(m.spec, prefill_replay={"rows": 128})
        with self.assertRaises(sf.ServedfloorError):
            core._replay_cfg(m)


class Cli(unittest.TestCase):
    def test_prefill_switches_print_and_write_json(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "p.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = core.main(["prefill", "--model", "dsv41", "--device", "mi308x", "--tp", "4", "--ep", "4",
                                "--new", "65536", "--replay", "--indexer-tables", "--prefill-q-split",
                                "--json", str(out)])
            self.assertEqual(rc, 0)
            text = buf.getvalue()
            self.assertIn("replay from layer 20", text)
            self.assertIn("queries split across ranks", text)
            self.assertIn("8/8 chunks trimmed", text)
            run = json.loads(out.read_text(encoding="utf-8"))["runs"][0]
            self.assertEqual(run["replay_trimmed_chunks"], 8)
            self.assertTrue(run["q_split"])


if __name__ == "__main__":
    unittest.main()
