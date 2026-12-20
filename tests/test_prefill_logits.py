"""Index groups that declare `logits_bytes` / `logits_budget_mb` (sparse-attention indexer score matrix)."""

import copy
import math
import unittest

import servedfloor as sf
from servedfloor import core

DEVICE = sf.load_device("mi308x")


def _with_logits(model: sf.Model, budget_mb: float | None = 512, logits: bool = True) -> sf.Model:
    m = copy.copy(model)
    m.spec = copy.deepcopy(model.spec)
    for g in m.spec["kv_groups"]:
        if g.get("name", "").endswith("indexer-scan"):
            g.pop("logits_bytes", None)
            g.pop("logits_budget_mb", None)
            if logits:
                g["logits_bytes"] = 4
                if budget_mb is not None:
                    g["logits_budget_mb"] = budget_mb
    return m


def _without_logits(model: sf.Model) -> sf.Model:
    return _with_logits(model, logits=False)


def _indexer(model: sf.Model) -> dict:
    return next(g for g in model.spec["kv_groups"] if g["name"] == "indexer-scan")


def _rel(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-12)


class LogitsTraffic(unittest.TestCase):
    def test_subchunks_follow_the_vllm_budget(self):
        g = {"logits_bytes": 4, "logits_budget_mb": 512}
        # 512 MiB of fp32 scores over 131,072 keys: 1,024 queries per sub-chunk, so an 8,192-token chunk takes 8.
        # Sub-chunk j re-reads the keys visible to its last query, cached + 1,024 (j + 1).
        cached = 131_072 - 8192
        sc, rr, n_sub = core._logits_traffic(g, 8192, 100_000.0, 131_072, 132.0, cached)
        self.assertEqual(n_sub, 8)
        self.assertTrue(_rel(sc, 2 * 8192 * 100_000.0 * 4))
        self.assertTrue(_rel(rr, sum(cached + 1024 * (j + 1) for j in range(7)) * 132.0))
        # Compressed keys (ctx_div): the budget and the re-read count compressed keys.
        sc2, rr2, n2 = core._logits_traffic({**g, "ctx_div": 2}, 8192, 50_000.0, 65_536, 132.0, cached)
        self.assertEqual(n2, 4)
        self.assertTrue(_rel(rr2, sum(math.ceil((cached + 2048 * (j + 1)) / 2) for j in range(3)) * 132.0))
        self.assertEqual(core._logits_traffic(g, 8192, 4096.5, 8192, 132.0, 0)[1:], (0.0, 1))
        self.assertEqual(core._logits_traffic({}, 8192, 4096.5, 8192, 132.0, 0), (0.0, 0.0, 1))
        # Decode (no `cached`): no budget split.
        self.assertEqual(core._logits_traffic(g, 10**6, 10**6, 10**6, 132.0)[1:], (0.0, 1))

    def test_prefill_adds_the_score_matrix(self):
        base = _without_logits(sf.Model("glm53"))
        with_l = _with_logits(base, budget_mb=None)
        chunk, cached = 8192, 0
        b0 = core.prefill_kv(base, "target", chunk, cached, 8)[0]
        b1 = core.prefill_kv(with_l, "target", chunk, cached, 8)[0]
        layers = int(_indexer(base)["layers"])
        self.assertTrue(_rel(b1 - b0, layers * 2 * chunk * (cached + (chunk + 1) / 2) * 4))

    def test_kernel_estimate_books_topk_read_after_scoring(self):
        base, with_l = _without_logits(sf.Model("glm53")), _with_logits(sf.Model("glm53"), budget_mb=None)
        kw = dict(tp=8, ep=1, chunk=8192, cached=120_000)
        r0, r1 = core.prefill_step(base, DEVICE, **kw), core.prefill_step(with_l, DEVICE, **kw)
        e0 = core.kernel_estimate(base, DEVICE, r0, tp=8, ep=1, batch=0, rows=1, tables=False)
        e1 = core.kernel_estimate(with_l, DEVICE, r1, tp=8, ep=1, batch=0, rows=1, tables=False)
        g0 = next(x for x in r0["kv_groups"] if x["group"] == "indexer-scan")
        g1 = next(x for x in r1["kv_groups"] if x["group"] == "indexer-scan")
        spec = _indexer(base)
        n_l, bw = int(spec["layers"]), core._read_gbps_for_op(DEVICE, "stream") * 1e3  # streaming bytes per us
        peak = DEVICE["gemm_peak_tflops"][core.COMPUTE_FAMILY[spec["attn_format"]]]["tflops"] * 1e6

        def us(g, topk):
            fl = max(g["bytes"] / n_l - topk, 0) / bw
            return fl, g["flops"] / n_l / peak, topk / bw

        topk = g1["score_bytes"] / 2 / n_l
        m0, c0, _ = us(g0, 0.0)
        m1, c1, t1 = us(g1, topk)
        # The scoring kernel is compute-bound here, so the score write hides under it and the top-k read adds.
        self.assertGreater(c0, m0)
        self.assertGreater(c1, m1)
        want = t1 * n_l / 1e3
        got = e1["classes"]["attention"]["ms"] - e0["classes"]["attention"]["ms"]
        self.assertAlmostEqual(got, want, delta=2e-4 + 1e-6 * abs(want))

    def test_decode_table_hit_replaces_the_analytical_value(self):
        # A measured attention table already contains the top-k kernels: declaring scores must not change it.
        base, with_l = _without_logits(sf.Model("glm53")), _with_logits(sf.Model("glm53"))
        kw = dict(tp=8, ep=1, batch=4, ctx=8192, rows=6)
        e0 = core.kernel_estimate(base, DEVICE, core.decode_step(base, DEVICE, **kw), tp=8, ep=1, batch=4, rows=6)
        e1 = core.kernel_estimate(with_l, DEVICE, core.decode_step(with_l, DEVICE, **kw), tp=8, ep=1, batch=4, rows=6)
        self.assertNotIn("analytical", e1["attn_ms_by_source"])
        self.assertEqual(e0["attn_ms_by_source"], e1["attn_ms_by_source"])

    def test_decode_counts_one_score_per_verified_row(self):
        base, with_l = _without_logits(sf.Model("glm53")), _with_logits(sf.Model("glm53"))
        b0 = core.kv_bytes(base, "target", 8192, 8, 4, 6, None)[0]
        b1 = core.kv_bytes(with_l, "target", 8192, 8, 4, 6, None)[0]
        layers = int(_indexer(base)["layers"])
        self.assertTrue(_rel(b1 - b0, layers * 2 * 4 * 6 * 8192 * 4))


class BundledIndexGroups(unittest.TestCase):
    def test_bundled_index_groups_declare_vllm_scores(self):
        for name in ("glm53", "dsv41"):
            m = sf.Model(name)
            for sc in [None, *m.spec.get("scenarios", {})]:
                ms = sf.Model(name, sc) if sc else m
                idx = [g for g in ms.spec["kv_groups"] if "index" in g.get("name", "")]
                self.assertTrue(idx, (name, sc))
                for g in idx:
                    self.assertEqual((g.get("logits_bytes"), g.get("logits_budget_mb")), (4, 512), (name, sc, g["name"]))


if __name__ == "__main__":
    unittest.main()
