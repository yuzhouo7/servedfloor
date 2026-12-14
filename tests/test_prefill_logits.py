"""Index groups that declare `logits_bytes` / `logits_budget_mb` (sparse-attention indexer score matrix)."""

import copy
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


class LogitsTraffic(unittest.TestCase):
    def test_subchunks_follow_the_vllm_budget(self):
        g = {"logits_bytes": 4, "logits_budget_mb": 512}
        # 512 MiB of fp32 scores over 131,072 keys: 1,024 queries per sub-chunk, so an 8,192-token chunk takes 8.
        extra, n_sub = core._logits_traffic(g, 8192, 100_000.0, 131_072, 132.0)
        self.assertEqual(n_sub, 8)
        self.assertAlmostEqual(extra, 2 * 8192 * 100_000.0 * 4 + 7 * 131_072 * 132.0)
        self.assertEqual(core._logits_traffic(g, 8192, 4096.5, 8192, 132.0)[1], 1)
        self.assertEqual(core._logits_traffic({}, 8192, 4096.5, 8192, 132.0), (0.0, 1))

    def test_prefill_adds_the_score_matrix(self):
        base = _without_logits(sf.Model("glm53"))
        with_l = _with_logits(base, budget_mb=None)
        chunk, cached = 8192, 0
        b0 = core.prefill_kv(base, "target", chunk, cached, 8)[0]
        b1 = core.prefill_kv(with_l, "target", chunk, cached, 8)[0]
        idx = next(g for g in base.spec["kv_groups"] if g["name"] == "indexer-scan")
        self.assertAlmostEqual(b1 - b0, idx["layers"] * 2 * chunk * (cached + (chunk + 1) / 2) * 4)

    def test_kernel_estimate_books_topk_read_after_scoring(self):
        base, with_l = _without_logits(sf.Model("glm53")), _with_logits(sf.Model("glm53"))
        kw = dict(tp=8, ep=1, chunk=8192, cached=120_000)
        e0 = core.kernel_estimate(base, DEVICE, core.prefill_step(base, DEVICE, **kw), tp=8, ep=1, batch=0, rows=1,
                                  tables=False)
        e1 = core.kernel_estimate(with_l, DEVICE, core.prefill_step(with_l, DEVICE, **kw), tp=8, ep=1, batch=0, rows=1,
                                  tables=False)
        self.assertGreater(e1["classes"]["attention"]["ms"], e0["classes"]["attention"]["ms"])

    def test_decode_counts_one_score_per_verified_row(self):
        base, with_l = _without_logits(sf.Model("glm53")), _with_logits(sf.Model("glm53"), budget_mb=None)
        b0 = core.kv_bytes(base, "target", 8192, 8, 4, 6, None)[0]
        b1 = core.kv_bytes(with_l, "target", 8192, 8, 4, 6, None)[0]
        self.assertAlmostEqual(b1 - b0, 21 * 2 * 4 * 6 * 8192 * 4)


if __name__ == "__main__":
    unittest.main()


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
