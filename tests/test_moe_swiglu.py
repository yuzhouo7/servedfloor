"""--moe-swiglu-limit: the clamp reaches aiter.fused_moe, only AITER families run, records and provenance say so."""

import hashlib
import inspect
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from servedfloor import collect as C
from servedfloor import kernelbench as K
from tests.test_collector_tables_cli import FakeBench, _shape


def _aiter_mods(fused_moe):
    qt = mock.MagicMock(per_1x128="Q")
    return {"aiter": mock.MagicMock(QuantType=qt), "aiter.fused_moe": mock.MagicMock(fused_moe=fused_moe)}


class AiterCall(unittest.TestCase):
    def test_limit_is_passed_to_fused_moe(self):
        seen = {}

        def fused_moe(x, w1, w2, w, ids, quant_type=None, w1_scale=None, w2_scale=None, swiglu_limit=None):
            seen.update(quant_type=quant_type, swiglu_limit=swiglu_limit)
        b = FakeBench()
        with mock.patch.dict(sys.modules, _aiter_mods(fused_moe)):
            fn = K._aiter_moe(b, _shape(), "fp8", None, None, mock.MagicMock(), None, 1, 2, "s1", "s2",
                              shuffled=True, swiglu_limit=10.0)
            fn()
        self.assertEqual(seen, {"quant_type": "Q", "swiglu_limit": 10.0})

    def test_an_aiter_without_the_parameter_is_an_error_not_a_silent_unclamped_run(self):
        def fused_moe(x, w1, w2, w, ids, quant_type=None, w1_scale=None, w2_scale=None):
            pass
        with mock.patch.dict(sys.modules, _aiter_mods(fused_moe)):
            with self.assertRaisesRegex(RuntimeError, "swiglu_limit"):
                K._aiter_moe(FakeBench(), _shape(), "fp8", None, None, mock.MagicMock(), None, 1, 2, "s1", "s2",
                             shuffled=True, swiglu_limit=10.0)


class Impls(unittest.TestCase):
    def test_only_aiter_families_run_with_a_limit(self):
        gpu = FakeBench()
        gpu.cuda = True
        self.assertEqual([f for f, _, _ in K.moe_impls(gpu, "per_1x128", 10.0)], ["moe_aiter_fp8", "moe_aiter_bf16"])
        self.assertEqual(K.moe_impls(FakeBench(), "per_1x128", 10.0), [])
        self.assertIn("moe_torch", [f for f, _, _ in K.moe_impls(gpu)])

    def test_records_carry_the_limit(self):
        build = lambda shape, *a: (lambda: None)  # noqa: E731
        mods = {"aiter": mock.MagicMock(), "aiter.ops": mock.MagicMock(),
                "aiter.ops.shuffle": mock.MagicMock(shuffle_weight=lambda w, layout=None: w)}
        with mock.patch.object(K, "routing", lambda b, t, e, k: (None, None, None, 3)), \
                mock.patch.object(K, "_moe_weights", lambda b, s, f: (1, 2, None, None)), \
                mock.patch.object(K, "_free_bytes", lambda b: 1e15), \
                mock.patch.dict(sys.modules, mods), \
                mock.patch.object(K, "moe_impls", lambda b, *_: [("moe_aiter_fp8", "fp8", build)]):
            recs = K.run_moe(FakeBench(), [_shape()], [1, 6], 60.0, swiglu_limit=10.0)
        moe = [r for r in recs if r["type"] == "moe"]
        self.assertEqual([r["swiglu_limit"] for r in moe], [10.0, 10.0])
        self.assertTrue(all("SwiGLU limit 10" in r["what"] for r in moe))
        self.assertIn("swiglu_limit", inspect.signature(K.run_moe).parameters)


class Provenance(unittest.TestCase):
    def test_swiglu_config_is_recorded_under_its_own_env_name(self):
        with tempfile.TemporaryDirectory() as d:
            csv = Path(d) / "tuned_swiglu_limit.csv"
            csv.write_bytes(b"token,us\n1,2\n")
            with mock.patch.dict(os.environ, {}, clear=True):
                prov = C.config_provenance(None, None, csv)
        self.assertEqual(prov, {"fmoe_swiglu_limit": {"file": "tuned_swiglu_limit.csv",
                                                      "env": "AITER_CONFIG_FMOE_SWIGLU_LIMIT",
                                                      "sha256": hashlib.sha256(b"token,us\n1,2\n").hexdigest()}})


if __name__ == "__main__":
    unittest.main()
