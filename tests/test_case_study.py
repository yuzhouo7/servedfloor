"""The GLM-5.3 / MI308X stock-vs-tuned case study (docs/case-study-glm53-mi308x.md): its four check cases."""

import json
import unittest
from pathlib import Path

import servedfloor as sf
from servedfloor import core

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "examples" / "case-study"
DEVICE = sf.load_device("mi308x")
FOUR = ("moe", "gemm", "attention", "other")


def check(name):
    return core.check_case(json.loads((CASES / f"glm53-mi308x-{name}.json").read_text(encoding="utf-8")), DEVICE)


def by_class(res):
    return {c["class"]: c for c in res["classes"]}


class CaseStudy(unittest.TestCase):
    def test_four_cases_check(self):
        for name in ("stock-b1", "stock-c8", "tuned-b1", "tuned-c8"):
            res = check(name)
            cls = by_class(res)
            self.assertAlmostEqual(res["measured_kernel_ms"], sum(cls[k]["measured_ms"] for k in FOUR), places=6)
            self.assertEqual((cls["comm"]["measured_ms"], cls["draft"]["measured_ms"]), (0.0, 0.0))  # left out on purpose

    def test_saving_in_the_four_classes(self):
        for batch, saved in (("b1", 8.10), ("c8", 7.92)):
            stock, tuned = check(f"stock-{batch}"), check(f"tuned-{batch}")
            self.assertAlmostEqual(stock["measured_kernel_ms"] - tuned["measured_kernel_ms"], saved, delta=0.01)
            self.assertLess(tuned["measured_step_ms"], stock["measured_step_ms"])

    def test_ratio_shift_locates_the_replaced_classes(self):
        for batch in ("b1", "c8"):
            stock, tuned = by_class(check(f"stock-{batch}")), by_class(check(f"tuned-{batch}"))
            for k in ("moe", "gemm", "attention"):
                self.assertLess(tuned[k]["measured_to_model"], stock[k]["measured_to_model"], (batch, k))
            self.assertGreater(tuned["other"]["measured_to_model"], stock["other"]["measured_to_model"], batch)
            self.assertFalse(tuned["other"]["flag"])

if __name__ == "__main__":
    unittest.main()
