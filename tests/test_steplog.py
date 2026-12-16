"""`servedfloor steps`: iteration-log parsing, step kinds, position line, and the estimate beside it."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import servedfloor as sf
from servedfloor import core, steplog


def _line(i, ctx_reqs, ctx, gen_reqs, gen, ms, dummy=False):
    return (f"INFO 12-10 12:00:00 [core.py:1] Iteration({i}): {ctx_reqs} context requests, {ctx} context tokens, "
            f"{gen_reqs} generation requests, {gen} generation tokens, iteration elapsed time: {ms:.3f} ms"
            + (" (dummy)" if dummy else ""))


def _cold(n=12, chunk=8192, a=540.0, b=0.8):
    lines = [_line(i, 1, chunk, 0, 0, a + b * i * chunk / 1e3) for i in range(n)]
    lines.append(_line(n, 1, 100, 0, 0, 90.0))  # tail of the prompt
    lines.append(_line(n + 1, 0, 0, 1, 1, 12.0))  # first decode step
    return lines


class Parse(unittest.TestCase):
    def test_kinds_positions_and_the_line(self):
        st = steplog.parse(_cold() + [_line(99, 1, 4, 0, 0, 1.0, dummy=True), "Iteration(5): no time"])
        a = steplog.analyse(st)
        self.assertEqual(a["steps"], 14)
        self.assertEqual(a["context_tokens"], 12 * 8192 + 100)
        p = a["by_kind"]["prefill"]
        self.assertEqual((p["n"], p["full_chunk_steps"]), (13, 12))
        self.assertAlmostEqual(p["slope_ms_per_kpos"], 0.8, places=5)  # the log keeps 3 decimals
        self.assertAlmostEqual(p["intercept_ms"], 540.0, places=3)
        self.assertEqual(a["by_kind"]["decode"]["n"], 1)
        self.assertNotIn("mixed", a["by_kind"])

    def test_mixed_steps_carry_their_decode_rows_into_the_estimate(self):
        lines = [_line(i, 1, 1024, 24, 144, 200.0 + 0.25 * i * 1.024) for i in range(20)]
        st = steplog.parse(lines)
        a = steplog.analyse(st)
        self.assertEqual(a["by_kind"]["mixed"]["n"], 20)
        self.assertEqual(a["by_kind"]["mixed"]["gen_reqs_p50"], 24)
        steplog.estimate(st[:2], sf.Model("dsv41"), sf.load_device("mi308x"), tp=4, ep=4)
        one = sf.prefill_run(sf.Model("dsv41"), sf.load_device("mi308x"), tp=4, ep=4, new=1024, chunk=1024,
                             cached=1024, decode_batch=24, decode_rows=6)
        self.assertAlmostEqual(st[1]["est_ms"], one["kernel_est_ms"])


class Cli(unittest.TestCase):
    def test_steps_prints_both_lines_and_writes_json(self):
        with tempfile.TemporaryDirectory() as t:
            log, out = Path(t) / "iter.log", Path(t) / "s.json"
            log.write_text("\n".join(_cold()) + "\n", encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = core.main(["steps", str(log), "--model", "dsv41", "--device", "mi308x", "--tp", "4", "--ep", "4",
                                "--replay", "--json", str(out)])
            self.assertEqual(rc, 0)
            text = buf.getvalue()
            self.assertIn("slope", text)
            self.assertIn("estimate", text)
            res = json.loads(out.read_text(encoding="utf-8"))
            self.assertAlmostEqual(res["by_kind"]["prefill"]["slope_ms_per_kpos"], 0.8, places=6)
            self.assertIn("slope_ms_per_kpos", res["estimate"]["prefill"])

    def test_without_a_model_only_the_measurement(self):
        with tempfile.TemporaryDirectory() as t:
            log = Path(t) / "iter.log"
            log.write_text("\n".join(_cold()) + "\n", encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(core.main(["steps", str(log)]), 0)
            self.assertNotIn("estimate", buf.getvalue())

    def test_a_log_without_iteration_lines_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            log = Path(t) / "x.log"
            log.write_text("nothing here\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as cm:
                core.main(["steps", str(log)])
            self.assertIn("no timed iteration lines", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
