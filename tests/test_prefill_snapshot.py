"""Prefill and validate output moves only in a commit that regenerates the snapshot and says why."""

import importlib.util
import json
import math
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent / "snapshots"
_spec = importlib.util.spec_from_file_location("make_snapshot", HERE / "make_snapshot.py")
make_snapshot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_snapshot)


def _last_digit(a, b) -> float:
    """One unit in the last decimal of a field the tool rounds (round(x, 2) or 4), so that a one-ulp difference on
    another platform that flips a rounding boundary is not a failure; 1e-12 for unrounded floats."""
    places = max(len(repr(float(x)).split(".")[1]) if "e" not in repr(float(x)) else 99 for x in (a, b))
    return 10.0 ** -places * 1.0000001 if places <= 4 else 1e-12


def _diff(a, b, path="", out=None, rel=1e-9):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'snapshot' if k in a else 'now'}")
            else:
                _diff(a[k], b[k], f"{path}/{k}", out, rel)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} -> {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f"{path}[{i}]", out, rel)
    elif isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))
                and math.isclose(a, b, rel_tol=rel, abs_tol=_last_digit(a, b))):
            out.append(f"{path}: {a!r} -> {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} -> {b!r}")
    return out


class PrefillSnapshot(unittest.TestCase):
    def test_matches_snapshot(self):
        want = json.loads((HERE / "prefill.json").read_text(encoding="utf-8"))
        diffs = _diff(want, make_snapshot.snapshot())
        self.assertEqual(diffs, [], "\n".join(diffs[:40]))


if __name__ == "__main__":
    unittest.main()
