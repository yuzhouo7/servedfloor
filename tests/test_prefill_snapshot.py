"""Prefill and validate output stays at 0.5.1's when a spec declares none of the opt-in prefill fields."""

import importlib.util
import json
import math
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent / "snapshots"
_spec = importlib.util.spec_from_file_location("make_snapshot", HERE / "make_snapshot.py")
make_snapshot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_snapshot)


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
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=rel, abs_tol=1e-12)):
            out.append(f"{path}: {a!r} -> {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} -> {b!r}")
    return out


class PrefillSnapshot(unittest.TestCase):
    def test_unchanged_without_opt_in_fields(self):
        want = json.loads((HERE / "prefill-0.5.1.json").read_text(encoding="utf-8"))
        diffs = _diff(want, make_snapshot.snapshot())
        self.assertEqual(diffs, [], "\n".join(diffs[:40]))


if __name__ == "__main__":
    unittest.main()
