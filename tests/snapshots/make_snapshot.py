"""Write tests/snapshots/prefill.json: the prefill and validate output of every bundled model and case set.

A change that moves any of it regenerates this file in the same commit, and the commit says what moved and why
(0.5.1's output until the bundled index groups declared logits_bytes). Rerun only on purpose.

    python3 -B tests/snapshots/make_snapshot.py
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from servedfloor import core  # noqa: E402

OUT = Path(__file__).with_name("prefill.json")
# model, scenario, device, tp, ep, chunk, new tokens, cached
PREFILL = [
    ("glm53", None, "mi308x", 8, 1, 8192, [8192, 131072], [0, 7680]),
    ("dsv41", None, "mi308x", 4, 4, 8192, [8192, 131072], [0, 50000]),
    ("dsv41", "bf16_attention", "mi308x", 4, 4, 2048, [8192], [0]),
    ("qwen3-4b", None, "a30", 1, 1, 2048, [2048, 8192], [0]),
    ("qwen3-1.7b", None, "a30", 1, 1, 8192, [16384], [0, 4096]),
    ("ergo", None, "mi308x", 8, 1, 8192, [8192], [0]),
]
VALIDATE = ["examples/validation", "examples/independent/glm53-mi308x-8k1k/cases"]


def _cli(args: list[str]) -> dict:
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "o.json"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = core.main([*args, "--json", str(out)])
        if rc:
            raise SystemExit(f"servedfloor {' '.join(args)} exited {rc}")
        return json.loads(out.read_text(encoding="utf-8"))


def snapshot() -> dict:
    snap = {"prefill": {}, "validate": {}}
    for model, scen, dev, tp, ep, chunk, new, cached in PREFILL:
        args = ["prefill", "--model", model, "--device", dev, "--tp", str(tp), "--ep", str(ep), "--chunk", str(chunk),
                "--new", *map(str, new), "--cached", *map(str, cached)]
        if scen:
            args += ["--scenario", scen]
        snap["prefill"][" ".join(args[1:])] = _cli(args)
    for d in VALIDATE:
        snap["validate"][d] = _cli(["validate", "--cases", str(ROOT / d)])
    return snap


if __name__ == "__main__":
    OUT.write_text(json.dumps(snapshot(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(OUT)
