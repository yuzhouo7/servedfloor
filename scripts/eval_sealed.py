#!/usr/bin/env python3
"""Evaluate an external sealed throughput set at most once per release.

Sealed labels live outside this repository (CI secret, encrypted archive, or third-party holder)
so they never influence defaults, kernel tables, or error bands.  See docs/sealed-eval.md.

Usage:
  python3 scripts/eval_sealed.py --labels /path/to/sealed-dir-or-json [--release 0.8.0] \
      [--bias 0.0246] [--ledger docs/sealed-ledger.json] [--out report.json] [--dry-run]
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from servedfloor import core, throughput as tq  # noqa: E402, I001


def _git_head() -> str:
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short=12", "HEAD"],
                           capture_output=True, text=True, encoding="utf-8", check=True)
        return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _load_bundle(labels_arg: Path | None, td: Path) -> tuple[list[Path], str]:
    """Return `(case_paths, sha256_hex)` from `--labels`, `$SERVEDFLOOR_SEALED_PATH`, or
    `$SERVEDFLOOR_SEALED_JSON_B64` (a base64-encoded JSON mapping `{filename: case_obj}`)."""
    src = labels_arg or (Path(os.environ["SERVEDFLOOR_SEALED_PATH"]) if os.environ.get("SERVEDFLOOR_SEALED_PATH") else None)
    b64 = os.environ.get("SERVEDFLOOR_SEALED_JSON_B64")
    if src is not None:
        try:
            if not src.exists():
                raise SystemExit(f"eval_sealed: sealed labels path not found: {src}")
            if src.is_file():
                raw = src.read_bytes()
                return [src], hashlib.sha256(raw).hexdigest()
            if not src.is_dir():
                raise SystemExit(f"eval_sealed: sealed labels path is not a file or directory: {src}")
            next(src.iterdir(), None)  # surface unreadable-directory OSError instead of empty glob
            files = sorted(src.glob("*.json"))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"eval_sealed: cannot read sealed labels {src}: {getattr(exc, 'strerror', None) or exc}") from None
        if not files:
            raise SystemExit(f"eval_sealed: no *.json files in {src}")
        h = hashlib.sha256()
        for f in files:
            try:
                data = f.read_bytes()
            except OSError as exc:
                raise SystemExit(f"eval_sealed: cannot read sealed case {f}: {exc.strerror or exc}") from None
            h.update(f.name.encode("utf-8") + b"\0" + data + b"\0")
        return files, h.hexdigest()
    if b64:
        try:
            payload = json.loads(base64.b64decode(b64).decode("utf-8"))
        except Exception as exc:
            raise SystemExit(f"eval_sealed: invalid SERVEDFLOOR_SEALED_JSON_B64: {exc}") from None
        if not isinstance(payload, dict) or not payload:
            raise SystemExit("eval_sealed: SERVEDFLOOR_SEALED_JSON_B64 must decode to a non-empty {filename: object} map")
        h = hashlib.sha256()
        files = []
        for name, obj in sorted(payload.items()):
            if not isinstance(name, str) or "\x00" in name:
                raise SystemExit(f"eval_sealed: invalid filename {name!r} in sealed bundle")
            safe = Path(name).name
            if not safe.endswith(".json") or safe != name or "/" in name or "\\" in name or safe in (".", ".."):
                raise SystemExit(f"eval_sealed: invalid filename {name!r} in sealed bundle")
            if not isinstance(obj, dict):
                raise SystemExit(f"eval_sealed: sealed bundle entry {name!r} must be a JSON object")
            dest = td / safe
            data = json.dumps(obj, sort_keys=True).encode("utf-8")
            dest.write_bytes(data)
            h.update(safe.encode("utf-8") + b"\0" + data + b"\0")
            files.append(dest)
        return files, h.hexdigest()
    raise SystemExit("eval_sealed: provide --labels PATH, SERVEDFLOOR_SEALED_PATH, or SERVEDFLOOR_SEALED_JSON_B64")


def _load_ledger(path: Path) -> dict:
    try:
        if not path.is_file():
            return {"runs": []}
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise SystemExit(f"eval_sealed: malformed ledger {path}: {exc}") from None
    if not isinstance(data, dict) or not isinstance(data.get("runs"), list) or not all(isinstance(r, dict) for r in data["runs"]):
        raise SystemExit(f"eval_sealed: malformed ledger {path}")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score an external sealed throughput set (at most once per release).")
    ap.add_argument("--labels", type=Path, help="external JSON file or directory (never committed to git)")
    ap.add_argument("--device", default="mi308x", help="default device name or path (default: mi308x)")
    ap.add_argument("--release", default=core.__version__, help="release identifier recorded in the ledger")
    ap.add_argument("--bias", type=float, default=0.0,
                    help="frozen prior-fitted signed median bias (P/M - 1) from earlier runs")
    ap.add_argument("--ledger", type=Path, default=ROOT / "docs" / "sealed-ledger.json",
                    help="append-only evaluation ledger enforcing one run per release")
    ap.add_argument("--out", type=Path, help="write full JSON report to this path (outside git)")
    ap.add_argument("--allow-repeat", action="store_true",
                    help="permit re-evaluating an already-scored release (recorded as repeat=true in ledger)")
    ap.add_argument("--dry-run", action="store_true", help="compute and print without updating the ledger")
    args = ap.parse_args(argv)

    ledger = _load_ledger(args.ledger)
    prior_same = [r for r in ledger["runs"] if r.get("release") == args.release]
    if prior_same and not args.allow_repeat:
        raise SystemExit(
            f"eval_sealed: release {args.release!r} was already evaluated on {prior_same[0].get('utc')} "
            f"(policy: at most once per release; pass --allow-repeat only to audit and flag the repeat)"
        )

    try:
        tq._check_bias(args.bias)
        dev = core.load_device(args.device)
        with tempfile.TemporaryDirectory() as td_s:
            files, bundle_sha = _load_bundle(args.labels, Path(td_s))
            cases = {}
            for p in files:
                data = core._read_json(p, "sealed case", expect_dict=True)
                cases[p.stem] = (p, data)
            siblings = {k: v[1] for k, v in cases.items()}
            # Allow referencing public non-throughput calibration cases only when named in calibrate_from.
            needed = set()
            for _, case in cases.values():
                if case.get("kind") == "throughput" and isinstance(case.get("calibrate_from"), list):
                    needed.update(n for n in case["calibrate_from"] if isinstance(n, str))
            pub_dir = ROOT / "examples" / "validation"
            if pub_dir.is_dir():
                for n in sorted(needed):
                    if n in siblings or "/" in n or "\\" in n or "\x00" in n or Path(n).name != n or n in (".", ".."):
                        continue
                    pp = pub_dir / f"{n}.json"
                    if pp.is_file():
                        pd = core._read_json(pp, f"public calibration case {pp.name}", expect_dict=True)
                        if pd.get("kind") != "throughput":
                            siblings[n] = pd

            tput = []
            loaded = {}
            for _, (p, case) in sorted(cases.items()):
                if case.get("kind") != "throughput":
                    continue
                dn = case.get("device")
                if dn is not None and not isinstance(dn, str):
                    raise core.ServedfloorError(f"{p.name}: 'device' must be a string")
                if dn and dn not in loaded:
                    loaded[dn] = core.load_device(dn)
                tput.append(tq.validate_throughput(p, case, loaded.get(dn, dev), siblings, bias=args.bias))
            if not tput:
                raise SystemExit("eval_sealed: no kind='throughput' cases found in sealed bundle")
    except (core.ServedfloorError, OSError, ValueError) as exc:
        raise SystemExit(f"eval_sealed: {exc}") from None

    summary = tq.throughput_summary(tput)
    if not summary:
        raise SystemExit("eval_sealed: sealed throughput cases contain 0 scored cells")
    cells = [c for r in tput for c in r["cells"]]
    adj_summary = None
    if args.bias != 0.0:
        adj_errs = [c["error_bias_adjusted"] for c in cells]
        adj_summary = tq.error_quantiles(adj_errs)

    entry = {
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "release": args.release,
        "servedfloor_version": core.__version__,
        "git_head": _git_head(),
        "bundle_sha256": bundle_sha,
        "cells": summary["cells"],
        "arms": len(tput),
        "prior_bias_applied": args.bias,
        "raw": {
            "median_abs_error": summary["median_abs_error"],
            "p90_abs_error": summary["p90_abs_error"],
            "max_abs_error": summary["max_abs_error"],
            "median_error": summary["median_error"],
            "mean_error": summary["mean_error"],
            "positive_errors": summary["positive_errors"],
            "within_band": summary["within_band"],
        },
        "bias_adjusted": adj_summary,
        "repeat": bool(prior_same),
    }

    try:
        if not args.dry_run:
            ledger["runs"].append(entry)
            args.ledger.parent.mkdir(parents=True, exist_ok=True)
            core._write_text(args.ledger, json.dumps(ledger, indent=2) + "\n", "ledger")

        report = {"entry": entry, "summary": summary, "throughput": tput}
        if args.out:
            core._write_text(args.out, json.dumps(report, indent=2) + "\n", "report")
    except (OSError, core.ServedfloorError) as exc:
        raise SystemExit(f"eval_sealed: {exc}") from None

    print(f"[sealed] release={args.release} cells={entry['cells']} bundle_sha256={bundle_sha[:12]} "
          f"repeat={entry['repeat']} dry_run={args.dry_run}")
    r = entry["raw"]
    print(f"  raw: median |err| {r['median_abs_error']:.1%}, p90 {r['p90_abs_error']:.1%}, "
          f"max {r['max_abs_error']:.1%}, bias {r['median_error']:+.1%}, "
          f"{r['within_band']}/{entry['cells']} inside band")
    if adj_summary:
        print(f"  bias-adjusted (prior {args.bias:+.2%}): median |err| {adj_summary['p50_abs']:.1%}, "
              f"max {adj_summary['max_abs']:.1%}, bias {adj_summary['p50']:+.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
