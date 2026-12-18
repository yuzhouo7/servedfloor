#!/usr/bin/env python3
"""Freeze and verify a public pre-registration bundle before/after GPU measurement.

Enforces the protocol in docs/prereg-template.md:
  - Exactly ONE primary endpoint (all other claims go under `secondary_endpoints`).
  - SHA256 recorded for every frozen prediction, protocol, and scoring file.
  - Checks git cleanliness and default-branch/tag provenance (unless `--allow-unclean` is passed
    for local dry runs, which is recorded in the manifest).
  - `verify` confirms no frozen file was modified after the freeze.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str, cwd: Path) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(cwd), *args],
                           capture_output=True, text=True, encoding="utf-8", check=True)
        return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def cmd_freeze(args: argparse.Namespace) -> int:
    try:
        base = args.dir.resolve()
        is_dir = base.is_dir()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"prereg_freeze: cannot inspect directory {args.dir}: {getattr(exc, 'strerror', None) or exc}") from None
    if not is_dir:
        raise SystemExit(f"prereg_freeze: directory not found: {base}")
    if len(args.primary) != 1 or not args.primary[0].strip():
        raise SystemExit("prereg_freeze: provide exactly ONE non-empty --primary endpoint")
    if not math.isfinite(args.bias) or args.bias <= -1.0:
        raise SystemExit(f"prereg_freeze: --bias must be finite and > -1 (got {args.bias})")
    try:
        out = (args.out.resolve() if args.out else (base / "freeze-manifest.json"))
        files = sorted({p.resolve() for p in args.files})
    except (OSError, ValueError) as exc:
        raise SystemExit(f"prereg_freeze: cannot resolve path: {getattr(exc, 'strerror', None) or exc}") from None
    if out.parent != base:
        raise SystemExit(f"prereg_freeze: --out ({out}) must be placed directly inside --dir {base}")
    if not files:
        raise SystemExit("prereg_freeze: pass at least one file to freeze")
    if out in files:
        raise SystemExit(f"prereg_freeze: cannot freeze the output manifest itself ({out})")
    hashes: dict[str, str] = {}
    for f in files:
        try:
            is_f = f.is_file()
        except (OSError, ValueError) as exc:
            raise SystemExit(f"prereg_freeze: cannot inspect {f}: {getattr(exc, 'strerror', None) or exc}") from None
        if not is_f:
            raise SystemExit(f"prereg_freeze: file not found: {f}")
        try:
            rel = f.relative_to(base).as_posix()
        except ValueError:
            raise SystemExit(f"prereg_freeze: {f} is outside --dir {base}") from None
        try:
            hashes[rel] = _sha256(f)
        except OSError as exc:
            raise SystemExit(f"prereg_freeze: cannot read {f}: {exc.strerror or exc}") from None

    branch = _git("rev-parse", "--abbrev-ref", "HEAD", cwd=base)
    head = _git("rev-parse", "HEAD", cwd=base)
    tag = _git("describe", "--tags", "--exact-match", "HEAD", cwd=base)
    status = _git("status", "--porcelain", "--", ".", cwd=base)
    dirty = bool(status)
    on_default_or_tag = (branch in ("main", "master")) or bool(tag)
    if (dirty or not on_default_or_tag) and not args.allow_unclean:
        raise SystemExit(
            f"prereg_freeze: freeze requires a clean working tree on main/master or a tag "
            f"(branch={branch!r}, tag={tag!r}, dirty={dirty}); pass --allow-unclean only for drafts"
        )

    manifest = {
        "schema": "servedfloor.prereg.v1",
        "frozen_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_head": head,
        "git_branch": branch,
        "git_tag": tag,
        "git_dirty": dirty,
        "on_default_branch_or_tag": on_default_or_tag,
        "primary_endpoint": args.primary[0].strip(),
        "secondary_endpoints": [s.strip() for s in (args.secondary or []) if s.strip()],
        "inclusion_exclusion": args.rules or "see frozen protocol file",
        "prior_bias_applied": args.bias,
        "files_sha256": hashes,
    }
    try:
        out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        raise SystemExit(f"prereg_freeze: cannot write manifest {out}: {getattr(exc, 'strerror', None) or exc}") from None
    print(f"[prereg] froze {len(hashes)} file(s) -> {out} (primary endpoint: 1, secondary: {len(manifest['secondary_endpoints'])})")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    try:
        mp = args.manifest.resolve()
        if not mp.is_file():
            raise SystemExit(f"prereg_freeze: manifest not found: {mp}")
        m = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise SystemExit(f"prereg_freeze: unreadable manifest {args.manifest}: {exc}") from None
    if not isinstance(m, dict):
        raise SystemExit(f"prereg_freeze: manifest {mp} must be a JSON object")
    base = mp.parent
    errors: list[str] = []
    if m.get("schema") != "servedfloor.prereg.v1":
        errors.append(f"unexpected schema: {m.get('schema')!r}")
    if not isinstance(m.get("primary_endpoint"), str) or not m["primary_endpoint"].strip():
        errors.append("manifest must declare exactly one non-empty string primary_endpoint")
    if "primary_endpoints" in m:
        errors.append("multiple primary_endpoints are not allowed")
    files = m.get("files_sha256")
    if not isinstance(files, dict) or not files:
        errors.append("manifest has no frozen files_sha256 entries")
    else:
        for rel, want in sorted(files.items()):
            if not isinstance(rel, str) or not rel or not isinstance(want, str):
                errors.append(f"invalid files_sha256 entry: {rel!r}")
                continue
            rp = Path(rel)
            if rp.is_absolute() or "\\" in rel or "\x00" in rel or ".." in rp.parts:
                errors.append(f"invalid frozen file path (must be relative within manifest dir): {rel!r}")
                continue
            try:
                fp = (base / rp).resolve()
                is_f = fp.is_file()
            except (OSError, ValueError) as exc:
                errors.append(f"cannot read frozen file {rel}: {getattr(exc, 'strerror', None) or exc}")
                continue
            try:
                fp.relative_to(base)
            except ValueError:
                errors.append(f"frozen file escapes manifest dir: {rel!r}")
                continue
            if not is_f:
                errors.append(f"missing frozen file: {rel}")
                continue
            try:
                got = _sha256(fp)
            except (OSError, ValueError) as exc:
                errors.append(f"cannot read frozen file {rel}: {getattr(exc, 'strerror', None) or exc}")
                continue
            if got != want:
                errors.append(f"post-freeze modification detected in {rel}: got {got[:12]} != {want[:12]}")
    is_draft = bool(m.get("git_dirty")) or (m.get("on_default_branch_or_tag") is False)
    if getattr(args, "strict", False) and (m.get("git_dirty") is not False or m.get("on_default_branch_or_tag") is not True):
        errors.append(
            f"manifest is not verified as a clean main/tag freeze (git_dirty={m.get('git_dirty')!r}, "
            f"on_default_branch_or_tag={m.get('on_default_branch_or_tag')!r}); re-freeze on a clean main/tag"
        )
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if is_draft:
        print(f"WARNING: manifest is a draft/unclean freeze (git_dirty={m.get('git_dirty')!r}, "
              f"on_default_branch_or_tag={m.get('on_default_branch_or_tag')!r})", file=sys.stderr)
    print(f"[prereg] OK: {len(files)} frozen file(s) intact (frozen_utc={m.get('frozen_utc')}, "
          f"branch={m.get('git_branch')}, tag={m.get('git_tag')})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Freeze and verify a public pre-registration bundle.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    fr = sub.add_parser("freeze", help="write freeze-manifest.json with SHA256 hashes")
    fr.add_argument("--dir", type=Path, required=True, help="pre-registration directory")
    fr.add_argument("--primary", action="append", required=True, help="exactly ONE primary endpoint statement (do not repeat)")
    fr.add_argument("--secondary", action="append", help="secondary endpoint (repeatable)")
    fr.add_argument("--rules", help="summary of inclusion/exclusion rules (default: see frozen protocol file)")
    fr.add_argument("--bias", type=float, default=0.0, help="frozen prior-fitted bias (0.0 if none)")
    fr.add_argument("--out", type=Path, help="output manifest path (default: <dir>/freeze-manifest.json)")
    fr.add_argument("--allow-unclean", action="store_true", help="allow draft freeze off main/tag or with dirty tree")
    fr.add_argument("files", nargs="+", type=Path, help="files to freeze (predictions, scorer, protocol)")
    fr.set_defaults(func=cmd_freeze)

    vf = sub.add_parser("verify", help="verify frozen files match freeze-manifest.json")
    vf.add_argument("manifest", type=Path, help="path to freeze-manifest.json")
    vf.add_argument("--strict", action="store_true",
                    help="fail if the manifest was frozen with a dirty tree or off main/master/tag")
    vf.set_defaults(func=cmd_verify)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
