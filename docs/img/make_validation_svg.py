#!/usr/bin/env python3
"""Draw docs/img/validation.svg from `servedfloor validate --json` (stdlib only).

python3 -m servedfloor validate --json /tmp/v.json && python3 docs/img/make_validation_svg.py /tmp/v.json
node docs/img/render_png.js docs/img/validation.svg docs/img/validation.png docs/img/validation-dark.png  # Playwright
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

GROUPS = [
    ("GLM-5.3 · MI308X, TP8", [
        ("glm53-hot8k-b1-stepfit", "decode B1, 8K"),
        ("glm53-hot8k-b1-census", "decode B1, 8K (client gap)"),
        ("glm53-hot8k-b4-stepfit", "decode B4, 8K"),
        ("glm53-hot8k-b8-stepfit", "decode B8, 8K"),
        ("glm53-cold8k-prefill", "prefill 8K"),
        ("glm53-cold128k-prefill", "prefill 128K"),
    ]),
    ("DeepSeek-V4.1-Flash · MI308X, TP4/EP4", [
        ("dsv41-8k-b1-bf16attn", "decode B1, 8K"),
        ("dsv41-8k-b4-bf16attn", "decode B4, 8K"),
        ("dsv41-8k-b8-bf16attn", "decode B8, 8K"),
        ("dsv41-hot50k-b8-fp8attn", "decode B8, 54K"),
    ]),
    ("Qwen3-4B · A30, TP1", [
        ("qwen3-4b-a30-decode-b1", "decode B1, 2.4K"),
        ("qwen3-4b-a30-decode-b4", "decode B4, 2.4K"),
        ("qwen3-4b-a30-decode-b8", "decode B8, 2.5K"),
        ("qwen3-4b-a30-decode-b16", "decode B16, 2.5K"),
        ("qwen3-4b-a30-prefill-2k", "prefill 2K"),
        ("qwen3-4b-a30-prefill-8k", "prefill 8K"),
    ]),
]

# Cases deliberately omitted from the plot: map case stem -> reason.  `gen_docs.py` and tests require every
# `servedfloor validate` step case to appear in exactly one of GROUPS or EXCLUDED, with no duplicates.
EXCLUDED: dict[str, str] = {}

W, LEFT, PLOT_R, ROW, GROUP_H, TOP = 760, 214, 648, 22, 28, 92
XMAX = 1.2

CSS = """
  .bg{fill:#ffffff} .ink{fill:#191919} .ink2{fill:#666666}
  .grid{stroke:#e7e7e7;stroke-width:1} .axis{stroke:#c2c2c2;stroke-width:1} .ref{stroke:#666666;stroke-width:1.5}
  .gap{stroke:#c2c2c2;stroke-width:2} .est{fill:#257de0;stroke:#ffffff;stroke-width:2}
  .roof{fill:#ffffff;stroke:#f47230;stroke-width:2}
  text{font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;font-size:12px}
  .t{font-size:15px;font-weight:600} .h{font-weight:600} .s{font-size:11px}
  @media (prefers-color-scheme: dark){
    .bg{fill:#191919} .ink{fill:#efefef} .ink2{fill:#9c9c9c}
    .grid{stroke:#303030} .axis{stroke:#474747} .ref{stroke:#9c9c9c} .gap{stroke:#474747}
    .est{fill:#338ced;stroke:#191919} .roof{fill:#191919;stroke:#e76624}
  }
"""


def x_of(v: float) -> float:
    return LEFT + (PLOT_R - LEFT) * min(v, XMAX) / XMAX


def diamond(cx: float, cy: float, r: float = 5.5) -> str:
    return f'<path class="roof" d="M{cx:.1f} {cy - r:.1f}L{cx + r:.1f} {cy:.1f}L{cx:.1f} {cy + r:.1f}L{cx - r:.1f} {cy:.1f}Z"/>'


def render_svg(data: dict) -> str:
    cases = {c["case"]: c for c in data["cases"]}
    listed_seq = [key for _, rows in GROUPS for key, _ in rows]
    if len(listed_seq) != len(set(listed_seq)):
        raise SystemExit("GROUPS contains duplicate case keys")
    listed = set(listed_seq)
    excluded = set(EXCLUDED)
    overlap = sorted(listed & excluded)
    if overlap:
        raise SystemExit(f"cases listed in both GROUPS and EXCLUDED: {overlap}")
    missing = sorted(set(cases) - (listed | excluded))
    extra = sorted((listed | excluded) - set(cases))
    if missing or extra:
        raise SystemExit(f"GROUPS/EXCLUDED mismatch vs validate cases: missing={missing} extra={extra}")
    n_rows = sum(len(rows) for _, rows in GROUPS)
    h = TOP + len(GROUPS) * GROUP_H + n_rows * ROW + 46
    e: list[str] = [f'<rect class="bg" width="{W}" height="{h}" rx="6"/>']
    e.append('<text class="ink t" x="16" y="26">Estimate and roofline bound as a fraction of the measured step</text>')
    e.append(f'<text class="ink2" x="16" y="46">servedfloor validate: {n_rows} measured rows (GLM-5.3 B1 timed twice). '
             '1.0 = measured; left = unexplained.</text>')
    ly = 70
    e.append(f'<circle class="est" cx="22" cy="{ly - 4}" r="5"/><text class="ink2" x="32" y="{ly}">kernel-level estimate</text>')
    e.append(diamond(178, ly - 4) + f'<text class="ink2" x="190" y="{ly}">roofline bound</text>')
    e.append(f'<text class="ink2 s" x="{W - 16}" y="{ly}" text-anchor="end">measured ÷ estimate</text>')

    y_end = h - 46
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        x = x_of(t)
        e.append(f'<line class="{"ref" if t == 1.0 else "grid"}" x1="{x:.1f}" y1="{TOP - 6}" x2="{x:.1f}" y2="{y_end}"/>')
        e.append(f'<text class="ink2 s" x="{x:.1f}" y="{y_end + 16}" text-anchor="middle">{t:g}</text>')
    e.append(f'<text class="ink2 s" x="{x_of(1.0) + 4:.1f}" y="{TOP + 2}">measured</text>')
    e.append(f'<line class="axis" x1="{LEFT}" y1="{y_end}" x2="{PLOT_R}" y2="{y_end}"/>')
    e.append(f'<text class="ink2 s" x="{(LEFT + PLOT_R) / 2:.0f}" y="{y_end + 34}" text-anchor="middle">'
             'model time ÷ measured time</text>')

    y = TOP
    for title, rows in GROUPS:
        y += GROUP_H
        e.append(f'<text class="ink h" x="16" y="{y - 8}">{escape(title)}</text>')
        for key, label in rows:
            c = cases[key]
            m = c["measured_ms"]
            cy = y + ROW / 2
            xr, xe = x_of(c["roofline_ms"] / m), x_of(c["kernel_est_ms"] / m)
            e.append(f'<g><title>{escape(key)}: roofline {c["roofline_ms"]:.1f} ms, estimate {c["kernel_est_ms"]:.1f} ms, measured {m:.1f} ms</title>')
            e.append(f'<text class="ink2" x="28" y="{cy + 4:.1f}">{escape(label)}</text>')
            e.append(f'<line class="gap" x1="{xr:.1f}" y1="{cy:.1f}" x2="{xe:.1f}" y2="{cy:.1f}"/>')
            e.append(diamond(xr, cy))
            e.append(f'<circle class="est" cx="{xe:.1f}" cy="{cy:.1f}" r="5"/>')
            e.append(f'<text class="ink" x="{W - 16}" y="{cy + 4:.1f}" text-anchor="end">{m / c["kernel_est_ms"]:.2f}×</text>')
            e.append('</g>')
            y += ROW

    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" role="img" '
            f'aria-label="Kernel-level estimate and roofline bound divided by the measured step for {n_rows} validation cases">'
            f'<style>{CSS}</style>' + "".join(e) + "</svg>\n")


def main(path: str, out: str) -> None:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    Path(out).write_text(render_svg(data), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).with_name("validation.svg")))
