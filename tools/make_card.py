"""Write reports/card.json, the portfolio card, from results.json.

The text comes from tokens and the thumbnail is drawn from TARCH's yearly one-day loss on the S&P 500 from 2001 to
the last full year, so the card carries no typed number.

    python tools/make_card.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

DESC = ("Rebuilt the paper's weekly walk-forward test of five GARCH models on the S&P 500, 2001-2008, under all six "
        "estimation strategies, with currency, sector and country panels and the 1926-2008 in-sample test. Table 2 "
        "comes back within {{results.checks.table2_ql_mean_abs.value:.3f}} on average with the same ranking, and "
        "{{results.prose.claims_mine_n}} of {{results.prose.claims_n}} claims hold. The crisis hurt one-month "
        "forecasts ({{results.prose.tarch_fall_ratio_1m:.2f}}x the normal loss), not one-day ones. Run unchanged to "
        "{{results.prose.ext_end_year}}: {{results.prose.claims_ext_n}} of {{results.prose.claims_ext_total}} "
        "claims still hold.")


def thumb(res: dict) -> str:
    years = {**res["sp500"]["yearly_1d"]["TARCH"], **res["extension"]["yearly_1d"]["TARCH"]}
    years = {y: v for y, v in sorted(years.items()) if y < res["extension"]["end"][:4]}
    garch = {**res["sp500"]["yearly_1d"]["GARCH"], **res["extension"]["yearly_1d"]["GARCH"]}
    lo = min(min(years.values()), min(garch[y] for y in years))
    hi = max(max(years.values()), max(garch[y] for y in years))
    keys = list(years)
    x = lambda i: 20 + i * 280 / max(len(keys) - 1, 1)  # noqa: E731
    y = lambda v: 140 - (v - lo) / (hi - lo) * 100  # noqa: E731

    def path(series: dict, col: str) -> str:
        pts = " ".join(f"{x(i):.1f},{y(series[k]):.1f}" for i, k in enumerate(keys))
        return f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>'

    split = keys.index("2009") if "2009" in keys else len(keys)
    return ('<svg viewBox="0 0 320 160" preserveAspectRatio="none">'
            '<text x="160" y="16" font-family="IBM Plex Mono,monospace" font-size="8.5" fill="rgba(20,30,20,.45)" '
            'text-anchor="middle">ONE-DAY QL LOSS BY YEAR: GARCH vs TARCH</text>'
            f'<line x1="{x(split) - 140 / max(len(keys) - 1, 1):.1f}" y1="26" '
            f'x2="{x(split) - 140 / max(len(keys) - 1, 1):.1f}" y2="146" stroke="#9aa5b1" stroke-width="0.8" '
            'stroke-dasharray="3 3"/>'
            + path(garch, "#B5432F") + path(years, "#1F5C3E") + "</svg>")


if __name__ == "__main__":
    ctx = load_context(ROOT)
    card = {"tag": "Replication",
            "title": "Did GARCH Volatility Forecasts Break Down in 2008? Replicating Brownlees, Engle & Kelly (2011)",
            "desc": render_text(DESC, ctx),
            "stack": ["Python", "arch", "numba", "GARCH", "Diebold-Mariano"],
            "page": "projects/volatility-forecasting-brownlees-engle-kelly-2011.html",
            "thumb": thumb(ctx["results"])}
    out = ROOT / "reports" / "card.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))
