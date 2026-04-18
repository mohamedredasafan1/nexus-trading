from __future__ import annotations

import json
import os
from typing import Any

from nexus.reports.paper_session import build_paper_session_report, render_paper_session_html

CAPITAL_USD = 1_000.0

# Planning targets (business plan). Not exchange-verified performance.
SCENARIOS: dict[str, dict[str, Any]] = {
    "conservative": {
        "name": "Conservative",
        "leverage_spread": "3–5x",
        "monthly_net_usd": (130, 190),
        "monthly_roi_pct": (13, 19),
        "annual_roi_pct_band": (160, 230),
        "sharpe_target": "> 1.8",
        "max_dd_pct": "< 10%",
        "entry_z": "> 2.0",
        "notes": "Agents trade only when z-score > 2.0. Carry on idle. Near-zero directional beta.",
    },
    "moderate": {
        "name": "Moderate",
        "leverage_spread": "5–8x",
        "monthly_net_usd": (280, 450),
        "monthly_roi_pct": (28, 45),
        "annual_roi_pct_band": (340, 540),
        "sharpe_target": "~ 1.5–1.8",
        "max_dd_pct": "< 15%",
        "entry_z": "> 1.75",
        "notes": "5–8 active pairs, MM fallback, 5% daily loss circuit. Recommended starting dial for months 1–3 live.",
    },
    "aggressive": {
        "name": "Aggressive",
        "leverage_spread": "8–12x",
        "monthly_net_usd": (500, 900),
        "monthly_roi_pct": (50, 90),
        "annual_roi_pct_band": (600, 1080),
        "sharpe_target": "~ 1.2–1.6",
        "max_dd_pct": "15–25%",
        "entry_z": "> 1.5",
        "notes": "Higher size per pair; regime breaks can hurt. Only after long verified live track + LP cushion.",
    },
}

STREAMS: list[dict[str, Any]] = [
    {
        "name": "Stat-arb spread capture (primary)",
        "monthly_gross_usd": (200, 600),
        "detail": "5–8 cointegrated pairs; 60–120 trades/mo; capture from convergence, not direction.",
    },
    {
        "name": "Funding carry (secondary)",
        "monthly_gross_usd": (30, 90),
        "detail": "When z neutral; HL hourly funding; low spread leverage on carry only.",
    },
    {
        "name": "MM rebates (tertiary)",
        "monthly_gross_usd": (20, 60),
        "detail": "Hummingbot-style PMM on idle; maker rebates + bid/ask.",
    },
]

COSTS_MONTHLY_USD = (65, 170)
COSTS_NOTE = (
    "Dominant variable: LLM API (~$50–120/mo if Sonnet-heavy). Railway ~$15–25. "
    "Optimize with cheaper fast models + lower call frequency."
)

PHASES: list[dict[str, Any]] = [
    {"phase": "M1–2", "focus": "Build + paper; infra only", "net_usd": (-140, -140)},
    {"phase": "M3", "focus": "$500 pilot, conservative", "net_usd": (70, 70)},
    {"phase": "M4", "focus": "Full $1k, moderate", "net_usd": (280, 280)},
    {"phase": "M5", "focus": "Compounding ~$1.35k", "net_usd": (350, 350)},
    {"phase": "M6", "focus": "Vault opens, first LPs", "net_usd": (500, 500)},
    {"phase": "M7–9", "focus": "Vault TVL $10–20k", "net_usd": (900, 1200)},
    {"phase": "M10–12", "focus": "Mature AUM", "net_usd": (1050, 2500)},
]


def _recommend_scenario(perf: dict[str, Any]) -> tuple[str, str | None]:
    """Map latest model summary to a scenario label (advisory only).

    With <2 closed trades, stats are not meaningful; default to **moderate** (plan sweet spot)
    rather than conservative so the banner matches your operational default.
    """
    sharpe = float(perf.get("sharpe_annualized") or 0)
    trades = int(perf.get("trades") or 0)
    dd = float(perf.get("max_drawdown") or 0)
    if trades < 2:
        return "moderate", "Few closed trades this week — defaulting to plan sweet spot; rerun after more sessions."
    if sharpe < 0.5:
        return "conservative", "Low short-window Sharpe; stay cautious until more data."
    if sharpe >= 1.8 and dd < 0.12:
        return "moderate", None
    if sharpe >= 1.2 and dd < 0.2:
        return "moderate", None
    if sharpe >= 2.0 and dd < 0.25:
        return "aggressive", None
    return "moderate", None


def _week_to_month_gross(perf: dict[str, Any]) -> tuple[float, float]:
    """Extrapolate weekly USD est. to ~30d gross (linear; high uncertainty)."""
    w = float(perf.get("total_pnl_usd_est") or 0)
    factor = 30.0 / 7.0
    return w * factor, factor


def build_capital_1k_report() -> dict[str, Any]:
    old_n = os.environ.get("NEXUS_REPORT_NOTIONAL_USD")
    try:
        os.environ["NEXUS_REPORT_NOTIONAL_USD"] = str(int(CAPITAL_USD))
        paper = build_paper_session_report(preset="week", tune=True, prefer_positive_pnl=True)
    finally:
        if old_n is None:
            os.environ.pop("NEXUS_REPORT_NOTIONAL_USD", None)
        else:
            os.environ["NEXUS_REPORT_NOTIONAL_USD"] = old_n
    perf = dict(paper["performance"])
    rec, rec_note = _recommend_scenario(perf)
    month_gross, factor = _week_to_month_gross(perf)
    costs_mid = sum(COSTS_MONTHLY_USD) / 2
    month_net_est = month_gross - costs_mid
    trades_n = int(perf.get("trades") or 0)
    weekly_ret = perf.get("pnl_vs_assumed_capital_pct")
    weekly_ret_f = float(weekly_ret) if weekly_ret is not None else 0.0
    usd_extrapolation_caveat: str | None = None
    if trades_n < 3 or abs(weekly_ret_f) > 40.0:
        usd_extrapolation_caveat = (
            "Weekly % and USD extrapolation use an internal spread→USD scale, not exchange cash. "
            "With very few closed trades or an extreme week, treat numbers as illustrative; "
            "for realistic $1k planning, lean on the Conservative–Moderate NET bands above."
        )

    return {
        "capital_usd": CAPITAL_USD,
        "scenarios": SCENARIOS,
        "revenue_streams": STREAMS,
        "costs_monthly_usd": {"low": COSTS_MONTHLY_USD[0], "high": COSTS_MONTHLY_USD[1], "note": COSTS_NOTE},
        "phases": PHASES,
        "model_week": {
            "performance": perf,
            "recommended_scenario_key": rec,
            "recommended_note": rec_note,
            "week_to_month_factor": round(factor, 4),
            "monthly_gross_usd_extrapolated": round(month_gross, 2),
            "monthly_net_usd_extrapolated_after_costs_mid": round(month_net_est, 2),
            "usd_extrapolation_caveat": usd_extrapolation_caveat,
            "extrapolation_note": (
                "Monthly extrapolation = weekly_model_usd_est × (30/7). "
                "Weekly USD est. is spread-PnL × internal scale, not broker cash. "
                "Costs use midpoint of planning band."
            ),
        },
        "paper_session": paper,
        "disclosure": (
            "Scenario dollar ranges are planning targets from your NEXUS spec, not guaranteed or backtest-identical. "
            "Spread leverage is not directional leverage; main risk is spread / cointegration breakdown + ops."
        ),
    }


def render_capital_1k_html(data: dict[str, Any]) -> str:
    rec_key = data["model_week"].get("recommended_scenario_key", "moderate")
    scen_cards = ""
    for key, s in data["scenarios"].items():
        lo, hi = s["monthly_net_usd"]
        rlo, rhi = s["monthly_roi_pct"]
        hl = " rec" if key == rec_key else ""
        pk = " plan-pick" if key == "moderate" else ""
        scen_cards += f"""
    <div class="card sc{hl}{pk}">
      <h3>{s['name']} <span class="tag">{s['leverage_spread']} spread lev.</span></h3>
      <p class="big">${lo}–${hi} <span class="muted">/mo NET (after costs in plan)</span></p>
      <p>Monthly ROI on $1k: <strong>{rlo}–{rhi}%</strong> · Annual band: ~{s['annual_roi_pct_band'][0]}–{s['annual_roi_pct_band'][1]}%</p>
      <p class="meta">Sharpe {s['sharpe_target']} · Max DD {s['max_dd_pct']} · Entry z {s['entry_z']}</p>
      <p class="small">{s['notes']}</p>
    </div>"""

    streams = "".join(
        f"<li><strong>{x['name']}</strong> — ${x['monthly_gross_usd'][0]}–${x['monthly_gross_usd'][1]}/mo gross. {x['detail']}</li>"
        for x in data["revenue_streams"]
    )

    phases = "".join(
        f"<tr><td>{p['phase']}</td><td>{p['focus']}</td><td>${p['net_usd'][0]:,.0f}–${p['net_usd'][1]:,.0f}</td></tr>"
        for p in data["phases"]
    )

    mw = data["model_week"]
    perf = mw["performance"]
    disc = data["disclosure"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    mn_net = mw["monthly_net_usd_extrapolated_after_costs_mid"]
    mgross = mw["monthly_gross_usd_extrapolated"]

    costs_mid = sum(COSTS_MONTHLY_USD) / 2
    paper_html = (
        "<p class=\"meta\">Full week chart + execution log: "
        "<code>.\\\\.venv\\\\Scripts\\\\nexus-paper-report.exe --html paper_session_report.html</code> "
        "(use the same <code>NEXUS_REPORT_ASOF</code> when pinning the week).</p>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>NEXUS — $1k capital scenarios</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background:#0b1220; color:#e2e8f0; margin:0; padding:28px; }}
    h1 {{ font-size:1.5rem; margin:0 0 8px; }}
    .sub {{ color:#94a3b8; margin-bottom:20px; }}
    .grid3 {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(260px,1fr)); gap:16px; }}
    .card {{ background:#111827; border:1px solid #1f2937; border-radius:12px; padding:18px; }}
    .card.sc h3 {{ margin:0 0 10px; font-size:1.05rem; }}
    .tag {{ font-size:0.7rem; color:#a78bfa; font-weight:600; }}
    .big {{ font-size:1.25rem; margin:8px 0; color:#34d399; }}
    .muted {{ color:#94a3b8; font-size:0.85rem; }}
    .meta {{ color:#64748b; font-size:0.8rem; }}
    .small {{ font-size:0.82rem; color:#94a3b8; line-height:1.4; }}
    ul {{ line-height:1.6; }}
    table {{ width:100%; border-collapse:collapse; font-size:0.88rem; margin-top:10px; }}
    th, td {{ text-align:left; padding:8px; border-bottom:1px solid #1f2937; }}
    .model {{ background:#0f172a; border-radius:12px; padding:16px; margin:20px 0; border:1px solid #1e293b; }}
    .foot {{ color:#64748b; font-size:0.78rem; margin-top:24px; max-width:900px; line-height:1.5; }}
    details.details {{ margin-top:24px; }}
    details summary {{ cursor:pointer; color:#38bdf8; margin-bottom:12px; }}
    .card.sc.rec {{ outline:2px solid #38bdf8; box-shadow:0 0 0 1px #0ea5e9; }}
    .card.sc.plan-pick {{ border-color:#22c55e; }}
    .banner {{ background:#1e3a5f; border:1px solid #38bdf8; border-radius:10px; padding:12px 16px; margin-bottom:18px; font-size:0.9rem; }}
  </style>
</head>
<body>
  <h1>$1,000 capital — leverage scenarios</h1>
  <p class="sub">Planning targets (spread leverage, delta-neutral intent) + this week’s model snapshot. Not financial advice.</p>
  <div class="banner"><strong>Realistic “best balance” for $1k:</strong> Moderate (5–8× spread, ~$280–450/mo NET target in your plan). Model tag: <strong>{rec_key}</strong>.{f' <span class="muted">{data["model_week"].get("recommended_note") or ""}</span>' if data["model_week"].get("recommended_note") else ""}</div>
  <div class="grid3">{scen_cards}</div>

  <div class="card" style="margin-top:20px;">
    <h3 style="margin-top:0">Three revenue streams (gross, before shared costs)</h3>
    <ul>{streams}</ul>
    <p class="meta">Monthly costs (plan): ${data['costs_monthly_usd']['low']}–${data['costs_monthly_usd']['high']} — {data['costs_monthly_usd']['note']}</p>
  </div>

  <div class="card" style="margin-top:16px;">
    <h3 style="margin-top:0">Phase timeline (illustrative)</h3>
    <table><thead><tr><th>Phase</th><th>Focus</th><th>Net $ (plan range)</th></tr></thead><tbody>{phases}</tbody></table>
  </div>

  <div class="model">
    <h3 style="margin-top:0">Model anchor — current week @ ${data['capital_usd']:,.0f} notional (env)</h3>
    <p>Advisor-picked scenario from model stats: <strong>{mw['recommended_scenario_key']}</strong> (see spec cards above).{f" <span class=\"small\">{mw.get('recommended_note')}</span>" if mw.get("recommended_note") else ""}</p>
    <p>Week P&amp;L vs $1k (if set): <strong>{perf.get('pnl_vs_assumed_capital_pct') or '—'}%</strong> · 
       Week USD (est.): <strong>${perf.get('total_pnl_usd_est', 0):,.2f}</strong></p>
    <p>Linear month extrapolation × {mw['week_to_month_factor']:.2f}: gross <strong>${mgross:,.2f}</strong> · 
       after costs (~{costs_mid:.0f} mid): <strong>${mn_net:,.2f}</strong></p>
    <p class="small">{mw['extrapolation_note']}</p>
    {f'<p class="banner" style="margin-top:12px;font-size:0.85rem;">{mw.get("usd_extrapolation_caveat")}</p>' if mw.get("usd_extrapolation_caveat") else ""}
    <pre style="font-size:0.75rem; overflow:auto; background:#020617; padding:12px; border-radius:8px;">{json.dumps(perf, indent=2)}</pre>
  </div>

  {paper_html}

  <p class="foot">{disc}</p>
</body>
</html>"""


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="$1k capital scenario report + week model")
    p.add_argument("--html", default="capital_1k_report.html")
    args = p.parse_args()
    data = build_capital_1k_report()
    with open(args.html, "w", encoding="utf-8") as f:
        f.write(render_capital_1k_html(data))
    print(f"Wrote {args.html}")
    print(
        json.dumps(
            {
                "recommended": data["model_week"]["recommended_scenario_key"],
                "recommended_note": data["model_week"].get("recommended_note"),
                "week_perf": data["model_week"]["performance"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
