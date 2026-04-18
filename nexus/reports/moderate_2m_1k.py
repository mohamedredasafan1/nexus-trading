"""CLI: last ~60 days, moderate profile (z>1.75), $1k × spread-leverage USD view, full logs + opportunity scan."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import webbrowser
from pathlib import Path

from nexus.reports.paper_session import build_paper_session_report, render_paper_session_html


def _json_safe(obj: object) -> object:
    import math

    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
    return obj


def main() -> None:
    p = argparse.ArgumentParser(
        description="Moderate 2-month-style report: BTC/ETH spread MR, $1k capital mapping, opportunities table"
    )
    p.add_argument("--html", default="moderate_2m_1k_report.html", help="output HTML path")
    p.add_argument("--a", default="BTC-USD", dest="sym_a", help="yfinance symbol A")
    p.add_argument("--b", default="ETH-USD", dest="sym_b", help="yfinance symbol B")
    p.add_argument("--log", default="", help="optional path to write full simulation log (.log)")
    p.add_argument(
        "--opportunities-csv",
        default="",
        help="optional path to write every bar with |z|≥entry (full scan)",
    )
    p.add_argument(
        "--open",
        action="store_true",
        help="open the HTML in your default browser after writing",
    )
    args = p.parse_args()

    try:
        data = build_paper_session_report(symbol_a=args.sym_a, symbol_b=args.sym_b, preset="2m")
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2) from e

    with open(args.html, "w", encoding="utf-8") as f:
        f.write(render_paper_session_html(data))
    out_path = Path(args.html).resolve()
    print(f"Wrote {out_path}")
    if args.open:
        opened = webbrowser.open(out_path.as_uri())
        if not opened:
            print("Browser did not open; use one of:", file=sys.stderr)
            print(f'  PowerShell:  Invoke-Item "{out_path}"', file=sys.stderr)
            print(f'  CMD:         start "" "{out_path}"', file=sys.stderr)
    else:
        print(f'Open in browser (PowerShell):  Invoke-Item "{out_path}"')
        print(f'  or rerun with --open   (CMD: start "" "{out_path}")')

    if args.log:
        with open(args.log, "w", encoding="utf-8") as f:
            f.write("\n".join(data.get("activity_log") or []))
        print(f"Wrote {args.log}")

    if args.opportunities_csv:
        opps = data.get("opportunities") or []
        with open(args.opportunities_csv, "w", newline="", encoding="utf-8") as f:
            if opps:
                w = csv.DictWriter(f, fieldnames=list(opps[0].keys()))
                w.writeheader()
                w.writerows(opps)
        print(f"Wrote {args.opportunities_csv} ({len(opps)} rows)")

    out = {
        "performance": data["performance"],
        "opportunities_summary": data.get("opportunities_summary"),
        "scenario_meta": data.get("scenario_meta"),
        "income_streams_four": data.get("income_streams_four"),
        "trades": len(data.get("recent_trades") or []),
    }
    print(json.dumps(_json_safe(out), indent=2))


if __name__ == "__main__":
    main()
