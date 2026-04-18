#!/usr/bin/env python3
"""Pair discovery — scan the crypto universe for cointegrated pairs.

Usage:
    python scripts/pair_discovery.py [--universe top50] [--min-corr 0.5] [--max-pvalue 0.05] [--period 18mo] [--output pairs.json]

Scans all combinations of assets in the given universe,
runs cointegration analysis, and outputs ranked pair candidates.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# Pre-defined universes
UNIVERSES = {
    "top10": [
        "BTC", "ETH", "BNB", "SOL", "XRP",
        "ADA", "AVAX", "DOGE", "DOT", "LINK",
    ],
    "top20": [
        "BTC", "ETH", "BNB", "SOL", "XRP",
        "ADA", "AVAX", "DOGE", "DOT", "LINK",
        "MATIC", "UNI", "LTC", "ATOM", "FIL",
        "APT", "ARB", "OP", "NEAR", "INJ",
    ],
    "top50": [
        "BTC", "ETH", "BNB", "SOL", "XRP",
        "ADA", "AVAX", "DOGE", "DOT", "LINK",
        "MATIC", "UNI", "LTC", "ATOM", "FIL",
        "APT", "ARB", "OP", "NEAR", "INJ",
        "TIA", "SEI", "SUI", "RUNE", "FET",
        "AAVE", "MKR", "SNX", "CRV", "PENDLE",
        "DYDX", "GMX", "JUP", "WIF", "BONK",
        "PEPE", "ORDI", "STX", "IMX", "MANTA",
        "TRX", "ETC", "BCH", "FTM", "ALGO",
        "THETA", "GRT", "SAND", "MANA", "AXS",
    ],
    "defi": [
        "UNI", "AAVE", "MKR", "SNX", "CRV",
        "PENDLE", "DYDX", "GMX", "SUSHI", "COMP",
        "YFI", "1INCH", "BAL", "LDO", "RPL",
    ],
    "l1": [
        "ETH", "SOL", "AVAX", "DOT", "ATOM",
        "NEAR", "APT", "SUI", "SEI", "INJ",
        "FTM", "ALGO", "TIA", "HBAR", "ICP",
    ],
    "l2": [
        "ARB", "OP", "MATIC", "MANTA", "IMX",
        "METIS", "STRK", "ZK", "BASE", "SCROLL",
    ],
}


async def run_discovery(
    universe: list[str],
    min_correlation: float,
    max_pvalue: float,
    period: str,
) -> list[dict]:
    """Run cointegration analysis on all pairs in the universe."""
    from nexus.quant.cointegration import find_cointegrated_pairs
    from nexus.data.data_manager import DataManager
    import pandas as pd

    dm = DataManager()

    print(f"\nFetching price data for {len(universe)} assets (period={period})...")
    series_dict: dict[str, pd.Series] = {}

    for symbol in universe:
        try:
            prices = await dm.get_historical_prices(symbol, period=period)
            if prices is not None and len(prices) > 50:
                series_dict[symbol] = prices
                print(f"  {symbol}: {len(prices)} data points")
            else:
                print(f"  {symbol}: insufficient data, skipping")
        except Exception as e:
            print(f"  {symbol}: error ({e}), skipping")

    if len(series_dict) < 2:
        print("\nERROR: Need at least 2 assets with data. Check your data sources.")
        return []

    # Build DataFrame and align on common index
    prices_df = pd.DataFrame(series_dict).dropna()
    n_pairs = len(prices_df.columns) * (len(prices_df.columns) - 1) // 2
    print(f"\nAligned data: {len(prices_df)} bars, {len(prices_df.columns)} assets")
    print(f"Analyzing {n_pairs} pairs...")

    pair_results = find_cointegrated_pairs(
        prices_df,
        p_threshold=max_pvalue,
        min_correlation=min_correlation,
    )

    return [p.to_dict() for p in pair_results]


def print_results(results: list[dict]) -> None:
    """Display discovery results in a formatted table."""
    if not results:
        print("\nNo cointegrated pairs found. Try:")
        print("  - Increasing --max-pvalue (e.g., 0.10)")
        print("  - Decreasing --min-corr (e.g., 0.3)")
        print("  - Using a larger universe (--universe top50)")
        return

    print(f"\n{'='*80}")
    print(f"  Found {len(results)} cointegrated pairs")
    print(f"{'='*80}")
    print(f"{'Pair':<20} {'Grade':>6} {'P-Value':>10} {'Corr':>8} {'Half-Life':>10} {'Hurst':>8}")
    print("-" * 80)

    for r in results[:30]:
        pair_id = r.get("pair_id", f"{r.get('symbol_a', '?')}-{r.get('symbol_b', '?')}")
        grade = r.get("quality_grade", r.get("grade", "?"))
        pvalue = r.get("adf_pvalue", 0)
        corr = r.get("correlation", 0)
        hl = r.get("half_life", 0)
        hurst = r.get("hurst_exponent", r.get("hurst", 0))

        grade_color = {"A": "***", "B": "** ", "C": "*  ", "D": "   ", "F": "   "}.get(grade, "   ")
        print(f"{pair_id:<20} {grade:>3}{grade_color} {pvalue:>10.6f} {corr:>8.4f} {hl:>10.1f} {hurst:>8.4f}")

    if len(results) > 30:
        print(f"  ... and {len(results) - 30} more pairs")


def main() -> None:
    parser = argparse.ArgumentParser(description="NEXUS Pair Discovery Scanner")
    parser.add_argument(
        "--universe",
        default="top20",
        choices=list(UNIVERSES.keys()),
        help="Asset universe to scan (default: top20)",
    )
    parser.add_argument("--custom", nargs="+", help="Custom list of symbols (overrides --universe)")
    parser.add_argument("--min-corr", type=float, default=0.5, help="Minimum correlation (default: 0.5)")
    parser.add_argument("--max-pvalue", type=float, default=0.05, help="Maximum ADF p-value (default: 0.05)")
    parser.add_argument("--period", default="18mo", help="Historical data period (default: 18mo)")
    parser.add_argument("--output", default="", help="Save results to JSON file")
    args = parser.parse_args()

    universe = args.custom if args.custom else UNIVERSES[args.universe]

    print("=" * 60)
    print("  NEXUS Pair Discovery Scanner")
    print("=" * 60)
    print(f"  Universe:   {args.universe if not args.custom else 'custom'} ({len(universe)} assets)")
    print(f"  Min Corr:   {args.min_corr}")
    print(f"  Max P-Value:{args.max_pvalue}")
    print(f"  Period:     {args.period}")

    start = time.time()
    results = asyncio.run(run_discovery(universe, args.min_corr, args.max_pvalue, args.period))
    elapsed = time.time() - start

    print_results(results)
    print(f"\nScan completed in {elapsed:.1f}s")

    if args.output:
        output_path = Path(args.output)
        output_path.write_text(json.dumps(results, indent=2, default=str))
        print(f"Results saved to {output_path}")

    # Summary
    if results:
        a_grade = sum(1 for r in results if r.get("quality_grade") == "A")
        b_grade = sum(1 for r in results if r.get("quality_grade") == "B")
        print(f"\nSummary: {a_grade} A-grade, {b_grade} B-grade pairs ready for trading")
        if a_grade > 0:
            top = results[0]
            print(f"Best pair: {top.get('pair_id', '?')} (Grade {top.get('quality_grade', '?')}, p={top.get('adf_pvalue', 0):.6f})")


if __name__ == "__main__":
    main()
