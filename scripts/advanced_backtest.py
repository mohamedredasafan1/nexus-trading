"""Advanced multi-pair backtest suite.

Runs the full battery of tests on discovered pairs:
1. Walk-forward optimization (lookahead-protected param selection)
2. Regime-aware backtest (only trade in mean-reverting regimes)
3. CPCV (Combinatorial Purged Cross-Validation)
4. Monte Carlo stress tests (shuffle, bootstrap, fat-tail)
5. Multi-pair portfolio backtest with correlation-adjusted sizing

Usage:
    python scripts/advanced_backtest.py
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")


def print_section(title: str, width: int = 75) -> None:
    print()
    print("=" * width)
    print(f"  {title}")
    print("=" * width)


def print_subsection(title: str, width: int = 75) -> None:
    print()
    print(f"  --- {title} " + "-" * max(0, width - len(title) - 7))


async def fetch_pair_data(
    symbols: list[tuple[str, str]],
    period: str = "6mo",
    interval: str = "1h",
) -> dict[str, tuple[pd.Series, pd.Series, pd.Series]]:
    """Fetch historical data and compute spreads for all pairs."""
    from nexus.data.data_manager import DataManager
    dm = DataManager()

    pair_data: dict[str, tuple[pd.Series, pd.Series, pd.Series]] = {}

    for sym_a, sym_b in symbols:
        pair_id = f"{sym_a}-{sym_b}"
        print(f"    Fetching {pair_id}...")
        try:
            prices_a, prices_b = await dm.get_pair_prices(sym_a, sym_b, period, interval)
            spread = pd.Series(
                np.log(prices_a.values / prices_b.values),
                index=prices_a.index,
                name=pair_id,
            )
            pair_data[pair_id] = (prices_a, prices_b, spread)
            print(f"    {pair_id}: {len(spread)} bars loaded")
        except Exception as e:
            print(f"    {pair_id}: FAILED - {e}")

    return pair_data


def run_walk_forward(spread: pd.Series, pair_id: str) -> dict:
    """Walk-forward optimization on a single pair."""
    from nexus.quant.walk_forward import walk_forward_optimize

    wf = walk_forward_optimize(
        spread,
        train_window=2000,
        test_window=500,
        entry_z_grid=[1.5, 2.0, 2.5, 3.0],
        exit_z_grid=[0.25, 0.5, 0.75],
        lookback_grid=[30, 60, 90],
    )

    return {
        "pair": pair_id,
        "folds": len(wf.folds),
        "oos_sharpe": wf.oos_sharpe,
        "oos_pnl": wf.oos_pnl,
        "oos_max_dd": wf.oos_max_dd,
        "oos_win_rate": wf.oos_win_rate,
        "oos_trades": wf.oos_trades,
        "is_sharpe_avg": wf.is_sharpe_avg,
        "pct_folds_profitable": wf.pct_folds_profitable,
        "recommended_entry_z": wf.recommended_entry_z,
        "recommended_exit_z": wf.recommended_exit_z,
        "recommended_lookback": wf.recommended_lookback,
    }


def run_regime_backtest(spread: pd.Series, pair_id: str, entry_z: float, exit_z: float) -> dict:
    """Regime-aware backtest on a single pair."""
    from nexus.quant.regime_backtest import run_regime_aware_backtest

    result = run_regime_aware_backtest(
        spread,
        entry_z=entry_z,
        exit_z=exit_z,
        regime_window=120,
        max_half_life=100.0,
    )

    return {
        "pair": pair_id,
        "sharpe": result.sharpe,
        "sortino": result.sortino,
        "max_drawdown": result.max_drawdown,
        "total_pnl": result.total_pnl,
        "trades": result.trades,
        "win_rate": result.win_rate,
        "profit_factor": result.profit_factor,
        "pct_time_mr": result.pct_time_mr,
        "pct_time_trending": result.pct_time_trending,
        "trades_blocked": result.trades_blocked,
        "unfiltered_sharpe": result.unfiltered_sharpe,
        "regime_improvement": result.regime_filter_improvement,
    }


def run_cpcv(spread: pd.Series, pair_id: str, entry_z: float, exit_z: float) -> dict:
    """CPCV analysis on a single pair."""
    from nexus.quant.cpcv import cpcv_backtest

    result = cpcv_backtest(
        spread,
        n_groups=6,
        n_test_groups=2,
        purge_bars=10,
        embargo_bars=5,
        entry_z=entry_z,
        exit_z=exit_z,
        max_paths=50,
    )

    return {
        "pair": pair_id,
        "n_paths_tested": result.n_paths_tested,
        "oos_sharpe_mean": result.oos_sharpe_mean,
        "oos_sharpe_std": result.oos_sharpe_std,
        "oos_sharpe_p5": result.oos_sharpe_p5,
        "oos_sharpe_p95": result.oos_sharpe_p95,
        "pct_positive_sharpe": result.pct_positive_sharpe,
        "pct_profitable": result.pct_profitable,
        "deflated_sharpe_pvalue": result.deflated_sharpe_pvalue,
        "is_significant": result.is_significant,
    }


def run_monte_carlo(spread: pd.Series, pair_id: str, entry_z: float, exit_z: float) -> dict:
    """Full Monte Carlo stress test on a single pair."""
    from nexus.quant.monte_carlo import full_stress_test

    result = full_stress_test(
        spread,
        entry_z=entry_z,
        exit_z=exit_z,
    )

    summary = result["summary"]
    shuffle = result["shuffle_test"]
    bootstrap = result["bootstrap_test"]
    fat_tail = result["fat_tail_test"]

    return {
        "pair": pair_id,
        "original_sharpe": summary["original_sharpe"],
        "shuffle_significant": summary["shuffle_significant"],
        "shuffle_confidence": summary["shuffle_confidence"],
        "bootstrap_prob_profit": summary["bootstrap_prob_profit"],
        "fat_tail_survival": summary["fat_tail_survival"],
        "passes_all_tests": summary["passes_all_tests"],
        "shuffle_sharpe_p95": shuffle["sharpe_p95"],
        "bootstrap_sharpe_p5": bootstrap.get("sharpe_p5", 0),
        "fat_tail_dd_p95": fat_tail.get("stress_dd_p95", 0),
    }


def run_detailed_backtest_full(spread: pd.Series, pair_id: str, entry_z: float, exit_z: float, lookback: int) -> dict:
    """Full detailed backtest with transaction costs."""
    from nexus.quant.backtest_engine import run_detailed_backtest

    result = run_detailed_backtest(
        spread,
        entry_z=entry_z,
        exit_z=exit_z,
        z_lookback=lookback,
        cost_bps=5.0,
        slippage_bps=2.0,
        capital_usd=1000.0,
        position_size_pct=0.02,
    )

    return {
        "pair": pair_id,
        "sharpe": result.sharpe,
        "sortino": result.sortino,
        "calmar": result.calmar,
        "max_drawdown": result.max_drawdown,
        "net_pnl": result.net_pnl,
        "gross_pnl": result.gross_pnl,
        "total_costs": result.total_costs,
        "trades": result.trades,
        "win_rate": result.win_rate,
        "profit_factor": result.profit_factor,
        "avg_hold_bars": result.avg_hold_bars,
        "max_consecutive_losses": result.max_consecutive_losses,
        "tail_ratio": result.tail_ratio,
        "trade_pnls": [t["pnl"] for t in result.trade_log],
    }


async def main() -> None:
    t_start = time.time()

    print_section("NEXUS Advanced Multi-Pair Backtest Suite")
    print("  5 analysis layers per pair:")
    print("    1. Walk-Forward Optimization (lookahead-protected)")
    print("    2. Detailed Backtest (transaction costs + slippage)")
    print("    3. Regime-Aware Backtest (MR-only entries)")
    print("    4. CPCV (Combinatorial Purged Cross-Validation)")
    print("    5. Monte Carlo Stress Tests (shuffle + bootstrap + fat-tail)")
    print()

    # Top pairs from discovery
    pairs = [
        ("DOGE", "INJ"),
        ("AVAX", "INJ"),
        ("BTC", "LINK"),
        ("ETH", "LINK"),
        ("ADA", "INJ"),
    ]

    print_subsection("DATA LOADING")
    pair_data = await fetch_pair_data(pairs, period="6mo", interval="1h")

    if not pair_data:
        print("  No pair data available. Exiting.")
        return

    # ================================================================
    # 1. WALK-FORWARD OPTIMIZATION
    # ================================================================
    print_section("1. WALK-FORWARD OPTIMIZATION")
    wf_results: dict[str, dict] = {}

    for pair_id, (_, _, spread) in pair_data.items():
        print(f"\n  Processing {pair_id} ({len(spread)} bars)...")
        t0 = time.time()
        wf = run_walk_forward(spread, pair_id)
        elapsed = time.time() - t0
        wf_results[pair_id] = wf
        print(f"  {pair_id} done in {elapsed:.1f}s: "
              f"OOS Sharpe={wf['oos_sharpe']:.3f}, "
              f"folds={wf['folds']}, "
              f"profitable={wf['pct_folds_profitable']:.0f}%")

    # Print WF summary table
    print_subsection("Walk-Forward Summary")
    print("  Pair          | Folds | OOS Sharpe | OOS Trades | Folds Profit% | Best Entry/Exit")
    print("  " + "-" * 82)
    for pid, wf in wf_results.items():
        print(f"  {pid:13s} | {wf['folds']:5d} | {wf['oos_sharpe']:10.3f} | {wf['oos_trades']:10d} | "
              f"{wf['pct_folds_profitable']:13.0f}% | z={wf['recommended_entry_z']}/{wf['recommended_exit_z']}")

    # ================================================================
    # 2. DETAILED BACKTEST WITH TRANSACTION COSTS
    # ================================================================
    print_section("2. DETAILED BACKTEST (with costs & slippage)")
    detailed_results: dict[str, dict] = {}

    for pair_id, (_, _, spread) in pair_data.items():
        wf = wf_results[pair_id]
        det = run_detailed_backtest_full(
            spread, pair_id,
            entry_z=wf["recommended_entry_z"],
            exit_z=wf["recommended_exit_z"],
            lookback=wf["recommended_lookback"],
        )
        detailed_results[pair_id] = det

    print("  Pair          | Sharpe | Sortino | Max DD   | Net PnL    | Trades | Win%  | PF     | Tail")
    print("  " + "-" * 95)
    for pid, det in detailed_results.items():
        print(f"  {pid:13s} | {det['sharpe']:6.3f} | {det['sortino']:7.3f} | {det['max_drawdown']:7.4f} | "
              f"${det['net_pnl']:9.2f} | {det['trades']:6d} | {det['win_rate']:4.1%} | {det['profit_factor']:6.3f} | {det['tail_ratio']:4.2f}")

    # ================================================================
    # 3. REGIME-AWARE BACKTEST
    # ================================================================
    print_section("3. REGIME-AWARE BACKTEST (MR-only entries)")
    regime_results: dict[str, dict] = {}

    for pair_id, (_, _, spread) in pair_data.items():
        wf = wf_results[pair_id]
        print(f"  {pair_id}...", end=" ", flush=True)
        t0 = time.time()
        regime = run_regime_backtest(
            spread, pair_id,
            entry_z=wf["recommended_entry_z"],
            exit_z=wf["recommended_exit_z"],
        )
        elapsed = time.time() - t0
        regime_results[pair_id] = regime
        print(f"{elapsed:.1f}s")

    print()
    print("  Pair          | Sharpe | Trades | Blocked | %MR   | %Trend | Unfilt Sharpe | Improvement")
    print("  " + "-" * 93)
    for pid, reg in regime_results.items():
        print(f"  {pid:13s} | {reg['sharpe']:6.3f} | {reg['trades']:6d} | {reg['trades_blocked']:7d} | "
              f"{reg['pct_time_mr']:4.1f}% | {reg['pct_time_trending']:5.1f}% | {reg['unfiltered_sharpe']:13.3f} | {reg['regime_improvement']:+.1f}%")

    # ================================================================
    # 4. CPCV (Combinatorial Purged Cross-Validation)
    # ================================================================
    print_section("4. CPCV (Combinatorial Purged Cross-Validation)")
    cpcv_results: dict[str, dict] = {}

    for pair_id, (_, _, spread) in pair_data.items():
        wf = wf_results[pair_id]
        print(f"  {pair_id}...", end=" ", flush=True)
        t0 = time.time()
        cpcv = run_cpcv(
            spread, pair_id,
            entry_z=wf["recommended_entry_z"],
            exit_z=wf["recommended_exit_z"],
        )
        elapsed = time.time() - t0
        cpcv_results[pair_id] = cpcv
        print(f"{elapsed:.1f}s")

    print()
    print("  Pair          | Paths | OOS Sharpe     | Sharpe P5/P95    | %+Sharpe | DSR p-val | Signif?")
    print("  " + "-" * 93)
    for pid, cp in cpcv_results.items():
        sig = "YES" if cp["is_significant"] else "no"
        print(f"  {pid:13s} | {cp['n_paths_tested']:5d} | {cp['oos_sharpe_mean']:6.3f} +/- {cp['oos_sharpe_std']:5.3f} | "
              f"{cp['oos_sharpe_p5']:+6.3f}/{cp['oos_sharpe_p95']:+6.3f} | {cp['pct_positive_sharpe']:7.1f}% | "
              f"{cp['deflated_sharpe_pvalue']:9.4f} | {sig:>7s}")

    # ================================================================
    # 5. MONTE CARLO STRESS TESTS
    # ================================================================
    print_section("5. MONTE CARLO STRESS TESTS")
    mc_results: dict[str, dict] = {}

    for pair_id, (_, _, spread) in pair_data.items():
        wf = wf_results[pair_id]
        print(f"  {pair_id}...", end=" ", flush=True)
        t0 = time.time()
        mc = run_monte_carlo(
            spread, pair_id,
            entry_z=wf["recommended_entry_z"],
            exit_z=wf["recommended_exit_z"],
        )
        elapsed = time.time() - t0
        mc_results[pair_id] = mc
        print(f"{elapsed:.1f}s")

    print()
    print("  Pair          | Orig Sharpe | Shuffle Sig? | Confidence | Boot Profit% | FatTail Surv% | ALL PASS?")
    print("  " + "-" * 100)
    for pid, mc in mc_results.items():
        all_pass = "YES" if mc["passes_all_tests"] else "no"
        shuffle_sig = "YES" if mc["shuffle_significant"] else "no"
        print(f"  {pid:13s} | {mc['original_sharpe']:11.3f} | {shuffle_sig:>12s} | {mc['shuffle_confidence']:9.1f}% | "
              f"{mc['bootstrap_prob_profit']:12.1f}% | {mc['fat_tail_survival']:13.1f}% | {all_pass:>9s}")

    # ================================================================
    # FINAL COMPOSITE RANKING
    # ================================================================
    print_section("COMPOSITE PAIR RANKING")

    rankings: list[tuple[str, float, dict]] = []
    for pid in pair_data:
        wf = wf_results.get(pid, {})
        det = detailed_results.get(pid, {})
        reg = regime_results.get(pid, {})
        cp = cpcv_results.get(pid, {})
        mc = mc_results.get(pid, {})

        # Composite score: weighted combination of all tests
        score = 0.0

        # Walk-forward OOS Sharpe (25%)
        oos_sr = wf.get("oos_sharpe", 0)
        score += 0.25 * np.clip(oos_sr, -2, 3)

        # Regime-aware Sharpe (20%)
        reg_sr = reg.get("sharpe", 0)
        score += 0.20 * np.clip(reg_sr, -2, 3)

        # CPCV significance (20%)
        if cp.get("is_significant"):
            score += 0.20 * 2.0
        else:
            score += 0.20 * max(-1, cp.get("oos_sharpe_mean", 0))

        # Monte Carlo passes (15%)
        if mc.get("passes_all_tests"):
            score += 0.15 * 3.0
        else:
            mc_partial = 0
            if mc.get("shuffle_significant"):
                mc_partial += 1
            if mc.get("bootstrap_prob_profit", 0) > 60:
                mc_partial += 1
            if mc.get("fat_tail_survival", 0) > 70:
                mc_partial += 1
            score += 0.15 * mc_partial

        # Profit factor (10%)
        pf = det.get("profit_factor", 0)
        score += 0.10 * np.clip(pf, 0, 3)

        # Win rate bonus (10%)
        wr = det.get("win_rate", 0)
        if wr > 0.55:
            score += 0.10 * (wr - 0.5) * 10
        elif wr < 0.40:
            score -= 0.10

        info = {
            "wf_sharpe": oos_sr,
            "regime_sharpe": reg_sr,
            "cpcv_significant": cp.get("is_significant", False),
            "mc_passes": mc.get("passes_all_tests", False),
            "det_pf": pf,
            "det_wr": wr,
            "det_trades": det.get("trades", 0),
        }
        rankings.append((pid, score, info))

    rankings.sort(key=lambda x: x[1], reverse=True)

    print()
    print("  Rank | Pair          | Score  | WF Sharpe | Regime SR | CPCV Sig | MC Pass | PF     | WinRate | Trades")
    print("  " + "-" * 105)
    for i, (pid, score, info) in enumerate(rankings):
        cpcv_sig = "YES" if info["cpcv_significant"] else "no"
        mc_pass = "YES" if info["mc_passes"] else "no"
        print(f"  {i+1:4d} | {pid:13s} | {score:6.3f} | {info['wf_sharpe']:9.3f} | {info['regime_sharpe']:9.3f} | "
              f"{cpcv_sig:>8s} | {mc_pass:>7s} | {info['det_pf']:6.3f} | {info['det_wr']:6.1%} | {info['det_trades']:6d}")

    # Verdict
    print_section("VERDICT")
    tradeable = [r for r in rankings if r[1] > 0.5]
    if tradeable:
        print(f"  {len(tradeable)} pair(s) show potential for paper trading:")
        for pid, score, info in tradeable:
            print(f"    - {pid} (score={score:.3f})")
        print()
        best = tradeable[0]
        print(f"  RECOMMENDED: Start paper trading {best[0]} with:")
        wf = wf_results[best[0]]
        print(f"    entry_z = {wf['recommended_entry_z']}")
        print(f"    exit_z  = {wf['recommended_exit_z']}")
        print(f"    lookback = {wf['recommended_lookback']}")
    else:
        print("  No pairs currently meet all criteria for paper trading.")
        print("  This is expected in strongly trending markets.")
        print("  The regime filter is correctly preventing bad entries.")
        best_pid = rankings[0][0] if rankings else None
        if best_pid:
            print(f"\n  Closest candidate: {best_pid} (score={rankings[0][1]:.3f})")
            print("  Monitor this pair and re-run when market regime shifts.")

    elapsed_total = time.time() - t_start
    print(f"\n  Total runtime: {elapsed_total:.1f}s ({elapsed_total/60:.1f}min)")
    print("=" * 75)


if __name__ == "__main__":
    asyncio.run(main())
