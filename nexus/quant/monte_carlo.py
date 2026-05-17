"""Monte Carlo stress testing — strategy robustness validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Any

from nexus.quant.backtest_engine import run_spread_backtest, BacktestResult


@dataclass(slots=True)
class MonteCarloResult:
    """Results from Monte Carlo stress testing."""
    trials: int = 0
    # Sharpe distribution
    sharpe_mean: float = 0.0
    sharpe_std: float = 0.0
    sharpe_p5: float = 0.0
    sharpe_p25: float = 0.0
    sharpe_p50: float = 0.0
    sharpe_p75: float = 0.0
    sharpe_p95: float = 0.0
    # P&L distribution
    pnl_mean: float = 0.0
    pnl_std: float = 0.0
    pnl_p5: float = 0.0
    pnl_p50: float = 0.0
    pnl_p95: float = 0.0
    # Drawdown distribution
    dd_mean: float = 0.0
    dd_p95: float = 0.0
    # Survival
    survival_rate: float = 0.0            # % of trials with positive Sharpe
    ruin_rate: float = 0.0                # % of trials with >50% drawdown
    original_sharpe: float = 0.0
    original_pnl: float = 0.0
    # Confidence
    sharpe_significant: bool = False      # original Sharpe > 95th percentile of shuffled
    confidence_pct: float = 0.0           # percentile of original in shuffled distribution

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import fields
        return {f.name: round(getattr(self, f.name), 4) if isinstance(getattr(self, f.name), float) else getattr(self, f.name)
                for f in fields(self)}


def monte_carlo_shuffle(
    spread: pd.Series,
    *,
    trials: int = 500,
    seed: int = 42,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
) -> MonteCarloResult:
    """
    Shuffle-based Monte Carlo: randomize the order of spread changes
    to test if the strategy edge is real or luck.
    If original Sharpe > 95% of shuffled Sharpes → edge is likely real.
    """
    rng = np.random.default_rng(seed)
    values = spread.to_numpy(dtype=float)
    changes = np.diff(values)

    # Original backtest
    original = run_spread_backtest(spread, entry_z=entry_z, exit_z=exit_z)

    sharpes: list[float] = []
    pnls: list[float] = []
    dds: list[float] = []

    for _ in range(trials):
        shuffled_changes = rng.permutation(changes)
        shuffled_prices = np.concatenate([[values[0]], values[0] + np.cumsum(shuffled_changes)])
        perm = pd.Series(shuffled_prices, index=spread.index[:len(shuffled_prices)])

        try:
            res = run_spread_backtest(perm, entry_z=entry_z, exit_z=exit_z)
            sharpes.append(res.sharpe)
            pnls.append(res.pnl)
            dds.append(res.max_drawdown)
        except Exception:
            sharpes.append(0.0)
            pnls.append(0.0)
            dds.append(0.0)

    s_arr = np.array(sharpes, dtype=float)
    p_arr = np.array(pnls, dtype=float)
    d_arr = np.array(dds, dtype=float)

    # Where does original fall in the shuffled distribution?
    confidence = float(np.mean(s_arr < original.sharpe) * 100)

    return MonteCarloResult(
        trials=trials,
        sharpe_mean=float(np.mean(s_arr)),
        sharpe_std=float(np.std(s_arr)),
        sharpe_p5=float(np.percentile(s_arr, 5)),
        sharpe_p25=float(np.percentile(s_arr, 25)),
        sharpe_p50=float(np.percentile(s_arr, 50)),
        sharpe_p75=float(np.percentile(s_arr, 75)),
        sharpe_p95=float(np.percentile(s_arr, 95)),
        pnl_mean=float(np.mean(p_arr)),
        pnl_std=float(np.std(p_arr)),
        pnl_p5=float(np.percentile(p_arr, 5)),
        pnl_p50=float(np.percentile(p_arr, 50)),
        pnl_p95=float(np.percentile(p_arr, 95)),
        dd_mean=float(np.mean(d_arr)),
        dd_p95=float(np.percentile(d_arr, 95)),
        survival_rate=float(np.mean(s_arr > 0) * 100),
        ruin_rate=float(np.mean(d_arr > 0.5) * 100),
        original_sharpe=original.sharpe,
        original_pnl=original.pnl,
        sharpe_significant=confidence > 95,
        confidence_pct=confidence,
    )


def monte_carlo_bootstrap(
    trade_pnls: list[float],
    *,
    trials: int = 1000,
    trade_count: int | None = None,
    seed: int = 42,
    initial_capital: float = 1000.0,
) -> dict[str, Any]:
    """
    Bootstrap Monte Carlo: resample trades with replacement
    to build confidence intervals for strategy performance.
    """
    rng = np.random.default_rng(seed)
    pnls = np.array(trade_pnls, dtype=float)
    n_trades = trade_count or len(pnls)

    if len(pnls) < 3:
        return {"error": "Need at least 3 trades for bootstrap"}

    final_equities: list[float] = []
    max_drawdowns: list[float] = []
    sharpes: list[float] = []

    for _ in range(trials):
        sampled = rng.choice(pnls, size=n_trades, replace=True)
        equity_curve = np.cumsum(sampled)
        final_eq = float(initial_capital + equity_curve[-1])
        final_equities.append(final_eq)

        # Max drawdown
        peak = np.maximum.accumulate(initial_capital + equity_curve)
        dd = (peak - (initial_capital + equity_curve)) / (peak + 1e-12)
        max_drawdowns.append(float(np.max(dd)))

        # Sharpe (daily-ish)
        if np.std(sampled) > 1e-12:
            sharpes.append(float(np.sqrt(252) * np.mean(sampled) / np.std(sampled)))
        else:
            sharpes.append(0.0)

    eq_arr = np.array(final_equities)
    dd_arr = np.array(max_drawdowns)
    sh_arr = np.array(sharpes)

    return {
        "trials": trials,
        "n_trades_sampled": n_trades,
        "equity_mean": float(np.mean(eq_arr)),
        "equity_p5": float(np.percentile(eq_arr, 5)),
        "equity_p25": float(np.percentile(eq_arr, 25)),
        "equity_p50": float(np.percentile(eq_arr, 50)),
        "equity_p75": float(np.percentile(eq_arr, 75)),
        "equity_p95": float(np.percentile(eq_arr, 95)),
        "prob_profit": float(np.mean(eq_arr > initial_capital) * 100),
        "prob_ruin_50pct": float(np.mean(eq_arr < initial_capital * 0.5) * 100),
        "max_dd_mean": float(np.mean(dd_arr)),
        "max_dd_p95": float(np.percentile(dd_arr, 95)),
        "sharpe_mean": float(np.mean(sh_arr)),
        "sharpe_p5": float(np.percentile(sh_arr, 5)),
        "sharpe_p95": float(np.percentile(sh_arr, 95)),
    }


def monte_carlo_fat_tail(
    spread: pd.Series,
    *,
    trials: int = 200,
    tail_multiplier: float = 3.0,
    tail_probability: float = 0.05,
    seed: int = 42,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
) -> dict[str, Any]:
    """
    Fat-tail Monte Carlo: inject extreme moves at random points
    to test strategy resilience to black swan events.
    """
    rng = np.random.default_rng(seed)
    values = spread.to_numpy(dtype=float)
    changes = np.diff(values)
    std = np.std(changes)

    original = run_spread_backtest(spread, entry_z=entry_z, exit_z=exit_z)

    sharpes: list[float] = []
    pnls: list[float] = []
    dds: list[float] = []

    for _ in range(trials):
        modified = changes.copy()
        # Inject fat tails at random positions
        n_injections = max(1, int(len(modified) * tail_probability))
        injection_indices = rng.choice(len(modified), size=n_injections, replace=False)
        for idx in injection_indices:
            direction = rng.choice([-1, 1])
            modified[idx] += direction * std * tail_multiplier

        prices = np.concatenate([[values[0]], values[0] + np.cumsum(modified)])
        perm = pd.Series(prices, index=spread.index[:len(prices)])

        try:
            res = run_spread_backtest(perm, entry_z=entry_z, exit_z=exit_z)
            sharpes.append(res.sharpe)
            pnls.append(res.pnl)
            dds.append(res.max_drawdown)
        except Exception:
            sharpes.append(0.0)
            pnls.append(0.0)
            dds.append(1.0)

    s_arr = np.array(sharpes)
    p_arr = np.array(pnls)
    d_arr = np.array(dds)

    return {
        "type": "fat_tail",
        "trials": trials,
        "tail_multiplier": tail_multiplier,
        "tail_probability": tail_probability,
        "original_sharpe": original.sharpe,
        "original_pnl": original.pnl,
        "stress_sharpe_mean": float(np.mean(s_arr)),
        "stress_sharpe_p5": float(np.percentile(s_arr, 5)),
        "stress_pnl_mean": float(np.mean(p_arr)),
        "stress_pnl_p5": float(np.percentile(p_arr, 5)),
        "stress_dd_mean": float(np.mean(d_arr)),
        "stress_dd_p95": float(np.percentile(d_arr, 95)),
        "survival_rate": float(np.mean(s_arr > 0) * 100),
        "sharpe_degradation_pct": float((1 - np.mean(s_arr) / (original.sharpe + 1e-12)) * 100),
    }


def full_stress_test(
    spread: pd.Series,
    *,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all Monte Carlo tests and return combined results."""
    shuffle = monte_carlo_shuffle(
        spread, trials=300, seed=seed, entry_z=entry_z, exit_z=exit_z
    )

    original = run_spread_backtest(spread, entry_z=entry_z, exit_z=exit_z)

    # Build trade P&L list for bootstrap
    # Simple: compute per-trade P&L from equity changes during active positions
    z = (spread - spread.rolling(60).mean()) / spread.rolling(60).std()
    pos = np.zeros(len(spread))
    current = 0.0
    trade_pnls_list: list[float] = []
    trade_entry_eq = 0.0
    equity = 0.0

    for i in range(1, len(spread)):
        zi = z.iloc[i] if not pd.isna(z.iloc[i]) else 0.0
        chg = spread.iloc[i] - spread.iloc[i - 1]
        prev_pos = current
        if current == 0 and zi > entry_z:
            current = -1.0
        elif current == 0 and zi < -entry_z:
            current = 1.0
        elif current != 0 and abs(zi) < exit_z:
            current = 0.0
        equity += current * chg
        if prev_pos == 0 and current != 0:
            trade_entry_eq = equity
        elif prev_pos != 0 and current == 0:
            trade_pnls_list.append(equity - trade_entry_eq)

    bootstrap = monte_carlo_bootstrap(
        trade_pnls_list if trade_pnls_list else [0.0],
        trials=500, seed=seed,
    )

    fat_tail = monte_carlo_fat_tail(
        spread, trials=200, seed=seed, entry_z=entry_z, exit_z=exit_z
    )

    return {
        "shuffle_test": shuffle.to_dict(),
        "bootstrap_test": bootstrap,
        "fat_tail_test": fat_tail,
        "summary": {
            "original_sharpe": original.sharpe,
            "shuffle_significant": shuffle.sharpe_significant,
            "shuffle_confidence": shuffle.confidence_pct,
            "bootstrap_prob_profit": bootstrap.get("prob_profit", 0),
            "fat_tail_survival": fat_tail.get("survival_rate", 0),
            "passes_all_tests": (
                shuffle.sharpe_significant
                and bootstrap.get("prob_profit", 0) > 60
                and fat_tail.get("survival_rate", 0) > 70
            ),
        },
    }
