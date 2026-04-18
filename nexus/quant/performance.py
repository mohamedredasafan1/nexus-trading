"""Performance attribution — Sharpe, Sortino, Calmar, per-pair decomposition, rolling metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class PerformanceReport:
    """Complete performance attribution for a strategy or pair."""
    # Returns
    total_return_pct: float = 0.0
    annualized_return_pct: float = 0.0
    total_pnl_usd: float = 0.0

    # Risk-adjusted metrics
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    information_ratio: float = 0.0
    omega_ratio: float = 0.0

    # Drawdown
    max_drawdown_pct: float = 0.0
    max_drawdown_usd: float = 0.0
    max_drawdown_duration_days: float = 0.0
    recovery_time_days: float = 0.0
    current_drawdown_pct: float = 0.0

    # Trade statistics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_win_usd: float = 0.0
    avg_loss_usd: float = 0.0
    avg_win_pct: float = 0.0
    avg_loss_pct: float = 0.0
    largest_win_usd: float = 0.0
    largest_loss_usd: float = 0.0
    avg_trade_duration_hours: float = 0.0
    avg_bars_held: float = 0.0

    # Distribution
    skewness: float = 0.0
    kurtosis: float = 0.0
    var_95: float = 0.0                    # Value-at-Risk 95%
    cvar_95: float = 0.0                   # Conditional VaR 95%
    tail_ratio: float = 0.0               # 95th percentile / 5th percentile

    # Period
    start_date: str = ""
    end_date: str = ""
    trading_days: int = 0
    bars_per_year: float = 252.0

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v
                for k, v in self.__dict__.items() if not k.startswith("_")}


def compute_sharpe(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    bars_per_year: float = 252.0,
) -> float:
    """Annualized Sharpe ratio."""
    r = returns[~np.isnan(returns)]
    if len(r) < 2:
        return 0.0
    excess = r - risk_free_rate / bars_per_year
    std = np.std(excess, ddof=1)
    if std < 1e-12:
        return 0.0
    return float(np.sqrt(bars_per_year) * np.mean(excess) / std)


def compute_sortino(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    bars_per_year: float = 252.0,
) -> float:
    """Annualized Sortino ratio (downside deviation only)."""
    r = returns[~np.isnan(returns)]
    if len(r) < 2:
        return 0.0
    excess = r - risk_free_rate / bars_per_year
    negative_returns = excess[excess < 0]
    if len(negative_returns) < 1:
        return float("inf") if np.mean(excess) > 0 else 0.0
    downside_std = np.sqrt(np.mean(negative_returns ** 2))
    if downside_std < 1e-12:
        return 0.0
    return float(np.sqrt(bars_per_year) * np.mean(excess) / downside_std)


def compute_calmar(
    returns: np.ndarray,
    bars_per_year: float = 252.0,
) -> float:
    """Calmar ratio: annualized return / max drawdown."""
    r = returns[~np.isnan(returns)]
    if len(r) < 2:
        return 0.0
    cumulative = np.cumsum(r)
    peak = np.maximum.accumulate(cumulative)
    dd = peak - cumulative
    max_dd = np.max(dd)
    if max_dd < 1e-12:
        return float("inf") if np.sum(r) > 0 else 0.0
    ann_return = np.mean(r) * bars_per_year
    return float(ann_return / max_dd)


def compute_omega(
    returns: np.ndarray,
    threshold: float = 0.0,
) -> float:
    """Omega ratio: probability-weighted gains / losses above/below threshold."""
    r = returns[~np.isnan(returns)]
    if len(r) < 2:
        return 1.0
    gains = np.sum(np.maximum(r - threshold, 0))
    losses = np.sum(np.maximum(threshold - r, 0))
    if losses < 1e-12:
        return float("inf") if gains > 0 else 1.0
    return float(gains / losses)


def compute_drawdown_series(equity: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """
    Compute drawdown series from equity curve.
    Returns: (dd_series, max_dd, max_dd_duration_bars, recovery_bars)
    """
    peak = np.maximum.accumulate(equity)
    dd = np.where(peak > 1e-12, (peak - equity) / peak, 0.0)
    max_dd = float(np.max(dd)) if len(dd) > 0 else 0.0

    # Duration of max drawdown period
    max_dd_start = 0
    max_dd_end = 0
    current_start = 0
    current_duration = 0
    max_duration = 0

    for i in range(len(dd)):
        if dd[i] > 1e-12:
            if current_duration == 0:
                current_start = i
            current_duration += 1
        else:
            if current_duration > max_duration:
                max_duration = current_duration
                max_dd_start = current_start
                max_dd_end = i
            current_duration = 0
    if current_duration > max_duration:
        max_duration = current_duration

    # Recovery time: bars from max drawdown point to new high
    max_dd_idx = int(np.argmax(dd)) if len(dd) > 0 else 0
    recovery = 0
    for i in range(max_dd_idx, len(equity)):
        if equity[i] >= peak[max_dd_idx]:
            recovery = i - max_dd_idx
            break

    return dd, max_dd, max_duration, recovery


def compute_var_cvar(
    returns: np.ndarray,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Value-at-Risk and Conditional VaR (Expected Shortfall)."""
    r = returns[~np.isnan(returns)]
    if len(r) < 5:
        return 0.0, 0.0
    alpha = 1 - confidence
    var = float(np.quantile(r, alpha))
    cvar = float(np.mean(r[r <= var])) if np.any(r <= var) else var
    return var, cvar


def compute_tail_ratio(returns: np.ndarray) -> float:
    """Tail ratio: abs(95th percentile) / abs(5th percentile)."""
    r = returns[~np.isnan(returns)]
    if len(r) < 20:
        return 1.0
    p95 = abs(float(np.quantile(r, 0.95)))
    p05 = abs(float(np.quantile(r, 0.05)))
    if p05 < 1e-12:
        return float("inf") if p95 > 0 else 1.0
    return p95 / p05


def compute_rolling_sharpe(
    returns: pd.Series,
    window: int = 30,
    bars_per_year: float = 252.0,
) -> pd.Series:
    """Rolling Sharpe ratio over a window."""
    rolling_mean = returns.rolling(window).mean()
    rolling_std = returns.rolling(window).std()
    return np.sqrt(bars_per_year) * rolling_mean / (rolling_std + 1e-12)


def compute_rolling_sortino(
    returns: pd.Series,
    window: int = 30,
    bars_per_year: float = 252.0,
) -> pd.Series:
    """Rolling Sortino ratio over a window."""
    results = pd.Series(index=returns.index, dtype=float)
    for i in range(window, len(returns)):
        r = returns.iloc[i - window:i].to_numpy()
        results.iloc[i] = compute_sortino(r, bars_per_year=bars_per_year)
    return results


def full_performance_report(
    equity_curve: pd.Series | np.ndarray,
    trades: list[dict] | None = None,
    bars_per_year: float = 252.0,
    initial_capital: float = 1000.0,
) -> PerformanceReport:
    """Generate comprehensive performance report from equity curve and trades."""
    eq = np.asarray(equity_curve, dtype=float)
    if len(eq) < 2:
        return PerformanceReport()

    # Shift equity to start from initial capital
    eq_abs = initial_capital + eq
    returns = np.diff(eq) / (np.maximum(np.abs(eq_abs[:-1]), 1e-6))

    # Core metrics
    sharpe = compute_sharpe(returns, bars_per_year=bars_per_year)
    sortino = compute_sortino(returns, bars_per_year=bars_per_year)
    calmar = compute_calmar(returns, bars_per_year=bars_per_year)
    omega = compute_omega(returns)

    # Drawdown
    dd_series, max_dd, max_dd_dur, recovery = compute_drawdown_series(eq_abs)
    bars_per_day = bars_per_year / 365.25

    # VaR/CVaR
    var_95, cvar_95 = compute_var_cvar(returns)
    tail = compute_tail_ratio(returns)

    # Distribution
    from scipy import stats as scipy_stats
    skew = float(scipy_stats.skew(returns)) if len(returns) > 3 else 0.0
    kurt = float(scipy_stats.kurtosis(returns)) if len(returns) > 3 else 0.0

    # Total return
    total_pnl = float(eq[-1])
    total_return_pct = (total_pnl / initial_capital) * 100 if initial_capital > 0 else 0.0
    ann_return = float(np.mean(returns) * bars_per_year * 100)

    # Trade stats
    total_trades_n = 0
    winning = 0
    losing = 0
    wins_sum = 0.0
    losses_sum = 0.0
    largest_win = 0.0
    largest_loss = 0.0
    total_duration = 0.0

    if trades:
        for t in trades:
            pnl = t.get("pnl", 0.0)
            total_trades_n += 1
            if pnl > 0:
                winning += 1
                wins_sum += pnl
                largest_win = max(largest_win, pnl)
            elif pnl < 0:
                losing += 1
                losses_sum += abs(pnl)
                largest_loss = min(largest_loss, pnl)
            total_duration += t.get("bars_held", 0)

    win_rate = winning / max(1, total_trades_n)
    profit_factor = wins_sum / max(losses_sum, 1e-12)
    avg_win = wins_sum / max(winning, 1) if winning else 0.0
    avg_loss = losses_sum / max(losing, 1) if losing else 0.0

    return PerformanceReport(
        total_return_pct=total_return_pct,
        annualized_return_pct=ann_return,
        total_pnl_usd=total_pnl,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        information_ratio=0.0,
        omega_ratio=omega,
        max_drawdown_pct=max_dd,
        max_drawdown_usd=max_dd * initial_capital,
        max_drawdown_duration_days=max_dd_dur / max(bars_per_day, 0.01),
        recovery_time_days=recovery / max(bars_per_day, 0.01),
        current_drawdown_pct=float(dd_series[-1]) if len(dd_series) > 0 else 0.0,
        total_trades=total_trades_n,
        winning_trades=winning,
        losing_trades=losing,
        win_rate=win_rate,
        profit_factor=profit_factor,
        avg_win_usd=avg_win,
        avg_loss_usd=avg_loss,
        largest_win_usd=largest_win,
        largest_loss_usd=largest_loss,
        avg_bars_held=total_duration / max(total_trades_n, 1),
        skewness=skew,
        kurtosis=kurt,
        var_95=var_95,
        cvar_95=cvar_95,
        tail_ratio=tail,
        trading_days=int(len(eq) / max(bars_per_day, 0.01)),
        bars_per_year=bars_per_year,
    )


def per_pair_attribution(
    pair_pnl_series: dict[str, pd.Series],
    bars_per_year: float = 252.0,
) -> dict[str, dict[str, float]]:
    """Per-pair performance attribution given individual P&L series."""
    result: dict[str, dict[str, float]] = {}
    total_pnl = sum(s.sum() for s in pair_pnl_series.values())

    for pair_id, pnl in pair_pnl_series.items():
        returns = pnl.to_numpy(dtype=float)
        pair_total = float(np.sum(returns))
        result[pair_id] = {
            "total_pnl": pair_total,
            "pnl_contribution_pct": (pair_total / total_pnl * 100) if abs(total_pnl) > 1e-12 else 0.0,
            "sharpe": compute_sharpe(returns, bars_per_year=bars_per_year),
            "sortino": compute_sortino(returns, bars_per_year=bars_per_year),
            "max_drawdown": float(np.max(
                np.maximum.accumulate(np.cumsum(returns)) - np.cumsum(returns)
            )) if len(returns) > 0 else 0.0,
            "volatility": float(np.std(returns, ddof=1) * np.sqrt(bars_per_year)) if len(returns) > 1 else 0.0,
            "avg_daily_pnl": float(np.mean(returns)) if len(returns) > 0 else 0.0,
        }

    return result
