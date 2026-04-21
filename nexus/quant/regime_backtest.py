"""Regime-aware backtest engine.

Enhances the base backtest with a rolling regime detector that
suppresses entries during trending regimes and only allows trades
during mean-reverting regimes. Uses:

1. Rolling Hurst exponent (H < 0.45 = mean-reverting, H > 0.55 = trending)
2. Rolling Variance Ratio (VR < 0.85 = mean-reverting)
3. Rolling ADF p-value (p < 0.1 = stationary/mean-reverting)
4. Spread half-life filter (only trade when half-life < max_half_life)

This prevents the strategy from bleeding during trending periods,
which is the #1 failure mode for stat-arb strategies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


@dataclass(slots=True)
class RegimeBacktestResult:
    """Result from regime-aware backtest."""
    sharpe: float = 0.0
    sortino: float = 0.0
    calmar: float = 0.0
    max_drawdown: float = 0.0
    total_pnl: float = 0.0
    trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_hold_bars: float = 0.0
    max_consecutive_losses: int = 0
    # Regime stats
    pct_time_mr: float = 0.0
    pct_time_trending: float = 0.0
    pct_time_neutral: float = 0.0
    trades_in_mr: int = 0
    trades_blocked: int = 0
    # Equity
    equity_curve: list[float] = field(default_factory=list)
    regime_series: list[str] = field(default_factory=list)
    trade_log: list[dict[str, Any]] = field(default_factory=list)
    # Comparison
    unfiltered_sharpe: float = 0.0
    unfiltered_trades: int = 0
    regime_filter_improvement: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sharpe": round(self.sharpe, 4),
            "sortino": round(self.sortino, 4),
            "calmar": round(self.calmar, 4),
            "max_drawdown": round(self.max_drawdown, 4),
            "total_pnl": round(self.total_pnl, 6),
            "trades": self.trades,
            "win_rate": round(self.win_rate, 4),
            "profit_factor": round(self.profit_factor, 4),
            "avg_hold_bars": round(self.avg_hold_bars, 1),
            "max_consecutive_losses": self.max_consecutive_losses,
            "pct_time_mr": round(self.pct_time_mr, 1),
            "pct_time_trending": round(self.pct_time_trending, 1),
            "trades_in_mr": self.trades_in_mr,
            "trades_blocked": self.trades_blocked,
            "unfiltered_sharpe": round(self.unfiltered_sharpe, 4),
            "regime_filter_improvement": round(self.regime_filter_improvement, 1),
        }


def _rolling_hurst(series: np.ndarray, window: int) -> np.ndarray:
    """Compute rolling Hurst exponent using R/S analysis."""
    n = len(series)
    hurst = np.full(n, 0.5)

    for i in range(window, n):
        segment = series[i - window:i]
        returns = np.diff(segment)
        if len(returns) < 20 or np.std(returns) < 1e-12:
            continue

        max_k = min(len(returns) // 2, 50)
        if max_k < 4:
            continue

        log_rs = []
        log_n = []
        for k in range(4, max_k + 1, 2):
            subseries = [returns[j:j + k] for j in range(0, len(returns) - k + 1, k)]
            rs_values = []
            for sub in subseries:
                if len(sub) < 2:
                    continue
                mean_sub = np.mean(sub)
                deviations = np.cumsum(sub - mean_sub)
                r = np.max(deviations) - np.min(deviations)
                s = np.std(sub, ddof=1)
                if s > 1e-12:
                    rs_values.append(r / s)
            if rs_values:
                log_rs.append(np.log(np.mean(rs_values)))
                log_n.append(np.log(k))

        if len(log_rs) > 2:
            coeffs = np.polyfit(log_n, log_rs, 1)
            hurst[i] = np.clip(coeffs[0], 0.0, 1.0)

    return hurst


def _rolling_variance_ratio(series: np.ndarray, window: int, q: int = 5) -> np.ndarray:
    """Compute rolling variance ratio VR(q)."""
    n = len(series)
    vr = np.ones(n)

    for i in range(window, n):
        segment = series[i - window:i]
        returns = np.diff(segment)
        if len(returns) < q * 2:
            continue

        var_1 = np.var(returns, ddof=1)
        if var_1 < 1e-14:
            continue

        returns_q = np.array([
            segment[j] - segment[j - q]
            for j in range(q, len(segment))
        ])
        var_q = np.var(returns_q, ddof=1)
        vr[i] = var_q / (q * var_1 + 1e-14)

    return vr


def _rolling_adf_pvalue(
    series: np.ndarray,
    window: int,
    step: int = 10,
) -> np.ndarray:
    """Compute rolling ADF p-value (expensive, so computed at intervals)."""
    n = len(series)
    pvalues = np.ones(n)
    last_pval = 1.0

    for i in range(window, n, step):
        segment = series[i - window:i]
        try:
            result = adfuller(segment, maxlag=int(np.sqrt(window)), autolag="AIC")
            last_pval = float(result[1])
        except Exception:
            pass
        pvalues[i:min(i + step, n)] = last_pval

    return pvalues


def _compute_half_life(series: np.ndarray) -> float:
    """Compute half-life of mean reversion via OLS on lagged spread."""
    if len(series) < 20:
        return float("inf")

    lag = series[:-1]
    diff = np.diff(series)
    x_mean = np.mean(lag)
    y_mean = np.mean(diff)
    beta = np.sum((lag - x_mean) * (diff - y_mean)) / (np.sum((lag - x_mean) ** 2) + 1e-12)

    if beta >= 0:
        return float("inf")
    return -np.log(2) / beta


def classify_regime(
    hurst: float,
    vr: float,
    adf_pval: float,
    *,
    hurst_mr_thresh: float = 0.48,
    hurst_trend_thresh: float = 0.55,
    vr_mr_thresh: float = 0.92,
    adf_mr_thresh: float = 0.15,
) -> str:
    """Classify regime based on weighted voting of multiple indicators.

    Scoring (max 6 MR points):
      Hurst < thresh      → +2 MR  (strong signal)
      Hurst 0.48-0.50     → +1 MR  (weak mean-reversion lean)
      VR < thresh          → +1.5 MR
      ADF p < thresh       → +1.5 MR  (stationarity confirmed)
    Need >= 2.5 for MR (was 3 — too strict for crypto spreads).
    """
    mr_score = 0.0
    trend_score = 0.0

    # Hurst: strongest single indicator
    if hurst < hurst_mr_thresh:
        mr_score += 2.0
    elif hurst < 0.50:
        mr_score += 1.0
    elif hurst > hurst_trend_thresh:
        trend_score += 2.0
    elif hurst > 0.52:
        trend_score += 1.0

    # Variance ratio: mean-reversion = VR < 1
    if vr < vr_mr_thresh:
        mr_score += 1.5
    elif vr > 1.15:
        trend_score += 1.5

    # ADF: stationarity test
    if adf_pval < adf_mr_thresh:
        mr_score += 1.5
    elif adf_pval < 0.25:
        mr_score += 0.5

    if mr_score >= 2.5:
        return "MEAN_REVERTING"
    elif trend_score >= 2.5:
        return "TRENDING"
    return "NEUTRAL"


def run_regime_aware_backtest(
    spread: pd.Series,
    *,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_loss_z: float = 4.0,
    z_lookback: int = 60,
    regime_window: int = 120,
    max_half_life: float = 100.0,
    hurst_mr_thresh: float = 0.48,
    hurst_trend_thresh: float = 0.55,
    cost_bps: float = 5.0,
    capital_usd: float = 1000.0,
    position_size_pct: float = 0.02,
) -> RegimeBacktestResult:
    """Run backtest that only enters during mean-reverting regimes.

    Process:
    1. Compute rolling regime indicators (Hurst, VR, ADF)
    2. Classify each bar as MEAN_REVERTING / TRENDING / NEUTRAL
    3. Only allow new entries during MEAN_REVERTING regime
    4. Exits always allowed (don't hold losers just because regime changed)
    """
    values = spread.to_numpy(dtype=float)
    n = len(values)

    if n < regime_window + z_lookback + 20:
        return RegimeBacktestResult()

    # Pre-compute regime indicators
    hurst_arr = _rolling_hurst(values, regime_window)
    vr_arr = _rolling_variance_ratio(values, regime_window)
    adf_arr = _rolling_adf_pvalue(values, regime_window, step=10)

    # Classify regimes
    regimes: list[str] = []
    for i in range(n):
        if i < regime_window:
            regimes.append("NEUTRAL")
        else:
            regimes.append(classify_regime(
                hurst_arr[i], vr_arr[i], adf_arr[i],
                hurst_mr_thresh=hurst_mr_thresh,
                hurst_trend_thresh=hurst_trend_thresh,
            ))

    # Z-score
    roll_mean = spread.rolling(z_lookback).mean().to_numpy()
    roll_std = spread.rolling(z_lookback).std().to_numpy()
    z = np.where(roll_std > 1e-12, (values - roll_mean) / roll_std, 0.0)

    # Backtest with regime filter
    position = 0.0
    equity = capital_usd
    equity_curve: list[float] = [equity]
    trade_log: list[dict[str, Any]] = []
    trades_blocked = 0
    trade_entry_idx = 0
    trade_entry_eq = equity

    for i in range(1, n):
        zi = z[i] if not np.isnan(z[i]) else 0.0
        chg = values[i] - values[i - 1]
        prev_pos = position
        regime = regimes[i]

        # Entry — ONLY in mean-reverting regime
        if position == 0:
            should_enter_long = zi < -entry_z
            should_enter_short = zi > entry_z

            if should_enter_long or should_enter_short:
                if regime == "MEAN_REVERTING":
                    # Check half-life
                    local_hl = _compute_half_life(
                        values[max(0, i - regime_window):i]
                    )
                    if local_hl < max_half_life:
                        position = 1.0 if should_enter_long else -1.0
                        trade_size = capital_usd * position_size_pct
                        cost = trade_size * cost_bps / 10000
                        equity -= cost
                        trade_entry_idx = i
                        trade_entry_eq = equity
                    else:
                        trades_blocked += 1
                else:
                    trades_blocked += 1

        # Exit — always allowed
        elif position != 0:
            step_ret = position * chg * (capital_usd * position_size_pct)
            equity += step_ret

            if abs(zi) < exit_z or abs(zi) > stop_loss_z:
                trade_size = capital_usd * position_size_pct
                cost = trade_size * cost_bps / 10000
                equity -= cost

                trade_pnl = equity - trade_entry_eq
                trade_log.append({
                    "entry_bar": trade_entry_idx,
                    "exit_bar": i,
                    "hold_bars": i - trade_entry_idx,
                    "direction": "long" if position > 0 else "short",
                    "entry_z": float(z[trade_entry_idx]),
                    "exit_z": float(zi),
                    "pnl": round(trade_pnl, 6),
                    "regime_at_entry": regimes[trade_entry_idx],
                    "exit_reason": "stop_loss" if abs(zi) > stop_loss_z else "take_profit",
                })
                position = 0.0

        equity_curve.append(equity)

    # Compute metrics
    returns = np.diff(equity_curve)
    if len(returns) == 0 or np.std(returns) < 1e-12:
        return RegimeBacktestResult(
            regime_series=regimes,
            trades_blocked=trades_blocked,
        )

    sharpe = float(np.sqrt(252) * np.mean(returns) / (np.std(returns) + 1e-12))

    downside = returns[returns < 0]
    sortino = float(np.sqrt(252) * np.mean(returns) / (np.std(downside) + 1e-12)) if len(downside) > 0 else sharpe

    eq_arr = np.array(equity_curve)
    peak = np.maximum.accumulate(eq_arr)
    dd = (peak - eq_arr) / (peak + 1e-12)
    max_dd = float(np.max(dd))

    calmar = float(np.mean(returns) * 252 / (max_dd + 1e-12))

    n_trades = len(trade_log)
    wins = [t["pnl"] for t in trade_log if t["pnl"] > 0]
    losses = [t["pnl"] for t in trade_log if t["pnl"] <= 0]
    win_rate = len(wins) / n_trades if n_trades > 0 else 0.0
    profit_factor = sum(wins) / (abs(sum(losses)) + 1e-12) if losses else float("inf")
    avg_hold = float(np.mean([t["hold_bars"] for t in trade_log])) if trade_log else 0.0

    max_consec_loss = 0
    consec = 0
    for t in trade_log:
        if t["pnl"] <= 0:
            consec += 1
            max_consec_loss = max(max_consec_loss, consec)
        else:
            consec = 0

    regime_counts = {"MEAN_REVERTING": 0, "TRENDING": 0, "NEUTRAL": 0}
    for r in regimes:
        regime_counts[r] = regime_counts.get(r, 0) + 1

    total_bars = len(regimes)
    pct_mr = regime_counts["MEAN_REVERTING"] / total_bars * 100
    pct_tr = regime_counts["TRENDING"] / total_bars * 100
    pct_ne = regime_counts["NEUTRAL"] / total_bars * 100

    # Run unfiltered backtest for comparison
    from nexus.quant.backtest_engine import run_spread_backtest
    unfiltered = run_spread_backtest(spread, entry_z=entry_z, exit_z=exit_z, z_lookback=z_lookback)

    improvement = 0.0
    if abs(unfiltered.sharpe) > 1e-6:
        improvement = (sharpe - unfiltered.sharpe) / abs(unfiltered.sharpe) * 100

    return RegimeBacktestResult(
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        max_drawdown=max_dd,
        total_pnl=equity - capital_usd,
        trades=n_trades,
        win_rate=win_rate,
        profit_factor=profit_factor,
        avg_hold_bars=avg_hold,
        max_consecutive_losses=max_consec_loss,
        pct_time_mr=pct_mr,
        pct_time_trending=pct_tr,
        pct_time_neutral=pct_ne,
        trades_in_mr=n_trades,
        trades_blocked=trades_blocked,
        equity_curve=equity_curve,
        regime_series=regimes,
        trade_log=trade_log,
        unfiltered_sharpe=unfiltered.sharpe,
        unfiltered_trades=unfiltered.trades,
        regime_filter_improvement=improvement,
    )
