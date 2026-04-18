"""Detailed backtest engine — full spread backtest with trade-by-trade analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class DetailedBacktestResult:
    """Full results from a detailed backtest."""
    total_pnl: float = 0.0
    sharpe: float = 0.0
    sortino: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    trades_count: int = 0
    avg_trade_pnl: float = 0.0
    avg_winner: float = 0.0
    avg_loser: float = 0.0
    profit_factor: float = 0.0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    avg_hold_bars: float = 0.0
    exposure_pct: float = 0.0
    winners: int = 0
    # Series data
    equity_curve: np.ndarray = field(default_factory=lambda: np.array([]))
    equity: Any = field(default=None)  # Alias for compatibility
    pnl_steps: np.ndarray = field(default_factory=lambda: np.array([]))
    trades: list[dict[str, Any]] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    z_score: Any = field(default=None)
    position: Any = field(default=None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_pnl": round(self.total_pnl, 4),
            "sharpe": round(self.sharpe, 4),
            "sortino": round(self.sortino, 4),
            "max_drawdown": round(self.max_drawdown, 4),
            "win_rate": round(self.win_rate, 4),
            "trades_count": self.trades_count,
            "avg_trade_pnl": round(self.avg_trade_pnl, 6),
            "avg_winner": round(self.avg_winner, 6),
            "avg_loser": round(self.avg_loser, 6),
            "profit_factor": round(self.profit_factor, 4),
            "max_consecutive_wins": self.max_consecutive_wins,
            "max_consecutive_losses": self.max_consecutive_losses,
            "avg_hold_bars": round(self.avg_hold_bars, 1),
            "exposure_pct": round(self.exposure_pct, 2),
        }


def run_spread_backtest_detailed(
    spread: pd.Series,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_loss_z: float = 4.0,
    z_lookback: int = 60,
    transaction_cost_bps: float = 2.0,
    commission_pct: float = 0.0005,
    stop_loss_spread: float | None = None,
    max_hold_bars: int | None = None,
) -> DetailedBacktestResult:
    """
    Detailed spread backtest with:
    - Per-trade P&L tracking
    - Equity curve
    - Entry/exit recording
    - Transaction cost modeling
    - Stop-loss logic
    """
    values = spread.to_numpy(dtype=float)
    n = len(values)

    if n < z_lookback + 10:
        return DetailedBacktestResult()

    # Compute rolling z-score
    rolling_mean = pd.Series(values).rolling(z_lookback).mean().to_numpy()
    rolling_std = pd.Series(values).rolling(z_lookback).std().to_numpy()
    z_scores = np.zeros(n, dtype=float)
    for i in range(z_lookback, n):
        if rolling_std[i] > 1e-12:
            z_scores[i] = (values[i] - rolling_mean[i]) / rolling_std[i]

    # Backtest logic
    position = 0.0           # +1 = long spread, -1 = short spread, 0 = flat
    entry_price = 0.0
    entry_bar = 0
    equity = 0.0
    equity_curve = np.zeros(n, dtype=float)
    pnl_steps = np.zeros(n, dtype=float)
    positions = np.zeros(n, dtype=float)
    trades: list[dict[str, Any]] = []
    bars_in_trade = 0

    cost_per_trade = transaction_cost_bps / 10000

    for i in range(z_lookback, n):
        z = z_scores[i]
        prev_pos = position

        # Entry signals
        if position == 0:
            if z > entry_z:
                position = -1.0  # Short spread (expect mean reversion down)
                entry_price = values[i]
                entry_bar = i
                equity -= cost_per_trade * abs(values[i])  # Transaction cost
            elif z < -entry_z:
                position = 1.0   # Long spread (expect mean reversion up)
                entry_price = values[i]
                entry_bar = i
                equity -= cost_per_trade * abs(values[i])

        # Exit signals
        elif position != 0:
            should_close = False
            reason = ""

            if abs(z) < exit_z:
                should_close = True
                reason = "z_reversion"
            elif abs(z) > stop_loss_z:
                should_close = True
                reason = "stop_loss"
            elif position > 0 and z > entry_z:
                should_close = True
                reason = "wrong_direction"
            elif position < 0 and z < -entry_z:
                should_close = True
                reason = "wrong_direction"

            if should_close:
                # Compute trade P&L
                trade_pnl = position * (values[i] - entry_price)
                trade_pnl -= cost_per_trade * abs(values[i])  # Exit cost
                equity += trade_pnl

                trades.append({
                    "entry_bar": entry_bar,
                    "exit_bar": i,
                    "entry_price": entry_price,
                    "exit_price": values[i],
                    "side": "long" if position > 0 else "short",
                    "pnl": trade_pnl,
                    "hold_bars": i - entry_bar,
                    "entry_z": z_scores[entry_bar],
                    "exit_z": z,
                    "exit_reason": reason,
                })

                position = 0.0
                entry_price = 0.0

        # Mark-to-market
        if position != 0:
            mtm = position * (values[i] - entry_price)
            pnl_steps[i] = mtm - (pnl_steps[i - 1] if i > 0 else 0)
            bars_in_trade += 1
        else:
            pnl_steps[i] = 0

        equity_curve[i] = equity + (position * (values[i] - entry_price) if position != 0 else 0)
        positions[i] = position

    # Close any remaining position
    if position != 0:
        trade_pnl = position * (values[-1] - entry_price)
        equity += trade_pnl
        trades.append({
            "entry_bar": entry_bar,
            "exit_bar": n - 1,
            "entry_price": entry_price,
            "exit_price": values[-1],
            "side": "long" if position > 0 else "short",
            "pnl": trade_pnl,
            "hold_bars": n - 1 - entry_bar,
            "entry_z": z_scores[entry_bar],
            "exit_z": z_scores[-1],
            "exit_reason": "end_of_data",
        })

    # Compute metrics
    trade_pnls = np.array([t["pnl"] for t in trades], dtype=float)
    n_trades = len(trades)

    if n_trades == 0:
        return DetailedBacktestResult(equity_curve=equity_curve, pnl_steps=pnl_steps, z_score=z_scores, position=positions)

    winners = trade_pnls[trade_pnls > 0]
    losers = trade_pnls[trade_pnls < 0]
    win_rate = len(winners) / n_trades if n_trades > 0 else 0

    avg_winner = float(np.mean(winners)) if len(winners) > 0 else 0
    avg_loser = float(np.mean(losers)) if len(losers) > 0 else 0
    profit_factor = abs(float(np.sum(winners)) / float(np.sum(losers))) if len(losers) > 0 and np.sum(losers) != 0 else float("inf")

    # Sharpe
    daily_pnl = np.diff(equity_curve[z_lookback:])
    daily_pnl = daily_pnl[daily_pnl != 0]
    if len(daily_pnl) > 1:
        sharpe = float(np.sqrt(252) * np.mean(daily_pnl) / (np.std(daily_pnl) + 1e-12))
        downside = daily_pnl[daily_pnl < 0]
        sortino = float(np.sqrt(252) * np.mean(daily_pnl) / (np.std(downside) + 1e-12)) if len(downside) > 0 else sharpe
    else:
        sharpe = 0.0
        sortino = 0.0

    # Max drawdown
    peak = np.maximum.accumulate(equity_curve[z_lookback:])
    dd = (peak - equity_curve[z_lookback:]) / (np.abs(peak) + 1e-12)
    max_dd = float(np.max(dd)) if len(dd) > 0 else 0

    # Consecutive wins/losses
    max_cons_wins = 0
    max_cons_losses = 0
    current_wins = 0
    current_losses = 0
    for pnl in trade_pnls:
        if pnl > 0:
            current_wins += 1
            current_losses = 0
            max_cons_wins = max(max_cons_wins, current_wins)
        else:
            current_losses += 1
            current_wins = 0
            max_cons_losses = max(max_cons_losses, current_losses)

    hold_bars = [t["hold_bars"] for t in trades]
    avg_hold = float(np.mean(hold_bars)) if hold_bars else 0

    exposure = bars_in_trade / max(n - z_lookback, 1) * 100

    return DetailedBacktestResult(
        total_pnl=float(np.sum(trade_pnls)),
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_dd,
        win_rate=win_rate,
        trades_count=n_trades,
        avg_trade_pnl=float(np.mean(trade_pnls)),
        avg_winner=avg_winner,
        avg_loser=avg_loser,
        profit_factor=profit_factor,
        max_consecutive_wins=max_cons_wins,
        max_consecutive_losses=max_cons_losses,
        avg_hold_bars=avg_hold,
        exposure_pct=exposure,
        equity_curve=equity_curve,
        pnl_steps=pnl_steps,
        trades=trades,
        z_score=z_scores,
        position=positions,
    )


def sharpe_for_interval(
    equity: np.ndarray | pd.Series,
    bars_per_year: float = 252.0,
) -> float:
    """Compute annualized Sharpe from an equity curve."""
    eq = np.asarray(equity, dtype=float)
    rets = np.diff(eq)
    if len(rets) < 2 or np.std(rets) < 1e-12:
        return 0.0
    return float(np.sqrt(bars_per_year) * np.mean(rets) / np.std(rets))


def sortino_for_interval(
    equity: np.ndarray | pd.Series,
    bars_per_year: float = 252.0,
) -> float:
    """Compute annualized Sortino from an equity curve."""
    eq = np.asarray(equity, dtype=float)
    rets = np.diff(eq)
    if len(rets) < 2:
        return 0.0
    downside = rets[rets < 0]
    if len(downside) < 1 or np.std(downside) < 1e-12:
        return sharpe_for_interval(equity, bars_per_year)
    return float(np.sqrt(bars_per_year) * np.mean(rets) / np.std(downside))

