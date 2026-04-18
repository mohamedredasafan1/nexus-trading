"""Backtest engine — vectorized spread backtesting with full metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    """Result from a spread backtest."""
    sharpe: float = 0.0
    max_drawdown: float = 0.0
    pnl: float = 0.0
    trades: int = 0
    win_rate: float = 0.0
    calmar: float = 0.0
    avg_return: float = 0.0
    sortino: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sharpe": round(self.sharpe, 4),
            "sortino": round(self.sortino, 4),
            "calmar": round(self.calmar, 4),
            "max_drawdown": round(self.max_drawdown, 4),
            "pnl": round(self.pnl, 6),
            "trades": self.trades,
            "win_rate": round(self.win_rate, 4),
            "avg_return": round(self.avg_return, 6),
        }


def run_spread_backtest(
    spread: pd.Series,
    *,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    z_lookback: int = 60,
    stop_loss_z: float = 5.0,
) -> BacktestResult:
    """
    Vectorized z-score threshold backtest on spread series.
    Returns basic metrics. Use run_spread_backtest_detailed for trade-level analysis.
    """
    if len(spread) < z_lookback + 10:
        return BacktestResult()

    z = (spread - spread.rolling(z_lookback).mean()) / spread.rolling(z_lookback).std()
    pos = np.zeros(len(spread))
    current = 0.0
    rets: list[float] = []
    trade_pnls: list[float] = []
    trade_entry_eq = 0.0
    equity = 0.0

    for i in range(1, len(spread)):
        zi = z.iloc[i] if not pd.isna(z.iloc[i]) else 0.0
        chg = spread.iloc[i] - spread.iloc[i - 1]
        prev_pos = current

        # Entry
        if current == 0 and zi > entry_z:
            current = -1.0
        elif current == 0 and zi < -entry_z:
            current = 1.0
        # Exit
        elif current != 0 and abs(zi) < exit_z:
            current = 0.0
        # Stop-loss
        elif current != 0 and abs(zi) > stop_loss_z:
            current = 0.0

        pos[i] = current
        step_ret = current * chg
        rets.append(step_ret)
        equity += step_ret

        # Track trades
        if prev_pos == 0 and current != 0:
            trade_entry_eq = equity
        elif prev_pos != 0 and current == 0:
            trade_pnls.append(equity - trade_entry_eq)

    if not rets:
        return BacktestResult()

    r = np.asarray(rets, dtype=float)
    non_zero = r[r != 0]

    # Sharpe
    sharpe = float(np.sqrt(252) * r.mean() / (r.std() + 1e-12))

    # Sortino
    downside = r[r < 0]
    sortino = float(np.sqrt(252) * r.mean() / (np.std(downside) + 1e-12)) if len(downside) > 0 else sharpe

    # Max drawdown
    eq_curve = np.cumsum(r)
    peak = np.maximum.accumulate(eq_curve)
    dd = float(np.max(peak - eq_curve) / (np.max(np.abs(peak)) + 1e-12))

    # Total P&L
    total_pnl = float(eq_curve[-1])

    # Trade stats
    n_trades = len(trade_pnls)
    wins = sum(1 for p in trade_pnls if p > 0)
    win_rate = wins / n_trades if n_trades > 0 else 0.0

    # Calmar
    annual_return = float(r.mean() * 252)
    calmar = annual_return / (dd + 1e-12) if dd > 0 else 0.0

    return BacktestResult(
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        max_drawdown=dd,
        pnl=total_pnl,
        trades=n_trades,
        win_rate=win_rate,
        avg_return=float(r.mean()),
    )


def run_multi_pair_backtest(
    spreads: dict[str, pd.Series],
    *,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    z_lookback: int = 60,
    capital_per_pair: float = 1.0,
) -> dict[str, Any]:
    """Run backtest on multiple pairs and aggregate results."""
    pair_results: dict[str, BacktestResult] = {}
    total_equity = np.zeros(1)

    for pair_id, spread in spreads.items():
        result = run_spread_backtest(
            spread, entry_z=entry_z, exit_z=exit_z, z_lookback=z_lookback,
        )
        pair_results[pair_id] = result

    # Aggregate
    total_pnl = sum(r.pnl for r in pair_results.values())
    avg_sharpe = np.mean([r.sharpe for r in pair_results.values()]) if pair_results else 0
    max_dd = max((r.max_drawdown for r in pair_results.values()), default=0)
    total_trades = sum(r.trades for r in pair_results.values())
    avg_wr = np.mean([r.win_rate for r in pair_results.values()]) if pair_results else 0

    return {
        "pair_results": {pid: r.to_dict() for pid, r in pair_results.items()},
        "aggregate": {
            "total_pnl": round(total_pnl, 4),
            "avg_sharpe": round(float(avg_sharpe), 4),
            "max_drawdown": round(max_dd, 4),
            "total_trades": total_trades,
            "avg_win_rate": round(float(avg_wr), 4),
            "pairs_tested": len(pair_results),
        },
    }


# ── Enhanced Backtest with Transaction Costs ─────────────────────────────────

@dataclass
class DetailedBacktestResult(BacktestResult):
    """Extended backtest result with trade-level detail."""
    gross_pnl: float = 0.0
    net_pnl: float = 0.0
    total_costs: float = 0.0
    total_slippage: float = 0.0
    avg_hold_bars: float = 0.0
    max_consecutive_losses: int = 0
    profit_factor: float = 0.0
    tail_ratio: float = 0.0
    equity_curve: list[float] = field(default_factory=list)
    trade_log: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        base = super().to_dict()
        base.update({
            "gross_pnl": round(self.gross_pnl, 6),
            "net_pnl": round(self.net_pnl, 6),
            "total_costs": round(self.total_costs, 6),
            "total_slippage": round(self.total_slippage, 6),
            "avg_hold_bars": round(self.avg_hold_bars, 1),
            "max_consecutive_losses": self.max_consecutive_losses,
            "profit_factor": round(self.profit_factor, 4),
            "tail_ratio": round(self.tail_ratio, 4),
        })
        return base


def run_detailed_backtest(
    spread: pd.Series,
    *,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_loss_z: float = 5.0,
    z_lookback: int = 60,
    cost_bps: float = 5.0,
    slippage_bps: float = 2.0,
    capital_usd: float = 1000.0,
    position_size_pct: float = 0.02,
) -> DetailedBacktestResult:
    """
    Full backtest with transaction costs, slippage, and trade-level PnL.

    Args:
        spread: Spread time series
        entry_z: Z-score entry threshold
        exit_z: Z-score exit threshold
        stop_loss_z: Stop-loss z-score
        z_lookback: Rolling window for z-score
        cost_bps: Round-trip transaction cost in basis points
        slippage_bps: Slippage estimate in basis points
        capital_usd: Starting capital
        position_size_pct: Position size as % of capital per trade
    """
    if len(spread) < z_lookback + 10:
        return DetailedBacktestResult()

    z = (spread - spread.rolling(z_lookback).mean()) / spread.rolling(z_lookback).std()

    position = 0.0
    equity = capital_usd
    equity_curve: list[float] = [equity]
    trade_log: list[dict[str, Any]] = []
    total_costs = 0.0
    total_slippage = 0.0
    trade_entry_idx = 0
    trade_entry_price = 0.0
    trade_entry_equity = equity

    for i in range(1, len(spread)):
        zi = z.iloc[i] if not pd.isna(z.iloc[i]) else 0.0
        chg = spread.iloc[i] - spread.iloc[i - 1]
        prev_pos = position

        # Entry
        if position == 0:
            if zi > entry_z:
                position = -1.0
            elif zi < -entry_z:
                position = 1.0

            if position != 0:
                # Transaction cost
                trade_size = capital_usd * position_size_pct
                cost = trade_size * cost_bps / 10000
                slip = trade_size * slippage_bps / 10000
                equity -= cost + slip
                total_costs += cost
                total_slippage += slip
                trade_entry_idx = i
                trade_entry_price = spread.iloc[i]
                trade_entry_equity = equity

        # Exit
        elif position != 0:
            # Mark-to-market
            step_ret = position * chg * (capital_usd * position_size_pct)
            equity += step_ret

            if abs(zi) < exit_z or abs(zi) > stop_loss_z:
                # Exit costs
                trade_size = capital_usd * position_size_pct
                cost = trade_size * cost_bps / 10000
                slip = trade_size * slippage_bps / 10000
                equity -= cost + slip
                total_costs += cost
                total_slippage += slip

                trade_pnl = equity - trade_entry_equity
                trade_log.append({
                    "entry_bar": trade_entry_idx,
                    "exit_bar": i,
                    "hold_bars": i - trade_entry_idx,
                    "direction": "long" if position > 0 else "short",
                    "entry_z": float(z.iloc[trade_entry_idx]) if not pd.isna(z.iloc[trade_entry_idx]) else 0,
                    "exit_z": float(zi),
                    "pnl": round(trade_pnl, 6),
                    "exit_reason": "stop_loss" if abs(zi) > stop_loss_z else "take_profit",
                })
                position = 0.0

        equity_curve.append(equity)

    # Compute metrics
    returns = np.diff(equity_curve)
    if len(returns) == 0:
        return DetailedBacktestResult()

    # Sharpe
    sharpe = float(np.sqrt(252) * returns.mean() / (returns.std() + 1e-12))

    # Sortino
    downside = returns[returns < 0]
    sortino = float(np.sqrt(252) * returns.mean() / (np.std(downside) + 1e-12)) if len(downside) > 0 else sharpe

    # Max drawdown
    eq_arr = np.array(equity_curve)
    peak = np.maximum.accumulate(eq_arr)
    dd_arr = (peak - eq_arr) / (peak + 1e-12)
    max_dd = float(np.max(dd_arr))

    # Trade stats
    n_trades = len(trade_log)
    wins = [t["pnl"] for t in trade_log if t["pnl"] > 0]
    losses = [t["pnl"] for t in trade_log if t["pnl"] <= 0]
    win_rate = len(wins) / n_trades if n_trades > 0 else 0

    # Profit factor
    gross_wins = sum(wins)
    gross_losses = abs(sum(losses))
    profit_factor = gross_wins / (gross_losses + 1e-12)

    # Max consecutive losses
    max_consec_loss = 0
    consec = 0
    for t in trade_log:
        if t["pnl"] <= 0:
            consec += 1
            max_consec_loss = max(max_consec_loss, consec)
        else:
            consec = 0

    # Avg hold time
    avg_hold = np.mean([t["hold_bars"] for t in trade_log]) if trade_log else 0

    # Tail ratio (95th percentile gain / 5th percentile loss)
    if len(returns) > 20:
        p95 = np.percentile(returns, 95)
        p5 = abs(np.percentile(returns, 5))
        tail_ratio = float(p95 / (p5 + 1e-12))
    else:
        tail_ratio = 0.0

    # Calmar
    annual_ret = float(returns.mean() * 252)
    calmar = annual_ret / (max_dd + 1e-12)

    return DetailedBacktestResult(
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        max_drawdown=max_dd,
        pnl=equity - capital_usd,
        trades=n_trades,
        win_rate=win_rate,
        avg_return=float(returns.mean()),
        gross_pnl=equity - capital_usd + total_costs + total_slippage,
        net_pnl=equity - capital_usd,
        total_costs=total_costs,
        total_slippage=total_slippage,
        avg_hold_bars=float(avg_hold),
        max_consecutive_losses=max_consec_loss,
        profit_factor=profit_factor,
        tail_ratio=tail_ratio,
        equity_curve=equity_curve,
        trade_log=trade_log,
    )


def analyze_equity_curve(equity_curve: list[float]) -> dict[str, Any]:
    """Analyze an equity curve for quality metrics."""
    if len(equity_curve) < 10:
        return {"insufficient_data": True}

    eq = np.array(equity_curve)
    returns = np.diff(eq) / (eq[:-1] + 1e-12)

    peak = np.maximum.accumulate(eq)
    drawdowns = (peak - eq) / (peak + 1e-12)

    return {
        "final_equity": round(float(eq[-1]), 2),
        "total_return_pct": round(float((eq[-1] / eq[0] - 1) * 100), 2),
        "max_drawdown_pct": round(float(np.max(drawdowns) * 100), 2),
        "sharpe": round(float(np.sqrt(252) * returns.mean() / (returns.std() + 1e-12)), 4),
        "avg_daily_return_pct": round(float(returns.mean() * 100), 4),
        "positive_days_pct": round(float(np.mean(returns > 0) * 100), 1),
        "best_day_pct": round(float(np.max(returns) * 100), 4),
        "worst_day_pct": round(float(np.min(returns) * 100), 4),
        "skewness": round(float(pd.Series(returns).skew()), 4),
        "kurtosis": round(float(pd.Series(returns).kurtosis()), 4),
    }
