"""Moderate strict = spread MR + per-trade risk + portfolio circuit (single causal sim)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from nexus.quant.backtest_detailed import DetailedBacktestResult
from nexus.quant.spread_mr_core import simulate_spread_mr, zscore_series


def run_spread_backtest_moderate_strict(
    spread: pd.Series,
    *,
    entry_z: float,
    exit_z: float,
    z_lookback: int,
    usd_scale: float,
    capital_usd: float,
    max_drawdown_pct: float = 0.15,
    daily_loss_halt_pct: float = 0.05,
    cooldown_bars: int = 24,
    stop_loss_spread: float | None = None,
    max_hold_bars: int | None = None,
    entry_gate: np.ndarray | None = None,
) -> DetailedBacktestResult:
    z = zscore_series(spread, z_lookback)
    pos, pnl_steps, events = simulate_spread_mr(
        spread,
        z,
        entry_z=entry_z,
        exit_z=exit_z,
        stop_loss_spread=stop_loss_spread,
        max_hold_bars=max_hold_bars,
        entry_gate=entry_gate,
        use_circuit=True,
        usd_scale=usd_scale,
        capital_usd=capital_usd,
        max_drawdown_pct=max_drawdown_pct,
        daily_loss_halt_pct=daily_loss_halt_pct,
        cooldown_bars=cooldown_bars,
    )
    equity = pd.Series(np.cumsum(pnl_steps), index=spread.index)
    pos_series = pd.Series(pos, index=spread.index)
    step_series = pd.Series(pnl_steps, index=spread.index)

    n = len(spread)
    trades: list[dict] = []
    entry_bar = 0
    entry_eq = 0.0
    for i in range(1, n):
        prev_in = pos[i - 1] != 0
        now_in = pos[i] != 0
        if not prev_in and now_in:
            entry_bar = i
            entry_eq = float(equity.iloc[i])
        elif prev_in and not now_in:
            exit_eq = float(equity.iloc[i])
            trades.append(
                {
                    "entry_time": spread.index[entry_bar].isoformat()
                    if hasattr(spread.index[entry_bar], "isoformat")
                    else str(spread.index[entry_bar]),
                    "exit_time": spread.index[i].isoformat()
                    if hasattr(spread.index[i], "isoformat")
                    else str(spread.index[i]),
                    "side": "long_spread" if pos[entry_bar] > 0 else "short_spread",
                    "pnl": exit_eq - entry_eq,
                    "bars_held": i - entry_bar,
                }
            )

    r = pnl_steps[pnl_steps != 0]
    if len(r) < 2:
        sharpe = 0.0
    else:
        sharpe = float(np.sqrt(252) * r.mean() / (r.std() + 1e-12))
    eqv = equity.values.astype(float)
    min_eq = float(np.nanmin(eqv)) if len(eqv) else 0.0
    base = max(1e-6, -min_eq + 0.01)
    w = base + eqv
    peak_w = np.maximum.accumulate(w)
    peak_w = np.maximum(peak_w, 1e-12)
    dd = float(np.max((peak_w - w) / peak_w))
    total_pnl = float(eqv[-1]) if len(eqv) else 0.0
    pnls = [t["pnl"] for t in trades]
    winners = sum(1 for p in pnls if p > 0)
    win_rate = winners / len(pnls) if pnls else 0.0

    return DetailedBacktestResult(
        sharpe=sharpe,
        max_drawdown=dd,
        total_pnl=total_pnl,
        win_rate=win_rate,
        trades_count=len(trades),
        winners=winners,
        equity=equity,
        trades=trades,
        params={
            "entry_z": entry_z,
            "exit_z": exit_z,
            "z_lookback": z_lookback,
            "circuit_breaker": True,
            "max_drawdown_pct": max_drawdown_pct,
            "daily_loss_halt_pct": daily_loss_halt_pct,
            "daily_loss_eval": "utc_day_end",
            "cooldown_bars": cooldown_bars,
            "circuit_events": events,
            "circuit_event_count": len(events),
            "stop_loss_spread": stop_loss_spread,
            "max_hold_bars": max_hold_bars,
            "entry_gate_used": entry_gate is not None,
        },
        z_score=z,
        position=pos_series,
        pnl_steps=step_series,
    )
