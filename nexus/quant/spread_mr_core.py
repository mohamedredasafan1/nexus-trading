"""Causal spread MR: z-score entries, optional stop / time exit / correlation gate / portfolio circuit."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def zscore_series(spread: pd.Series, z_lookback: int) -> pd.Series:
    return (spread - spread.rolling(z_lookback).mean()) / spread.rolling(z_lookback).std()


def rolling_return_corr_gate(
    close_a: pd.Series,
    close_b: pd.Series,
    *,
    target_index: pd.Index,
    window: int,
    min_corr: float,
) -> np.ndarray:
    a = close_a.reindex(target_index).astype(float).ffill()
    b = close_b.reindex(target_index).astype(float).ffill()
    ra = a.pct_change()
    rb = b.pct_change()
    c = ra.rolling(int(window), min_periods=max(8, window // 4)).corr(rb)
    return (c >= float(min_corr)).fillna(False).to_numpy()


def simulate_spread_mr(
    spread: pd.Series,
    z: pd.Series,
    *,
    entry_z: float,
    exit_z: float,
    stop_loss_spread: float | None = None,
    max_hold_bars: int | None = None,
    entry_gate: np.ndarray | None = None,
    use_circuit: bool = False,
    usd_scale: float = 1.0,
    capital_usd: float = 1.0,
    max_drawdown_pct: float = 0.15,
    daily_loss_halt_pct: float = 0.05,
    cooldown_bars: int = 24,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """One causal loop: MR + per-trade stop/time + optional entry gate + optional portfolio halts."""
    n = len(spread)
    pos = np.zeros(n, dtype=float)
    pnl_steps = np.zeros(n, dtype=float)
    current = 0.0
    cum = 0.0
    entry_cum = 0.0
    open_bar = -1
    halt_until = -1
    peak_usd = 0.0
    prev_day: object | None = None
    day_start_cum = 0.0
    events: list[dict[str, Any]] = []

    if entry_gate is None:
        gated = np.ones(n, dtype=bool)
    else:
        gated = np.asarray(entry_gate, dtype=bool)
        if len(gated) != n:
            raise ValueError("entry_gate length must match spread")

    for i in range(1, n):
        ts = spread.index[i]
        day = pd.Timestamp(ts).date()
        if day != prev_day:
            prev_day = day
            day_start_cum = cum

        if use_circuit and i < halt_until:
            current = 0.0
            pos[i] = 0.0
            pnl_steps[i] = 0.0
            continue

        zi = float(z.iloc[i]) if not pd.isna(z.iloc[i]) else 0.0
        chg = float(spread.iloc[i] - spread.iloc[i - 1])
        step = 0.0
        new_c = current

        if current != 0.0:
            step_try = current * chg
            cum_try = cum + step_try
            breach_stop = (
                stop_loss_spread is not None
                and (cum_try - entry_cum) <= -float(stop_loss_spread) - 1e-12
            )
            breach_time = max_hold_bars is not None and (i - open_bar) >= int(max_hold_bars)
            mr_exit = abs(zi) < exit_z
            if breach_stop or breach_time or mr_exit:
                step = step_try
                cum = cum_try
                new_c = 0.0
                open_bar = -1
            else:
                step = step_try
                cum = cum_try
                new_c = current
        else:
            if gated[i] and zi > entry_z:
                new_c = -1.0
                step = new_c * chg
                cum += step
                entry_cum = cum
                open_bar = i
            elif gated[i] and zi < -entry_z:
                new_c = 1.0
                step = new_c * chg
                cum += step
                entry_cum = cum
                open_bar = i

        current = new_c
        pos[i] = current
        pnl_steps[i] = step

        if use_circuit:
            eq_usd = cum * usd_scale
            peak_usd = max(peak_usd, eq_usd)
            dd_usd = peak_usd - eq_usd
            breach_dd = dd_usd > capital_usd * max_drawdown_pct
            next_day = i + 1 < n and pd.Timestamp(spread.index[i + 1]).date() != day
            is_utc_day_end = next_day or i == n - 1
            day_pnl_usd = (cum - day_start_cum) * usd_scale
            breach_day = is_utc_day_end and day_pnl_usd < -capital_usd * daily_loss_halt_pct
            if breach_dd or breach_day:
                current = 0.0
                halt_until = i + 1 + cooldown_bars
                events.append(
                    {
                        "bar_index": i,
                        "time": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                        "reason": "max_drawdown_pct" if breach_dd else "daily_loss_pct",
                        "dd_usd": round(dd_usd, 2),
                        "day_pnl_usd": round(day_pnl_usd, 2),
                        "cooldown_until_bar": halt_until,
                    }
                )

    return pos, pnl_steps, events
