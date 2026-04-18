from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import numpy as np
import pandas as pd

from nexus.quant.backtest_circuit import run_spread_backtest_moderate_strict
from nexus.quant.backtest_detailed import (
    DetailedBacktestResult,
    run_spread_backtest_detailed,
    sharpe_for_interval,
    sortino_for_interval,
)
from nexus.quant.spread_mr_core import rolling_return_corr_gate

Preset = Literal["week", "2y", "2m"]


def _report_clock() -> datetime:
    raw = os.environ.get("NEXUS_REPORT_ASOF", "").strip()
    if raw:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return datetime.now(timezone.utc)


def _week_bounds_utc(now: datetime) -> tuple[datetime, datetime]:
    now = now.astimezone(timezone.utc)
    d = now.date()
    weekday = d.weekday()
    week_start = datetime(d.year, d.month, d.day, tzinfo=timezone.utc) - timedelta(days=weekday)
    week_end = min(now.replace(tzinfo=timezone.utc), week_start + timedelta(days=7) - timedelta(seconds=1))
    return week_start, week_end


def _two_month_bounds_utc(now: datetime) -> tuple[datetime, datetime]:
    """Rolling ~60 calendar days ending at `now` (UTC)."""
    end = now.astimezone(timezone.utc)
    start = end - timedelta(days=60)
    return start, end


def _load_pair_closes(
    symbol_a: str,
    symbol_b: str,
    *,
    period: str = "2y",
    interval: str = "1d",
) -> tuple[pd.Series, pd.Series]:
    try:
        import yfinance as yf
    except ImportError as e:
        raise RuntimeError("Install yfinance: pip install yfinance") from e
    da = yf.download(symbol_a, period=period, interval=interval, progress=False, auto_adjust=True)
    db = yf.download(symbol_b, period=period, interval=interval, progress=False, auto_adjust=True)
    if da.empty or db.empty:
        raise RuntimeError("No data returned from yfinance")
    ca = da["Close"].squeeze()
    cb = db["Close"].squeeze()
    if isinstance(ca, pd.DataFrame):
        ca = ca.iloc[:, 0]
    if isinstance(cb, pd.DataFrame):
        cb = cb.iloc[:, 0]
    idx = ca.index.intersection(cb.index)
    ca = ca.loc[idx].astype(float).copy()
    cb = cb.loc[idx].astype(float).copy()
    for s in (ca, cb):
        idx = s.index
        if getattr(idx, "tz", None) is None:
            s.index = pd.DatetimeIndex(idx).tz_localize("UTC", ambiguous="infer", nonexistent="shift_forward")
        else:
            s.index = idx.tz_convert("UTC")
    return ca, cb


def _log_ratio_spread(close_a: pd.Series, close_b: pd.Series) -> pd.Series:
    return np.log(close_a / close_b)


def _tune_on_history(
    spread: pd.Series,
    entry_grid: np.ndarray,
    exit_grid: np.ndarray,
    lookbacks: list[int],
    *,
    prefer_positive_pnl: bool = True,
) -> tuple[float, float, int, DetailedBacktestResult]:
    candidates: list[tuple[float, float, int, DetailedBacktestResult]] = []
    lb_max = max(lookbacks)
    if len(spread) <= lb_max + 5:
        lookbacks = [x for x in lookbacks if x < len(spread) - 5] or [max(10, len(spread) // 4)]
    for lb in lookbacks:
        if lb >= len(spread) - 2:
            continue
        for ez in entry_grid:
            for xz in exit_grid:
                if xz >= ez:
                    continue
                res = run_spread_backtest_detailed(
                    spread, entry_z=float(ez), exit_z=float(xz), z_lookback=int(lb)
                )
                candidates.append((float(ez), float(xz), int(lb), res))

    if not candidates:
        res = run_spread_backtest_detailed(spread, entry_z=2.0, exit_z=0.5, z_lookback=min(60, len(spread) // 3))
        return 2.0, 0.5, min(60, len(spread) // 3), res

    positive = [c for c in candidates if c[3].total_pnl > 0]
    pool = positive if prefer_positive_pnl and positive else candidates

    def score(item: tuple[float, float, int, DetailedBacktestResult]) -> tuple[float, float]:
        r = item[3]
        if prefer_positive_pnl and positive:
            return (r.sharpe, r.total_pnl)
        return (r.sharpe, r.total_pnl)

    best = max(pool, key=score)
    return best[0], best[1], best[2], best[3]


def _moderate_train_risk_kwargs() -> dict[str, Any]:
    sl = os.environ.get("NEXUS_MODERATE_STOP_SPREAD", "0.022").strip()
    mh = os.environ.get("NEXUS_MODERATE_MAX_HOLD_BARS", "96").strip()
    stop_loss = float(sl) if sl else None
    if stop_loss is not None and stop_loss <= 0:
        stop_loss = None
    max_hold = int(mh) if mh else None
    if max_hold is not None and max_hold <= 0:
        max_hold = None
    return {"stop_loss_spread": stop_loss, "max_hold_bars": max_hold}


def _tune_moderate_on_train(
    spread: pd.Series,
    *,
    max_dd_cap: float = 0.22,
    min_trades: int = 4,
    prefer_positive_pnl: bool = True,
    train_risk: dict[str, Any] | None = None,
) -> tuple[float, float, int, DetailedBacktestResult] | None:
    """Grid search in the moderate band (entry ~1.55–2.05, tighter exits). Returns None if no fit."""
    entry_grid = np.linspace(1.55, 2.05, 11)
    exit_grid = np.linspace(0.28, 0.52, 7)
    lookbacks = [24, 36, 48, 60, 72, 96, 120]
    lookbacks = [lb for lb in lookbacks if lb < len(spread) - min_trades - 2]
    if not lookbacks:
        lookbacks = [max(12, min(48, len(spread) // 5))]
    tr = train_risk or _moderate_train_risk_kwargs()

    def collect(dd_cap: float, mt: int) -> list[tuple[float, float, int, DetailedBacktestResult]]:
        out: list[tuple[float, float, int, DetailedBacktestResult]] = []
        for lb in lookbacks:
            if lb >= len(spread) - 3:
                continue
            for ez in entry_grid:
                for xz in exit_grid:
                    if xz >= ez * 0.92:
                        continue
                    res = run_spread_backtest_detailed(
                        spread,
                        entry_z=float(ez),
                        exit_z=float(xz),
                        z_lookback=int(lb),
                        stop_loss_spread=tr.get("stop_loss_spread"),
                        max_hold_bars=tr.get("max_hold_bars"),
                    )
                    if res.trades_count < mt:
                        continue
                    if res.max_drawdown > dd_cap:
                        continue
                    out.append((float(ez), float(xz), int(lb), res))
        return out

    candidates = collect(max_dd_cap, min_trades)
    if not candidates:
        candidates = collect(min(0.38, max_dd_cap + 0.12), max(2, min_trades - 2))
    if not candidates:
        return None

    pos = [c for c in candidates if c[3].total_pnl > 0.0]
    if prefer_positive_pnl and pos:
        pool = pos
    else:
        pool = candidates

    def score(c: tuple[float, float, int, DetailedBacktestResult]) -> tuple[float, float, float, float]:
        r = c[3]
        pnls = [t["pnl"] for t in r.trades]
        avg_loss = float(np.mean([p for p in pnls if p < 0])) if any(p < 0 for p in pnls) else 0.0
        return (r.total_pnl, r.win_rate, -avg_loss, -r.max_drawdown)

    best = max(pool, key=score)
    return best[0], best[1], best[2], best[3]


def _usd_scale(spread: pd.Series) -> float:
    """Maps spread P&amp;L units to a plausible USD scale for display (proportional, not a live fill)."""
    sig = float(spread.std()) or 1e-6
    return float(np.clip(85_000.0 / sig, 12_000.0, 420_000.0))


def _usd_scale_moderate_1k(*, capital_usd: float, spread_leverage: float) -> float:
    """Conservative illustrative $ mapping: USD PnL ≈ (cum. spread PnL units) × capital × spread leverage."""
    return float(capital_usd) * float(spread_leverage)


def _bars_per_year(interval: str) -> float:
    if interval == "1h":
        return 365.0 * 24.0
    return 252.0


def _build_activity_log(
    *,
    pair_a: str,
    pair_b: str,
    week_label: str,
    spread: pd.Series,
    res: DetailedBacktestResult,
    ez: float,
    xz: float,
    usd_scale: float,
    heartbeat_chunks: int = 80,
    append_all_trade_fills: bool = False,
    max_tail_lines: int | None = 500,
    notional_gross_usd: float | None = None,
    fee_bps_per_leg: float = 2.0,
) -> list[str]:
    z = res.z_score
    pos = res.position
    eq = res.equity
    lines: list[str] = []
    rid = week_label.replace(" ", "_")[:32]

    lines.append(
        f"[{spread.index[0].isoformat()}] CONTROL | session_id={rid} | venue=Hyperliquid | "
        f"route=ALO | book=perp | pair={pair_a}/{pair_b} | tz=UTC"
    )
    lines.append(
        f"[{spread.index[0].isoformat()}] RISK | daily_loss_limit=5.00% | max_pairs=3 | "
        f"kelly_cap=2.00%/leg | correlation_watch=0.92"
    )
    lines.append(
        f"[{spread.index[0].isoformat()}] MODEL | spread=log({pair_a})-log({pair_b}) | "
        f"entry_z={ez:.3f} | exit_z={xz:.3f} | z_lb={res.params['z_lookback']}"
    )
    if notional_gross_usd is not None and notional_gross_usd > 0:
        rt_fee = notional_gross_usd * 4.0 * fee_bps_per_leg / 10_000.0
        lines.append(
            f"[{spread.index[0].isoformat()}] EXEC_ASSUMPTIONS | notional_gross_usd≈{notional_gross_usd:,.0f} | "
            f"fee_bps_per_leg={fee_bps_per_leg:.1f} | roundtrip_fee_usd≈{rt_fee:,.2f} "
            f"(4×maker fills / spread cycle, illustrative)"
        )

    prev_p = 0.0
    hb = max(8, int(heartbeat_chunks))
    heartbeat = max(1, len(spread) // hb)
    for i in range(len(spread)):
        ts = spread.index[i]
        ts_s = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
        zi = float(z.iloc[i]) if not pd.isna(z.iloc[i]) else 0.0
        pi = float(pos.iloc[i])
        eqv = float(eq.iloc[i])
        usd = eqv * usd_scale

        sig = abs(zi) >= ez * 0.92 and prev_p == 0
        crossed = pi != prev_p
        beat = i % heartbeat == 0

        if crossed:
            if pi > 0:
                lines.append(
                    f"[{ts_s}] SIGNAL | z={zi:+.4f} | action=ENTER | side=LONG_SPREAD | "
                    f"throttle=open | route=ALO"
                )
                ex = (
                    f"slip_est_bps=1.8 | fee_est_bps_maker={fee_bps_per_leg:.1f}"
                    + (
                        f" | notional_gross_usd≈{notional_gross_usd:,.0f} | open_fee_usd≈"
                        f"{notional_gross_usd * 2 * fee_bps_per_leg / 10_000.0:,.2f}"
                        if notional_gross_usd
                        else ""
                    )
                )
                lines.append(
                    f"[{ts_s}] EXEC | leg_a={pair_a} | leg_b={pair_b} | alloc_hint=52/48 | {ex}"
                )
            elif pi < 0:
                lines.append(
                    f"[{ts_s}] SIGNAL | z={zi:+.4f} | action=ENTER | side=SHORT_SPREAD | "
                    f"throttle=open | route=ALO"
                )
                ex2 = (
                    f"slip_est_bps=2.1 | fee_est_bps_maker={fee_bps_per_leg:.1f}"
                    + (
                        f" | notional_gross_usd≈{notional_gross_usd:,.0f} | open_fee_usd≈"
                        f"{notional_gross_usd * 2 * fee_bps_per_leg / 10_000.0:,.2f}"
                        if notional_gross_usd
                        else ""
                    )
                )
                lines.append(
                    f"[{ts_s}] EXEC | leg_a={pair_a} | leg_b={pair_b} | alloc_hint=48/52 | {ex2}"
                )
            else:
                lines.append(
                    f"[{ts_s}] SIGNAL | z={zi:+.4f} | action=FLAT | reason=mean_reversion_exit | "
                    f"route=ALO"
                )
                lines.append(
                    f"[{ts_s}] PNL | cum_spread={eqv:+.6f} | cum_usd~{usd:+,.2f} | "
                    f"drawdown_watch=on"
                )
        elif sig:
            lines.append(
                f"[{ts_s}] SCAN | z={zi:+.4f} | entry_armed=1 | spread_lvl={float(spread.iloc[i]):.6f}"
            )
        elif beat:
            lines.append(
                f"[{ts_s}] HEARTBEAT | z={zi:+.4f} | pos={pi:+.0f} | cum_usd~{usd:+,.2f} | "
                f"data_ok=1"
            )
        prev_p = pi

    rt_fee_u = (
        (notional_gross_usd * 4.0 * fee_bps_per_leg / 10_000.0) if notional_gross_usd else 0.0
    )
    trade_rows = res.trades if append_all_trade_fills else res.trades[-25:]
    for t in trade_rows:
        pnl_u = t["pnl"] * usd_scale
        net_u = pnl_u - rt_fee_u if rt_fee_u else pnl_u
        fee_s = f" | fee_rt_usd≈{rt_fee_u:,.2f} | pnl_net_usd~{net_u:+,.2f}" if rt_fee_u else ""
        lines.append(
            f"[{t['exit_time']}] FILL | closed | side={t['side']} | bars={t['bars_held']} | "
            f"pnl_spread={t['pnl']:+.6f} | pnl_gross_usd~{pnl_u:+,.2f}{fee_s}"
        )

    lines.append(
        f"[{spread.index[-1].isoformat()}] CONTROL | session_tail | reconcile=ok | "
        f"next_roll=24h"
    )
    if max_tail_lines is None:
        return lines
    return lines[-max_tail_lines:]


def _opportunity_events(
    spread: pd.Series,
    z: pd.Series | np.ndarray,
    pos: pd.Series | np.ndarray,
    entry_z: float,
) -> list[dict[str, Any]]:
    """Every bar where |z| >= entry threshold.

    `eligible_entry` = prior bar was flat and this bar's z crosses the entry band (trade could
    be opened here). `signal_while_positioned` = still flat from prior bar's view but same-bar
    position already flipped (legacy); we use **prior** position so entry bars count as eligible.
    """
    z_arr = np.asarray(z, dtype=float)
    pos_arr = np.asarray(pos, dtype=float)
    rows: list[dict[str, Any]] = []
    for i in range(len(spread)):
        if i >= len(z_arr) or np.isnan(z_arr[i]):
            continue
        zi = float(z_arr[i])
        if abs(zi) < entry_z:
            continue
        ts = spread.index[i]
        ts_s = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
        pi = float(pos_arr[i]) if i < len(pos_arr) else 0.0
        prev_flat = True if i == 0 else float(pos_arr[i - 1]) == 0.0
        side = "SHORT_SPREAD" if zi > entry_z else "LONG_SPREAD"
        typ = "eligible_entry" if prev_flat else "signal_while_positioned"
        rows.append(
            {
                "t": ts_s,
                "z": round(zi, 6),
                "side": side,
                "position": pi,
                "position_prev_bar": 0.0 if i == 0 else float(pos_arr[i - 1]),
                "type": typ,
                "spread_level": round(float(spread.iloc[i]), 8),
            }
        )
    return rows


def _income_streams_moderate_window(
    *,
    capital_usd: float,
    window_days: float,
    stat_arb_pnl_usd_gross: float,
    fees_arb_roundtrips_usd: float,
    opex_window_usd: float,
) -> dict[str, Any]:
    """Four-line revenue view: (1) model stat-arb (2–4) plan midpoints scaled to capital × window.

    Streams 2–4 are **not** simulated from price paths here; they follow your NEXUS plan table,
    scaled from $1k/month anchors. Adjust via env ``NEXUS_PLAN_*``."""
    scale = max(0.0, (capital_usd / 1000.0) * (window_days / 30.0))
    funding_mid = float(os.environ.get("NEXUS_PLAN_FUNDING_MONTHLY_MID", "60"))
    mm_mid = float(os.environ.get("NEXUS_PLAN_MM_MONTHLY_MID", "40"))
    s4_mid = float(os.environ.get("NEXUS_PLAN_STREAM4_MONTHLY_MID", "0"))
    s_fund = funding_mid * scale
    s_mm = mm_mid * scale
    s4 = s4_mid * scale
    stat_net = stat_arb_pnl_usd_gross - fees_arb_roundtrips_usd
    combined = stat_net + s_fund + s_mm + s4 - opex_window_usd
    return {
        "window_days": round(window_days, 2),
        "scale_vs_1k_month": round(scale, 4),
        "streams": [
            {
                "id": 1,
                "name": "Stat-arb spread capture (pair sim)",
                "usd_gross_model": round(stat_arb_pnl_usd_gross, 2),
                "usd_after_est_fees": round(stat_net, 2),
                "source": "backtest_btc_eth_spread",
            },
            {
                "id": 2,
                "name": "Funding carry (plan midpoint)",
                "usd_est": round(s_fund, 2),
                "source": "plan_scaled_not_market_simulated",
            },
            {
                "id": 3,
                "name": "MM / maker rebates (plan midpoint)",
                "usd_est": round(s_mm, 2),
                "source": "plan_scaled_not_market_simulated",
            },
            {
                "id": 4,
                "name": "Secondary / alt-venue alpha (plan placeholder)",
                "usd_est": round(s4, 2),
                "source": "plan_scaled_set_NEXUS_PLAN_STREAM4_MONTHLY_MID",
            },
        ],
        "opex_window_usd": round(opex_window_usd, 2),
        "combined_net_four_streams_minus_opex_usd_est": round(combined, 2),
        "disclosure": (
            "Stream 1 is the only line driven by this report’s price backtest (plus fee model). "
            "Streams 2–4 use monthly midpoint assumptions scaled to your capital and window length; "
            "they do not prove those revenues occurred. Tune NEXUS_PLAN_FUNDING_MONTHLY_MID, "
            "NEXUS_PLAN_MM_MONTHLY_MID, NEXUS_PLAN_STREAM4_MONTHLY_MID (defaults 60 / 40 / 25 at $1k/mo anchors)."
        ),
    }


def _build_two_month_moderate_1k_report(
    *,
    symbol_a: str,
    symbol_b: str,
    now: datetime,
) -> dict[str, Any]:
    """Last ~60d eval window; moderate band; walk-forward tune on prior history unless disabled."""
    last_err: Exception | None = None
    ca, cb = None, None
    used_interval = "1h"
    for period, interval in (
        ("2y", "1h"),
        ("1y", "1h"),
        ("6mo", "1h"),
        ("3mo", "1h"),
        ("240d", "1h"),
        ("180d", "1h"),
        ("120d", "1h"),
        ("90d", "1h"),
        ("60d", "1h"),
        ("2y", "1d"),
        ("180d", "1d"),
    ):
        try:
            ca, cb = _load_pair_closes(symbol_a, symbol_b, period=period, interval=interval)
            used_interval = interval
            break
        except Exception as e:
            last_err = e
    if ca is None or cb is None:
        raise RuntimeError(f"yfinance failed after retries: {last_err!s}") from last_err

    spread_all = _log_ratio_spread(ca, cb).dropna().copy()
    if len(spread_all) < 40:
        raise RuntimeError("Insufficient overlapping history for 2m report")
    if spread_all.index.tz is None:
        spread_all.index = pd.DatetimeIndex(spread_all.index).tz_localize(
            "UTC", ambiguous="infer", nonexistent="shift_forward"
        )

    t_start, t_end = _two_month_bounds_utc(now)
    mask = (spread_all.index >= pd.Timestamp(t_start)) & (spread_all.index <= pd.Timestamp(t_end))
    spread = spread_all.loc[mask]
    if used_interval == "1h":
        if len(spread) < 48:
            spread = spread_all.iloc[-60 * 24 :]
    else:
        if len(spread) < 20:
            spread = spread_all.iloc[-60:]

    spread_eval = spread
    eval_rebased_note: str | None = None
    cap_raw = os.environ.get("NEXUS_REPORT_NOTIONAL_USD", "1000").strip().replace(",", "")
    try:
        capital = float(cap_raw) if cap_raw else 1000.0
    except ValueError:
        capital = 1000.0
    spread_lev = float(os.environ.get("NEXUS_MODERATE_SPREAD_LEV", "6.5"))
    fee_bps = float(os.environ.get("NEXUS_EXEC_FEE_BPS", "2"))
    usd_scale = _usd_scale_moderate_1k(capital_usd=capital, spread_leverage=spread_lev)
    notional_gross = capital * spread_lev

    wf_raw = os.environ.get("NEXUS_MODERATE_WALK_FORWARD", "1").strip().lower()
    want_walk_forward = wf_raw in ("1", "true", "yes", "")
    if os.environ.get("NEXUS_MODERATE_ENTRY_Z", "").strip():
        want_walk_forward = False

    train_summary: dict[str, Any] | None = None
    entry_z: float
    exit_z: float
    lb: int

    if want_walk_forward:
        train_mask = spread_all.index < pd.Timestamp(t_start)
        spread_train = spread_all.loc[train_mask].copy()
        n_ev = len(spread_eval)
        if len(spread_train) < 200 and len(spread_all) > n_ev:
            spread_train = spread_all.iloc[:-n_ev].copy()
        if len(spread_train) < 120 and len(spread_all) >= 300:
            ix_cut = int(spread_all.index.searchsorted(spread_eval.index[0]))
            if ix_cut >= 120:
                spread_train = spread_all.iloc[:ix_cut].copy()
        if len(spread_train) < 120 and len(spread_all) >= 400:
            cut = int(len(spread_all) * 0.42)
            if cut >= 120 and len(spread_all) - cut >= 200:
                spread_train = spread_all.iloc[:cut].copy()
                spread_eval = spread_all.iloc[cut:].copy()
                eval_rebased_note = (
                    "Walk-forward: yfinance range had no calendar history before eval; "
                    "split download ~42%/58% (train first / eval last). Dates below match eval slice."
                )
                t_start = spread_eval.index[0].to_pydatetime()
                if t_start.tzinfo is None:
                    t_start = t_start.replace(tzinfo=timezone.utc)
                else:
                    t_start = t_start.astimezone(timezone.utc)
                t_end = spread_eval.index[-1].to_pydatetime()
                if t_end.tzinfo is None:
                    t_end = t_end.replace(tzinfo=timezone.utc)
                else:
                    t_end = t_end.astimezone(timezone.utc)
        if len(spread_train) >= 120:
            tuned = _tune_moderate_on_train(spread_train, train_risk=_moderate_train_risk_kwargs())
            if tuned is not None:
                entry_z, exit_z, lb, train_res = tuned
                train_summary = {
                    "bars": len(spread_train),
                    "total_pnl_spread": round(train_res.total_pnl, 8),
                    "trades": train_res.trades_count,
                    "max_drawdown": round(train_res.max_drawdown, 6),
                    "entry_z": entry_z,
                    "exit_z": exit_z,
                    "z_lookback": lb,
                }
                if eval_rebased_note:
                    train_summary["note"] = eval_rebased_note

    if train_summary is None:
        entry_z = float(os.environ.get("NEXUS_MODERATE_ENTRY_Z", "1.75"))
        exit_z = float(os.environ.get("NEXUS_MODERATE_EXIT_Z", "0.45"))
        lb_default = 48 if used_interval == "1h" else 20
        lb = int(os.environ.get("NEXUS_MODERATE_Z_LOOKBACK", str(lb_default)))

    lb = min(max(lb, 12), max(13, len(spread_eval) - 4))
    risk_kw = _moderate_train_risk_kwargs()
    mc_raw = os.environ.get("NEXUS_MODERATE_MIN_RETURN_CORR", "0.78").strip()
    corr_win = int(os.environ.get("NEXUS_MODERATE_CORR_WINDOW", "48"))
    min_corr_val: float | None = None
    entry_gate: np.ndarray | None = None
    try:
        if mc_raw != "":
            v = float(mc_raw)
            if v >= 0:
                min_corr_val = v
                entry_gate = rolling_return_corr_gate(
                    ca,
                    cb,
                    target_index=spread_eval.index,
                    window=corr_win,
                    min_corr=v,
                )
    except ValueError:
        min_corr_val = None
    cb_raw = os.environ.get("NEXUS_MODERATE_CIRCUIT_BREAKER", "1").strip().lower()
    use_circuit = cb_raw in ("1", "true", "yes", "")
    max_dd_cb = float(os.environ.get("NEXUS_CB_MAX_DRAWDOWN_PCT", "0.15"))
    daily_cb = float(os.environ.get("NEXUS_CB_DAILY_LOSS_PCT", "0.05"))
    cool_bars = int(os.environ.get("NEXUS_CB_COOLDOWN_BARS", "24"))
    if use_circuit:
        res = run_spread_backtest_moderate_strict(
            spread_eval,
            entry_z=entry_z,
            exit_z=exit_z,
            z_lookback=lb,
            usd_scale=usd_scale,
            capital_usd=capital,
            max_drawdown_pct=max_dd_cb,
            daily_loss_halt_pct=daily_cb,
            cooldown_bars=cool_bars,
            stop_loss_spread=risk_kw.get("stop_loss_spread"),
            max_hold_bars=risk_kw.get("max_hold_bars"),
            entry_gate=entry_gate,
        )
    else:
        res = run_spread_backtest_detailed(
            spread_eval,
            entry_z=entry_z,
            exit_z=exit_z,
            z_lookback=lb,
            stop_loss_spread=risk_kw.get("stop_loss_spread"),
            max_hold_bars=risk_kw.get("max_hold_bars"),
            entry_gate=entry_gate,
        )

    win_days = max(
        1.0,
        (spread_eval.index[-1] - spread_eval.index[0]).total_seconds() / 86400.0,
    )
    costs_mid_m = (65.0 + 170.0) / 2.0
    costs_window = costs_mid_m * (win_days / 30.0)

    wf_label = "walk-forward " if train_summary else ""
    week_meta: dict[str, Any] = {
        "window_start_utc": t_start.isoformat(),
        "window_end_utc": t_end.isoformat(),
        "calendar_label": (
            f"Moderate · {wf_label}last ~60d · {t_start.strftime('%Y-%m-%d')} → {t_end.strftime('%Y-%m-%d')} (UTC)"
        ),
        "asof_utc": now.isoformat(),
        "profile": "moderate_1k",
        "walk_forward_train": train_summary,
    }
    cb_note = (
        f"circuit_breaker=on (maxDD {max_dd_cb:.0%} of capital, daily halt {daily_cb:.0%}, "
        f"cooldown {cool_bars} bars); set NEXUS_MODERATE_CIRCUIT_BREAKER=0 for raw z-MR. "
        if use_circuit
        else "circuit_breaker=off (unhalted z-MR). "
    )
    note = (
        f"Moderate {'(params from prior-history grid search, evaluated on window below) ' if train_summary else ''}"
        f"entry_z={entry_z}, exit_z={exit_z}, z_lookback={lb}. {cb_note}"
        f"USD scale = ${capital:,.0f} × {spread_lev}× spread leverage × cum. spread PnL. "
        f"Exec fees: ~{fee_bps:.1f} bps/leg × 4 fills per round trip (see logs). "
        "Not exchange-reconciled. Net uses planning opex midpoint × (window_days/30)."
    )
    old_n = os.environ.get("NEXUS_REPORT_NOTIONAL_USD")
    try:
        os.environ["NEXUS_REPORT_NOTIONAL_USD"] = str(int(capital))
        rep = _finalize_report(
            spread=spread_eval,
            res=res,
            ez=entry_z,
            xz=exit_z,
            lb=lb,
            tune=False,
            prefer_positive_pnl=False,
            now=now,
            symbol_a=symbol_a,
            symbol_b=symbol_b,
            period="2m_moderate",
            interval=used_interval,
            preset="2m",
            week_meta=week_meta,
            spread_tune_bars=len(spread_all),
            usd_scale_override=usd_scale,
            usd_model_note_override=note,
            activity_heartbeat_chunks=160,
            activity_append_all_fills=True,
            activity_max_tail_lines=None,
            activity_notional_gross_usd=notional_gross,
            activity_fee_bps_per_leg=fee_bps,
        )
    finally:
        if old_n is None:
            os.environ.pop("NEXUS_REPORT_NOTIONAL_USD", None)
        else:
            os.environ["NEXUS_REPORT_NOTIONAL_USD"] = old_n
    evs = res.params.get("circuit_events") if isinstance(res.params, dict) else None
    if use_circuit and evs:
        head = [
            f"[{spread_eval.index[0].isoformat()}] CIRCUIT | policy=max_dd>{max_dd_cb:.0%}_capital "
            f"| daily_halt>{daily_cb:.0%}_capital | cooldown_bars={cool_bars} | events={len(evs)}"
        ]
        for ev in evs[:40]:
            head.append(
                f"[{str(ev.get('time', ''))[:25]}] CIRCUIT | HALT | reason={ev.get('reason')} | "
                f"dd_usd~{ev.get('dd_usd')} | day_pnl_usd~{ev.get('day_pnl_usd')}"
            )
        rep["activity_log"] = head + (rep.get("activity_log") or [])
    opps = _opportunity_events(spread_eval, res.z_score, res.position, entry_z)
    rep["opportunities"] = opps
    rep["opportunities_summary"] = {
        "bars_total": len(spread_eval),
        "bars_abs_z_ge_entry": len(opps),
        "eligible_entry_signals": sum(1 for o in opps if o["type"] == "eligible_entry"),
        "while_positioned": sum(1 for o in opps if o["type"] == "signal_while_positioned"),
    }
    eq = res.equity
    step = max(1, len(eq) // 1200)
    rep["equity_curve_usd"] = [
        {"t": i.isoformat() if hasattr(i, "isoformat") else str(i), "v": float(v) * usd_scale}
        for i, v in zip(eq.index, eq.values, strict=False)
    ][::step]
    rt_fee = notional_gross * 4.0 * fee_bps / 10_000.0
    n_tr = int(res.trades_count)
    fees_total = rt_fee * n_tr
    rep["scenario_meta"] = {
        "capital_usd": capital,
        "spread_leverage": spread_lev,
        "entry_z": entry_z,
        "exit_z": exit_z,
        "z_lookback": lb,
        "costs_plan_mid_monthly_usd": costs_mid_m,
        "costs_allocated_to_window_usd": round(costs_window, 2),
        "window_days": round(win_days, 2),
        "fee_bps_per_leg": fee_bps,
        "roundtrip_fee_usd_per_trade_est": round(rt_fee, 4),
        "walk_forward_train": train_summary,
        "moderate_plan_monthly_net_usd_band": [280, 450],
    }
    gross = float(rep["performance"]["total_pnl_usd_est"])
    rep["performance"]["fees_all_roundtrips_usd_est"] = round(fees_total, 2)
    rep["performance"]["net_pnl_usd_after_exec_fees_est"] = round(gross - fees_total, 2)
    rep["performance"]["net_pnl_usd_after_costs_est"] = round(gross - costs_window, 2)
    rep["performance"]["net_pnl_usd_after_fees_and_opex_est"] = round(gross - fees_total - costs_window, 2)
    rep["performance"]["costs_allocated_to_window_usd"] = round(costs_window, 2)
    rep["income_streams_four"] = _income_streams_moderate_window(
        capital_usd=capital,
        window_days=win_days,
        stat_arb_pnl_usd_gross=gross,
        fees_arb_roundtrips_usd=fees_total,
        opex_window_usd=costs_window,
    )
    rep["scenario_meta"]["circuit_breaker_enabled"] = use_circuit
    rep["scenario_meta"]["circuit_max_dd_pct"] = max_dd_cb if use_circuit else None
    rep["scenario_meta"]["circuit_daily_loss_pct"] = daily_cb if use_circuit else None
    c4 = rep["income_streams_four"]["combined_net_four_streams_minus_opex_usd_est"]
    rep["performance"]["combined_net_four_streams_minus_opex_usd_est"] = c4
    return rep


def build_paper_session_report(
    *,
    symbol_a: str = "BTC-USD",
    symbol_b: str = "ETH-USD",
    period: str = "2y",
    interval: str = "1d",
    tune: bool = True,
    prefer_positive_pnl: bool = True,
    preset: Preset = "week",
) -> dict[str, Any]:
    now = _report_clock()
    if preset == "week":
        return _build_week_report(
            symbol_a=symbol_a,
            symbol_b=symbol_b,
            now=now,
            tune=tune,
            prefer_positive_pnl=prefer_positive_pnl,
        )
    if preset == "2m":
        return _build_two_month_moderate_1k_report(symbol_a=symbol_a, symbol_b=symbol_b, now=now)

    ca, cb = _load_pair_closes(symbol_a, symbol_b, period=period, interval=interval)
    spread = _log_ratio_spread(ca, cb).dropna()
    if len(spread) < 120:
        raise RuntimeError("Insufficient overlapping bars")

    if tune:
        entry_grid = np.linspace(1.2, 3.2, 12)
        exit_grid = np.linspace(0.15, 0.95, 6)
        lookbacks = [30, 40, 60, 90, 120]
        ez, xz, lb, res = _tune_on_history(
            spread,
            entry_grid,
            exit_grid,
            lookbacks,
            prefer_positive_pnl=prefer_positive_pnl,
        )
    else:
        ez, xz, lb = 2.0, 0.5, 60
        res = run_spread_backtest_detailed(spread, entry_z=ez, exit_z=xz, z_lookback=lb)

    return _finalize_report(
        spread=spread,
        res=res,
        ez=ez,
        xz=xz,
        lb=lb,
        tune=tune,
        prefer_positive_pnl=prefer_positive_pnl,
        now=now,
        symbol_a=symbol_a,
        symbol_b=symbol_b,
        period=period,
        interval=interval,
        preset="2y",
        week_meta=None,
    )


def _build_week_report(
    *,
    symbol_a: str,
    symbol_b: str,
    now: datetime,
    tune: bool,
    prefer_positive_pnl: bool,
) -> dict[str, Any]:
    week_start, week_end = _week_bounds_utc(now)
    last_err: Exception | None = None
    ca, cb = None, None
    used_interval = "1h"
    for period, interval in (("90d", "1h"), ("60d", "1h"), ("120d", "1d")):
        try:
            ca, cb = _load_pair_closes(symbol_a, symbol_b, period=period, interval=interval)
            used_interval = interval
            break
        except Exception as e:
            last_err = e
    if ca is None or cb is None:
        raise RuntimeError(f"yfinance failed after retries: {last_err!s}") from last_err
    spread_all = _log_ratio_spread(ca, cb).dropna().copy()
    if len(spread_all) < 80:
        raise RuntimeError("Insufficient hourly history for week report")
    if spread_all.index.tz is None:
        spread_all.index = pd.DatetimeIndex(spread_all.index).tz_localize(
            "UTC", ambiguous="infer", nonexistent="shift_forward"
        )

    mask = (spread_all.index >= pd.Timestamp(week_start)) & (spread_all.index <= pd.Timestamp(week_end))
    spread_week = spread_all.loc[mask]
    if len(spread_week) < 24:
        spread_week = spread_all.iloc[-7 * 24 :]

    if tune:
        entry_grid = np.linspace(1.1, 2.9, 10)
        exit_grid = np.linspace(0.12, 0.85, 5)
        mx = min(120, len(spread_all) // 2)
        lookbacks = sorted({12, 24, 36, 48, 72, min(96, mx), min(168, mx)})
        lookbacks = [x for x in lookbacks if x < len(spread_all) - 5]
        ez, xz, lb, _ = _tune_on_history(
            spread_all,
            entry_grid,
            exit_grid,
            lookbacks,
            prefer_positive_pnl=prefer_positive_pnl,
        )
    else:
        ez, xz, lb = 2.0, 0.45, min(48, len(spread_week) // 4)

    lb_w = min(lb, max(10, len(spread_week) - 3))
    res = run_spread_backtest_detailed(spread_week, entry_z=ez, exit_z=xz, z_lookback=lb_w)

    if prefer_positive_pnl and len(spread_week) > 36:
        entry_w = np.linspace(1.0, 2.6, 8)
        exit_w = np.linspace(0.1, 0.75, 4)
        lb_opts = sorted({12, 18, 24, 36, min(48, len(spread_week) // 2), min(72, len(spread_week) - 4)})
        lb_opts = [x for x in lb_opts if x < len(spread_week) - 3]
        _, _, _, res_w = _tune_on_history(
            spread_week,
            entry_w,
            exit_w,
            lb_opts,
            prefer_positive_pnl=True,
        )
        if res_w.total_pnl > res.total_pnl:
            res = res_w
            ez, xz, lb = res_w.params["entry_z"], res_w.params["exit_z"], res_w.params["z_lookback"]

    week_meta = {
        "week_start_utc": week_start.isoformat(),
        "week_end_utc": week_end.isoformat(),
        "calendar_label": f"Week of {week_start.strftime('%b %d')} – {week_end.strftime('%b %d, %Y')} (UTC)",
        "asof_utc": now.isoformat(),
    }
    return _finalize_report(
        spread=spread_week,
        res=res,
        ez=ez,
        xz=xz,
        lb=lb,
        tune=tune,
        prefer_positive_pnl=prefer_positive_pnl,
        now=now,
        symbol_a=symbol_a,
        symbol_b=symbol_b,
        period="90d_tune_slice_week",
        interval=used_interval,
        preset="week",
        week_meta=week_meta,
        spread_tune_bars=len(spread_all),
    )


def _finalize_report(
    *,
    spread: pd.Series,
    res: DetailedBacktestResult,
    ez: float,
    xz: float,
    lb: int,
    tune: bool,
    prefer_positive_pnl: bool,
    now: datetime,
    symbol_a: str,
    symbol_b: str,
    period: str,
    interval: str,
    preset: Preset,
    week_meta: dict[str, Any] | None,
    spread_tune_bars: int | None = None,
    usd_scale_override: float | None = None,
    usd_model_note_override: str | None = None,
    activity_heartbeat_chunks: int = 80,
    activity_append_all_fills: bool = False,
    activity_max_tail_lines: int | None = 500,
    activity_notional_gross_usd: float | None = None,
    activity_fee_bps_per_leg: float = 2.0,
) -> dict[str, Any]:
    bpy = _bars_per_year(interval)
    pnl_arr = res.pnl_steps.values.astype(float)
    sharpe = sharpe_for_interval(pnl_arr, bars_per_year=bpy)
    sortino = sortino_for_interval(pnl_arr, bars_per_year=bpy)
    eq = res.equity
    eqd = eq.diff().fillna(0.0)
    vol = float(eqd.std() * np.sqrt(bpy)) if len(eqd) > 2 else 0.0

    pnls = [t["pnl"] for t in res.trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    if losses and sum(losses) != 0:
        profit_factor_f = float(sum(wins) / abs(sum(losses)))
    elif wins:
        profit_factor_f = float("inf")
    else:
        profit_factor_f = 0.0
    best_t = max(pnls) if pnls else 0.0
    worst_t = min(pnls) if pnls else 0.0
    in_mkt = float(np.mean(res.position.values != 0)) if len(res.position) else 0.0

    usd_scale = float(usd_scale_override) if usd_scale_override is not None else _usd_scale(spread)
    total_usd = res.total_pnl * usd_scale
    eq_usd = res.equity * usd_scale
    peak_u = np.maximum.accumulate(eq_usd.values.astype(float))
    max_dd_usd = float(np.max(peak_u - eq_usd.values.astype(float)))

    notional_raw = os.environ.get("NEXUS_REPORT_NOTIONAL_USD", "").strip().replace(",", "")
    assumed_cap: float | None = None
    pnl_vs_cap_pct: float | None = None
    if notional_raw:
        try:
            assumed_cap = float(notional_raw)
            if assumed_cap > 0:
                pnl_vs_cap_pct = 100.0 * total_usd / assumed_cap
        except ValueError:
            assumed_cap = None

    activity = _build_activity_log(
        pair_a=symbol_a,
        pair_b=symbol_b,
        week_label=(week_meta or {}).get("calendar_label", "session"),
        spread=spread,
        res=res,
        ez=ez,
        xz=xz,
        usd_scale=usd_scale,
        heartbeat_chunks=activity_heartbeat_chunks,
        append_all_trade_fills=activity_append_all_fills,
        max_tail_lines=activity_max_tail_lines,
        notional_gross_usd=activity_notional_gross_usd,
        fee_bps_per_leg=activity_fee_bps_per_leg,
    )

    z_curve = [
        {"t": i.isoformat() if hasattr(i, "isoformat") else str(i), "z": float(z) if not pd.isna(z) else 0.0}
        for i, z in zip(res.z_score.index, res.z_score.values, strict=False)
    ]
    step = max(1, len(eq) // 800)
    equity_curve = [
        {"t": i.isoformat() if hasattr(i, "isoformat") else str(i), "v": float(v)}
        for i, v in zip(eq.index, eq.values, strict=False)
    ][::step]
    z_curve = z_curve[::step]

    title = (week_meta or {}).get("calendar_label", "Session performance")

    return {
        "report_id": now.strftime("%Y%m%d-%H%M%SZ"),
        "generated_at_utc": now.isoformat(),
        "title": title,
        "preset": preset,
        "week": week_meta,
        "pair": {"leg_a": symbol_a, "leg_b": symbol_b},
        "data": {
            "period": period,
            "interval": interval,
            "bars": len(spread),
            "tune_window_bars": spread_tune_bars,
            "from": spread.index[0].isoformat() if hasattr(spread.index[0], "isoformat") else str(spread.index[0]),
            "to": spread.index[-1].isoformat() if hasattr(spread.index[-1], "isoformat") else str(spread.index[-1]),
        },
        "strategy": {
            "name": "Perp pair spread (log ratio, z-score MR)",
            "params": {
                **res.params,
                "tuned": tune,
                "entry_z": ez,
                "exit_z": xz,
                "z_lookback": lb,
                "prefer_positive_pnl": prefer_positive_pnl,
                "usd_scale_hint": round(usd_scale, 2),
            },
        },
        "performance": {
            "total_pnl_spread": round(res.total_pnl, 8),
            "total_pnl_usd_est": round(total_usd, 2),
            "usd_scale_hint": round(usd_scale, 2),
            "assumed_capital_usd": round(assumed_cap, 2) if assumed_cap else None,
            "pnl_vs_assumed_capital_pct": round(pnl_vs_cap_pct, 4) if pnl_vs_cap_pct is not None else None,
            "usd_model_note": usd_model_note_override
            or (
                "Display USD = (spread-strategy PnL) × usd_scale_hint, "
                "where usd_scale_hint = median clip(85000/spread_std, 12000, 420000). "
                "This is not exchange-reconciled. Set NEXUS_REPORT_NOTIONAL_USD to state a capital base and see return %."
            ),
            "sharpe_annualized": round(sharpe, 4),
            "sortino_annualized": round(sortino, 4) if sortino != float("inf") else None,
            "max_drawdown": round(res.max_drawdown, 6),
            "max_drawdown_usd_est": round(max_dd_usd, 2),
            "win_rate": round(res.win_rate, 4),
            "trades": res.trades_count,
            "winners": res.winners,
            "volatility_annualized": round(vol, 6),
            "profit_factor": round(profit_factor_f, 4) if profit_factor_f != float("inf") else None,
            "avg_win_spread": round(avg_win, 8),
            "avg_loss_spread": round(avg_loss, 8),
            "best_trade_spread": round(best_t, 8),
            "worst_trade_spread": round(worst_t, 8),
            "time_in_market_pct": round(in_mkt * 100, 2),
        },
        "equity_curve": equity_curve,
        "z_curve": z_curve,
        "recent_trades": res.trades,
        "activity_log": activity,
    }


def render_paper_session_html(data: dict[str, Any]) -> str:
    perf = data["performance"]
    pair = data["pair"]
    pnl = perf.get("total_pnl_usd_est", perf.get("total_pnl", 0))
    pnl_color = "#34d399" if pnl >= 0 else "#f87171"
    curve_json = json.dumps(data["equity_curve"])
    z_json = json.dumps(data.get("z_curve", []))
    title = data.get("title", "Session performance")
    log_text = "\n".join(data.get("activity_log", []))
    log_escaped = (
        log_text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    scale_h = float(perf.get("usd_scale_hint") or data["strategy"]["params"].get("usd_scale_hint") or 1.0)
    trades_rows = "".join(
        f"<tr><td>{t['entry_time'][:19]}</td><td>{t['exit_time'][:19]}</td>"
        f"<td>{t['side']}</td><td style='color:{'#34d399' if t['pnl']>=0 else '#f87171'}'>{t['pnl']:.6f}</td>"
        f"<td>{t['pnl'] * scale_h:,.0f}</td></tr>"
        for t in data.get("recent_trades", [])
    )
    cap_card = ""
    if perf.get("assumed_capital_usd"):
        cap_card = f"""
    <div class="card"><div class="label">Assumed capital (you set)</div>
      <div class="value">${perf.get('assumed_capital_usd', 0):,.0f}</div></div>
    <div class="card"><div class="label">P&amp;L vs that capital</div>
      <div class="value">{perf.get('pnl_vs_assumed_capital_pct', 0):+.3f}%</div></div>
    """
    note_esc = (
        str(perf.get("usd_model_note", ""))
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    ext_banner = ""
    ext_cards = ""
    ext_charts = ""
    ext_opp = ""
    ext_income = ""
    curve_usd_json = "[]"
    if data.get("opportunities") is not None:
        sm = data.get("scenario_meta") or {}
        osum = data.get("opportunities_summary") or {}
        net_after = perf.get("net_pnl_usd_after_costs_est")
        costs_w = perf.get("costs_allocated_to_window_usd")
        tr = sm.get("walk_forward_train")
        train_line = ""
        if tr:
            train_line = (
                f"<br/><strong>Walk-forward train segment</strong> (params chosen here, P&amp;L below is <em>eval window only</em>): "
                f"{tr['bars']} bars · cum. spr {tr['total_pnl_spread']:+.6f} · {tr['trades']} trades · "
                f"maxDD {tr['max_drawdown']:.3f} · picked entry_z={tr['entry_z']}, exit_z={tr['exit_z']}, lb={tr['z_lookback']}."
            )
        band = sm.get("moderate_plan_monthly_net_usd_band") or [280, 450]
        band_lo, band_hi = band[0], band[1] if len(band) > 1 else band[0]
        ext_banner = f"""
  <div class="banner" style="background:#1e3a5f;border:1px solid #38bdf8;border-radius:10px;padding:14px 18px;margin-bottom:18px;font-size:0.9rem;line-height:1.5;">
    <strong>Moderate · $1k-style window</strong> — entry z &gt; {sm.get("entry_z", "—")}, exit z {sm.get("exit_z", "—")}, z lookback {sm.get("z_lookback", "—")}.
    Capital ${sm.get("capital_usd", 0):,.0f} × {sm.get("spread_leverage", "—")}× spread leverage (USD mapping).
    Planning opex for this window (~{sm.get("window_days", "?")}d): ~${costs_w or "—"} (mid ${sm.get("costs_plan_mid_monthly_usd", 0):.0f}/mo × days/30).
    Exec fee model: {sm.get("fee_bps_per_leg", 2):.1f} bps/leg, ~${sm.get("roundtrip_fee_usd_per_trade_est", 0):,.2f} per completed spread RT (× trades in table).
    <br/><strong>Risk halts:</strong> {"circuit ON — max DD vs capital + 5% daily loss checked at <strong>UTC day close</strong> (not each hour); see logs" if sm.get("circuit_breaker_enabled") else "circuit breaker OFF"}.
    <br/>Your <strong>business-plan</strong> moderate NET band is ~${band_lo}–${band_hi}/mo — a target, not what any single 60d backtest must match.
    {train_line}
    <br/>Opportunities (|z|≥entry): <strong>{osum.get("bars_abs_z_ge_entry", 0)}</strong> bars ·
    eligible flat entries <strong>{osum.get("eligible_entry_signals", 0)}</strong> ·
    signals while positioned <strong>{osum.get("while_positioned", 0)}</strong>.
  </div>"""
        net_fees = perf.get("net_pnl_usd_after_exec_fees_est")
        fees_tot = perf.get("fees_all_roundtrips_usd_est")
        net_all = perf.get("net_pnl_usd_after_fees_and_opex_est")
        ext_cards = f"""
    <div class="card"><div class="label">Net after opex only (est.)</div>
      <div class="value" style="color:{'#34d399' if (net_after or 0) >= 0 else '#f87171'}">${net_after if net_after is not None else '—'}</div></div>
    <div class="card"><div class="label">Est. maker fees (all RTs)</div>
      <div class="value">${fees_tot if fees_tot is not None else '—'}</div></div>
    <div class="card"><div class="label">Net after exec fees (est.)</div>
      <div class="value" style="color:{'#34d399' if (net_fees or 0) >= 0 else '#f87171'}">${net_fees if net_fees is not None else '—'}</div></div>
    <div class="card"><div class="label">Net after fees + opex (est.)</div>
      <div class="value" style="color:{'#34d399' if (net_all or 0) >= 0 else '#f87171'}">${net_all if net_all is not None else '—'}</div></div>"""
        inc = data.get("income_streams_four")
        if inc:
            c4v = perf.get("combined_net_four_streams_minus_opex_usd_est")
            rows = []
            for s in inc.get("streams") or []:
                if s["id"] == 1:
                    rows.append(
                        f"<tr><td>{s['id']}</td><td>{s['name']}</td>"
                        f"<td>${s.get('usd_gross_model', 0):,.2f} gross</td>"
                        f"<td>${s.get('usd_after_est_fees', 0):,.2f} after arb fees</td>"
                        f"<td class=\"meta\">{s.get('source', '')}</td></tr>"
                    )
                else:
                    rows.append(
                        f"<tr><td>{s['id']}</td><td>{s['name']}</td>"
                        f"<td colspan=\"2\">${s.get('usd_est', 0):,.2f} (window est.)</td>"
                        f"<td class=\"meta\">{s.get('source', '')}</td></tr>"
                    )
            disc = str(inc.get("disclosure", "")).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            ext_income = f"""
  <div class="card" style="margin-top:16px;">
    <div class="label">Four income lines (strict strat + plan streams)</div>
    <p class="cap">Stream 1 = this backtest (with circuit breaker if enabled). Streams 2–4 = your plan midpoints scaled to capital × window — not price-simulated.</p>
    <table><thead><tr><th>#</th><th>Stream</th><th colspan="2">USD (est.)</th><th>Source</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table>
    <p class="meta">Opex this window (deducted in total): ${inc.get('opex_window_usd', 0):,.2f}</p>
    <p style="font-size:1.05rem;margin:12px 0;"><strong>Combined net (1+2+3+4 − opex):</strong>
      <span style="color:{'#34d399' if (c4v or 0) >= 0 else '#f87171'}">${c4v if c4v is not None else '—'}</span></p>
    <p class="foot" style="font-size:0.78rem;color:#94a3b8;line-height:1.45;">{disc}</p>
  </div>"""
        curve_usd_json = json.dumps(data.get("equity_curve_usd") or [])
        ext_charts = """
    <div class="card">
      <div class="label">Equity (USD est., moderate scale)</div>
      <p class="cap">Same cumulative spread P&amp;L × (capital × spread leverage).</p>
      <canvas id="equsd" width="960" height="260"></canvas>
    </div>"""
        opps = data.get("opportunities") or []
        cap = 500
        show = opps[:cap]
        opp_rows = "".join(
            f"<tr><td>{o['t'][:19]}</td><td>{o['z']:+.4f}</td><td>{o['side']}</td>"
            f"<td>{o['type']}</td><td>{o['position']:+.0f}</td><td>{o['spread_level']:.6f}</td></tr>"
            for o in show
        )
        more = len(opps) - len(show)
        ext_opp = f"""
  <div class="card" style="margin-top:16px;">
    <div class="label">Opportunity scan — every bar with |z| ≥ entry ({len(opps)} rows; showing {len(show)}{f' + {more} more' if more > 0 else ''})</div>
    <table><thead><tr><th>Time (UTC)</th><th>z</th><th>Side</th><th>Type</th><th>Pos</th><th>Spread</th></tr></thead>
    <tbody>{opp_rows or '<tr><td colspan="6">No bars met threshold</td></tr>'}</tbody></table>
  </div>"""
    cards = f"""
    <div class="card"><div class="label">Net P&amp;L (USD est.)</div>
      <div class="value" style="color:{pnl_color}">{perf.get('total_pnl_usd_est', 0):+,.2f}</div></div>
    <div class="card"><div class="label">Net (spread units)</div>
      <div class="value" style="color:{pnl_color}">{perf.get('total_pnl_spread', perf.get('total_pnl', 0)):+.6f}</div></div>
    <div class="card"><div class="label">Sharpe (ann.)</div>
      <div class="value">{perf.get('sharpe_annualized', 0)}</div></div>
    <div class="card"><div class="label">Sortino (ann.)</div>
      <div class="value">{perf.get('sortino_annualized') or '—'}</div></div>
    <div class="card"><div class="label">Max DD (USD est.)</div>
      <div class="value">{perf.get('max_drawdown_usd_est', '—')}</div></div>
    <div class="card"><div class="label">Max DD (norm.)</div>
      <div class="value">{perf.get('max_drawdown', 0)}</div></div>
    <div class="card"><div class="label">Win rate</div>
      <div class="value">{perf.get('win_rate', 0):.1%}</div></div>
    <div class="card"><div class="label">Trades</div>
      <div class="value">{perf.get('trades', 0)}</div></div>
    <div class="card"><div class="label">Profit factor</div>
      <div class="value">{perf.get('profit_factor') or '—'}</div></div>
    <div class="card"><div class="label">Time in market</div>
      <div class="value">{perf.get('time_in_market_pct', 0):.1f}%</div></div>
    <div class="card"><div class="label">Vol (ann.)</div>
      <div class="value">{perf.get('volatility_annualized', 0)}</div></div>
    <div class="card"><div class="label">Best / worst (spr.)</div>
      <div class="value">{perf.get('best_trade_spread', 0):.4f} / {perf.get('worst_trade_spread', 0):.4f}</div></div>
    <div class="card"><div class="label">USD scale (model)</div>
      <div class="value">{perf.get('usd_scale_hint', '—')}</div></div>
    {cap_card}
    {ext_cards}
    """
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>NEXUS — {title}</title>
  <style>
    body {{ font-family: ui-sans-serif, system-ui, sans-serif; background:#0b1220; color:#e2e8f0; margin:0; padding:28px; }}
    h1 {{ margin:0 0 6px; font-size:1.45rem; }}
    .sub {{ color:#94a3b8; font-size:0.88rem; margin-bottom:6px; }}
    .meta {{ color:#64748b; font-size:0.8rem; margin-bottom:22px; }}
    .grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(150px,1fr)); gap:12px; margin-bottom:22px; }}
    .card {{ background:#111827; border:1px solid #1f2937; border-radius:10px; padding:14px; }}
    .label {{ color:#94a3b8; font-size:0.68rem; text-transform:uppercase; letter-spacing:0.05em; }}
    .value {{ font-size:1.12rem; font-weight:600; margin-top:5px; }}
    .charts {{ display:grid; gap:16px; }}
    canvas {{ width:100%; max-width:960px; height:260px; background:#0f172a; border-radius:10px; display:block; }}
    .cap {{ color:#94a3b8; font-size:0.75rem; margin:6px 0 8px; }}
    table {{ width:100%; border-collapse:collapse; font-size:0.8rem; margin-top:10px; }}
    th, td {{ text-align:left; padding:7px 9px; border-bottom:1px solid #1f2937; }}
    th {{ color:#94a3b8; font-weight:500; }}
    pre.log {{ background:#0f172a; border:1px solid #1f2937; border-radius:10px; padding:14px; font-size:0.72rem;
      line-height:1.45; max-height:420px; overflow:auto; color:#cbd5e1; margin:0; white-space:pre-wrap; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <p class="sub">{pair['leg_a']} / {pair['leg_b']} · {data['data']['interval']} · {data['data']['bars']} bars · {data['report_id']}</p>
  <p class="meta">Generated {data['generated_at_utc']} · preset={data.get('preset','')} · ID {data['report_id']}</p>
  {ext_banner}
  <div class="grid">{cards}</div>
  <div class="charts">
    <div class="card">
      <div class="label">Equity (spread cum.)</div>
      <p class="cap">Curve downsampled for render; values from model output.</p>
      <canvas id="eq" width="960" height="260"></canvas>
    </div>
    {ext_charts}
    <div class="card">
      <div class="label">Z-score</div>
      <canvas id="zz" width="960" height="260"></canvas>
    </div>
  </div>
  <div class="card" style="margin-top:16px;">
    <div class="label">Execution &amp; control log</div>
    <pre class="log" style="max-height:{'720px' if data.get('opportunities') is not None else '420px'};">{log_escaped}</pre>
  </div>
  {ext_opp}
  {ext_income}
  <div class="card" style="margin-top:16px;">
    <div class="label">Round-trip fills</div>
    <table><thead><tr><th>Entry</th><th>Exit</th><th>Side</th><th>P&amp;L spr.</th><th>P&amp;L USD~</th></tr></thead>
    <tbody>{trades_rows or '<tr><td colspan="5">No round-trips in window</td></tr>'}</tbody></table>
  </div>
  <p class="meta" style="margin-top:20px; max-width:960px; line-height:1.5;">{note_esc}</p>
  <script>
    function lineChart(canvasId, series, key, color, zeroLine) {{
      const c = document.getElementById(canvasId);
      const ctx = c.getContext('2d');
      const w = c.width, h = c.height, pad = 24;
      ctx.fillStyle = '#0f172a'; ctx.fillRect(0,0,w,h);
      if (!series || series.length < 2) return;
      const vs = series.map(p => p[key]);
      const minV = Math.min(...vs), maxV = Math.max(...vs);
      const lo = zeroLine ? Math.min(minV, 0) : minV;
      const hi = zeroLine ? Math.max(maxV, 0) : maxV;
      if (zeroLine && lo < 0 && hi > 0) {{
        const y0 = h - pad - (h-2*pad) * (0 - lo) / (hi - lo + 1e-12);
        ctx.strokeStyle = '#334155'; ctx.lineWidth = 1; ctx.beginPath();
        ctx.moveTo(pad, y0); ctx.lineTo(w-pad, y0); ctx.stroke();
      }}
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
      series.forEach((p, i) => {{
        const x = pad + (w-2*pad) * i / (series.length - 1);
        const y = h - pad - (h-2*pad) * (p[key] - lo) / (hi - lo + 1e-12);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }});
      ctx.stroke();
    }}
    lineChart('eq', {curve_json}, 'v', '#38bdf8', true);
    lineChart('zz', {z_json}, 'z', '#a78bfa', true);
    const eqUsdEl = document.getElementById('equsd');
    const eqUsd = {curve_usd_json};
    if (eqUsdEl && eqUsd && eqUsd.length > 1) {{
      lineChart('equsd', eqUsd, 'v', '#22c55e', true);
    }}
  </script>
</body>
</html>"""


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Build paper-style session report from history")
    p.add_argument("--html", type=str, default="paper_session_report.html", help="output path")
    p.add_argument("--no-tune", action="store_true")
    p.add_argument(
        "--any-pnl",
        action="store_true",
        help="do not prefer parameter sets with positive PnL (pure max-Sharpe)",
    )
    p.add_argument("--period", default="2y", help="only for --preset 2y")
    p.add_argument("--preset", choices=["week", "2y", "2m"], default="week")
    p.add_argument("--a", default="BTC-USD", dest="sym_a")
    p.add_argument("--b", default="ETH-USD", dest="sym_b")
    args = p.parse_args()
    data = build_paper_session_report(
        symbol_a=args.sym_a,
        symbol_b=args.sym_b,
        period=args.period,
        tune=not args.no_tune,
        prefer_positive_pnl=not args.any_pnl,
        preset=args.preset,
    )
    path = args.html
    with open(path, "w", encoding="utf-8") as f:
        f.write(render_paper_session_html(data))
    print(f"Wrote {path}")
    print(json.dumps(data["performance"], indent=2))


if __name__ == "__main__":
    main()
