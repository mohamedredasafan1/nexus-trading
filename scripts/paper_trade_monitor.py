"""Continuous paper trade monitor for stat-arb pairs.

Runs in a loop:
  1. Fetches latest 1h klines from Binance
  2. Computes spread, z-score, and regime classification
  3. Generates entry/exit signals based on regime-filtered z-score
  4. Tracks paper P&L with transaction costs
  5. Sends Telegram alerts on entries, exits, and hourly status
  6. Logs all trades to Supabase

Usage:
    python scripts/paper_trade_monitor.py                          # AVAX-INJ defaults
    python scripts/paper_trade_monitor.py --pair BTC LINK          # custom pair
    python scripts/paper_trade_monitor.py --interval 300           # poll every 5 min
    python scripts/paper_trade_monitor.py --no-telegram            # disable alerts
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")


@dataclass
class PaperPosition:
    direction: str = ""       # "long" or "short" or ""
    entry_z: float = 0.0
    entry_spread: float = 0.0
    entry_time: str = ""
    entry_price_a: float = 0.0
    entry_price_b: float = 0.0


@dataclass
class PaperTradeState:
    pair_id: str = ""
    capital: float = 1000.0
    position_size_pct: float = 0.02
    cost_bps: float = 5.0
    position: PaperPosition = field(default_factory=PaperPosition)
    equity: float = 1000.0
    peak_equity: float = 1000.0
    total_trades: int = 0
    winning_trades: int = 0
    total_pnl: float = 0.0
    max_drawdown: float = 0.0
    trade_log: list[dict] = field(default_factory=list)

    @property
    def win_rate(self) -> float:
        return self.winning_trades / self.total_trades if self.total_trades else 0.0

    @property
    def is_in_position(self) -> bool:
        return self.position.direction != ""


async def fetch_klines(symbol: str, interval: str = "1h", limit: int = 200) -> pd.Series:
    """Fetch latest klines from Binance Futures."""
    import httpx
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(
            "https://fapi.binance.com/fapi/v1/klines",
            params={"symbol": f"{symbol}USDT", "interval": interval, "limit": limit},
        )
        resp.raise_for_status()
        data = resp.json()
    closes = [float(k[4]) for k in data]
    timestamps = [pd.Timestamp(k[0], unit="ms") for k in data]
    return pd.Series(closes, index=pd.DatetimeIndex(timestamps), name=symbol)


async def fetch_live_price(symbol: str) -> float:
    """Fetch single live price from Binance Futures."""
    import httpx
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(
            "https://fapi.binance.com/fapi/v1/ticker/price",
            params={"symbol": f"{symbol}USDT"},
        )
        resp.raise_for_status()
        return float(resp.json()["price"])


async def send_telegram(message: str) -> bool:
    """Send alert via Telegram bot."""
    try:
        from nexus.config import get_settings
        import httpx
        cfg = get_settings()
        token = cfg.telegram_bot_token
        chat_id = cfg.telegram_allowed_chat_ids.split(",")[0].strip()
        if not token or not chat_id:
            return False
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"},
            )
            return resp.json().get("ok", False)
    except Exception:
        return False


def compute_regime(spread_values: np.ndarray, window: int = 120) -> str:
    """Compute current regime from spread history."""
    from nexus.quant.regime_backtest import (
        _rolling_hurst, _rolling_variance_ratio, _rolling_adf_pvalue,
        classify_regime,
    )
    if len(spread_values) < window + 20:
        return "NEUTRAL"

    hurst = _rolling_hurst(spread_values, window)
    vr = _rolling_variance_ratio(spread_values, window)
    adf = _rolling_adf_pvalue(spread_values, window, step=10)

    return classify_regime(hurst[-1], vr[-1], adf[-1])


def compute_half_life(spread_values: np.ndarray) -> float:
    """Compute half-life of mean reversion."""
    if len(spread_values) < 20:
        return float("inf")
    lag = spread_values[:-1]
    diff = np.diff(spread_values)
    x_mean = np.mean(lag)
    y_mean = np.mean(diff)
    beta = np.sum((lag - x_mean) * (diff - y_mean)) / (np.sum((lag - x_mean) ** 2) + 1e-12)
    if beta >= 0:
        return float("inf")
    return -np.log(2) / beta


async def monitor_loop(
    sym_a: str,
    sym_b: str,
    entry_z: float = 2.5,
    exit_z: float = 0.25,
    stop_loss_z: float = 4.0,
    z_lookback: int = 30,
    poll_interval: int = 60,
    use_telegram: bool = True,
    record_supabase: bool = False,
) -> None:
    """Continuous paper trade monitoring loop."""

    pair_id = f"{sym_a}-{sym_b}"
    state = PaperTradeState(pair_id=pair_id)
    cycle = 0
    last_status_hour = -1

    print(f"\n{'='*65}")
    print(f"  NEXUS Paper Trade Monitor — {pair_id}")
    print(f"  Entry Z: {entry_z} | Exit Z: {exit_z} | Lookback: {z_lookback}")
    print(f"  Poll: {poll_interval}s | Telegram: {'ON' if use_telegram else 'OFF'}")
    print(f"{'='*65}\n")

    if use_telegram:
        await send_telegram(
            f"*NEXUS Paper Monitor Started*\n"
            f"Pair: `{pair_id}`\n"
            f"Entry Z: {entry_z} | Exit Z: {exit_z}\n"
            f"Capital: ${state.capital:.0f}"
        )

    while True:
        try:
            cycle += 1
            now = datetime.now(timezone.utc)
            ts = now.strftime("%H:%M:%S")

            # Fetch klines for both assets
            prices_a, prices_b = await asyncio.gather(
                fetch_klines(sym_a, "1h", 200),
                fetch_klines(sym_b, "1h", 200),
            )

            # Align
            common = prices_a.index.intersection(prices_b.index)
            if len(common) < z_lookback + 30:
                print(f"  [{ts}] Not enough aligned data ({len(common)} bars). Waiting...")
                await asyncio.sleep(poll_interval)
                continue

            pa = prices_a.loc[common]
            pb = prices_b.loc[common]
            spread = np.log(pa.values / pb.values)

            # Z-score
            roll_mean = pd.Series(spread).rolling(z_lookback).mean().values
            roll_std = pd.Series(spread).rolling(z_lookback).std().values
            z = np.where(roll_std > 1e-12, (spread - roll_mean) / roll_std, 0.0)
            current_z = float(z[-1])
            current_spread = float(spread[-1])

            # Regime
            regime = compute_regime(spread, window=120)
            half_life = compute_half_life(spread[-120:])

            # Live prices
            live_a = float(pa.iloc[-1])
            live_b = float(pb.iloc[-1])

            # Signal logic
            signal = "HOLD"

            if not state.is_in_position:
                if current_z < -entry_z and regime == "MEAN_REVERTING" and half_life < 100:
                    signal = "ENTER_LONG"
                elif current_z > entry_z and regime == "MEAN_REVERTING" and half_life < 100:
                    signal = "ENTER_SHORT"
                elif (current_z < -entry_z or current_z > entry_z) and regime != "MEAN_REVERTING":
                    signal = "BLOCKED_BY_REGIME"
            else:
                if abs(current_z) < exit_z:
                    signal = "EXIT_TAKE_PROFIT"
                elif abs(current_z) > stop_loss_z:
                    signal = "EXIT_STOP_LOSS"

            # Execute signals
            if signal.startswith("ENTER"):
                direction = "long" if signal == "ENTER_LONG" else "short"
                state.position = PaperPosition(
                    direction=direction,
                    entry_z=current_z,
                    entry_spread=current_spread,
                    entry_time=now.isoformat(),
                    entry_price_a=live_a,
                    entry_price_b=live_b,
                )
                cost = state.capital * state.position_size_pct * state.cost_bps / 10000
                state.equity -= cost

                msg = (
                    f"[{ts}] ** {signal} ** z={current_z:+.3f} regime={regime} "
                    f"HL={half_life:.0f} {sym_a}=${live_a:.2f} {sym_b}=${live_b:.2f}"
                )
                print(f"  {msg}")

                if use_telegram:
                    await send_telegram(
                        f"*NEXUS {pair_id} — {direction.upper()} ENTRY*\n"
                        f"Z-Score: `{current_z:+.3f}`\n"
                        f"Regime: `{regime}` | Half-Life: `{half_life:.0f}h`\n"
                        f"{sym_a}: `${live_a:.2f}` | {sym_b}: `${live_b:.2f}`"
                    )

            elif signal.startswith("EXIT"):
                pos = state.position
                spread_pnl = 0.0
                if pos.direction == "long":
                    spread_pnl = (current_spread - pos.entry_spread)
                else:
                    spread_pnl = (pos.entry_spread - current_spread)

                trade_pnl = spread_pnl * state.capital * state.position_size_pct
                cost = state.capital * state.position_size_pct * state.cost_bps / 10000
                net_pnl = trade_pnl - cost
                state.equity += net_pnl
                state.total_pnl += net_pnl
                state.total_trades += 1
                if net_pnl > 0:
                    state.winning_trades += 1

                state.peak_equity = max(state.peak_equity, state.equity)
                dd = (state.peak_equity - state.equity) / state.peak_equity
                state.max_drawdown = max(state.max_drawdown, dd)

                reason = "TP" if "PROFIT" in signal else "SL"
                trade_rec = {
                    "entry_time": pos.entry_time,
                    "exit_time": now.isoformat(),
                    "direction": pos.direction,
                    "entry_z": pos.entry_z,
                    "exit_z": current_z,
                    "pnl": round(net_pnl, 4),
                    "reason": reason,
                }
                state.trade_log.append(trade_rec)

                msg = (
                    f"[{ts}] ** EXIT ({reason}) ** pnl=${net_pnl:+.4f} "
                    f"z={current_z:+.3f} equity=${state.equity:.2f} "
                    f"trades={state.total_trades} WR={state.win_rate:.0%}"
                )
                print(f"  {msg}")

                if use_telegram:
                    emoji = "+" if net_pnl > 0 else ""
                    await send_telegram(
                        f"*NEXUS {pair_id} — EXIT ({reason})*\n"
                        f"P&L: `${emoji}{net_pnl:.4f}`\n"
                        f"Equity: `${state.equity:.2f}`\n"
                        f"Trades: `{state.total_trades}` | Win Rate: `{state.win_rate:.0%}`\n"
                        f"Max DD: `{state.max_drawdown:.2%}`"
                    )

                state.position = PaperPosition()

            else:
                # Periodic status line
                pos_str = f"pos={state.position.direction}" if state.is_in_position else "flat"
                blocked = " [REGIME BLOCKED]" if signal == "BLOCKED_BY_REGIME" else ""
                if cycle % 10 == 1:
                    print(
                        f"  [{ts}] z={current_z:+.3f} regime={regime} HL={half_life:.0f} "
                        f"{pos_str} eq=${state.equity:.2f} "
                        f"trades={state.total_trades}{blocked}"
                    )

            # Hourly Telegram status
            current_hour = now.hour
            if use_telegram and current_hour != last_status_hour and cycle > 1:
                last_status_hour = current_hour
                await send_telegram(
                    f"*NEXUS {pair_id} Hourly*\n"
                    f"Z: `{current_z:+.3f}` | Regime: `{regime}`\n"
                    f"Equity: `${state.equity:.2f}` | P&L: `${state.total_pnl:+.4f}`\n"
                    f"Trades: `{state.total_trades}` | WR: `{state.win_rate:.0%}`\n"
                    f"Position: `{state.position.direction or 'flat'}`"
                )

            await asyncio.sleep(poll_interval)

        except KeyboardInterrupt:
            print(f"\n  Monitor stopped. Final equity: ${state.equity:.2f}")
            print(f"  Total trades: {state.total_trades} | Win rate: {state.win_rate:.0%}")
            print(f"  Total P&L: ${state.total_pnl:+.4f} | Max DD: {state.max_drawdown:.2%}")
            if state.trade_log:
                print(f"\n  Trade log:")
                for t in state.trade_log:
                    print(f"    {t['direction']:5s} z={t['entry_z']:+.2f}→{t['exit_z']:+.2f} "
                          f"pnl=${t['pnl']:+.4f} ({t['reason']})")
            if use_telegram:
                await send_telegram(
                    f"*NEXUS {pair_id} Monitor Stopped*\n"
                    f"Final Equity: `${state.equity:.2f}`\n"
                    f"Total P&L: `${state.total_pnl:+.4f}`\n"
                    f"Trades: `{state.total_trades}` | WR: `{state.win_rate:.0%}`"
                )
            break
        except Exception as e:
            print(f"  [{datetime.now(timezone.utc).strftime('%H:%M:%S')}] ERROR: {e}")
            await asyncio.sleep(poll_interval)


def main() -> None:
    parser = argparse.ArgumentParser(description="NEXUS Paper Trade Monitor")
    parser.add_argument("--pair", nargs=2, default=["AVAX", "INJ"],
                        metavar=("SYM_A", "SYM_B"))
    parser.add_argument("--entry-z", type=float, default=2.5)
    parser.add_argument("--exit-z", type=float, default=0.25)
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--interval", type=int, default=60,
                        help="Poll interval in seconds (default: 60)")
    parser.add_argument("--no-telegram", action="store_true")
    args = parser.parse_args()

    asyncio.run(monitor_loop(
        sym_a=args.pair[0],
        sym_b=args.pair[1],
        entry_z=args.entry_z,
        exit_z=args.exit_z,
        z_lookback=args.lookback,
        poll_interval=args.interval,
        use_telegram=not args.no_telegram,
    ))


if __name__ == "__main__":
    main()
