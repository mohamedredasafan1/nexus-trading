"""Continuous paper trade monitor for stat-arb pairs.

Runs in a loop:
  1. Fetches latest 1h klines from Binance
  2. Computes spread, z-score, and regime classification
  3. Generates entry/exit signals based on regime-filtered z-score
  4. Tracks paper P&L with transaction costs
  5. Sends Telegram alerts on entries, exits, and hourly status
  6. Logs every tick to CSV and trades to JSON for review

Usage:
    python scripts/paper_trade_monitor.py                          # AVAX-INJ defaults
    python scripts/paper_trade_monitor.py --pair BTC LINK          # custom pair
    python scripts/paper_trade_monitor.py --interval 300           # poll every 5 min
    python scripts/paper_trade_monitor.py --no-telegram            # disable alerts
    python scripts/paper_trade_monitor.py --aggressive             # trade in NEUTRAL too
"""

from __future__ import annotations

import argparse
import asyncio
import csv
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

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)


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


def compute_regime_detailed(spread_values: np.ndarray, window: int = 120) -> dict:
    """Compute current regime with full indicator values."""
    from nexus.quant.regime_backtest import (
        _rolling_hurst, _rolling_variance_ratio, _rolling_adf_pvalue,
        classify_regime,
    )
    if len(spread_values) < window + 20:
        return {"regime": "NEUTRAL", "hurst": 0.5, "vr": 1.0, "adf_pval": 1.0}

    hurst = _rolling_hurst(spread_values, window)
    vr = _rolling_variance_ratio(spread_values, window)
    adf = _rolling_adf_pvalue(spread_values, window, step=10)

    regime = classify_regime(hurst[-1], vr[-1], adf[-1])
    return {
        "regime": regime,
        "hurst": float(hurst[-1]),
        "vr": float(vr[-1]),
        "adf_pval": float(adf[-1]),
    }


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


def init_tick_log(pair_id: str) -> Path:
    """Create CSV tick log with headers."""
    log_path = LOG_DIR / f"monitor_{pair_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp", "cycle", "z_score", "spread", "regime",
            "hurst", "vr", "adf_pval", "half_life",
            "price_a", "price_b", "signal", "position",
            "equity", "pnl_total", "trades", "win_rate",
        ])
    return log_path


def write_tick(log_path: Path, row: dict) -> None:
    """Append one tick to CSV log."""
    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            row["timestamp"], row["cycle"], f"{row['z_score']:.4f}",
            f"{row['spread']:.6f}", row["regime"],
            f"{row['hurst']:.4f}", f"{row['vr']:.4f}", f"{row['adf_pval']:.4f}",
            f"{row['half_life']:.1f}",
            f"{row['price_a']:.4f}", f"{row['price_b']:.4f}",
            row["signal"], row["position"],
            f"{row['equity']:.4f}", f"{row['pnl_total']:.4f}",
            row["trades"], f"{row['win_rate']:.2f}",
        ])


def save_trade_log(pair_id: str, trade_log: list[dict]) -> Path:
    """Save trade log as JSON."""
    log_path = LOG_DIR / f"trades_{pair_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(log_path, "w") as f:
        json.dump(trade_log, f, indent=2)
    return log_path


async def monitor_loop(
    sym_a: str,
    sym_b: str,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_loss_z: float = 4.0,
    z_lookback: int = 30,
    poll_interval: int = 60,
    use_telegram: bool = True,
    aggressive: bool = False,
) -> None:
    """Continuous paper trade monitoring loop.

    In default mode, only enters during MEAN_REVERTING regime.
    With --aggressive, also enters during NEUTRAL (but never TRENDING).
    """

    pair_id = f"{sym_a}-{sym_b}"
    state = PaperTradeState(pair_id=pair_id)
    cycle = 0
    last_status_hour = -1

    tick_log_path = init_tick_log(pair_id)

    allowed_regimes = {"MEAN_REVERTING"}
    if aggressive:
        allowed_regimes.add("NEUTRAL")

    print(f"\n{'='*65}")
    print(f"  NEXUS Paper Trade Monitor — {pair_id}")
    print(f"  Entry Z: {entry_z} | Exit Z: {exit_z} | Stop: {stop_loss_z}")
    print(f"  Lookback: {z_lookback} | Poll: {poll_interval}s")
    print(f"  Telegram: {'ON' if use_telegram else 'OFF'}")
    print(f"  Mode: {'AGGRESSIVE (MR+NEUTRAL)' if aggressive else 'CONSERVATIVE (MR only)'}")
    print(f"  Tick log: {tick_log_path}")
    print(f"{'='*65}\n")

    if use_telegram:
        mode = "Aggressive" if aggressive else "Conservative"
        await send_telegram(
            f"*NEXUS Paper Monitor Started*\n"
            f"Pair: `{pair_id}` | Mode: `{mode}`\n"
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

            # Regime with full details
            regime_info = compute_regime_detailed(spread, window=120)
            regime = regime_info["regime"]
            half_life = compute_half_life(spread[-120:])

            # Live prices
            live_a = float(pa.iloc[-1])
            live_b = float(pb.iloc[-1])

            # Signal logic
            signal = "HOLD"

            if not state.is_in_position:
                if current_z < -entry_z and regime in allowed_regimes and half_life < 100:
                    signal = "ENTER_LONG"
                elif current_z > entry_z and regime in allowed_regimes and half_life < 100:
                    signal = "ENTER_SHORT"
                elif (current_z < -entry_z or current_z > entry_z) and regime not in allowed_regimes:
                    signal = "BLOCKED_BY_REGIME"
                elif (current_z < -entry_z or current_z > entry_z) and half_life >= 100:
                    signal = "BLOCKED_BY_HALFLIFE"
            else:
                if abs(current_z) < exit_z:
                    signal = "EXIT_TAKE_PROFIT"
                elif abs(current_z) > stop_loss_z:
                    signal = "EXIT_STOP_LOSS"

            # Log every tick to CSV
            write_tick(tick_log_path, {
                "timestamp": now.isoformat(),
                "cycle": cycle,
                "z_score": current_z,
                "spread": current_spread,
                "regime": regime,
                "hurst": regime_info["hurst"],
                "vr": regime_info["vr"],
                "adf_pval": regime_info["adf_pval"],
                "half_life": half_life,
                "price_a": live_a,
                "price_b": live_b,
                "signal": signal,
                "position": state.position.direction or "flat",
                "equity": state.equity,
                "pnl_total": state.total_pnl,
                "trades": state.total_trades,
                "win_rate": state.win_rate,
            })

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
                    f"H={regime_info['hurst']:.3f} VR={regime_info['vr']:.3f} "
                    f"HL={half_life:.0f} {sym_a}=${live_a:.2f} {sym_b}=${live_b:.4f}"
                )
                print(f"  {msg}")

                if use_telegram:
                    await send_telegram(
                        f"*NEXUS {pair_id} — {direction.upper()} ENTRY*\n"
                        f"Z-Score: `{current_z:+.3f}`\n"
                        f"Regime: `{regime}` | Hurst: `{regime_info['hurst']:.3f}`\n"
                        f"Half-Life: `{half_life:.0f}h`\n"
                        f"{sym_a}: `${live_a:.2f}` | {sym_b}: `${live_b:.4f}`"
                    )

            elif signal.startswith("EXIT"):
                pos = state.position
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
                    "entry_z": round(pos.entry_z, 4),
                    "exit_z": round(current_z, 4),
                    "pnl": round(net_pnl, 4),
                    "reason": reason,
                    "regime_at_entry": regime,
                    "hold_duration_s": (now - datetime.fromisoformat(pos.entry_time)).total_seconds(),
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
                # Print status every tick so user sees activity
                pos_str = f"pos={state.position.direction}" if state.is_in_position else "flat"
                blocked = ""
                if signal == "BLOCKED_BY_REGIME":
                    blocked = f" [BLOCKED: regime={regime}]"
                elif signal == "BLOCKED_BY_HALFLIFE":
                    blocked = f" [BLOCKED: HL={half_life:.0f}]"

                print(
                    f"  [{ts}] z={current_z:+.3f} H={regime_info['hurst']:.3f} "
                    f"VR={regime_info['vr']:.3f} regime={regime} HL={half_life:.0f} "
                    f"{pos_str} eq=${state.equity:.2f}{blocked}"
                )

            # Hourly Telegram status
            current_hour = now.hour
            if use_telegram and current_hour != last_status_hour and cycle > 1:
                last_status_hour = current_hour
                await send_telegram(
                    f"*NEXUS {pair_id} Hourly*\n"
                    f"Z: `{current_z:+.3f}` | Regime: `{regime}`\n"
                    f"Hurst: `{regime_info['hurst']:.3f}` | VR: `{regime_info['vr']:.3f}`\n"
                    f"Equity: `${state.equity:.2f}` | P&L: `${state.total_pnl:+.4f}`\n"
                    f"Trades: `{state.total_trades}` | WR: `{state.win_rate:.0%}`\n"
                    f"Position: `{state.position.direction or 'flat'}`"
                )

            await asyncio.sleep(poll_interval)

        except KeyboardInterrupt:
            print(f"\n{'='*65}")
            print(f"  Monitor stopped.")
            print(f"  Final equity: ${state.equity:.2f}")
            print(f"  Total trades: {state.total_trades} | Win rate: {state.win_rate:.0%}")
            print(f"  Total P&L: ${state.total_pnl:+.4f} | Max DD: {state.max_drawdown:.2%}")
            if state.trade_log:
                trade_path = save_trade_log(pair_id, state.trade_log)
                print(f"  Trade log saved: {trade_path}")
                print(f"\n  Trades:")
                for t in state.trade_log:
                    print(f"    {t['direction']:5s} z={t['entry_z']:+.2f}->{t['exit_z']:+.2f} "
                          f"pnl=${t['pnl']:+.4f} ({t['reason']})")
            print(f"  Tick log: {tick_log_path}")
            print(f"{'='*65}")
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
    parser.add_argument("--entry-z", type=float, default=2.0,
                        help="Z-score entry threshold (default: 2.0)")
    parser.add_argument("--exit-z", type=float, default=0.5,
                        help="Z-score exit threshold (default: 0.5)")
    parser.add_argument("--stop-loss-z", type=float, default=4.0)
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--interval", type=int, default=60,
                        help="Poll interval in seconds (default: 60)")
    parser.add_argument("--no-telegram", action="store_true")
    parser.add_argument("--aggressive", action="store_true",
                        help="Also trade in NEUTRAL regime (not just MR)")
    args = parser.parse_args()

    asyncio.run(monitor_loop(
        sym_a=args.pair[0],
        sym_b=args.pair[1],
        entry_z=args.entry_z,
        exit_z=args.exit_z,
        stop_loss_z=args.stop_loss_z,
        z_lookback=args.lookback,
        poll_interval=args.interval,
        use_telegram=not args.no_telegram,
        aggressive=args.aggressive,
    ))


if __name__ == "__main__":
    main()
