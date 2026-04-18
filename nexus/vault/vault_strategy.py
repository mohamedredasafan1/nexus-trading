"""Vault strategy — Hyperliquid Vault product logic and signal publishing."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

import structlog

from nexus.config import get_settings
from nexus.runtime.state import runtime_state
from nexus.models.signals import TradeSignal

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class VaultMetrics:
    """Vault performance metrics for depositors."""
    vault_address: str = ""
    total_tvl_usd: float = 0.0
    depositors: int = 0
    pnl_1d_pct: float = 0.0
    pnl_7d_pct: float = 0.0
    pnl_30d_pct: float = 0.0
    pnl_inception_pct: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    active_pairs: int = 0
    last_trade_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


@dataclass(slots=True)
class SignalPublication:
    """A published signal for the marketplace."""
    signal: TradeSignal
    published_ts: float = 0.0
    subscribers_notified: int = 0
    copyers: int = 0

    def __post_init__(self) -> None:
        if self.published_ts == 0:
            self.published_ts = time.time()


class VaultStrategy:
    """
    Hyperliquid Vault product strategy.

    Phase 1: Signal Marketplace — publish trade signals, build track record
    Phase 2: Managed Vault — accept deposits, trade on behalf of depositors
    Phase 3: Token — launch NEXUS token with fee-sharing

    Revenue model:
    - 10% performance fee on profitable months
    - Signal subscription revenue
    - Maker rebate sharing
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._metrics = VaultMetrics(
            vault_address=self._settings.hyperliquid_vault_address or "",
        )
        self._published_signals: list[SignalPublication] = []
        self._daily_returns: list[float] = []

    @property
    def metrics(self) -> VaultMetrics:
        return self._metrics

    async def publish_signal(self, signal: TradeSignal) -> SignalPublication:
        """Publish a trade signal to the marketplace."""
        pub = SignalPublication(signal=signal)

        # Store for track record
        self._published_signals.append(pub)
        if len(self._published_signals) > 1000:
            self._published_signals = self._published_signals[-500:]

        logger.info(
            "signal_published",
            pair=signal.pair,
            direction=signal.direction,
            confidence=signal.confidence.value,
            z_score=signal.z_score,
        )

        # Notify subscribers (webhook, telegram, etc.)
        pub.subscribers_notified = await self._notify_subscribers(signal)

        return pub

    async def _notify_subscribers(self, signal: TradeSignal) -> int:
        """Notify signal subscribers via configured channels."""
        notified = 0

        # Telegram notification
        if self._settings.signal_publishing_enabled and self._settings.has_telegram:
            try:
                from nexus.observability.telegram_condor import TelegramCondor
                condor = TelegramCondor()
                pair_str = f"{signal.pair[0]}/{signal.pair[1]}"
                confidence_emoji = {"very_high": "🔥", "high": "✅", "medium": "📊", "low": "⚠️", "very_low": "❌"}.get(signal.confidence.value, "📊")

                msg = (
                    f"📡 *NEXUS Signal*\n\n"
                    f"Pair: *{pair_str}*\n"
                    f"Direction: {signal.direction}\n"
                    f"Confidence: {confidence_emoji} {signal.confidence.value}\n"
                    f"Z-Score: {signal.z_score:+.3f}\n"
                    f"Hedge Ratio: {signal.hedge_ratio:.4f}\n"
                    f"Regime: {signal.regime.value if hasattr(signal.regime, 'value') else signal.regime}\n"
                    f"Entry A: ${signal.entry_price_a:,.2f}\n"
                    f"Entry B: ${signal.entry_price_b:,.2f}"
                )
                await condor.send_alert(msg)
                notified += 1
            except Exception as e:
                logger.debug("signal_notify_failed", error=str(e))

        return notified

    def update_vault_metrics(self) -> VaultMetrics:
        """Update vault metrics from runtime state."""
        snap = runtime_state.snapshot()

        self._metrics.pnl_1d_pct = snap.get("daily_pnl_pct", 0.0)
        self._metrics.max_drawdown_pct = snap.get("drawdown_pct", 0.0)
        self._metrics.active_pairs = snap.get("open_pairs", 0)
        self._metrics.total_tvl_usd = snap.get("equity_usd", 0.0)

        # Track daily returns for Sharpe/Sortino
        daily_ret = snap.get("daily_pnl_pct", 0.0)
        self._daily_returns.append(daily_ret)
        if len(self._daily_returns) > 365:
            self._daily_returns = self._daily_returns[-365:]

        if len(self._daily_returns) >= 30:
            import numpy as np
            returns = np.array(self._daily_returns, dtype=float)
            mean_ret = float(np.mean(returns))
            std_ret = float(np.std(returns))
            downside = returns[returns < 0]
            downside_std = float(np.std(downside)) if len(downside) > 0 else 1e-6

            self._metrics.sharpe_ratio = float(np.sqrt(365) * mean_ret / (std_ret + 1e-12))
            self._metrics.sortino_ratio = float(np.sqrt(365) * mean_ret / (downside_std + 1e-12))
            self._metrics.pnl_inception_pct = float(np.sum(returns))

        return self._metrics

    def get_track_record(self, limit: int = 50) -> list[dict[str, Any]]:
        """Get published signal track record."""
        records: list[dict[str, Any]] = []
        for pub in self._published_signals[-limit:]:
            records.append({
                "pair": pub.signal.pair,
                "direction": pub.signal.direction,
                "confidence": pub.signal.confidence.value,
                "z_score": pub.signal.z_score,
                "hedge_ratio": pub.signal.hedge_ratio,
                "published_ts": pub.published_ts,
                "subscribers_notified": pub.subscribers_notified,
            })
        return records

    def compute_performance_fee(
        self,
        month_pnl: float,
        fee_pct: float = 0.10,
        high_water_mark: float = 0.0,
    ) -> dict[str, float]:
        """Compute 10% performance fee with high-water mark."""
        if month_pnl <= 0 or month_pnl <= high_water_mark:
            return {"fee_usd": 0.0, "pnl_after_fee": month_pnl, "hwm": high_water_mark}

        pnl_above_hwm = month_pnl - high_water_mark
        fee = pnl_above_hwm * fee_pct
        new_hwm = month_pnl

        return {
            "fee_usd": round(fee, 2),
            "pnl_after_fee": round(month_pnl - fee, 2),
            "hwm": new_hwm,
            "fee_pct": fee_pct,
        }
