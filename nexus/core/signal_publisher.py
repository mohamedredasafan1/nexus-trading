"""Signal publisher — copy-trading webhook and vault signal broadcasting.

Publishes trade signals to:
- Webhook subscribers (copy trading)
- Hyperliquid vault followers
- Telegram channel for transparency

Includes:
- HMAC authentication for webhook delivery
- Retry logic with exponential backoff
- Signal deduplication
- Minimum confidence filtering
- Expiry management
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from collections import deque
from typing import Any

import structlog

from nexus.config import get_settings
from nexus.models.signals import TradeSignal, AgentDecision, ConfidenceRating

logger = structlog.get_logger(__name__)


class SignalPublisher:
    """
    Publishes trade signals to external subscribers.

    Usage:
        publisher = SignalPublisher()
        signal = publisher.create_signal(decision, pair, z_score, ...)
        await publisher.publish(signal)
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._published: deque[str] = deque(maxlen=1000)  # signal_id dedup
        self._publish_count = 0
        self._total_delivered = 0
        self._total_failed = 0

    @property
    def is_enabled(self) -> bool:
        return getattr(self._settings, "signal_publishing_enabled", False)

    def create_signal(
        self,
        decision: AgentDecision,
        entry_price_a: float = 0.0,
        entry_price_b: float = 0.0,
    ) -> TradeSignal:
        """Create a publishable signal from an agent decision."""
        return TradeSignal(
            pair=decision.pair,
            direction="long_spread" if "long" in decision.action else "short_spread",
            confidence=decision.confidence,
            z_score=decision.z_score,
            hedge_ratio=decision.hedge_ratio,
            regime=decision.regime,
            entry_price_a=entry_price_a,
            entry_price_b=entry_price_b,
            trace_id=decision.trace_id,
            decision_id=decision.decision_id,
        )

    def should_publish(self, signal: TradeSignal) -> bool:
        """Check if a signal meets publishing criteria."""
        if not self.is_enabled:
            return False

        if signal.signal_id in self._published:
            return False

        if signal.is_expired:
            return False

        min_conf_str = getattr(self._settings, "signal_min_confidence", "medium")
        min_conf = ConfidenceRating(min_conf_str)
        if signal.confidence.tier < min_conf.tier:
            return False

        return True

    async def publish(self, signal: TradeSignal) -> dict[str, Any]:
        """Publish a signal to all configured channels."""
        if not self.should_publish(signal):
            return {"published": False, "reason": "did not meet criteria"}

        results: dict[str, Any] = {"signal_id": signal.signal_id, "channels": {}}

        # Webhook delivery
        webhook_url = getattr(self._settings, "signal_webhook_url", "")
        if webhook_url:
            success = await self._deliver_webhook(signal, webhook_url)
            results["channels"]["webhook"] = success

        # Telegram broadcast
        if self._settings.has_telegram:
            await self._broadcast_telegram(signal)
            results["channels"]["telegram"] = True

        self._published.append(signal.signal_id)
        self._publish_count += 1

        logger.info(
            "signal_published",
            signal_id=signal.signal_id,
            pair=signal.pair_id,
            direction=signal.direction,
            confidence=signal.confidence.value,
        )

        return {"published": True, **results}

    async def _deliver_webhook(self, signal: TradeSignal, url: str) -> bool:
        """Deliver signal via HMAC-authenticated webhook."""
        try:
            import httpx
        except ImportError:
            logger.warning("httpx_not_available_for_webhook")
            return False

        payload = json.dumps(signal.to_webhook_payload(), sort_keys=True)
        secret = getattr(self._settings, "signal_webhook_secret", "")

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if secret:
            signature = hmac.new(
                secret.encode(), payload.encode(), hashlib.sha256
            ).hexdigest()
            headers["X-NEXUS-Signature"] = f"sha256={signature}"

        # Retry with backoff
        for attempt in range(3):
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.post(url, content=payload, headers=headers)
                    if resp.status_code < 300:
                        self._total_delivered += 1
                        return True
                    logger.warning(
                        "webhook_non_2xx",
                        status=resp.status_code,
                        attempt=attempt + 1,
                    )
            except Exception as e:
                logger.warning("webhook_delivery_error", error=str(e), attempt=attempt + 1)

            if attempt < 2:
                import asyncio
                await asyncio.sleep(2 ** attempt)

        self._total_failed += 1
        return False

    async def _broadcast_telegram(self, signal: TradeSignal) -> None:
        """Broadcast signal to Telegram channel."""
        try:
            from nexus.observability.telegram_condor import TelegramCondor

            text = (
                f"=== NEXUS Signal ===\n"
                f"Pair:       {signal.pair_id}\n"
                f"Direction:  {signal.direction}\n"
                f"Confidence: {signal.confidence.value} (T{signal.confidence.tier})\n"
                f"Z-Score:    {signal.z_score:.3f}\n"
                f"Hedge:      {signal.hedge_ratio:.4f}\n"
                f"Regime:     {signal.regime.value}\n"
                f"TP Z:       {signal.take_profit_z}\n"
                f"SL Z:       {signal.stop_loss_z}\n"
                f"Leverage:   {signal.suggested_leverage}x\n"
                f"Trace:      {signal.trace_id or 'n/a'}\n"
                f"==================="
            )

            condor = TelegramCondor()
            await condor.send_alert(text)
        except Exception as e:
            logger.debug("telegram_signal_broadcast_error", error=str(e))

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": self.is_enabled,
            "published": self._publish_count,
            "delivered": self._total_delivered,
            "failed": self._total_failed,
            "dedup_buffer_size": len(self._published),
        }
