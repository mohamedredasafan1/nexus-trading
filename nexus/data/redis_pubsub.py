"""Redis pub-sub bus — sub-millisecond event fan-out for market data and signals.

Central message bus for NEXUS:
- Hyperliquid WebSocket → Redis → all subscriber agents (20ms target)
- Binance WebSocket → Redis → data layer
- Agent signals → Redis → execution engine
- System events → Redis → observability layer

Reference: Redis pub-sub, co-located on Railway with Hyperliquid gateway
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Callable

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


# Channel naming convention
class Channels:
    """Standard channel names for NEXUS Redis pub-sub."""
    TICK_L2 = "nexus:tick:l2:{symbol}"
    TICK_TRADE = "nexus:tick:trade:{symbol}"
    FUNDING = "nexus:funding:{symbol}"
    SPREAD_SIGNAL = "nexus:spread:signal:{pair_id}"
    Z_SCORE = "nexus:zscore:{pair_id}"
    REGIME = "nexus:regime"
    AGENT_DECISION = "nexus:agent:decision"
    RISK_ALERT = "nexus:risk:alert"
    ORDER_UPDATE = "nexus:order:update"
    FILL = "nexus:fill"
    CIRCUIT_BREAKER = "nexus:circuit_breaker"
    SYSTEM_EVENT = "nexus:system:event"
    HEARTBEAT = "nexus:heartbeat"

    @classmethod
    def tick_l2(cls, symbol: str) -> str:
        return cls.TICK_L2.format(symbol=symbol)

    @classmethod
    def funding(cls, symbol: str) -> str:
        return cls.FUNDING.format(symbol=symbol)

    @classmethod
    def spread_signal(cls, pair_id: str) -> str:
        return cls.SPREAD_SIGNAL.format(pair_id=pair_id)

    @classmethod
    def z_score(cls, pair_id: str) -> str:
        return cls.Z_SCORE.format(pair_id=pair_id)


class RedisBus:
    """
    Production Redis pub-sub bus with auto-reconnect.

    Usage:
        bus = RedisBus()
        await bus.connect()

        # Publish
        await bus.publish("nexus:tick:l2:ETH-PERP", {"bid": 3000.5, "ask": 3001.0})

        # Subscribe
        async def handler(channel, data):
            print(f"Received on {channel}: {data}")
        await bus.subscribe("nexus:tick:l2:*", handler)
    """

    def __init__(self, url: str | None = None) -> None:
        cfg = get_settings()
        self._url = url or getattr(cfg, "redis_url", "redis://localhost:6379")
        self._redis: Any = None
        self._pubsub: Any = None
        self._subscriptions: dict[str, list[Callable]] = {}
        self._connected = False
        self._message_count = 0
        self._reconnect_count = 0
        self._listener_task: asyncio.Task | None = None

    async def connect(self) -> None:
        """Connect to Redis with automatic reconnection."""
        try:
            import redis.asyncio as aioredis
            self._redis = aioredis.from_url(
                self._url,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_keepalive=True,
                retry_on_timeout=True,
            )
            await self._redis.ping()
            self._pubsub = self._redis.pubsub()
            self._connected = True
            logger.info("redis_connected", url=self._url.split("@")[-1])
        except ImportError:
            logger.info("redis_not_installed", hint="pip install redis[hiredis]")
            self._connected = False
        except Exception as e:
            logger.warning("redis_connect_failed", error=str(e))
            self._connected = False

    async def publish(self, channel: str, data: dict[str, Any]) -> int:
        """Publish a message to a channel. Returns subscriber count."""
        if not self._connected or not self._redis:
            return 0
        try:
            payload = json.dumps(data, default=str)
            count = await self._redis.publish(channel, payload)
            self._message_count += 1
            return count
        except Exception as e:
            logger.warning("redis_publish_error", channel=channel, error=str(e))
            await self._try_reconnect()
            return 0

    async def subscribe(
        self,
        pattern: str,
        handler: Callable[[str, dict[str, Any]], Any],
    ) -> None:
        """Subscribe to a channel pattern with a handler function."""
        if pattern not in self._subscriptions:
            self._subscriptions[pattern] = []
        self._subscriptions[pattern].append(handler)

        if self._connected and self._pubsub:
            try:
                if "*" in pattern:
                    await self._pubsub.psubscribe(pattern)
                else:
                    await self._pubsub.subscribe(pattern)

                # Start listener if not running
                if self._listener_task is None or self._listener_task.done():
                    self._listener_task = asyncio.create_task(self._listen())
            except Exception as e:
                logger.warning("redis_subscribe_error", pattern=pattern, error=str(e))

    async def unsubscribe(self, pattern: str) -> None:
        """Unsubscribe from a channel pattern."""
        self._subscriptions.pop(pattern, None)
        if self._connected and self._pubsub:
            try:
                if "*" in pattern:
                    await self._pubsub.punsubscribe(pattern)
                else:
                    await self._pubsub.unsubscribe(pattern)
            except Exception:
                pass

    async def _listen(self) -> None:
        """Background listener for pub-sub messages."""
        while self._connected and self._pubsub:
            try:
                message = await self._pubsub.get_message(
                    ignore_subscribe_messages=True, timeout=1.0
                )
                if message and message.get("type") in ("message", "pmessage"):
                    channel = message.get("channel", "")
                    pattern = message.get("pattern", channel)
                    try:
                        data = json.loads(message["data"])
                    except (json.JSONDecodeError, TypeError):
                        data = {"raw": message["data"]}

                    # Dispatch to all matching handlers
                    for pat, handlers in self._subscriptions.items():
                        if pat == channel or pat == pattern:
                            for handler in handlers:
                                try:
                                    result = handler(channel, data)
                                    if asyncio.iscoroutine(result):
                                        await result
                                except Exception as e:
                                    logger.warning(
                                        "redis_handler_error",
                                        channel=channel,
                                        error=str(e),
                                    )
                    self._message_count += 1

                await asyncio.sleep(0.001)  # 1ms poll
            except Exception as e:
                logger.warning("redis_listener_error", error=str(e))
                await self._try_reconnect()
                break

    async def _try_reconnect(self) -> None:
        """Attempt reconnection with exponential backoff."""
        self._connected = False
        for attempt in range(5):
            delay = 2 ** attempt
            logger.info("redis_reconnecting", attempt=attempt + 1, delay=delay)
            await asyncio.sleep(delay)
            try:
                await self.connect()
                if self._connected:
                    self._reconnect_count += 1
                    # Re-subscribe
                    for pattern in self._subscriptions:
                        if "*" in pattern:
                            await self._pubsub.psubscribe(pattern)
                        else:
                            await self._pubsub.subscribe(pattern)
                    self._listener_task = asyncio.create_task(self._listen())
                    return
            except Exception:
                continue

    # ── Convenience Publishers ───────────────────────────────────────────────

    async def publish_tick(self, symbol: str, bid: float, ask: float, ts: float | None = None) -> int:
        return await self.publish(Channels.tick_l2(symbol), {
            "symbol": symbol, "bid": bid, "ask": ask, "ts": ts or time.time(),
        })

    async def publish_z_score(self, pair_id: str, z: float, spread: float, hr: float) -> int:
        return await self.publish(Channels.z_score(pair_id), {
            "pair_id": pair_id, "z_score": z, "spread": spread, "hedge_ratio": hr,
            "ts": time.time(),
        })

    async def publish_signal(self, pair_id: str, signal_type: str, data: dict[str, Any]) -> int:
        return await self.publish(Channels.spread_signal(pair_id), {
            "pair_id": pair_id, "signal_type": signal_type, "ts": time.time(), **data,
        })

    async def publish_regime(self, regime: str, confidence: float) -> int:
        return await self.publish(Channels.REGIME, {
            "regime": regime, "confidence": confidence, "ts": time.time(),
        })

    async def publish_risk_alert(self, alert_type: str, details: dict[str, Any]) -> int:
        return await self.publish(Channels.RISK_ALERT, {
            "alert_type": alert_type, "ts": time.time(), **details,
        })

    async def publish_heartbeat(self) -> int:
        return await self.publish(Channels.HEARTBEAT, {
            "ts": time.time(), "messages": self._message_count,
        })

    # ── Status ───────────────────────────────────────────────────────────────

    async def close(self) -> None:
        if self._pubsub:
            await self._pubsub.close()
        if self._redis:
            await self._redis.close()
        self._connected = False

    def status(self) -> dict[str, Any]:
        return {
            "connected": self._connected,
            "url": self._url.split("@")[-1] if self._url else "",
            "subscriptions": list(self._subscriptions.keys()),
            "message_count": self._message_count,
            "reconnect_count": self._reconnect_count,
        }
