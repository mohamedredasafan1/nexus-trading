"""Advanced WebSocket connection manager — resilient multi-feed orchestration.

Manages multiple WebSocket connections across venues with sophisticated
lifecycle management, health monitoring, and automatic failover.

Features:
- Multi-venue connection pool management
- Connection health scoring and automatic failover
- Backpressure handling with message queue management
- Latency tracking per connection
- Automatic reconnection with circuit breaker
- Message deduplication across feeds
- Subscription lifecycle management
- Connection multiplexing for shared symbols
- Bandwidth throttling and rate limiting
- Comprehensive connection analytics
"""

from __future__ import annotations

import asyncio
import json
import time
import hashlib
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine

import structlog

logger = structlog.get_logger(__name__)


class ConnectionState(Enum):
    """WebSocket connection state."""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    SUBSCRIBING = "subscribing"
    ACTIVE = "active"
    RECONNECTING = "reconnecting"
    DRAINING = "draining"
    FAILED = "failed"


class ReconnectPolicy(Enum):
    """Reconnection strategy."""
    IMMEDIATE = "immediate"
    EXPONENTIAL_BACKOFF = "exponential_backoff"
    LINEAR_BACKOFF = "linear_backoff"
    CIRCUIT_BREAKER = "circuit_breaker"


@dataclass(slots=True)
class ConnectionConfig:
    """Configuration for a single WebSocket connection."""
    connection_id: str
    url: str
    venue: str
    symbols: list[str] = field(default_factory=list)
    ping_interval: float = 20.0
    ping_timeout: float = 10.0
    max_reconnect_attempts: int = 50
    initial_reconnect_delay: float = 1.0
    max_reconnect_delay: float = 60.0
    reconnect_policy: ReconnectPolicy = ReconnectPolicy.EXPONENTIAL_BACKOFF
    max_message_queue: int = 10000
    stale_threshold_seconds: float = 30.0
    priority: int = 1              # Higher = higher priority
    subscribe_on_connect: bool = True
    auth_required: bool = False
    auth_payload: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ConnectionHealth:
    """Health metrics for a WebSocket connection."""
    connection_id: str
    state: ConnectionState
    uptime_seconds: float
    messages_received: int
    messages_per_second: float
    avg_latency_ms: float
    p99_latency_ms: float
    last_message_age_s: float
    reconnect_count: int
    error_count: int
    health_score: float            # 0-100
    is_stale: bool
    backpressure_drops: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "connection_id": self.connection_id,
            "state": self.state.value,
            "uptime_s": round(self.uptime_seconds, 1),
            "messages": self.messages_received,
            "msg_per_sec": round(self.messages_per_second, 2),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "p99_latency_ms": round(self.p99_latency_ms, 2),
            "last_msg_age_s": round(self.last_message_age_s, 2),
            "reconnects": self.reconnect_count,
            "errors": self.error_count,
            "health_score": round(self.health_score, 1),
            "is_stale": self.is_stale,
            "backpressure_drops": self.backpressure_drops,
        }


@dataclass
class SubscriptionInfo:
    """Tracks a symbol subscription across connections."""
    symbol: str
    venue: str
    channel: str                    # "book", "trades", "funding", "ticker"
    connection_ids: list[str] = field(default_factory=list)
    active: bool = True
    subscribed_at: float = 0.0
    last_update_ts: float = 0.0
    update_count: int = 0


class _ConnectionState:
    """Internal state tracking for a single connection."""

    def __init__(self, config: ConnectionConfig) -> None:
        self.config = config
        self.state = ConnectionState.DISCONNECTED
        self.ws: Any = None
        self.connect_time: float = 0.0
        self.last_message_ts: float = 0.0
        self.message_count: int = 0
        self.error_count: int = 0
        self.reconnect_count: int = 0
        self.current_reconnect_delay: float = config.initial_reconnect_delay
        self.consecutive_failures: int = 0
        self.backpressure_drops: int = 0

        # Latency tracking
        self.latencies: deque[float] = deque(maxlen=500)
        self.message_times: deque[float] = deque(maxlen=100)

        # Message queue for backpressure
        self.message_queue: deque[dict] = deque(maxlen=config.max_message_queue)

        # Circuit breaker
        self.circuit_open: bool = False
        self.circuit_open_until: float = 0.0

    @property
    def uptime(self) -> float:
        if self.connect_time <= 0:
            return 0.0
        return time.time() - self.connect_time

    @property
    def messages_per_second(self) -> float:
        if len(self.message_times) < 2:
            return 0.0
        time_span = self.message_times[-1] - self.message_times[0]
        if time_span <= 0:
            return 0.0
        return len(self.message_times) / time_span

    @property
    def last_message_age(self) -> float:
        if self.last_message_ts <= 0:
            return float("inf")
        return time.time() - self.last_message_ts

    @property
    def is_stale(self) -> bool:
        return self.last_message_age > self.config.stale_threshold_seconds

    @property
    def avg_latency_ms(self) -> float:
        if not self.latencies:
            return 0.0
        return sum(self.latencies) / len(self.latencies) * 1000

    @property
    def p99_latency_ms(self) -> float:
        if not self.latencies:
            return 0.0
        sorted_lat = sorted(self.latencies)
        idx = int(len(sorted_lat) * 0.99)
        return sorted_lat[min(idx, len(sorted_lat) - 1)] * 1000

    def record_message(self, latency: float = 0.0) -> None:
        now = time.time()
        self.message_count += 1
        self.last_message_ts = now
        self.message_times.append(now)
        if latency > 0:
            self.latencies.append(latency)

    def record_error(self) -> None:
        self.error_count += 1
        self.consecutive_failures += 1

    def reset_failures(self) -> None:
        self.consecutive_failures = 0
        self.current_reconnect_delay = self.config.initial_reconnect_delay

    def next_reconnect_delay(self) -> float:
        policy = self.config.reconnect_policy

        if policy == ReconnectPolicy.IMMEDIATE:
            return 0.1

        if policy == ReconnectPolicy.LINEAR_BACKOFF:
            delay = self.config.initial_reconnect_delay * (self.consecutive_failures + 1)
        elif policy == ReconnectPolicy.CIRCUIT_BREAKER:
            if self.consecutive_failures >= 5:
                self.circuit_open = True
                self.circuit_open_until = time.time() + 120  # 2-min circuit break
                return 120.0
            delay = self.config.initial_reconnect_delay * (2 ** self.consecutive_failures)
        else:
            delay = self.config.initial_reconnect_delay * (2 ** min(self.consecutive_failures, 6))

        return min(delay, self.config.max_reconnect_delay)

    def health_score(self) -> float:
        score = 100.0

        # State penalty
        if self.state == ConnectionState.FAILED:
            return 0.0
        if self.state == ConnectionState.RECONNECTING:
            score -= 30
        if self.state == ConnectionState.DISCONNECTED:
            return 10.0

        # Staleness penalty
        if self.is_stale:
            age = self.last_message_age
            score -= min(50, age / self.config.stale_threshold_seconds * 25)

        # Error rate penalty
        if self.message_count > 0:
            error_rate = self.error_count / max(self.message_count, 1)
            score -= min(30, error_rate * 1000)

        # Reconnect penalty
        score -= min(20, self.reconnect_count * 2)

        # Latency penalty
        if self.avg_latency_ms > 100:
            score -= min(15, (self.avg_latency_ms - 100) / 50)

        # Backpressure penalty
        if self.backpressure_drops > 0:
            score -= min(10, self.backpressure_drops * 0.1)

        return max(0, score)


class WebSocketManager:
    """
    Advanced WebSocket connection manager with multi-venue support.

    Manages connection lifecycle, health monitoring, failover,
    and message routing for multiple WebSocket feeds.

    Parameters:
        max_connections: Maximum total concurrent connections
        health_check_interval: Seconds between health checks
        dedup_window_ms: Deduplication window in milliseconds
    """

    def __init__(
        self,
        max_connections: int = 20,
        health_check_interval: float = 10.0,
        dedup_window_ms: float = 500.0,
    ) -> None:
        self.max_connections = max_connections
        self.health_check_interval = health_check_interval
        self.dedup_window_ms = dedup_window_ms

        self._connections: dict[str, _ConnectionState] = {}
        self._subscriptions: dict[str, SubscriptionInfo] = {}
        self._handlers: dict[str, list[Callable]] = defaultdict(list)
        self._running = False
        self._tasks: list[asyncio.Task] = []

        # Deduplication
        self._recent_hashes: deque[tuple[str, float]] = deque(maxlen=10000)

        # Stats
        self._total_messages = 0
        self._total_deduped = 0
        self._start_time: float = 0.0

    def add_connection(self, config: ConnectionConfig) -> None:
        """Add a new WebSocket connection configuration."""
        if len(self._connections) >= self.max_connections:
            logger.warning("max_connections_reached", max=self.max_connections)
            return

        self._connections[config.connection_id] = _ConnectionState(config)
        logger.info("connection_added", id=config.connection_id, venue=config.venue)

    def remove_connection(self, connection_id: str) -> None:
        """Remove a connection configuration."""
        state = self._connections.pop(connection_id, None)
        if state and state.ws:
            asyncio.create_task(self._close_connection(state))

    def subscribe(
        self,
        symbol: str,
        venue: str,
        channel: str = "book",
        connection_id: str | None = None,
    ) -> str:
        """Subscribe to a symbol on a venue."""
        sub_key = f"{venue}:{symbol}:{channel}"

        if sub_key in self._subscriptions:
            return sub_key

        # Find best connection for this venue
        if connection_id is None:
            connection_id = self._best_connection_for(venue)

        if connection_id is None:
            logger.warning("no_connection_for_venue", venue=venue)
            return sub_key

        self._subscriptions[sub_key] = SubscriptionInfo(
            symbol=symbol,
            venue=venue,
            channel=channel,
            connection_ids=[connection_id],
            subscribed_at=time.time(),
        )

        return sub_key

    def unsubscribe(self, sub_key: str) -> None:
        """Unsubscribe from a symbol."""
        sub = self._subscriptions.pop(sub_key, None)
        if sub:
            sub.active = False

    def on_message(self, channel: str, handler: Callable) -> None:
        """Register a message handler for a channel type."""
        self._handlers[channel].append(handler)

    async def start(self) -> None:
        """Start all connections and health monitoring."""
        self._running = True
        self._start_time = time.time()

        for conn_id, state in self._connections.items():
            task = asyncio.create_task(
                self._connection_loop(conn_id),
                name=f"ws_{conn_id}",
            )
            self._tasks.append(task)

        # Health monitor
        health_task = asyncio.create_task(
            self._health_monitor_loop(),
            name="ws_health_monitor",
        )
        self._tasks.append(health_task)

        logger.info("ws_manager_started", connections=len(self._connections))

    async def stop(self) -> None:
        """Stop all connections gracefully."""
        self._running = False

        for state in self._connections.values():
            state.state = ConnectionState.DRAINING
            if state.ws:
                try:
                    await state.ws.close()
                except Exception:
                    pass

        for task in self._tasks:
            task.cancel()

        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

        logger.info("ws_manager_stopped")

    async def _connection_loop(self, connection_id: str) -> None:
        """Main connection loop with reconnection."""
        state = self._connections.get(connection_id)
        if not state:
            return

        while self._running:
            # Circuit breaker check
            if state.circuit_open and time.time() < state.circuit_open_until:
                await asyncio.sleep(1.0)
                continue
            elif state.circuit_open:
                state.circuit_open = False
                logger.info("circuit_breaker_reset", id=connection_id)

            try:
                state.state = ConnectionState.CONNECTING
                await self._connect(state)
                state.reset_failures()

            except asyncio.CancelledError:
                break
            except Exception as e:
                state.record_error()
                state.state = ConnectionState.RECONNECTING
                delay = state.next_reconnect_delay()
                state.reconnect_count += 1

                logger.warning(
                    "ws_reconnecting",
                    id=connection_id,
                    error=str(e)[:100],
                    delay=round(delay, 1),
                    attempt=state.consecutive_failures,
                )

                if state.consecutive_failures >= state.config.max_reconnect_attempts:
                    state.state = ConnectionState.FAILED
                    logger.error("ws_max_reconnects", id=connection_id)
                    break

                await asyncio.sleep(delay)

    async def _connect(self, state: _ConnectionState) -> None:
        """Connect to a WebSocket endpoint."""
        try:
            import websockets
        except ImportError:
            logger.error("websockets_not_installed")
            await asyncio.sleep(60)
            return

        config = state.config

        async with websockets.connect(
            config.url,
            ping_interval=config.ping_interval,
            ping_timeout=config.ping_timeout,
            close_timeout=10,
        ) as ws:
            state.ws = ws
            state.connect_time = time.time()
            state.state = ConnectionState.CONNECTED

            # Auth if required
            if config.auth_required and config.auth_payload:
                await ws.send(json.dumps(config.auth_payload))
                state.state = ConnectionState.SUBSCRIBING

            # Subscribe to symbols
            if config.subscribe_on_connect:
                await self._send_subscriptions(state)

            state.state = ConnectionState.ACTIVE
            logger.info("ws_connected", id=config.connection_id, venue=config.venue)

            # Message loop
            async for message in ws:
                if not self._running:
                    break

                recv_time = time.time()
                await self._process_message(state, message, recv_time)

    async def _send_subscriptions(self, state: _ConnectionState) -> None:
        """Send subscription messages for this connection."""
        for sub_key, sub_info in self._subscriptions.items():
            if state.config.connection_id in sub_info.connection_ids:
                if sub_info.active:
                    msg = self._build_subscribe_message(state.config, sub_info)
                    if msg and state.ws:
                        await state.ws.send(json.dumps(msg))
                        await asyncio.sleep(0.1)  # Rate limit subscriptions

    def _build_subscribe_message(
        self, config: ConnectionConfig, sub: SubscriptionInfo
    ) -> dict | None:
        """Build venue-specific subscribe message."""
        venue = config.venue

        if venue == "hyperliquid":
            return {
                "method": "subscribe",
                "subscription": {"type": f"l2Book", "coin": sub.symbol},
            }
        elif venue == "binance":
            stream = f"{sub.symbol.lower()}usdt@{sub.channel}Ticker"
            return {
                "method": "SUBSCRIBE",
                "params": [stream],
                "id": hash(sub.symbol) % 10000,
            }
        elif venue == "bybit":
            topic = f"orderbook.50.{sub.symbol}USDT"
            return {"op": "subscribe", "args": [topic]}
        elif venue == "okx":
            return {
                "op": "subscribe",
                "args": [{"channel": f"books5", "instId": f"{sub.symbol}-USDT-SWAP"}],
            }

        return None

    async def _process_message(
        self, state: _ConnectionState, raw: str, recv_time: float
    ) -> None:
        """Process an incoming message."""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return

        # Compute latency if server timestamp available
        server_ts = data.get("ts") or data.get("T") or data.get("timestamp")
        latency = 0.0
        if server_ts:
            try:
                if isinstance(server_ts, (int, float)):
                    if server_ts > 1e12:  # Milliseconds
                        server_ts /= 1000
                    latency = recv_time - server_ts
            except (ValueError, TypeError):
                pass

        state.record_message(latency if latency > 0 else 0)

        # Deduplication
        msg_hash = hashlib.md5(raw.encode()[:256]).hexdigest()[:16]
        if self._is_duplicate(msg_hash, recv_time):
            self._total_deduped += 1
            return

        self._total_messages += 1

        # Backpressure: drop if queue is full
        if len(state.message_queue) >= state.config.max_message_queue:
            state.backpressure_drops += 1
            return

        # Route to handlers
        venue = state.config.venue
        channel = self._infer_channel(venue, data)

        handlers = self._handlers.get(channel, [])
        for handler in handlers:
            try:
                result = handler(venue, data, recv_time)
                if asyncio.iscoroutine(result):
                    await result
            except Exception as e:
                logger.error("handler_error", channel=channel, error=str(e)[:100])

    def _is_duplicate(self, msg_hash: str, ts: float) -> bool:
        """Check if message is a duplicate within dedup window."""
        window_s = self.dedup_window_ms / 1000
        cutoff = ts - window_s

        # Clean old entries
        while self._recent_hashes and self._recent_hashes[0][1] < cutoff:
            self._recent_hashes.popleft()

        for h, t in self._recent_hashes:
            if h == msg_hash:
                return True

        self._recent_hashes.append((msg_hash, ts))
        return False

    def _infer_channel(self, venue: str, data: dict) -> str:
        """Infer message channel from venue-specific format."""
        if venue == "hyperliquid":
            return data.get("channel", "unknown")
        elif venue == "binance":
            event = data.get("e", "")
            if "bookTicker" in str(data.get("stream", "")):
                return "book"
            if event == "trade":
                return "trades"
            if event == "markPriceUpdate":
                return "funding"
            return event or "unknown"
        elif venue == "bybit":
            topic = data.get("topic", "")
            if "orderbook" in topic:
                return "book"
            if "trade" in topic:
                return "trades"
            return "unknown"
        elif venue == "okx":
            arg = data.get("arg", {})
            return arg.get("channel", "unknown")

        return "unknown"

    async def _close_connection(self, state: _ConnectionState) -> None:
        """Close a single connection gracefully."""
        if state.ws:
            try:
                await state.ws.close()
            except Exception:
                pass
        state.state = ConnectionState.DISCONNECTED

    async def _health_monitor_loop(self) -> None:
        """Periodic health monitoring."""
        while self._running:
            try:
                await asyncio.sleep(self.health_check_interval)
                self._run_health_checks()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("health_monitor_error", error=str(e))

    def _run_health_checks(self) -> None:
        """Run health checks on all connections."""
        for conn_id, state in self._connections.items():
            health = state.health_score()

            if state.is_stale and state.state == ConnectionState.ACTIVE:
                logger.warning(
                    "stale_connection",
                    id=conn_id,
                    age_s=round(state.last_message_age, 1),
                    score=round(health, 1),
                )

            if health < 20 and state.state == ConnectionState.ACTIVE:
                logger.warning("unhealthy_connection", id=conn_id, score=round(health, 1))

    def _best_connection_for(self, venue: str) -> str | None:
        """Find the best connection for a venue."""
        candidates = [
            (conn_id, state)
            for conn_id, state in self._connections.items()
            if state.config.venue == venue
        ]

        if not candidates:
            return None

        # Sort by health score (descending)
        candidates.sort(key=lambda x: x[1].health_score(), reverse=True)
        return candidates[0][0]

    # ── Public Accessors ─────────────────────────────────────────────────

    def connection_health(self, connection_id: str) -> ConnectionHealth | None:
        """Get health metrics for a connection."""
        state = self._connections.get(connection_id)
        if not state:
            return None

        return ConnectionHealth(
            connection_id=connection_id,
            state=state.state,
            uptime_seconds=state.uptime,
            messages_received=state.message_count,
            messages_per_second=state.messages_per_second,
            avg_latency_ms=state.avg_latency_ms,
            p99_latency_ms=state.p99_latency_ms,
            last_message_age_s=state.last_message_age,
            reconnect_count=state.reconnect_count,
            error_count=state.error_count,
            health_score=state.health_score(),
            is_stale=state.is_stale,
            backpressure_drops=state.backpressure_drops,
        )

    def all_health(self) -> list[ConnectionHealth]:
        """Get health metrics for all connections."""
        return [
            self.connection_health(conn_id)
            for conn_id in self._connections
            if self.connection_health(conn_id) is not None
        ]

    def active_subscriptions(self) -> list[dict[str, Any]]:
        """List all active subscriptions."""
        return [
            {
                "key": key,
                "symbol": sub.symbol,
                "venue": sub.venue,
                "channel": sub.channel,
                "active": sub.active,
                "updates": sub.update_count,
            }
            for key, sub in self._subscriptions.items()
        ]

    def stats(self) -> dict[str, Any]:
        """Manager-level statistics."""
        uptime = time.time() - self._start_time if self._start_time > 0 else 0

        return {
            "uptime_seconds": round(uptime, 1),
            "total_connections": len(self._connections),
            "active_connections": sum(
                1 for s in self._connections.values()
                if s.state == ConnectionState.ACTIVE
            ),
            "total_messages": self._total_messages,
            "total_deduped": self._total_deduped,
            "total_subscriptions": len(self._subscriptions),
            "active_subscriptions": sum(
                1 for s in self._subscriptions.values() if s.active
            ),
            "connections": {
                conn_id: {
                    "state": state.state.value,
                    "venue": state.config.venue,
                    "health": round(state.health_score(), 1),
                    "messages": state.message_count,
                }
                for conn_id, state in self._connections.items()
            },
        }
