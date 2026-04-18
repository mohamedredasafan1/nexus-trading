"""Event system — typed events for inter-component communication."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Event Types
# ---------------------------------------------------------------------------

class EventType(str, Enum):
    """All event types flowing through the NEXUS event bus."""
    # Market data events
    QUOTE_UPDATE = "quote_update"
    TRADE_TICK = "trade_tick"
    ORDER_BOOK_UPDATE = "order_book_update"
    FUNDING_RATE = "funding_rate"
    CANDLE_UPDATE = "candle_update"

    # Spread events
    SPREAD_UPDATE = "spread_update"
    SPREAD_ENTRY_SIGNAL = "spread_entry_signal"
    SPREAD_EXIT_SIGNAL = "spread_exit_signal"
    SPREAD_COINTEGRATION_BREAK = "spread_cointegration_break"

    # Order events
    ORDER_SUBMITTED = "order_submitted"
    ORDER_ACCEPTED = "order_accepted"
    ORDER_FILLED = "order_filled"
    ORDER_PARTIALLY_FILLED = "order_partially_filled"
    ORDER_CANCELLED = "order_cancelled"
    ORDER_REJECTED = "order_rejected"

    # Position events
    POSITION_OPENED = "position_opened"
    POSITION_CLOSED = "position_closed"
    POSITION_UPDATED = "position_updated"

    # Trade events (completed round-trip)
    TRADE_OPENED = "trade_opened"
    TRADE_CLOSED = "trade_closed"

    # Agent events
    AGENT_DECISION = "agent_decision"
    AGENT_DEBATE_COMPLETE = "agent_debate_complete"
    AGENT_RESEARCH_COMPLETE = "agent_research_complete"
    AGENT_ERROR = "agent_error"

    # Risk events
    CIRCUIT_BREAKER_TRIGGERED = "circuit_breaker_triggered"
    CIRCUIT_BREAKER_RESET = "circuit_breaker_reset"
    DAILY_LOSS_HALT = "daily_loss_halt"
    RISK_VETO = "risk_veto"
    MAX_PAIRS_REACHED = "max_pairs_reached"
    CORRELATION_WARNING = "correlation_warning"

    # System events
    SYSTEM_START = "system_start"
    SYSTEM_STOP = "system_stop"
    SYSTEM_ERROR = "system_error"
    REGIME_CHANGE = "regime_change"
    REBALANCE = "rebalance"
    MEMORY_UPDATE = "memory_update"

    # Vault events
    SIGNAL_PUBLISHED = "signal_published"
    VAULT_DEPOSIT = "vault_deposit"
    VAULT_WITHDRAWAL = "vault_withdrawal"


# ---------------------------------------------------------------------------
# Base Event
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Event:
    """Base event for the NEXUS event bus."""
    event_type: EventType
    event_id: str = ""
    source: str = ""               # which component emitted
    ts: float = 0.0
    data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_id:
            self.event_id = f"EVT-{uuid.uuid4().hex[:12]}"
        if self.ts == 0.0:
            self.ts = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type.value,
            "event_id": self.event_id,
            "source": self.source,
            "ts": self.ts,
            "data": self.data,
        }

    def to_redis_payload(self) -> dict[str, Any]:
        """Serializable payload for Redis pub-sub."""
        d = self.to_dict()
        return d


# ---------------------------------------------------------------------------
# Spread Events
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class SpreadUpdateEvent(Event):
    """Emitted on every spread update (each tick for active pairs)."""
    pair_id: str = ""
    z_score: float = 0.0
    spread_value: float = 0.0
    hedge_ratio: float = 1.0
    price_a: float = 0.0
    price_b: float = 0.0
    regime: str = "unknown"

    def __post_init__(self) -> None:
        self.event_type = EventType.SPREAD_UPDATE
        super().__post_init__()
        self.data.update({
            "pair_id": self.pair_id,
            "z_score": self.z_score,
            "spread_value": self.spread_value,
            "hedge_ratio": self.hedge_ratio,
            "price_a": self.price_a,
            "price_b": self.price_b,
            "regime": self.regime,
        })


# ---------------------------------------------------------------------------
# Funding Rate Events
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class FundingRateEvent(Event):
    """Emitted when a funding rate update arrives."""
    instrument_id: str = ""
    rate: float = 0.0
    predicted_rate: float = 0.0
    interval_hours: float = 1.0
    is_anomalous: bool = False

    def __post_init__(self) -> None:
        self.event_type = EventType.FUNDING_RATE
        super().__post_init__()
        self.data.update({
            "instrument_id": self.instrument_id,
            "rate": self.rate,
            "predicted_rate": self.predicted_rate,
            "interval_hours": self.interval_hours,
            "is_anomalous": self.is_anomalous,
        })


# ---------------------------------------------------------------------------
# Order Events
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class OrderEvent(Event):
    """Emitted on order state changes."""
    order_id: str = ""
    instrument_id: str = ""
    side: str = ""
    order_type: str = ""
    status: str = ""
    quantity: float = 0.0
    filled_quantity: float = 0.0
    price: float = 0.0
    avg_fill_price: float = 0.0
    commission: float = 0.0
    strategy_id: str = ""
    pair_id: str = ""

    def __post_init__(self) -> None:
        if not self.event_type or self.event_type == EventType.ORDER_SUBMITTED:
            # Default; will be overridden by caller
            self.event_type = EventType.ORDER_SUBMITTED
        super().__post_init__()
        self.data.update({
            "order_id": self.order_id,
            "instrument_id": self.instrument_id,
            "side": self.side,
            "order_type": self.order_type,
            "status": self.status,
            "quantity": self.quantity,
            "filled_quantity": self.filled_quantity,
            "price": self.price,
            "avg_fill_price": self.avg_fill_price,
            "commission": self.commission,
            "strategy_id": self.strategy_id,
            "pair_id": self.pair_id,
        })


# ---------------------------------------------------------------------------
# Trade Events (completed round-trip)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class TradeEvent(Event):
    """Emitted when a stat-arb trade opens or closes."""
    trade_id: str = ""
    pair_id: str = ""
    direction: str = ""                # "long_spread" | "short_spread"
    entry_z: float = 0.0
    exit_z: float = 0.0
    pnl_usd: float = 0.0
    pnl_pct: float = 0.0
    duration_hours: float = 0.0
    strategy_id: str = "stat_arb"
    decision_id: str = ""
    commission: float = 0.0
    funding_earned: float = 0.0

    def __post_init__(self) -> None:
        if not hasattr(self, '_event_type_set'):
            self.event_type = EventType.TRADE_OPENED
        super().__post_init__()
        self.data.update({
            "trade_id": self.trade_id,
            "pair_id": self.pair_id,
            "direction": self.direction,
            "entry_z": self.entry_z,
            "exit_z": self.exit_z,
            "pnl_usd": self.pnl_usd,
            "pnl_pct": self.pnl_pct,
            "duration_hours": self.duration_hours,
            "strategy_id": self.strategy_id,
            "decision_id": self.decision_id,
        })


# ---------------------------------------------------------------------------
# Circuit Breaker Events
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class CircuitBreakerEvent(Event):
    """Emitted when circuit breaker triggers or resets."""
    reason: str = ""                   # "daily_loss" | "max_drawdown" | "correlation_break"
    threshold: float = 0.0
    current_value: float = 0.0
    cooldown_seconds: float = 0.0
    affected_pairs: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.event_type = EventType.CIRCUIT_BREAKER_TRIGGERED
        super().__post_init__()
        self.data.update({
            "reason": self.reason,
            "threshold": self.threshold,
            "current_value": self.current_value,
            "cooldown_seconds": self.cooldown_seconds,
            "affected_pairs": self.affected_pairs,
        })


# ---------------------------------------------------------------------------
# Event Bus
# ---------------------------------------------------------------------------

class EventBus:
    """
    Simple in-process event bus for NEXUS components.
    Supports sync and async handlers with topic filtering.
    """

    def __init__(self) -> None:
        self._handlers: dict[EventType, list[Any]] = {}
        self._global_handlers: list[Any] = []
        self._event_log: list[Event] = []
        self._max_log_size: int = 10_000

    def subscribe(self, event_type: EventType, handler: Any) -> None:
        """Subscribe a handler to a specific event type."""
        if event_type not in self._handlers:
            self._handlers[event_type] = []
        self._handlers[event_type].append(handler)

    def subscribe_all(self, handler: Any) -> None:
        """Subscribe a handler to all events (for logging/auditing)."""
        self._global_handlers.append(handler)

    def unsubscribe(self, event_type: EventType, handler: Any) -> None:
        """Remove a handler from an event type."""
        if event_type in self._handlers:
            self._handlers[event_type] = [
                h for h in self._handlers[event_type] if h is not handler
            ]

    async def emit(self, event: Event) -> None:
        """Emit an event to all subscribed handlers."""
        import asyncio
        import inspect

        # Log event
        self._event_log.append(event)
        if len(self._event_log) > self._max_log_size:
            self._event_log = self._event_log[-self._max_log_size // 2:]

        # Notify handlers
        handlers = list(self._handlers.get(event.event_type, []))
        handlers.extend(self._global_handlers)

        for handler in handlers:
            try:
                if inspect.iscoroutinefunction(handler):
                    await handler(event)
                else:
                    handler(event)
            except Exception:
                pass  # Don't let one handler crash others

    def emit_sync(self, event: Event) -> None:
        """Synchronous emit for non-async contexts."""
        self._event_log.append(event)
        if len(self._event_log) > self._max_log_size:
            self._event_log = self._event_log[-self._max_log_size // 2:]

        for handler in self._handlers.get(event.event_type, []) + self._global_handlers:
            try:
                handler(event)
            except Exception:
                pass

    def recent_events(
        self,
        event_type: EventType | None = None,
        limit: int = 100,
    ) -> list[Event]:
        """Get recent events, optionally filtered by type."""
        if event_type is None:
            return self._event_log[-limit:]
        return [e for e in self._event_log if e.event_type == event_type][-limit:]

    def event_count(self, event_type: EventType | None = None) -> int:
        if event_type is None:
            return len(self._event_log)
        return sum(1 for e in self._event_log if e.event_type == event_type)

    def clear(self) -> None:
        self._event_log.clear()


# Singleton event bus
event_bus = EventBus()
