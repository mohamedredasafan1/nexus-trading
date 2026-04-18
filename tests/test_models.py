"""Tests for models, config, and runtime state."""

from __future__ import annotations

import pytest

from nexus.models.orders import Order, OrderSide, OrderType, OrderStatus, Fill, Position
from nexus.models.signals import ConfidenceRating, RegimeState, AgentVote
from nexus.models.portfolio import KellyResult
from nexus.models.events import Event, EventType, EventBus
from nexus.models.market import QuoteTick, OrderBookLevel, OrderBookSnapshot
from nexus.config import get_settings


# ── Model Tests ──────────────────────────────────────────────────────────────

class TestOrderModels:
    def test_order_creation(self) -> None:
        order = Order(
            instrument_id="hyperliquid:ETH-perp",
            side=OrderSide.BUY,
            quantity=1.0,
            order_type=OrderType.LIMIT,
            price=3500.0,
        )
        assert order.client_order_id.startswith("NX-")
        assert order.status == OrderStatus.PENDING
        assert order.notional == 3500.0

    def test_fill_creation(self) -> None:
        fill = Fill(
            fill_id="F-001",
            instrument_id="test",
            order_id="O-001",
            side=OrderSide.BUY,
            price=100.0,
            quantity=10.0,
            commission=0.5,
        )
        assert fill.notional == 1000.0
        assert fill.commission == 0.5

    def test_position_apply_fill(self) -> None:
        pos = Position(instrument_id="test")
        fill = Fill(
            fill_id="F-001", instrument_id="test",
            order_id="O-001", side=OrderSide.BUY,
            price=100.0, quantity=5.0,
        )
        realized = pos.apply_fill(fill)
        assert realized == 0.0
        assert pos.quantity == 5.0
        assert pos.entry_price == 100.0


class TestSignalModels:
    def test_confidence_rating(self) -> None:
        cr = ConfidenceRating.VERY_HIGH
        assert cr.tier == 5
        assert cr.size_multiplier == 2.0  # Actual value from signals.py

    def test_confidence_from_score(self) -> None:
        cr = ConfidenceRating.from_score(0.85)
        assert cr == ConfidenceRating.VERY_HIGH
        cr_low = ConfidenceRating.from_score(0.15)
        assert cr_low == ConfidenceRating.VERY_LOW

    def test_regime_state(self) -> None:
        rs = RegimeState.MEAN_REVERTING
        assert rs.position_size_multiplier == 1.0
        chaotic = RegimeState.CHAOTIC
        assert chaotic.position_size_multiplier == 0.0

    def test_agent_vote(self) -> None:
        vote = AgentVote(
            agent_name="bull_analyst",
            stance="trade",
            confidence=ConfidenceRating.HIGH,
        )
        assert vote.agent_name == "bull_analyst"


class TestPortfolioModels:
    def test_kelly_compute(self) -> None:
        kr = KellyResult.compute(
            pair_id="ETH-BTC",
            win_rate=0.6,
            avg_win=0.003,
            avg_loss=0.002,
        )
        assert kr.kelly_fraction > 0
        assert kr.recommended_fraction <= 0.02  # Capped


class TestMarketModels:
    def test_quote_tick(self) -> None:
        qt = QuoteTick(
            instrument_id="test",
            bid=99.0,
            ask=101.0,
            bid_size=10.0,
            ask_size=10.0,
        )
        assert qt.mid == 100.0
        assert qt.spread_bps == pytest.approx(200.0, rel=0.01)  # spread_bps property

    def test_order_book_snapshot(self) -> None:
        book = OrderBookSnapshot(
            instrument_id="test",
            bids=[
                OrderBookLevel(price=99.0, size=10.0),
                OrderBookLevel(price=98.0, size=20.0),
            ],
            asks=[
                OrderBookLevel(price=101.0, size=15.0),
                OrderBookLevel(price=102.0, size=25.0),
            ],
        )
        assert book.best_bid == 99.0
        assert book.best_ask == 101.0
        assert book.mid == 100.0
        # imbalance is a method, not a property
        imb = book.imbalance()
        assert -1 <= imb <= 1


# ── Event Bus Tests ──────────────────────────────────────────────────────────

class TestEventBus:
    def test_sync_emit(self) -> None:
        bus = EventBus()
        received: list[Event] = []

        def handler(event: Event) -> None:
            received.append(event)

        bus.subscribe(EventType.SPREAD_ENTRY_SIGNAL, handler)
        event = Event(event_type=EventType.SPREAD_ENTRY_SIGNAL, source="test")
        bus.emit_sync(event)
        assert len(received) == 1
        assert received[0].source == "test"


# ── Config Tests ─────────────────────────────────────────────────────────────

class TestConfig:
    def test_settings_load(self) -> None:
        settings = get_settings()
        assert settings.env in ("dev", "paper", "live")
        assert settings.initial_capital_usd > 0
        assert settings.entry_z_threshold > 0
        assert settings.max_concurrent_pairs > 0

    def test_safe_dict(self) -> None:
        settings = get_settings()
        safe = settings.to_safe_dict()
        # Check that actual secret fields are redacted
        secret_fields = [
            "hyperliquid_key", "hyperliquid_secret", "anthropic_api_key",
            "openai_api_key", "deepseek_api_key", "telegram_bot_token",
        ]
        for key in secret_fields:
            val = safe.get(key)
            # If set, should be redacted to "***"
            assert val is None or val == "***" or val == "", f"{key} not redacted: {val}"
