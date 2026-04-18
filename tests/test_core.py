"""Tests for the core execution engine."""

from __future__ import annotations

import pytest

from nexus.models.orders import Order, OrderSide, OrderType, OrderStatus, Fill
from nexus.models.events import EventBus
from nexus.core.order_manager import OrderManager
from nexus.core.position_manager import PositionManager
from nexus.core.risk_engine import RiskEngine, RiskCheckResult


# ── Order Manager Tests ──────────────────────────────────────────────────────

class TestOrderManager:
    def test_create_order(self) -> None:
        om = OrderManager()
        order = om.create_order(
            instrument_id="hyperliquid:ETH-perp",
            side=OrderSide.BUY,
            quantity=1.0,
            price=3500.0,
        )
        assert order.instrument_id == "hyperliquid:ETH-perp"
        assert order.side == OrderSide.BUY
        assert order.quantity == 1.0
        assert order.status == OrderStatus.PENDING
        assert om.stats.total_orders == 1

    def test_create_order_pair(self) -> None:
        om = OrderManager()
        pair = om.create_order_pair(
            instrument_a="hyperliquid:ETH-perp",
            instrument_b="hyperliquid:BTC-perp",
            quantity_a=1.0,
            quantity_b=0.05,
            price_a=3500.0,
            price_b=65000.0,
            direction="long_spread",
            hedge_ratio=0.8,
        )
        assert pair.pair_id.startswith("P-")
        assert pair.long_order.side == OrderSide.BUY
        assert pair.short_order.side == OrderSide.SELL
        assert pair.hedge_ratio == 0.8

    def test_apply_fill(self) -> None:
        om = OrderManager()
        order = om.create_order(
            instrument_id="hyperliquid:ETH-perp",
            side=OrderSide.BUY,
            quantity=1.0,
            price=3500.0,
        )
        fill = om.apply_fill(
            order.client_order_id,
            fill_price=3500.0,
            fill_qty=1.0,
            commission=1.75,
        )
        assert fill.price == 3500.0
        assert om.stats.filled_orders == 1
        assert om.stats.total_commission == 1.75

    def test_mark_cancelled(self) -> None:
        om = OrderManager()
        order = om.create_order("test", OrderSide.BUY, 1.0)
        om.mark_cancelled(order.client_order_id, "test")
        assert order.status == OrderStatus.CANCELLED
        assert om.stats.cancelled_orders == 1

    def test_active_orders(self) -> None:
        om = OrderManager()
        o1 = om.create_order("A", OrderSide.BUY, 1.0)
        o2 = om.create_order("B", OrderSide.SELL, 2.0)
        # Both PENDING orders are active
        assert len(om.active_orders) == 2
        # Set one to SUBMITTED - still active
        o1.status = OrderStatus.SUBMITTED
        assert len(om.active_orders) == 2
        # Fill one - no longer active
        om.apply_fill(o1.client_order_id, fill_price=100.0, fill_qty=1.0)
        assert len(om.active_orders) == 1


# ── Position Manager Tests ───────────────────────────────────────────────────

class TestPositionManager:
    def test_apply_fill_creates_position(self) -> None:
        pm = PositionManager()
        fill = Fill(
            fill_id="F-001",
            instrument_id="hyperliquid:ETH-perp",
            order_id="O-001",
            side=OrderSide.BUY,
            price=3500.0,
            quantity=1.0,
        )
        pm.apply_fill(fill, pair_id="ETH-BTC")
        pos = pm.get_position("hyperliquid:ETH-perp")
        assert pos is not None
        assert pos.quantity == 1.0
        assert pos.entry_price == 3500.0

    def test_delta_neutrality(self) -> None:
        pm = PositionManager()
        # Long ETH
        pm.apply_fill(Fill(
            fill_id="F-001", instrument_id="hyperliquid:ETH-perp",
            order_id="O-001", side=OrderSide.BUY, price=3500.0, quantity=1.0,
        ), pair_id="pair-1")
        # Short BTC (equivalent notional)
        pm.apply_fill(Fill(
            fill_id="F-002", instrument_id="hyperliquid:BTC-perp",
            order_id="O-002", side=OrderSide.SELL, price=65000.0, quantity=0.0538,
        ), pair_id="pair-1")

        pm.update_mark_prices({
            "hyperliquid:ETH-perp": 3500.0,
            "hyperliquid:BTC-perp": 65000.0,
        })

        check = pm.check_delta_neutrality(threshold_usd=200)
        assert "net_delta_usd" in check

    def test_portfolio_summary(self) -> None:
        pm = PositionManager()
        summary = pm.portfolio_summary()
        assert "open_positions" in summary
        assert "total_pnl" in summary


# ── Risk Engine Tests ────────────────────────────────────────────────────────

class TestRiskEngine:
    def test_initial_state(self) -> None:
        re = RiskEngine()
        assert not re.is_halted
        assert re.status()["circuit_breaker_active"] is False

    def test_force_halt(self) -> None:
        re = RiskEngine()
        re.force_halt("test", cooldown=10.0)
        assert re.is_halted
        assert re.status()["circuit_breaker_reason"] == "test"

    def test_reset_circuit_breaker(self) -> None:
        re = RiskEngine()
        re.force_halt("test", cooldown=10.0)
        assert re.is_halted
        re.reset_circuit_breaker()
        assert not re.is_halted
