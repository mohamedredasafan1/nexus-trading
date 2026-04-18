"""Order manager — order lifecycle, ALO routing, fill tracking, slippage analysis."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import structlog

from nexus.models.orders import (
    Fill, Order, OrderPair, OrderSide, OrderStatus, OrderType, TimeInForce,
)
from nexus.models.events import EventBus, OrderEvent, EventType
from nexus.config import get_settings

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class OrderStats:
    """Aggregated order statistics."""
    total_orders: int = 0
    filled_orders: int = 0
    cancelled_orders: int = 0
    rejected_orders: int = 0
    total_fills: int = 0
    total_commission: float = 0.0
    total_rebates: float = 0.0
    maker_fills: int = 0
    taker_fills: int = 0
    avg_slippage_bps: float = 0.0
    total_notional: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


class OrderManager:
    """
    Manages the full order lifecycle: creation → submission → fill/cancel.
    Routes ALO vs taker orders. Tracks fills and slippage.
    """

    def __init__(self, event_bus: EventBus | None = None) -> None:
        self._orders: dict[str, Order] = {}
        self._order_pairs: dict[str, OrderPair] = {}
        self._fills: list[Fill] = []
        self._stats = OrderStats()
        self._event_bus = event_bus
        self._settings = get_settings()

    @property
    def active_orders(self) -> list[Order]:
        return [o for o in self._orders.values() if o.is_active]

    @property
    def filled_orders(self) -> list[Order]:
        return [o for o in self._orders.values() if o.status == OrderStatus.FILLED]

    @property
    def stats(self) -> OrderStats:
        return self._stats

    def create_order(
        self,
        instrument_id: str,
        side: OrderSide,
        quantity: float,
        price: float | None = None,
        order_type: OrderType | None = None,
        strategy_id: str = "",
        pair_id: str = "",
        reduce_only: bool = False,
        tags: dict[str, str] | None = None,
    ) -> Order:
        """Create a new order (not yet submitted)."""
        # Default to ALO if enabled and price provided
        if order_type is None:
            if self._settings.use_alo_orders and price is not None:
                order_type = OrderType.ALO
            elif price is not None:
                order_type = OrderType.LIMIT
            else:
                order_type = OrderType.MARKET

        order = Order(
            instrument_id=instrument_id,
            side=side,
            quantity=quantity,
            order_type=order_type,
            price=price,
            reduce_only=reduce_only,
            strategy_id=strategy_id,
            pair_id=pair_id,
            tags=tags or {},
        )

        self._orders[order.client_order_id] = order
        self._stats.total_orders += 1

        logger.info(
            "order_created",
            order_id=order.client_order_id,
            instrument=instrument_id,
            side=side.value,
            qty=quantity,
            price=price,
            type=order_type.value,
        )

        return order

    def create_order_pair(
        self,
        instrument_a: str,
        instrument_b: str,
        quantity_a: float,
        quantity_b: float,
        price_a: float | None = None,
        price_b: float | None = None,
        direction: str = "long_spread",
        hedge_ratio: float = 1.0,
        spread_z: float = 0.0,
        strategy_id: str = "stat_arb",
    ) -> OrderPair:
        """Create a stat-arb order pair (long one, short the other)."""
        pair_id = f"P-{uuid.uuid4().hex[:8]}"

        if direction == "long_spread":
            long_order = self.create_order(
                instrument_a, OrderSide.BUY, quantity_a,
                price=price_a, strategy_id=strategy_id, pair_id=pair_id,
            )
            short_order = self.create_order(
                instrument_b, OrderSide.SELL, quantity_b,
                price=price_b, strategy_id=strategy_id, pair_id=pair_id,
            )
        else:
            long_order = self.create_order(
                instrument_b, OrderSide.BUY, quantity_b,
                price=price_b, strategy_id=strategy_id, pair_id=pair_id,
            )
            short_order = self.create_order(
                instrument_a, OrderSide.SELL, quantity_a,
                price=price_a, strategy_id=strategy_id, pair_id=pair_id,
            )

        op = OrderPair(
            pair_id=pair_id,
            long_order=long_order,
            short_order=short_order,
            hedge_ratio=hedge_ratio,
            spread_z_at_entry=spread_z,
            strategy_id=strategy_id,
        )
        self._order_pairs[pair_id] = op

        logger.info(
            "order_pair_created",
            pair_id=pair_id,
            direction=direction,
            hedge_ratio=hedge_ratio,
            z_score=spread_z,
        )

        return op

    def mark_submitted(self, order_id: str, exchange_id: str = "") -> None:
        """Mark order as submitted to exchange."""
        order = self._orders.get(order_id)
        if order:
            order.status = OrderStatus.SUBMITTED
            order.exchange_order_id = exchange_id
            order.ts_submitted = time.time()
            self._emit_order_event(order, EventType.ORDER_SUBMITTED)

    def mark_accepted(self, order_id: str) -> None:
        order = self._orders.get(order_id)
        if order:
            order.status = OrderStatus.ACCEPTED
            self._emit_order_event(order, EventType.ORDER_ACCEPTED)

    def mark_cancelled(self, order_id: str, reason: str = "") -> None:
        order = self._orders.get(order_id)
        if order:
            order.status = OrderStatus.CANCELLED
            order.ts_last_update = time.time()
            self._stats.cancelled_orders += 1
            self._emit_order_event(order, EventType.ORDER_CANCELLED)
            logger.info("order_cancelled", order_id=order_id, reason=reason)

    def mark_rejected(self, order_id: str, reason: str = "") -> None:
        order = self._orders.get(order_id)
        if order:
            order.status = OrderStatus.REJECTED
            order.ts_last_update = time.time()
            self._stats.rejected_orders += 1
            self._emit_order_event(order, EventType.ORDER_REJECTED)
            logger.warning("order_rejected", order_id=order_id, reason=reason)

    def apply_fill(
        self,
        order_id: str,
        fill_price: float,
        fill_qty: float,
        commission: float = 0.0,
        is_maker: bool = False,
        trade_id: str = "",
    ) -> Fill:
        """Apply a fill to an order."""
        order = self._orders.get(order_id)
        if not order:
            raise ValueError(f"Unknown order: {order_id}")

        fill = Fill(
            fill_id=f"F-{uuid.uuid4().hex[:8]}",
            instrument_id=order.instrument_id,
            order_id=order_id,
            side=order.side,
            price=fill_price,
            quantity=fill_qty,
            commission=commission,
            is_maker=is_maker,
            trade_id=trade_id,
        )

        order.apply_fill(fill)
        self._fills.append(fill)
        self._stats.total_fills += 1
        self._stats.total_notional += fill.notional

        if commission < 0:
            self._stats.total_rebates += abs(commission)
        else:
            self._stats.total_commission += commission

        if is_maker:
            self._stats.maker_fills += 1
        else:
            self._stats.taker_fills += 1

        if order.status == OrderStatus.FILLED:
            self._stats.filled_orders += 1
            # Update average slippage
            if self._stats.filled_orders > 0:
                all_slippages = [o.slippage_bps for o in self.filled_orders if o.slippage_bps != 0]
                self._stats.avg_slippage_bps = (
                    sum(all_slippages) / len(all_slippages) if all_slippages else 0.0
                )

        event_type = (
            EventType.ORDER_FILLED if order.status == OrderStatus.FILLED
            else EventType.ORDER_PARTIALLY_FILLED
        )
        self._emit_order_event(order, event_type)

        logger.info(
            "fill_applied",
            order_id=order_id,
            price=fill_price,
            qty=fill_qty,
            commission=commission,
            is_maker=is_maker,
            order_status=order.status.value,
        )

        return fill

    def get_order(self, order_id: str) -> Order | None:
        return self._orders.get(order_id)

    def get_order_pair(self, pair_id: str) -> OrderPair | None:
        return self._order_pairs.get(pair_id)

    def get_orders_by_strategy(self, strategy_id: str) -> list[Order]:
        return [o for o in self._orders.values() if o.strategy_id == strategy_id]

    def get_orders_by_pair(self, pair_id: str) -> list[Order]:
        return [o for o in self._orders.values() if o.pair_id == pair_id]

    def recent_fills(self, limit: int = 50) -> list[Fill]:
        return self._fills[-limit:]

    def _emit_order_event(self, order: Order, event_type: EventType) -> None:
        if self._event_bus:
            event = OrderEvent(
                event_type=event_type,
                source="order_manager",
                order_id=order.client_order_id,
                instrument_id=order.instrument_id,
                side=order.side.value,
                order_type=order.order_type.value,
                status=order.status.value,
                quantity=order.quantity,
                filled_quantity=order.filled_quantity,
                price=order.price or 0.0,
                avg_fill_price=order.avg_fill_price,
                commission=order.commission,
                strategy_id=order.strategy_id,
                pair_id=order.pair_id,
            )
            self._event_bus.emit_sync(event)

    def cleanup_done_orders(self, max_age_seconds: float = 3600.0) -> int:
        """Remove old completed orders to prevent memory buildup."""
        cutoff = time.time() - max_age_seconds
        to_remove = [
            oid for oid, o in self._orders.items()
            if o.is_done and o.ts_last_update < cutoff
        ]
        for oid in to_remove:
            del self._orders[oid]
        return len(to_remove)
