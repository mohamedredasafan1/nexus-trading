"""Position manager — position ledger, P&L tracking, delta-neutrality verification."""

from __future__ import annotations

import time
from typing import Any

import structlog

from nexus.models.orders import Fill, Order, OrderSide, Position, PositionSide
from nexus.models.events import EventBus, EventType, Event
from nexus.models.market import FundingRate

logger = structlog.get_logger(__name__)


class PositionManager:
    """
    Tracks all open positions across instruments.
    Provides real-time P&L, delta exposure, and funding P&L tracking.
    """

    def __init__(self, event_bus: EventBus | None = None) -> None:
        self._positions: dict[str, Position] = {}  # instrument_id -> Position
        self._closed_trades: list[dict[str, Any]] = []
        self._event_bus = event_bus
        self._total_realized_pnl: float = 0.0
        self._total_funding_pnl: float = 0.0
        self._total_commission: float = 0.0

    @property
    def open_positions(self) -> list[Position]:
        return [p for p in self._positions.values() if p.is_open]

    @property
    def all_positions(self) -> dict[str, Position]:
        return dict(self._positions)

    @property
    def total_unrealized_pnl(self) -> float:
        return sum(p.unrealized_pnl for p in self.open_positions)

    @property
    def total_realized_pnl(self) -> float:
        return self._total_realized_pnl

    @property
    def total_pnl(self) -> float:
        return self._total_realized_pnl + self.total_unrealized_pnl + self._total_funding_pnl - self._total_commission

    @property
    def total_notional(self) -> float:
        return sum(p.notional for p in self.open_positions)

    @property
    def net_delta(self) -> float:
        """Net delta exposure (should be ~0 for delta-neutral)."""
        return sum(p.signed_quantity * p.current_price for p in self.open_positions)

    @property
    def gross_exposure(self) -> float:
        """Gross exposure (sum of absolute notionals)."""
        return sum(abs(p.signed_quantity * p.current_price) for p in self.open_positions)

    @property
    def open_pair_count(self) -> int:
        """Count unique pair_ids in open positions."""
        pair_ids = {p.pair_id for p in self.open_positions if p.pair_id}
        return len(pair_ids)

    def get_position(self, instrument_id: str) -> Position | None:
        pos = self._positions.get(instrument_id)
        if pos and pos.is_open:
            return pos
        return None

    def get_pair_positions(self, pair_id: str) -> list[Position]:
        return [p for p in self.open_positions if p.pair_id == pair_id]

    def apply_fill(self, fill: Fill, strategy_id: str = "", pair_id: str = "") -> float:
        """
        Apply a fill to update position. Returns realized P&L.
        Creates new position if none exists for this instrument.
        """
        instrument_id = fill.instrument_id

        if instrument_id not in self._positions:
            self._positions[instrument_id] = Position(
                instrument_id=instrument_id,
                strategy_id=strategy_id,
                pair_id=pair_id,
            )

        pos = self._positions[instrument_id]
        if strategy_id:
            pos.strategy_id = strategy_id
        if pair_id:
            pos.pair_id = pair_id

        was_open = pos.is_open
        realized = pos.apply_fill(fill)

        self._total_realized_pnl += realized
        self._total_commission += fill.commission

        if was_open and not pos.is_open:
            # Position closed — record trade
            self._record_closed_trade(pos, realized, fill)
            self._emit_event(EventType.POSITION_CLOSED, {
                "instrument_id": instrument_id,
                "realized_pnl": realized,
                "pair_id": pair_id,
            })
        elif not was_open and pos.is_open:
            self._emit_event(EventType.POSITION_OPENED, {
                "instrument_id": instrument_id,
                "side": pos.side.value,
                "quantity": pos.quantity,
                "entry_price": pos.entry_price,
                "pair_id": pair_id,
            })
        else:
            self._emit_event(EventType.POSITION_UPDATED, {
                "instrument_id": instrument_id,
                "side": pos.side.value,
                "quantity": pos.quantity,
            })

        logger.info(
            "position_updated",
            instrument=instrument_id,
            side=pos.side.value,
            qty=pos.quantity,
            entry=pos.entry_price,
            realized_pnl=round(realized, 4),
        )

        return realized

    def update_mark_prices(self, prices: dict[str, float]) -> None:
        """Update all positions with latest mark prices."""
        for instrument_id, price in prices.items():
            pos = self._positions.get(instrument_id)
            if pos and pos.is_open:
                pos.update_mark(price)

    def apply_funding(self, funding_rate: FundingRate) -> float:
        """Apply funding rate to relevant position. Returns funding P&L."""
        pos = self._positions.get(funding_rate.instrument_id)
        if not pos or not pos.is_open:
            return 0.0

        funding_pnl = pos.apply_funding(funding_rate.rate)
        self._total_funding_pnl += funding_pnl

        if abs(funding_pnl) > 0.001:
            logger.info(
                "funding_applied",
                instrument=funding_rate.instrument_id,
                rate=funding_rate.rate,
                pnl=round(funding_pnl, 4),
            )

        return funding_pnl

    def check_delta_neutrality(self, threshold_usd: float = 100.0) -> dict[str, Any]:
        """Check if portfolio is delta-neutral within threshold."""
        # Check per pair
        pair_deltas: dict[str, float] = {}
        for pos in self.open_positions:
            pid = pos.pair_id or "unknown"
            if pid not in pair_deltas:
                pair_deltas[pid] = 0.0
            pair_deltas[pid] += pos.signed_quantity * pos.current_price

        alerts: list[str] = []
        for pid, delta in pair_deltas.items():
            if abs(delta) > threshold_usd:
                alerts.append(f"Pair {pid} delta=${delta:.2f} exceeds threshold")

        return {
            "net_delta_usd": self.net_delta,
            "gross_exposure_usd": self.gross_exposure,
            "is_neutral": abs(self.net_delta) < threshold_usd,
            "pair_deltas": {k: round(v, 2) for k, v in pair_deltas.items()},
            "alerts": alerts,
        }

    def close_pair(self, pair_id: str) -> list[Position]:
        """Get positions for a pair to close (strategy layer calls exchange for fills)."""
        return self.get_pair_positions(pair_id)

    def portfolio_summary(self) -> dict[str, Any]:
        """Full portfolio summary."""
        return {
            "open_positions": len(self.open_positions),
            "open_pairs": self.open_pair_count,
            "total_unrealized_pnl": round(self.total_unrealized_pnl, 4),
            "total_realized_pnl": round(self._total_realized_pnl, 4),
            "total_funding_pnl": round(self._total_funding_pnl, 4),
            "total_commission": round(self._total_commission, 4),
            "total_pnl": round(self.total_pnl, 4),
            "net_delta_usd": round(self.net_delta, 2),
            "gross_exposure_usd": round(self.gross_exposure, 2),
            "positions": [p.to_dict() for p in self.open_positions],
            "closed_trades_count": len(self._closed_trades),
        }

    def _record_closed_trade(self, pos: Position, realized: float, fill: Fill) -> None:
        trade = {
            "instrument_id": pos.instrument_id,
            "strategy_id": pos.strategy_id,
            "pair_id": pos.pair_id,
            "side": pos.side.value,
            "entry_price": pos.entry_price,
            "exit_price": fill.price,
            "quantity": fill.quantity,
            "realized_pnl": realized,
            "funding_pnl": pos.funding_pnl,
            "commission": pos.total_commission,
            "net_pnl": realized + pos.funding_pnl - pos.total_commission,
            "trade_count": pos.trade_count,
            "ts_opened": pos.ts_opened,
            "ts_closed": time.time(),
            "duration_hours": (time.time() - pos.ts_opened) / 3600 if pos.ts_opened > 0 else 0,
        }
        self._closed_trades.append(trade)
        if len(self._closed_trades) > 500:
            self._closed_trades = self._closed_trades[-300:]

    def _emit_event(self, event_type: EventType, data: dict[str, Any]) -> None:
        if self._event_bus:
            self._event_bus.emit_sync(Event(
                event_type=event_type,
                source="position_manager",
                data=data,
            ))

    @property
    def closed_trades(self) -> list[dict[str, Any]]:
        return list(self._closed_trades)
