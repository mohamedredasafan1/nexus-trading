"""Order and position models — lifecycle management for execution engine."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    ALO = "alo"              # Add-Liquidity-Only (maker only, 0.02% rebate on HL)
    POST_ONLY = "post_only"  # alias for ALO on some venues
    STOP_MARKET = "stop_market"
    STOP_LIMIT = "stop_limit"
    TAKE_PROFIT = "take_profit"


class OrderStatus(str, Enum):
    PENDING = "pending"         # created, not yet submitted
    SUBMITTED = "submitted"     # sent to exchange
    ACCEPTED = "accepted"       # acknowledged by exchange
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class TimeInForce(str, Enum):
    GTC = "gtc"    # Good-Till-Cancel
    IOC = "ioc"    # Immediate-Or-Cancel
    FOK = "fok"    # Fill-Or-Kill
    GTD = "gtd"    # Good-Till-Date
    ALO = "alo"    # Add-Liquidity-Only


class PositionSide(str, Enum):
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


# ---------------------------------------------------------------------------
# Order
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Order:
    """Represents a single order in the execution pipeline."""
    instrument_id: str
    side: OrderSide
    quantity: float
    order_type: OrderType = OrderType.LIMIT
    price: float | None = None              # required for limit/ALO
    stop_price: float | None = None         # for stop orders
    time_in_force: TimeInForce = TimeInForce.GTC
    reduce_only: bool = False
    client_order_id: str = ""
    exchange_order_id: str = ""
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: float = 0.0
    avg_fill_price: float = 0.0
    commission: float = 0.0                 # total fees paid/earned
    commission_asset: str = "USDC"
    slippage_bps: float = 0.0              # realized slippage vs expected
    ts_created: float = 0.0
    ts_submitted: float = 0.0
    ts_last_update: float = 0.0
    strategy_id: str = ""                   # which strategy placed it
    pair_id: str = ""                       # which pair (for stat-arb)
    tags: dict[str, str] = field(default_factory=dict)
    fills: list[Fill] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.client_order_id:
            self.client_order_id = f"NX-{uuid.uuid4().hex[:12]}"
        if self.ts_created == 0.0:
            self.ts_created = time.time()

    @property
    def is_active(self) -> bool:
        return self.status in (
            OrderStatus.PENDING,
            OrderStatus.SUBMITTED,
            OrderStatus.ACCEPTED,
            OrderStatus.PARTIALLY_FILLED,
        )

    @property
    def is_done(self) -> bool:
        return self.status in (
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
            OrderStatus.EXPIRED,
        )

    @property
    def remaining_quantity(self) -> float:
        return max(0.0, self.quantity - self.filled_quantity)

    @property
    def fill_pct(self) -> float:
        if self.quantity == 0:
            return 0.0
        return self.filled_quantity / self.quantity

    @property
    def notional(self) -> float:
        p = self.avg_fill_price if self.avg_fill_price > 0 else (self.price or 0.0)
        return p * self.quantity

    @property
    def is_alo(self) -> bool:
        return self.order_type in (OrderType.ALO, OrderType.POST_ONLY) or \
               self.time_in_force == TimeInForce.ALO

    def apply_fill(self, fill: Fill) -> None:
        """Apply a fill to this order, updating status and avg price."""
        prev_notional = self.avg_fill_price * self.filled_quantity
        self.filled_quantity += fill.quantity
        new_notional = prev_notional + fill.price * fill.quantity
        self.avg_fill_price = new_notional / self.filled_quantity if self.filled_quantity > 0 else 0.0
        self.commission += fill.commission
        self.fills.append(fill)
        self.ts_last_update = fill.ts_event
        if self.filled_quantity >= self.quantity:
            self.status = OrderStatus.FILLED
        else:
            self.status = OrderStatus.PARTIALLY_FILLED
        # Calculate slippage vs limit price
        if self.price and self.price > 0:
            if self.side == OrderSide.BUY:
                self.slippage_bps = ((fill.price - self.price) / self.price) * 10_000
            else:
                self.slippage_bps = ((self.price - fill.price) / self.price) * 10_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "side": self.side.value,
            "quantity": self.quantity,
            "order_type": self.order_type.value,
            "price": self.price,
            "status": self.status.value,
            "filled_quantity": self.filled_quantity,
            "avg_fill_price": self.avg_fill_price,
            "commission": self.commission,
            "slippage_bps": self.slippage_bps,
            "client_order_id": self.client_order_id,
            "exchange_order_id": self.exchange_order_id,
            "strategy_id": self.strategy_id,
            "pair_id": self.pair_id,
            "is_alo": self.is_alo,
            "ts_created": self.ts_created,
        }


# ---------------------------------------------------------------------------
# Fill
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Fill:
    """A single execution fill from the exchange."""
    fill_id: str
    instrument_id: str
    order_id: str                 # client_order_id
    side: OrderSide
    price: float
    quantity: float
    commission: float = 0.0       # negative = rebate (maker on HL)
    commission_asset: str = "USDC"
    is_maker: bool = False
    ts_event: float = 0.0
    venue: str = "hyperliquid"
    trade_id: str = ""            # exchange trade ID

    def __post_init__(self) -> None:
        if self.ts_event == 0.0:
            self.ts_event = time.time()
        if not self.fill_id:
            self.fill_id = f"F-{uuid.uuid4().hex[:8]}"

    @property
    def notional(self) -> float:
        return self.price * self.quantity

    @property
    def net_notional(self) -> float:
        """Notional after commission (positive commission = cost)."""
        return self.notional + self.commission

    def to_dict(self) -> dict[str, Any]:
        return {
            "fill_id": self.fill_id,
            "instrument_id": self.instrument_id,
            "order_id": self.order_id,
            "side": self.side.value,
            "price": self.price,
            "quantity": self.quantity,
            "commission": self.commission,
            "is_maker": self.is_maker,
            "ts_event": self.ts_event,
        }


# ---------------------------------------------------------------------------
# Position
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Position:
    """Tracked position for a single instrument."""
    instrument_id: str
    side: PositionSide = PositionSide.FLAT
    quantity: float = 0.0                   # always positive (side indicates direction)
    entry_price: float = 0.0               # avg entry
    current_price: float = 0.0             # last mark price
    leverage: float = 1.0
    liquidation_price: float = 0.0
    margin_used: float = 0.0
    realized_pnl: float = 0.0             # closed P&L
    unrealized_pnl: float = 0.0           # open P&L (mark-to-market)
    total_commission: float = 0.0
    funding_pnl: float = 0.0              # accumulated funding payments
    trade_count: int = 0
    ts_opened: float = 0.0
    ts_last_update: float = 0.0
    strategy_id: str = ""
    pair_id: str = ""
    venue: str = "hyperliquid"
    sub_account: str = ""

    @property
    def is_open(self) -> bool:
        return self.side != PositionSide.FLAT and self.quantity > 0

    @property
    def notional(self) -> float:
        return self.current_price * self.quantity

    @property
    def entry_notional(self) -> float:
        return self.entry_price * self.quantity

    @property
    def signed_quantity(self) -> float:
        """Positive for long, negative for short."""
        if self.side == PositionSide.LONG:
            return self.quantity
        elif self.side == PositionSide.SHORT:
            return -self.quantity
        return 0.0

    @property
    def total_pnl(self) -> float:
        return self.realized_pnl + self.unrealized_pnl + self.funding_pnl - self.total_commission

    @property
    def pnl_pct(self) -> float:
        """P&L as percentage of entry notional."""
        en = self.entry_notional
        if en == 0:
            return 0.0
        return (self.total_pnl / en) * 100

    def update_mark(self, price: float) -> None:
        """Update position with latest mark price."""
        self.current_price = price
        self.ts_last_update = time.time()
        if self.side == PositionSide.LONG:
            self.unrealized_pnl = (price - self.entry_price) * self.quantity
        elif self.side == PositionSide.SHORT:
            self.unrealized_pnl = (self.entry_price - price) * self.quantity
        else:
            self.unrealized_pnl = 0.0

    def apply_funding(self, rate: float) -> float:
        """Apply funding rate to position. Returns funding P&L for this period."""
        # Long pays positive rate, short receives positive rate
        if self.side == PositionSide.LONG:
            funding = -self.notional * rate
        elif self.side == PositionSide.SHORT:
            funding = self.notional * rate
        else:
            funding = 0.0
        self.funding_pnl += funding
        return funding

    def apply_fill(self, fill: Fill) -> float:
        """Apply a fill to update the position. Returns realized P&L from this fill."""
        realized = 0.0
        self.total_commission += fill.commission
        self.trade_count += 1
        self.ts_last_update = fill.ts_event

        if self.side == PositionSide.FLAT:
            # Opening new position
            self.side = PositionSide.LONG if fill.side == OrderSide.BUY else PositionSide.SHORT
            self.quantity = fill.quantity
            self.entry_price = fill.price
            self.current_price = fill.price
            self.ts_opened = fill.ts_event
        elif (self.side == PositionSide.LONG and fill.side == OrderSide.BUY) or \
             (self.side == PositionSide.SHORT and fill.side == OrderSide.SELL):
            # Adding to position — adjust avg entry
            total_notional = self.entry_price * self.quantity + fill.price * fill.quantity
            self.quantity += fill.quantity
            self.entry_price = total_notional / self.quantity if self.quantity > 0 else 0.0
        else:
            # Reducing or flipping position
            close_qty = min(fill.quantity, self.quantity)
            if self.side == PositionSide.LONG:
                realized = (fill.price - self.entry_price) * close_qty
            else:
                realized = (self.entry_price - fill.price) * close_qty
            self.realized_pnl += realized

            remaining = fill.quantity - close_qty
            self.quantity -= close_qty

            if self.quantity <= 1e-12:
                if remaining > 1e-12:
                    # Flip position
                    self.side = PositionSide.LONG if fill.side == OrderSide.BUY else PositionSide.SHORT
                    self.quantity = remaining
                    self.entry_price = fill.price
                    self.ts_opened = fill.ts_event
                else:
                    # Fully closed
                    self.side = PositionSide.FLAT
                    self.quantity = 0.0
                    self.entry_price = 0.0
                    self.unrealized_pnl = 0.0

        self.update_mark(fill.price)
        return realized

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "side": self.side.value,
            "quantity": self.quantity,
            "entry_price": self.entry_price,
            "current_price": self.current_price,
            "leverage": self.leverage,
            "realized_pnl": round(self.realized_pnl, 4),
            "unrealized_pnl": round(self.unrealized_pnl, 4),
            "funding_pnl": round(self.funding_pnl, 4),
            "total_pnl": round(self.total_pnl, 4),
            "pnl_pct": round(self.pnl_pct, 2),
            "total_commission": round(self.total_commission, 4),
            "trade_count": self.trade_count,
            "strategy_id": self.strategy_id,
            "pair_id": self.pair_id,
            "is_open": self.is_open,
        }


# ---------------------------------------------------------------------------
# Order Pair (for stat-arb: two legs)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class OrderPair:
    """Represents a stat-arb order pair: long one leg, short the other."""
    pair_id: str
    long_order: Order
    short_order: Order
    hedge_ratio: float = 1.0
    spread_z_at_entry: float = 0.0
    strategy_id: str = "stat_arb"
    ts_created: float = 0.0

    def __post_init__(self) -> None:
        if self.ts_created == 0.0:
            self.ts_created = time.time()
        self.long_order.pair_id = self.pair_id
        self.short_order.pair_id = self.pair_id

    @property
    def is_active(self) -> bool:
        return self.long_order.is_active or self.short_order.is_active

    @property
    def is_fully_filled(self) -> bool:
        return self.long_order.status == OrderStatus.FILLED and \
               self.short_order.status == OrderStatus.FILLED

    @property
    def total_commission(self) -> float:
        return self.long_order.commission + self.short_order.commission

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "long": self.long_order.to_dict(),
            "short": self.short_order.to_dict(),
            "hedge_ratio": self.hedge_ratio,
            "spread_z_at_entry": self.spread_z_at_entry,
        }
