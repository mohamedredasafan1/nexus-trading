"""Execution simulator — realistic order execution simulation for strategy testing.

Simulates realistic order execution with venue-specific latency models,
queue position estimation, partial fills, and market impact.

Features:
- Venue-specific latency simulation (Hyperliquid, Binance, OKX, Bybit)
- Queue position estimation for limit orders
- Partial fill simulation
- Market impact modeling (temporary + permanent)
- Maker/taker classification
- Fill probability estimation
- Rejection and timeout handling
- Multi-venue execution path analysis
"""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class FillStatus(str, Enum):
    PENDING = "pending"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class ExecutionVenue(str, Enum):
    HYPERLIQUID = "hyperliquid"
    BINANCE = "binance"
    OKX = "okx"
    BYBIT = "bybit"


@dataclass(slots=True)
class VenueLatencyProfile:
    """Latency characteristics for a trading venue."""
    venue: ExecutionVenue
    base_latency_ms: float          # Median latency
    latency_std_ms: float           # Latency variation
    p99_latency_ms: float           # 99th percentile
    rejection_rate: float           # Probability of rejection
    timeout_ms: float               # Order timeout
    max_orders_per_second: int      # Rate limit

    # Market microstructure
    avg_spread_bps: float           # Average spread
    avg_depth_usd: float            # Average depth at best level
    maker_fee_bps: float            # Maker fee
    taker_fee_bps: float            # Taker fee

    def sample_latency(self) -> float:
        """Sample a realistic latency from this venue's distribution."""
        # Log-normal distribution for latency
        mu = math.log(self.base_latency_ms)
        sigma = self.latency_std_ms / self.base_latency_ms
        latency = random.lognormvariate(mu, sigma)
        return min(latency, self.p99_latency_ms * 2)


# Default venue profiles
VENUE_PROFILES = {
    ExecutionVenue.HYPERLIQUID: VenueLatencyProfile(
        venue=ExecutionVenue.HYPERLIQUID,
        base_latency_ms=15, latency_std_ms=5, p99_latency_ms=50,
        rejection_rate=0.001, timeout_ms=5000, max_orders_per_second=100,
        avg_spread_bps=1.5, avg_depth_usd=50000,
        maker_fee_bps=0.2, taker_fee_bps=0.5,
    ),
    ExecutionVenue.BINANCE: VenueLatencyProfile(
        venue=ExecutionVenue.BINANCE,
        base_latency_ms=20, latency_std_ms=8, p99_latency_ms=80,
        rejection_rate=0.002, timeout_ms=5000, max_orders_per_second=50,
        avg_spread_bps=1.0, avg_depth_usd=200000,
        maker_fee_bps=0.2, taker_fee_bps=0.4,
    ),
    ExecutionVenue.OKX: VenueLatencyProfile(
        venue=ExecutionVenue.OKX,
        base_latency_ms=25, latency_std_ms=10, p99_latency_ms=100,
        rejection_rate=0.003, timeout_ms=5000, max_orders_per_second=40,
        avg_spread_bps=1.2, avg_depth_usd=100000,
        maker_fee_bps=0.2, taker_fee_bps=0.5,
    ),
    ExecutionVenue.BYBIT: VenueLatencyProfile(
        venue=ExecutionVenue.BYBIT,
        base_latency_ms=20, latency_std_ms=7, p99_latency_ms=70,
        rejection_rate=0.002, timeout_ms=5000, max_orders_per_second=50,
        avg_spread_bps=1.3, avg_depth_usd=80000,
        maker_fee_bps=0.1, taker_fee_bps=0.6,
    ),
}


@dataclass
class SimulatedOrder:
    """An order being simulated through execution."""
    order_id: str
    instrument_id: str
    side: str              # "buy" or "sell"
    quantity: float
    price: float           # Limit price (0 for market)
    order_type: str        # "market", "limit", "ioc"
    venue: ExecutionVenue
    submitted_at: float = 0.0
    status: FillStatus = FillStatus.PENDING

    # Fill tracking
    filled_quantity: float = 0.0
    avg_fill_price: float = 0.0
    fills: list[dict[str, Any]] = field(default_factory=list)

    # Execution metrics
    latency_ms: float = 0.0
    slippage_bps: float = 0.0
    market_impact_bps: float = 0.0
    fee_paid: float = 0.0
    is_maker: bool = False

    # Queue position
    queue_position: int = 0
    queue_depth: float = 0.0

    def __post_init__(self) -> None:
        if self.submitted_at == 0:
            self.submitted_at = time.time()

    @property
    def fill_ratio(self) -> float:
        return self.filled_quantity / max(self.quantity, 1e-10)

    @property
    def remaining(self) -> float:
        return self.quantity - self.filled_quantity

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "instrument": self.instrument_id,
            "side": self.side,
            "type": self.order_type,
            "venue": self.venue.value,
            "qty": round(self.quantity, 6),
            "price": round(self.price, 4),
            "status": self.status.value,
            "fill_ratio": round(self.fill_ratio, 4),
            "avg_fill": round(self.avg_fill_price, 4),
            "latency_ms": round(self.latency_ms, 1),
            "slippage_bps": round(self.slippage_bps, 2),
            "fee_paid": round(self.fee_paid, 6),
            "is_maker": self.is_maker,
        }


@dataclass(slots=True)
class MarketImpactEstimate:
    """Estimated market impact of an order."""
    temporary_impact_bps: float     # Reverts after execution
    permanent_impact_bps: float     # Permanent price displacement
    total_impact_bps: float
    participation_rate: float       # Order size / market volume
    estimated_cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "temp_impact_bps": round(self.temporary_impact_bps, 2),
            "perm_impact_bps": round(self.permanent_impact_bps, 2),
            "total_impact_bps": round(self.total_impact_bps, 2),
            "participation": round(self.participation_rate, 4),
            "cost_usd": round(self.estimated_cost_usd, 4),
        }


class MarketImpactModel:
    """Models market impact using the Almgren-Chriss framework.

    Decomposes impact into temporary (execution) and permanent
    (information) components.
    """

    def __init__(
        self,
        temporary_coefficient: float = 0.1,
        permanent_coefficient: float = 0.05,
        volatility_sensitivity: float = 1.5,
    ) -> None:
        self.temp_coeff = temporary_coefficient
        self.perm_coeff = permanent_coefficient
        self.vol_sensitivity = volatility_sensitivity

    def estimate(
        self,
        order_notional: float,
        daily_volume_usd: float,
        current_spread_bps: float,
        volatility: float = 0.3,
    ) -> MarketImpactEstimate:
        """Estimate market impact of an order."""
        participation = order_notional / max(daily_volume_usd, 1)

        # Temporary impact: proportional to sqrt(participation)
        temp_impact = (
            self.temp_coeff *
            current_spread_bps *
            math.sqrt(participation) *
            (1 + self.vol_sensitivity * volatility)
        )

        # Permanent impact: proportional to participation
        perm_impact = (
            self.perm_coeff *
            current_spread_bps *
            participation *
            volatility
        )

        total = temp_impact + perm_impact
        cost = order_notional * total / 10000

        return MarketImpactEstimate(
            temporary_impact_bps=temp_impact,
            permanent_impact_bps=perm_impact,
            total_impact_bps=total,
            participation_rate=participation,
            estimated_cost_usd=cost,
        )


class QueuePositionEstimator:
    """Estimates queue position for limit orders."""

    def __init__(self) -> None:
        self._queue_depths: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=100))

    def update_depth(self, instrument_id: str, depth_at_level: float) -> None:
        """Update the observed depth at best level."""
        self._queue_depths[instrument_id].append(depth_at_level)

    def estimate_position(
        self,
        instrument_id: str,
        order_size: float,
        is_aggressive: bool = False,
    ) -> tuple[int, float]:
        """Estimate queue position and fill probability.

        Returns (estimated_position, fill_probability).
        """
        depths = self._queue_depths.get(instrument_id)
        if not depths:
            return 0, 0.5

        avg_depth = float(np.mean(list(depths)))

        if is_aggressive:
            position = 0
            fill_prob = 0.95
        else:
            # Join at back of queue
            position = max(1, int(avg_depth / max(order_size, 0.001)))
            # Fill probability decreases with position
            fill_prob = max(0.1, 1 - position / max(position + 10, 1))

        return position, fill_prob

    def estimate_fill_time(
        self,
        instrument_id: str,
        queue_position: int,
        avg_trade_rate: float = 10.0,  # Trades per second
    ) -> float:
        """Estimate time to fill in seconds."""
        if queue_position == 0:
            return 0.0
        return queue_position / max(avg_trade_rate, 0.1)


class ExecutionSimulator:
    """
    Realistic order execution simulator.

    Simulates order execution across venues with realistic
    latency, partial fills, market impact, and fee structures.

    Parameters:
        default_venue: Default execution venue
        enable_market_impact: Whether to model market impact
    """

    def __init__(
        self,
        default_venue: ExecutionVenue = ExecutionVenue.HYPERLIQUID,
        enable_market_impact: bool = True,
    ) -> None:
        self.default_venue = default_venue
        self.enable_impact = enable_market_impact

        self._impact_model = MarketImpactModel()
        self._queue_estimator = QueuePositionEstimator()
        self._profiles = dict(VENUE_PROFILES)
        self._order_counter: int = 0
        self._execution_history: list[SimulatedOrder] = []
        self._rng = random.Random(42)

        # Execution statistics
        self._stats: dict[str, Any] = defaultdict(lambda: {
            "orders": 0, "fills": 0, "partial_fills": 0,
            "rejections": 0, "total_slippage_bps": 0,
            "total_fees": 0, "avg_latency_ms": 0,
        })

    def simulate_execution(
        self,
        instrument_id: str,
        side: str,
        quantity: float,
        price: float = 0.0,
        order_type: str = "market",
        venue: ExecutionVenue | None = None,
        market_price: float = 0.0,
        daily_volume: float = 1e8,
        volatility: float = 0.3,
    ) -> SimulatedOrder:
        """Simulate order execution and return the result."""
        venue = venue or self.default_venue
        profile = self._profiles[venue]

        self._order_counter += 1
        order = SimulatedOrder(
            order_id=f"SIM-{self._order_counter:06d}",
            instrument_id=instrument_id,
            side=side,
            quantity=quantity,
            price=price if order_type == "limit" else market_price,
            order_type=order_type,
            venue=venue,
        )

        # Simulate latency
        order.latency_ms = profile.sample_latency()

        # Check for rejection
        if self._rng.random() < profile.rejection_rate:
            order.status = FillStatus.REJECTED
            self._stats[venue.value]["rejections"] += 1
            self._execution_history.append(order)
            return order

        # Determine fill
        if order_type == "market":
            self._simulate_market_fill(order, profile, market_price, daily_volume, volatility)
        elif order_type == "limit":
            self._simulate_limit_fill(order, profile, market_price)
        elif order_type == "ioc":
            self._simulate_ioc_fill(order, profile, market_price)

        # Record stats
        stats = self._stats[venue.value]
        stats["orders"] += 1
        if order.status == FillStatus.FILLED:
            stats["fills"] += 1
        elif order.status == FillStatus.PARTIALLY_FILLED:
            stats["partial_fills"] += 1
        stats["total_slippage_bps"] += order.slippage_bps
        stats["total_fees"] += order.fee_paid

        # Rolling avg latency
        n = stats["orders"]
        stats["avg_latency_ms"] = (
            stats["avg_latency_ms"] * (n - 1) / n + order.latency_ms / n
        )

        self._execution_history.append(order)
        if len(self._execution_history) > 5000:
            self._execution_history = self._execution_history[-2500:]

        return order

    def _simulate_market_fill(
        self,
        order: SimulatedOrder,
        profile: VenueLatencyProfile,
        market_price: float,
        daily_volume: float,
        volatility: float,
    ) -> None:
        """Simulate market order fill."""
        notional = order.quantity * market_price

        # Market impact
        impact_bps = 0.0
        if self.enable_impact:
            impact = self._impact_model.estimate(
                notional, daily_volume,
                profile.avg_spread_bps, volatility,
            )
            impact_bps = impact.total_impact_bps
            order.market_impact_bps = impact_bps

        # Slippage: spread/2 + impact + random noise
        base_slippage = profile.avg_spread_bps / 2
        noise = abs(self._rng.gauss(0, 0.3))
        total_slippage = base_slippage + impact_bps + noise

        # Fill price
        if order.side == "buy":
            fill_price = market_price * (1 + total_slippage / 10000)
        else:
            fill_price = market_price * (1 - total_slippage / 10000)

        # Fees (taker)
        fee = notional * profile.taker_fee_bps / 10000

        # Fill
        order.status = FillStatus.FILLED
        order.filled_quantity = order.quantity
        order.avg_fill_price = fill_price
        order.slippage_bps = total_slippage
        order.fee_paid = fee
        order.is_maker = False
        order.fills.append({
            "price": fill_price,
            "qty": order.quantity,
            "fee": fee,
            "ts": time.time(),
        })

    def _simulate_limit_fill(
        self,
        order: SimulatedOrder,
        profile: VenueLatencyProfile,
        market_price: float,
    ) -> None:
        """Simulate limit order fill."""
        # Check if limit price is marketable
        is_marketable = (
            (order.side == "buy" and order.price >= market_price) or
            (order.side == "sell" and order.price <= market_price)
        )

        if is_marketable:
            # Fills immediately as taker
            notional = order.quantity * order.price
            fee = notional * profile.taker_fee_bps / 10000

            order.status = FillStatus.FILLED
            order.filled_quantity = order.quantity
            order.avg_fill_price = order.price
            order.fee_paid = fee
            order.is_maker = False
            order.slippage_bps = abs(order.price - market_price) / market_price * 10000
        else:
            # Queue as maker
            queue_pos, fill_prob = self._queue_estimator.estimate_position(
                order.instrument_id, order.quantity,
            )
            order.queue_position = queue_pos

            # Simulate fill probability
            if self._rng.random() < fill_prob:
                # Partial or full fill
                fill_pct = min(1.0, self._rng.betavariate(2, 1))
                filled_qty = order.quantity * fill_pct

                notional = filled_qty * order.price
                fee = notional * profile.maker_fee_bps / 10000

                if fill_pct > 0.99:
                    order.status = FillStatus.FILLED
                else:
                    order.status = FillStatus.PARTIALLY_FILLED

                order.filled_quantity = filled_qty
                order.avg_fill_price = order.price
                order.fee_paid = fee
                order.is_maker = True
                order.slippage_bps = 0  # No slippage for maker
            else:
                order.status = FillStatus.PENDING

    def _simulate_ioc_fill(
        self,
        order: SimulatedOrder,
        profile: VenueLatencyProfile,
        market_price: float,
    ) -> None:
        """Simulate Immediate-Or-Cancel fill."""
        is_marketable = (
            (order.side == "buy" and order.price >= market_price) or
            (order.side == "sell" and order.price <= market_price)
        )

        if is_marketable:
            # Fill what's available
            available_pct = min(1.0, self._rng.betavariate(3, 1))
            filled_qty = order.quantity * available_pct

            notional = filled_qty * market_price
            fee = notional * profile.taker_fee_bps / 10000

            if available_pct > 0.99:
                order.status = FillStatus.FILLED
            elif available_pct > 0:
                order.status = FillStatus.PARTIALLY_FILLED
            else:
                order.status = FillStatus.CANCELLED

            order.filled_quantity = filled_qty
            order.avg_fill_price = market_price
            order.fee_paid = fee
        else:
            order.status = FillStatus.CANCELLED

    def estimate_best_venue(
        self,
        instrument_id: str,
        quantity: float,
        side: str,
        market_price: float,
    ) -> dict[str, Any]:
        """Estimate which venue offers best execution."""
        results = {}
        notional = quantity * market_price

        for venue, profile in self._profiles.items():
            # Expected cost = spread/2 + fees + impact
            spread_cost = notional * profile.avg_spread_bps / 2 / 10000
            taker_fee = notional * profile.taker_fee_bps / 10000

            impact = self._impact_model.estimate(
                notional, profile.avg_depth_usd * 24,
                profile.avg_spread_bps,
            )

            total_cost = spread_cost + taker_fee + impact.estimated_cost_usd

            results[venue.value] = {
                "spread_cost": round(spread_cost, 4),
                "fee": round(taker_fee, 4),
                "impact": round(impact.estimated_cost_usd, 4),
                "total_cost": round(total_cost, 4),
                "latency_ms": profile.base_latency_ms,
            }

        # Sort by total cost
        best = min(results, key=lambda v: results[v]["total_cost"])
        for v in results:
            results[v]["is_best"] = v == best

        return results

    def execution_analytics(self) -> dict[str, Any]:
        """Comprehensive execution analytics."""
        if not self._execution_history:
            return {}

        filled = [o for o in self._execution_history if o.status == FillStatus.FILLED]
        if not filled:
            return {"total_orders": len(self._execution_history), "fills": 0}

        slippages = [o.slippage_bps for o in filled]
        latencies = [o.latency_ms for o in filled]
        maker_count = sum(1 for o in filled if o.is_maker)

        return {
            "total_orders": len(self._execution_history),
            "fills": len(filled),
            "fill_rate": round(len(filled) / len(self._execution_history), 4),
            "avg_slippage_bps": round(float(np.mean(slippages)), 2),
            "p95_slippage_bps": round(float(np.percentile(slippages, 95)), 2),
            "avg_latency_ms": round(float(np.mean(latencies)), 1),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 1),
            "maker_rate": round(maker_count / max(len(filled), 1), 4),
            "total_fees": round(sum(o.fee_paid for o in filled), 4),
            "venue_stats": dict(self._stats),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "total_simulated": len(self._execution_history),
            "venues_available": list(self._profiles.keys()),
            "analytics": self.execution_analytics(),
        }
