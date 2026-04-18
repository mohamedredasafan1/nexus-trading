"""Order book aggregator — multi-level book management and analysis.

Maintains a real-time aggregated order book, computes microstructure
metrics, and provides depth analysis for execution optimization.

Features:
- Multi-level bid/ask book management
- Weighted mid-price calculation
- Book imbalance at multiple depths
- Depth-weighted spread
- Volume profile from book snapshots
- Trade flow toxicity estimation
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class BookLevel:
    """A single price level in the order book."""
    price: float
    quantity: float
    num_orders: int = 1
    ts: float = 0.0


@dataclass(slots=True)
class BookSnapshot:
    """Complete order book snapshot."""
    instrument_id: str
    bids: list[BookLevel]  # Sorted descending by price
    asks: list[BookLevel]  # Sorted ascending by price
    ts: float = 0.0

    @property
    def mid_price(self) -> float:
        if self.bids and self.asks:
            return (self.bids[0].price + self.asks[0].price) / 2
        return 0.0

    @property
    def spread(self) -> float:
        if self.bids and self.asks:
            return self.asks[0].price - self.bids[0].price
        return 0.0

    @property
    def spread_bps(self) -> float:
        mid = self.mid_price
        if mid > 0:
            return (self.spread / mid) * 10_000
        return 0.0


@dataclass(slots=True)
class MicrostructureMetrics:
    """Market microstructure metrics derived from order book."""
    instrument_id: str
    mid_price: float
    weighted_mid: float
    spread_bps: float
    bid_depth_usd: float         # Total bid depth in USD
    ask_depth_usd: float         # Total ask depth in USD
    imbalance_ratio: float       # -1 (all asks) to +1 (all bids)
    depth_imbalance_5: float     # Imbalance at top 5 levels
    depth_imbalance_10: float    # Imbalance at top 10 levels
    vpin: float                  # Volume-sync probability of informed trading
    kyle_lambda: float           # Price impact coefficient
    toxicity_score: float        # Trade flow toxicity 0-1
    ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 6) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


class OrderBookAggregator:
    """
    Real-time order book aggregation and microstructure analysis.

    Maintains order book state, computes market microstructure metrics,
    and provides depth analysis for smart execution.

    Parameters:
        max_levels: Maximum book levels to track
        snapshot_history: Number of snapshots to keep
        vpin_window: Window for VPIN calculation
    """

    def __init__(
        self,
        max_levels: int = 20,
        snapshot_history: int = 500,
        vpin_window: int = 50,
        tick_size: float = 0.01,
    ) -> None:
        self.max_levels = max_levels
        self.vpin_window = vpin_window
        self.tick_size = tick_size

        self._books: dict[str, BookSnapshot] = {}
        self._snapshots: dict[str, deque[BookSnapshot]] = {}
        self._trade_flow: dict[str, deque[tuple[float, float, str]]] = {}
        self._metrics_cache: dict[str, MicrostructureMetrics] = {}

    def update_book(
        self,
        instrument_id: str,
        bids: list[tuple[float, float]],
        asks: list[tuple[float, float]],
    ) -> MicrostructureMetrics:
        """
        Update order book for an instrument.

        Args:
            instrument_id: Instrument ID
            bids: List of (price, quantity) sorted desc by price
            asks: List of (price, quantity) sorted asc by price
        """
        now = time.time()

        bid_levels = [BookLevel(price=p, quantity=q, ts=now) for p, q in bids[:self.max_levels]]
        ask_levels = [BookLevel(price=p, quantity=q, ts=now) for p, q in asks[:self.max_levels]]

        snapshot = BookSnapshot(
            instrument_id=instrument_id,
            bids=bid_levels,
            asks=ask_levels,
            ts=now,
        )

        self._books[instrument_id] = snapshot

        if instrument_id not in self._snapshots:
            self._snapshots[instrument_id] = deque(maxlen=500)
        self._snapshots[instrument_id].append(snapshot)

        metrics = self._compute_metrics(snapshot)
        self._metrics_cache[instrument_id] = metrics

        return metrics

    def record_trade(
        self,
        instrument_id: str,
        price: float,
        quantity: float,
        side: str,
    ) -> None:
        """Record a trade for flow analysis."""
        if instrument_id not in self._trade_flow:
            self._trade_flow[instrument_id] = deque(maxlen=1000)
        self._trade_flow[instrument_id].append((price, quantity, side))

    def get_metrics(self, instrument_id: str) -> MicrostructureMetrics | None:
        return self._metrics_cache.get(instrument_id)

    def get_book(self, instrument_id: str) -> BookSnapshot | None:
        return self._books.get(instrument_id)

    def depth_at_price(
        self, instrument_id: str, price: float, side: str,
    ) -> float:
        """Get cumulative depth at a specific price level."""
        book = self._books.get(instrument_id)
        if not book:
            return 0.0

        levels = book.bids if side == "bid" else book.asks
        depth = 0.0
        for level in levels:
            if side == "bid" and level.price >= price:
                depth += level.quantity * level.price
            elif side == "ask" and level.price <= price:
                depth += level.quantity * level.price

        return depth

    def price_impact(
        self, instrument_id: str, side: str, notional_usd: float,
    ) -> float:
        """Estimate price impact for a given order size."""
        book = self._books.get(instrument_id)
        if not book:
            return 0.0

        levels = book.asks if side == "buy" else book.bids
        remaining = notional_usd
        total_qty = 0.0
        total_cost = 0.0

        for level in levels:
            level_notional = level.quantity * level.price
            if remaining <= 0:
                break
            consumed = min(remaining, level_notional)
            qty = consumed / level.price
            total_qty += qty
            total_cost += consumed
            remaining -= consumed

        if total_qty <= 0:
            return 0.0

        avg_price = total_cost / total_qty
        mid = book.mid_price
        if mid <= 0:
            return 0.0

        if side == "buy":
            return ((avg_price - mid) / mid) * 10_000
        else:
            return ((mid - avg_price) / mid) * 10_000

    def _compute_metrics(self, snapshot: BookSnapshot) -> MicrostructureMetrics:
        """Compute microstructure metrics from book snapshot."""
        bids = snapshot.bids
        asks = snapshot.asks

        # Mid and spread
        mid = snapshot.mid_price
        spread_bps = snapshot.spread_bps

        # Weighted mid (size-weighted)
        if bids and asks:
            bid_size = bids[0].quantity
            ask_size = asks[0].quantity
            total = bid_size + ask_size
            weighted_mid = (bids[0].price * ask_size + asks[0].price * bid_size) / total \
                if total > 0 else mid
        else:
            weighted_mid = mid

        # Depth in USD
        bid_depth = sum(l.price * l.quantity for l in bids)
        ask_depth = sum(l.price * l.quantity for l in asks)

        # Imbalance at top of book
        total_depth = bid_depth + ask_depth
        imbalance = (bid_depth - ask_depth) / total_depth if total_depth > 0 else 0.0

        # Multi-level imbalance
        def level_imbalance(n: int) -> float:
            b = sum(l.price * l.quantity for l in bids[:n])
            a = sum(l.price * l.quantity for l in asks[:n])
            t = b + a
            return (b - a) / t if t > 0 else 0.0

        imb_5 = level_imbalance(5)
        imb_10 = level_imbalance(10)

        # VPIN (simplified)
        vpin = self._compute_vpin(snapshot.instrument_id)

        # Kyle's lambda (price impact coefficient)
        kyle = self._compute_kyle_lambda(snapshot.instrument_id)

        # Toxicity score
        toxicity = min(1.0, abs(vpin) * 2)

        return MicrostructureMetrics(
            instrument_id=snapshot.instrument_id,
            mid_price=mid,
            weighted_mid=weighted_mid,
            spread_bps=spread_bps,
            bid_depth_usd=bid_depth,
            ask_depth_usd=ask_depth,
            imbalance_ratio=imbalance,
            depth_imbalance_5=imb_5,
            depth_imbalance_10=imb_10,
            vpin=vpin,
            kyle_lambda=kyle,
            toxicity_score=toxicity,
            ts=time.time(),
        )

    def _compute_vpin(self, instrument_id: str) -> float:
        """Compute Volume-sync Probability of Informed Trading."""
        trades = self._trade_flow.get(instrument_id)
        if not trades or len(trades) < self.vpin_window:
            return 0.0

        recent = list(trades)[-self.vpin_window:]
        buy_vol = sum(q for _, q, s in recent if s == "buy")
        sell_vol = sum(q for _, q, s in recent if s == "sell")
        total_vol = buy_vol + sell_vol

        if total_vol <= 0:
            return 0.0

        return abs(buy_vol - sell_vol) / total_vol

    def _compute_kyle_lambda(self, instrument_id: str) -> float:
        """Estimate Kyle's lambda (price impact per unit volume)."""
        snapshots = self._snapshots.get(instrument_id)
        if not snapshots or len(snapshots) < 10:
            return 0.0

        recent = list(snapshots)[-20:]
        prices = [s.mid_price for s in recent if s.mid_price > 0]
        if len(prices) < 5:
            return 0.0

        price_changes = np.abs(np.diff(prices))
        avg_change = float(np.mean(price_changes))
        avg_depth = float(np.mean([
            (s.bids[0].quantity + s.asks[0].quantity) / 2
            for s in recent if s.bids and s.asks
        ])) if recent else 1.0

        return avg_change / avg_depth if avg_depth > 0 else 0.0

    def summary(self) -> dict[str, Any]:
        """Summary of all tracked instruments."""
        return {
            "instruments": len(self._books),
            "metrics": {
                inst: m.to_dict() for inst, m in self._metrics_cache.items()
            },
        }
