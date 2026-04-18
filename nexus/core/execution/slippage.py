"""Slippage estimation and analysis.

Provides pre-trade slippage estimates and post-trade slippage analysis.
Uses order book depth, historical fill data, and market microstructure
models to predict execution costs.

Features:
- Depth-based slippage estimation
- Historical slippage tracking per instrument
- Adverse selection detection
- Fill quality scoring
- Slippage decomposition (spread, impact, timing)
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class SlippageEstimate:
    """Pre-trade slippage estimate."""
    instrument_id: str
    side: str
    quantity: float
    notional_usd: float
    estimated_slippage_bps: float
    spread_component_bps: float
    depth_component_bps: float
    volatility_component_bps: float
    confidence: float  # 0-1
    model: str = "depth_based"

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "side": self.side,
            "quantity": round(self.quantity, 6),
            "notional_usd": round(self.notional_usd, 2),
            "estimated_slippage_bps": round(self.estimated_slippage_bps, 2),
            "spread_component_bps": round(self.spread_component_bps, 2),
            "depth_component_bps": round(self.depth_component_bps, 2),
            "volatility_component_bps": round(self.volatility_component_bps, 2),
            "confidence": round(self.confidence, 3),
            "model": self.model,
        }


@dataclass(slots=True)
class FillQuality:
    """Post-trade fill quality analysis."""
    order_id: str
    instrument_id: str
    side: str
    expected_price: float
    actual_price: float
    slippage_bps: float
    adverse_selection_bps: float  # Price moved against us after fill
    fill_time_ms: float
    was_maker: bool
    quality_score: float  # 0-100

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "instrument_id": self.instrument_id,
            "side": self.side,
            "expected_price": round(self.expected_price, 4),
            "actual_price": round(self.actual_price, 4),
            "slippage_bps": round(self.slippage_bps, 2),
            "adverse_selection_bps": round(self.adverse_selection_bps, 2),
            "fill_time_ms": round(self.fill_time_ms, 1),
            "was_maker": self.was_maker,
            "quality_score": round(self.quality_score, 1),
        }


class SlippageEstimator:
    """
    Estimates and tracks slippage for trade execution.

    Uses a multi-factor model:
    1. Spread component: half bid-ask spread
    2. Depth component: market impact based on order size vs depth
    3. Volatility component: expected price movement during execution

    Calibrates estimates using historical fill data.
    """

    def __init__(
        self,
        history_window: int = 500,
        adverse_selection_window_s: float = 60.0,
        volatility_lookback: int = 100,
    ) -> None:
        self.history_window = history_window
        self.adverse_selection_window_s = adverse_selection_window_s
        self.volatility_lookback = volatility_lookback

        # Per-instrument state
        self._spread_history: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=history_window)
        )
        self._slippage_history: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=history_window)
        )
        self._price_history: dict[str, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=1000)
        )
        self._depth_cache: dict[str, dict[str, float]] = {}
        self._fill_history: list[FillQuality] = []

    def update_spread(self, instrument_id: str, bid: float, ask: float) -> None:
        """Record current bid-ask spread."""
        if bid > 0 and ask > 0:
            spread_bps = ((ask - bid) / ((bid + ask) / 2)) * 10_000
            self._spread_history[instrument_id].append(spread_bps)

    def update_depth(
        self,
        instrument_id: str,
        bid_depth_usd: float,
        ask_depth_usd: float,
    ) -> None:
        """Update order book depth cache."""
        self._depth_cache[instrument_id] = {
            "bid_depth": bid_depth_usd,
            "ask_depth": ask_depth_usd,
            "total_depth": bid_depth_usd + ask_depth_usd,
            "ts": time.time(),
        }

    def update_price(self, instrument_id: str, price: float) -> None:
        """Record price tick for volatility estimation."""
        self._price_history[instrument_id].append((time.time(), price))

    def estimate(
        self,
        instrument_id: str,
        side: str,
        quantity: float,
        price: float,
    ) -> SlippageEstimate:
        """
        Estimate expected slippage for an order.

        Args:
            instrument_id: Instrument
            side: "buy" or "sell"
            quantity: Order quantity
            price: Current mid price

        Returns:
            SlippageEstimate with decomposed cost components
        """
        notional = quantity * price

        # 1. Spread component
        spread_bps = self._estimate_spread(instrument_id)

        # 2. Depth component
        depth_bps = self._estimate_depth_impact(instrument_id, side, notional)

        # 3. Volatility component
        vol_bps = self._estimate_volatility_impact(instrument_id)

        # Total estimate
        total = spread_bps / 2 + depth_bps + vol_bps

        # Historical calibration
        historical_avg = self._historical_avg_slippage(instrument_id)
        if historical_avg > 0:
            # Blend model estimate with historical
            total = 0.6 * total + 0.4 * historical_avg
            confidence = 0.7
        else:
            confidence = 0.4

        return SlippageEstimate(
            instrument_id=instrument_id,
            side=side,
            quantity=quantity,
            notional_usd=notional,
            estimated_slippage_bps=total,
            spread_component_bps=spread_bps / 2,
            depth_component_bps=depth_bps,
            volatility_component_bps=vol_bps,
            confidence=confidence,
        )

    def analyze_fill(
        self,
        order_id: str,
        instrument_id: str,
        side: str,
        expected_price: float,
        actual_price: float,
        fill_time_ms: float,
        was_maker: bool,
        post_fill_price: float | None = None,
    ) -> FillQuality:
        """
        Analyze the quality of a fill.

        Args:
            order_id: Order identifier
            instrument_id: Instrument
            side: "buy" or "sell"
            expected_price: Price at order submission
            actual_price: Actual fill price
            fill_time_ms: Time to fill in ms
            was_maker: Whether fill was passive (maker)
            post_fill_price: Price some time after fill (for adverse selection)
        """
        # Slippage
        if side == "buy":
            slippage_bps = ((actual_price - expected_price) / expected_price) * 10_000
        else:
            slippage_bps = ((expected_price - actual_price) / expected_price) * 10_000

        # Adverse selection
        adverse_bps = 0.0
        if post_fill_price and post_fill_price > 0:
            if side == "buy":
                adverse_bps = ((actual_price - post_fill_price) / actual_price) * 10_000
            else:
                adverse_bps = ((post_fill_price - actual_price) / actual_price) * 10_000

        # Quality score (0-100)
        quality = 100.0
        quality -= abs(slippage_bps) * 5  # Penalize slippage
        quality -= max(0, adverse_bps) * 3  # Penalize adverse selection
        quality -= min(fill_time_ms / 100, 20)  # Penalize slow fills
        if was_maker:
            quality += 10  # Bonus for maker fills
        quality = max(0, min(100, quality))

        fill_quality = FillQuality(
            order_id=order_id,
            instrument_id=instrument_id,
            side=side,
            expected_price=expected_price,
            actual_price=actual_price,
            slippage_bps=slippage_bps,
            adverse_selection_bps=adverse_bps,
            fill_time_ms=fill_time_ms,
            was_maker=was_maker,
            quality_score=quality,
        )

        # Record
        self._slippage_history[instrument_id].append(abs(slippage_bps))
        self._fill_history.append(fill_quality)
        if len(self._fill_history) > 1000:
            self._fill_history = self._fill_history[-500:]

        return fill_quality

    def _estimate_spread(self, instrument_id: str) -> float:
        """Estimate current bid-ask spread in bps."""
        history = self._spread_history.get(instrument_id)
        if history and len(history) > 0:
            return float(np.median(list(history)[-20:]))
        return 2.0  # Default 0.02% spread

    def _estimate_depth_impact(
        self, instrument_id: str, side: str, notional_usd: float,
    ) -> float:
        """Estimate price impact from order book depth."""
        depth_data = self._depth_cache.get(instrument_id)
        if not depth_data or time.time() - depth_data["ts"] > 60:
            # No depth data — use size-based heuristic
            if notional_usd < 1000:
                return 0.5
            elif notional_usd < 10000:
                return 2.0
            else:
                return np.sqrt(notional_usd / 50000) * 3.0

        # Use depth data
        relevant_depth = depth_data["ask_depth"] if side == "buy" else depth_data["bid_depth"]
        if relevant_depth <= 0:
            return 5.0

        # Linear impact model with square-root decay
        ratio = notional_usd / relevant_depth
        return np.sqrt(ratio) * 10.0  # Scale factor

    def _estimate_volatility_impact(self, instrument_id: str) -> float:
        """Estimate slippage from volatility during execution."""
        prices = self._price_history.get(instrument_id)
        if not prices or len(prices) < 10:
            return 0.5

        recent = [p for _, p in list(prices)[-self.volatility_lookback:]]
        returns = np.diff(np.log(recent))
        if len(returns) < 5:
            return 0.5

        # Annualize to bps
        vol = float(np.std(returns)) * 10_000
        return vol * 0.1  # Fraction of vol as execution uncertainty

    def _historical_avg_slippage(self, instrument_id: str) -> float:
        """Get historical average slippage for an instrument."""
        history = self._slippage_history.get(instrument_id)
        if history and len(history) >= 5:
            return float(np.mean(list(history)[-50:]))
        return 0.0

    def stats(self) -> dict[str, Any]:
        """Overall slippage statistics."""
        if not self._fill_history:
            return {"total_fills": 0}

        slippages = [f.slippage_bps for f in self._fill_history]
        qualities = [f.quality_score for f in self._fill_history]
        maker_count = sum(1 for f in self._fill_history if f.was_maker)

        return {
            "total_fills": len(self._fill_history),
            "avg_slippage_bps": round(float(np.mean(slippages)), 2),
            "median_slippage_bps": round(float(np.median(slippages)), 2),
            "p95_slippage_bps": round(float(np.percentile(slippages, 95)), 2),
            "avg_quality_score": round(float(np.mean(qualities)), 1),
            "maker_rate": round(maker_count / len(self._fill_history), 4),
            "instruments_tracked": len(self._slippage_history),
        }
