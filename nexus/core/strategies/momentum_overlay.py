"""Momentum overlay — trend-following filter for stat-arb timing.

Adds a momentum signal layer on top of mean-reversion strategies
to improve entry timing and reduce adverse selection.

The momentum overlay serves as a "regime confirmation" filter:
- In trending regimes, it delays mean-reversion entries
- In mean-reverting regimes, it confirms entry timing
- Detects momentum exhaustion points for optimal entry

Features:
- Multi-timeframe momentum calculation
- Momentum exhaustion detection
- Trend strength measurement (ADX)
- Rate of change (ROC) analysis
- Volume-weighted momentum
- Signal combination with mean-reversion z-scores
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
class MomentumSignal:
    """Combined momentum analysis result."""
    instrument_id: str
    momentum_score: float        # -1 (strong bearish) to +1 (strong bullish)
    trend_strength: float        # 0-100 (ADX-like)
    roc_fast: float              # Rate of change (fast window)
    roc_slow: float              # Rate of change (slow window)
    momentum_exhaustion: bool    # True = momentum is fading
    volume_confirmation: bool    # True = volume supports momentum
    regime_filter: str           # "allow_mr", "delay_mr", "block_mr"
    confidence: float = 0.0
    ts: float = 0.0

    def __post_init__(self) -> None:
        if self.ts == 0.0:
            self.ts = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "momentum_score": round(self.momentum_score, 4),
            "trend_strength": round(self.trend_strength, 2),
            "roc_fast": round(self.roc_fast, 6),
            "roc_slow": round(self.roc_slow, 6),
            "momentum_exhaustion": self.momentum_exhaustion,
            "volume_confirmation": self.volume_confirmation,
            "regime_filter": self.regime_filter,
            "confidence": round(self.confidence, 4),
        }


class MomentumOverlay:
    """
    Momentum overlay for mean-reversion timing.

    Calculates multi-timeframe momentum signals and provides
    entry timing filters for stat-arb strategies.

    Parameters:
        fast_period: Fast momentum window (default 10)
        slow_period: Slow momentum window (default 30)
        adx_period: ADX calculation period (default 14)
        exhaustion_threshold: Momentum deceleration threshold
        trend_threshold: ADX level above which to delay MR entries
    """

    def __init__(
        self,
        fast_period: int = 10,
        slow_period: int = 30,
        adx_period: int = 14,
        exhaustion_threshold: float = 0.3,
        trend_threshold: float = 25.0,
    ) -> None:
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.adx_period = adx_period
        self.exhaustion_threshold = exhaustion_threshold
        self.trend_threshold = trend_threshold

        self._prices: dict[str, deque[float]] = {}
        self._volumes: dict[str, deque[float]] = {}
        self._signals: dict[str, MomentumSignal] = {}
        self._signal_history: list[MomentumSignal] = []

    def update(
        self,
        instrument_id: str,
        price: float,
        volume: float = 0.0,
    ) -> MomentumSignal | None:
        """Update with new price and compute momentum."""
        if instrument_id not in self._prices:
            self._prices[instrument_id] = deque(maxlen=max(200, self.slow_period * 3))
            self._volumes[instrument_id] = deque(maxlen=max(200, self.slow_period * 3))

        self._prices[instrument_id].append(price)
        self._volumes[instrument_id].append(volume)

        prices = np.array(list(self._prices[instrument_id]))
        if len(prices) < self.slow_period + 5:
            return None

        # Rate of change
        roc_fast = self._rate_of_change(prices, self.fast_period)
        roc_slow = self._rate_of_change(prices, self.slow_period)

        # Trend strength (simplified ADX)
        trend_strength = self._compute_trend_strength(prices)

        # Momentum score (-1 to +1)
        momentum_score = self._compute_momentum_score(prices, roc_fast, roc_slow)

        # Exhaustion detection
        exhaustion = self._detect_exhaustion(prices, roc_fast)

        # Volume confirmation
        volumes = np.array(list(self._volumes[instrument_id]))
        vol_confirm = self._check_volume_confirmation(volumes, roc_fast)

        # Regime filter
        if trend_strength > self.trend_threshold:
            if exhaustion:
                regime_filter = "allow_mr"  # Trend exhausting → MR entry OK
            else:
                regime_filter = "delay_mr"   # Strong trend → wait
        elif trend_strength > self.trend_threshold * 0.5:
            regime_filter = "allow_mr"       # Moderate trend → OK
        else:
            regime_filter = "allow_mr"       # Weak trend → MR entry OK

        # If momentum extremely strong, block MR entries entirely
        if abs(momentum_score) > 0.8 and not exhaustion:
            regime_filter = "block_mr"

        # Confidence
        data_quality = min(1.0, len(prices) / (self.slow_period * 3))
        confidence = data_quality * (0.5 + 0.5 * (trend_strength / 100))

        signal = MomentumSignal(
            instrument_id=instrument_id,
            momentum_score=momentum_score,
            trend_strength=trend_strength,
            roc_fast=roc_fast,
            roc_slow=roc_slow,
            momentum_exhaustion=exhaustion,
            volume_confirmation=vol_confirm,
            regime_filter=regime_filter,
            confidence=confidence,
        )

        self._signals[instrument_id] = signal
        self._signal_history.append(signal)
        if len(self._signal_history) > 1000:
            self._signal_history = self._signal_history[-500:]

        return signal

    def should_enter_mr(
        self,
        instrument_id: str,
        z_score: float,
        entry_threshold: float = 2.0,
    ) -> tuple[bool, str]:
        """
        Should we enter a mean-reversion trade given momentum?

        Returns (allowed, reason).
        """
        signal = self._signals.get(instrument_id)
        if not signal:
            return True, "No momentum data — defaulting to allow"

        if signal.regime_filter == "block_mr":
            return False, f"Strong momentum ({signal.momentum_score:.2f}) blocking MR entry"

        if signal.regime_filter == "delay_mr":
            # Allow if z-score is extreme enough
            if abs(z_score) > entry_threshold * 1.5:
                return True, "Z-score extreme enough to override momentum delay"
            return False, f"Trending regime (ADX={signal.trend_strength:.0f}) — delaying MR"

        # allow_mr
        if signal.momentum_exhaustion:
            return True, "Momentum exhaustion — optimal MR entry"

        return True, "Momentum allows MR entry"

    def combine_with_zscore(
        self,
        instrument_id: str,
        z_score: float,
        base_confidence: float,
    ) -> dict[str, Any]:
        """Combine momentum signal with mean-reversion z-score."""
        signal = self._signals.get(instrument_id)
        if not signal:
            return {"adjusted_confidence": base_confidence, "momentum_boost": 0.0}

        # Momentum boost/penalty
        boost = 0.0
        if signal.momentum_exhaustion:
            boost = 0.15  # Exhaustion → boost MR confidence
        elif signal.regime_filter == "delay_mr":
            boost = -0.20  # Trending → reduce MR confidence
        elif signal.regime_filter == "block_mr":
            boost = -0.40

        if signal.volume_confirmation:
            boost += 0.05

        adjusted = max(0.0, min(1.0, base_confidence + boost))

        return {
            "adjusted_confidence": round(adjusted, 4),
            "momentum_boost": round(boost, 4),
            "momentum_score": round(signal.momentum_score, 4),
            "trend_strength": round(signal.trend_strength, 2),
            "regime_filter": signal.regime_filter,
        }

    # ── Private calculations ──────────────────────────────────────

    def _rate_of_change(self, prices: np.ndarray, period: int) -> float:
        """Compute rate of change."""
        if len(prices) < period + 1:
            return 0.0
        return float((prices[-1] - prices[-period - 1]) / prices[-period - 1]) \
            if prices[-period - 1] != 0 else 0.0

    def _compute_momentum_score(
        self,
        prices: np.ndarray,
        roc_fast: float,
        roc_slow: float,
    ) -> float:
        """Compute momentum score from -1 to +1."""
        # Combine fast and slow ROC
        combined = roc_fast * 0.6 + roc_slow * 0.4

        # Normalize to -1..+1 using tanh
        score = float(np.tanh(combined * 50))  # Scale factor
        return score

    def _compute_trend_strength(self, prices: np.ndarray) -> float:
        """Compute trend strength (simplified ADX)."""
        period = self.adx_period
        if len(prices) < period * 2:
            return 0.0

        # Use absolute directional movement
        high = prices  # Approximate highs with prices
        low = prices

        # True range approximation
        returns = np.abs(np.diff(prices[-period * 2:]))
        avg_tr = float(np.mean(returns))
        if avg_tr <= 0:
            return 0.0

        # Directional movement
        up_moves = np.maximum(np.diff(prices[-period * 2:]), 0)
        down_moves = np.maximum(-np.diff(prices[-period * 2:]), 0)

        avg_up = float(np.mean(up_moves[-period:]))
        avg_down = float(np.mean(down_moves[-period:]))

        di_plus = (avg_up / avg_tr) * 100
        di_minus = (avg_down / avg_tr) * 100

        di_sum = di_plus + di_minus
        if di_sum <= 0:
            return 0.0

        dx = abs(di_plus - di_minus) / di_sum * 100
        return min(100, dx)

    def _detect_exhaustion(self, prices: np.ndarray, roc_fast: float) -> bool:
        """Detect momentum exhaustion."""
        if len(prices) < self.fast_period * 2:
            return False

        # Compare current ROC with previous ROC
        roc_prev = self._rate_of_change(prices[:-self.fast_period // 2], self.fast_period)

        if abs(roc_prev) < 1e-10:
            return False

        # Deceleration ratio
        if roc_prev > 0 and roc_fast < roc_prev * (1 - self.exhaustion_threshold):
            return True  # Bullish exhaustion
        if roc_prev < 0 and roc_fast > roc_prev * (1 - self.exhaustion_threshold):
            return True  # Bearish exhaustion

        return False

    def _check_volume_confirmation(
        self, volumes: np.ndarray, roc: float,
    ) -> bool:
        """Check if volume confirms the momentum direction."""
        if len(volumes) < 20 or np.sum(volumes) <= 0:
            return True  # Default to confirmed if no volume data

        recent_vol = float(np.mean(volumes[-5:]))
        avg_vol = float(np.mean(volumes[-20:]))

        # Volume expanding with momentum = confirmation
        if abs(roc) > 0.001 and recent_vol > avg_vol * 1.2:
            return True
        return False

    def get_signal(self, instrument_id: str) -> MomentumSignal | None:
        return self._signals.get(instrument_id)

    def all_signals(self) -> list[dict[str, Any]]:
        return [s.to_dict() for s in self._signals.values()]

    def stats(self) -> dict[str, Any]:
        return {
            "tracked_instruments": len(self._signals),
            "total_signals": len(self._signal_history),
            "regime_distribution": {
                "allow_mr": sum(1 for s in self._signals.values() if s.regime_filter == "allow_mr"),
                "delay_mr": sum(1 for s in self._signals.values() if s.regime_filter == "delay_mr"),
                "block_mr": sum(1 for s in self._signals.values() if s.regime_filter == "block_mr"),
            },
        }
