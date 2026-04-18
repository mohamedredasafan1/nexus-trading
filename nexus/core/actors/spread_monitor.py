"""Spread monitor actor — real-time z-score computation and signal generation.

Continuously tracks the spread between cointegrated pair legs:
- Updates hedge ratio via Kalman filter on every tick
- Computes rolling z-score with configurable lookback
- Generates entry/exit signals when z-score crosses thresholds
- Publishes signals to Redis pub-sub for downstream consumers
- Tracks spread statistics (half-life, variance ratio, Hurst)
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass
class SpreadSignal:
    """Signal generated when z-score crosses a threshold."""
    pair_id: str
    signal_type: str         # "entry_long", "entry_short", "exit", "warning"
    z_score: float
    spread_value: float
    hedge_ratio: float
    confidence: float
    ts: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "signal_type": self.signal_type,
            "z_score": round(self.z_score, 4),
            "spread_value": round(self.spread_value, 8),
            "hedge_ratio": round(self.hedge_ratio, 6),
            "confidence": round(self.confidence, 4),
            "ts": self.ts,
            **self.metadata,
        }


class SpreadMonitor:
    """
    Real-time spread monitoring and z-score computation.

    On every price tick:
    1. Update Kalman filter to get dynamic hedge ratio
    2. Compute spread = price_A - hedge_ratio * price_B
    3. Update rolling mean/std of spread
    4. Compute z-score = (spread - mean) / std
    5. Check thresholds and emit signals
    6. Update metrics (half-life estimate, Hurst exponent)

    Runs as a NautilusTrader Actor, receiving QuoteTick events.
    """

    def __init__(
        self,
        pair_id: str,
        lookback: int = 60,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        warning_z: float = 3.5,
        tick_window: int = 2000,
    ) -> None:
        self.pair_id = pair_id
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.warning_z = warning_z

        # Rolling windows
        self._spreads = deque(maxlen=tick_window)
        self._timestamps = deque(maxlen=tick_window)
        self._hedge_ratios = deque(maxlen=tick_window)
        self._z_scores = deque(maxlen=tick_window)

        # Kalman filter state
        self._kf_state = 0.0     # hedge ratio estimate
        self._kf_cov = 1.0       # state covariance
        self._kf_q = 1e-5        # process noise
        self._kf_r = 1e-3        # measurement noise

        # Signal callbacks
        self._callbacks: list[Callable[[SpreadSignal], None]] = []

        # State
        self._last_signal_type: str = ""
        self._last_signal_ts: float = 0.0
        self._min_signal_interval: float = 60.0  # seconds between signals
        self._tick_count: int = 0

        logger.info(
            "spread_monitor_init",
            pair=pair_id,
            lookback=lookback,
            entry_z=entry_z,
            exit_z=exit_z,
        )

    def on_signal(self, callback: Callable[[SpreadSignal], None]) -> None:
        """Register a callback for spread signals."""
        self._callbacks.append(callback)

    def update(self, price_a: float, price_b: float, ts: float | None = None) -> dict[str, Any]:
        """
        Process a new price tick for both legs.
        Returns current spread state.
        """
        ts = ts or time.time()
        self._tick_count += 1

        # 1. Update Kalman filter for hedge ratio
        hr = self._kalman_update(price_a, price_b)
        self._hedge_ratios.append(hr)

        # 2. Compute spread
        spread = price_a - hr * price_b
        self._spreads.append(spread)
        self._timestamps.append(ts)

        # 3. Compute z-score
        z = self._compute_z_score()
        self._z_scores.append(z)

        # 4. Check thresholds and emit signals
        signal = self._check_thresholds(z, spread, hr, ts)
        if signal:
            self._emit_signal(signal)

        return {
            "pair_id": self.pair_id,
            "spread": round(spread, 8),
            "z_score": round(z, 4),
            "hedge_ratio": round(hr, 6),
            "tick_count": self._tick_count,
            "signal": signal.to_dict() if signal else None,
        }

    def _kalman_update(self, price_a: float, price_b: float) -> float:
        """Kalman filter update for dynamic hedge ratio."""
        if price_b == 0:
            return self._kf_state

        # Prediction step
        state_pred = self._kf_state
        cov_pred = self._kf_cov + self._kf_q

        # Measurement: price_a = hr * price_b + noise
        measurement = price_a / price_b
        innovation = measurement - state_pred
        innovation_cov = cov_pred + self._kf_r

        # Kalman gain
        K = cov_pred / innovation_cov

        # Update step
        self._kf_state = state_pred + K * innovation
        self._kf_cov = (1 - K) * cov_pred

        return self._kf_state

    def _compute_z_score(self) -> float:
        """Compute rolling z-score of the spread."""
        if len(self._spreads) < max(self.lookback // 2, 10):
            return 0.0

        window = list(self._spreads)[-self.lookback:]
        mean = float(np.mean(window))
        std = float(np.std(window))
        if std < 1e-12:
            return 0.0

        current = self._spreads[-1]
        return (current - mean) / std

    def _check_thresholds(
        self, z: float, spread: float, hr: float, ts: float
    ) -> SpreadSignal | None:
        """Check if z-score has crossed any threshold."""
        # Cooldown check
        if ts - self._last_signal_ts < self._min_signal_interval:
            return None

        signal: SpreadSignal | None = None

        # Warning: extreme z-score (possible structural break)
        if abs(z) >= self.warning_z:
            signal = SpreadSignal(
                pair_id=self.pair_id,
                signal_type="warning",
                z_score=z,
                spread_value=spread,
                hedge_ratio=hr,
                confidence=0.3,
                ts=ts,
                metadata={"reason": f"|z|={abs(z):.2f} >= {self.warning_z} — possible structural break"},
            )

        # Entry long spread (z < -entry_z): spread is too narrow, buy spread
        elif z < -self.entry_z and self._last_signal_type != "entry_long":
            signal = SpreadSignal(
                pair_id=self.pair_id,
                signal_type="entry_long",
                z_score=z,
                spread_value=spread,
                hedge_ratio=hr,
                confidence=min(1.0, abs(z) / 4.0),
                ts=ts,
            )

        # Entry short spread (z > entry_z): spread is too wide, sell spread
        elif z > self.entry_z and self._last_signal_type != "entry_short":
            signal = SpreadSignal(
                pair_id=self.pair_id,
                signal_type="entry_short",
                z_score=z,
                spread_value=spread,
                hedge_ratio=hr,
                confidence=min(1.0, abs(z) / 4.0),
                ts=ts,
            )

        # Exit: spread has reverted
        elif abs(z) < self.exit_z and self._last_signal_type in ("entry_long", "entry_short"):
            signal = SpreadSignal(
                pair_id=self.pair_id,
                signal_type="exit",
                z_score=z,
                spread_value=spread,
                hedge_ratio=hr,
                confidence=0.9,
                ts=ts,
            )

        if signal:
            self._last_signal_type = signal.signal_type
            self._last_signal_ts = ts

        return signal

    def _emit_signal(self, signal: SpreadSignal) -> None:
        """Emit signal to all registered callbacks."""
        logger.info(
            "spread_signal",
            pair=signal.pair_id,
            signal_type=signal.signal_type,
            z_score=signal.z_score,
            confidence=signal.confidence,
        )
        for cb in self._callbacks:
            try:
                cb(signal)
            except Exception as e:
                logger.error("signal_callback_error", error=str(e))

    # ── Statistics ───────────────────────────────────────────────────────────

    def estimate_half_life(self) -> float:
        """Estimate mean-reversion half-life from spread history."""
        if len(self._spreads) < 50:
            return float("inf")

        spreads = np.array(list(self._spreads))
        lag = spreads[:-1]
        ret = np.diff(spreads)

        if len(lag) == 0 or np.std(lag) == 0:
            return float("inf")

        # OLS: ret = beta * lag + eps
        beta = float(np.cov(ret, lag)[0, 1] / (np.var(lag) + 1e-12))
        if beta >= 0:
            return float("inf")

        half_life = -np.log(2) / beta
        return max(0.1, float(half_life))

    def estimate_hurst(self, max_lag: int = 20) -> float:
        """Estimate Hurst exponent (H < 0.5 = mean-reverting)."""
        spreads = np.array(list(self._spreads))
        if len(spreads) < max_lag * 3:
            return 0.5

        lags = range(2, max_lag + 1)
        tau = []
        for lag in lags:
            diffs = spreads[lag:] - spreads[:-lag]
            tau.append(np.sqrt(np.abs(np.mean(diffs**2))))

        tau_arr = np.array(tau)
        lags_arr = np.array(list(lags), dtype=float)

        # Filter zeros
        mask = tau_arr > 0
        if mask.sum() < 3:
            return 0.5

        log_tau = np.log(tau_arr[mask])
        log_lags = np.log(lags_arr[mask])

        poly = np.polyfit(log_lags, log_tau, 1)
        return float(poly[0])

    def get_stats(self) -> dict[str, Any]:
        """Get current spread statistics."""
        spreads = np.array(list(self._spreads)) if self._spreads else np.array([0.0])
        z_scores = np.array(list(self._z_scores)) if self._z_scores else np.array([0.0])

        return {
            "pair_id": self.pair_id,
            "tick_count": self._tick_count,
            "spread_current": round(float(spreads[-1]), 8),
            "spread_mean": round(float(np.mean(spreads)), 8),
            "spread_std": round(float(np.std(spreads)), 8),
            "z_score_current": round(float(z_scores[-1]), 4),
            "z_score_max": round(float(np.max(np.abs(z_scores))), 4),
            "hedge_ratio": round(self._kf_state, 6),
            "half_life": round(self.estimate_half_life(), 2),
            "hurst_exponent": round(self.estimate_hurst(), 4),
            "lookback": self.lookback,
            "entry_z": self.entry_z,
            "exit_z": self.exit_z,
        }
