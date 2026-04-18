"""BookImbalanceActor — NautilusTrader actor pattern for order book imbalance detection.

Monitors L2 order book depth to detect buy/sell pressure imbalances.
Used as a leading signal for stat-arb entry timing:
- If ETH order book shows strong buy imbalance before BTC, delay ETH-short leg by 200ms
- Imbalance >0.3 at 3+ depth levels = strong directional pressure
- Divergent imbalances between pair legs = spread movement imminent

Reference: nautechsystems/nautilus_trader BookImbalanceActor
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class BookImbalanceSignal:
    """Quoted-volume imbalance snapshot (Nautilus BookImbalanceActor pattern)."""
    instrument_id: str
    bid_volume: float
    ask_volume: float
    imbalance: float  # in [-1, 1], positive = bid-heavy
    depth_levels: int = 5
    ts: float = 0.0

    @classmethod
    def from_depth(
        cls, instrument_id: str, bid_vol: float, ask_vol: float,
        depth_levels: int = 5, ts: float | None = None,
    ) -> BookImbalanceSignal:
        denom = bid_vol + ask_vol
        imb = (bid_vol - ask_vol) / denom if denom > 0 else 0.0
        return cls(instrument_id, bid_vol, ask_vol, imb, depth_levels, ts or time.time())

    @classmethod
    def from_order_book(
        cls, instrument_id: str, bids: list[list[float]], asks: list[list[float]],
        levels: int = 5,
    ) -> BookImbalanceSignal:
        """Create from raw order book data [[price, size], ...]."""
        bid_vol = sum(b[1] for b in bids[:levels]) if bids else 0.0
        ask_vol = sum(a[1] for a in asks[:levels]) if asks else 0.0
        return cls.from_depth(instrument_id, bid_vol, ask_vol, levels)


@dataclass
class ImbalanceAlert:
    """Alert when significant imbalance is detected."""
    instrument_id: str
    direction: str        # "buy_pressure" or "sell_pressure"
    imbalance: float
    z_score: float        # How unusual this imbalance is
    confidence: float
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument": self.instrument_id,
            "direction": self.direction,
            "imbalance": round(self.imbalance, 4),
            "z_score": round(self.z_score, 2),
            "confidence": round(self.confidence, 4),
        }


class BookImbalanceActor:
    """
    Real-time order book imbalance monitor.

    Tracks order book imbalance across configured instruments and detects
    anomalous buy/sell pressure as a leading indicator for spread trades.

    Features:
    - Multi-level imbalance (1, 3, 5, 10 depth levels)
    - Rolling z-score of imbalance (detects unusual pressure)
    - Cross-pair divergence detection (ETH vs BTC imbalance divergence)
    - Weighted imbalance (closer-to-mid levels weighted more)
    - Configurable alert thresholds
    """

    def __init__(
        self,
        instruments: list[str],
        lookback: int = 200,
        alert_z_threshold: float = 2.0,
        depth_levels: list[int] | None = None,
    ) -> None:
        self.instruments = instruments
        self.lookback = lookback
        self.alert_z_threshold = alert_z_threshold
        self.depth_levels = depth_levels or [1, 3, 5, 10]

        # Rolling history per instrument
        self._history: dict[str, deque[BookImbalanceSignal]] = {
            inst: deque(maxlen=lookback) for inst in instruments
        }
        self._callbacks: list[Callable[[ImbalanceAlert], None]] = []
        self._latest: dict[str, BookImbalanceSignal] = {}

    def on_alert(self, callback: Callable[[ImbalanceAlert], None]) -> None:
        """Register callback for imbalance alerts."""
        self._callbacks.append(callback)

    def update(self, signal: BookImbalanceSignal) -> ImbalanceAlert | None:
        """Process a new book imbalance signal."""
        inst = signal.instrument_id
        if inst not in self._history:
            self._history[inst] = deque(maxlen=self.lookback)

        self._history[inst].append(signal)
        self._latest[inst] = signal

        # Check for anomalous imbalance
        alert = self._check_alert(inst, signal)
        if alert:
            for cb in self._callbacks:
                try:
                    cb(alert)
                except Exception as e:
                    logger.warning("imbalance_callback_error", error=str(e))
        return alert

    def update_from_book(
        self,
        instrument_id: str,
        bids: list[list[float]],
        asks: list[list[float]],
    ) -> ImbalanceAlert | None:
        """Update from raw order book data."""
        signal = BookImbalanceSignal.from_order_book(instrument_id, bids, asks)
        return self.update(signal)

    def _check_alert(
        self, instrument_id: str, signal: BookImbalanceSignal
    ) -> ImbalanceAlert | None:
        """Check if current imbalance is anomalous."""
        history = self._history[instrument_id]
        if len(history) < 30:
            return None

        imbalances = np.array([s.imbalance for s in history])
        mean = float(np.mean(imbalances))
        std = float(np.std(imbalances))
        if std < 1e-8:
            return None

        z = (signal.imbalance - mean) / std

        if abs(z) >= self.alert_z_threshold:
            direction = "buy_pressure" if z > 0 else "sell_pressure"
            confidence = min(1.0, abs(z) / 5.0)
            alert = ImbalanceAlert(
                instrument_id=instrument_id,
                direction=direction,
                imbalance=signal.imbalance,
                z_score=z,
                confidence=confidence,
            )
            logger.info(
                "book_imbalance_alert",
                instrument=instrument_id,
                direction=direction,
                z_score=round(z, 2),
            )
            return alert
        return None

    def get_pair_divergence(
        self, instrument_a: str, instrument_b: str
    ) -> dict[str, Any] | None:
        """
        Detect imbalance divergence between pair legs.
        E.g., ETH showing strong buy pressure while BTC is neutral →
        ETH leg may move first, creating spread opportunity.
        """
        sig_a = self._latest.get(instrument_a)
        sig_b = self._latest.get(instrument_b)
        if not sig_a or not sig_b:
            return None

        divergence = sig_a.imbalance - sig_b.imbalance
        if abs(divergence) < 0.15:
            return None

        leader = instrument_a if abs(sig_a.imbalance) > abs(sig_b.imbalance) else instrument_b
        leader_direction = "buying" if (
            self._latest[leader].imbalance > 0
        ) else "selling"

        return {
            "leader": leader,
            "leader_direction": leader_direction,
            "imbalance_a": round(sig_a.imbalance, 4),
            "imbalance_b": round(sig_b.imbalance, 4),
            "divergence": round(divergence, 4),
            "signal": f"{leader} leading with {leader_direction} pressure",
            "delay_recommendation_ms": 200 if abs(divergence) > 0.3 else 100,
        }

    def weighted_imbalance(
        self,
        instrument_id: str,
        bids: list[list[float]],
        asks: list[list[float]],
    ) -> float:
        """
        Compute depth-weighted imbalance.
        Closer levels to mid price get higher weight — they represent
        more aggressive/committed orders.
        """
        max_levels = min(len(bids), len(asks), 10)
        if max_levels == 0:
            return 0.0

        weights = np.array([1.0 / (i + 1) for i in range(max_levels)])
        bid_vols = np.array([bids[i][1] for i in range(max_levels)])
        ask_vols = np.array([asks[i][1] for i in range(max_levels)])

        weighted_bid = float(np.sum(bid_vols * weights))
        weighted_ask = float(np.sum(ask_vols * weights))
        total = weighted_bid + weighted_ask

        return (weighted_bid - weighted_ask) / total if total > 0 else 0.0

    def get_stats(self, instrument_id: str) -> dict[str, Any]:
        """Get imbalance statistics for an instrument."""
        history = self._history.get(instrument_id, deque())
        if not history:
            return {"instrument": instrument_id, "observations": 0}

        imbalances = np.array([s.imbalance for s in history])
        return {
            "instrument": instrument_id,
            "observations": len(history),
            "current_imbalance": round(float(imbalances[-1]), 4),
            "mean_imbalance": round(float(np.mean(imbalances)), 4),
            "std_imbalance": round(float(np.std(imbalances)), 4),
            "max_buy_pressure": round(float(np.max(imbalances)), 4),
            "max_sell_pressure": round(float(np.min(imbalances)), 4),
            "buy_pressure_pct": round(float(np.mean(imbalances > 0)) * 100, 1),
        }
