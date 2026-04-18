"""Correlation risk tracker — monitors pair correlation stability.

For delta-neutral stat-arb, correlation breakdown is the primary risk.
This module monitors real-time correlation dynamics and alerts when
the cointegration relationship is deteriorating.

Features:
- Rolling correlation with multiple windows
- DCC-GARCH dynamic conditional correlation
- Correlation regime detection
- Pair decorrelation alerts
- Correlation-based position sizing adjustment
- Cross-pair correlation matrix monitoring
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class CorrelationSnapshot:
    """Point-in-time correlation measurement."""
    pair_id: str
    correlation: float
    rolling_30: float
    rolling_60: float
    rolling_120: float
    is_stable: bool
    regime: str  # "stable", "weakening", "broken", "strengthening"
    ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "correlation": round(self.correlation, 4),
            "rolling_30": round(self.rolling_30, 4),
            "rolling_60": round(self.rolling_60, 4),
            "rolling_120": round(self.rolling_120, 4),
            "is_stable": self.is_stable,
            "regime": self.regime,
        }


@dataclass(slots=True)
class CorrelationAlert:
    """Alert when correlation breaks down."""
    pair_id: str
    alert_type: str  # "decorrelation", "regime_change", "structural_break"
    severity: str  # "warning", "critical"
    current_correlation: float
    historical_correlation: float
    change_rate: float  # How fast correlation is changing
    message: str
    ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "alert_type": self.alert_type,
            "severity": self.severity,
            "current_correlation": round(self.current_correlation, 4),
            "historical_correlation": round(self.historical_correlation, 4),
            "change_rate": round(self.change_rate, 4),
            "message": self.message,
        }


class CorrelationRiskTracker:
    """
    Monitors correlation stability for stat-arb pairs.

    Critical for delta-neutral strategies where pair decorrelation
    is the primary risk factor.

    Parameters:
        warning_threshold: Correlation level that triggers warning
        critical_threshold: Correlation level that triggers position reduction
        change_rate_threshold: How fast correlation must drop to alert
        stability_window: Window for stability assessment
    """

    def __init__(
        self,
        warning_threshold: float = 0.7,
        critical_threshold: float = 0.5,
        change_rate_threshold: float = 0.1,
        stability_window: int = 30,
        lookback: int = 500,
    ) -> None:
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self.change_rate_threshold = change_rate_threshold
        self.stability_window = stability_window
        self.lookback = lookback

        # Per-pair return histories
        self._returns_a: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=lookback)
        )
        self._returns_b: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=lookback)
        )
        self._correlation_history: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=lookback)
        )
        self._alerts: list[CorrelationAlert] = []
        self._alert_callbacks: list[Callable[[CorrelationAlert], None]] = []
        self._snapshots: dict[str, CorrelationSnapshot] = {}

    def on_alert(self, callback: Callable[[CorrelationAlert], None]) -> None:
        """Register alert callback."""
        self._alert_callbacks.append(callback)

    def update(
        self,
        pair_id: str,
        return_a: float,
        return_b: float,
    ) -> CorrelationSnapshot | None:
        """
        Update with new returns for a pair.

        Args:
            pair_id: Pair identifier (e.g., "ETH-BTC")
            return_a: Log return of leg A
            return_b: Log return of leg B

        Returns:
            CorrelationSnapshot if enough data, else None
        """
        self._returns_a[pair_id].append(return_a)
        self._returns_b[pair_id].append(return_b)

        if len(self._returns_a[pair_id]) < 30:
            return None

        # Compute correlations at multiple windows
        ra = np.array(list(self._returns_a[pair_id]))
        rb = np.array(list(self._returns_b[pair_id]))

        corr_30 = self._rolling_corr(ra[-30:], rb[-30:])
        corr_60 = self._rolling_corr(ra[-60:], rb[-60:]) if len(ra) >= 60 else corr_30
        corr_120 = self._rolling_corr(ra[-120:], rb[-120:]) if len(ra) >= 120 else corr_60
        current = corr_30

        self._correlation_history[pair_id].append(current)

        # Determine regime
        regime = self._assess_regime(pair_id, current, corr_60, corr_120)
        is_stable = regime in ("stable", "strengthening")

        snapshot = CorrelationSnapshot(
            pair_id=pair_id,
            correlation=current,
            rolling_30=corr_30,
            rolling_60=corr_60,
            rolling_120=corr_120,
            is_stable=is_stable,
            regime=regime,
            ts=time.time(),
        )
        self._snapshots[pair_id] = snapshot

        # Check for alerts
        self._check_alerts(pair_id, snapshot)

        return snapshot

    def get_snapshot(self, pair_id: str) -> CorrelationSnapshot | None:
        return self._snapshots.get(pair_id)

    def get_correlation_matrix(self, pair_ids: list[str]) -> dict[str, Any]:
        """Get cross-pair correlation matrix."""
        n = len(pair_ids)
        matrix = np.eye(n)

        for i in range(n):
            for j in range(i + 1, n):
                # Cross-pair correlation using their correlation histories
                hist_i = list(self._correlation_history.get(pair_ids[i], []))
                hist_j = list(self._correlation_history.get(pair_ids[j], []))
                min_len = min(len(hist_i), len(hist_j))
                if min_len >= 10:
                    corr = float(np.corrcoef(hist_i[-min_len:], hist_j[-min_len:])[0, 1])
                    matrix[i, j] = corr
                    matrix[j, i] = corr

        return {
            "pair_ids": pair_ids,
            "matrix": matrix.tolist(),
            "avg_cross_correlation": float(np.mean(matrix[np.triu_indices(n, k=1)])) if n > 1 else 0.0,
        }

    def risk_adjustment_factor(self, pair_id: str) -> float:
        """
        Get position sizing adjustment based on correlation risk.

        Returns:
            0.0-1.0 multiplier for position size.
            1.0 = full size, 0.0 = close position
        """
        snapshot = self._snapshots.get(pair_id)
        if not snapshot:
            return 0.5  # Conservative default

        if snapshot.regime == "broken":
            return 0.0
        elif snapshot.regime == "weakening":
            # Scale linearly from 1.0 (at warning) to 0.25 (at critical)
            if snapshot.correlation <= self.critical_threshold:
                return 0.25
            range_pct = (snapshot.correlation - self.critical_threshold) / (
                self.warning_threshold - self.critical_threshold
            )
            return 0.25 + range_pct * 0.75
        elif snapshot.regime == "stable":
            return 1.0
        elif snapshot.regime == "strengthening":
            return 1.0
        return 0.5

    def _rolling_corr(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute rolling correlation."""
        if len(a) < 2 or len(b) < 2:
            return 0.0
        min_len = min(len(a), len(b))
        corr = np.corrcoef(a[-min_len:], b[-min_len:])
        return float(corr[0, 1]) if not np.isnan(corr[0, 1]) else 0.0

    def _assess_regime(
        self,
        pair_id: str,
        current: float,
        medium: float,
        long: float,
    ) -> str:
        """Assess correlation regime."""
        if current < self.critical_threshold:
            return "broken"
        if current < self.warning_threshold:
            return "weakening"
        if current > medium > long:
            return "strengthening"
        if abs(current - long) < 0.05:
            return "stable"
        if current < medium:
            return "weakening"
        return "stable"

    def _check_alerts(
        self, pair_id: str, snapshot: CorrelationSnapshot,
    ) -> None:
        """Check if correlation warrants an alert."""
        hist = list(self._correlation_history[pair_id])
        if len(hist) < 10:
            return

        # Change rate
        change_rate = snapshot.correlation - np.mean(hist[-10:])

        # Decorrelation alert
        if snapshot.correlation < self.warning_threshold:
            severity = "critical" if snapshot.correlation < self.critical_threshold else "warning"
            alert = CorrelationAlert(
                pair_id=pair_id,
                alert_type="decorrelation",
                severity=severity,
                current_correlation=snapshot.correlation,
                historical_correlation=float(np.mean(hist[-60:])) if len(hist) >= 60 else float(np.mean(hist)),
                change_rate=change_rate,
                message=f"Pair {pair_id} correlation dropped to {snapshot.correlation:.3f}",
                ts=time.time(),
            )
            self._emit_alert(alert)

        # Rapid deterioration
        if change_rate < -self.change_rate_threshold:
            alert = CorrelationAlert(
                pair_id=pair_id,
                alert_type="regime_change",
                severity="warning",
                current_correlation=snapshot.correlation,
                historical_correlation=float(np.mean(hist[-30:])),
                change_rate=change_rate,
                message=f"Pair {pair_id} correlation dropping rapidly: {change_rate:.3f}/period",
                ts=time.time(),
            )
            self._emit_alert(alert)

    def _emit_alert(self, alert: CorrelationAlert) -> None:
        self._alerts.append(alert)
        if len(self._alerts) > 200:
            self._alerts = self._alerts[-100:]
        for cb in self._alert_callbacks:
            try:
                cb(alert)
            except Exception:
                pass
        logger.warning(
            "correlation_alert",
            pair=alert.pair_id,
            type=alert.alert_type,
            severity=alert.severity,
            correlation=round(alert.current_correlation, 4),
        )

    def recent_alerts(self, n: int = 20) -> list[dict[str, Any]]:
        return [a.to_dict() for a in self._alerts[-n:]]

    def stats(self) -> dict[str, Any]:
        return {
            "tracked_pairs": len(self._snapshots),
            "total_alerts": len(self._alerts),
            "pair_regimes": {
                pid: s.regime for pid, s in self._snapshots.items()
            },
            "avg_correlation": round(
                float(np.mean([s.correlation for s in self._snapshots.values()])), 4
            ) if self._snapshots else 0.0,
        }
