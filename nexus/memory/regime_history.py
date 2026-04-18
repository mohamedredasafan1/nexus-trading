"""Regime history — pattern tracking, transition matrices, and regime-aware memory.

Tracks:
- Regime duration distributions (how long each regime lasts)
- Transition probabilities (e.g., mean_reverting → chaotic 12% of the time)
- Per-regime trade success rates
- Regime pattern signatures for similarity matching
- Early warning indicators from transition acceleration

Reference: microsoft/qlib regime detection, HMM transition tracking
"""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)

REGIMES = ("mean_reverting", "trending", "chaotic", "transitioning", "unknown")


@dataclass(slots=True)
class RegimeObservation:
    """Single point-in-time regime observation."""
    regime: str
    confidence: float
    ts: float = 0.0
    z_score: float = 0.0
    hurst: float = 0.5
    half_life: float = 60.0
    vol_ratio: float = 1.0
    correlation: float = 0.5
    features: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ts == 0.0:
            self.ts = time.time()


@dataclass(slots=True)
class RegimeSpan:
    """A contiguous period under a single regime."""
    regime: str
    ts_start: float
    ts_end: float = 0.0
    observations: int = 0
    avg_confidence: float = 0.0
    trades_entered: int = 0
    trades_won: int = 0
    trades_lost: int = 0
    total_pnl: float = 0.0
    avg_z_score: float = 0.0
    avg_hurst: float = 0.5
    peak_vol_ratio: float = 0.0
    trigger_features: dict[str, float] = field(default_factory=dict)

    @property
    def duration_seconds(self) -> float:
        end = self.ts_end or time.time()
        return end - self.ts_start

    @property
    def duration_hours(self) -> float:
        return self.duration_seconds / 3600.0

    @property
    def win_rate(self) -> float:
        total = self.trades_won + self.trades_lost
        return self.trades_won / total if total > 0 else 0.0

    @property
    def is_active(self) -> bool:
        return self.ts_end == 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "duration_hours": round(self.duration_hours, 2),
            "observations": self.observations,
            "avg_confidence": round(self.avg_confidence, 3),
            "trades": self.trades_entered,
            "win_rate": round(self.win_rate, 3),
            "total_pnl": round(self.total_pnl, 2),
            "is_active": self.is_active,
        }


class TransitionMatrix:
    """Regime transition probability matrix with rolling window."""

    def __init__(self, window_size: int = 200) -> None:
        self._transitions: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._total_from: dict[str, int] = defaultdict(int)
        self._history: deque[tuple[str, str]] = deque(maxlen=window_size)

    def record(self, from_regime: str, to_regime: str) -> None:
        self._transitions[from_regime][to_regime] += 1
        self._total_from[from_regime] += 1
        self._history.append((from_regime, to_regime))

    def probability(self, from_regime: str, to_regime: str) -> float:
        total = self._total_from.get(from_regime, 0)
        if total == 0:
            return 0.0
        return self._transitions[from_regime][to_regime] / total

    def most_likely_next(self, current_regime: str) -> tuple[str, float]:
        """Return the most likely next regime and its probability."""
        transitions = self._transitions.get(current_regime, {})
        if not transitions:
            return current_regime, 1.0
        best = max(transitions, key=transitions.get)  # type: ignore[arg-type]
        prob = self.probability(current_regime, best)
        return best, prob

    def entropy(self, from_regime: str) -> float:
        """Shannon entropy of transitions from a regime. High = unpredictable."""
        total = self._total_from.get(from_regime, 0)
        if total == 0:
            return 0.0
        probs = [
            count / total
            for count in self._transitions[from_regime].values()
            if count > 0
        ]
        return -sum(p * math.log2(p) for p in probs)

    def recent_acceleration(self, window: int = 20) -> float:
        """Rate of regime changes in the recent window vs overall.
        Returns >1.0 if transitions are accelerating (instability signal).
        """
        recent = list(self._history)[-window:]
        if len(recent) < 5:
            return 1.0
        recent_changes = sum(1 for f, t in recent if f != t)
        overall_changes = sum(1 for f, t in self._history if f != t)
        overall_rate = overall_changes / max(len(self._history), 1)
        recent_rate = recent_changes / len(recent)
        return recent_rate / max(overall_rate, 0.001)

    def to_dict(self) -> dict[str, Any]:
        matrix: dict[str, dict[str, float]] = {}
        for from_r in self._transitions:
            matrix[from_r] = {}
            for to_r in self._transitions[from_r]:
                matrix[from_r][to_r] = round(self.probability(from_r, to_r), 4)
        return {
            "matrix": matrix,
            "total_transitions": sum(self._total_from.values()),
            "recent_acceleration": round(self.recent_acceleration(), 3),
        }


class RegimeHistory:
    """
    Full regime history tracker with pattern recognition.

    Capabilities:
    - Duration tracking per regime
    - Transition probability matrix
    - Per-regime trade performance
    - Early warning: transition acceleration detection
    - Similarity search: find past regime contexts matching current conditions
    - Memory persistence via Mem0/Supermemory
    """

    def __init__(self, max_spans: int = 500) -> None:
        self._observations: deque[RegimeObservation] = deque(maxlen=2000)
        self._spans: deque[RegimeSpan] = deque(maxlen=max_spans)
        self._current_span: RegimeSpan | None = None
        self._transition_matrix = TransitionMatrix()
        self._regime_durations: dict[str, list[float]] = defaultdict(list)
        self._confidence_accumulator: list[float] = []

    def record_observation(self, obs: RegimeObservation) -> dict[str, Any]:
        """Record a new regime observation. Returns transition info if regime changed."""
        self._observations.append(obs)
        result: dict[str, Any] = {"regime": obs.regime, "transition": False}

        if self._current_span is None:
            # First observation
            self._current_span = RegimeSpan(
                regime=obs.regime,
                ts_start=obs.ts,
                observations=1,
                avg_confidence=obs.confidence,
                avg_z_score=obs.z_score,
                avg_hurst=obs.hurst,
                peak_vol_ratio=obs.vol_ratio,
            )
            self._confidence_accumulator = [obs.confidence]
            return result

        if obs.regime == self._current_span.regime:
            # Same regime — update span
            self._current_span.observations += 1
            self._confidence_accumulator.append(obs.confidence)
            self._current_span.avg_confidence = (
                sum(self._confidence_accumulator) / len(self._confidence_accumulator)
            )
            self._current_span.avg_z_score = (
                (self._current_span.avg_z_score * (self._current_span.observations - 1) + obs.z_score)
                / self._current_span.observations
            )
            self._current_span.avg_hurst = (
                (self._current_span.avg_hurst * (self._current_span.observations - 1) + obs.hurst)
                / self._current_span.observations
            )
            self._current_span.peak_vol_ratio = max(
                self._current_span.peak_vol_ratio, obs.vol_ratio
            )
        else:
            # Regime transition
            prev_regime = self._current_span.regime
            self._current_span.ts_end = obs.ts
            self._regime_durations[prev_regime].append(self._current_span.duration_hours)
            self._spans.append(self._current_span)
            self._transition_matrix.record(prev_regime, obs.regime)

            # Capture the features at transition as trigger features
            trigger = {
                "z_score": obs.z_score,
                "hurst": obs.hurst,
                "vol_ratio": obs.vol_ratio,
                "correlation": obs.correlation,
                **obs.features,
            }

            self._current_span = RegimeSpan(
                regime=obs.regime,
                ts_start=obs.ts,
                observations=1,
                avg_confidence=obs.confidence,
                avg_z_score=obs.z_score,
                avg_hurst=obs.hurst,
                peak_vol_ratio=obs.vol_ratio,
                trigger_features=trigger,
            )
            self._confidence_accumulator = [obs.confidence]

            result["transition"] = True
            result["from_regime"] = prev_regime
            result["transition_probability"] = self._transition_matrix.probability(
                prev_regime, obs.regime
            )
            result["acceleration"] = self._transition_matrix.recent_acceleration()

            logger.info(
                "regime_transition_recorded",
                from_r=prev_regime,
                to_r=obs.regime,
                confidence=round(obs.confidence, 3),
                prob=round(result["transition_probability"], 3),
            )

        return result

    def record_trade_outcome(
        self, regime: str, won: bool, pnl: float
    ) -> None:
        """Record a trade outcome in the current or matching span."""
        span = self._current_span
        if span and span.regime == regime:
            span.trades_entered += 1
            if won:
                span.trades_won += 1
            else:
                span.trades_lost += 1
            span.total_pnl += pnl
        else:
            # Find most recent span with this regime
            for s in reversed(self._spans):
                if s.regime == regime:
                    s.trades_entered += 1
                    if won:
                        s.trades_won += 1
                    else:
                        s.trades_lost += 1
                    s.total_pnl += pnl
                    break

    # ── Analytics ──────────────────────────────────────────────────────────────

    def regime_duration_stats(self, regime: str) -> dict[str, float]:
        """Get duration statistics for a specific regime."""
        durations = self._regime_durations.get(regime, [])
        if not durations:
            return {"mean_hours": 0, "median_hours": 0, "min_hours": 0, "max_hours": 0, "count": 0}
        sorted_d = sorted(durations)
        n = len(sorted_d)
        return {
            "mean_hours": round(sum(sorted_d) / n, 2),
            "median_hours": round(sorted_d[n // 2], 2),
            "min_hours": round(sorted_d[0], 2),
            "max_hours": round(sorted_d[-1], 2),
            "std_hours": round(
                (sum((x - sum(sorted_d) / n) ** 2 for x in sorted_d) / max(n - 1, 1)) ** 0.5, 2
            ),
            "count": n,
        }

    def regime_performance(self) -> dict[str, dict[str, Any]]:
        """Get per-regime trade performance summary."""
        perf: dict[str, dict[str, Any]] = {}
        all_spans = list(self._spans)
        if self._current_span:
            all_spans.append(self._current_span)

        for regime in REGIMES:
            regime_spans = [s for s in all_spans if s.regime == regime]
            if not regime_spans:
                continue
            total_trades = sum(s.trades_entered for s in regime_spans)
            total_wins = sum(s.trades_won for s in regime_spans)
            total_pnl = sum(s.total_pnl for s in regime_spans)
            perf[regime] = {
                "spans": len(regime_spans),
                "total_trades": total_trades,
                "win_rate": round(total_wins / total_trades, 3) if total_trades > 0 else 0.0,
                "total_pnl": round(total_pnl, 2),
                "avg_pnl_per_trade": round(total_pnl / total_trades, 2) if total_trades > 0 else 0.0,
                "avg_duration_hours": round(
                    sum(s.duration_hours for s in regime_spans) / len(regime_spans), 2
                ),
                "avg_confidence": round(
                    sum(s.avg_confidence for s in regime_spans) / len(regime_spans), 3
                ),
            }
        return perf

    def early_warning_signals(self) -> dict[str, Any]:
        """Detect early warning signals for regime instability."""
        acceleration = self._transition_matrix.recent_acceleration()
        current = self._current_span

        warnings: list[str] = []
        risk_level = "normal"

        if acceleration > 2.0:
            warnings.append(f"Transition acceleration {acceleration:.1f}x — regime instability")
            risk_level = "elevated"
        if acceleration > 3.0:
            risk_level = "high"

        if current and current.avg_confidence < 0.4:
            warnings.append(f"Low regime confidence: {current.avg_confidence:.2f}")
            risk_level = "elevated" if risk_level == "normal" else risk_level

        if current and current.peak_vol_ratio > 2.0:
            warnings.append(f"High volatility ratio: {current.peak_vol_ratio:.2f}")

        # Check if current regime duration is unusually short
        if current:
            stats = self.regime_duration_stats(current.regime)
            if stats["count"] > 3 and current.duration_hours < stats["mean_hours"] * 0.3:
                warnings.append(
                    f"Current {current.regime} span unusually short "
                    f"({current.duration_hours:.1f}h vs avg {stats['mean_hours']:.1f}h)"
                )

        # Entropy check — high entropy = unpredictable transitions
        if current:
            entropy = self._transition_matrix.entropy(current.regime)
            if entropy > 1.5:
                warnings.append(f"High transition entropy from {current.regime}: {entropy:.2f}")

        return {
            "risk_level": risk_level,
            "warnings": warnings,
            "acceleration": round(acceleration, 3),
            "current_regime": current.regime if current else "unknown",
            "current_duration_hours": round(current.duration_hours, 2) if current else 0,
            "current_confidence": round(current.avg_confidence, 3) if current else 0,
        }

    def find_similar_regime_context(
        self, hurst: float, vol_ratio: float, correlation: float, top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Find past regime spans with similar market conditions."""
        candidates: list[tuple[float, RegimeSpan]] = []

        for span in self._spans:
            trigger = span.trigger_features
            if not trigger:
                continue
            # Euclidean distance on normalized features
            dist = (
                (span.avg_hurst - hurst) ** 2
                + ((span.peak_vol_ratio - vol_ratio) / 3.0) ** 2
                + (trigger.get("correlation", 0.5) - correlation) ** 2
            ) ** 0.5
            candidates.append((dist, span))

        candidates.sort(key=lambda x: x[0])
        return [
            {
                "regime": span.regime,
                "distance": round(dist, 4),
                "duration_hours": round(span.duration_hours, 2),
                "win_rate": round(span.win_rate, 3),
                "total_pnl": round(span.total_pnl, 2),
                "avg_hurst": round(span.avg_hurst, 4),
                "peak_vol_ratio": round(span.peak_vol_ratio, 3),
            }
            for dist, span in candidates[:top_k]
        ]

    # ── Persistence ────────────────────────────────────────────────────────────

    async def persist_to_memory(self, mem0_client: Any) -> None:
        """Persist regime history summary to Mem0 for cross-session recall."""
        if not self._spans:
            return

        perf = self.regime_performance()
        matrix = self._transition_matrix.to_dict()

        summary = (
            f"Regime history: {len(self._spans)} regime spans tracked. "
            f"Performance: {perf}. "
            f"Transition matrix: {matrix}"
        )

        await mem0_client.add(
            content=summary,
            category="regime",
            metadata={
                "type": "regime_history_summary",
                "total_spans": len(self._spans),
                "transition_count": matrix["total_transitions"],
            },
        )

        logger.info("regime_history_persisted", spans=len(self._spans))

    def snapshot(self) -> dict[str, Any]:
        """Full regime history snapshot for API/dashboard."""
        return {
            "current_regime": self._current_span.regime if self._current_span else "unknown",
            "current_span": self._current_span.to_dict() if self._current_span else None,
            "total_spans": len(self._spans),
            "total_observations": len(self._observations),
            "duration_stats": {
                r: self.regime_duration_stats(r) for r in REGIMES
                if self._regime_durations.get(r)
            },
            "performance": self.regime_performance(),
            "transition_matrix": self._transition_matrix.to_dict(),
            "early_warnings": self.early_warning_signals(),
        }
