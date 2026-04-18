"""Signal combiner — alpha blending, signal scoring, and composite signal generation.

Combines multiple signal sources (ML models, technical indicators,
microstructure features, agent consensus) into a unified composite
signal with regime-dependent weighting.

Features:
- Multi-source signal aggregation with dynamic weights
- Signal quality scoring and filtering
- Regime-adaptive weight adjustment
- Signal decay and freshness tracking
- Correlation-aware signal combination (avoid double-counting)
- Signal attribution and contribution analysis
- Historical signal performance tracking
- Conflict detection between signal sources
"""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


# ── Data Structures ─────────────────────────────────────────────────────────


@dataclass(slots=True)
class RawSignal:
    """A single raw signal from any source."""
    source_id: str           # "ml_gbm", "z_score", "agent_consensus", etc.
    source_type: str         # "model", "indicator", "agent", "microstructure"
    instrument_id: str
    value: float             # Normalized signal value (-1 to 1)
    confidence: float        # 0-1
    timestamp: float
    features_used: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def age_seconds(self) -> float:
        return time.time() - self.timestamp

    @property
    def direction(self) -> str:
        if self.value > 0.1:
            return "long"
        elif self.value < -0.1:
            return "short"
        return "neutral"

    @property
    def strength(self) -> float:
        return abs(self.value) * self.confidence

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source_id,
            "type": self.source_type,
            "instrument": self.instrument_id,
            "value": round(self.value, 6),
            "confidence": round(self.confidence, 4),
            "direction": self.direction,
            "strength": round(self.strength, 4),
            "age_s": round(self.age_seconds, 1),
        }


@dataclass
class CompositeSignal:
    """Combined signal from multiple sources."""
    instrument_id: str
    pair_id: str = ""
    timestamp: float = 0.0

    # Combined signal
    value: float = 0.0              # -1 to 1
    confidence: float = 0.0         # 0-1
    direction: str = "neutral"

    # Contributing signals
    signal_count: int = 0
    contributing_signals: list[dict[str, Any]] = field(default_factory=list)

    # Agreement metrics
    agreement_ratio: float = 0.0    # Fraction of signals agreeing
    signal_dispersion: float = 0.0  # Std of signal values
    information_ratio: float = 0.0  # Signal / noise estimate

    # Regime context
    regime: str = "unknown"
    regime_confidence: float = 0.0

    # Signal quality
    quality_score: float = 0.0      # Overall quality 0-100
    freshness: float = 1.0          # Decay factor 0-1
    correlation_adjustment: float = 1.0  # Discount for correlated signals

    # Recommendation
    recommended_action: str = "hold"
    recommended_size_factor: float = 0.0  # 0-1 multiplier for position sizing

    def __post_init__(self) -> None:
        if self.timestamp == 0.0:
            self.timestamp = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument": self.instrument_id,
            "pair": self.pair_id,
            "value": round(self.value, 6),
            "confidence": round(self.confidence, 4),
            "direction": self.direction,
            "signal_count": self.signal_count,
            "agreement_ratio": round(self.agreement_ratio, 4),
            "dispersion": round(self.signal_dispersion, 4),
            "quality_score": round(self.quality_score, 1),
            "freshness": round(self.freshness, 4),
            "regime": self.regime,
            "recommended_action": self.recommended_action,
            "recommended_size": round(self.recommended_size_factor, 4),
        }


@dataclass
class SignalSourceConfig:
    """Configuration for a signal source."""
    source_id: str
    source_type: str
    base_weight: float = 1.0
    max_age_seconds: float = 300.0   # Signal expires after this
    decay_half_life: float = 120.0   # Exponential decay half-life
    regime_weights: dict[str, float] = field(default_factory=dict)
    # Correlations with other sources (for de-duplication)
    known_correlations: dict[str, float] = field(default_factory=dict)


@dataclass
class SignalPerformance:
    """Tracks historical performance of a signal source."""
    source_id: str
    predictions: int = 0
    correct_direction: int = 0
    total_pnl_contribution: float = 0.0
    avg_signal_strength: float = 0.0
    brier_score: float = 0.5
    information_coefficient: float = 0.0
    hit_rate_by_regime: dict[str, float] = field(default_factory=dict)

    @property
    def accuracy(self) -> float:
        if self.predictions == 0:
            return 0.5
        return self.correct_direction / self.predictions

    def update(self, signal_value: float, actual_return: float, regime: str = "") -> None:
        """Update performance with new observation."""
        self.predictions += 1
        correct = (signal_value > 0 and actual_return > 0) or (signal_value < 0 and actual_return < 0)
        if correct:
            self.correct_direction += 1

        # Rolling Brier score
        alpha = 2 / (min(self.predictions, 200) + 1)
        outcome = 1.0 if correct else 0.0
        self.brier_score = alpha * (abs(signal_value) - outcome) ** 2 + (1 - alpha) * self.brier_score

        # Information coefficient (rolling correlation estimate)
        ic_sample = signal_value * actual_return
        self.information_coefficient = alpha * ic_sample + (1 - alpha) * self.information_coefficient

        # Regime-specific hit rate
        if regime:
            prev = self.hit_rate_by_regime.get(regime, 0.5)
            self.hit_rate_by_regime[regime] = alpha * outcome + (1 - alpha) * prev

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source_id,
            "accuracy": round(self.accuracy, 4),
            "predictions": self.predictions,
            "brier_score": round(self.brier_score, 4),
            "ic": round(self.information_coefficient, 6),
            "regime_performance": {
                k: round(v, 4) for k, v in self.hit_rate_by_regime.items()
            },
        }


# ── Signal Decay ────────────────────────────────────────────────────────────


class SignalDecayModel:
    """Models signal freshness decay over time."""

    @staticmethod
    def exponential_decay(age_seconds: float, half_life: float) -> float:
        """Exponential decay: signal loses half its value every half_life seconds."""
        if half_life <= 0:
            return 1.0
        return math.exp(-0.693 * age_seconds / half_life)

    @staticmethod
    def linear_decay(age_seconds: float, max_age: float) -> float:
        """Linear decay: signal goes to 0 at max_age."""
        if max_age <= 0:
            return 1.0
        return max(0, 1 - age_seconds / max_age)

    @staticmethod
    def step_decay(age_seconds: float, max_age: float) -> float:
        """Step decay: signal is full strength until max_age, then 0."""
        return 1.0 if age_seconds < max_age else 0.0


# ── Correlation Adjuster ───────────────────────────────────────────────────


class CorrelationAdjuster:
    """Adjusts signal weights to account for correlation between sources.

    When two sources are correlated (e.g., two momentum indicators),
    their combined weight should be less than the sum of their individual
    weights to avoid double-counting the same information.
    """

    def __init__(self, default_correlation: float = 0.0) -> None:
        self.default_correlation = default_correlation
        self._correlation_matrix: dict[tuple[str, str], float] = {}

    def set_correlation(self, source_a: str, source_b: str, corr: float) -> None:
        """Set known correlation between two sources."""
        self._correlation_matrix[(source_a, source_b)] = corr
        self._correlation_matrix[(source_b, source_a)] = corr

    def get_correlation(self, source_a: str, source_b: str) -> float:
        return self._correlation_matrix.get(
            (source_a, source_b), self.default_correlation
        )

    def adjust_weights(
        self,
        source_weights: dict[str, float],
    ) -> dict[str, float]:
        """Adjust weights to account for inter-source correlations.

        Uses a simplified correlation-discount approach:
        For each source, reduce its weight based on its average
        correlation with other sources.
        """
        sources = list(source_weights.keys())
        adjusted = {}

        for source in sources:
            base_weight = source_weights[source]

            # Average correlation with other sources
            correlations = []
            for other in sources:
                if other != source:
                    corr = self.get_correlation(source, other)
                    correlations.append(abs(corr))

            avg_corr = float(np.mean(correlations)) if correlations else 0

            # Discount factor: highly correlated sources get lower weight
            discount = 1.0 - avg_corr * 0.5
            adjusted[source] = base_weight * discount

        # Re-normalize
        total = sum(adjusted.values())
        if total > 0:
            adjusted = {k: v / total for k, v in adjusted.items()}

        return adjusted

    def estimate_from_signals(
        self,
        signal_history: dict[str, list[float]],
        min_samples: int = 30,
    ) -> None:
        """Estimate correlations from historical signal values."""
        sources = list(signal_history.keys())

        for i, src_a in enumerate(sources):
            for j, src_b in enumerate(sources):
                if i >= j:
                    continue

                vals_a = signal_history[src_a]
                vals_b = signal_history[src_b]

                n = min(len(vals_a), len(vals_b))
                if n < min_samples:
                    continue

                a = np.array(vals_a[-n:])
                b = np.array(vals_b[-n:])

                std_a = float(np.std(a))
                std_b = float(np.std(b))

                if std_a > 0 and std_b > 0:
                    corr = float(np.corrcoef(a, b)[0, 1])
                    if not np.isnan(corr):
                        self.set_correlation(src_a, src_b, corr)


# ── Signal Combiner ────────────────────────────────────────────────────────


class SignalCombiner:
    """
    Combines multiple signal sources into a unified composite signal.

    Handles signal freshness decay, source correlation adjustment,
    regime-dependent weighting, and quality scoring.

    Parameters:
        source_configs: Configuration for each signal source
        min_signals: Minimum signals required to produce a composite
        signal_threshold: Minimum |value| to consider a signal directional
        enable_correlation_adjustment: Whether to discount correlated signals
        decay_model: Type of signal decay ("exponential", "linear", "step")
    """

    def __init__(
        self,
        source_configs: list[SignalSourceConfig] | None = None,
        min_signals: int = 2,
        signal_threshold: float = 0.1,
        enable_correlation_adjustment: bool = True,
        decay_model: str = "exponential",
    ) -> None:
        self.min_signals = min_signals
        self.signal_threshold = signal_threshold
        self.enable_correlation = enable_correlation_adjustment
        self.decay_model = decay_model

        self._configs: dict[str, SignalSourceConfig] = {}
        if source_configs:
            for cfg in source_configs:
                self._configs[cfg.source_id] = cfg

        self._correlation_adjuster = CorrelationAdjuster()
        self._decay = SignalDecayModel()
        self._performance: dict[str, SignalPerformance] = {}
        self._signal_history: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=500))
        self._composite_history: deque[CompositeSignal] = deque(maxlen=1000)
        self._combine_counter: int = 0

    def register_source(self, config: SignalSourceConfig) -> None:
        """Register a new signal source."""
        self._configs[config.source_id] = config
        if config.known_correlations:
            for other_id, corr in config.known_correlations.items():
                self._correlation_adjuster.set_correlation(
                    config.source_id, other_id, corr,
                )

    def combine(
        self,
        signals: list[RawSignal],
        regime: str = "unknown",
        regime_confidence: float = 0.5,
        pair_id: str = "",
    ) -> CompositeSignal:
        """Combine raw signals into a composite signal.

        This is the main entry point. Takes a list of raw signals
        from various sources and produces a single composite signal.
        """
        self._combine_counter += 1
        instrument_id = signals[0].instrument_id if signals else ""

        # Filter expired signals
        active_signals = self._filter_active(signals)

        if len(active_signals) < self.min_signals:
            return CompositeSignal(
                instrument_id=instrument_id,
                pair_id=pair_id,
                regime=regime,
                quality_score=0,
            )

        # Compute weights
        weights = self._compute_weights(active_signals, regime)

        # Apply decay
        decayed_signals = self._apply_decay(active_signals)

        # Compute weighted combination
        weighted_value = 0.0
        weighted_confidence = 0.0
        total_weight = 0.0

        contributing = []
        for signal, decayed_value in zip(active_signals, decayed_signals):
            w = weights.get(signal.source_id, 0)
            if w <= 0:
                continue

            weighted_value += decayed_value * w
            weighted_confidence += signal.confidence * w
            total_weight += w

            contributing.append({
                "source": signal.source_id,
                "raw_value": round(signal.value, 6),
                "decayed_value": round(decayed_value, 6),
                "weight": round(w, 4),
                "contribution": round(decayed_value * w, 6),
            })

        if total_weight > 0:
            weighted_value /= total_weight
            weighted_confidence /= total_weight

        # Clamp to [-1, 1]
        weighted_value = max(-1, min(1, weighted_value))

        # Agreement analysis
        agreement = self._compute_agreement(active_signals)

        # Quality scoring
        quality = self._compute_quality(
            active_signals, agreement, weighted_confidence, regime,
        )

        # Determine direction and action
        if abs(weighted_value) < self.signal_threshold:
            direction = "neutral"
            action = "hold"
        elif weighted_value > 0:
            direction = "long"
            action = "enter_long"
        else:
            direction = "short"
            action = "enter_short"

        # Confidence adjustment based on agreement
        adj_confidence = weighted_confidence * (0.5 + 0.5 * agreement["ratio"])

        # Size factor based on signal strength, agreement, and quality
        size_factor = (
            abs(weighted_value) *
            adj_confidence *
            (quality / 100) *
            agreement["ratio"]
        )
        size_factor = min(1.0, max(0.0, size_factor))

        # Record to history
        for signal in active_signals:
            self._signal_history[signal.source_id].append(signal.value)

        composite = CompositeSignal(
            instrument_id=instrument_id,
            pair_id=pair_id,
            value=round(weighted_value, 6),
            confidence=round(adj_confidence, 4),
            direction=direction,
            signal_count=len(active_signals),
            contributing_signals=contributing,
            agreement_ratio=agreement["ratio"],
            signal_dispersion=agreement["dispersion"],
            information_ratio=agreement.get("info_ratio", 0),
            regime=regime,
            regime_confidence=regime_confidence,
            quality_score=quality,
            freshness=min(d / max(s.value, 1e-10) if s.value != 0 else 1.0
                         for s, d in zip(active_signals, decayed_signals)),
            correlation_adjustment=1.0,
            recommended_action=action if quality > 40 else "hold",
            recommended_size_factor=size_factor if quality > 40 else 0.0,
        )

        self._composite_history.append(composite)

        return composite

    def record_outcome(
        self,
        signals: list[RawSignal],
        actual_return: float,
        regime: str = "",
    ) -> None:
        """Record actual outcome to update signal source performance."""
        for signal in signals:
            if signal.source_id not in self._performance:
                self._performance[signal.source_id] = SignalPerformance(
                    source_id=signal.source_id,
                )
            self._performance[signal.source_id].update(
                signal.value, actual_return, regime,
            )

        # Periodically re-estimate correlations
        if self._combine_counter % 50 == 0:
            history = {
                k: list(v) for k, v in self._signal_history.items()
            }
            self._correlation_adjuster.estimate_from_signals(history)

    def _filter_active(self, signals: list[RawSignal]) -> list[RawSignal]:
        """Filter out expired signals."""
        active = []
        for signal in signals:
            cfg = self._configs.get(signal.source_id)
            max_age = cfg.max_age_seconds if cfg else 300.0
            if signal.age_seconds < max_age:
                active.append(signal)
        return active

    def _compute_weights(
        self,
        signals: list[RawSignal],
        regime: str,
    ) -> dict[str, float]:
        """Compute source weights considering regime and performance."""
        raw_weights: dict[str, float] = {}

        for signal in signals:
            cfg = self._configs.get(signal.source_id)
            base = cfg.base_weight if cfg else 1.0

            # Regime adjustment
            regime_mult = 1.0
            if cfg and regime in cfg.regime_weights:
                regime_mult = cfg.regime_weights[regime]

            # Performance adjustment
            perf = self._performance.get(signal.source_id)
            perf_mult = 1.0
            if perf and perf.predictions > 20:
                # Weight by accuracy relative to baseline
                perf_mult = perf.accuracy / 0.5
                perf_mult = max(0.3, min(2.0, perf_mult))

                # Regime-specific performance
                if regime in perf.hit_rate_by_regime:
                    regime_acc = perf.hit_rate_by_regime[regime]
                    perf_mult *= regime_acc / max(perf.accuracy, 0.3)

            raw_weights[signal.source_id] = base * regime_mult * perf_mult

        # Correlation adjustment
        if self.enable_correlation and len(raw_weights) > 1:
            raw_weights = self._correlation_adjuster.adjust_weights(raw_weights)

        # Normalize
        total = sum(raw_weights.values())
        if total > 0:
            raw_weights = {k: v / total for k, v in raw_weights.items()}

        return raw_weights

    def _apply_decay(self, signals: list[RawSignal]) -> list[float]:
        """Apply freshness decay to signal values."""
        decayed = []
        for signal in signals:
            cfg = self._configs.get(signal.source_id)
            half_life = cfg.decay_half_life if cfg else 120.0

            if self.decay_model == "linear":
                max_age = cfg.max_age_seconds if cfg else 300.0
                factor = self._decay.linear_decay(signal.age_seconds, max_age)
            elif self.decay_model == "step":
                max_age = cfg.max_age_seconds if cfg else 300.0
                factor = self._decay.step_decay(signal.age_seconds, max_age)
            else:
                factor = self._decay.exponential_decay(signal.age_seconds, half_life)

            decayed.append(signal.value * factor)

        return decayed

    def _compute_agreement(self, signals: list[RawSignal]) -> dict[str, float]:
        """Compute agreement metrics among signals."""
        if len(signals) < 2:
            return {"ratio": 1.0, "dispersion": 0.0, "info_ratio": 0.0}

        values = [s.value for s in signals]

        # Direction agreement
        long_count = sum(1 for v in values if v > self.signal_threshold)
        short_count = sum(1 for v in values if v < -self.signal_threshold)
        neutral_count = len(values) - long_count - short_count

        majority = max(long_count, short_count, neutral_count)
        ratio = majority / len(values)

        # Dispersion
        dispersion = float(np.std(values))

        # Information ratio (signal / noise)
        mean_abs = float(np.mean([abs(v) for v in values]))
        info_ratio = mean_abs / max(dispersion, 0.01)

        return {
            "ratio": round(ratio, 4),
            "dispersion": round(dispersion, 4),
            "info_ratio": round(info_ratio, 4),
            "long_count": long_count,
            "short_count": short_count,
            "neutral_count": neutral_count,
        }

    def _compute_quality(
        self,
        signals: list[RawSignal],
        agreement: dict[str, float],
        confidence: float,
        regime: str,
    ) -> float:
        """Compute overall signal quality score (0-100)."""
        score = 30.0  # Base

        # Signal count bonus
        n = len(signals)
        if n >= 3:
            score += 10
        if n >= 5:
            score += 5

        # Agreement bonus
        ratio = agreement.get("ratio", 0)
        score += ratio * 20

        # Confidence bonus
        score += confidence * 15

        # Low dispersion bonus
        disp = agreement.get("dispersion", 1)
        if disp < 0.3:
            score += 10
        elif disp > 0.7:
            score -= 10

        # Information ratio bonus
        ir = agreement.get("info_ratio", 0)
        if ir > 2:
            score += 10
        elif ir < 0.5:
            score -= 5

        return max(0, min(100, score))

    # ── Analysis ────────────────────────────────────────────────────────

    def source_performance(self) -> dict[str, dict[str, Any]]:
        """Get performance stats for all tracked sources."""
        return {
            sid: perf.to_dict()
            for sid, perf in self._performance.items()
        }

    def correlation_matrix(self) -> dict[str, dict[str, float]]:
        """Get inter-source correlation matrix."""
        sources = list(self._configs.keys())
        matrix: dict[str, dict[str, float]] = {}

        for src_a in sources:
            matrix[src_a] = {}
            for src_b in sources:
                if src_a == src_b:
                    matrix[src_a][src_b] = 1.0
                else:
                    matrix[src_a][src_b] = round(
                        self._correlation_adjuster.get_correlation(src_a, src_b), 4
                    )

        return matrix

    def recent_composites(self, n: int = 10) -> list[dict[str, Any]]:
        """Get recent composite signals."""
        return [c.to_dict() for c in list(self._composite_history)[-n:]]

    def summary(self) -> dict[str, Any]:
        return {
            "registered_sources": len(self._configs),
            "tracked_sources": len(self._performance),
            "total_combines": self._combine_counter,
            "composite_history": len(self._composite_history),
            "source_performance": self.source_performance(),
        }
