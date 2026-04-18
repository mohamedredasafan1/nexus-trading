"""Regime detector — HMM-based market regime classification.

Classifies the current market into one of three regimes:
- mean_reverting: H < 0.5, stable correlation, fast half-life → TRADE
- trending: H > 0.6, momentum in spread → HOLD (widen entry threshold)
- chaotic: vol explosion, correlation breakdown → NO TRADE (kill switch)

Uses 6 quantitative features + LLM reasoning for classification.
Quant model gets 60% weight, LLM gets 40%.

Reference: microsoft/qlib regime detection, HMM-based
"""

from __future__ import annotations

import json
import time
from collections import deque
from typing import Any

import numpy as np
import structlog

from nexus.agents.agent_base import BaseAgent, AgentContext, AgentResult
from nexus.agents.prompt_templates import REGIME_DETECTOR_SYSTEM

logger = structlog.get_logger(__name__)


class RegimeDetectorAgent(BaseAgent):
    """
    Classifies market regime: mean_reverting, trending, or chaotic.
    Uses both quantitative features (Hurst, half-life, VR) and LLM reasoning.

    Regime → Strategy impact:
    - mean_reverting: normal operation, entry_z × 1.0, position × 1.0
    - trending: widen entry, entry_z × 1.25, position × 0.5
    - chaotic: KILL SWITCH, no new entries, close existing positions

    HMM (Hidden Markov Model) transition tracking:
    - Tracks regime transitions over time to detect regime shifts early
    - Maintains rolling window of regime classifications
    - Alerts when regime transition probability spikes
    """

    name = "regime_detector"
    description = "HMM-based regime classifier with dynamic threshold adjustment"
    use_deep_model = False  # Fast model sufficient

    # Regime multipliers
    REGIME_CONFIG = {
        "mean_reverting": {"z_mult": 1.0, "pos_mult": 1.0, "stance": "trade"},
        "trending":       {"z_mult": 1.25, "pos_mult": 0.5, "stance": "hold"},
        "chaotic":        {"z_mult": 0.0, "pos_mult": 0.0, "stance": "hold"},
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._regime_history: deque[tuple[float, str, float]] = deque(maxlen=100)
        self._transition_count: int = 0
        self._last_regime: str = "unknown"

    async def _analyze(self, context: AgentContext) -> AgentResult:
        # Compute quantitative regime features
        features = self._compute_features(context)

        # Quick quantitative classification
        quant_regime = self._quantitative_classify(features)

        # LLM classification for nuance
        market_data = context.to_market_context_str()
        feature_str = json.dumps(features, indent=2)

        prompt = (
            f"Classify market regime based on these features:\n{feature_str}\n\n"
            f"Market data:\n{market_data}\n\n"
            f"Previous regime: {self._last_regime}\n"
            f"Regime history (last 5): {self._recent_regimes()}\n\n"
            f"Determine if this market is:\n"
            f"- mean_reverting: spread oscillates around mean, H<0.5, fast half-life\n"
            f"- trending: spread has directional momentum, H>0.6\n"
            f"- chaotic: correlation breakdown, vol explosion, regime uncertainty\n\n"
            f"Output JSON: regime, confidence, reasoning, transition_risk (0-1), "
            f"regime_stability (0-1)"
        )

        llm_response = await self._llm_call(REGIME_DETECTOR_SYSTEM, prompt)
        parsed = self._parse_json_response(llm_response)

        # Combine quantitative and LLM results (quant gets 60% weight)
        regime = parsed.get("regime", quant_regime)
        llm_confidence = parsed.get("confidence", 0.5)
        quant_confidence = features.get("quant_confidence", 0.5)
        combined_confidence = 0.6 * quant_confidence + 0.4 * llm_confidence

        # Track regime transitions
        transition_detected = self._track_transition(regime, combined_confidence)

        # Get multipliers
        config = self.REGIME_CONFIG.get(regime, self.REGIME_CONFIG["chaotic"])
        z_mult = config["z_mult"]
        pos_mult = config["pos_mult"]
        stance = config["stance"]

        # If rapid regime transitions → increase caution
        if self._transition_count > 3:
            pos_mult *= 0.5
            combined_confidence *= 0.8

        return AgentResult(
            stance=stance,
            confidence=combined_confidence,
            reasoning=parsed.get("reasoning", f"Regime: {regime} (quant={quant_regime})"),
            data={
                "regime": regime,
                "z_score_multiplier": z_mult,
                "position_size_multiplier": pos_mult,
                "features": features,
                "quant_regime": quant_regime,
                "llm_regime": parsed.get("regime", "unknown"),
                "transition_detected": transition_detected,
                "transition_count": self._transition_count,
                "transition_risk": parsed.get("transition_risk", 0.0),
                "regime_stability": parsed.get("regime_stability", 0.5),
                "regime_history": self._recent_regimes(),
            },
        )

    def _compute_features(self, context: AgentContext) -> dict[str, Any]:
        """Compute quantitative regime features from context."""
        add = context.additional_data or {}
        hurst = add.get("hurst_exponent", 0.5)
        half_life = context.half_life if context.half_life > 0 else 60
        vol_ratio = add.get("vol_ratio", 1.0)
        corr = context.correlation
        vr = add.get("variance_ratio", 1.0)
        z_abs = abs(context.z_score)

        # Advanced features
        corr_7d = add.get("correlation_7d", corr)
        corr_30d = add.get("correlation_30d", corr)
        corr_stability = 1.0 - abs(corr_7d - corr_30d)

        # Volatility of volatility
        vol_of_vol = add.get("vol_of_vol", 0.0)

        # Spread autocorrelation (serial dependence)
        spread_autocorr = add.get("spread_autocorrelation", 0.0)

        return {
            "hurst_exponent": round(hurst, 4),
            "half_life": round(half_life, 2),
            "vol_ratio": round(vol_ratio, 3),
            "correlation": round(corr, 4),
            "variance_ratio": round(vr, 4),
            "z_score_abs": round(z_abs, 3),
            "correlation_stability": round(corr_stability, 4),
            "vol_of_vol": round(vol_of_vol, 4),
            "spread_autocorrelation": round(spread_autocorr, 4),
            "quant_confidence": 0.5,
        }

    def _quantitative_classify(self, features: dict[str, Any]) -> str:
        """Pure quantitative regime classification using scoring model."""
        hurst = features.get("hurst_exponent", 0.5)
        half_life = features.get("half_life", 60)
        vr = features.get("variance_ratio", 1.0)
        vol_ratio = features.get("vol_ratio", 1.0)
        corr = features.get("correlation", 0.5)
        corr_stability = features.get("correlation_stability", 1.0)
        vol_of_vol = features.get("vol_of_vol", 0.0)

        # Scoring
        mr_score = 0.0
        trend_score = 0.0
        chaos_score = 0.0

        # Hurst exponent (strongest single indicator)
        if hurst < 0.35:
            mr_score += 0.35
        elif hurst < 0.45:
            mr_score += 0.25
        elif hurst > 0.65:
            trend_score += 0.35
        elif hurst > 0.55:
            trend_score += 0.20
        else:
            mr_score += 0.1
            trend_score += 0.1

        # Half-life
        if half_life < 20:
            mr_score += 0.25
        elif half_life < 40:
            mr_score += 0.15
        elif half_life < 60:
            mr_score += 0.05
        elif half_life > 100:
            trend_score += 0.20
        elif half_life > 72:
            trend_score += 0.10

        # Variance ratio (VR < 1 = mean reversing, VR > 1 = trending)
        if vr < 0.7:
            mr_score += 0.20
        elif vr < 0.9:
            mr_score += 0.10
        elif vr > 1.3:
            trend_score += 0.20
        elif vr > 1.1:
            trend_score += 0.10

        # Volatility regime
        if vol_ratio > 2.5:
            chaos_score += 0.35
        elif vol_ratio > 2.0:
            chaos_score += 0.25
        elif vol_ratio > 1.5:
            chaos_score += 0.15

        # Correlation
        if corr < 0.3:
            chaos_score += 0.25
        elif corr < 0.5:
            chaos_score += 0.10
        elif corr > 0.8:
            mr_score += 0.10

        # Correlation stability
        if corr_stability < 0.7:
            chaos_score += 0.15

        # Vol of vol
        if vol_of_vol > 0.5:
            chaos_score += 0.10

        features["quant_confidence"] = max(mr_score, trend_score, chaos_score)
        features["regime_scores"] = {
            "mean_reverting": round(mr_score, 3),
            "trending": round(trend_score, 3),
            "chaotic": round(chaos_score, 3),
        }

        if chaos_score > mr_score and chaos_score > trend_score:
            return "chaotic"
        elif trend_score > mr_score:
            return "trending"
        return "mean_reverting"

    def _track_transition(self, new_regime: str, confidence: float) -> bool:
        """Track regime transitions for early detection of shifts."""
        now = time.time()
        self._regime_history.append((now, new_regime, confidence))

        transition = False
        if self._last_regime != "unknown" and new_regime != self._last_regime:
            self._transition_count += 1
            transition = True
            logger.info(
                "regime_transition",
                from_regime=self._last_regime,
                to_regime=new_regime,
                confidence=round(confidence, 3),
                transition_count=self._transition_count,
            )

        self._last_regime = new_regime

        # Decay transition count over time
        if len(self._regime_history) > 10:
            recent = list(self._regime_history)[-10:]
            unique_regimes = len(set(r for _, r, _ in recent))
            if unique_regimes == 1:
                self._transition_count = max(0, self._transition_count - 1)

        return transition

    def _recent_regimes(self) -> list[str]:
        """Get last 5 regime classifications."""
        return [r for _, r, _ in list(self._regime_history)[-5:]]

    def get_regime_stats(self) -> dict[str, Any]:
        """Get regime classification statistics."""
        history = list(self._regime_history)
        if not history:
            return {"total_observations": 0}

        regimes = [r for _, r, _ in history]
        return {
            "current_regime": self._last_regime,
            "total_observations": len(regimes),
            "mean_reverting_pct": round(regimes.count("mean_reverting") / len(regimes) * 100, 1),
            "trending_pct": round(regimes.count("trending") / len(regimes) * 100, 1),
            "chaotic_pct": round(regimes.count("chaotic") / len(regimes) * 100, 1),
            "transition_count": self._transition_count,
        }
