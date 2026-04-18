"""Sentiment agent — Fear & Greed, social volume, options skew, whale signals.

Monitors multi-source sentiment data and flags when extremes will cause
temporary pair de-correlation. Writes SENTIMENT_EXTREME flag to shared state
when Fear & Greed score <15 or >85 — halts new entries.

Sources:
- CoinMarketCap Fear & Greed Index
- LunarCrush social volume spikes
- Crypto Twitter keyword velocity
- Deribit put/call ratio and options skew
- Funding rate extremes across venues

Reference: virattt/ai-hedge-fund sentiment agent pattern
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import structlog

from nexus.agents.agent_base import BaseAgent, AgentContext, AgentResult
from nexus.agents.prompt_templates import SENTIMENT_SYSTEM

logger = structlog.get_logger(__name__)


class SentimentAgent(BaseAgent):
    """
    Multi-source sentiment aggregation with extreme detection.

    Scoring model:
    - Fear & Greed: <20 = extreme fear, >80 = extreme greed
    - Social volume: z-score > 3 = viral event
    - Put/Call ratio: >1.2 = bearish hedging, <0.6 = euphoria
    - Funding rates: >0.1% per 8h = overleveraged longs
    - Whale flows: net exchange inflow > threshold = selling pressure

    Output:
    - Composite sentiment score (0-100)
    - SENTIMENT_EXTREME flag when score <15 or >85
    - Per-source breakdown with confidence
    """

    name = "sentiment"
    description = "Multi-source sentiment aggregation with LLM analysis"
    use_deep_model = False  # Fast model for data aggregation

    # Thresholds
    EXTREME_FEAR_THRESHOLD = 15
    EXTREME_GREED_THRESHOLD = 85
    SOCIAL_SPIKE_Z = 3.0
    FUNDING_EXTREME = 0.001  # 0.1% per 8h
    PUT_CALL_BEARISH = 1.2
    PUT_CALL_EUPHORIC = 0.6

    async def _analyze(self, context: AgentContext) -> AgentResult:
        market_data = context.to_market_context_str()

        # Compute sentiment features from available data
        sentiment_data = self._compute_sentiment_features(context)
        composite_score = self._compute_composite_score(sentiment_data)

        # Check for extremes
        is_extreme, extreme_type = self._check_extremes(composite_score, sentiment_data)

        # Build prompt with structured data
        sentiment_str = json.dumps(sentiment_data, indent=2)
        prompt = (
            f"Market data:\n{market_data}\n\n"
            f"Sentiment data:\n{sentiment_str}\n\n"
            f"Composite sentiment score: {composite_score}/100\n"
            f"Extreme detected: {extreme_type if is_extreme else 'none'}\n\n"
            f"Analyze the sentiment landscape for {context.pair[0]}/{context.pair[1]}:\n"
            f"1. Is the current sentiment environment supportive of mean-reversion trades?\n"
            f"2. Are any sentiment sources showing divergence (conflicting signals)?\n"
            f"3. What is the probability of a sentiment-driven correlation break?\n"
            f"4. Should we halt entries due to sentiment extremes?\n\n"
            f"Output JSON: stance, confidence, sentiment_regime, divergences, "
            f"halt_recommendation (boolean), reasoning"
        )

        response = await self._llm_call(SENTIMENT_SYSTEM, prompt)
        parsed = self._parse_json_response(response)

        stance = parsed.get("stance", self._extract_stance(response))
        confidence = parsed.get("confidence", self._extract_confidence(response))

        # Override if extreme detected
        if is_extreme:
            stance = "hold"
            confidence = max(confidence, 0.8)

        return AgentResult(
            stance=stance,
            confidence=confidence,
            reasoning=parsed.get("reasoning", response[:500]),
            data={
                "composite_score": composite_score,
                "is_extreme": is_extreme,
                "extreme_type": extreme_type,
                "fear_greed": sentiment_data.get("fear_greed", 50),
                "social_z_score": sentiment_data.get("social_z_score", 0),
                "put_call_ratio": sentiment_data.get("put_call_ratio", 1.0),
                "funding_signal": sentiment_data.get("funding_signal", "neutral"),
                "whale_signal": sentiment_data.get("whale_signal", "neutral"),
                "divergences": parsed.get("divergences", []),
                "halt_recommendation": is_extreme or parsed.get("halt_recommendation", False),
                "per_source": sentiment_data,
            },
        )

    def _compute_sentiment_features(self, context: AgentContext) -> dict[str, Any]:
        """Extract sentiment features from context."""
        add = context.additional_data or {}

        # Fear & Greed Index (0-100)
        fear_greed = add.get("fear_greed", 50)

        # Social volume z-score
        social_volume = add.get("social_volume", 0)
        social_mean = add.get("social_volume_mean", max(social_volume, 1))
        social_std = add.get("social_volume_std", max(social_mean * 0.3, 1))
        social_z = (social_volume - social_mean) / social_std if social_std > 0 else 0

        # Put/Call ratio (Deribit)
        put_call = add.get("put_call_ratio", 1.0)

        # Funding rates
        funding_btc = add.get("funding_btc", 0.0)
        funding_eth = add.get("funding_eth", 0.0)
        avg_funding = (abs(funding_btc) + abs(funding_eth)) / 2

        funding_signal = "neutral"
        if avg_funding > self.FUNDING_EXTREME:
            funding_signal = "overleveraged_longs" if funding_btc > 0 else "overleveraged_shorts"
        elif avg_funding > self.FUNDING_EXTREME * 0.5:
            funding_signal = "elevated"

        # Whale exchange flows
        net_exchange_flow = add.get("net_exchange_flow_btc", 0)
        whale_signal = "neutral"
        if net_exchange_flow > 5000:  # >5000 BTC inflow
            whale_signal = "selling_pressure"
        elif net_exchange_flow < -5000:
            whale_signal = "accumulation"

        # Liquidation cascade risk
        oi_change_24h = add.get("open_interest_change_pct", 0)
        liquidation_risk = "low"
        if oi_change_24h > 10:
            liquidation_risk = "high"
        elif oi_change_24h > 5:
            liquidation_risk = "medium"

        return {
            "fear_greed": fear_greed,
            "fear_greed_category": self._categorize_fg(fear_greed),
            "social_volume": social_volume,
            "social_z_score": round(social_z, 2),
            "social_signal": "viral" if abs(social_z) > self.SOCIAL_SPIKE_Z else "normal",
            "put_call_ratio": put_call,
            "put_call_signal": (
                "bearish_hedging" if put_call > self.PUT_CALL_BEARISH
                else "euphoric" if put_call < self.PUT_CALL_EUPHORIC
                else "neutral"
            ),
            "funding_btc": round(funding_btc, 6),
            "funding_eth": round(funding_eth, 6),
            "avg_funding": round(avg_funding, 6),
            "funding_signal": funding_signal,
            "net_exchange_flow": net_exchange_flow,
            "whale_signal": whale_signal,
            "oi_change_24h_pct": oi_change_24h,
            "liquidation_risk": liquidation_risk,
        }

    def _compute_composite_score(self, data: dict[str, Any]) -> int:
        """Compute composite sentiment score (0-100)."""
        # Weighted average of normalized signals
        fg = data.get("fear_greed", 50)
        social_z = abs(data.get("social_z_score", 0))
        put_call = data.get("put_call_ratio", 1.0)

        # Normalize put/call: 0.5 → 80 (bullish), 1.5 → 20 (bearish)
        pc_norm = max(0, min(100, int(100 - (put_call - 0.5) * 80)))

        # Social: high z-score = fear/greed extreme → push toward extreme
        social_adj = min(15, int(social_z * 5))  # Max ±15 adjustment

        # Base is Fear & Greed, adjusted by other signals
        composite = int(fg * 0.5 + pc_norm * 0.3 + 50 * 0.2)

        # Adjust for social spikes
        if data.get("social_signal") == "viral":
            composite = max(0, min(100, composite + social_adj * (1 if fg > 50 else -1)))

        return max(0, min(100, composite))

    def _check_extremes(
        self, composite: int, data: dict[str, Any]
    ) -> tuple[bool, str]:
        """Check for sentiment extremes that warrant halting."""
        if composite <= self.EXTREME_FEAR_THRESHOLD:
            return True, "extreme_fear"
        if composite >= self.EXTREME_GREED_THRESHOLD:
            return True, "extreme_greed"
        if data.get("social_signal") == "viral":
            return True, "social_spike"
        if data.get("funding_signal") == "overleveraged_longs":
            return True, "funding_extreme"
        if data.get("liquidation_risk") == "high":
            return True, "liquidation_risk"
        return False, "normal"

    def _categorize_fg(self, score: int) -> str:
        if score <= 20:
            return "extreme_fear"
        elif score <= 40:
            return "fear"
        elif score <= 60:
            return "neutral"
        elif score <= 80:
            return "greed"
        return "extreme_greed"

    # ── Historical Tracking ──────────────────────────────────────────────────

    async def _fetch_fear_greed(self) -> int:
        """Fetch current Fear & Greed index from Alternative.me API."""
        try:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    "https://api.alternative.me/fng/?limit=1",
                    timeout=aiohttp.ClientTimeout(total=5),
                ) as resp:
                    data = await resp.json()
                    return int(data["data"][0]["value"])
        except Exception:
            return 50  # Neutral fallback

    def _detect_sentiment_divergence(
        self, composite: int, context_data: dict[str, Any]
    ) -> list[str]:
        """Detect when sentiment sources diverge from each other."""
        divergences: list[str] = []

        fg = context_data.get("fear_greed", 50)
        social = context_data.get("social_signal", "normal")
        funding = context_data.get("funding_signal", "neutral")
        whale = context_data.get("whale_signal", "neutral")

        # F&G says fear but funding says overleveraged (usually greed)
        if fg < 30 and funding == "overleveraged_longs":
            divergences.append(
                "Fear & Greed indicates fear but funding shows overleveraged longs — "
                "possible capitulation setup"
            )

        # Social is viral during fear — panic selling or bottom signal
        if social == "viral" and fg < 25:
            divergences.append(
                "Social volume spike during extreme fear — possible capitulation bottom"
            )

        # Whale accumulation during greed — smart money divergence
        if whale == "accumulation" and fg > 75:
            divergences.append(
                "Whales accumulating during greed — smart money confirms trend"
            )
        elif whale == "selling" and fg > 75:
            divergences.append(
                "Whales selling during greed — distribution phase, reversal risk"
            )

        return divergences

    def _analyze_options_skew(self, context: AgentContext) -> dict[str, Any]:
        """Analyze Deribit options skew for directional bias."""
        add = context.additional_data or {}

        put_call = add.get("put_call_ratio", 1.0)
        skew_25d = add.get("options_skew_25d", 0.0)  # 25-delta skew
        iv_atm = add.get("iv_atm", 0.0)  # ATM implied volatility

        bias = "neutral"
        if put_call > self.PUT_CALL_BEARISH:
            bias = "bearish_hedging"
        elif put_call < self.PUT_CALL_EUPHORIC:
            bias = "euphoric_calls"

        skew_signal = "neutral"
        if skew_25d > 5:
            skew_signal = "put_skew_elevated"  # Puts expensive → fear
        elif skew_25d < -5:
            skew_signal = "call_skew_elevated"  # Calls expensive → greed

        return {
            "put_call_ratio": round(put_call, 3),
            "put_call_bias": bias,
            "skew_25d": round(skew_25d, 2),
            "skew_signal": skew_signal,
            "iv_atm": round(iv_atm, 2),
            "vol_regime": "high" if iv_atm > 80 else "normal" if iv_atm > 40 else "low",
        }

    def get_sentiment_summary(self) -> dict[str, Any]:
        """Get a summary of current sentiment state."""
        return {
            "agent": self.name,
            "thresholds": {
                "extreme_fear": self.EXTREME_FEAR_THRESHOLD,
                "extreme_greed": self.EXTREME_GREED_THRESHOLD,
                "social_spike_z": self.SOCIAL_SPIKE_Z,
                "funding_extreme": f"{self.FUNDING_EXTREME*100:.2f}%",
            },
            "data_sources": [
                "Fear & Greed Index",
                "Social Volume (LunarCrush)",
                "Deribit Put/Call Ratio",
                "Funding Rate Extremes",
                "Exchange Net Flows (Whale)",
                "Open Interest Changes",
            ],
        }
