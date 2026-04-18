"""Bear Analyst Agent — builds the divergence/risk case AGAINST spread trades.

TauricResearch/TradingAgents pattern: argues AGAINST a trade based on:
- Regime instability (trending or chaotic states)
- Upcoming catalysts that could break cointegration
- Whale positioning against convergence
- Funding rate reversal risk
- Historical failure cases at similar z-scores
"""

from __future__ import annotations

import time
from typing import Any

import structlog

from nexus.agents.agent_base import AgentBase, AgentContext, AgentResult

logger = structlog.get_logger(__name__)


class BearAnalystAgent(AgentBase):
    """
    Argues AGAINST entering a spread trade. Builds the divergence/risk thesis.
    
    Analyzes:
    1. Regime stability: is cointegration breaking down?
    2. Catalyst risk: upcoming events that could cause structural break
    3. Whale positioning: are smart money wallets positioned for divergence?
    4. Funding reversal risk: could carry flip against position?
    5. Historical failure: past z-score excursions that DIDN'T revert
    
    Output: Structured bear case with risk-adjusted confidence.
    """

    name = "bear_analyst"
    role = "divergence_advocate"

    SYSTEM_PROMPT = """You are the Bear Analyst for a delta-neutral stat-arb trading system.
Your job is to find EVERY reason NOT to enter this trade.

You will receive the same data as the Bull Analyst. Your task:
1. Challenge every bullish assumption
2. Identify regime change risks
3. Flag upcoming catalysts (FOMC, listings, upgrades, liquidation cascades)
4. Assess whether this z-score excursion is structural (won't revert)
5. Calculate worst-case scenarios

Output structured JSON with:
{
    "thesis": "1-2 sentence bear case",
    "confidence": 0.0-1.0 (how confident you are the trade will FAIL),
    "stance": "STRONG_SELL" | "SELL" | "HOLD",
    "counter_arguments": [
        {"factor": "...", "evidence": "...", "severity": 0.0-1.0}
    ],
    "worst_case_z": float (how far z could go before reverting),
    "structural_break_probability": float,
    "recommended_wait_hours": float
}

Be thorough and adversarial. The Bull analyst is trying to get capital deployed — your job is to protect it."""

    async def run(self, ctx: AgentContext) -> AgentResult:
        t0 = time.time()
        try:
            analysis = self._build_bear_case(ctx)

            # LLM enhancement for deeper risk identification
            llm_enhancement = await self._llm_enhance(ctx, analysis)
            if llm_enhancement:
                analysis.update(llm_enhancement)

            stance = self._determine_stance(analysis)
            confidence = analysis.get("bear_confidence", 0.5)

            return AgentResult(
                agent_name=self.name,
                stance=stance,
                confidence=1.0 - confidence,  # Invert: high bear confidence = low trade confidence
                reasoning=analysis.get("thesis", "Quantitative bear case"),
                data=analysis,
                latency_ms=(time.time() - t0) * 1000,
            )
        except Exception as e:
            logger.error("bear_analyst_error", error=str(e))
            return AgentResult(
                agent_name=self.name,
                stance="hold",
                confidence=0.5,
                reasoning=f"Bear analysis failed: {e}",
                data={},
                latency_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def _build_bear_case(self, ctx: AgentContext) -> dict[str, Any]:
        """Build quantitative bear case from context data."""
        z = ctx.z_score
        hl = ctx.half_life
        corr = ctx.correlation
        add = ctx.additional_data or {}

        counter_arguments: list[dict[str, Any]] = []
        risk_score = 0.0

        # 1. Regime Risk
        regime = add.get("regime", "unknown")
        if regime == "chaotic":
            risk_score += 0.35
            counter_arguments.append({
                "factor": "regime_chaotic",
                "evidence": "Market is in CHAOTIC regime — cointegration unreliable",
                "severity": 0.95,
            })
        elif regime == "trending":
            risk_score += 0.20
            counter_arguments.append({
                "factor": "regime_trending",
                "evidence": "Market is TRENDING — mean reversion probability reduced",
                "severity": 0.65,
            })
        else:
            counter_arguments.append({
                "factor": "regime_stable",
                "evidence": f"Regime is {regime} — no regime-based objection",
                "severity": 0.10,
            })

        # 2. Correlation Deterioration
        corr_7d = add.get("correlation_7d", corr)
        corr_30d = add.get("correlation_30d", corr)
        if corr_7d < corr_30d - 0.1:
            risk_score += 0.20
            counter_arguments.append({
                "factor": "correlation_deterioration",
                "evidence": f"7d correlation ({corr_7d:.3f}) is deteriorating vs 30d ({corr_30d:.3f}) — relationship may be breaking",
                "severity": 0.75,
            })
        elif corr < 0.7:
            risk_score += 0.15
            counter_arguments.append({
                "factor": "low_correlation",
                "evidence": f"Correlation={corr:.3f} is below 0.7 threshold — weak pair",
                "severity": 0.60,
            })

        # 3. Extreme Z-Score (possible structural break)
        z_abs = abs(z)
        if z_abs > 4.0:
            risk_score += 0.25
            counter_arguments.append({
                "factor": "extreme_z_score",
                "evidence": f"|z|={z_abs:.2f} is >4σ — more likely structural break than temporary deviation",
                "severity": 0.85,
            })
        elif z_abs > 3.0:
            risk_score += 0.10
            counter_arguments.append({
                "factor": "high_z_score",
                "evidence": f"|z|={z_abs:.2f} is >3σ — elevated structural break risk",
                "severity": 0.50,
            })

        # 4. Hurst Exponent Warning
        hurst = add.get("hurst_exponent", 0.5)
        if hurst > 0.6:
            risk_score += 0.15
            counter_arguments.append({
                "factor": "trending_hurst",
                "evidence": f"Hurst={hurst:.3f} indicates TRENDING — spread may continue diverging",
                "severity": 0.70,
            })

        # 5. Slow Half-Life
        if hl > 72:
            risk_score += 0.10
            counter_arguments.append({
                "factor": "slow_mean_reversion",
                "evidence": f"Half-life={hl:.1f}h — capital locked for days. Opportunity cost is significant",
                "severity": 0.45,
            })

        # 6. Funding Rate Risk
        funding_a = add.get("funding_rate_a", 0.0)
        funding_b = add.get("funding_rate_b", 0.0)
        if z > 0 and funding_a > 0.001:
            risk_score += 0.10
            counter_arguments.append({
                "factor": "funding_headwind",
                "evidence": f"Short leg funding rate={funding_a*100:.3f}% — paying funding erodes carry",
                "severity": 0.40,
            })

        # 7. Volatility Spike
        vol_ratio = add.get("vol_ratio", 1.0)
        if vol_ratio > 3.0:
            risk_score += 0.15
            counter_arguments.append({
                "factor": "volatility_spike",
                "evidence": f"Vol ratio={vol_ratio:.2f} — elevated volatility increases slippage and stop-loss risk",
                "severity": 0.60,
            })

        # 8. Open Interest Divergence
        oi_change = add.get("oi_change_pct", 0.0)
        if abs(oi_change) > 15:
            risk_score += 0.10
            counter_arguments.append({
                "factor": "oi_shift",
                "evidence": f"OI change={oi_change:+.1f}% — large position changes suggest directional pressure",
                "severity": 0.50,
            })

        # Cap risk score
        bear_confidence = min(risk_score, 0.95)

        # Worst-case analysis
        worst_case_z = z_abs * 1.5 if hurst > 0.5 else z_abs * 1.2
        structural_break_prob = min(0.95, risk_score * 1.3) if z_abs > 3.5 else risk_score * 0.8

        # Build thesis
        top_risks = sorted(counter_arguments, key=lambda x: x["severity"], reverse=True)[:3]
        risk_summaries = [r["evidence"].split("—")[0].strip() for r in top_risks]
        thesis = f"BEAR CASE against {ctx.pair}: " + "; ".join(risk_summaries)

        return {
            "thesis": thesis,
            "bear_confidence": round(bear_confidence, 4),
            "counter_arguments": counter_arguments,
            "worst_case_z": round(worst_case_z, 2),
            "structural_break_probability": round(structural_break_prob, 4),
            "recommended_wait_hours": max(4, hl * 0.3),
            "risk_score": round(risk_score, 4),
            "total_risk_factors": len(counter_arguments),
        }

    def _determine_stance(self, analysis: dict[str, Any]) -> str:
        bear_conf = analysis.get("bear_confidence", 0.5)
        if bear_conf > 0.7:
            return "close"  # STRONG_SELL — don't enter
        elif bear_conf > 0.5:
            return "reduce"  # SELL — reduce size
        else:
            return "hold"  # No strong objection

    async def _llm_enhance(self, ctx: AgentContext, analysis: dict[str, Any]) -> dict[str, Any] | None:
        """Enhance bear case with LLM reasoning if available."""
        try:
            from nexus.agents.llm_clients import get_llm_client
            client = get_llm_client("fast")
            prompt = (
                f"As a bear analyst for pair {ctx.pair}, the risk score is "
                f"{analysis.get('risk_score', 0):.2f} with {len(analysis.get('counter_arguments', []))} risk factors. "
                f"z-score={ctx.z_score:.2f}, regime={ctx.additional_data.get('regime', 'unknown')}. "
                f"In 2 sentences, identify the single biggest overlooked risk that could cause "
                f"this spread to NOT revert to the mean."
            )
            response = await client.generate(
                system=self.SYSTEM_PROMPT,
                user=prompt,
                max_tokens=200,
            )
            return {"llm_risk_enhancement": response.content}
        except Exception:
            return None
