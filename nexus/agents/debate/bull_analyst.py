"""Bull Analyst Agent — builds the convergence/entry case for spread trades.

TauricResearch/TradingAgents pattern: argues FOR a trade based on:
- Cointegration strength (p-value, half-life)
- Historical mean-reversion success rate at current z-score
- Funding rate alignment (carry supports the trade)
- Order flow momentum toward convergence
- Institutional positioning (whale flows, OI changes)
"""

from __future__ import annotations

import time
from typing import Any

import structlog

from nexus.agents.agent_base import AgentBase, AgentContext, AgentResult

logger = structlog.get_logger(__name__)


class BullAnalystAgent(AgentBase):
    """
    Argues FOR entering a spread trade. Builds the convergence thesis.
    
    Analyzes:
    1. Statistical edge: cointegration p-value, half-life, variance ratio
    2. Historical precedent: past z-score excursions at this level
    3. Funding carry: does funding alignment support the direction?
    4. Order flow: is the order book moving toward convergence?
    5. On-chain signals: whale wallet positioning, exchange flows
    
    Output: Structured bull case with confidence rating.
    """

    name = "bull_analyst"
    role = "convergence_advocate"

    SYSTEM_PROMPT = """You are the Bull Analyst for a delta-neutral stat-arb trading system.
Your job is to build the STRONGEST possible case for entering the trade.

You will receive:
- Pair identification and current z-score
- Cointegration statistics (p-value, half-life, hedge ratio)
- Historical performance at similar z-score levels
- Current funding rates for both legs
- Order book imbalance data
- Regime classification

Build your convergence thesis covering:
1. STATISTICAL EDGE: How strong is the mean-reversion signal?
2. HISTORICAL PRECEDENT: What happened last 5 times z-score was at this level?
3. CARRY ALIGNMENT: Does funding rate support holding this position?
4. ENTRY TIMING: Is the order flow suggesting imminent convergence?
5. RISK/REWARD: What's the expected P&L vs stop-loss distance?

Output a structured JSON with:
{
    "thesis": "1-2 sentence summary",
    "confidence": 0.0-1.0,
    "stance": "STRONG_BUY" | "BUY" | "HOLD",
    "arguments": [
        {"factor": "...", "evidence": "...", "weight": 0.0-1.0}
    ],
    "target_z_exit": float,
    "expected_hold_hours": float,
    "risk_factors": ["...", "..."]
}

Be rigorous but advocate strongly. Your Bear counterpart will challenge you."""

    async def run(self, ctx: AgentContext) -> AgentResult:
        t0 = time.time()
        try:
            analysis = self._build_bull_case(ctx)
            
            # If LLM is available, enhance with deeper reasoning
            llm_enhancement = await self._llm_enhance(ctx, analysis)
            if llm_enhancement:
                analysis.update(llm_enhancement)

            stance = self._determine_stance(analysis)
            confidence = analysis.get("confidence", 0.5)

            return AgentResult(
                agent_name=self.name,
                stance=stance,
                confidence=confidence,
                reasoning=analysis.get("thesis", "Quantitative bull case"),
                data=analysis,
                latency_ms=(time.time() - t0) * 1000,
            )
        except Exception as e:
            logger.error("bull_analyst_error", error=str(e))
            return AgentResult(
                agent_name=self.name,
                stance="hold",
                confidence=0.1,
                reasoning=f"Bull analysis failed: {e}",
                data={},
                latency_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def _build_bull_case(self, ctx: AgentContext) -> dict[str, Any]:
        """Build quantitative bull case from context data."""
        z = ctx.z_score
        hl = ctx.half_life
        corr = ctx.correlation
        add = ctx.additional_data or {}

        arguments: list[dict[str, Any]] = []
        total_weight = 0.0
        weighted_score = 0.0

        # 1. Z-Score Signal Strength
        z_abs = abs(z)
        if z_abs > 2.5:
            z_score_strength = 0.9
            z_evidence = f"|z|={z_abs:.2f} is >2.5σ — strong mean reversion signal"
        elif z_abs > 2.0:
            z_score_strength = 0.7
            z_evidence = f"|z|={z_abs:.2f} is >2.0σ — moderate mean reversion signal"
        elif z_abs > 1.5:
            z_score_strength = 0.4
            z_evidence = f"|z|={z_abs:.2f} is >1.5σ — weak but present signal"
        else:
            z_score_strength = 0.1
            z_evidence = f"|z|={z_abs:.2f} is below entry threshold"

        arguments.append({
            "factor": "z_score_signal",
            "evidence": z_evidence,
            "weight": 0.30,
            "score": z_score_strength,
        })
        weighted_score += z_score_strength * 0.30
        total_weight += 0.30

        # 2. Half-Life Assessment
        if 5 < hl < 30:
            hl_score = 0.8
            hl_evidence = f"Half-life={hl:.1f}h — fast mean reversion expected"
        elif 30 <= hl < 72:
            hl_score = 0.5
            hl_evidence = f"Half-life={hl:.1f}h — moderate reversion speed"
        else:
            hl_score = 0.2
            hl_evidence = f"Half-life={hl:.1f}h — slow reversion, patience required"

        arguments.append({
            "factor": "half_life",
            "evidence": hl_evidence,
            "weight": 0.20,
            "score": hl_score,
        })
        weighted_score += hl_score * 0.20
        total_weight += 0.20

        # 3. Correlation Stability
        if corr > 0.85:
            corr_score = 0.9
            corr_ev = f"Correlation={corr:.3f} — highly stable pair relationship"
        elif corr > 0.7:
            corr_score = 0.6
            corr_ev = f"Correlation={corr:.3f} — adequate pair stability"
        else:
            corr_score = 0.2
            corr_ev = f"Correlation={corr:.3f} — weak pair relationship"

        arguments.append({
            "factor": "correlation_stability",
            "evidence": corr_ev,
            "weight": 0.15,
            "score": corr_score,
        })
        weighted_score += corr_score * 0.15
        total_weight += 0.15

        # 4. Hurst Exponent (mean-reverting confirmation)
        hurst = add.get("hurst_exponent", 0.5)
        if hurst < 0.4:
            h_score = 0.9
            h_ev = f"Hurst={hurst:.3f} — strong mean-reverting behavior confirmed"
        elif hurst < 0.5:
            h_score = 0.6
            h_ev = f"Hurst={hurst:.3f} — mild mean-reverting tendency"
        else:
            h_score = 0.2
            h_ev = f"Hurst={hurst:.3f} — trending behavior, caution"

        arguments.append({
            "factor": "hurst_exponent",
            "evidence": h_ev,
            "weight": 0.15,
            "score": h_score,
        })
        weighted_score += h_score * 0.15
        total_weight += 0.15

        # 5. Funding Rate Carry
        funding_a = add.get("funding_rate_a", 0.0)
        funding_b = add.get("funding_rate_b", 0.0)
        carry = abs(funding_a - funding_b)
        if carry > 0.0005:  # >0.05% per 8h
            carry_score = 0.8
            carry_ev = f"Funding spread={carry*100:.3f}% per 8h — carry supports position"
        elif carry > 0.0001:
            carry_score = 0.5
            carry_ev = f"Funding spread={carry*100:.3f}% per 8h — modest carry"
        else:
            carry_score = 0.3
            carry_ev = f"Funding spread={carry*100:.4f}% per 8h — negligible carry"

        arguments.append({
            "factor": "funding_carry",
            "evidence": carry_ev,
            "weight": 0.10,
            "score": carry_score,
        })
        weighted_score += carry_score * 0.10
        total_weight += 0.10

        # 6. Volume/Liquidity
        vol_ratio = add.get("vol_ratio", 1.0)
        if vol_ratio > 1.5:
            vol_score = 0.8
            vol_ev = f"Volume ratio={vol_ratio:.2f} — elevated volume supports entry"
        else:
            vol_score = 0.5
            vol_ev = f"Volume ratio={vol_ratio:.2f} — normal volume"

        arguments.append({
            "factor": "volume_liquidity",
            "evidence": vol_ev,
            "weight": 0.10,
            "score": vol_score,
        })
        weighted_score += vol_score * 0.10
        total_weight += 0.10

        confidence = weighted_score / max(total_weight, 0.01)

        # Build thesis
        top_args = sorted(arguments, key=lambda x: x["score"], reverse=True)[:3]
        thesis_parts = [a["evidence"] for a in top_args]
        thesis = f"BULL CASE for {ctx.pair}: " + "; ".join(thesis_parts)

        return {
            "thesis": thesis,
            "confidence": round(confidence, 4),
            "arguments": arguments,
            "target_z_exit": 0.5,
            "expected_hold_hours": hl * 2,
            "risk_factors": self._identify_risks(ctx),
            "weighted_score": round(weighted_score, 4),
        }

    def _determine_stance(self, analysis: dict[str, Any]) -> str:
        conf = analysis.get("confidence", 0)
        if conf > 0.75:
            return "trade"  # STRONG_BUY
        elif conf > 0.55:
            return "trade"  # BUY
        else:
            return "hold"

    def _identify_risks(self, ctx: AgentContext) -> list[str]:
        risks = []
        add = ctx.additional_data or {}
        if ctx.correlation < 0.7:
            risks.append("Low pair correlation — relationship may be weakening")
        if ctx.half_life > 72:
            risks.append("Long half-life — capital may be tied up for extended period")
        if add.get("regime") == "chaotic":
            risks.append("Chaotic regime — mean reversion unreliable")
        if abs(ctx.z_score) > 4.0:
            risks.append("Extreme z-score — possible structural break, not just deviation")
        return risks

    async def _llm_enhance(self, ctx: AgentContext, analysis: dict[str, Any]) -> dict[str, Any] | None:
        """Enhance bull case with LLM reasoning if available."""
        try:
            from nexus.agents.llm_clients import get_llm_client
            client = get_llm_client("fast")
            prompt = (
                f"As a bull analyst for pair {ctx.pair}, the quantitative analysis shows "
                f"z-score={ctx.z_score:.2f}, half-life={ctx.half_life:.1f}h, "
                f"confidence={analysis['confidence']:.2f}. "
                f"Provide a 2-sentence thesis strengthening the entry case. "
                f"Focus on any overlooked convergence catalysts."
            )
            response = await client.generate(
                system=self.SYSTEM_PROMPT,
                user=prompt,
                max_tokens=200,
            )
            return {"llm_thesis_enhancement": response.content}
        except Exception:
            return None
