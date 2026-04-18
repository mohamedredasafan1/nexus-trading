"""Bear spread analyst — argues for divergence / structural breaks."""

from __future__ import annotations

from nexus.agents.agent_base import BaseAgent, AgentContext, AgentResult
from nexus.agents.prompt_templates import BEAR_ANALYST_SYSTEM


class BearAnalystAgent(BaseAgent):
    """
    Argues for spread divergence or structural breaks.
    Counterpart to BullAnalyst in the debate architecture.
    """

    name = "bear_analyst"
    description = "LLM-powered divergence argument with risk factor identification"
    use_deep_model = True

    async def _analyze(self, context: AgentContext) -> AgentResult:
        market_data = context.to_market_context_str()

        # Build divergence evidence
        risk_factors: list[str] = []

        # Regime risk
        if context.regime in ("trending", "chaotic", "transitioning"):
            risk_factors.append(
                f"Current regime is '{context.regime}' — mean-reversion signals are "
                f"less reliable outside the mean_reverting regime."
            )

        # Correlation weakening
        if context.correlation < 0.5:
            risk_factors.append(
                f"Pair correlation has weakened to {context.correlation:.3f} — "
                f"structural relationship may be breaking down."
            )

        # High half-life = slow reversion
        if context.half_life > 80:
            risk_factors.append(
                f"Half-life of {context.half_life:.1f} bars suggests slow mean reversion — "
                f"capital locked for extended period with high opportunity cost."
            )

        # Cointegration weakness
        if context.adf_pvalue > 0.03:
            risk_factors.append(
                f"ADF p-value of {context.adf_pvalue:.4f} is approaching rejection boundary — "
                f"cointegration relationship weakening."
            )

        # Extreme z-score (potential structural break)
        if abs(context.z_score) > 3.5:
            risk_factors.append(
                f"Z-score of {context.z_score:.2f} is extreme ({abs(context.z_score):.1f}σ). "
                f"Deviations beyond 3.5σ have higher probability of structural break."
            )

        # Funding rate anomaly
        funding_diff = abs(context.funding_rate_a - context.funding_rate_b)
        if funding_diff > 0.0005:
            risk_factors.append(
                f"Funding rate divergence of {funding_diff:.6f} is anomalous — "
                f"market may be pricing in fundamental divergence between assets."
            )

        # Order flow
        if abs(context.book_imbalance_a) > 0.7 or abs(context.book_imbalance_b) > 0.7:
            risk_factors.append(
                f"Extreme order book imbalance detected — potential one-sided flow pressure."
            )

        risk_str = "\n".join(f"- {r}" for r in risk_factors) if risk_factors else "No major risk factors identified."

        memory_str = ""
        if context.memory_snippets:
            memory_str = "\n\nPAST FAILURES IN SIMILAR SETUPS:\n" + "\n".join(f"- {s}" for s in context.memory_snippets[:3])

        prompt = (
            f"Market data:\n{market_data}\n\n"
            f"Pre-computed risk factors:\n{risk_str}"
            f"{memory_str}\n\n"
            f"Argue for DIVERGENCE or structural break risk. Identify specific threats. "
            f"End with CONVICTION: high/medium/low and WARNING_LEVEL: low/medium/high/critical"
        )

        response = await self._llm_call(BEAR_ANALYST_SYSTEM, prompt)

        # Bear stance: if warning is high, suggest hold/reduce
        stance = "hold"
        text_lower = response.lower()
        if "critical" in text_lower or "high" in text_lower:
            stance = "hold"
        elif "low" in text_lower:
            stance = "trade"

        confidence = self._extract_confidence(response)

        return AgentResult(
            stance=stance,
            confidence=confidence,
            reasoning=response,
            data={
                "risk_factor_count": len(risk_factors),
                "risk_factors": risk_factors,
                "z_score": context.z_score,
                "correlation": context.correlation,
            },
        )
