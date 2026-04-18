"""Bull spread analyst — argues for convergence using LLM-powered analysis."""

from __future__ import annotations

from nexus.agents.agent_base import BaseAgent, AgentContext, AgentResult
from nexus.agents.prompt_templates import BULL_ANALYST_SYSTEM


class BullAnalystAgent(BaseAgent):
    """
    Argues for spread convergence using fundamentals, technicals, and memory.
    Part of the TauricResearch debate architecture.
    """

    name = "bull_analyst"
    description = "LLM-powered convergence argument with evidence-based analysis"
    use_deep_model = True  # Deep model for thorough analysis

    async def _analyze(self, context: AgentContext) -> AgentResult:
        market_data = context.to_market_context_str()

        # Build convergence evidence
        evidence_parts = []

        # Half-life evidence
        if context.half_life > 0 and context.half_life < 60:
            evidence_parts.append(
                f"Half-life of mean reversion is {context.half_life:.1f} bars — "
                f"historically the spread reverts within {context.half_life * 2:.0f} bars."
            )

        # Z-score evidence
        if abs(context.z_score) > 2.0:
            evidence_parts.append(
                f"Z-score is {context.z_score:.2f} — {abs(context.z_score):.1f}σ deviation. "
                f"Historically, extreme deviations of this magnitude revert 70%+ of the time."
            )

        # Correlation evidence
        if context.correlation > 0.6:
            evidence_parts.append(
                f"Pair correlation is {context.correlation:.3f} — strong structural relationship "
                f"supports eventual convergence."
            )

        # Funding rate evidence
        if context.funding_rate_a != 0 or context.funding_rate_b != 0:
            net_funding = context.funding_rate_b - context.funding_rate_a
            if net_funding > 0:
                evidence_parts.append(
                    f"Net funding carry of {net_funding:.6f} per hour favors the convergence position."
                )

        # Book imbalance
        if abs(context.book_imbalance_a - context.book_imbalance_b) > 0.3:
            evidence_parts.append(
                f"Order book imbalance ({context.book_imbalance_a:.2f} vs {context.book_imbalance_b:.2f}) "
                f"suggests flow pressure toward convergence."
            )

        evidence_str = "\n".join(f"- {e}" for e in evidence_parts) if evidence_parts else "Limited quantitative evidence."

        # Memory integration
        memory_str = ""
        if context.memory_snippets:
            memory_str = "\n\nPAST SIMILAR SITUATIONS:\n" + "\n".join(f"- {s}" for s in context.memory_snippets[:3])

        prompt = (
            f"Market data:\n{market_data}\n\n"
            f"Pre-computed convergence evidence:\n{evidence_str}"
            f"{memory_str}\n\n"
            f"Argue for CONVERGENCE. Be specific with data points. "
            f"End with CONVICTION: high/medium/low and STANCE: trade/hold"
        )

        response = await self._llm_call(BULL_ANALYST_SYSTEM, prompt)

        stance = self._extract_stance(response)
        confidence = self._extract_confidence(response)

        return AgentResult(
            stance=stance,
            confidence=confidence,
            reasoning=response,
            data={
                "evidence_points": len(evidence_parts),
                "has_memory": bool(context.memory_snippets),
                "z_score": context.z_score,
                "half_life": context.half_life,
            },
        )
