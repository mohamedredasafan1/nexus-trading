"""Risk manager agent — binding veto power, cannot be overridden.

The RiskManager is the ONLY agent with binding veto authority.
When it vetoes, NO other agent can override. This is the safety net.

Hard checks (quantitative, instant, no LLM):
1. Regime == chaotic → VETO
2. ADF p-value > 0.10 → VETO (cointegration broken)
3. Correlation < min_threshold → VETO
4. Correlation > max_threshold → VETO (same asset)
5. Z-score > stop_loss_z → VETO
6. Daily loss > halt threshold → VETO
7. Max drawdown exceeded → VETO
8. Max concurrent pairs exceeded → VETO

Soft checks (LLM-evaluated):
- Bull vs Bear argument quality
- Risk/reward asymmetry
- Position sizing recommendation
- Hedging recommendations

Reference: TauricResearch/TradingAgents risk arbitrator pattern
"""

from __future__ import annotations

import json
import time
from typing import Any

import structlog

from nexus.agents.agent_base import BaseAgent, AgentContext, AgentResult
from nexus.agents.prompt_templates import RISK_MANAGER_SYSTEM
from nexus.config import get_settings

logger = structlog.get_logger(__name__)


class RiskManagerAgent(BaseAgent):
    """
    Risk manager with BINDING VETO power.
    Evaluates both bull/bear arguments and enforces hard risk limits.
    This agent's veto CANNOT be overridden by any other agent.

    Decision flow:
    1. Run hard quantitative checks (instant, no API call)
    2. If hard veto → immediately block with reason
    3. If passed → evaluate bull/bear debate with LLM
    4. Compute risk score (0-1)
    5. If risk_score > 0.85 → soft veto
    6. Output: veto/approve + position size recommendation + concerns
    """

    name = "risk_manager"
    description = "Binding risk veto with hard limits on loss, drawdown, and correlation"
    use_deep_model = True  # Deep model for critical decisions

    # Veto history for tracking
    _veto_history: list[dict[str, Any]] = []

    async def _analyze(self, context: AgentContext) -> AgentResult:
        market_data = context.to_market_context_str()
        settings = get_settings()

        # === HARD QUANTITATIVE CHECKS (instant, no LLM) ===
        hard_veto, hard_reasons = self._hard_risk_checks(context, settings)

        if hard_veto:
            self._record_veto("hard", hard_reasons)
            return AgentResult(
                stance="hold",
                confidence=0.95,
                reasoning=f"HARD VETO: {'; '.join(hard_reasons)}",
                data={
                    "veto": True,
                    "veto_type": "hard",
                    "reasons": hard_reasons,
                    "risk_score": 1.0,
                    "position_size_recommendation": 0.0,
                    "circuit_breaker_trip": True,
                },
            )

        # === PORTFOLIO RISK ASSESSMENT ===
        portfolio_risk = self._assess_portfolio_risk(context, settings)

        # === SOFT CHECKS VIA LLM — evaluate bull/bear debate ===
        bull_case = ""
        bear_case = ""
        for snippet in context.memory_snippets:
            if "bull" in snippet.lower() or "convergence" in snippet.lower():
                bull_case = snippet
            if "bear" in snippet.lower() or "divergence" in snippet.lower():
                bear_case = snippet

        additional_data = context.additional_data or {}
        bull_reasoning = additional_data.get("bull_reasoning", bull_case or "No bull case provided")
        bear_reasoning = additional_data.get("bear_reasoning", bear_case or "No bear case provided")

        prompt = (
            f"Market data:\n{market_data}\n\n"
            f"BULL ARGUMENT:\n{str(bull_reasoning)[:1000]}\n\n"
            f"BEAR ARGUMENT:\n{str(bear_reasoning)[:1000]}\n\n"
            f"Portfolio risk assessment:\n{json.dumps(portfolio_risk, indent=2)}\n\n"
            f"Current risk parameters:\n"
            f"- Daily loss halt: {settings.daily_loss_halt_pct:.1%}\n"
            f"- Max drawdown: {settings.max_drawdown_pct:.1%}\n"
            f"- Max concurrent pairs: {settings.max_concurrent_pairs}\n"
            f"- Min correlation: {settings.min_pair_correlation}\n"
            f"- Stop-loss z-score: {settings.stop_loss_z}\n\n"
            f"Evaluate the trade proposal:\n"
            f"1. Is the bull case stronger than the bear case?\n"
            f"2. Does the risk/reward justify entering?\n"
            f"3. What position size is appropriate given current risk?\n"
            f"4. Are there any hedging recommendations?\n"
            f"5. Should we VETO or APPROVE this trade?\n\n"
            f"Output JSON: veto (boolean), risk_score (0-1), reason, concerns (list), "
            f"recommendation, max_position_size_pct, hedging_notes, "
            f"expected_risk_reward_ratio"
        )

        response = await self._llm_call(RISK_MANAGER_SYSTEM, prompt)
        parsed = self._parse_json_response(response)

        veto = parsed.get("veto", False)
        if isinstance(veto, str):
            veto = veto.lower() == "true"

        risk_score = parsed.get("risk_score", 0.5)
        if isinstance(risk_score, str):
            try:
                risk_score = float(risk_score)
            except ValueError:
                risk_score = 0.5

        concerns = parsed.get("concerns", [])
        reason = parsed.get("reason", "")
        recommendation = parsed.get("recommendation", "proceed")

        # Soft veto triggers
        if risk_score > 0.85:
            veto = True
            reason = reason or f"Risk score {risk_score:.2f} exceeds 0.85 threshold"

        # Portfolio concentration check
        if portfolio_risk.get("concentration_risk") == "high":
            risk_score = min(risk_score + 0.15, 1.0)
            concerns.append("High portfolio concentration risk")

        # Kelly-adjusted position sizing
        max_position_pct = self._kelly_adjusted_size(
            context, risk_score,
            parsed.get("max_position_size_pct", 0.02),
        )

        if veto:
            self._record_veto("soft", [reason])

        stance = "hold" if veto else "trade"
        confidence = 0.9 if veto else max(0.3, 1.0 - risk_score)

        return AgentResult(
            stance=stance,
            confidence=confidence,
            reasoning=reason or f"Risk assessment: score={risk_score:.2f}, recommendation={recommendation}",
            data={
                "veto": veto,
                "veto_type": "soft" if veto else "none",
                "risk_score": round(risk_score, 4),
                "concerns": concerns,
                "reason": reason,
                "recommendation": recommendation,
                "max_position_size_pct": max_position_pct,
                "portfolio_risk": portfolio_risk,
                "hedging_notes": parsed.get("hedging_notes", ""),
                "expected_risk_reward": parsed.get("expected_risk_reward_ratio", 0),
                "veto_history_count": len(self._veto_history),
            },
        )

    def _hard_risk_checks(
        self, context: AgentContext, settings: Any,
    ) -> tuple[bool, list[str]]:
        """Hard quantitative risk checks — CANNOT be overridden."""
        reasons: list[str] = []

        # 1. Regime is chaotic
        if context.regime == "chaotic":
            reasons.append("Regime is CHAOTIC — no entries permitted")

        # 2. Cointegration is weak
        if context.adf_pvalue > 0.10:
            reasons.append(f"ADF p-value {context.adf_pvalue:.4f} > 0.10 — cointegration too weak")

        # 3. Correlation too low
        if 0 < context.correlation < settings.min_pair_correlation:
            reasons.append(f"Correlation {context.correlation:.3f} < {settings.min_pair_correlation}")

        # 4. Correlation too high (same asset)
        if context.correlation > settings.max_pair_correlation:
            reasons.append(f"Correlation {context.correlation:.3f} > {settings.max_pair_correlation} — too similar")

        # 5. Z-score beyond stop loss
        if abs(context.z_score) > settings.stop_loss_z:
            reasons.append(f"Z-score {context.z_score:.2f} beyond stop-loss {settings.stop_loss_z}")

        # 6. Additional hard checks from context
        add = context.additional_data or {}

        # Daily P&L check
        daily_pnl_pct = add.get("daily_pnl_pct", 0.0)
        if daily_pnl_pct < -settings.daily_loss_halt_pct * 100:
            reasons.append(f"Daily loss {daily_pnl_pct:.1f}% exceeds halt threshold")

        # Max drawdown check
        current_drawdown = add.get("current_drawdown_pct", 0.0)
        if current_drawdown > settings.max_drawdown_pct * 100:
            reasons.append(f"Drawdown {current_drawdown:.1f}% exceeds max {settings.max_drawdown_pct*100:.1f}%")

        # Concurrent pairs check
        open_pairs = add.get("open_pairs", 0)
        if open_pairs >= settings.max_concurrent_pairs:
            reasons.append(f"Max concurrent pairs ({settings.max_concurrent_pairs}) reached")

        # Half-life sanity check
        if context.half_life > 200:
            reasons.append(f"Half-life {context.half_life:.0f}h is unreasonably long")

        return bool(reasons), reasons

    def _assess_portfolio_risk(
        self, context: AgentContext, settings: Any,
    ) -> dict[str, Any]:
        """Assess portfolio-level risk."""
        add = context.additional_data or {}

        open_pairs = add.get("open_pairs", 0)
        total_exposure_pct = add.get("total_exposure_pct", 0.0)
        daily_pnl = add.get("daily_pnl_pct", 0.0)

        # Concentration risk
        concentration = "low"
        if total_exposure_pct > 60:
            concentration = "high"
        elif total_exposure_pct > 40:
            concentration = "medium"

        # Correlation of existing positions
        position_correlation = add.get("position_correlation", 0.0)
        diversification = "good" if position_correlation < 0.5 else "poor"

        return {
            "open_pairs": open_pairs,
            "total_exposure_pct": round(total_exposure_pct, 1),
            "daily_pnl_pct": round(daily_pnl, 2),
            "concentration_risk": concentration,
            "diversification": diversification,
            "available_capacity": max(0, settings.max_concurrent_pairs - open_pairs),
        }

    def _kelly_adjusted_size(
        self, context: AgentContext, risk_score: float,
        base_size_pct: float,
    ) -> float:
        """Adjust position size using Kelly criterion and risk score."""
        # Start with base size
        size = base_size_pct

        # Scale down by risk score
        size *= max(0.1, 1.0 - risk_score)

        # Scale by regime
        if context.regime == "trending":
            size *= 0.5
        elif context.regime == "chaotic":
            size = 0.0

        # Scale by correlation strength
        if context.correlation < 0.6:
            size *= 0.5

        # Cap at 2% per pair
        return min(round(size, 4), 0.02)

    def _record_veto(self, veto_type: str, reasons: list[str]) -> None:
        """Record veto for audit trail."""
        self._veto_history.append({
            "type": veto_type,
            "reasons": reasons,
            "ts": time.time(),
        })
        # Keep last 50
        if len(self._veto_history) > 50:
            self._veto_history = self._veto_history[-25:]

        logger.warning(
            "RISK_VETO",
            type=veto_type,
            reasons=reasons,
        )
