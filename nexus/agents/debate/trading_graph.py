"""Trading debate graph — TauricResearch-style bull/bear/risk debate architecture."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import structlog

from nexus.agents.agent_base import AgentContext, AgentResult

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class DebateRound:
    """Results from one round of the bull/bear/risk debate."""
    round_number: int = 0
    bull_stance: str = "hold"
    bull_confidence: float = 0.0
    bull_reasoning: str = ""
    bear_stance: str = "hold"
    bear_confidence: float = 0.0
    bear_reasoning: str = ""
    risk_veto: bool = False
    risk_score: float = 0.0
    risk_concerns: list[str] = field(default_factory=list)
    # Portfolio manager decision
    pm_decision: str = "hold"
    pm_confidence: float = 0.0
    pm_reasoning: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round_number,
            "bull": {"stance": self.bull_stance, "confidence": self.bull_confidence},
            "bear": {"stance": self.bear_stance, "confidence": self.bear_confidence},
            "risk": {"veto": self.risk_veto, "score": self.risk_score, "concerns": self.risk_concerns},
            "pm": {"decision": self.pm_decision, "confidence": self.pm_confidence},
        }


@dataclass(slots=True)
class DebateResult:
    """Final result from the multi-round debate."""
    rounds: list[DebateRound] = field(default_factory=list)
    final_decision: str = "hold"
    final_confidence: float = 0.0
    risk_vetoed: bool = False
    veto_reason: str = ""
    bull_case_summary: str = ""
    bear_case_summary: str = ""
    total_rounds: int = 0
    consensus_reached: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.final_decision,
            "confidence": round(self.final_confidence, 3),
            "risk_vetoed": self.risk_vetoed,
            "veto_reason": self.veto_reason,
            "total_rounds": self.total_rounds,
            "consensus": self.consensus_reached,
            "rounds": [r.to_dict() for r in self.rounds],
        }


class TradingDebateGraph:
    """
    TauricResearch-style multi-round debate architecture.

    Round structure:
    1. Bull analyst argues for convergence (trade)
    2. Bear analyst argues for divergence (hold/avoid)
    3. Risk manager evaluates both with binding veto
    4. Portfolio manager synthesizes final decision

    Can run multiple rounds for complex decisions.
    """

    def __init__(
        self,
        bull_agent: Any = None,
        bear_agent: Any = None,
        risk_agent: Any = None,
        pm_agent: Any = None,
        max_rounds: int = 2,
    ) -> None:
        self._bull = bull_agent
        self._bear = bear_agent
        self._risk = risk_agent
        self._pm = pm_agent
        self._max_rounds = max_rounds

    async def debate(self, context: AgentContext) -> DebateResult:
        """Run the full debate process."""
        result = DebateResult()

        for round_num in range(1, self._max_rounds + 1):
            round_result = await self._run_round(context, round_num, result)
            result.rounds.append(round_result)
            result.total_rounds = round_num

            # Risk veto ends debate immediately
            if round_result.risk_veto:
                result.risk_vetoed = True
                risk_concerns = round_result.risk_concerns
                result.veto_reason = "; ".join(risk_concerns) if risk_concerns else "Risk threshold exceeded"
                result.final_decision = "hold"
                result.final_confidence = 0.9
                break

            # Check consensus (bull and bear agree, or PM decides)
            bull_trade = round_result.bull_stance == "trade"
            bear_hold = round_result.bear_stance == "hold"

            if bull_trade and not bear_hold:
                result.consensus_reached = True
                result.final_decision = "trade"
                result.final_confidence = (round_result.bull_confidence + round_result.pm_confidence) / 2
                break
            elif not bull_trade and bear_hold:
                result.consensus_reached = True
                result.final_decision = "hold"
                result.final_confidence = round_result.bear_confidence
                break

            # PM decision in ambiguous cases
            if round_num == self._max_rounds:
                result.final_decision = round_result.pm_decision
                result.final_confidence = round_result.pm_confidence

        # Summarize arguments
        if result.rounds:
            last = result.rounds[-1]
            result.bull_case_summary = last.bull_reasoning[:500]
            result.bear_case_summary = last.bear_reasoning[:500]

        logger.info(
            "debate_complete",
            decision=result.final_decision,
            confidence=result.final_confidence,
            rounds=result.total_rounds,
            vetoed=result.risk_vetoed,
        )

        return result

    async def _run_round(
        self,
        context: AgentContext,
        round_num: int,
        prev_result: DebateResult,
    ) -> DebateRound:
        """Run a single debate round."""
        dr = DebateRound(round_number=round_num)

        # Inject previous round context if available
        if prev_result.rounds:
            prev = prev_result.rounds[-1]
            context.additional_data["prev_bull"] = prev.bull_reasoning[:300]
            context.additional_data["prev_bear"] = prev.bear_reasoning[:300]
            context.additional_data["round"] = round_num

        # Run bull and bear in parallel
        bull_task = None
        bear_task = None

        if self._bull:
            bull_task = asyncio.create_task(self._bull.run(context))
        if self._bear:
            bear_task = asyncio.create_task(self._bear.run(context))

        bull_result: AgentResult | None = None
        bear_result: AgentResult | None = None

        if bull_task:
            bull_result = await bull_task
            dr.bull_stance = bull_result.stance
            dr.bull_confidence = bull_result.confidence
            dr.bull_reasoning = bull_result.reasoning

        if bear_task:
            bear_result = await bear_task
            dr.bear_stance = bear_result.stance
            dr.bear_confidence = bear_result.confidence
            dr.bear_reasoning = bear_result.reasoning

        # Inject bull/bear results into context for risk manager
        if bull_result:
            context.additional_data["bull_reasoning"] = bull_result.reasoning[:500]
        if bear_result:
            context.additional_data["bear_reasoning"] = bear_result.reasoning[:500]

        # Risk manager evaluation
        if self._risk:
            risk_result = await self._risk.run(context)
            dr.risk_veto = risk_result.data.get("veto", False)
            dr.risk_score = risk_result.data.get("risk_score", 0.5)
            dr.risk_concerns = risk_result.data.get("concerns", [])

        # Portfolio manager synthesis
        if self._pm and not dr.risk_veto:
            context.additional_data["risk_score"] = dr.risk_score
            context.additional_data["risk_concerns"] = dr.risk_concerns
            pm_result = await self._pm.run(context)
            dr.pm_decision = pm_result.stance
            dr.pm_confidence = pm_result.confidence
            dr.pm_reasoning = pm_result.reasoning
        elif dr.risk_veto:
            dr.pm_decision = "hold"
            dr.pm_confidence = 0.9
            dr.pm_reasoning = "Risk veto — holding"
        else:
            # Default PM logic: weighted average
            bull_weight = dr.bull_confidence if dr.bull_stance == "trade" else 0
            bear_weight = dr.bear_confidence if dr.bear_stance == "hold" else 0
            if bull_weight > bear_weight:
                dr.pm_decision = "trade"
                dr.pm_confidence = bull_weight
            else:
                dr.pm_decision = "hold"
                dr.pm_confidence = max(bear_weight, 0.3)

        return dr


# ── Debate Scoring Engine ────────────────────────────────────────────────────

class DebateScorer:
    """
    Scores debate quality and argument strength.
    Used for post-mortem analysis and agent calibration.
    """

    @staticmethod
    def score_argument_quality(reasoning: str, confidence: float) -> float:
        """Score argument quality (0-1) based on reasoning depth."""
        length_score = min(1.0, len(reasoning) / 500)
        specificity_markers = [
            "z-score", "half-life", "funding", "correlation",
            "hurst", "volatility", "p-value", "%",
        ]
        specificity_score = sum(1 for m in specificity_markers if m in reasoning.lower()) / len(specificity_markers)
        confidence_penalty = 0.0 if 0.3 < confidence < 0.9 else 0.2
        return min(1.0, (length_score * 0.3 + specificity_score * 0.5 + (1 - confidence_penalty) * 0.2))

    @staticmethod
    def score_debate_convergence(rounds: list[DebateRound]) -> dict[str, Any]:
        """Measure how quickly the debate converged to consensus."""
        if not rounds:
            return {"convergence": False, "speed": 0}

        bull_confs = [r.bull_confidence for r in rounds]
        bear_confs = [r.bear_confidence for r in rounds]
        spreads = [abs(b - s) for b, s in zip(bull_confs, bear_confs)]

        converging = len(spreads) > 1 and spreads[-1] < spreads[0]
        return {
            "convergence": converging,
            "initial_disagreement": round(spreads[0], 3) if spreads else 0,
            "final_disagreement": round(spreads[-1], 3) if spreads else 0,
            "rounds_to_converge": len(rounds),
            "bull_drift": round(bull_confs[-1] - bull_confs[0], 3) if len(bull_confs) > 1 else 0,
            "bear_drift": round(bear_confs[-1] - bear_confs[0], 3) if len(bear_confs) > 1 else 0,
        }

    @staticmethod
    def score_risk_calibration(round_result: DebateRound) -> dict[str, Any]:
        """Evaluate whether risk manager was appropriately calibrated."""
        risk_score = round_result.risk_score
        bull_conf = round_result.bull_confidence
        bear_conf = round_result.bear_confidence

        # Risk should be high when bull and bear strongly disagree
        disagreement = abs(bull_conf - bear_conf)
        expected_risk = min(1.0, disagreement + 0.3)
        calibration_error = abs(risk_score - expected_risk)

        return {
            "risk_score": round(risk_score, 3),
            "expected_risk": round(expected_risk, 3),
            "calibration_error": round(calibration_error, 3),
            "well_calibrated": calibration_error < 0.2,
        }


class DebateJury:
    """
    Aggregates multiple debate results for ensemble decision-making.
    Runs the same debate with different agent configurations and aggregates.
    """

    def __init__(self, graphs: list[TradingDebateGraph]) -> None:
        self._graphs = graphs

    async def ensemble_debate(self, context: AgentContext) -> DebateResult:
        """Run debate across all graphs and aggregate results."""
        import asyncio

        tasks = [g.debate(context) for g in self._graphs]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        valid_results = [r for r in results if isinstance(r, DebateResult)]
        if not valid_results:
            return DebateResult(final_decision="hold", final_confidence=0.1)

        # Majority vote
        trade_votes = sum(1 for r in valid_results if r.final_decision == "trade")
        hold_votes = sum(1 for r in valid_results if r.final_decision == "hold")
        vetoes = sum(1 for r in valid_results if r.risk_vetoed)

        # Any single veto blocks the trade
        if vetoes > 0:
            return DebateResult(
                final_decision="hold",
                final_confidence=0.9,
                risk_vetoed=True,
                veto_reason="Ensemble veto",
                total_rounds=sum(r.total_rounds for r in valid_results),
            )

        # Majority decision
        if trade_votes > hold_votes:
            avg_confidence = sum(
                r.final_confidence for r in valid_results if r.final_decision == "trade"
            ) / max(trade_votes, 1)
            return DebateResult(
                final_decision="trade",
                final_confidence=round(avg_confidence, 3),
                consensus_reached=trade_votes == len(valid_results),
                total_rounds=sum(r.total_rounds for r in valid_results),
            )
        else:
            avg_confidence = sum(
                r.final_confidence for r in valid_results if r.final_decision == "hold"
            ) / max(hold_votes, 1)
            return DebateResult(
                final_decision="hold",
                final_confidence=round(avg_confidence, 3),
                consensus_reached=hold_votes == len(valid_results),
                total_rounds=sum(r.total_rounds for r in valid_results),
            )


def create_default_debate_graph(max_rounds: int = 2) -> TradingDebateGraph:
    """Factory: create a debate graph with default agent configuration."""
    try:
        from nexus.agents.debate.bull_analyst import BullAnalystAgent
        from nexus.agents.debate.bear_analyst import BearAnalystAgent
        from nexus.agents.risk_manager import RiskManagerAgent
        from nexus.agents.portfolio_optimizer import PortfolioOptimizerAgent

        return TradingDebateGraph(
            bull_agent=BullAnalystAgent(),
            bear_agent=BearAnalystAgent(),
            risk_agent=RiskManagerAgent(),
            pm_agent=PortfolioOptimizerAgent(),
            max_rounds=max_rounds,
        )
    except ImportError as e:
        logger.warning("debate_graph_import_error", error=str(e))
        return TradingDebateGraph(max_rounds=max_rounds)
