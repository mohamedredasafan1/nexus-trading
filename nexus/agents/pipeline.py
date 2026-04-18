"""Pipeline — builds the full 8-agent swarm DAG and orchestrates execution."""

from __future__ import annotations

import asyncio
from typing import Any

import networkx as nx
import structlog

from nexus.agents.agent_base import AgentContext, AgentResult
from nexus.agents.llm_clients import get_deep_client, get_fast_client
from nexus.agents.swarm.dag_executor import SwarmDAGExecutor, DAGExecutionResult
from nexus.agents.regime_detector import RegimeDetectorAgent
from nexus.agents.spread_analyst_bull import BullAnalystAgent
from nexus.agents.spread_analyst_bear import BearAnalystAgent
from nexus.agents.sentiment_agent import SentimentAgent
from nexus.agents.onchain_agent import OnChainAgent
from nexus.agents.risk_manager import RiskManagerAgent
from nexus.agents.deep_research import DeepResearchAgent
from nexus.agents.portfolio_optimizer import PortfolioOptimizerAgent
from nexus.agents.mm_yield_agent import MMYieldAgent
from nexus.agents.debate.trading_graph import TradingDebateGraph
from nexus.models.signals import (
    AgentDecision, AgentVote, ConfidenceRating, RegimeState, SpreadSignal,
)

logger = structlog.get_logger(__name__)


def build_default_dag() -> nx.DiGraph:
    """
    Build the default agent DAG:

    Layer 0: [deep_research, regime_detector]  — no dependencies
    Layer 1: [sentiment, onchain]              — after research + regime
    Layer 2: [bull_analyst, bear_analyst]       — after all data agents
    Layer 3: [risk_manager]                     — after bull/bear debate
    Layer 4: [portfolio_optimizer, mm_yield]    — after risk decision
    """
    dag = nx.DiGraph()

    # Layer 0 — independent
    dag.add_node("deep_research")
    dag.add_node("regime_detector")

    # Layer 1 — depends on research + regime
    dag.add_node("sentiment")
    dag.add_node("onchain")
    dag.add_edge("deep_research", "sentiment")
    dag.add_edge("deep_research", "onchain")
    dag.add_edge("regime_detector", "sentiment")
    dag.add_edge("regime_detector", "onchain")

    # Layer 2 — depends on all data agents
    dag.add_node("bull_analyst")
    dag.add_node("bear_analyst")
    for dep in ["regime_detector", "sentiment", "onchain", "deep_research"]:
        dag.add_edge(dep, "bull_analyst")
        dag.add_edge(dep, "bear_analyst")

    # Layer 3 — risk after debate
    dag.add_node("risk_manager")
    dag.add_edge("bull_analyst", "risk_manager")
    dag.add_edge("bear_analyst", "risk_manager")

    # Layer 4 — portfolio/MM after risk
    dag.add_node("portfolio_optimizer")
    dag.add_node("mm_yield")
    dag.add_edge("risk_manager", "portfolio_optimizer")
    dag.add_edge("risk_manager", "mm_yield")

    return dag


def build_default_swarm() -> SwarmDAGExecutor:
    """Build the full 8-agent swarm with DAG dependencies."""
    deep = get_deep_client()
    fast = get_fast_client()

    executor = SwarmDAGExecutor(timeout_per_agent=45.0)

    # Register all agents
    executor.register_agent("deep_research", DeepResearchAgent(deep, fast))
    executor.register_agent("regime_detector", RegimeDetectorAgent(deep_model=deep, fast_model=fast))
    executor.register_agent("sentiment", SentimentAgent(deep, fast),
                           depends_on=["deep_research", "regime_detector"])
    executor.register_agent("onchain", OnChainAgent(deep, fast),
                           depends_on=["deep_research", "regime_detector"])
    executor.register_agent("bull_analyst", BullAnalystAgent(deep, fast),
                           depends_on=["regime_detector", "sentiment", "onchain", "deep_research"])
    executor.register_agent("bear_analyst", BearAnalystAgent(deep, fast),
                           depends_on=["regime_detector", "sentiment", "onchain", "deep_research"])
    executor.register_agent("risk_manager", RiskManagerAgent(deep, fast),
                           depends_on=["bull_analyst", "bear_analyst"])
    executor.register_agent("portfolio_optimizer", PortfolioOptimizerAgent(deep, fast),
                           depends_on=["risk_manager"])
    executor.register_agent("mm_yield", MMYieldAgent(deep, fast),
                           depends_on=["risk_manager"])

    # Set the DAG
    executor.set_dag(build_default_dag())

    return executor


def dag_result_to_decision(
    dag_result: DAGExecutionResult,
    spread_signal: SpreadSignal,
) -> AgentDecision:
    """Convert a DAG execution result into a concrete AgentDecision."""
    votes: list[AgentVote] = []
    for name, result in dag_result.results.items():
        votes.append(AgentVote(
            agent_name=name,
            stance=result.stance,
            confidence=ConfidenceRating.from_score(result.confidence),
            reasoning=result.reasoning[:300],
            supporting_data=result.data,
        ))

    # Get regime from detector
    regime_result = dag_result.results.get("regime_detector")
    regime = RegimeState.UNKNOWN
    if regime_result:
        regime_str = regime_result.data.get("regime", "unknown")
        try:
            regime = RegimeState(regime_str)
        except ValueError:
            regime = RegimeState.UNKNOWN

    # Get risk veto
    risk_result = dag_result.results.get("risk_manager")
    risk_vetoed = False
    veto_reason = ""
    if risk_result:
        risk_vetoed = risk_result.data.get("veto", False)
        veto_reason = risk_result.data.get("reason", "")

    # Get bull/bear cases
    bull_result = dag_result.results.get("bull_analyst")
    bear_result = dag_result.results.get("bear_analyst")
    bull_case = bull_result.reasoning[:500] if bull_result else ""
    bear_case = bear_result.reasoning[:500] if bear_result else ""

    # Determine action from consensus
    consensus = dag_result.get_consensus_stance()
    avg_confidence = dag_result.get_avg_confidence()

    # Map consensus to action
    action = "hold"
    if consensus == "trade" and not risk_vetoed:
        if spread_signal.z_score > 0:
            action = "enter_short_spread"
        elif spread_signal.z_score < 0:
            action = "enter_long_spread"
    elif consensus == "close":
        action = "close"
    elif consensus == "reduce":
        action = "reduce"

    # Get portfolio optimizer sizing
    portfolio_result = dag_result.results.get("portfolio_optimizer")
    size_pct = 0.01  # default 1%
    if portfolio_result:
        allocations = portfolio_result.data.get("allocations", [])
        if isinstance(allocations, list) and len(allocations) > 0:
            first = allocations[0]
            if isinstance(first, dict):
                size_pct = first.get("weight", 0.01)
            elif isinstance(first, (int, float)):
                size_pct = float(first)
        elif isinstance(allocations, dict):
            size_pct = allocations.get("weight", 0.01)

    confidence = ConfidenceRating.from_score(avg_confidence)

    return AgentDecision(
        action=action,
        pair=spread_signal.pair,
        confidence=confidence,
        votes=votes,
        risk_vetoed=risk_vetoed,
        veto_reason=veto_reason,
        bull_case=bull_case,
        bear_case=bear_case,
        regime=regime,
        z_score=spread_signal.z_score,
        hedge_ratio=spread_signal.hedge_ratio,
        suggested_size_pct=size_pct,
        metadata={
            "dag_latency_ms": dag_result.total_latency_ms,
            "agents_run": len(dag_result.results),
            "errors": dag_result.errors,
        },
    )


async def run_swarm_pipeline(
    spread_signal: SpreadSignal,
    memory_snippets: list[str] | None = None,
    research_brief: str = "",
    additional_data: dict[str, Any] | None = None,
) -> AgentDecision:
    """
    Full pipeline: build context → execute DAG → synthesize decision.
    This is the main entry point for the agent swarm.
    """
    # Build context from spread signal
    context = AgentContext(
        pair=spread_signal.pair,
        z_score=spread_signal.z_score,
        spread_value=spread_signal.spread_value,
        hedge_ratio=spread_signal.hedge_ratio,
        price_a=spread_signal.price_a,
        price_b=spread_signal.price_b,
        regime=spread_signal.regime.value if isinstance(spread_signal.regime, RegimeState) else spread_signal.regime,
        half_life=spread_signal.half_life,
        correlation=spread_signal.correlation,
        adf_pvalue=spread_signal.adf_pvalue,
        funding_rate_a=spread_signal.funding_rate_a,
        funding_rate_b=spread_signal.funding_rate_b,
        book_imbalance_a=spread_signal.book_imbalance_a,
        book_imbalance_b=spread_signal.book_imbalance_b,
        memory_snippets=memory_snippets or [],
        research_brief=research_brief,
        additional_data=additional_data or {},
    )

    # Execute swarm
    executor = build_default_swarm()
    dag_result = await executor.execute(context)

    # Convert to decision
    decision = dag_result_to_decision(dag_result, spread_signal)

    logger.info(
        "swarm_pipeline_complete",
        pair=spread_signal.pair,
        action=decision.action,
        confidence=decision.confidence.value,
        risk_vetoed=decision.risk_vetoed,
        latency_ms=round(dag_result.total_latency_ms, 1),
    )

    return decision
