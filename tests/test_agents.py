"""Tests for agent swarm and pipeline."""

from __future__ import annotations

import asyncio
import pytest

from nexus.agents.agent_base import BaseAgent, AgentContext, AgentResult
from nexus.agents.regime_detector import RegimeDetectorAgent
from nexus.agents.spread_analyst_bull import BullAnalystAgent
from nexus.agents.spread_analyst_bear import BearAnalystAgent
from nexus.agents.risk_manager import RiskManagerAgent
from nexus.agents.swarm.dag_executor import SwarmDAGExecutor
from nexus.agents.pipeline import build_default_dag


# ── Agent Base Tests ─────────────────────────────────────────────────────────

class TestAgentBase:
    def test_context_creation(self) -> None:
        ctx = AgentContext(
            pair=("ETH", "BTC"),
            z_score=2.5,
            regime="mean_reverting",
            half_life=30.0,
            correlation=0.75,
        )
        market_str = ctx.to_market_context_str()
        assert "ETH" in market_str
        assert "BTC" in market_str
        assert "2.500" in market_str

    def test_result_creation(self) -> None:
        result = AgentResult(
            agent_name="test",
            stance="trade",
            confidence=0.8,
            reasoning="Test reason",
        )
        d = result.to_dict()
        assert d["agent_name"] == "test"
        assert d["stance"] == "trade"
        assert d["confidence"] == 0.8

    def test_stance_extraction(self) -> None:
        agent = BaseAgent.__new__(BaseAgent)
        agent._deep = None
        agent._fast = None
        assert agent._extract_stance("We should ENTER the trade") == "trade"
        assert agent._extract_stance("HOLD for now, no action") == "hold"
        assert agent._extract_stance("CLOSE the position") == "close"

    def test_confidence_extraction(self) -> None:
        agent = BaseAgent.__new__(BaseAgent)
        agent._deep = None
        agent._fast = None
        assert agent._extract_confidence("Confidence: Tier 5") == 0.9
        assert agent._extract_confidence("This is very high conviction") == 0.9
        assert agent._extract_confidence("moderate confidence") == 0.55
        assert agent._extract_confidence("low confidence signal") == 0.35


# ── DAG Tests ────────────────────────────────────────────────────────────────

class TestDAG:
    def test_default_dag_is_acyclic(self) -> None:
        import networkx as nx
        dag = build_default_dag()
        assert nx.is_directed_acyclic_graph(dag)

    def test_default_dag_has_all_nodes(self) -> None:
        dag = build_default_dag()
        expected = {
            "deep_research", "regime_detector",
            "sentiment", "onchain",
            "bull_analyst", "bear_analyst",
            "risk_manager",
            "portfolio_optimizer", "mm_yield",
        }
        assert set(dag.nodes) == expected

    def test_dag_executor_registration(self) -> None:
        executor = SwarmDAGExecutor()

        class DummyAgent(BaseAgent):
            name = "dummy"
            async def _analyze(self, ctx: AgentContext) -> AgentResult:
                return AgentResult(stance="hold", confidence=0.5)

        executor.register_agent("dummy", DummyAgent())
        assert "dummy" in executor.agent_names

    @pytest.mark.asyncio
    async def test_dag_executor_single_agent(self) -> None:
        class DummyAgent(BaseAgent):
            name = "dummy"
            async def _analyze(self, ctx: AgentContext) -> AgentResult:
                return AgentResult(stance="trade", confidence=0.7, reasoning="test")

        executor = SwarmDAGExecutor()
        executor.register_agent("dummy", DummyAgent())

        ctx = AgentContext(pair=("ETH", "BTC"), z_score=2.0)
        result = await executor.execute(ctx)

        assert result.completed
        assert "dummy" in result.results
        assert result.results["dummy"].stance == "trade"


# ── Regime Detector Tests ────────────────────────────────────────────────────

class TestRegimeDetector:
    @pytest.mark.asyncio
    async def test_regime_detector_runs(self) -> None:
        agent = RegimeDetectorAgent()
        ctx = AgentContext(
            pair=("ETH", "BTC"),
            z_score=2.0,
            half_life=30.0,
            correlation=0.75,
            additional_data={"hurst_exponent": 0.35, "vol_ratio": 1.0},
        )
        result = await agent.run(ctx)
        assert result.agent_name == "regime_detector"
        # Without LLM keys, the agent falls back to quantitative-only classification
        # It may error but should still return a valid AgentResult
        assert result.stance in ("trade", "hold", "close", "reduce")
        assert 0 <= result.confidence <= 1.0


# ── Risk Manager Tests ───────────────────────────────────────────────────────

class TestRiskManagerAgent:
    @pytest.mark.asyncio
    async def test_hard_veto_on_chaotic(self) -> None:
        agent = RiskManagerAgent()
        ctx = AgentContext(
            pair=("ETH", "BTC"),
            z_score=2.0,
            regime="chaotic",
            correlation=0.7,
            adf_pvalue=0.03,
        )
        result = await agent.run(ctx)
        assert result.data.get("veto") is True
        assert "CHAOTIC" in result.reasoning or "chaotic" in str(result.data.get("reasons", []))

    @pytest.mark.asyncio
    async def test_hard_veto_on_weak_cointegration(self) -> None:
        agent = RiskManagerAgent()
        ctx = AgentContext(
            pair=("ETH", "BTC"),
            z_score=2.0,
            regime="mean_reverting",
            correlation=0.7,
            adf_pvalue=0.15,  # > 0.10 threshold
        )
        result = await agent.run(ctx)
        assert result.data.get("veto") is True
