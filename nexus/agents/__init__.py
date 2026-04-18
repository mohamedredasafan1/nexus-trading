"""Agent swarm — 8-agent AI pipeline with DAG execution."""

from nexus.agents.regime_detector import RegimeDetectorAgent
from nexus.agents.spread_analyst_bull import BullAnalystAgent
from nexus.agents.spread_analyst_bear import BearAnalystAgent
from nexus.agents.sentiment_agent import SentimentAgent
from nexus.agents.onchain_agent import OnChainAgent
from nexus.agents.risk_manager import RiskManagerAgent
from nexus.agents.deep_research import DeepResearchAgent
from nexus.agents.portfolio_optimizer import PortfolioOptimizerAgent
from nexus.agents.mm_yield_agent import MMYieldAgent
from nexus.agents.pipeline import run_swarm_pipeline, build_default_swarm
from nexus.agents.agent_memory import AgentMemory, MemoryEntry
from nexus.agents.decision_audit import DecisionAuditTrail, DecisionRecord, ChainOfThought
from nexus.agents.ensemble_coordinator import EnsembleCoordinator, EnsembleDecision

AGENT_REGISTRY = {
    "regime_detector": RegimeDetectorAgent,
    "bull_analyst": BullAnalystAgent,
    "bear_analyst": BearAnalystAgent,
    "sentiment": SentimentAgent,
    "onchain": OnChainAgent,
    "risk_manager": RiskManagerAgent,
    "deep_research": DeepResearchAgent,
    "portfolio_optimizer": PortfolioOptimizerAgent,
    "mm_yield": MMYieldAgent,
}
