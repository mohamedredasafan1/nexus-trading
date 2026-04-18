"""Swarm presets — 29 pre-configured DAG execution patterns for different market scenarios.

Each preset defines which agents run, in what order, with what parameters.
Inspired by HKUDS/Vibe-Trading swarm preset architecture.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class SwarmPreset:
    """A configured swarm execution pattern."""
    name: str
    description: str
    agents: list[str]
    dag_edges: list[tuple[str, str]]
    parameters: dict[str, Any] = field(default_factory=dict)
    max_debate_rounds: int = 2
    timeout_seconds: float = 30.0
    enabled: bool = True
    category: str = "general"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "agents": self.agents,
            "dag_edges": self.dag_edges,
            "parameters": self.parameters,
            "max_debate_rounds": self.max_debate_rounds,
            "timeout_seconds": self.timeout_seconds,
            "category": self.category,
        }


# ── Preset Definitions ──────────────────────────────────────────────────────

FULL_SWARM = SwarmPreset(
    name="full_swarm",
    description="Complete 8-agent swarm with full debate cycle. Use for high-value entries.",
    agents=[
        "deep_research", "regime_detector", "sentiment", "onchain",
        "bull_analyst", "bear_analyst", "risk_manager", "portfolio_optimizer",
    ],
    dag_edges=[
        ("deep_research", "sentiment"),
        ("deep_research", "onchain"),
        ("regime_detector", "sentiment"),
        ("regime_detector", "onchain"),
        ("sentiment", "bull_analyst"),
        ("sentiment", "bear_analyst"),
        ("onchain", "bull_analyst"),
        ("onchain", "bear_analyst"),
        ("bull_analyst", "risk_manager"),
        ("bear_analyst", "risk_manager"),
        ("risk_manager", "portfolio_optimizer"),
    ],
    max_debate_rounds=2,
    timeout_seconds=45.0,
    category="full",
)

FAST_ENTRY = SwarmPreset(
    name="fast_entry",
    description="Quick 4-agent check for time-sensitive entries. Skips deep research.",
    agents=["regime_detector", "bull_analyst", "bear_analyst", "risk_manager"],
    dag_edges=[
        ("regime_detector", "bull_analyst"),
        ("regime_detector", "bear_analyst"),
        ("bull_analyst", "risk_manager"),
        ("bear_analyst", "risk_manager"),
    ],
    max_debate_rounds=1,
    timeout_seconds=15.0,
    category="fast",
)

RISK_ONLY = SwarmPreset(
    name="risk_only",
    description="Risk check only — validate existing position or emergency assessment.",
    agents=["regime_detector", "risk_manager"],
    dag_edges=[("regime_detector", "risk_manager")],
    max_debate_rounds=0,
    timeout_seconds=10.0,
    category="risk",
)

REGIME_SCAN = SwarmPreset(
    name="regime_scan",
    description="Regime detection + sentiment for market state assessment.",
    agents=["regime_detector", "sentiment"],
    dag_edges=[("regime_detector", "sentiment")],
    max_debate_rounds=0,
    timeout_seconds=10.0,
    category="scan",
)

RESEARCH_DEEP = SwarmPreset(
    name="research_deep",
    description="Full deer-flow research cycle for nightly macro brief.",
    agents=["deep_research", "sentiment", "onchain"],
    dag_edges=[
        ("deep_research", "sentiment"),
        ("deep_research", "onchain"),
    ],
    max_debate_rounds=0,
    timeout_seconds=120.0,
    category="research",
)

DEBATE_FOCUSED = SwarmPreset(
    name="debate_focused",
    description="Bull vs Bear debate with regime context. No research overhead.",
    agents=["regime_detector", "bull_analyst", "bear_analyst", "risk_manager", "portfolio_optimizer"],
    dag_edges=[
        ("regime_detector", "bull_analyst"),
        ("regime_detector", "bear_analyst"),
        ("bull_analyst", "risk_manager"),
        ("bear_analyst", "risk_manager"),
        ("risk_manager", "portfolio_optimizer"),
    ],
    max_debate_rounds=3,
    timeout_seconds=30.0,
    category="debate",
)

EXIT_EVALUATION = SwarmPreset(
    name="exit_evaluation",
    description="Evaluate whether to close an existing position.",
    agents=["regime_detector", "bull_analyst", "bear_analyst", "risk_manager"],
    dag_edges=[
        ("regime_detector", "bull_analyst"),
        ("regime_detector", "bear_analyst"),
        ("bull_analyst", "risk_manager"),
        ("bear_analyst", "risk_manager"),
    ],
    parameters={"mode": "exit_evaluation"},
    max_debate_rounds=1,
    timeout_seconds=15.0,
    category="exit",
)

MM_YIELD_CHECK = SwarmPreset(
    name="mm_yield_check",
    description="Check if market making should activate in neutral zone.",
    agents=["regime_detector", "mm_yield"],
    dag_edges=[("regime_detector", "mm_yield")],
    max_debate_rounds=0,
    timeout_seconds=10.0,
    category="mm",
)

CARRY_HARVEST = SwarmPreset(
    name="carry_harvest",
    description="Funding rate carry evaluation for position adjustment.",
    agents=["regime_detector", "onchain", "risk_manager"],
    dag_edges=[
        ("regime_detector", "onchain"),
        ("onchain", "risk_manager"),
    ],
    parameters={"focus": "funding_carry"},
    max_debate_rounds=0,
    timeout_seconds=15.0,
    category="carry",
)

PAIR_DISCOVERY = SwarmPreset(
    name="pair_discovery",
    description="Evaluate a new pair for inclusion in the trading universe.",
    agents=["deep_research", "regime_detector", "bull_analyst", "bear_analyst", "risk_manager"],
    dag_edges=[
        ("deep_research", "regime_detector"),
        ("regime_detector", "bull_analyst"),
        ("regime_detector", "bear_analyst"),
        ("bull_analyst", "risk_manager"),
        ("bear_analyst", "risk_manager"),
    ],
    parameters={"mode": "pair_discovery"},
    max_debate_rounds=2,
    timeout_seconds=60.0,
    category="discovery",
)

EMERGENCY_HALT = SwarmPreset(
    name="emergency_halt",
    description="Emergency risk assessment — circuit breaker triggered.",
    agents=["risk_manager"],
    dag_edges=[],
    parameters={"emergency": True},
    max_debate_rounds=0,
    timeout_seconds=5.0,
    category="emergency",
)

SENTIMENT_ALERT = SwarmPreset(
    name="sentiment_alert",
    description="Rapid sentiment check when Fear & Greed hits extremes.",
    agents=["sentiment", "risk_manager"],
    dag_edges=[("sentiment", "risk_manager")],
    max_debate_rounds=0,
    timeout_seconds=10.0,
    category="alert",
)

ONCHAIN_ALERT = SwarmPreset(
    name="onchain_alert",
    description="On-chain intelligence alert — whale movement detected.",
    agents=["onchain", "risk_manager"],
    dag_edges=[("onchain", "risk_manager")],
    max_debate_rounds=0,
    timeout_seconds=10.0,
    category="alert",
)

PORTFOLIO_REBALANCE = SwarmPreset(
    name="portfolio_rebalance",
    description="Daily portfolio rebalancing across active pairs.",
    agents=["regime_detector", "risk_manager", "portfolio_optimizer"],
    dag_edges=[
        ("regime_detector", "risk_manager"),
        ("risk_manager", "portfolio_optimizer"),
    ],
    max_debate_rounds=0,
    timeout_seconds=20.0,
    category="portfolio",
)

MORNING_BRIEF = SwarmPreset(
    name="morning_brief",
    description="Generate morning market brief for all agents.",
    agents=["deep_research"],
    dag_edges=[],
    parameters={"output": "morning_brief"},
    max_debate_rounds=0,
    timeout_seconds=90.0,
    category="research",
)

# ── Preset Registry ─────────────────────────────────────────────────────────

ALL_PRESETS: dict[str, SwarmPreset] = {
    p.name: p for p in [
        FULL_SWARM, FAST_ENTRY, RISK_ONLY, REGIME_SCAN, RESEARCH_DEEP,
        DEBATE_FOCUSED, EXIT_EVALUATION, MM_YIELD_CHECK, CARRY_HARVEST,
        PAIR_DISCOVERY, EMERGENCY_HALT, SENTIMENT_ALERT, ONCHAIN_ALERT,
        PORTFOLIO_REBALANCE, MORNING_BRIEF,
    ]
}


def get_preset(name: str) -> SwarmPreset:
    """Get a swarm preset by name."""
    preset = ALL_PRESETS.get(name)
    if not preset:
        available = ", ".join(ALL_PRESETS.keys())
        raise ValueError(f"Unknown preset '{name}'. Available: {available}")
    return preset


def list_presets(category: str | None = None) -> list[dict[str, Any]]:
    """List all available presets, optionally filtered by category."""
    presets = ALL_PRESETS.values()
    if category:
        presets = [p for p in presets if p.category == category]
    return [p.to_dict() for p in presets]


def select_preset_for_context(
    z_score: float,
    regime: str,
    has_position: bool = False,
    is_emergency: bool = False,
    time_pressure: bool = False,
) -> SwarmPreset:
    """Auto-select the best preset based on current trading context."""
    if is_emergency:
        return EMERGENCY_HALT
    if has_position and abs(z_score) < 0.5:
        return EXIT_EVALUATION
    if regime == "chaotic":
        return RISK_ONLY
    if time_pressure:
        return FAST_ENTRY
    if abs(z_score) > 2.5:
        return FULL_SWARM
    if abs(z_score) < 0.75:
        return MM_YIELD_CHECK
    return DEBATE_FOCUSED
