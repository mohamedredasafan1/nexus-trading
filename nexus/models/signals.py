"""Signal models — agent decisions, spread signals, trade signals, regime states."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------

class ConfidenceRating(str, Enum):
    """Five-tier confidence scale (TauricResearch pattern)."""
    VERY_LOW = "very_low"      # T1 — high uncertainty, conflicting signals
    LOW = "low"                # T2 — weak edge, caution advised
    MEDIUM = "medium"          # T3 — moderate edge, standard sizing
    HIGH = "high"              # T4 — strong convergence of signals
    VERY_HIGH = "very_high"    # T5 — rare, extremely high conviction

    @property
    def tier(self) -> int:
        return {
            ConfidenceRating.VERY_LOW: 1,
            ConfidenceRating.LOW: 2,
            ConfidenceRating.MEDIUM: 3,
            ConfidenceRating.HIGH: 4,
            ConfidenceRating.VERY_HIGH: 5,
        }[self]

    @property
    def size_multiplier(self) -> float:
        """Position size multiplier based on confidence."""
        return {
            ConfidenceRating.VERY_LOW: 0.25,
            ConfidenceRating.LOW: 0.5,
            ConfidenceRating.MEDIUM: 1.0,
            ConfidenceRating.HIGH: 1.5,
            ConfidenceRating.VERY_HIGH: 2.0,
        }[self]

    @classmethod
    def from_score(cls, score: float) -> ConfidenceRating:
        """Convert a 0-1 score to a confidence tier."""
        if score < 0.2:
            return cls.VERY_LOW
        elif score < 0.4:
            return cls.LOW
        elif score < 0.6:
            return cls.MEDIUM
        elif score < 0.8:
            return cls.HIGH
        else:
            return cls.VERY_HIGH


# ---------------------------------------------------------------------------
# Regime
# ---------------------------------------------------------------------------

class RegimeState(str, Enum):
    """HMM-based market regime classification."""
    MEAN_REVERTING = "mean_reverting"   # Trade: standard z-score entries
    TRENDING = "trending"               # Widen thresholds, reduce size
    CHAOTIC = "chaotic"                 # Halt trading, wait for clarity
    TRANSITIONING = "transitioning"     # Between regimes, reduced activity
    UNKNOWN = "unknown"

    @property
    def z_score_multiplier(self) -> float:
        """Entry threshold multiplier per regime."""
        return {
            RegimeState.MEAN_REVERTING: 1.0,
            RegimeState.TRENDING: 1.25,
            RegimeState.CHAOTIC: 0.0,      # no entry
            RegimeState.TRANSITIONING: 1.5,
            RegimeState.UNKNOWN: 1.5,
        }[self]

    @property
    def max_pairs_override(self) -> int | None:
        """Override max concurrent pairs per regime."""
        return {
            RegimeState.MEAN_REVERTING: None,   # use default
            RegimeState.TRENDING: 2,
            RegimeState.CHAOTIC: 0,             # no active pairs
            RegimeState.TRANSITIONING: 1,
            RegimeState.UNKNOWN: 1,
        }[self]

    @property
    def position_size_multiplier(self) -> float:
        return {
            RegimeState.MEAN_REVERTING: 1.0,
            RegimeState.TRENDING: 0.5,
            RegimeState.CHAOTIC: 0.0,
            RegimeState.TRANSITIONING: 0.3,
            RegimeState.UNKNOWN: 0.25,
        }[self]


# ---------------------------------------------------------------------------
# Agent Vote / Decision
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class AgentVote:
    """A single agent's vote on a trading decision."""
    agent_name: str
    stance: str                           # "trade" | "hold" | "reduce" | "close"
    confidence: ConfidenceRating = ConfidenceRating.MEDIUM
    reasoning: str = ""
    supporting_data: dict[str, Any] = field(default_factory=dict)
    ts: float = 0.0

    def __post_init__(self) -> None:
        if self.ts == 0.0:
            self.ts = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "stance": self.stance,
            "confidence": self.confidence.value,
            "reasoning": self.reasoning[:500],  # truncate for storage
            "ts": self.ts,
        }


@dataclass(slots=True)
class AgentDecision:
    """Consensus decision from the agent swarm debate."""
    decision_id: str = ""
    action: str = "hold"                  # "enter_long_spread" | "enter_short_spread" | "close" | "hold" | "reduce"
    pair: tuple[str, str] = ("", "")
    confidence: ConfidenceRating = ConfidenceRating.MEDIUM
    votes: list[AgentVote] = field(default_factory=list)
    risk_vetoed: bool = False
    veto_reason: str = ""
    bull_case: str = ""
    bear_case: str = ""
    regime: RegimeState = RegimeState.UNKNOWN
    z_score: float = 0.0
    hedge_ratio: float = 1.0
    suggested_size_pct: float = 0.0       # % of capital
    trace_id: str = ""                    # Langfuse trace ID
    ts: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.decision_id:
            self.decision_id = f"DEC-{uuid.uuid4().hex[:10]}"
        if self.ts == 0.0:
            self.ts = time.time()

    @property
    def is_trade(self) -> bool:
        return self.action.startswith("enter_") and not self.risk_vetoed

    @property
    def is_consensus(self) -> bool:
        """True if at least 2/3 of voters agree on the action."""
        if not self.votes:
            return False
        stance_counts: dict[str, int] = {}
        for v in self.votes:
            stance_counts[v.stance] = stance_counts.get(v.stance, 0) + 1
        max_count = max(stance_counts.values()) if stance_counts else 0
        return max_count >= len(self.votes) * 2 / 3

    @property
    def avg_confidence_score(self) -> float:
        if not self.votes:
            return 0.0
        return sum(v.confidence.tier for v in self.votes) / len(self.votes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "action": self.action,
            "pair": list(self.pair),
            "confidence": self.confidence.value,
            "risk_vetoed": self.risk_vetoed,
            "veto_reason": self.veto_reason,
            "regime": self.regime.value,
            "z_score": self.z_score,
            "hedge_ratio": self.hedge_ratio,
            "suggested_size_pct": self.suggested_size_pct,
            "is_trade": self.is_trade,
            "is_consensus": self.is_consensus,
            "vote_count": len(self.votes),
            "trace_id": self.trace_id,
            "ts": self.ts,
        }


# ---------------------------------------------------------------------------
# Spread Signal
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class SpreadSignal:
    """Live spread state for a cointegrated pair."""
    pair: tuple[str, str]
    spread_value: float = 0.0
    spread_mean: float = 0.0
    spread_std: float = 0.0
    z_score: float = 0.0
    hedge_ratio: float = 1.0
    half_life: float = 0.0              # mean reversion half-life in bars
    adf_pvalue: float = 1.0             # cointegration p-value
    correlation: float = 0.0            # pair correlation
    price_a: float = 0.0
    price_b: float = 0.0
    book_imbalance_a: float = 0.0       # -1 to +1
    book_imbalance_b: float = 0.0
    funding_rate_a: float = 0.0
    funding_rate_b: float = 0.0
    regime: RegimeState = RegimeState.UNKNOWN
    ts: float = 0.0

    def __post_init__(self) -> None:
        if self.ts == 0.0:
            self.ts = time.time()

    @property
    def pair_id(self) -> str:
        return f"{self.pair[0]}-{self.pair[1]}"

    @property
    def is_cointegrated(self) -> bool:
        return self.adf_pvalue < 0.05

    @property
    def is_entry_candidate(self) -> bool:
        """Basic entry check: cointegrated + z-score beyond 2σ."""
        return self.is_cointegrated and abs(self.z_score) > 2.0

    @property
    def entry_direction(self) -> str:
        """Which way to trade the spread."""
        if self.z_score > 0:
            return "short_spread"  # spread too high, expect convergence
        elif self.z_score < 0:
            return "long_spread"   # spread too low, expect convergence
        return "neutral"

    @property
    def funding_carry(self) -> float:
        """Net funding carry if we go long A / short B."""
        return self.funding_rate_b - self.funding_rate_a

    @property
    def net_imbalance(self) -> float:
        """Combined imbalance signal across both legs."""
        return (self.book_imbalance_a - self.book_imbalance_b) / 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair": list(self.pair),
            "pair_id": self.pair_id,
            "spread_value": round(self.spread_value, 6),
            "z_score": round(self.z_score, 4),
            "hedge_ratio": round(self.hedge_ratio, 6),
            "half_life": round(self.half_life, 1),
            "adf_pvalue": round(self.adf_pvalue, 6),
            "correlation": round(self.correlation, 4),
            "regime": self.regime.value,
            "is_cointegrated": self.is_cointegrated,
            "is_entry_candidate": self.is_entry_candidate,
            "entry_direction": self.entry_direction,
            "funding_carry": round(self.funding_carry, 6),
            "ts": self.ts,
        }


# ---------------------------------------------------------------------------
# Trade Signal (published to marketplace / copy trading)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class TradeSignal:
    """Publishable trade signal — AI-Trader marketplace format."""
    signal_id: str = ""
    pair: tuple[str, str] = ("", "")
    direction: str = ""                   # "long_spread" | "short_spread"
    confidence: ConfidenceRating = ConfidenceRating.MEDIUM
    z_score: float = 0.0
    hedge_ratio: float = 1.0
    regime: RegimeState = RegimeState.UNKNOWN
    entry_price_a: float = 0.0
    entry_price_b: float = 0.0
    take_profit_z: float = 0.5           # exit when z-score returns to this
    stop_loss_z: float = 4.0             # exit if z-score exceeds this
    suggested_leverage: float = 5.0
    trace_id: str = ""                    # Langfuse trace for transparency
    decision_id: str = ""                 # AgentDecision that created this
    strategy_id: str = "stat_arb"
    ts_created: float = 0.0
    ts_expires: float = 0.0              # signal expiry
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.signal_id:
            self.signal_id = f"SIG-{uuid.uuid4().hex[:10]}"
        if self.ts_created == 0.0:
            self.ts_created = time.time()
        if self.ts_expires == 0.0:
            self.ts_expires = self.ts_created + 3600  # 1 hour default

    @property
    def is_expired(self) -> bool:
        return time.time() > self.ts_expires

    @property
    def pair_id(self) -> str:
        return f"{self.pair[0]}-{self.pair[1]}"

    def to_webhook_payload(self) -> dict[str, Any]:
        """Format for copy-trading webhook subscribers."""
        return {
            "signal_id": self.signal_id,
            "pair": list(self.pair),
            "direction": self.direction,
            "confidence": self.confidence.value,
            "confidence_tier": self.confidence.tier,
            "z_score": self.z_score,
            "hedge_ratio": self.hedge_ratio,
            "entry_price_a": self.entry_price_a,
            "entry_price_b": self.entry_price_b,
            "take_profit_z": self.take_profit_z,
            "stop_loss_z": self.stop_loss_z,
            "suggested_leverage": self.suggested_leverage,
            "trace_id": self.trace_id,
            "strategy": self.strategy_id,
            "ts_created": self.ts_created,
            "ts_expires": self.ts_expires,
        }

    def to_dict(self) -> dict[str, Any]:
        return self.to_webhook_payload()
