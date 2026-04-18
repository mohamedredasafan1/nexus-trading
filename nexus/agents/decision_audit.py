"""Decision audit trail — comprehensive logging of agent decisions.

Records the full chain-of-thought, inputs, reasoning, and outcomes
for every agent decision. Provides accountability, debugging,
and post-hoc analysis capabilities.

Features:
- Full decision chain capture (context → reasoning → decision → outcome)
- Chain-of-thought recording for each agent
- Multi-agent decision aggregation and consensus tracking
- Decision quality scoring with retrospective analysis
- Audit trail search and filtering
- Regulatory compliance reporting
- Decision replay for debugging
- Statistical analysis of decision patterns
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass
class ChainOfThought:
    """A single agent's reasoning chain."""
    agent_id: str
    agent_role: str                # "bull_analyst", "bear_analyst", "risk_manager"
    reasoning_steps: list[str]     # Ordered reasoning steps
    verdict: str                   # "enter_long", "enter_short", "hold", "exit"
    confidence: float              # 0-1
    key_factors: list[str]         # Key factors considered
    dissenting_factors: list[str]  # Factors against the decision
    model_used: str = ""
    latency_ms: float = 0.0
    token_count: int = 0
    cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent_id,
            "role": self.agent_role,
            "verdict": self.verdict,
            "confidence": round(self.confidence, 4),
            "reasoning_steps": self.reasoning_steps,
            "key_factors": self.key_factors,
            "dissenting_factors": self.dissenting_factors,
            "model": self.model_used,
            "latency_ms": round(self.latency_ms, 1),
            "tokens": self.token_count,
            "cost": round(self.cost_usd, 6),
        }


@dataclass
class DecisionRecord:
    """A complete decision record with full audit trail."""
    decision_id: str
    pair_id: str
    decision_type: str             # "entry", "exit", "position_adjust", "risk_override"
    timestamp: float = 0.0

    # Input context
    market_context: dict[str, Any] = field(default_factory=dict)
    z_score: float = 0.0
    regime: str = "unknown"
    spread_value: float = 0.0

    # Agent reasoning
    agent_chains: list[ChainOfThought] = field(default_factory=list)

    # Consensus
    consensus_verdict: str = ""
    consensus_confidence: float = 0.0
    consensus_method: str = ""     # "majority", "weighted", "unanimous"
    agreement_ratio: float = 0.0   # Fraction of agents that agree

    # Risk checks
    risk_approved: bool = True
    risk_check_results: dict[str, Any] = field(default_factory=dict)
    risk_override_reason: str = ""

    # Final decision
    final_action: str = ""         # What actually happened
    action_parameters: dict[str, Any] = field(default_factory=dict)

    # Outcome (filled in later)
    outcome_pnl: float | None = None
    outcome_correct: bool | None = None
    outcome_ts: float = 0.0
    outcome_notes: str = ""

    # Quality metrics
    decision_quality_score: float | None = None

    def __post_init__(self) -> None:
        if self.timestamp == 0.0:
            self.timestamp = time.time()

    def record_outcome(
        self,
        pnl: float,
        correct: bool | None = None,
        notes: str = "",
    ) -> None:
        """Record the outcome of this decision."""
        self.outcome_pnl = pnl
        self.outcome_correct = correct if correct is not None else (pnl > 0)
        self.outcome_ts = time.time()
        self.outcome_notes = notes
        self._compute_quality_score()

    def _compute_quality_score(self) -> None:
        """Compute decision quality score based on process and outcome."""
        score = 50.0  # Base

        # Process quality
        if len(self.agent_chains) >= 2:
            score += 10  # Multiple perspectives
        if self.agreement_ratio > 0.7:
            score += 10  # Strong consensus
        if self.risk_approved:
            score += 5   # Passed risk checks

        # Outcome quality
        if self.outcome_pnl is not None:
            if self.outcome_pnl > 0:
                score += 15
            elif self.outcome_pnl < 0:
                score -= 10

        # Confidence calibration
        if self.outcome_correct is not None:
            if self.outcome_correct and self.consensus_confidence > 0.7:
                score += 10  # High confidence + correct
            elif not self.outcome_correct and self.consensus_confidence > 0.7:
                score -= 15  # High confidence + wrong (overconfident)
            elif self.outcome_correct and self.consensus_confidence < 0.3:
                score -= 5   # Low confidence + correct (under-confident)

        self.decision_quality_score = max(0, min(100, score))

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "pair_id": self.pair_id,
            "type": self.decision_type,
            "timestamp": self.timestamp,
            "z_score": round(self.z_score, 4),
            "regime": self.regime,
            "consensus_verdict": self.consensus_verdict,
            "consensus_confidence": round(self.consensus_confidence, 4),
            "agreement_ratio": round(self.agreement_ratio, 4),
            "risk_approved": self.risk_approved,
            "final_action": self.final_action,
            "agent_count": len(self.agent_chains),
            "outcome_pnl": round(self.outcome_pnl, 4) if self.outcome_pnl is not None else None,
            "outcome_correct": self.outcome_correct,
            "quality_score": round(self.decision_quality_score, 1) if self.decision_quality_score is not None else None,
        }

    def to_detailed_dict(self) -> dict[str, Any]:
        """Full detailed record for audit purposes."""
        d = self.to_dict()
        d["market_context"] = self.market_context
        d["agent_chains"] = [c.to_dict() for c in self.agent_chains]
        d["risk_checks"] = self.risk_check_results
        d["action_parameters"] = self.action_parameters
        d["outcome_notes"] = self.outcome_notes
        return d


class DecisionAuditTrail:
    """
    Comprehensive decision audit trail for AI trading agents.

    Records every decision with full chain-of-thought reasoning,
    market context, risk checks, and outcomes.

    Parameters:
        max_records: Maximum records to keep in memory
        persist_path: Optional path for persistent storage
        auto_score: Automatically compute quality scores
    """

    def __init__(
        self,
        max_records: int = 5000,
        persist_path: str | Path | None = None,
        auto_score: bool = True,
    ) -> None:
        self.max_records = max_records
        self.persist_path = Path(persist_path) if persist_path else None
        self.auto_score = auto_score

        self._records: list[DecisionRecord] = []
        self._open_decisions: dict[str, DecisionRecord] = {}
        self._decision_counter: int = 0

        # Indices
        self._pair_index: dict[str, list[int]] = defaultdict(list)
        self._agent_index: dict[str, list[int]] = defaultdict(list)
        self._type_index: dict[str, list[int]] = defaultdict(list)

    def create_decision(
        self,
        pair_id: str,
        decision_type: str,
        market_context: dict[str, Any],
        z_score: float = 0.0,
        regime: str = "unknown",
        spread_value: float = 0.0,
    ) -> DecisionRecord:
        """Create a new decision record."""
        self._decision_counter += 1
        decision_id = f"D-{self._decision_counter:06d}"

        record = DecisionRecord(
            decision_id=decision_id,
            pair_id=pair_id,
            decision_type=decision_type,
            market_context=market_context,
            z_score=z_score,
            regime=regime,
            spread_value=spread_value,
        )

        self._records.append(record)
        self._open_decisions[decision_id] = record

        # Index
        idx = len(self._records) - 1
        self._pair_index[pair_id].append(idx)
        self._type_index[decision_type].append(idx)

        return record

    def add_agent_reasoning(
        self,
        decision_id: str,
        agent_id: str,
        agent_role: str,
        reasoning_steps: list[str],
        verdict: str,
        confidence: float,
        key_factors: list[str] | None = None,
        dissenting_factors: list[str] | None = None,
        model_used: str = "",
        latency_ms: float = 0.0,
        token_count: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        """Add an agent's chain-of-thought to a decision."""
        record = self._open_decisions.get(decision_id)
        if not record:
            return

        chain = ChainOfThought(
            agent_id=agent_id,
            agent_role=agent_role,
            reasoning_steps=reasoning_steps,
            verdict=verdict,
            confidence=confidence,
            key_factors=key_factors or [],
            dissenting_factors=dissenting_factors or [],
            model_used=model_used,
            latency_ms=latency_ms,
            token_count=token_count,
            cost_usd=cost_usd,
        )

        record.agent_chains.append(chain)
        self._agent_index[agent_id].append(len(self._records) - 1)

    def record_consensus(
        self,
        decision_id: str,
        consensus_verdict: str,
        consensus_confidence: float,
        consensus_method: str = "weighted",
    ) -> None:
        """Record the consensus result."""
        record = self._open_decisions.get(decision_id)
        if not record:
            return

        record.consensus_verdict = consensus_verdict
        record.consensus_confidence = consensus_confidence
        record.consensus_method = consensus_method

        # Compute agreement ratio
        if record.agent_chains:
            matching = sum(
                1 for chain in record.agent_chains
                if chain.verdict == consensus_verdict
            )
            record.agreement_ratio = matching / len(record.agent_chains)

    def record_risk_check(
        self,
        decision_id: str,
        approved: bool,
        check_results: dict[str, Any],
        override_reason: str = "",
    ) -> None:
        """Record risk check results."""
        record = self._open_decisions.get(decision_id)
        if not record:
            return

        record.risk_approved = approved
        record.risk_check_results = check_results
        record.risk_override_reason = override_reason

    def finalize_decision(
        self,
        decision_id: str,
        final_action: str,
        action_parameters: dict[str, Any] | None = None,
    ) -> None:
        """Finalize a decision with the action taken."""
        record = self._open_decisions.get(decision_id)
        if not record:
            return

        record.final_action = final_action
        record.action_parameters = action_parameters or {}

    def record_outcome(
        self,
        decision_id: str,
        pnl: float,
        correct: bool | None = None,
        notes: str = "",
    ) -> None:
        """Record the outcome of a decision."""
        record = self._open_decisions.pop(decision_id, None)
        if not record:
            # Search in records
            for rec in reversed(self._records):
                if rec.decision_id == decision_id:
                    record = rec
                    break
        if record:
            record.record_outcome(pnl, correct, notes)

        # Trim if needed
        if len(self._records) > self.max_records:
            self._records = self._records[-self.max_records:]

    # ── Analysis ─────────────────────────────────────────────────────────

    def agent_accuracy(self) -> dict[str, dict[str, Any]]:
        """Compute accuracy per agent."""
        agent_stats: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"correct": 0, "total": 0, "confidence_sum": 0}
        )

        for record in self._records:
            if record.outcome_correct is None:
                continue

            for chain in record.agent_chains:
                stats = agent_stats[chain.agent_id]
                stats["total"] += 1
                if (chain.verdict == record.consensus_verdict and record.outcome_correct) or \
                   (chain.verdict != record.consensus_verdict and not record.outcome_correct):
                    stats["correct"] += 1
                stats["confidence_sum"] += chain.confidence

        return {
            agent_id: {
                "accuracy": round(s["correct"] / max(s["total"], 1), 4),
                "total_decisions": s["total"],
                "avg_confidence": round(s["confidence_sum"] / max(s["total"], 1), 4),
            }
            for agent_id, s in agent_stats.items()
        }

    def consensus_quality(self) -> dict[str, Any]:
        """Analyze consensus decision quality."""
        decided = [r for r in self._records if r.outcome_correct is not None]
        if not decided:
            return {}

        correct = sum(1 for r in decided if r.outcome_correct)
        high_conf_correct = sum(
            1 for r in decided
            if r.consensus_confidence > 0.7 and r.outcome_correct
        )
        high_conf_total = sum(1 for r in decided if r.consensus_confidence > 0.7)

        # Calibration: are high confidence decisions actually more accurate?
        conf_buckets = {"low": [], "medium": [], "high": []}
        for r in decided:
            if r.consensus_confidence < 0.4:
                conf_buckets["low"].append(r.outcome_correct)
            elif r.consensus_confidence < 0.7:
                conf_buckets["medium"].append(r.outcome_correct)
            else:
                conf_buckets["high"].append(r.outcome_correct)

        calibration = {}
        for bucket, outcomes in conf_buckets.items():
            if outcomes:
                calibration[bucket] = {
                    "accuracy": round(sum(outcomes) / len(outcomes), 4),
                    "count": len(outcomes),
                }

        return {
            "overall_accuracy": round(correct / len(decided), 4),
            "total_decisions": len(decided),
            "high_conf_accuracy": round(high_conf_correct / max(high_conf_total, 1), 4),
            "calibration": calibration,
            "avg_agreement": round(
                float(np.mean([r.agreement_ratio for r in decided])), 4
            ),
        }

    def decision_by_regime(self) -> dict[str, dict[str, Any]]:
        """Analysis of decisions by market regime."""
        regime_stats: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"decisions": 0, "correct": 0, "pnl_total": 0}
        )

        for record in self._records:
            stats = regime_stats[record.regime]
            stats["decisions"] += 1
            if record.outcome_correct is not None:
                if record.outcome_correct:
                    stats["correct"] += 1
            if record.outcome_pnl is not None:
                stats["pnl_total"] += record.outcome_pnl

        return {
            regime: {
                "decisions": s["decisions"],
                "accuracy": round(s["correct"] / max(s["decisions"], 1), 4),
                "total_pnl": round(s["pnl_total"], 4),
            }
            for regime, s in regime_stats.items()
        }

    def quality_distribution(self) -> dict[str, Any]:
        """Distribution of decision quality scores."""
        scores = [
            r.decision_quality_score
            for r in self._records
            if r.decision_quality_score is not None
        ]

        if not scores:
            return {}

        return {
            "mean": round(float(np.mean(scores)), 1),
            "median": round(float(np.median(scores)), 1),
            "std": round(float(np.std(scores)), 1),
            "excellent_80_100": sum(1 for s in scores if s >= 80),
            "good_60_80": sum(1 for s in scores if 60 <= s < 80),
            "average_40_60": sum(1 for s in scores if 40 <= s < 60),
            "poor_0_40": sum(1 for s in scores if s < 40),
        }

    def cost_analysis(self) -> dict[str, Any]:
        """LLM cost analysis across decisions."""
        total_cost = 0.0
        total_tokens = 0
        total_latency = 0.0
        model_costs: dict[str, float] = defaultdict(float)

        for record in self._records:
            for chain in record.agent_chains:
                total_cost += chain.cost_usd
                total_tokens += chain.token_count
                total_latency += chain.latency_ms
                if chain.model_used:
                    model_costs[chain.model_used] += chain.cost_usd

        n_decisions = len(self._records) or 1
        n_chains = sum(len(r.agent_chains) for r in self._records) or 1

        return {
            "total_cost_usd": round(total_cost, 6),
            "avg_cost_per_decision": round(total_cost / n_decisions, 6),
            "total_tokens": total_tokens,
            "avg_tokens_per_agent": total_tokens // n_chains,
            "avg_latency_ms": round(total_latency / n_chains, 1),
            "cost_by_model": {k: round(v, 6) for k, v in model_costs.items()},
        }

    # ── Export ────────────────────────────────────────────────────────────

    def export_json(self, filepath: str | Path) -> Path:
        """Export full audit trail to JSON."""
        filepath = Path(filepath)
        data = [r.to_detailed_dict() for r in self._records]
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2, default=str)
        return filepath

    def recent_decisions(self, n: int = 10) -> list[dict[str, Any]]:
        """Get recent decisions in summary form."""
        return [r.to_dict() for r in self._records[-n:]]

    # ── Summary ──────────────────────────────────────────────────────────

    def summary(self) -> dict[str, Any]:
        return {
            "total_decisions": len(self._records),
            "open_decisions": len(self._open_decisions),
            "decisions_with_outcome": sum(
                1 for r in self._records if r.outcome_pnl is not None
            ),
            "unique_pairs": len(self._pair_index),
            "unique_agents": len(self._agent_index),
            "decision_types": dict(
                (t, len(ids)) for t, ids in self._type_index.items()
            ),
            "quality": self.quality_distribution(),
            "costs": self.cost_analysis(),
        }
