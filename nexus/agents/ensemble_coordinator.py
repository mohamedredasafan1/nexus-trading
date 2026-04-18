"""Ensemble coordinator — multi-agent voting, debate synthesis, and decision fusion.

Coordinates multiple AI agents into a unified decision-making process
with weighted voting, confidence calibration, debate resolution,
and Bayesian belief aggregation.

Features:
- Weighted majority voting with confidence thresholds
- Bayesian belief aggregation across agents
- Adversarial debate resolution (bull vs bear synthesis)
- Agent reliability tracking and dynamic weight adjustment
- Conflict detection and resolution strategies
- Decision confidence calibration
- Ensemble diversity measurement
- Historical voting pattern analysis
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

from nexus.agents.agent_base import AgentContext, AgentResult
from nexus.agents.agent_memory import AgentMemory
from nexus.agents.decision_audit import (
    ChainOfThought,
    DecisionAuditTrail,
    DecisionRecord,
)

logger = structlog.get_logger(__name__)


# ── Data Structures ─────────────────────────────────────────────────────────


@dataclass(slots=True)
class AgentVoteRecord:
    """A single agent's vote in an ensemble decision."""
    agent_id: str
    agent_role: str
    stance: str             # "trade", "hold", "close", "reduce"
    direction: str          # "long", "short", "neutral"
    confidence: float       # 0-1
    reasoning: str
    key_factors: list[str]
    dissenting_factors: list[str]
    latency_ms: float
    cost_usd: float

    @property
    def vote_strength(self) -> float:
        """Effective vote strength = confidence * direction_sign."""
        if self.direction == "long":
            return self.confidence
        elif self.direction == "short":
            return -self.confidence
        return 0.0


@dataclass
class EnsembleDecision:
    """Result of ensemble voting and synthesis."""
    decision_id: str
    pair_id: str
    timestamp: float = 0.0

    # Voting results
    votes: list[AgentVoteRecord] = field(default_factory=list)
    consensus_stance: str = "hold"
    consensus_direction: str = "neutral"
    consensus_confidence: float = 0.0
    agreement_ratio: float = 0.0

    # Aggregation method
    aggregation_method: str = "weighted_bayesian"

    # Bayesian aggregation
    posterior_long: float = 0.5
    posterior_short: float = 0.5
    posterior_hold: float = 0.0
    information_gain: float = 0.0

    # Debate synthesis
    bull_case_strength: float = 0.0
    bear_case_strength: float = 0.0
    debate_resolution: str = ""
    key_agreements: list[str] = field(default_factory=list)
    key_disagreements: list[str] = field(default_factory=list)

    # Diversity metrics
    diversity_score: float = 0.0
    effective_ensemble_size: float = 0.0

    # Risk override
    risk_approved: bool = True
    risk_override_reason: str = ""

    # Final recommendation
    recommended_action: str = "hold"
    recommended_size_pct: float = 0.0
    stop_loss_pct: float = 0.02
    take_profit_pct: float = 0.04

    # Metadata
    total_latency_ms: float = 0.0
    total_cost_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.timestamp == 0.0:
            self.timestamp = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "pair": self.pair_id,
            "consensus_stance": self.consensus_stance,
            "consensus_direction": self.consensus_direction,
            "consensus_confidence": round(self.consensus_confidence, 4),
            "agreement_ratio": round(self.agreement_ratio, 4),
            "posterior_long": round(self.posterior_long, 4),
            "posterior_short": round(self.posterior_short, 4),
            "diversity_score": round(self.diversity_score, 4),
            "recommended_action": self.recommended_action,
            "recommended_size_pct": round(self.recommended_size_pct, 4),
            "votes": len(self.votes),
            "risk_approved": self.risk_approved,
            "total_latency_ms": round(self.total_latency_ms, 1),
            "total_cost_usd": round(self.total_cost_usd, 6),
        }


@dataclass
class AgentReliability:
    """Tracks an agent's historical reliability."""
    agent_id: str
    total_votes: int = 0
    correct_votes: int = 0
    calibration_error: float = 0.0  # Average |confidence - accuracy|
    brier_score: float = 0.5
    avg_confidence: float = 0.5
    weight: float = 1.0
    specialization: dict[str, float] = field(default_factory=dict)  # regime -> accuracy

    @property
    def accuracy(self) -> float:
        if self.total_votes == 0:
            return 0.5
        return self.correct_votes / self.total_votes

    def update(self, correct: bool, confidence: float, regime: str = "") -> None:
        """Update reliability after an outcome is known."""
        self.total_votes += 1
        if correct:
            self.correct_votes += 1

        # Brier score (rolling)
        outcome = 1.0 if correct else 0.0
        alpha = 2 / (min(self.total_votes, 200) + 1)
        self.brier_score = alpha * (confidence - outcome) ** 2 + (1 - alpha) * self.brier_score

        # Calibration error
        self.calibration_error = alpha * abs(confidence - outcome) + (1 - alpha) * self.calibration_error

        # Average confidence
        self.avg_confidence = alpha * confidence + (1 - alpha) * self.avg_confidence

        # Dynamic weight based on accuracy and calibration
        acc_factor = self.accuracy / max(0.5, 1 - self.accuracy)
        cal_factor = max(0.1, 1 - self.calibration_error)
        self.weight = min(3.0, acc_factor * cal_factor)

        # Regime specialization
        if regime:
            if regime not in self.specialization:
                self.specialization[regime] = 0.5
            self.specialization[regime] = (
                alpha * outcome + (1 - alpha) * self.specialization[regime]
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "accuracy": round(self.accuracy, 4),
            "total_votes": self.total_votes,
            "brier_score": round(self.brier_score, 4),
            "calibration_error": round(self.calibration_error, 4),
            "weight": round(self.weight, 4),
            "specialization": {
                k: round(v, 4) for k, v in self.specialization.items()
            },
        }


# ── Conflict Resolution ────────────────────────────────────────────────────


class ConflictResolver:
    """Resolves conflicts between agent votes."""

    @staticmethod
    def detect_conflicts(votes: list[AgentVoteRecord]) -> dict[str, Any]:
        """Detect and characterize conflicts in the voting pattern."""
        if not votes:
            return {"has_conflict": False}

        directions = [v.direction for v in votes]
        stances = [v.stance for v in votes]

        long_votes = sum(1 for d in directions if d == "long")
        short_votes = sum(1 for d in directions if d == "short")
        neutral_votes = sum(1 for d in directions if d == "neutral")

        # Bull-bear split
        total_directional = long_votes + short_votes
        split_ratio = min(long_votes, short_votes) / max(total_directional, 1)

        # Confidence disagreement
        confidences = [v.confidence for v in votes]
        confidence_spread = max(confidences) - min(confidences) if confidences else 0

        # Stance disagreement
        unique_stances = set(stances)

        has_conflict = split_ratio > 0.3 or confidence_spread > 0.5 or len(unique_stances) > 2

        conflict_type = "none"
        if split_ratio > 0.4:
            conflict_type = "directional_split"
        elif confidence_spread > 0.5:
            conflict_type = "confidence_divergence"
        elif len(unique_stances) > 2:
            conflict_type = "stance_fragmentation"

        return {
            "has_conflict": has_conflict,
            "conflict_type": conflict_type,
            "split_ratio": round(split_ratio, 4),
            "confidence_spread": round(confidence_spread, 4),
            "long_votes": long_votes,
            "short_votes": short_votes,
            "neutral_votes": neutral_votes,
            "unique_stances": list(unique_stances),
        }

    @staticmethod
    def resolve(
        votes: list[AgentVoteRecord],
        conflict_info: dict[str, Any],
        strategy: str = "confidence_weighted",
    ) -> tuple[str, str, float]:
        """Resolve conflict and return (stance, direction, confidence).

        Strategies:
        - confidence_weighted: Weight by confidence scores
        - risk_averse: Default to hold on high conflict
        - strongest_conviction: Follow highest-confidence agent
        - expertise_weighted: Weight by domain expertise
        """
        if not votes:
            return "hold", "neutral", 0.0

        if strategy == "risk_averse" and conflict_info.get("split_ratio", 0) > 0.4:
            return "hold", "neutral", 0.3

        if strategy == "strongest_conviction":
            best = max(votes, key=lambda v: v.confidence)
            discount = 1.0 - conflict_info.get("split_ratio", 0) * 0.5
            return best.stance, best.direction, best.confidence * discount

        # Default: confidence_weighted
        direction_score = sum(v.vote_strength for v in votes)
        total_weight = sum(v.confidence for v in votes)

        if total_weight == 0:
            return "hold", "neutral", 0.0

        normalized = direction_score / total_weight

        if abs(normalized) < 0.15:
            direction = "neutral"
            stance = "hold"
        elif normalized > 0:
            direction = "long"
            stance = "trade"
        else:
            direction = "short"
            stance = "trade"

        # Confidence reduced by conflict
        base_confidence = abs(normalized)
        conflict_penalty = conflict_info.get("split_ratio", 0) * 0.3
        confidence = max(0.1, base_confidence - conflict_penalty)

        return stance, direction, confidence


# ── Bayesian Aggregation ────────────────────────────────────────────────────


class BayesianAggregator:
    """Bayesian belief aggregation across agents."""

    def __init__(self, prior_long: float = 0.5, prior_short: float = 0.5) -> None:
        self.prior_long = prior_long
        self.prior_short = prior_short

    def aggregate(
        self,
        votes: list[AgentVoteRecord],
        reliabilities: dict[str, AgentReliability],
        regime: str = "",
    ) -> tuple[float, float, float]:
        """Aggregate votes into posterior probabilities.

        Returns (posterior_long, posterior_short, information_gain).
        Uses log-odds for numerical stability.
        """
        log_odds_long = math.log(max(self.prior_long, 0.01) / max(1 - self.prior_long, 0.01))

        for vote in votes:
            rel = reliabilities.get(vote.agent_id)
            if rel:
                # Use regime-specific accuracy if available
                accuracy = rel.specialization.get(regime, rel.accuracy)
                weight = rel.weight
            else:
                accuracy = 0.55  # Default slight edge
                weight = 1.0

            # Clamp accuracy
            accuracy = max(0.51, min(0.95, accuracy))

            if vote.direction == "long":
                lr = accuracy / (1 - accuracy)
            elif vote.direction == "short":
                lr = (1 - accuracy) / accuracy
            else:
                lr = 1.0  # Neutral doesn't update beliefs

            # Weight by confidence and reliability
            effective_lr = lr ** (vote.confidence * weight)
            log_odds_long += math.log(max(effective_lr, 0.001))

        # Convert back to probability
        posterior_long = 1 / (1 + math.exp(-log_odds_long))
        posterior_short = 1 - posterior_long

        # Information gain (KL divergence from prior)
        info_gain = 0.0
        if posterior_long > 0.01 and self.prior_long > 0.01:
            info_gain += posterior_long * math.log(posterior_long / self.prior_long)
        if posterior_short > 0.01 and (1 - self.prior_long) > 0.01:
            info_gain += posterior_short * math.log(posterior_short / (1 - self.prior_long))

        return posterior_long, posterior_short, max(0, info_gain)


# ── Diversity Measurement ──────────────────────────────────────────────────


class DiversityMeasurer:
    """Measures diversity of the ensemble to assess information value."""

    @staticmethod
    def compute_diversity(votes: list[AgentVoteRecord]) -> dict[str, float]:
        """Compute ensemble diversity metrics."""
        if len(votes) < 2:
            return {"diversity_score": 0.0, "effective_size": 1.0}

        n = len(votes)

        # Direction entropy
        direction_counts = defaultdict(int)
        for v in votes:
            direction_counts[v.direction] += 1

        direction_probs = [c / n for c in direction_counts.values()]
        direction_entropy = -sum(p * math.log(p + 1e-10) for p in direction_probs)
        max_entropy = math.log(max(len(direction_counts), 2))
        normalized_entropy = direction_entropy / max(max_entropy, 0.01)

        # Confidence dispersion
        confidences = [v.confidence for v in votes]
        conf_std = float(np.std(confidences))

        # Factor overlap (Jaccard-based)
        all_factors = [set(v.key_factors) for v in votes]
        pairwise_jaccard = []
        for i in range(n):
            for j in range(i + 1, n):
                if all_factors[i] or all_factors[j]:
                    intersection = len(all_factors[i] & all_factors[j])
                    union = len(all_factors[i] | all_factors[j])
                    pairwise_jaccard.append(intersection / max(union, 1))
                else:
                    pairwise_jaccard.append(0.0)

        avg_overlap = float(np.mean(pairwise_jaccard)) if pairwise_jaccard else 0
        factor_diversity = 1 - avg_overlap

        # Overall diversity score
        diversity = 0.4 * normalized_entropy + 0.3 * conf_std + 0.3 * factor_diversity

        # Effective ensemble size (based on weight concentration)
        weights = [v.confidence for v in votes]
        total_w = sum(weights) or 1
        normalized_weights = [w / total_w for w in weights]
        hhi = sum(w ** 2 for w in normalized_weights)
        effective_size = 1 / max(hhi, 0.01)

        return {
            "diversity_score": round(diversity, 4),
            "direction_entropy": round(normalized_entropy, 4),
            "confidence_dispersion": round(conf_std, 4),
            "factor_diversity": round(factor_diversity, 4),
            "avg_factor_overlap": round(avg_overlap, 4),
            "effective_size": round(effective_size, 2),
        }


# ── Debate Synthesizer ─────────────────────────────────────────────────────


class DebateSynthesizer:
    """Synthesizes bull vs bear debate into actionable conclusions."""

    @staticmethod
    def synthesize(
        votes: list[AgentVoteRecord],
    ) -> dict[str, Any]:
        """Analyze the bull/bear debate and extract key insights."""
        bull_votes = [v for v in votes if v.direction == "long"]
        bear_votes = [v for v in votes if v.direction == "short"]

        # Bull case strength
        bull_strength = 0.0
        bull_factors: list[str] = []
        for v in bull_votes:
            bull_strength += v.confidence
            bull_factors.extend(v.key_factors)

        # Bear case strength
        bear_strength = 0.0
        bear_factors: list[str] = []
        for v in bear_votes:
            bear_strength += v.confidence
            bear_factors.extend(v.key_factors)

        # Find agreements (factors mentioned by multiple agents)
        all_factors = defaultdict(int)
        for v in votes:
            for f in v.key_factors:
                all_factors[f] += 1
        agreements = [f for f, count in all_factors.items() if count > 1]

        # Find disagreements (factor is key for one side, dissenting for other)
        bull_factor_set = set(bull_factors)
        bear_factor_set = set(bear_factors)

        bull_dissenting = set()
        for v in bull_votes:
            bull_dissenting.update(v.dissenting_factors)

        bear_dissenting = set()
        for v in bear_votes:
            bear_dissenting.update(v.dissenting_factors)

        contested = (bull_factor_set & bear_dissenting) | (bear_factor_set & bull_dissenting)

        # Resolution
        if bull_strength > bear_strength * 1.5:
            resolution = "bull_dominant"
        elif bear_strength > bull_strength * 1.5:
            resolution = "bear_dominant"
        elif abs(bull_strength - bear_strength) < 0.3:
            resolution = "balanced_uncertain"
        else:
            resolution = "slight_edge_" + ("bull" if bull_strength > bear_strength else "bear")

        return {
            "bull_strength": round(bull_strength, 4),
            "bear_strength": round(bear_strength, 4),
            "bull_agents": len(bull_votes),
            "bear_agents": len(bear_votes),
            "agreements": list(agreements)[:10],
            "contested_factors": list(contested)[:10],
            "resolution": resolution,
            "bull_unique_factors": list(bull_factor_set - bear_factor_set)[:5],
            "bear_unique_factors": list(bear_factor_set - bull_factor_set)[:5],
        }


# ── Position Sizing ────────────────────────────────────────────────────────


class EnsemblePositionSizer:
    """Determines position size based on ensemble consensus."""

    def __init__(
        self,
        base_size_pct: float = 0.02,
        max_size_pct: float = 0.10,
        min_confidence: float = 0.55,
        kelly_fraction: float = 0.25,
    ) -> None:
        self.base_size_pct = base_size_pct
        self.max_size_pct = max_size_pct
        self.min_confidence = min_confidence
        self.kelly_fraction = kelly_fraction

    def compute_size(
        self,
        confidence: float,
        agreement_ratio: float,
        diversity_score: float,
        regime: str = "",
        historical_accuracy: float = 0.55,
    ) -> dict[str, float]:
        """Compute position size based on ensemble metrics."""
        if confidence < self.min_confidence:
            return {
                "size_pct": 0.0,
                "kelly_pct": 0.0,
                "confidence_adj": confidence,
                "reason": "below_confidence_threshold",
            }

        # Half-Kelly sizing
        # f* = (p * b - q) / b where b = win/loss ratio, p = win prob, q = 1-p
        win_prob = max(0.51, min(0.95, historical_accuracy))
        # Assume 1:1 win/loss for conservative sizing
        kelly_full = win_prob - (1 - win_prob)
        kelly_sized = kelly_full * self.kelly_fraction

        # Scale by confidence
        confidence_factor = (confidence - self.min_confidence) / (1 - self.min_confidence)
        confidence_factor = max(0, min(1, confidence_factor))

        # Scale by agreement
        agreement_factor = agreement_ratio ** 0.5

        # Diversity bonus (more diverse agreement is stronger)
        diversity_factor = 1 + diversity_score * 0.2

        # Regime adjustment
        regime_factor = 1.0
        if regime in ("high_volatility", "transitioning"):
            regime_factor = 0.6
        elif regime == "mean_reverting":
            regime_factor = 1.2
        elif regime in ("trending_up", "trending_down"):
            regime_factor = 0.8

        size_pct = (
            self.base_size_pct *
            confidence_factor *
            agreement_factor *
            diversity_factor *
            regime_factor
        )

        # Cap at Kelly and max
        size_pct = min(size_pct, abs(kelly_sized), self.max_size_pct)
        size_pct = max(0, size_pct)

        # Stop/take-profit based on confidence
        stop_loss = 0.02 / max(confidence, 0.3)
        take_profit = stop_loss * (1.5 + confidence)

        return {
            "size_pct": round(size_pct, 6),
            "kelly_pct": round(kelly_sized, 6),
            "confidence_adj": round(confidence_factor, 4),
            "agreement_adj": round(agreement_factor, 4),
            "regime_adj": round(regime_factor, 4),
            "stop_loss_pct": round(stop_loss, 4),
            "take_profit_pct": round(take_profit, 4),
        }


# ── Main Coordinator ───────────────────────────────────────────────────────


class EnsembleCoordinator:
    """
    Coordinates multi-agent ensemble decision-making.

    Manages the full pipeline: collect votes → detect conflicts →
    aggregate beliefs → synthesize debate → size position → audit.

    Parameters:
        conflict_strategy: How to resolve agent conflicts
        min_agents: Minimum agents required for a decision
        min_confidence: Minimum consensus confidence to act
        enable_audit: Whether to log to decision audit trail
    """

    def __init__(
        self,
        conflict_strategy: str = "confidence_weighted",
        min_agents: int = 3,
        min_confidence: float = 0.55,
        enable_audit: bool = True,
        audit_trail: DecisionAuditTrail | None = None,
    ) -> None:
        self.conflict_strategy = conflict_strategy
        self.min_agents = min_agents
        self.min_confidence = min_confidence
        self.enable_audit = enable_audit

        self._audit = audit_trail or DecisionAuditTrail()
        self._bayesian = BayesianAggregator()
        self._resolver = ConflictResolver()
        self._diversity = DiversityMeasurer()
        self._synthesizer = DebateSynthesizer()
        self._sizer = EnsemblePositionSizer()

        self._reliabilities: dict[str, AgentReliability] = {}
        self._decision_counter: int = 0
        self._decision_history: list[EnsembleDecision] = []

    def process_votes(
        self,
        pair_id: str,
        agent_results: dict[str, AgentResult],
        context: AgentContext | None = None,
        regime: str = "unknown",
    ) -> EnsembleDecision:
        """Process agent results into an ensemble decision.

        This is the main entry point. Takes raw AgentResults from the
        DAG executor and produces a unified EnsembleDecision.
        """
        self._decision_counter += 1
        decision_id = f"E-{self._decision_counter:06d}"

        # Convert AgentResults to vote records
        votes = self._extract_votes(agent_results)

        if len(votes) < self.min_agents:
            logger.warning(
                "insufficient_votes",
                got=len(votes),
                need=self.min_agents,
            )
            return EnsembleDecision(
                decision_id=decision_id,
                pair_id=pair_id,
                consensus_stance="hold",
                consensus_direction="neutral",
                consensus_confidence=0.0,
                recommended_action="hold",
            )

        # Step 1: Detect conflicts
        conflict_info = self._resolver.detect_conflicts(votes)

        # Step 2: Resolve conflicts (simple weighted vote)
        stance, direction, confidence = self._resolver.resolve(
            votes, conflict_info, self.conflict_strategy,
        )

        # Step 3: Bayesian aggregation
        post_long, post_short, info_gain = self._bayesian.aggregate(
            votes, self._reliabilities, regime,
        )

        # Blend Bayesian and voting results
        if direction == "long":
            confidence = 0.6 * confidence + 0.4 * post_long
        elif direction == "short":
            confidence = 0.6 * confidence + 0.4 * post_short

        # Step 4: Diversity analysis
        diversity = self._diversity.compute_diversity(votes)

        # Step 5: Debate synthesis
        debate = self._synthesizer.synthesize(votes)

        # Step 6: Agreement ratio
        majority_direction = direction
        matching = sum(1 for v in votes if v.direction == majority_direction)
        agreement_ratio = matching / len(votes)

        # Step 7: Position sizing
        historical_acc = self._compute_ensemble_accuracy()
        sizing = self._sizer.compute_size(
            confidence=confidence,
            agreement_ratio=agreement_ratio,
            diversity_score=diversity["diversity_score"],
            regime=regime,
            historical_accuracy=historical_acc,
        )

        # Step 8: Determine final action
        if confidence < self.min_confidence or sizing["size_pct"] == 0:
            recommended_action = "hold"
        elif stance == "trade":
            recommended_action = f"enter_{direction}"
        elif stance == "close":
            recommended_action = "close"
        elif stance == "reduce":
            recommended_action = "reduce"
        else:
            recommended_action = "hold"

        # Build decision
        decision = EnsembleDecision(
            decision_id=decision_id,
            pair_id=pair_id,
            votes=votes,
            consensus_stance=stance,
            consensus_direction=direction,
            consensus_confidence=round(confidence, 4),
            agreement_ratio=round(agreement_ratio, 4),
            aggregation_method="weighted_bayesian",
            posterior_long=post_long,
            posterior_short=post_short,
            information_gain=info_gain,
            bull_case_strength=debate["bull_strength"],
            bear_case_strength=debate["bear_strength"],
            debate_resolution=debate["resolution"],
            key_agreements=debate["agreements"],
            key_disagreements=debate.get("contested_factors", []),
            diversity_score=diversity["diversity_score"],
            effective_ensemble_size=diversity["effective_size"],
            recommended_action=recommended_action,
            recommended_size_pct=sizing["size_pct"],
            stop_loss_pct=sizing.get("stop_loss_pct", 0.02),
            take_profit_pct=sizing.get("take_profit_pct", 0.04),
            total_latency_ms=sum(v.latency_ms for v in votes),
            total_cost_usd=sum(v.cost_usd for v in votes),
        )

        # Step 9: Audit trail
        if self.enable_audit:
            self._record_audit(decision, context, regime)

        self._decision_history.append(decision)
        if len(self._decision_history) > 2000:
            self._decision_history = self._decision_history[-1000:]

        logger.info(
            "ensemble_decision",
            decision_id=decision_id,
            pair=pair_id,
            action=recommended_action,
            confidence=round(confidence, 3),
            agreement=round(agreement_ratio, 3),
            diversity=round(diversity["diversity_score"], 3),
            votes=len(votes),
        )

        return decision

    def record_outcome(
        self,
        decision_id: str,
        pnl: float,
        correct: bool | None = None,
        regime: str = "",
    ) -> None:
        """Record the outcome of a decision to update agent reliabilities."""
        decision = None
        for d in reversed(self._decision_history):
            if d.decision_id == decision_id:
                decision = d
                break

        if not decision:
            return

        is_correct = correct if correct is not None else (pnl > 0)

        # Update each agent's reliability
        for vote in decision.votes:
            if vote.agent_id not in self._reliabilities:
                self._reliabilities[vote.agent_id] = AgentReliability(
                    agent_id=vote.agent_id,
                )

            # An agent is "correct" if it agreed with the consensus on a correct decision
            # or disagreed on an incorrect one
            agreed_with_consensus = vote.direction == decision.consensus_direction
            agent_correct = (agreed_with_consensus and is_correct) or (
                not agreed_with_consensus and not is_correct
            )
            self._reliabilities[vote.agent_id].update(
                correct=agent_correct,
                confidence=vote.confidence,
                regime=regime,
            )

        # Record in audit trail
        if self.enable_audit:
            self._audit.record_outcome(decision_id, pnl, is_correct)

    def _extract_votes(self, agent_results: dict[str, AgentResult]) -> list[AgentVoteRecord]:
        """Convert AgentResults to AgentVoteRecords."""
        votes = []
        for name, result in agent_results.items():
            if result.error:
                continue

            # Determine direction from stance and data
            direction = result.data.get("direction", "neutral")
            if direction == "neutral" and result.stance == "trade":
                # Infer from z-score if available
                z = result.data.get("z_score", 0)
                direction = "short" if z > 0 else "long" if z < 0 else "neutral"

            vote = AgentVoteRecord(
                agent_id=name,
                agent_role=result.data.get("role", name),
                stance=result.stance,
                direction=direction,
                confidence=result.confidence,
                reasoning=result.reasoning,
                key_factors=result.data.get("key_factors", []),
                dissenting_factors=result.data.get("dissenting_factors", []),
                latency_ms=result.latency_ms,
                cost_usd=result.cost_usd,
            )
            votes.append(vote)

        return votes

    def _record_audit(
        self,
        decision: EnsembleDecision,
        context: AgentContext | None,
        regime: str,
    ) -> None:
        """Record to the audit trail."""
        market_ctx = {}
        z_score = 0.0
        spread = 0.0
        if context:
            market_ctx = {
                "pair": context.pair,
                "price_a": context.price_a,
                "price_b": context.price_b,
                "funding_a": context.funding_rate_a,
                "funding_b": context.funding_rate_b,
            }
            z_score = context.z_score
            spread = context.spread_value

        record = self._audit.create_decision(
            pair_id=decision.pair_id,
            decision_type="ensemble_entry" if "enter" in decision.recommended_action else "ensemble_hold",
            market_context=market_ctx,
            z_score=z_score,
            regime=regime,
            spread_value=spread,
        )

        # Add each agent's reasoning chain
        for vote in decision.votes:
            self._audit.add_agent_reasoning(
                decision_id=record.decision_id,
                agent_id=vote.agent_id,
                agent_role=vote.agent_role,
                reasoning_steps=[vote.reasoning[:500]],
                verdict=f"{vote.stance}_{vote.direction}",
                confidence=vote.confidence,
                key_factors=vote.key_factors,
                dissenting_factors=vote.dissenting_factors,
                latency_ms=vote.latency_ms,
                cost_usd=vote.cost_usd,
            )

        self._audit.record_consensus(
            decision_id=record.decision_id,
            consensus_verdict=decision.recommended_action,
            consensus_confidence=decision.consensus_confidence,
            consensus_method=decision.aggregation_method,
        )

        self._audit.finalize_decision(
            decision_id=record.decision_id,
            final_action=decision.recommended_action,
            action_parameters={
                "size_pct": decision.recommended_size_pct,
                "stop_loss_pct": decision.stop_loss_pct,
                "take_profit_pct": decision.take_profit_pct,
            },
        )

    def _compute_ensemble_accuracy(self) -> float:
        """Compute overall ensemble accuracy from history."""
        if not self._reliabilities:
            return 0.55

        total = sum(r.total_votes for r in self._reliabilities.values())
        correct = sum(r.correct_votes for r in self._reliabilities.values())

        if total < 10:
            return 0.55

        return max(0.51, correct / total)

    # ── Analysis ────────────────────────────────────────────────────────

    def agent_rankings(self) -> list[dict[str, Any]]:
        """Rank agents by reliability."""
        rankings = sorted(
            self._reliabilities.values(),
            key=lambda r: r.weight,
            reverse=True,
        )
        return [r.to_dict() for r in rankings]

    def consensus_analysis(self) -> dict[str, Any]:
        """Analyze historical consensus patterns."""
        if not self._decision_history:
            return {}

        actions = defaultdict(int)
        confidences = []
        agreements = []
        diversities = []

        for d in self._decision_history:
            actions[d.recommended_action] += 1
            confidences.append(d.consensus_confidence)
            agreements.append(d.agreement_ratio)
            diversities.append(d.diversity_score)

        return {
            "total_decisions": len(self._decision_history),
            "action_distribution": dict(actions),
            "avg_confidence": round(float(np.mean(confidences)), 4),
            "avg_agreement": round(float(np.mean(agreements)), 4),
            "avg_diversity": round(float(np.mean(diversities)), 4),
            "confidence_std": round(float(np.std(confidences)), 4),
        }

    def calibration_report(self) -> dict[str, Any]:
        """Report on ensemble calibration."""
        return {
            "agent_reliabilities": {
                aid: r.to_dict() for aid, r in self._reliabilities.items()
            },
            "ensemble_accuracy": round(self._compute_ensemble_accuracy(), 4),
            "total_tracked": sum(r.total_votes for r in self._reliabilities.values()),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "total_decisions": len(self._decision_history),
            "agents_tracked": len(self._reliabilities),
            "ensemble_accuracy": round(self._compute_ensemble_accuracy(), 4),
            "consensus": self.consensus_analysis(),
            "audit_summary": self._audit.summary(),
        }
