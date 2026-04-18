"""Comprehensive test suite for agent system modules.

Tests for:
- Agent memory (episodic, semantic, procedural)
- Decision audit trail
- Ensemble coordinator (voting, Bayesian aggregation, conflict resolution)
"""

from __future__ import annotations

import math
import time
from unittest.mock import MagicMock

import numpy as np
import pytest


# ── Agent Memory Tests ─────────────────────────────────────────────────────


class TestMemoryEntry:
    """Tests for MemoryEntry dataclass."""

    def _make_entry(self, **kwargs):
        from nexus.agents.agent_memory import MemoryEntry
        defaults = {
            "memory_id": "test:M000001",
            "memory_type": "episodic",
            "content": "Test trade on BTC: profitable",
            "importance": 0.7,
        }
        defaults.update(kwargs)
        return MemoryEntry(**defaults)

    def test_creation(self):
        entry = self._make_entry()
        assert entry.memory_id == "test:M000001"
        assert entry.created_at > 0

    def test_age_days(self):
        entry = self._make_entry()
        assert entry.age_days >= 0
        assert entry.age_days < 1  # Just created

    def test_current_strength(self):
        entry = self._make_entry(importance=0.8)
        strength = entry.current_strength
        assert 0 < strength <= 1.5  # base * decay + access_boost

    def test_strength_increases_with_access(self):
        entry = self._make_entry(importance=0.5)
        s1 = entry.current_strength
        entry.access_count = 10
        s2 = entry.current_strength
        assert s2 > s1

    def test_to_dict(self):
        entry = self._make_entry()
        d = entry.to_dict()
        assert "memory_id" in d
        assert "type" in d
        assert "strength" in d


class TestAgentMemory:
    """Tests for AgentMemory class."""

    def _make_memory(self, **kwargs):
        from nexus.agents.agent_memory import AgentMemory
        defaults = {
            "agent_id": "test_agent",
            "max_memories": 100,
        }
        defaults.update(kwargs)
        return AgentMemory(**defaults)

    def test_store_and_recall(self):
        mem = self._make_memory()
        mid = mem.store("BTC trade was profitable", tags=["BTC", "profitable"])

        assert mid is not None
        results = mem.recall("BTC trade", top_k=1)
        assert len(results) >= 1

    def test_store_trade_outcome(self):
        mem = self._make_memory()
        mid = mem.store_trade_outcome(
            pair_id="BTC-ETH",
            action="enter_long",
            pnl=150.0,
            reasoning="Z-score was -2.5",
            market_context={"regime": "mean_reverting"},
        )
        assert mid is not None
        assert "BTC-ETH" in mid or mid.startswith("test_agent")

    def test_store_pattern(self):
        mem = self._make_memory()
        mid = mem.store_pattern(
            pattern="BTC-ETH spread mean-reverts within 20 bars",
            confidence=0.85,
            supporting_evidence=50,
            tags=["BTC-ETH", "mean_reversion"],
        )
        assert mid is not None

    def test_store_strategy_insight(self):
        mem = self._make_memory()
        mid = mem.store_strategy_insight(
            insight="Reduce position size in high vol regimes",
            strategy="stat_arb",
            effectiveness=0.75,
        )
        assert mid is not None

    def test_recall_by_pair(self):
        mem = self._make_memory()
        mem.store_trade_outcome("BTC-ETH", "enter_long", 100, "test", {})
        mem.store_trade_outcome("BTC-ETH", "exit", -50, "test", {})
        mem.store_trade_outcome("SOL-AVAX", "enter_short", 75, "test", {})

        results = mem.recall_by_pair("BTC-ETH", top_k=5)
        assert len(results) >= 1

    def test_recall_by_tag(self):
        mem = self._make_memory()
        mem.store("test memory", tags=["important"])
        results = mem.recall_by_tag("important")
        assert len(results) >= 1

    def test_working_context(self):
        mem = self._make_memory()
        for i in range(5):
            mem.store(f"memory {i}")
        wc = mem.working_context()
        assert len(wc) == 5

    def test_format_for_prompt(self):
        mem = self._make_memory()
        mem.store("BTC was profitable today")
        mem.store("ETH spread widened")

        results = mem.recall("BTC ETH", top_k=5)
        formatted = mem.format_for_prompt(results)
        assert "memories" in formatted.lower() or "memory" in formatted.lower()

    def test_consolidation(self):
        mem = self._make_memory()
        for i in range(30):
            mem.store(f"memory {i}", importance=0.01 if i < 10 else 0.5)

        result = mem.consolidate()
        assert "pruned" in result
        assert "total_memories" in result

    def test_max_memories_pruning(self):
        mem = self._make_memory(max_memories=20)
        for i in range(30):
            mem.store(f"memory {i}", importance=0.3)

        assert len(mem._memories) <= 20

    def test_embedding_computation(self):
        mem = self._make_memory()
        emb = mem._compute_embedding("test embedding computation")
        assert len(emb) == 64
        # Should be normalized
        norm = math.sqrt(sum(x * x for x in emb))
        assert abs(norm - 1.0) < 0.01

    def test_cosine_similarity(self):
        mem = self._make_memory()
        a = mem._compute_embedding("bitcoin trading profit")
        b = mem._compute_embedding("bitcoin trading profit")
        c = mem._compute_embedding("completely unrelated text about weather")

        sim_same = mem._cosine_similarity(a, b)
        sim_diff = mem._cosine_similarity(a, c)

        assert sim_same > sim_diff  # Same text should be more similar

    def test_stats(self):
        mem = self._make_memory()
        mem.store("test memory", memory_type="episodic")
        stats = mem.stats()
        assert stats["total_memories"] == 1
        assert stats["agent_id"] == "test_agent"


# ── Decision Audit Trail Tests ────────────────────────────────────────────


class TestChainOfThought:
    """Tests for ChainOfThought dataclass."""

    def test_creation(self):
        from nexus.agents.decision_audit import ChainOfThought
        cot = ChainOfThought(
            agent_id="bull_analyst",
            agent_role="bull_analyst",
            reasoning_steps=["Step 1: Checked z-score", "Step 2: Analyzed regime"],
            verdict="enter_long",
            confidence=0.8,
            key_factors=["z_score < -2", "mean_reverting_regime"],
            dissenting_factors=["high_volatility"],
        )
        assert cot.confidence == 0.8
        assert len(cot.reasoning_steps) == 2

    def test_to_dict(self):
        from nexus.agents.decision_audit import ChainOfThought
        cot = ChainOfThought(
            agent_id="test",
            agent_role="test",
            reasoning_steps=["step1"],
            verdict="hold",
            confidence=0.5,
            key_factors=[],
            dissenting_factors=[],
        )
        d = cot.to_dict()
        assert "agent" in d
        assert "confidence" in d


class TestDecisionRecord:
    """Tests for DecisionRecord."""

    def _make_record(self):
        from nexus.agents.decision_audit import DecisionRecord
        return DecisionRecord(
            decision_id="D-000001",
            pair_id="BTC-ETH",
            decision_type="entry",
            z_score=-2.5,
            regime="mean_reverting",
        )

    def test_creation(self):
        record = self._make_record()
        assert record.decision_id == "D-000001"
        assert record.timestamp > 0

    def test_record_outcome(self):
        record = self._make_record()
        record.consensus_confidence = 0.8
        record.record_outcome(pnl=150.0)

        assert record.outcome_pnl == 150.0
        assert record.outcome_correct is True
        assert record.outcome_ts > 0

    def test_quality_score(self):
        from nexus.agents.decision_audit import DecisionRecord, ChainOfThought

        record = self._make_record()
        record.agent_chains = [
            ChainOfThought("a1", "bull", ["step"], "enter_long", 0.8, [], []),
            ChainOfThought("a2", "bear", ["step"], "enter_long", 0.7, [], []),
        ]
        record.agreement_ratio = 1.0
        record.risk_approved = True
        record.consensus_confidence = 0.8

        record.record_outcome(pnl=100.0)

        assert record.decision_quality_score is not None
        assert 0 <= record.decision_quality_score <= 100

    def test_to_dict(self):
        record = self._make_record()
        d = record.to_dict()
        assert "decision_id" in d
        assert "pair_id" in d

    def test_to_detailed_dict(self):
        record = self._make_record()
        d = record.to_detailed_dict()
        assert "market_context" in d
        assert "agent_chains" in d


class TestDecisionAuditTrail:
    """Tests for DecisionAuditTrail."""

    def _make_trail(self):
        from nexus.agents.decision_audit import DecisionAuditTrail
        return DecisionAuditTrail(max_records=100)

    def test_create_decision(self):
        trail = self._make_trail()
        record = trail.create_decision(
            pair_id="BTC-ETH",
            decision_type="entry",
            market_context={"price": 50000},
            z_score=-2.0,
        )
        assert record.decision_id.startswith("D-")

    def test_full_lifecycle(self):
        trail = self._make_trail()

        # Create
        record = trail.create_decision("BTC-ETH", "entry", {})

        # Add reasoning
        trail.add_agent_reasoning(
            record.decision_id,
            "bull", "bull_analyst",
            ["Analyzed spread"], "enter_long", 0.8,
        )
        trail.add_agent_reasoning(
            record.decision_id,
            "bear", "bear_analyst",
            ["Checked risk"], "hold", 0.4,
        )

        # Consensus
        trail.record_consensus(record.decision_id, "enter_long", 0.7)

        # Risk check
        trail.record_risk_check(record.decision_id, True, {"max_drawdown": "ok"})

        # Finalize
        trail.finalize_decision(record.decision_id, "enter_long", {"size": 0.02})

        # Outcome
        trail.record_outcome(record.decision_id, pnl=100.0)

        # Verify
        assert record.final_action == "enter_long"
        assert record.outcome_pnl == 100.0
        assert len(record.agent_chains) == 2

    def test_agent_accuracy(self):
        trail = self._make_trail()

        for i in range(10):
            rec = trail.create_decision("BTC-ETH", "entry", {})
            trail.add_agent_reasoning(rec.decision_id, "bull", "bull", ["step"], "enter_long", 0.8)
            trail.record_consensus(rec.decision_id, "enter_long", 0.7)
            trail.finalize_decision(rec.decision_id, "enter_long")
            trail.record_outcome(rec.decision_id, pnl=50.0 if i < 7 else -30.0)

        accuracy = trail.agent_accuracy()
        assert "bull" in accuracy

    def test_consensus_quality(self):
        trail = self._make_trail()

        for i in range(20):
            rec = trail.create_decision("BTC-ETH", "entry", {})
            trail.record_consensus(rec.decision_id, "enter_long", 0.6 + i * 0.01)
            trail.finalize_decision(rec.decision_id, "enter_long")
            trail.record_outcome(rec.decision_id, pnl=10.0 if i % 3 != 0 else -5.0)

        quality = trail.consensus_quality()
        assert "overall_accuracy" in quality

    def test_decision_by_regime(self):
        trail = self._make_trail()
        for regime in ["mean_reverting", "trending_up", "high_volatility"]:
            rec = trail.create_decision("BTC-ETH", "entry", {}, regime=regime)
            trail.record_outcome(rec.decision_id, pnl=10.0)

        by_regime = trail.decision_by_regime()
        assert len(by_regime) >= 3

    def test_cost_analysis(self):
        trail = self._make_trail()
        rec = trail.create_decision("BTC-ETH", "entry", {})
        trail.add_agent_reasoning(
            rec.decision_id, "bull", "bull", ["step"], "enter_long", 0.8,
            model_used="claude-sonnet", latency_ms=500, token_count=2000, cost_usd=0.003,
        )
        costs = trail.cost_analysis()
        assert costs["total_cost_usd"] > 0

    def test_summary(self):
        trail = self._make_trail()
        trail.create_decision("BTC-ETH", "entry", {})
        summary = trail.summary()
        assert summary["total_decisions"] == 1

    def test_recent_decisions(self):
        trail = self._make_trail()
        for i in range(5):
            trail.create_decision(f"PAIR-{i}", "entry", {})
        recent = trail.recent_decisions(3)
        assert len(recent) == 3

    def test_export_json(self, tmp_path):
        trail = self._make_trail()
        trail.create_decision("BTC-ETH", "entry", {})
        filepath = trail.export_json(tmp_path / "audit.json")
        assert filepath.exists()


# ── Ensemble Coordinator Tests ─────────────────────────────────────────────


class TestConflictResolver:
    """Tests for ConflictResolver."""

    def _make_votes(self, directions, confidences=None):
        from nexus.agents.ensemble_coordinator import AgentVoteRecord

        if confidences is None:
            confidences = [0.7] * len(directions)

        votes = []
        for i, (d, c) in enumerate(zip(directions, confidences)):
            votes.append(AgentVoteRecord(
                agent_id=f"agent_{i}",
                agent_role=f"role_{i}",
                stance="trade" if d != "neutral" else "hold",
                direction=d,
                confidence=c,
                reasoning=f"Reasoning {i}",
                key_factors=[f"factor_{i}"],
                dissenting_factors=[],
                latency_ms=100,
                cost_usd=0.001,
            ))
        return votes

    def test_no_conflict(self):
        from nexus.agents.ensemble_coordinator import ConflictResolver

        votes = self._make_votes(["long", "long", "long"])
        info = ConflictResolver.detect_conflicts(votes)
        assert not info["has_conflict"]

    def test_directional_split(self):
        from nexus.agents.ensemble_coordinator import ConflictResolver

        votes = self._make_votes(["long", "short", "long", "short"])
        info = ConflictResolver.detect_conflicts(votes)
        assert info["has_conflict"]
        assert info["conflict_type"] == "directional_split"

    def test_resolve_confidence_weighted(self):
        from nexus.agents.ensemble_coordinator import ConflictResolver

        votes = self._make_votes(["long", "long", "short"], [0.9, 0.8, 0.3])
        info = ConflictResolver.detect_conflicts(votes)

        stance, direction, confidence = ConflictResolver.resolve(votes, info)
        assert direction == "long"

    def test_resolve_risk_averse(self):
        from nexus.agents.ensemble_coordinator import ConflictResolver

        votes = self._make_votes(["long", "short", "long", "short"], [0.7, 0.7, 0.6, 0.6])
        info = ConflictResolver.detect_conflicts(votes)

        stance, direction, confidence = ConflictResolver.resolve(votes, info, "risk_averse")
        assert stance == "hold"


class TestBayesianAggregator:
    """Tests for BayesianAggregator."""

    def test_uniform_prior(self):
        from nexus.agents.ensemble_coordinator import BayesianAggregator, AgentVoteRecord

        agg = BayesianAggregator()
        votes = [
            AgentVoteRecord("a1", "bull", "trade", "long", 0.8, "", [], [], 0, 0),
            AgentVoteRecord("a2", "bear", "hold", "neutral", 0.5, "", [], [], 0, 0),
        ]

        post_long, post_short, info_gain = agg.aggregate(votes, {})
        assert post_long + post_short == pytest.approx(1.0, abs=0.01)

    def test_strong_consensus_shifts_posterior(self):
        from nexus.agents.ensemble_coordinator import BayesianAggregator, AgentVoteRecord

        agg = BayesianAggregator()
        votes = [
            AgentVoteRecord("a1", "bull", "trade", "long", 0.9, "", [], [], 0, 0),
            AgentVoteRecord("a2", "bull", "trade", "long", 0.85, "", [], [], 0, 0),
            AgentVoteRecord("a3", "risk", "trade", "long", 0.7, "", [], [], 0, 0),
        ]

        post_long, post_short, info_gain = agg.aggregate(votes, {})
        assert post_long > 0.6


class TestDiversityMeasurer:
    """Tests for DiversityMeasurer."""

    def test_no_diversity(self):
        from nexus.agents.ensemble_coordinator import DiversityMeasurer, AgentVoteRecord

        votes = [
            AgentVoteRecord("a1", "bull", "trade", "long", 0.8, "", ["z_score"], [], 0, 0),
            AgentVoteRecord("a2", "bull", "trade", "long", 0.8, "", ["z_score"], [], 0, 0),
        ]
        diversity = DiversityMeasurer.compute_diversity(votes)
        assert diversity["diversity_score"] < 0.5  # Low diversity

    def test_high_diversity(self):
        from nexus.agents.ensemble_coordinator import DiversityMeasurer, AgentVoteRecord

        votes = [
            AgentVoteRecord("a1", "bull", "trade", "long", 0.9, "", ["z_score"], [], 0, 0),
            AgentVoteRecord("a2", "bear", "hold", "short", 0.3, "", ["funding"], [], 0, 0),
            AgentVoteRecord("a3", "risk", "trade", "neutral", 0.5, "", ["volatility"], [], 0, 0),
        ]
        diversity = DiversityMeasurer.compute_diversity(votes)
        assert diversity["diversity_score"] > 0.2


class TestEnsembleCoordinator:
    """Tests for the main EnsembleCoordinator."""

    def _make_coordinator(self):
        from nexus.agents.ensemble_coordinator import EnsembleCoordinator
        return EnsembleCoordinator(min_agents=2, min_confidence=0.5)

    def _make_agent_results(self, stances_and_directions):
        from nexus.agents.agent_base import AgentResult

        results = {}
        for i, (stance, direction, conf) in enumerate(stances_and_directions):
            results[f"agent_{i}"] = AgentResult(
                agent_name=f"agent_{i}",
                stance=stance,
                confidence=conf,
                reasoning=f"Agent {i} reasoning",
                data={
                    "direction": direction,
                    "key_factors": [f"factor_{i}"],
                    "dissenting_factors": [],
                },
            )
        return results

    def test_basic_consensus(self):
        coord = self._make_coordinator()
        results = self._make_agent_results([
            ("trade", "long", 0.8),
            ("trade", "long", 0.7),
            ("trade", "long", 0.6),
        ])

        decision = coord.process_votes("BTC-ETH", results)
        assert decision.consensus_direction == "long"
        assert decision.consensus_confidence > 0.5
        assert "enter" in decision.recommended_action

    def test_conflicting_votes(self):
        coord = self._make_coordinator()
        results = self._make_agent_results([
            ("trade", "long", 0.8),
            ("trade", "short", 0.7),
            ("hold", "neutral", 0.5),
        ])

        decision = coord.process_votes("BTC-ETH", results)
        assert decision is not None
        assert decision.agreement_ratio < 1.0

    def test_insufficient_agents(self):
        coord = self._make_coordinator()
        results = self._make_agent_results([
            ("trade", "long", 0.8),
        ])

        decision = coord.process_votes("BTC-ETH", results)
        assert decision.recommended_action == "hold"

    def test_record_outcome(self):
        coord = self._make_coordinator()
        results = self._make_agent_results([
            ("trade", "long", 0.8),
            ("trade", "long", 0.7),
        ])

        decision = coord.process_votes("BTC-ETH", results)
        coord.record_outcome(decision.decision_id, pnl=100.0)

        rankings = coord.agent_rankings()
        assert len(rankings) >= 1

    def test_agent_rankings(self):
        coord = self._make_coordinator()

        for _ in range(5):
            results = self._make_agent_results([
                ("trade", "long", 0.8),
                ("trade", "long", 0.7),
                ("hold", "neutral", 0.3),
            ])
            decision = coord.process_votes("BTC-ETH", results)
            coord.record_outcome(decision.decision_id, pnl=50.0)

        rankings = coord.agent_rankings()
        assert len(rankings) > 0

    def test_consensus_analysis(self):
        coord = self._make_coordinator()
        for _ in range(3):
            results = self._make_agent_results([
                ("trade", "long", 0.8),
                ("trade", "long", 0.7),
            ])
            coord.process_votes("BTC-ETH", results)

        analysis = coord.consensus_analysis()
        assert analysis["total_decisions"] == 3

    def test_calibration_report(self):
        coord = self._make_coordinator()
        report = coord.calibration_report()
        assert "ensemble_accuracy" in report

    def test_summary(self):
        coord = self._make_coordinator()
        summary = coord.summary()
        assert "total_decisions" in summary


# ── Ensemble Position Sizer Tests ─────────────────────────────────────────


class TestEnsemblePositionSizer:
    """Tests for EnsemblePositionSizer."""

    def _make_sizer(self):
        from nexus.agents.ensemble_coordinator import EnsemblePositionSizer
        return EnsemblePositionSizer(
            base_size_pct=0.02,
            max_size_pct=0.10,
            min_confidence=0.55,
        )

    def test_below_confidence_threshold(self):
        sizer = self._make_sizer()
        result = sizer.compute_size(confidence=0.3, agreement_ratio=1.0, diversity_score=0.5)
        assert result["size_pct"] == 0.0

    def test_high_confidence_sizing(self):
        sizer = self._make_sizer()
        result = sizer.compute_size(
            confidence=0.9,
            agreement_ratio=0.9,
            diversity_score=0.5,
            historical_accuracy=0.6,
        )
        assert result["size_pct"] > 0

    def test_regime_adjustment(self):
        sizer = self._make_sizer()
        normal = sizer.compute_size(confidence=0.8, agreement_ratio=0.8, diversity_score=0.5, regime="mean_reverting")
        volatile = sizer.compute_size(confidence=0.8, agreement_ratio=0.8, diversity_score=0.5, regime="high_volatility")
        assert normal["size_pct"] > volatile["size_pct"]

    def test_max_size_cap(self):
        sizer = self._make_sizer()
        result = sizer.compute_size(
            confidence=1.0,
            agreement_ratio=1.0,
            diversity_score=1.0,
            historical_accuracy=0.95,
        )
        assert result["size_pct"] <= 0.10
