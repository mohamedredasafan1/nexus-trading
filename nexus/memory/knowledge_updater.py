"""Knowledge updater — daily LightRAG graph maintenance and market entity ingestion.

Responsible for:
- Extracting entities from market events (pairs, regimes, patterns, anomalies)
- Maintaining causal relationship graphs between market entities
- Daily knowledge graph refresh (correlation updates, pair lifecycle)
- Knowledge decay: downweight stale relationships, prune dead entities
- Batch ingestion from research/sentiment agents

Reference: GRIT-Lab/LightRAG, market knowledge graph patterns
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


# ── Entity Types ──────────────────────────────────────────────────────────────

ENTITY_TYPES = {
    "pair": "Cointegrated trading pair",
    "asset": "Individual crypto asset",
    "regime": "Market regime state",
    "pattern": "Recognized market pattern",
    "event": "Market event or anomaly",
    "strategy": "Trading strategy or variant",
    "indicator": "Technical/statistical indicator",
}

RELATIONSHIP_TYPES = {
    "cointegrated_with": "Statistical cointegration relationship",
    "correlated_with": "Price correlation",
    "causes": "Causal relationship (e.g., BTC drop causes altcoin regime shift)",
    "precedes": "Temporal ordering (pattern A precedes pattern B)",
    "conflicts_with": "Contradicting signals",
    "amplifies": "Reinforcing effect",
    "belongs_to": "Category membership",
    "triggers": "Event triggers regime/pattern change",
    "invalidates": "One entity invalidates another",
}


@dataclass(slots=True)
class KnowledgeEntity:
    """A node in the knowledge graph."""
    entity_id: str
    entity_type: str
    name: str
    attributes: dict[str, Any] = field(default_factory=dict)
    ts_created: float = 0.0
    ts_updated: float = 0.0
    confidence: float = 1.0
    access_count: int = 0
    decay_rate: float = 0.01  # per day

    def __post_init__(self) -> None:
        now = time.time()
        if self.ts_created == 0.0:
            self.ts_created = now
        if self.ts_updated == 0.0:
            self.ts_updated = now

    @property
    def age_days(self) -> float:
        return (time.time() - self.ts_updated) / 86400

    @property
    def effective_confidence(self) -> float:
        """Confidence with time decay applied."""
        decay = max(0.0, 1.0 - self.decay_rate * self.age_days)
        return self.confidence * decay

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.entity_id,
            "type": self.entity_type,
            "name": self.name,
            "confidence": round(self.effective_confidence, 4),
            "age_days": round(self.age_days, 1),
            "access_count": self.access_count,
            "attributes": self.attributes,
        }


@dataclass(slots=True)
class KnowledgeRelationship:
    """An edge in the knowledge graph."""
    source_id: str
    target_id: str
    relation_type: str
    weight: float = 1.0
    evidence: str = ""
    ts_created: float = 0.0
    ts_updated: float = 0.0
    observation_count: int = 1

    def __post_init__(self) -> None:
        now = time.time()
        if self.ts_created == 0.0:
            self.ts_created = now
        if self.ts_updated == 0.0:
            self.ts_updated = now

    @property
    def age_days(self) -> float:
        return (time.time() - self.ts_updated) / 86400

    @property
    def effective_weight(self) -> float:
        decay = max(0.0, 1.0 - 0.02 * self.age_days)
        return self.weight * decay * min(self.observation_count / 3, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source_id,
            "target": self.target_id,
            "type": self.relation_type,
            "weight": round(self.effective_weight, 4),
            "observations": self.observation_count,
            "age_days": round(self.age_days, 1),
        }


class LocalKnowledgeGraph:
    """
    In-memory knowledge graph with entity/relationship management.
    Serves as fallback when LightRAG is not available, and as a
    caching layer in front of LightRAG when it is.
    """

    def __init__(self) -> None:
        self._entities: dict[str, KnowledgeEntity] = {}
        self._relationships: list[KnowledgeRelationship] = []
        self._entity_index: dict[str, set[str]] = {}  # type → entity_ids

    def add_entity(
        self,
        entity_id: str,
        entity_type: str,
        name: str,
        attributes: dict[str, Any] | None = None,
        confidence: float = 1.0,
    ) -> KnowledgeEntity:
        """Add or update an entity."""
        if entity_id in self._entities:
            existing = self._entities[entity_id]
            existing.attributes.update(attributes or {})
            existing.ts_updated = time.time()
            existing.confidence = max(existing.confidence, confidence)
            existing.access_count += 1
            return existing

        entity = KnowledgeEntity(
            entity_id=entity_id,
            entity_type=entity_type,
            name=name,
            attributes=attributes or {},
            confidence=confidence,
        )
        self._entities[entity_id] = entity

        if entity_type not in self._entity_index:
            self._entity_index[entity_type] = set()
        self._entity_index[entity_type].add(entity_id)

        return entity

    def add_relationship(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        weight: float = 1.0,
        evidence: str = "",
    ) -> KnowledgeRelationship:
        """Add or strengthen a relationship."""
        # Check if relationship already exists
        for rel in self._relationships:
            if (
                rel.source_id == source_id
                and rel.target_id == target_id
                and rel.relation_type == relation_type
            ):
                rel.observation_count += 1
                rel.weight = (rel.weight + weight) / 2  # running average
                rel.ts_updated = time.time()
                if evidence:
                    rel.evidence = evidence
                return rel

        rel = KnowledgeRelationship(
            source_id=source_id,
            target_id=target_id,
            relation_type=relation_type,
            weight=weight,
            evidence=evidence,
        )
        self._relationships.append(rel)
        return rel

    def get_entity(self, entity_id: str) -> KnowledgeEntity | None:
        entity = self._entities.get(entity_id)
        if entity:
            entity.access_count += 1
        return entity

    def get_related(
        self, entity_id: str, relation_type: str | None = None
    ) -> list[tuple[KnowledgeRelationship, KnowledgeEntity | None]]:
        """Get all entities related to the given entity."""
        results = []
        for rel in self._relationships:
            if rel.source_id == entity_id:
                if relation_type and rel.relation_type != relation_type:
                    continue
                target = self._entities.get(rel.target_id)
                results.append((rel, target))
            elif rel.target_id == entity_id:
                if relation_type and rel.relation_type != relation_type:
                    continue
                source = self._entities.get(rel.source_id)
                results.append((rel, source))
        results.sort(key=lambda x: x[0].effective_weight, reverse=True)
        return results

    def get_entities_by_type(self, entity_type: str) -> list[KnowledgeEntity]:
        ids = self._entity_index.get(entity_type, set())
        return [self._entities[eid] for eid in ids if eid in self._entities]

    def query_by_text(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Simple keyword-based entity search (LightRAG-compatible interface)."""
        query_lower = query.lower()
        scored: list[tuple[float, KnowledgeEntity]] = []

        for entity in self._entities.values():
            score = 0.0
            name_lower = entity.name.lower()
            if query_lower in name_lower:
                score += 2.0
            for word in query_lower.split():
                if word in name_lower:
                    score += 0.5
                for val in entity.attributes.values():
                    if isinstance(val, str) and word in val.lower():
                        score += 0.2
            if score > 0:
                score *= entity.effective_confidence
                scored.append((score, entity))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [e.to_dict() for _, e in scored[:limit]]

    def prune_decayed(self, min_confidence: float = 0.1) -> int:
        """Remove entities whose effective confidence has decayed below threshold."""
        to_remove = [
            eid for eid, e in self._entities.items()
            if e.effective_confidence < min_confidence
        ]
        for eid in to_remove:
            entity = self._entities.pop(eid)
            type_set = self._entity_index.get(entity.entity_type)
            if type_set:
                type_set.discard(eid)
        # Remove orphaned relationships
        valid_ids = set(self._entities.keys())
        before = len(self._relationships)
        self._relationships = [
            r for r in self._relationships
            if r.source_id in valid_ids and r.target_id in valid_ids
        ]
        pruned_rels = before - len(self._relationships)

        if to_remove:
            logger.info(
                "knowledge_pruned",
                entities=len(to_remove),
                relationships=pruned_rels,
            )
        return len(to_remove)

    def stats(self) -> dict[str, Any]:
        type_counts = {t: len(ids) for t, ids in self._entity_index.items() if ids}
        return {
            "total_entities": len(self._entities),
            "total_relationships": len(self._relationships),
            "entity_types": type_counts,
            "avg_confidence": round(
                sum(e.effective_confidence for e in self._entities.values())
                / max(len(self._entities), 1),
                3,
            ),
        }


class KnowledgeUpdater:
    """
    Daily knowledge graph maintenance and market entity ingestion.

    Runs as a scheduled task to:
    1. Ingest new market events from the day's trading
    2. Update pair relationship strengths from latest cointegration data
    3. Decay stale knowledge
    4. Extract patterns from agent reasoning traces
    5. Push updates to LightRAG (if available)
    """

    def __init__(self, lightrag_client: Any = None) -> None:
        self._graph = LocalKnowledgeGraph()
        self._lightrag = lightrag_client
        self._last_update_ts: float = 0.0
        self._update_count: int = 0

    @property
    def graph(self) -> LocalKnowledgeGraph:
        return self._graph

    # ── Entity Ingestion ──────────────────────────────────────────────────────

    def ingest_pair(
        self,
        symbol_a: str,
        symbol_b: str,
        cointegration_pvalue: float,
        correlation: float,
        half_life: float,
        hurst: float,
    ) -> None:
        """Ingest or update a trading pair and its components."""
        pair_id = f"{symbol_a}-{symbol_b}"

        # Asset entities
        self._graph.add_entity(
            entity_id=f"asset:{symbol_a}",
            entity_type="asset",
            name=symbol_a,
            attributes={"symbol": symbol_a},
        )
        self._graph.add_entity(
            entity_id=f"asset:{symbol_b}",
            entity_type="asset",
            name=symbol_b,
            attributes={"symbol": symbol_b},
        )

        # Pair entity
        self._graph.add_entity(
            entity_id=f"pair:{pair_id}",
            entity_type="pair",
            name=pair_id,
            attributes={
                "cointegration_pvalue": cointegration_pvalue,
                "correlation": correlation,
                "half_life": half_life,
                "hurst": hurst,
            },
            confidence=1.0 - cointegration_pvalue,
        )

        # Relationships
        coint_weight = 1.0 - cointegration_pvalue
        self._graph.add_relationship(
            f"asset:{symbol_a}",
            f"asset:{symbol_b}",
            "cointegrated_with",
            weight=coint_weight,
            evidence=f"p={cointegration_pvalue:.4f}, corr={correlation:.3f}",
        )
        self._graph.add_relationship(
            f"asset:{symbol_a}",
            f"asset:{symbol_b}",
            "correlated_with",
            weight=abs(correlation),
        )

    def ingest_regime_event(
        self,
        regime: str,
        from_regime: str = "",
        confidence: float = 0.5,
        trigger: str = "",
    ) -> None:
        """Ingest a regime change or update."""
        regime_id = f"regime:{regime}"
        self._graph.add_entity(
            entity_id=regime_id,
            entity_type="regime",
            name=regime,
            attributes={"last_confidence": confidence, "last_trigger": trigger},
            confidence=confidence,
        )

        if from_regime and from_regime != regime:
            self._graph.add_relationship(
                f"regime:{from_regime}",
                regime_id,
                "precedes",
                weight=confidence,
                evidence=trigger or f"transition at {time.strftime('%Y-%m-%d %H:%M')}",
            )

    def ingest_spread_event(
        self,
        pair: tuple[str, str],
        z_score: float,
        regime: str,
        outcome: str,
    ) -> None:
        """Ingest a spread trading event into the knowledge graph."""
        pair_id = f"{pair[0]}-{pair[1]}"

        # Link pair to regime
        self._graph.add_relationship(
            f"pair:{pair_id}",
            f"regime:{regime}",
            "belongs_to",
            weight=0.5,
            evidence=f"z={z_score:.2f}, outcome={outcome}",
        )

        # Create pattern entity for significant z-scores
        if abs(z_score) > 2.5:
            pattern_name = f"extreme_z_{pair_id}"
            self._graph.add_entity(
                entity_id=f"pattern:{pattern_name}",
                entity_type="pattern",
                name=pattern_name,
                attributes={
                    "z_score": z_score,
                    "regime": regime,
                    "outcome": outcome,
                },
            )
            self._graph.add_relationship(
                f"pair:{pair_id}",
                f"pattern:{pattern_name}",
                "triggers",
                weight=abs(z_score) / 4.0,
            )

    def ingest_anomaly(
        self,
        anomaly_type: str,
        description: str,
        affected_pairs: list[str] | None = None,
        severity: float = 0.5,
    ) -> None:
        """Ingest a detected market anomaly."""
        event_id = f"event:{anomaly_type}_{int(time.time())}"
        self._graph.add_entity(
            entity_id=event_id,
            entity_type="event",
            name=anomaly_type,
            attributes={"description": description, "severity": severity},
            confidence=severity,
        )

        for pair_id in (affected_pairs or []):
            self._graph.add_relationship(
                event_id,
                f"pair:{pair_id}",
                "causes",
                weight=severity,
                evidence=description[:200],
            )

    def ingest_agent_insight(
        self,
        agent_name: str,
        insight: str,
        related_entities: list[str] | None = None,
        confidence: float = 0.5,
    ) -> None:
        """Ingest a notable insight from an agent's reasoning."""
        insight_id = f"pattern:agent_{agent_name}_{int(time.time())}"
        self._graph.add_entity(
            entity_id=insight_id,
            entity_type="pattern",
            name=f"{agent_name}_insight",
            attributes={"agent": agent_name, "insight": insight[:500]},
            confidence=confidence,
            decay_rate=0.05,  # agent insights decay faster
        )

        for eid in (related_entities or []):
            self._graph.add_relationship(
                insight_id, eid, "amplifies", weight=confidence
            )

    # ── Daily Update Cycle ────────────────────────────────────────────────────

    async def daily_update(
        self,
        pair_analyses: list[dict[str, Any]] | None = None,
        regime_history: Any = None,
    ) -> dict[str, Any]:
        """
        Run the daily knowledge graph maintenance cycle.

        Steps:
        1. Update pair cointegration data
        2. Ingest regime transition history
        3. Decay stale knowledge
        4. Sync to LightRAG if available
        5. Generate daily knowledge summary
        """
        self._update_count += 1
        start_ts = time.time()
        results: dict[str, Any] = {"update_number": self._update_count}

        # 1. Update pairs from fresh cointegration data
        pairs_updated = 0
        for analysis in (pair_analyses or []):
            try:
                self.ingest_pair(
                    symbol_a=analysis["symbol_a"],
                    symbol_b=analysis["symbol_b"],
                    cointegration_pvalue=analysis.get("adf_pvalue", 0.05),
                    correlation=analysis.get("correlation", 0.5),
                    half_life=analysis.get("half_life", 60.0),
                    hurst=analysis.get("hurst", 0.5),
                )
                pairs_updated += 1
            except (KeyError, TypeError) as e:
                logger.debug("pair_ingest_skip", error=str(e))
        results["pairs_updated"] = pairs_updated

        # 2. Ingest regime transitions
        if regime_history and hasattr(regime_history, "snapshot"):
            snap = regime_history.snapshot()
            matrix = snap.get("transition_matrix", {}).get("matrix", {})
            for from_r, targets in matrix.items():
                for to_r, prob in targets.items():
                    if prob > 0.05:
                        self.ingest_regime_event(
                            regime=to_r,
                            from_regime=from_r,
                            confidence=prob,
                            trigger=f"historical_probability={prob:.3f}",
                        )

        # 3. Decay stale knowledge
        pruned = self._graph.prune_decayed(min_confidence=0.05)
        results["entities_pruned"] = pruned

        # 4. Sync to LightRAG
        if self._lightrag:
            try:
                await self._sync_to_lightrag()
                results["lightrag_synced"] = True
            except Exception as e:
                logger.warning("lightrag_sync_error", error=str(e))
                results["lightrag_synced"] = False

        self._last_update_ts = time.time()
        results["duration_ms"] = round((time.time() - start_ts) * 1000, 1)
        results["graph_stats"] = self._graph.stats()

        logger.info(
            "daily_knowledge_update_complete",
            update=self._update_count,
            pairs=pairs_updated,
            pruned=pruned,
            **self._graph.stats(),
        )

        return results

    async def _sync_to_lightrag(self) -> None:
        """Push local knowledge graph updates to LightRAG."""
        if not self._lightrag:
            return

        # Sync high-confidence entities
        for entity in self._graph._entities.values():
            if entity.effective_confidence > 0.3:
                try:
                    self._lightrag.upsert_entity(
                        entity_id=entity.entity_id,
                        entity_type=entity.entity_type,
                        name=entity.name,
                        attributes=entity.attributes,
                    )
                except Exception:
                    pass

        # Sync strong relationships
        for rel in self._graph._relationships:
            if rel.effective_weight > 0.3:
                try:
                    self._lightrag.upsert_relationship(
                        source_id=rel.source_id,
                        target_id=rel.target_id,
                        relation_type=rel.relation_type,
                        weight=rel.effective_weight,
                    )
                except Exception:
                    pass

    # ── Query Interface ───────────────────────────────────────────────────────

    def get_pair_knowledge(self, pair_id: str) -> dict[str, Any]:
        """Get all knowledge about a specific pair."""
        entity = self._graph.get_entity(f"pair:{pair_id}")
        if not entity:
            return {"pair_id": pair_id, "known": False}

        related = self._graph.get_related(f"pair:{pair_id}")
        return {
            "pair_id": pair_id,
            "known": True,
            "entity": entity.to_dict(),
            "relationships": [
                {
                    "relation": rel.to_dict(),
                    "entity": ent.to_dict() if ent else None,
                }
                for rel, ent in related[:10]
            ],
        }

    def get_regime_knowledge(self, regime: str) -> dict[str, Any]:
        """Get all knowledge about a specific regime."""
        entity = self._graph.get_entity(f"regime:{regime}")
        if not entity:
            return {"regime": regime, "known": False}

        related = self._graph.get_related(f"regime:{regime}")
        return {
            "regime": regime,
            "known": True,
            "entity": entity.to_dict(),
            "transitions_to": [
                rel.to_dict()
                for rel, _ in related
                if rel.relation_type == "precedes" and rel.source_id == f"regime:{regime}"
            ],
            "transitions_from": [
                rel.to_dict()
                for rel, _ in related
                if rel.relation_type == "precedes" and rel.target_id == f"regime:{regime}"
            ],
            "affected_pairs": [
                ent.to_dict() if ent else None
                for rel, ent in related
                if rel.relation_type == "belongs_to"
            ],
        }

    def stats(self) -> dict[str, Any]:
        return {
            **self._graph.stats(),
            "last_update_ts": self._last_update_ts,
            "update_count": self._update_count,
            "lightrag_connected": self._lightrag is not None,
        }
