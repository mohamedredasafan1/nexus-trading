"""LightRAG graph — causal market knowledge graph with temporal decay."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class GraphEntity:
    """An entity in the knowledge graph."""
    entity_id: str
    entity_type: str          # "coin", "protocol", "event", "wallet", "exchange"
    name: str
    attributes: dict[str, Any] = field(default_factory=dict)
    ts_created: float = 0.0
    ts_updated: float = 0.0

    def __post_init__(self) -> None:
        if self.ts_created == 0:
            self.ts_created = time.time()
            self.ts_updated = self.ts_created


@dataclass(slots=True)
class GraphRelation:
    """A relationship between entities with temporal decay."""
    source: str
    target: str
    relation_type: str        # "correlates_with", "caused", "affected_by", "traded_on"
    weight: float = 1.0
    evidence: str = ""
    ts_created: float = 0.0
    decay_halflife_days: float = 30.0

    def __post_init__(self) -> None:
        if self.ts_created == 0:
            self.ts_created = time.time()

    @property
    def current_weight(self) -> float:
        """Weight with temporal decay applied."""
        age_days = (time.time() - self.ts_created) / 86400
        import math
        decay = math.exp(-0.693 * age_days / self.decay_halflife_days)
        return self.weight * decay


class LightRAGGraph:
    """
    Graph-enhanced retrieval for causal market relationships.

    Features:
    - Entity extraction (coins, protocols, wallets, events)
    - Causal relationship tracking with evidence
    - Temporal decay on edge weights (recent info matters more)
    - Query engine for market intelligence
    - Persistence to disk
    """

    def __init__(self, persist_path: str | Path | None = None) -> None:
        self._graph = nx.DiGraph()
        self._entities: dict[str, GraphEntity] = {}
        self._relations: list[GraphRelation] = []
        self._persist_path = Path(persist_path) if persist_path else None

        if self._persist_path and self._persist_path.exists():
            self._load()

    # ── Entity Management ────────────────────────────────────────────────────

    def add_entity(
        self,
        entity_id: str,
        entity_type: str,
        name: str,
        attributes: dict[str, Any] | None = None,
    ) -> GraphEntity:
        """Add or update an entity."""
        if entity_id in self._entities:
            entity = self._entities[entity_id]
            entity.attributes.update(attributes or {})
            entity.ts_updated = time.time()
        else:
            entity = GraphEntity(
                entity_id=entity_id,
                entity_type=entity_type,
                name=name,
                attributes=attributes or {},
            )
            self._entities[entity_id] = entity
            self._graph.add_node(entity_id, **{
                "type": entity_type,
                "name": name,
            })

        return entity

    def add_relation(
        self,
        source: str,
        target: str,
        relation_type: str,
        weight: float = 1.0,
        evidence: str = "",
        decay_halflife_days: float = 30.0,
    ) -> GraphRelation:
        """Add a causal relationship between entities."""
        # Ensure entities exist
        if source not in self._entities:
            self.add_entity(source, "unknown", source)
        if target not in self._entities:
            self.add_entity(target, "unknown", target)

        rel = GraphRelation(
            source=source,
            target=target,
            relation_type=relation_type,
            weight=weight,
            evidence=evidence,
            decay_halflife_days=decay_halflife_days,
        )
        self._relations.append(rel)
        self._graph.add_edge(source, target, **{
            "type": relation_type,
            "weight": weight,
            "evidence": evidence,
        })

        return rel

    # ── Market Data Ingestion ────────────────────────────────────────────────

    def ingest_spread_event(
        self,
        pair: tuple[str, str],
        z_score: float,
        regime: str,
        outcome: str = "",
    ) -> None:
        """Record a spread event (entry, exit, or observation)."""
        coin_a, coin_b = pair
        self.add_entity(coin_a, "coin", coin_a)
        self.add_entity(coin_b, "coin", coin_b)

        pair_id = f"{coin_a}-{coin_b}"
        self.add_entity(pair_id, "pair", pair_id, {
            "latest_z_score": z_score,
            "regime": regime,
            "outcome": outcome,
        })

        self.add_relation(coin_a, pair_id, "part_of_pair")
        self.add_relation(coin_b, pair_id, "part_of_pair")

        if outcome:
            event_id = f"event_{pair_id}_{int(time.time())}"
            self.add_entity(event_id, "event", f"Spread {outcome}", {
                "z_score": z_score,
                "regime": regime,
                "outcome": outcome,
            })
            self.add_relation(pair_id, event_id, "produced", evidence=f"z={z_score:.2f}, regime={regime}")

    def ingest_market_event(
        self,
        event_type: str,
        description: str,
        affected_coins: list[str],
        impact: str = "medium",
    ) -> None:
        """Record a macro/market event affecting specific coins."""
        event_id = f"macro_{int(time.time())}_{hash(description) % 10000}"
        self.add_entity(event_id, "event", description, {
            "event_type": event_type,
            "impact": impact,
        })

        for coin in affected_coins:
            self.add_entity(coin, "coin", coin)
            self.add_relation(event_id, coin, "affects", weight={"high": 1.0, "medium": 0.6, "low": 0.3}.get(impact, 0.5))

    # ── Query Engine ─────────────────────────────────────────────────────────

    def query_pair_history(self, pair: tuple[str, str], limit: int = 10) -> list[dict[str, Any]]:
        """Query historical events for a pair."""
        pair_id = f"{pair[0]}-{pair[1]}"
        if pair_id not in self._graph:
            return []

        events: list[dict[str, Any]] = []
        for _, target, data in self._graph.out_edges(pair_id, data=True):
            entity = self._entities.get(target)
            if entity and entity.entity_type == "event":
                events.append({
                    "event": entity.name,
                    "attributes": entity.attributes,
                    "relation": data.get("type", ""),
                    "ts": entity.ts_created,
                })

        events.sort(key=lambda x: x["ts"], reverse=True)
        return events[:limit]

    def query_related_entities(
        self,
        entity_id: str,
        relation_type: str | None = None,
        max_hops: int = 2,
    ) -> list[dict[str, Any]]:
        """Find entities related to a given entity within N hops."""
        if entity_id not in self._graph:
            return []

        visited = set()
        results: list[dict[str, Any]] = []
        queue = [(entity_id, 0)]

        while queue:
            current, depth = queue.pop(0)
            if current in visited or depth > max_hops:
                continue
            visited.add(current)

            for _, target, data in self._graph.out_edges(current, data=True):
                edge_type = data.get("type", "")
                if relation_type and edge_type != relation_type:
                    continue

                entity = self._entities.get(target)
                if entity:
                    results.append({
                        "entity_id": target,
                        "name": entity.name,
                        "type": entity.entity_type,
                        "relation": edge_type,
                        "depth": depth + 1,
                    })
                    queue.append((target, depth + 1))

        return results

    def query_causal_chain(self, entity_id: str) -> list[str]:
        """Get the causal chain leading to/from an entity."""
        if entity_id not in self._graph:
            return []

        # Forward chain
        chain: list[str] = [entity_id]
        current = entity_id
        for _ in range(10):
            successors = list(self._graph.successors(current))
            if not successors:
                break
            current = successors[0]
            chain.append(current)

        return chain

    def query(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Alias for query_by_text — used by agents."""
        return self.query_by_text(query, limit)

    def query_by_text(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Simple text-based entity search."""
        query_lower = query.lower()
        results: list[dict[str, Any]] = []

        for eid, entity in self._entities.items():
            score = 0.0
            if query_lower in entity.name.lower():
                score += 1.0
            if query_lower in str(entity.attributes).lower():
                score += 0.5
            if score > 0:
                results.append({
                    "entity_id": eid,
                    "name": entity.name,
                    "type": entity.entity_type,
                    "score": score,
                    "attributes": entity.attributes,
                })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:limit]

    # ── Statistics ───────────────────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        return {
            "entities": len(self._entities),
            "relations": len(self._relations),
            "nodes": self._graph.number_of_nodes(),
            "edges": self._graph.number_of_edges(),
            "entity_types": dict(self._type_counts()),
        }

    def _type_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for e in self._entities.values():
            counts[e.entity_type] = counts.get(e.entity_type, 0) + 1
        return counts

    # ── Persistence ──────────────────────────────────────────────────────────

    def save(self, path: str | Path | None = None) -> Path:
        p = Path(path) if path else self._persist_path
        if not p:
            p = Path("lightrag_graph.json")
        p.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "entities": {eid: {"id": e.entity_id, "type": e.entity_type, "name": e.name, "attrs": e.attributes, "ts": e.ts_created}
                        for eid, e in self._entities.items()},
            "relations": [{"src": r.source, "tgt": r.target, "type": r.relation_type, "weight": r.weight, "evidence": r.evidence, "ts": r.ts_created}
                         for r in self._relations],
        }
        p.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        return p

    def _load(self) -> None:
        if not self._persist_path or not self._persist_path.exists():
            return
        try:
            data = json.loads(self._persist_path.read_text(encoding="utf-8"))
            for eid, edata in data.get("entities", {}).items():
                self.add_entity(eid, edata["type"], edata["name"], edata.get("attrs", {}))
            for rdata in data.get("relations", []):
                self.add_relation(rdata["src"], rdata["tgt"], rdata["type"], rdata.get("weight", 1.0), rdata.get("evidence", ""))
        except Exception as e:
            logger.warning("lightrag_load_failed", error=str(e))
