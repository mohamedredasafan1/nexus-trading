"""Agent memory — persistent memory system for AI trading agents.

Provides long-term memory capabilities for agents, allowing them
to learn from past decisions, remember market patterns, and
build up institutional knowledge over time.

Features:
- Episodic memory (specific trade outcomes and decisions)
- Semantic memory (learned market patterns and relationships)
- Working memory (current session context)
- Memory consolidation (periodic summarization)
- Relevance-based retrieval with embedding similarity
- Memory decay (older memories fade unless reinforced)
- Memory tagging and categorization
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass
class MemoryEntry:
    """A single memory entry."""
    memory_id: str
    memory_type: str           # "episodic", "semantic", "procedural"
    content: str
    context: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    importance: float = 0.5    # 0-1, affects retention
    access_count: int = 0
    created_at: float = 0.0
    last_accessed: float = 0.0
    decay_rate: float = 0.01   # Per-day decay
    embedding: list[float] = field(default_factory=list)  # Simple bag-of-words

    def __post_init__(self) -> None:
        if self.created_at == 0.0:
            self.created_at = time.time()
        if self.last_accessed == 0.0:
            self.last_accessed = self.created_at

    @property
    def age_days(self) -> float:
        return (time.time() - self.created_at) / 86400

    @property
    def current_strength(self) -> float:
        """Memory strength with decay and reinforcement."""
        base = self.importance
        age_decay = math.exp(-self.decay_rate * self.age_days)
        access_boost = min(1.0, self.access_count * 0.1)
        return base * age_decay + access_boost * 0.3

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "type": self.memory_type,
            "content": self.content[:200],
            "tags": self.tags,
            "importance": round(self.importance, 4),
            "strength": round(self.current_strength, 4),
            "access_count": self.access_count,
            "age_days": round(self.age_days, 2),
        }


class AgentMemory:
    """
    Persistent memory system for AI trading agents.

    Stores episodic (trade outcomes), semantic (patterns),
    and procedural (strategies) memories with relevance-based
    retrieval and natural decay.

    Parameters:
        agent_id: Unique agent identifier
        max_memories: Maximum memories to retain
        consolidation_interval: Hours between memory consolidation
        min_strength_threshold: Memories below this strength are pruned
        persist_path: Optional path for persistent storage
    """

    def __init__(
        self,
        agent_id: str,
        max_memories: int = 1000,
        consolidation_interval: float = 24.0,
        min_strength_threshold: float = 0.1,
        persist_path: str | Path | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.max_memories = max_memories
        self.consolidation_interval = consolidation_interval
        self.min_strength = min_strength_threshold
        self.persist_path = Path(persist_path) if persist_path else None

        self._memories: dict[str, MemoryEntry] = {}
        self._tag_index: dict[str, list[str]] = defaultdict(list)
        self._type_index: dict[str, list[str]] = defaultdict(list)
        self._working_memory: list[str] = []  # Current session context
        self._last_consolidation: float = time.time()
        self._memory_counter: int = 0

    def store(
        self,
        content: str,
        memory_type: str = "episodic",
        context: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        importance: float = 0.5,
    ) -> str:
        """Store a new memory."""
        self._memory_counter += 1
        memory_id = f"{self.agent_id}:M{self._memory_counter:06d}"

        # Compute simple embedding (bag of words)
        embedding = self._compute_embedding(content)

        entry = MemoryEntry(
            memory_id=memory_id,
            memory_type=memory_type,
            content=content,
            context=context or {},
            tags=tags or [],
            importance=importance,
            embedding=embedding,
        )

        self._memories[memory_id] = entry

        # Index
        self._type_index[memory_type].append(memory_id)
        for tag in entry.tags:
            self._tag_index[tag].append(memory_id)

        # Add to working memory
        self._working_memory.append(memory_id)
        if len(self._working_memory) > 20:
            self._working_memory = self._working_memory[-20:]

        # Prune if needed
        if len(self._memories) > self.max_memories:
            self._prune()

        return memory_id

    def store_trade_outcome(
        self,
        pair_id: str,
        action: str,
        pnl: float,
        reasoning: str,
        market_context: dict[str, Any],
    ) -> str:
        """Store a trade outcome as episodic memory."""
        outcome = "profitable" if pnl > 0 else "loss"
        content = (
            f"Trade on {pair_id}: {action}. Result: {outcome} "
            f"(PnL: ${pnl:.2f}). Reasoning: {reasoning}"
        )
        return self.store(
            content=content,
            memory_type="episodic",
            context={"pair": pair_id, "pnl": pnl, "action": action, **market_context},
            tags=[pair_id, action, outcome, f"pnl_{'+' if pnl > 0 else '-'}"],
            importance=min(1.0, 0.5 + abs(pnl) / 100),
        )

    def store_pattern(
        self,
        pattern: str,
        confidence: float,
        supporting_evidence: int,
        tags: list[str] | None = None,
    ) -> str:
        """Store a learned pattern as semantic memory."""
        content = f"Pattern: {pattern} (confidence: {confidence:.2f}, evidence: {supporting_evidence})"
        return self.store(
            content=content,
            memory_type="semantic",
            context={"confidence": confidence, "evidence": supporting_evidence},
            tags=tags or [],
            importance=confidence,
        )

    def store_strategy_insight(
        self,
        insight: str,
        strategy: str,
        effectiveness: float,
    ) -> str:
        """Store a strategy insight as procedural memory."""
        content = f"Strategy insight [{strategy}]: {insight} (effectiveness: {effectiveness:.2f})"
        return self.store(
            content=content,
            memory_type="procedural",
            context={"strategy": strategy, "effectiveness": effectiveness},
            tags=[strategy, "insight"],
            importance=effectiveness,
        )

    # ── Retrieval ────────────────────────────────────────────────────────

    def recall(
        self,
        query: str,
        memory_type: str | None = None,
        tags: list[str] | None = None,
        top_k: int = 5,
        min_strength: float | None = None,
    ) -> list[MemoryEntry]:
        """Retrieve relevant memories by similarity."""
        min_str = min_strength or self.min_strength
        query_embedding = self._compute_embedding(query)

        candidates = list(self._memories.values())

        # Filter by type
        if memory_type:
            candidates = [m for m in candidates if m.memory_type == memory_type]

        # Filter by tags
        if tags:
            candidates = [m for m in candidates
                          if any(t in m.tags for t in tags)]

        # Filter by strength
        candidates = [m for m in candidates if m.current_strength >= min_str]

        # Rank by relevance (embedding similarity + recency + importance)
        scored = []
        for mem in candidates:
            sim = self._cosine_similarity(query_embedding, mem.embedding)
            recency = math.exp(-0.01 * mem.age_days)
            score = sim * 0.5 + mem.current_strength * 0.3 + recency * 0.2
            scored.append((mem, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        # Update access counts
        results = []
        for mem, _ in scored[:top_k]:
            mem.access_count += 1
            mem.last_accessed = time.time()
            results.append(mem)

        return results

    def recall_by_pair(self, pair_id: str, top_k: int = 5) -> list[MemoryEntry]:
        """Recall memories related to a specific pair."""
        return self.recall(pair_id, tags=[pair_id], top_k=top_k)

    def recall_by_tag(self, tag: str) -> list[MemoryEntry]:
        """Recall all memories with a specific tag."""
        ids = self._tag_index.get(tag, [])
        return [self._memories[mid] for mid in ids if mid in self._memories]

    def working_context(self) -> list[MemoryEntry]:
        """Get current working memory (recent session context)."""
        return [
            self._memories[mid]
            for mid in self._working_memory
            if mid in self._memories
        ]

    def format_for_prompt(self, memories: list[MemoryEntry], max_chars: int = 2000) -> str:
        """Format memories as context for an LLM prompt."""
        if not memories:
            return "No relevant memories."

        lines = ["Relevant memories from past experience:"]
        chars = 0

        for mem in memories:
            line = f"- [{mem.memory_type}] {mem.content}"
            if chars + len(line) > max_chars:
                break
            lines.append(line)
            chars += len(line)

        return "\n".join(lines)

    # ── Consolidation ────────────────────────────────────────────────────

    def consolidate(self) -> dict[str, Any]:
        """Consolidate memories: prune weak ones, summarize clusters."""
        pruned = self._prune()
        clusters = self._cluster_similar_memories()

        self._last_consolidation = time.time()

        return {
            "pruned": pruned,
            "clusters_found": len(clusters),
            "total_memories": len(self._memories),
        }

    def _prune(self) -> int:
        """Remove weak memories."""
        to_remove = [
            mid for mid, mem in self._memories.items()
            if mem.current_strength < self.min_strength
        ]

        # If still over capacity, remove weakest
        if len(self._memories) - len(to_remove) > self.max_memories:
            remaining = [
                (mid, mem.current_strength)
                for mid, mem in self._memories.items()
                if mid not in to_remove
            ]
            remaining.sort(key=lambda x: x[1])
            excess = len(remaining) - self.max_memories
            to_remove.extend(mid for mid, _ in remaining[:excess])

        for mid in to_remove:
            self._memories.pop(mid, None)

        return len(to_remove)

    def _cluster_similar_memories(self) -> list[list[str]]:
        """Find clusters of similar memories for consolidation."""
        memories = list(self._memories.values())
        if len(memories) < 10:
            return []

        clusters: list[list[str]] = []
        assigned: set[str] = set()

        for i, mem_a in enumerate(memories):
            if mem_a.memory_id in assigned:
                continue

            cluster = [mem_a.memory_id]
            for j, mem_b in enumerate(memories):
                if i == j or mem_b.memory_id in assigned:
                    continue

                sim = self._cosine_similarity(mem_a.embedding, mem_b.embedding)
                if sim > 0.8:
                    cluster.append(mem_b.memory_id)

            if len(cluster) > 2:
                clusters.append(cluster)
                assigned.update(cluster)

        return clusters

    # ── Embedding ────────────────────────────────────────────────────────

    def _compute_embedding(self, text: str) -> list[float]:
        """Compute a simple bag-of-words embedding."""
        # Simple hash-based embedding (dimension 64)
        dim = 64
        embedding = [0.0] * dim

        words = text.lower().split()
        for word in words:
            word_hash = int(hashlib.md5(word.encode()).hexdigest(), 16)
            idx = word_hash % dim
            sign = 1 if (word_hash >> 8) % 2 == 0 else -1
            embedding[idx] += sign * 1.0

        # Normalize
        norm = math.sqrt(sum(x * x for x in embedding))
        if norm > 0:
            embedding = [x / norm for x in embedding]

        return embedding

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two embeddings."""
        if not a or not b or len(a) != len(b):
            return 0.0

        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot / (norm_a * norm_b)

    # ── Persistence ──────────────────────────────────────────────────────

    def save(self) -> None:
        """Save memories to disk."""
        if not self.persist_path:
            return

        self.persist_path.mkdir(parents=True, exist_ok=True)
        filepath = self.persist_path / f"{self.agent_id}_memory.json"

        data = {
            "agent_id": self.agent_id,
            "memory_counter": self._memory_counter,
            "memories": [
                {
                    "memory_id": m.memory_id,
                    "memory_type": m.memory_type,
                    "content": m.content,
                    "context": m.context,
                    "tags": m.tags,
                    "importance": m.importance,
                    "access_count": m.access_count,
                    "created_at": m.created_at,
                    "last_accessed": m.last_accessed,
                    "decay_rate": m.decay_rate,
                    "embedding": m.embedding,
                }
                for m in self._memories.values()
            ],
        }

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

        logger.info("memory_saved", agent=self.agent_id, memories=len(self._memories))

    def load(self) -> int:
        """Load memories from disk. Returns count loaded."""
        if not self.persist_path:
            return 0

        filepath = self.persist_path / f"{self.agent_id}_memory.json"
        if not filepath.exists():
            return 0

        with open(filepath) as f:
            data = json.load(f)

        self._memory_counter = data.get("memory_counter", 0)

        for m_data in data.get("memories", []):
            entry = MemoryEntry(
                memory_id=m_data["memory_id"],
                memory_type=m_data["memory_type"],
                content=m_data["content"],
                context=m_data.get("context", {}),
                tags=m_data.get("tags", []),
                importance=m_data.get("importance", 0.5),
                access_count=m_data.get("access_count", 0),
                created_at=m_data.get("created_at", time.time()),
                last_accessed=m_data.get("last_accessed", time.time()),
                decay_rate=m_data.get("decay_rate", 0.01),
                embedding=m_data.get("embedding", []),
            )
            self._memories[entry.memory_id] = entry
            self._type_index[entry.memory_type].append(entry.memory_id)
            for tag in entry.tags:
                self._tag_index[tag].append(entry.memory_id)

        logger.info("memory_loaded", agent=self.agent_id, memories=len(self._memories))
        return len(self._memories)

    # ── Stats ────────────────────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "total_memories": len(self._memories),
            "by_type": {
                t: len(ids) for t, ids in self._type_index.items()
            },
            "unique_tags": len(self._tag_index),
            "working_memory_size": len(self._working_memory),
            "avg_strength": round(
                float(np.mean([m.current_strength for m in self._memories.values()])), 4
            ) if self._memories else 0,
            "oldest_memory_days": round(
                max(m.age_days for m in self._memories.values()), 2
            ) if self._memories else 0,
        }
