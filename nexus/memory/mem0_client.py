"""Memory manager — unified Mem0 + Supermemory + LightRAG interface."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class MemoryEntry:
    """A single memory entry."""
    memory_id: str
    content: str
    category: str = "general"  # "trade", "regime", "strategy", "research", "system"
    agent: str = ""
    pair: str = ""
    confidence: float = 1.0
    ts_created: float = 0.0
    ts_accessed: float = 0.0
    access_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ts_created == 0:
            self.ts_created = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "content": self.content,
            "category": self.category,
            "agent": self.agent,
            "pair": self.pair,
            "confidence": self.confidence,
            "ts_created": self.ts_created,
            "access_count": self.access_count,
        }


class Mem0Client:
    """
    Mem0-based three-tier memory system:
    - Session: current trading session context
    - Agent: per-agent learned patterns
    - System: cross-session persistent knowledge
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._client: Any = None
        self._local_store: dict[str, MemoryEntry] = {}
        self._initialized = False

    async def initialize(self) -> None:
        """Initialize Mem0 client."""
        if self._initialized:
            return
        try:
            from mem0 import Memory
            config: dict[str, Any] = {"version": "v1.1"}
            if self._settings.mem0_provider == "local":
                if self._settings.groq_api_key:
                    config["llm"] = {
                        "provider": "groq",
                        "config": {"model": self._settings.fast_model, "api_key": self._settings.groq_api_key},
                    }
                else:
                    config["llm"] = {"provider": "ollama", "config": {"model": "llama3"}}
                    config["embedder"] = {"provider": "ollama", "config": {"model": "nomic-embed-text"}}
            self._client = Memory.from_config(config)
            self._initialized = True
            logger.info("mem0_initialized", provider=self._settings.mem0_provider)
        except (ImportError, Exception) as e:
            logger.warning("mem0_init_failed_using_local", error=str(e))
            self._initialized = True  # Use local fallback

    async def add(
        self,
        content: str,
        category: str = "general",
        agent: str = "",
        pair: str = "",
        user_id: str = "nexus_system",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Add a memory entry."""
        await self.initialize()

        memory_id = f"mem_{int(time.time())}_{hash(content) % 10000}"
        entry = MemoryEntry(
            memory_id=memory_id,
            content=content,
            category=category,
            agent=agent,
            pair=pair,
            metadata=metadata or {},
        )
        self._local_store[memory_id] = entry

        if self._client:
            try:
                result = self._client.add(
                    content,
                    user_id=user_id,
                    metadata={"category": category, "agent": agent, "pair": pair, **(metadata or {})},
                )
                if result and isinstance(result, dict) and "id" in result:
                    memory_id = result["id"]
            except Exception as e:
                logger.debug("mem0_add_fallback", error=str(e))

        logger.debug("memory_added", id=memory_id, category=category, agent=agent)
        return memory_id

    async def search(
        self,
        query: str,
        category: str | None = None,
        agent: str | None = None,
        pair: str | None = None,
        limit: int = 5,
        user_id: str = "nexus_system",
    ) -> list[str]:
        """Search memories by relevance."""
        await self.initialize()

        results: list[str] = []

        # Try Mem0 first
        if self._client:
            try:
                search_result = self._client.search(
                    query, user_id=user_id, limit=limit,
                    filters={"user_id": user_id},
                )
                if isinstance(search_result, dict):
                    search_result = search_result.get("results", [])
                if isinstance(search_result, list):
                    for item in search_result:
                        if isinstance(item, dict):
                            results.append(item.get("memory", item.get("text", str(item))))
                        else:
                            results.append(str(item))
            except Exception as e:
                logger.debug("mem0_search_fallback", error=str(e))

        # Augment with local store
        if len(results) < limit:
            query_lower = query.lower()
            local_matches: list[tuple[float, MemoryEntry]] = []

            for entry in self._local_store.values():
                if category and entry.category != category:
                    continue
                if agent and entry.agent != agent:
                    continue
                if pair and entry.pair != pair:
                    continue

                # Simple relevance scoring
                score = 0.0
                if query_lower in entry.content.lower():
                    score += 1.0
                words = query_lower.split()
                for word in words:
                    if word in entry.content.lower():
                        score += 0.2

                if score > 0:
                    local_matches.append((score, entry))

            local_matches.sort(key=lambda x: x[0], reverse=True)
            for score, entry in local_matches[:limit - len(results)]:
                entry.access_count += 1
                entry.ts_accessed = time.time()
                if entry.content not in results:
                    results.append(entry.content)

        return results[:limit]

    async def add_trade_memory(
        self,
        pair: tuple[str, str],
        z_score: float,
        regime: str,
        action: str,
        outcome: str,
        pnl: float = 0.0,
    ) -> str:
        """Record a trade decision for future reference."""
        pair_id = f"{pair[0]}-{pair[1]}"
        content = (
            f"Trade on {pair_id}: action={action}, z_score={z_score:.2f}, "
            f"regime={regime}, outcome={outcome}, pnl=${pnl:.2f}"
        )
        return await self.add(
            content=content,
            category="trade",
            pair=pair_id,
            metadata={"z_score": z_score, "regime": regime, "pnl": pnl},
        )

    async def add_regime_memory(self, regime: str, confidence: float, context: str) -> str:
        """Record a regime observation."""
        content = f"Regime detected: {regime} (confidence={confidence:.2f}). Context: {context}"
        return await self.add(content=content, category="regime")

    async def get_similar_situations(
        self,
        pair: tuple[str, str],
        z_score: float,
        regime: str,
        limit: int = 3,
    ) -> list[str]:
        """Find similar past situations for a pair."""
        pair_id = f"{pair[0]}-{pair[1]}"
        query = f"Trade {pair_id} z_score near {z_score:.1f} in {regime} regime"
        return await self.search(query, category="trade", pair=pair_id, limit=limit)

    async def forget(self, memory_id: str) -> bool:
        """Explicitly forget a memory (first-class forgetting)."""
        if memory_id in self._local_store:
            del self._local_store[memory_id]
        if self._client:
            try:
                self._client.delete(memory_id)
            except Exception:
                pass
        return True

    async def cleanup_old_memories(self, max_age_days: int = 90) -> int:
        """Remove memories older than max_age_days."""
        cutoff = time.time() - (max_age_days * 86400)
        to_remove = [
            mid for mid, entry in self._local_store.items()
            if entry.ts_created < cutoff
        ]
        for mid in to_remove:
            del self._local_store[mid]
        return len(to_remove)

    def stats(self) -> dict[str, Any]:
        categories: dict[str, int] = {}
        for e in self._local_store.values():
            categories[e.category] = categories.get(e.category, 0) + 1
        return {
            "total_memories": len(self._local_store),
            "categories": categories,
            "mem0_connected": self._client is not None,
        }


class MemoryManager:
    """
    Unified memory interface combining Mem0, Supermemory, and LightRAG.
    Single point of access for all agent memory operations.
    """

    def __init__(self) -> None:
        self.mem0 = Mem0Client()
        self._lightrag: Any = None

    def set_lightrag(self, lightrag: Any) -> None:
        self._lightrag = lightrag

    async def remember(
        self,
        content: str,
        category: str = "general",
        agent: str = "",
        pair: str = "",
    ) -> str:
        """Store a memory."""
        return await self.mem0.add(content, category=category, agent=agent, pair=pair)

    async def recall(
        self,
        query: str,
        category: str | None = None,
        agent: str | None = None,
        pair: str | None = None,
        limit: int = 5,
    ) -> list[str]:
        """Retrieve relevant memories."""
        results = await self.mem0.search(query, category=category, agent=agent, pair=pair, limit=limit)

        # Augment with LightRAG if available
        if self._lightrag and len(results) < limit:
            try:
                graph_results = self._lightrag.query_by_text(query, limit=limit - len(results))
                for gr in graph_results:
                    name = gr.get("name", "")
                    attrs = gr.get("attributes", {})
                    if name:
                        results.append(f"[Graph] {name}: {json.dumps(attrs)}")
            except Exception:
                pass

        return results[:limit]

    async def get_agent_context(
        self,
        agent_name: str,
        pair: tuple[str, str],
        z_score: float,
        regime: str,
    ) -> list[str]:
        """Get memory-informed context for an agent."""
        pair_id = f"{pair[0]}-{pair[1]}"
        memories: list[str] = []

        # Similar situations
        similar = await self.mem0.get_similar_situations(pair, z_score, regime, limit=3)
        memories.extend(similar)

        # Agent-specific memories
        agent_mem = await self.mem0.search(
            f"Agent {agent_name} insights for {pair_id}",
            agent=agent_name, limit=2,
        )
        memories.extend(agent_mem)

        return memories

    async def post_trade_learning(
        self,
        pair: tuple[str, str],
        z_score: float,
        regime: str,
        action: str,
        outcome: str,
        pnl: float,
    ) -> None:
        """Record trade outcome for future learning."""
        await self.mem0.add_trade_memory(pair, z_score, regime, action, outcome, pnl)

        if self._lightrag:
            self._lightrag.ingest_spread_event(pair, z_score, regime, outcome)

    def stats(self) -> dict[str, Any]:
        result = self.mem0.stats()
        if self._lightrag:
            result["lightrag"] = self._lightrag.stats()
        return result
