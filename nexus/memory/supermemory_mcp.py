"""Supermemory MCP integration — persistent semantic memory for agent context.

Wraps supermemoryai/supermemory SDK for:
- Long-term trade memory (what worked, what didn't)
- Agent reasoning history (why decisions were made)
- Market pattern memory (similar setups from the past)
- User preference memory (risk tolerance, pair preferences)

Reference: https://github.com/supermemoryai/supermemory
"""

from __future__ import annotations

import time
from typing import Any

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


class SupermemoryClient:
    """
    Production Supermemory SDK client for persistent semantic memory.
    Falls back to local in-memory store when Supermemory is not configured.

    Features:
        - remember(): Store a memory with metadata
        - recall(): Semantic search across all memories
        - forget(): Remove specific memories
        - search_similar_trades(): Find past trades similar to current setup
        - get_agent_history(): Retrieve reasoning history for a specific agent
    """

    def __init__(self, api_key: str = "", base_url: str = "") -> None:
        cfg = get_settings()
        self._api_key = api_key or getattr(cfg, "supermemory_api_key", "")
        self._base_url = base_url or getattr(cfg, "supermemory_url", "https://api.supermemory.ai")
        self._client: Any = None
        self._fallback_mode = False
        self._local_memories: list[dict[str, Any]] = []

    async def connect(self) -> None:
        """Initialize Supermemory client or fall back to local storage."""
        if not self._api_key:
            logger.info("supermemory_fallback", reason="no API key, using local memory")
            self._fallback_mode = True
            return

        try:
            from supermemory import Supermemory
            self._client = Supermemory(api_key=self._api_key)
            logger.info("supermemory_connected")
        except ImportError:
            logger.info("supermemory_sdk_missing", hint="pip install supermemory")
            self._fallback_mode = True
        except Exception as e:
            logger.error("supermemory_connect_error", error=str(e))
            self._fallback_mode = True

    # ── Core Operations ──────────────────────────────────────────────────────

    async def remember(
        self,
        content: str,
        *,
        category: str = "general",
        metadata: dict[str, Any] | None = None,
        user_id: str = "nexus",
    ) -> str:
        """Store a memory. Returns memory ID."""
        meta = {
            "category": category,
            "ts": time.time(),
            **(metadata or {}),
        }

        if self._fallback_mode:
            mem_id = f"local-{len(self._local_memories)}"
            self._local_memories.append({
                "id": mem_id,
                "content": content,
                "metadata": meta,
                "user_id": user_id,
            })
            return mem_id

        try:
            result = self._client.memories.create(
                content=content,
                metadata=meta,
                user_id=user_id,
            )
            return str(getattr(result, "id", ""))
        except Exception as e:
            logger.warning("supermemory_remember_error", error=str(e))
            return ""

    async def recall(
        self,
        query: str,
        *,
        limit: int = 5,
        category: str | None = None,
        user_id: str = "nexus",
    ) -> list[dict[str, Any]]:
        """Semantic search across all memories."""
        if self._fallback_mode:
            return self._local_search(query, limit, category)

        try:
            params: dict[str, Any] = {
                "query": query,
                "limit": limit,
                "user_id": user_id,
            }
            if category:
                params["filter"] = {"category": category}

            # SDK v2+ uses .search(), older uses .memories.search()
            if hasattr(self._client, "search"):
                results = self._client.search(**params)
            elif hasattr(self._client.memories, "search"):
                results = self._client.memories.search(**params)
            elif hasattr(self._client.memories, "list"):
                results = self._client.memories.list(user_id=user_id, limit=limit)
            else:
                logger.warning("supermemory_no_search_method")
                return self._local_search(query, limit, category)

            return [
                {
                    "id": str(getattr(r, "id", "")),
                    "content": str(getattr(r, "content", "")),
                    "score": float(getattr(r, "score", 0)),
                    "metadata": getattr(r, "metadata", {}),
                }
                for r in (results.results if hasattr(results, "results") else
                          results.data if hasattr(results, "data") else
                          results if isinstance(results, list) else [])
            ]
        except Exception as e:
            logger.warning("supermemory_recall_error", error=str(e))
            return self._local_search(query, limit, category)

    async def forget(self, memory_id: str) -> bool:
        """Delete a specific memory."""
        if self._fallback_mode:
            self._local_memories = [
                m for m in self._local_memories if m["id"] != memory_id
            ]
            return True

        try:
            self._client.memories.delete(memory_id)
            return True
        except Exception as e:
            logger.warning("supermemory_forget_error", error=str(e))
            return False

    # ── Trade-Specific Memory ────────────────────────────────────────────────

    async def remember_trade(
        self,
        pair_id: str,
        direction: str,
        pnl_usd: float,
        entry_z: float,
        exit_z: float,
        regime: str,
        reasoning: str,
        duration_hours: float,
    ) -> str:
        """Store a completed trade in memory for future reference."""
        content = (
            f"Trade on {pair_id}: {direction}, entry_z={entry_z:.2f}, exit_z={exit_z:.2f}, "
            f"PnL=${pnl_usd:+.2f}, regime={regime}, duration={duration_hours:.1f}h. "
            f"Reasoning: {reasoning}"
        )
        return await self.remember(
            content,
            category="trade",
            metadata={
                "pair_id": pair_id,
                "direction": direction,
                "pnl_usd": pnl_usd,
                "entry_z": entry_z,
                "exit_z": exit_z,
                "regime": regime,
                "duration_hours": duration_hours,
                "result": "win" if pnl_usd > 0 else "loss",
            },
        )

    async def remember_agent_reasoning(
        self,
        agent_name: str,
        pair_id: str,
        stance: str,
        reasoning: str,
        confidence: float,
    ) -> str:
        """Store an agent's reasoning for future retrieval."""
        content = (
            f"Agent [{agent_name}] on {pair_id}: stance={stance}, "
            f"confidence={confidence:.2f}. {reasoning}"
        )
        return await self.remember(
            content,
            category="agent_reasoning",
            metadata={
                "agent_name": agent_name,
                "pair_id": pair_id,
                "stance": stance,
                "confidence": confidence,
            },
        )

    async def search_similar_trades(
        self, pair_id: str, z_score: float, regime: str, limit: int = 5
    ) -> list[dict[str, Any]]:
        """Find past trades in similar conditions."""
        query = f"Trade on {pair_id} with z-score around {z_score:.1f} during {regime} regime"
        return await self.recall(query, limit=limit, category="trade")

    async def get_agent_history(
        self, agent_name: str, pair_id: str | None = None, limit: int = 5
    ) -> list[dict[str, Any]]:
        """Get an agent's reasoning history."""
        query = f"Agent {agent_name}"
        if pair_id:
            query += f" on {pair_id}"
        return await self.recall(query, limit=limit, category="agent_reasoning")

    async def remember_market_pattern(
        self, pattern: str, context: str, outcome: str
    ) -> str:
        """Store a recognized market pattern."""
        content = f"Pattern: {pattern}. Context: {context}. Outcome: {outcome}"
        return await self.remember(content, category="pattern")

    # ── Local Fallback ───────────────────────────────────────────────────────

    def _local_search(
        self, query: str, limit: int, category: str | None
    ) -> list[dict[str, Any]]:
        """Simple keyword-based local search fallback."""
        query_lower = query.lower()
        results = []
        for mem in self._local_memories:
            if category and mem.get("metadata", {}).get("category") != category:
                continue
            content = mem.get("content", "").lower()
            # Simple relevance: count keyword matches
            words = query_lower.split()
            score = sum(1 for w in words if w in content) / max(len(words), 1)
            if score > 0:
                results.append({
                    "id": mem["id"],
                    "content": mem["content"],
                    "score": score,
                    "metadata": mem.get("metadata", {}),
                })
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:limit]


def supermemory_mcp_instructions() -> str:
    """Instructions for configuring Supermemory MCP server."""
    return (
        "Configure the Supermemory MCP server in your IDE; NEXUS agents call memory "
        "through the same tool names you expose (remember, recall, forget). "
        "Set NEXUS_SUPERMEMORY_API_KEY in .env for production use."
    )
