from __future__ import annotations

from typing import Any, Protocol


class AgentContext(dict[str, Any]):
    """Typed alias for swarm payload."""


class NexusAgent(Protocol):
    name: str

    async def run(self, ctx: dict[str, Any]) -> dict[str, Any]: ...
