"""Agent base class — memory, tracing, structured I/O, retry logic."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

import structlog

from nexus.agents.llm_clients import LLMClient, get_deep_client, get_fast_client

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class AgentContext:
    """Input context for an agent run."""
    pair: tuple[str, str] = ("", "")
    z_score: float = 0.0
    spread_value: float = 0.0
    hedge_ratio: float = 1.0
    price_a: float = 0.0
    price_b: float = 0.0
    regime: str = "unknown"
    half_life: float = 0.0
    correlation: float = 0.0
    adf_pvalue: float = 1.0
    funding_rate_a: float = 0.0
    funding_rate_b: float = 0.0
    book_imbalance_a: float = 0.0
    book_imbalance_b: float = 0.0
    recent_trades: list[dict] = field(default_factory=list)
    memory_snippets: list[str] = field(default_factory=list)
    research_brief: str = ""
    additional_data: dict[str, Any] = field(default_factory=dict)

    def to_market_context_str(self) -> str:
        """Format as a string for LLM prompts."""
        parts = [
            f"PAIR: {self.pair[0]}/{self.pair[1]}",
            f"Z-Score: {self.z_score:.3f}",
            f"Spread: {self.spread_value:.6f}",
            f"Hedge Ratio: {self.hedge_ratio:.4f}",
            f"Half-Life: {self.half_life:.1f} bars",
            f"Correlation: {self.correlation:.3f}",
            f"ADF p-value: {self.adf_pvalue:.4f}",
            f"Regime: {self.regime}",
            f"Prices: {self.pair[0]}=${self.price_a:.2f}, {self.pair[1]}=${self.price_b:.2f}",
            f"Funding: {self.pair[0]}={self.funding_rate_a:.6f}, {self.pair[1]}={self.funding_rate_b:.6f}",
            f"Book Imbalance: {self.pair[0]}={self.book_imbalance_a:.3f}, {self.pair[1]}={self.book_imbalance_b:.3f}",
        ]
        if self.memory_snippets:
            parts.append(f"\nRELEVANT MEMORY:\n" + "\n".join(f"- {s}" for s in self.memory_snippets[:5]))
        if self.research_brief:
            parts.append(f"\nRESEARCH BRIEF:\n{self.research_brief[:1000]}")
        return "\n".join(parts)


@dataclass(slots=True)
class AgentResult:
    """Output from an agent run."""
    agent_name: str = ""
    stance: str = "hold"                   # "trade", "hold", "reduce", "close"
    confidence: float = 0.5                # 0-1
    reasoning: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    tokens_used: int = 0
    cost_usd: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "stance": self.stance,
            "confidence": round(self.confidence, 3),
            "reasoning": self.reasoning[:500],
            "latency_ms": round(self.latency_ms, 1),
            "error": self.error,
        }


class BaseAgent:
    """
    Base class for all NEXUS agents.
    Provides LLM integration, memory hooks, tracing, and retry logic.
    """

    name: str = "base"
    description: str = ""
    use_deep_model: bool = False          # True = Claude, False = DeepSeek

    def __init__(
        self,
        deep_model: LLMClient | None = None,
        fast_model: LLMClient | None = None,
    ) -> None:
        self._deep = deep_model
        self._fast = fast_model
        self._run_count = 0
        self._total_latency_ms = 0.0

    @property
    def deep(self) -> LLMClient:
        if self._deep is None:
            self._deep = get_deep_client()
        return self._deep

    @property
    def fast(self) -> LLMClient:
        if self._fast is None:
            self._fast = get_fast_client()
        return self._fast

    @property
    def llm(self) -> LLMClient:
        """Primary LLM for this agent."""
        return self.deep if self.use_deep_model else self.fast

    async def run(self, context: AgentContext) -> AgentResult:
        """Execute the agent. Override _analyze() in subclasses."""
        start = time.time()
        self._run_count += 1

        try:
            result = await self._analyze(context)
            result.agent_name = self.name
            result.latency_ms = (time.time() - start) * 1000
            self._total_latency_ms += result.latency_ms

            logger.info(
                "agent_completed",
                agent=self.name,
                stance=result.stance,
                confidence=result.confidence,
                latency_ms=round(result.latency_ms, 1),
            )
            return result

        except Exception as e:
            latency = (time.time() - start) * 1000
            logger.error("agent_error", agent=self.name, error=str(e))
            return AgentResult(
                agent_name=self.name,
                stance="hold",
                confidence=0.1,
                reasoning=f"Agent error: {str(e)}",
                latency_ms=latency,
                error=str(e),
            )

    async def _analyze(self, context: AgentContext) -> AgentResult:
        """Override this in subclasses. Core analysis logic."""
        raise NotImplementedError

    async def _llm_call(
        self,
        system: str,
        user: str,
        use_deep: bool | None = None,
    ) -> str:
        """Make an LLM call with the appropriate model."""
        client = self.deep if (use_deep or self.use_deep_model) else self.fast
        return await client.complete(system, user)

    def _parse_json_response(self, text: str) -> dict[str, Any]:
        """Extract JSON from LLM response."""
        # Try direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try to find JSON in text
        for start_char, end_char in [("{", "}"), ("[", "]")]:
            start = text.find(start_char)
            end = text.rfind(end_char)
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start:end + 1])
                except json.JSONDecodeError:
                    pass

        return {"raw_text": text}

    def _extract_stance(self, text: str) -> str:
        """Extract trade stance from LLM response."""
        text_lower = text.lower()
        if any(w in text_lower for w in ["trade", "enter", "open", "buy", "sell"]):
            return "trade"
        if any(w in text_lower for w in ["close", "exit", "flatten"]):
            return "close"
        if any(w in text_lower for w in ["reduce", "trim", "decrease"]):
            return "reduce"
        return "hold"

    def _extract_confidence(self, text: str) -> float:
        """Extract confidence score from LLM response."""
        text_lower = text.lower()
        # Check for explicit tier mentions
        for digit, score in [("5", 0.9), ("4", 0.75), ("3", 0.55), ("2", 0.35), ("1", 0.15)]:
            if f"tier {digit}" in text_lower or f"tier: {digit}" in text_lower:
                return score
            if f"confidence: {digit}" in text_lower:
                return score

        # Check for words
        if "very high" in text_lower or "extremely" in text_lower:
            return 0.9
        if "high" in text_lower and "not high" not in text_lower:
            return 0.75
        if "moderate" in text_lower or "medium" in text_lower:
            return 0.55
        if "low" in text_lower and "very low" not in text_lower:
            return 0.35
        if "very low" in text_lower:
            return 0.15

        return 0.5
