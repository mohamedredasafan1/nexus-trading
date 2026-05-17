"""LLM clients — unified interface for Claude, DeepSeek, OpenAI."""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


class LLMClient(Protocol):
    """Protocol for LLM clients used by agents."""
    async def complete(self, system: str, user: str, **kwargs: Any) -> str: ...


@dataclass(slots=True)
class LLMUsage:
    """Token usage tracking for cost management."""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    model: str = ""

    @property
    def cost_per_1k_tokens(self) -> float:
        if self.total_tokens == 0:
            return 0.0
        return (self.cost_usd / self.total_tokens) * 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "latency_ms": self.latency_ms,
            "model": self.model,
        }


class AnthropicClient:
    """Claude API client for deep analysis."""

    PRICING = {
        "claude-sonnet-4-6-20250415": {"input": 3.0 / 1e6, "output": 15.0 / 1e6},
        "claude-sonnet-4-20250514": {"input": 3.0 / 1e6, "output": 15.0 / 1e6},
        "claude-3-5-haiku-20241022": {"input": 0.8 / 1e6, "output": 4.0 / 1e6},
    }

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self._api_key = api_key or get_settings().anthropic_api_key
        self._model = model or get_settings().deep_think_model
        self._client: Any = None
        self._total_usage = LLMUsage()

    async def _get_client(self) -> Any:
        if self._client is None:
            try:
                import anthropic
                self._client = anthropic.AsyncAnthropic(api_key=self._api_key)
            except ImportError:
                raise RuntimeError("anthropic package required: pip install anthropic")
        return self._client

    async def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 4096,
        temperature: float = 0.3,
        **kwargs: Any,
    ) -> str:
        """Send completion request to Claude."""
        if not self._api_key:
            return self._mock_response(system, user)

        client = await self._get_client()
        start = time.time()

        try:
            response = await client.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            text = response.content[0].text if response.content else ""
            latency = (time.time() - start) * 1000

            # Track usage
            usage = response.usage
            pricing = self.PRICING.get(self._model, {"input": 3.0 / 1e6, "output": 15.0 / 1e6})
            cost = usage.input_tokens * pricing["input"] + usage.output_tokens * pricing["output"]

            self._total_usage.input_tokens += usage.input_tokens
            self._total_usage.output_tokens += usage.output_tokens
            self._total_usage.total_tokens += usage.input_tokens + usage.output_tokens
            self._total_usage.cost_usd += cost
            self._total_usage.latency_ms = latency

            from nexus.runtime.state import runtime_state
            runtime_state.record_llm_call(cost)

            logger.debug("anthropic_call", model=self._model, tokens=usage.input_tokens + usage.output_tokens, cost=round(cost, 4))
            return text

        except Exception as e:
            logger.error("anthropic_error", error=str(e))
            return self._mock_response(system, user)

    def _mock_response(self, system: str, user: str) -> str:
        """Fallback mock response for dev/testing without API keys."""
        if "risk" in system.lower() and "veto" in system.lower():
            return json.dumps({"veto": False, "reason": "No extreme risk detected in dev mode."})
        if "bullish" in system.lower() or "convergence" in system.lower():
            return "Based on historical spread behavior and current z-score deviation, convergence is likely within 12-24 bars. The half-life of mean reversion supports this thesis."
        if "bearish" in system.lower() or "divergence" in system.lower():
            return "Structural factors suggest potential regime change. Monitor correlation stability and funding rate divergence."
        if "portfolio" in system.lower() or "decide" in system.lower():
            return "DECISION: hold. Current signals are mixed. Wait for clearer regime signal before committing capital."
        if "confidence" in system.lower() or "tier" in system.lower():
            return "3"
        if "regime" in system.lower():
            return json.dumps({"regime": "mean_reverting", "confidence": 0.65})
        if "sentiment" in system.lower():
            return json.dumps({"sentiment": "neutral", "fear_greed": 55, "confidence": 0.5})
        return "Analysis complete. Moderate conviction based on available data in development mode."

    @property
    def usage(self) -> LLMUsage:
        return self._total_usage


class DeepSeekClient:
    """DeepSeek API client for fast tasks (uses OpenAI-compatible API)."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self._api_key = api_key or get_settings().deepseek_api_key
        self._model = model or get_settings().fast_model
        self._base_url = get_settings().deepseek_base_url
        self._client: Any = None
        self._total_usage = LLMUsage()

    async def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import AsyncOpenAI
                self._client = AsyncOpenAI(
                    api_key=self._api_key or "sk-placeholder",
                    base_url=self._base_url,
                )
            except ImportError:
                raise RuntimeError("openai package required: pip install openai")
        return self._client

    async def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 2048,
        temperature: float = 0.3,
        **kwargs: Any,
    ) -> str:
        if not self._api_key:
            return AnthropicClient()._mock_response(system, user)

        client = await self._get_client()
        start = time.time()

        try:
            response = await client.chat.completions.create(
                model=self._model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            text = response.choices[0].message.content or ""
            latency = (time.time() - start) * 1000

            if response.usage:
                cost = response.usage.total_tokens * 0.27 / 1e6  # DeepSeek pricing
                self._total_usage.total_tokens += response.usage.total_tokens
                self._total_usage.cost_usd += cost
                from nexus.runtime.state import runtime_state
                runtime_state.record_llm_call(cost)

            return text
        except Exception as e:
            logger.error("deepseek_error", error=str(e))
            return AnthropicClient()._mock_response(system, user)

    @property
    def usage(self) -> LLMUsage:
        return self._total_usage


class OpenAIClient:
    """OpenAI fallback client."""

    def __init__(self, api_key: str | None = None, model: str = "gpt-4o") -> None:
        self._api_key = api_key or get_settings().openai_api_key
        self._model = model
        self._client: Any = None

    async def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import AsyncOpenAI
                self._client = AsyncOpenAI(api_key=self._api_key)
            except ImportError:
                raise RuntimeError("openai package required: pip install openai")
        return self._client

    async def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 4096,
        temperature: float = 0.3,
        **kwargs: Any,
    ) -> str:
        if not self._api_key:
            return AnthropicClient()._mock_response(system, user)
        client = await self._get_client()
        try:
            response = await client.chat.completions.create(
                model=self._model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            logger.error("openai_error", error=str(e))
            return AnthropicClient()._mock_response(system, user)


class GroqClient:
    """Groq API client — fast inference via OpenAI-compatible API."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self._api_key = api_key or get_settings().groq_api_key
        self._model = model or get_settings().fast_model
        self._base_url = get_settings().groq_base_url
        self._client: Any = None
        self._total_usage = LLMUsage()

    async def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import AsyncOpenAI
                self._client = AsyncOpenAI(
                    api_key=self._api_key or "sk-placeholder",
                    base_url=self._base_url,
                )
            except ImportError:
                raise RuntimeError("openai package required: pip install openai")
        return self._client

    async def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 4096,
        temperature: float = 0.3,
        **kwargs: Any,
    ) -> str:
        if not self._api_key:
            return AnthropicClient()._mock_response(system, user)

        client = await self._get_client()
        start = time.time()

        try:
            response = await client.chat.completions.create(
                model=self._model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            text = response.choices[0].message.content or ""
            # Strip reasoning model thinking tags (e.g., Qwen3, DeepSeek-R1)
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
            latency = (time.time() - start) * 1000

            if response.usage:
                self._total_usage.total_tokens += response.usage.total_tokens
                self._total_usage.input_tokens += response.usage.prompt_tokens
                self._total_usage.output_tokens += response.usage.completion_tokens
                self._total_usage.latency_ms = latency
                from nexus.runtime.state import runtime_state
                runtime_state.record_llm_call(0.0)

            logger.debug("groq_call", model=self._model, tokens=response.usage.total_tokens if response.usage else 0, latency_ms=round(latency, 1))
            return text
        except Exception as e:
            logger.error("groq_error", error=str(e))
            return AnthropicClient()._mock_response(system, user)

    @property
    def usage(self) -> LLMUsage:
        return self._total_usage


def get_deep_client() -> "GroqClient | AnthropicClient":
    """Get the deep-think LLM client (Groq preferred, Anthropic fallback)."""
    cfg = get_settings()
    if cfg.groq_api_key:
        return GroqClient(model=cfg.deep_think_model)
    return AnthropicClient()


def get_fast_client() -> "GroqClient | DeepSeekClient":
    """Get the fast LLM client (Groq preferred, DeepSeek fallback)."""
    cfg = get_settings()
    if cfg.groq_api_key:
        return GroqClient(model=cfg.fast_model)
    return DeepSeekClient()


def get_fallback_client() -> OpenAIClient:
    """Get the fallback LLM client (OpenAI)."""
    return OpenAIClient()
