"""Model router — intelligent LLM provider selection with failover.

Routes requests to the best available provider based on:
- Task type (deep analysis vs fast classification)
- Cost budget (daily spend cap)
- Provider availability (health checks)
- Fallback chain: primary → secondary → mock

Reference: AI-Trader multi-model routing pattern
"""

from __future__ import annotations

import time
from typing import Any

import structlog

from nexus.config import get_settings
from nexus.agents.llm_clients import (
    AnthropicClient,
    DeepSeekClient,
    OpenAIClient,
    GroqClient,
    LLMClient,
)

logger = structlog.get_logger(__name__)


class ModelRouter:
    """
    Intelligent LLM routing with cost management and failover.

    Provider priority for deep tasks:   Groq (deepseek-r1) → Anthropic → OpenAI
    Provider priority for fast tasks:   Groq (llama-3.3-70b) → DeepSeek → Anthropic
    Provider priority for cheap tasks:  Groq (llama-3.1-8b) → DeepSeek
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._anthropic = AnthropicClient()
        self._deepseek = DeepSeekClient()
        self._openai = OpenAIClient()
        self._groq: GroqClient | None = None
        self._groq_deep: GroqClient | None = None
        self._groq_cheap: GroqClient | None = None
        self._openrouter: Any = None

        # Cost tracking
        self._daily_cost = 0.0
        self._daily_cost_reset_ts = time.time()
        self._call_count = 0
        self._fallback_count = 0

        # Provider health
        self._provider_failures: dict[str, int] = {}

        # Initialize Groq clients if configured
        if self._settings.groq_api_key:
            self._groq = GroqClient(model=self._settings.fast_model)
            self._groq_deep = GroqClient(model=self._settings.deep_think_model)
            self._groq_cheap = GroqClient(model=self._settings.cheap_model)

        # Initialize OpenRouter if configured
        try:
            from nexus.agents.providers.openrouter_client import OpenRouterClient
            self._openrouter = OpenRouterClient()
        except Exception:
            pass

    @property
    def daily_cost_limit(self) -> float:
        return getattr(self._settings, "llm_max_daily_cost_usd", 5.0)

    @property
    def is_over_budget(self) -> bool:
        self._maybe_reset_daily_cost()
        return self._daily_cost >= self.daily_cost_limit

    def _maybe_reset_daily_cost(self) -> None:
        now = time.time()
        if now - self._daily_cost_reset_ts > 86400:
            self._daily_cost = 0.0
            self._daily_cost_reset_ts = now

    async def complete(
        self,
        system: str,
        user: str,
        task_type: str = "fast",
        max_tokens: int = 4096,
        temperature: float = 0.3,
        **kwargs: Any,
    ) -> str:
        """
        Route a completion request to the best available provider.

        task_type: "deep" | "fast" | "cheap"
        """
        self._call_count += 1

        # Budget guard — force cheap model
        if self.is_over_budget:
            logger.warning("llm_over_budget", daily_cost=self._daily_cost, limit=self.daily_cost_limit)
            task_type = "cheap"

        providers = self._get_provider_chain(task_type)

        for provider_name, provider in providers:
            if self._provider_failures.get(provider_name, 0) > 5:
                continue  # Skip providers with too many recent failures

            try:
                result = await provider.complete(
                    system, user,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    **kwargs,
                )
                if result:
                    # Reset failure count on success
                    self._provider_failures[provider_name] = 0
                    return result
            except Exception as e:
                self._provider_failures[provider_name] = (
                    self._provider_failures.get(provider_name, 0) + 1
                )
                self._fallback_count += 1
                logger.warning(
                    "provider_fallback",
                    provider=provider_name,
                    error=str(e),
                    fallback_count=self._fallback_count,
                )

        # All providers failed — return mock
        logger.error("all_providers_failed", task_type=task_type)
        return AnthropicClient()._mock_response(system, user)

    def _get_provider_chain(
        self, task_type: str
    ) -> list[tuple[str, LLMClient]]:
        """Get ordered provider chain based on task type."""
        if task_type == "deep":
            chain: list[tuple[str, Any]] = []
            if self._groq_deep:
                chain.append(("groq_deep", self._groq_deep))
            chain.append(("anthropic", self._anthropic))
            if self._openrouter and self._openrouter.is_configured:
                chain.append(("openrouter", self._openrouter))
            chain.append(("openai", self._openai))
            return chain

        elif task_type == "cheap":
            chain: list[tuple[str, Any]] = []
            if self._groq_cheap:
                chain.append(("groq_cheap", self._groq_cheap))
            if self._openrouter and self._openrouter.is_configured:
                chain.append(("openrouter_cheap", self._openrouter))
            chain.append(("deepseek", self._deepseek))
            return chain

        else:  # "fast" (default)
            chain: list[tuple[str, Any]] = []
            if self._groq:
                chain.append(("groq", self._groq))
            chain.append(("deepseek", self._deepseek))
            if self._openrouter and self._openrouter.is_configured:
                chain.append(("openrouter", self._openrouter))
            chain.append(("anthropic", self._anthropic))
            return chain

    def get_deep_client(self) -> LLMClient:
        """Get the primary deep analysis client."""
        if self._groq_deep:
            return self._groq_deep
        return self._anthropic

    def get_fast_client(self) -> LLMClient:
        """Get the primary fast task client."""
        if self._groq:
            return self._groq
        return self._deepseek

    def stats(self) -> dict[str, Any]:
        self._maybe_reset_daily_cost()
        result = {
            "total_calls": self._call_count,
            "fallback_count": self._fallback_count,
            "daily_cost_usd": round(self._daily_cost, 4),
            "daily_limit_usd": self.daily_cost_limit,
            "over_budget": self.is_over_budget,
            "provider_failures": dict(self._provider_failures),
            "anthropic_usage": self._anthropic.usage.to_dict(),
            "deepseek_usage": self._deepseek.usage.to_dict(),
        }
        if self._groq:
            result["groq_usage"] = self._groq.usage.to_dict()
        return result


# Singleton
_router: ModelRouter | None = None


def get_model_router() -> ModelRouter:
    global _router
    if _router is None:
        _router = ModelRouter()
    return _router
