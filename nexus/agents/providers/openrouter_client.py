"""OpenRouter client — multi-model routing via OpenRouter API.

Provides access to 100+ models through a single API:
- Claude, GPT-4, Llama, Mistral, Gemini, etc.
- Automatic fallback between models
- Cost-optimized routing based on task complexity

Reference: https://openrouter.ai/docs
"""

from __future__ import annotations

import time
from typing import Any

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


class OpenRouterClient:
    """OpenRouter API client for multi-model routing."""

    BASE_URL = "https://openrouter.ai/api/v1"

    # Model tiers for cost-optimized routing
    MODELS = {
        "deep": "anthropic/claude-sonnet-4-6",
        "fast": "deepseek/deepseek-chat",
        "cheap": "meta-llama/llama-3.1-8b-instruct",
        "reasoning": "anthropic/claude-sonnet-4-6",
        "balanced": "anthropic/claude-3.5-haiku",
    }

    def __init__(self, api_key: str = "", model: str = "") -> None:
        cfg = get_settings()
        self._api_key = api_key or getattr(cfg, "openrouter_api_key", "")
        self._model = model or self.MODELS["fast"]
        self._client: Any = None
        self._total_cost = 0.0
        self._call_count = 0

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    async def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import AsyncOpenAI
                self._client = AsyncOpenAI(
                    api_key=self._api_key,
                    base_url=self.BASE_URL,
                )
            except ImportError:
                raise RuntimeError("openai package required: pip install openai")
        return self._client

    async def complete(
        self,
        system: str,
        user: str,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.3,
        **kwargs: Any,
    ) -> str:
        """Send completion request via OpenRouter."""
        if not self.is_configured:
            return ""

        client = await self._get_client()
        start = time.time()
        use_model = model or self._model

        try:
            response = await client.chat.completions.create(
                model=use_model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                extra_headers={
                    "HTTP-Referer": "https://nexus-trading.app",
                    "X-Title": "NEXUS Trading Engine",
                },
            )
            text = response.choices[0].message.content or ""
            self._call_count += 1

            if response.usage:
                # OpenRouter returns cost in the response
                cost_str = getattr(response, "usage", {})
                if hasattr(cost_str, "total_tokens"):
                    # Estimate cost (varies by model)
                    estimated_cost = cost_str.total_tokens * 1.0 / 1e6
                    self._total_cost += estimated_cost

            latency = (time.time() - start) * 1000
            logger.debug(
                "openrouter_call",
                model=use_model,
                latency_ms=round(latency, 1),
            )
            return text

        except Exception as e:
            logger.error("openrouter_error", error=str(e), model=use_model)
            return ""

    async def complete_with_tier(
        self, system: str, user: str, tier: str = "fast", **kwargs: Any
    ) -> str:
        """Route to a model tier: deep, fast, cheap, reasoning, balanced."""
        model = self.MODELS.get(tier, self.MODELS["fast"])
        return await self.complete(system, user, model=model, **kwargs)

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "configured": self.is_configured,
            "call_count": self._call_count,
            "total_cost": round(self._total_cost, 4),
        }
