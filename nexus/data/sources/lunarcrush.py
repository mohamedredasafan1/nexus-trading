"""LunarCrush social sentiment — crypto social media analytics.

Fetches social sentiment data for:
- Galaxy Score (overall social sentiment)
- AltRank (relative altcoin ranking)
- Social volume (mentions/engagement)
- Sentiment score (bullish/bearish tone)

Used by the sentiment agent for social signal augmentation.
"""

from __future__ import annotations

import time
from typing import Any

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


class LunarCrushClient:
    """Async client for LunarCrush social analytics API."""

    BASE_URL = "https://lunarcrush.com/api4/public"

    def __init__(self, api_key: str = "") -> None:
        cfg = get_settings()
        self._api_key = api_key or getattr(cfg, "lunarcrush_api_key", "")
        self._cache: dict[str, tuple[float, Any]] = {}
        self._cache_ttl = 600  # 10 minutes

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    async def _get(self, endpoint: str, params: dict[str, Any] | None = None) -> Any:
        cache_key = f"{endpoint}:{params}"
        now = time.time()
        if cache_key in self._cache:
            ts, data = self._cache[cache_key]
            if now - ts < self._cache_ttl:
                return data

        if not self.is_configured:
            return None

        try:
            import httpx
            headers = {"Authorization": f"Bearer {self._api_key}"}
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(
                    f"{self.BASE_URL}{endpoint}",
                    params=params or {},
                    headers=headers,
                )
                resp.raise_for_status()
                data = resp.json()
                self._cache[cache_key] = (now, data)
                return data
        except Exception as e:
            logger.debug("lunarcrush_request_error", endpoint=endpoint, error=str(e))
            return None

    async def get_coin_sentiment(self, symbol: str) -> dict[str, Any]:
        """Get sentiment data for a specific coin."""
        data = await self._get(f"/coins/{symbol.lower()}/v1")
        if not data or "data" not in data:
            return {
                "symbol": symbol,
                "sentiment": 0.5,
                "galaxy_score": 0,
                "social_volume": 0,
                "available": False,
            }

        coin = data["data"]
        return {
            "symbol": symbol,
            "galaxy_score": coin.get("galaxy_score", 0),
            "alt_rank": coin.get("alt_rank", 0),
            "social_volume": coin.get("social_volume", 0),
            "social_score": coin.get("social_score", 0),
            "sentiment": coin.get("sentiment", 50) / 100.0,
            "bullish_pct": coin.get("tweet_sentiment_impact_bullish", 0),
            "bearish_pct": coin.get("tweet_sentiment_impact_bearish", 0),
            "news_sentiment": coin.get("news_sentiment", 0.5),
            "available": True,
        }

    async def get_pair_sentiment(self, symbol_a: str, symbol_b: str) -> dict[str, Any]:
        """Get comparative sentiment between two assets."""
        import asyncio
        sent_a, sent_b = await asyncio.gather(
            self.get_coin_sentiment(symbol_a),
            self.get_coin_sentiment(symbol_b),
        )

        if not sent_a.get("available") or not sent_b.get("available"):
            return {
                "pair": f"{symbol_a}-{symbol_b}",
                "available": False,
                "sentiment_spread": 0.0,
            }

        spread = sent_a.get("sentiment", 0.5) - sent_b.get("sentiment", 0.5)
        galaxy_spread = sent_a.get("galaxy_score", 0) - sent_b.get("galaxy_score", 0)

        return {
            "pair": f"{symbol_a}-{symbol_b}",
            "available": True,
            "sentiment_a": sent_a,
            "sentiment_b": sent_b,
            "sentiment_spread": round(spread, 4),
            "galaxy_spread": galaxy_spread,
            "social_divergence": abs(spread) > 0.2,
            "signal": (
                "bullish_a" if spread > 0.15
                else "bearish_a" if spread < -0.15
                else "neutral"
            ),
        }

    async def get_trending(self, limit: int = 20) -> list[dict[str, Any]]:
        """Get trending coins by social volume."""
        data = await self._get("/coins/list/v2", {"sort": "galaxy_score", "limit": limit})
        if not data or "data" not in data:
            return []

        return [
            {
                "symbol": c.get("symbol", ""),
                "name": c.get("name", ""),
                "galaxy_score": c.get("galaxy_score", 0),
                "alt_rank": c.get("alt_rank", 0),
                "social_volume": c.get("social_volume", 0),
            }
            for c in data["data"][:limit]
        ]
