"""Glassnode on-chain metrics — funding, exchange flows, MVRV, SOPR.

Fetches on-chain data from Glassnode API for:
- Exchange net flows (bullish/bearish signal)
- Funding rates aggregated across venues
- MVRV Z-Score for macro regime context
- SOPR (Spent Output Profit Ratio) for market sentiment

Falls back to cached/empty data when API key is not configured.
"""

from __future__ import annotations

import time
from typing import Any

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


class GlassnodeClient:
    """Async client for Glassnode on-chain analytics API."""

    BASE_URL = "https://api.glassnode.com/v1"

    def __init__(self, api_key: str = "") -> None:
        cfg = get_settings()
        self._api_key = api_key or getattr(cfg, "glassnode_api_key", "")
        self._cache: dict[str, tuple[float, Any]] = {}
        self._cache_ttl = 300  # 5 minutes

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
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(
                    f"{self.BASE_URL}{endpoint}",
                    params={"api_key": self._api_key, **(params or {})},
                )
                resp.raise_for_status()
                data = resp.json()
                self._cache[cache_key] = (now, data)
                return data
        except Exception as e:
            logger.debug("glassnode_request_error", endpoint=endpoint, error=str(e))
            return None

    async def get_exchange_net_flows(self, asset: str = "BTC", since: int = 0) -> dict[str, Any]:
        """Get net exchange flows (inflow - outflow). Negative = bullish."""
        data = await self._get(
            "/metrics/transactions/transfers_volume_exchanges_net",
            {"a": asset, "s": since or int(time.time()) - 86400 * 7, "i": "24h"},
        )
        if not data:
            return {"asset": asset, "net_flow": 0.0, "available": False}

        latest = data[-1] if isinstance(data, list) and data else {}
        return {
            "asset": asset,
            "net_flow": latest.get("v", 0.0),
            "ts": latest.get("t", 0),
            "available": True,
        }

    async def get_funding_rates(self, asset: str = "BTC") -> dict[str, Any]:
        """Get aggregated perpetual funding rates."""
        data = await self._get(
            "/metrics/derivatives/futures_funding_rate_perpetual",
            {"a": asset, "i": "1h"},
        )
        if not data:
            return {"asset": asset, "rate": 0.0, "available": False}

        latest = data[-1] if isinstance(data, list) and data else {}
        return {
            "asset": asset,
            "rate": latest.get("v", 0.0),
            "ts": latest.get("t", 0),
            "available": True,
        }

    async def get_mvrv_zscore(self, asset: str = "BTC") -> dict[str, Any]:
        """Get MVRV Z-Score — macro market cycle indicator."""
        data = await self._get(
            "/metrics/market/mvrv_z_score",
            {"a": asset, "i": "24h"},
        )
        if not data:
            return {"asset": asset, "z_score": 0.0, "available": False}

        latest = data[-1] if isinstance(data, list) and data else {}
        return {
            "asset": asset,
            "z_score": latest.get("v", 0.0),
            "ts": latest.get("t", 0),
            "signal": (
                "overvalued" if latest.get("v", 0) > 7
                else "undervalued" if latest.get("v", 0) < 0
                else "neutral"
            ),
            "available": True,
        }

    async def get_sopr(self, asset: str = "BTC") -> dict[str, Any]:
        """Get SOPR (Spent Output Profit Ratio). >1 = profit taking, <1 = capitulation."""
        data = await self._get(
            "/metrics/indicators/sopr",
            {"a": asset, "i": "24h"},
        )
        if not data:
            return {"asset": asset, "sopr": 1.0, "available": False}

        latest = data[-1] if isinstance(data, list) and data else {}
        sopr = latest.get("v", 1.0)
        return {
            "asset": asset,
            "sopr": sopr,
            "signal": "profit_taking" if sopr > 1.05 else "capitulation" if sopr < 0.95 else "neutral",
            "available": True,
        }

    async def get_summary(self, asset: str = "BTC") -> dict[str, Any]:
        """Get combined on-chain summary for an asset."""
        if not self.is_configured:
            return {"asset": asset, "available": False}

        import asyncio
        flows, funding, mvrv, sopr = await asyncio.gather(
            self.get_exchange_net_flows(asset),
            self.get_funding_rates(asset),
            self.get_mvrv_zscore(asset),
            self.get_sopr(asset),
        )
        return {
            "asset": asset,
            "exchange_flows": flows,
            "funding": funding,
            "mvrv": mvrv,
            "sopr": sopr,
            "available": True,
        }
