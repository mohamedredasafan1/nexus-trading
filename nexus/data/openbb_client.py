"""OpenBB data client — macro, equity, and crypto fundamental data via OpenBB Platform.

Wraps OpenBB-finance/OpenBB REST API and MCP server for:
- Macro indicators (CPI, PPI, FOMC)
- Crypto market overview (global market cap, dominance)
- Equity fundamentals (for cross-market correlation signals)
- ETF flows (for institutional sentiment)

Reference: https://github.com/OpenBB-finance/OpenBB
"""

from __future__ import annotations

import time
from typing import Any

import httpx
import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


class OpenBBClient:
    """
    OpenBB Platform REST bridge + MCP server integration.
    Production: uses OpenBB MCP server spawned alongside NEXUS.
    Fallback: direct REST calls to OpenBB Platform API.
    """

    def __init__(self, base_url: str | None = None) -> None:
        cfg = get_settings()
        self.base_url = base_url or getattr(cfg, "openbb_base_url", "")
        self._cache: dict[str, tuple[float, Any]] = {}
        self._cache_ttl = 300  # 5 minutes

    def _cached(self, key: str) -> Any | None:
        if key in self._cache:
            ts, val = self._cache[key]
            if time.time() - ts < self._cache_ttl:
                return val
        return None

    def _set_cache(self, key: str, val: Any) -> None:
        self._cache[key] = (time.time(), val)

    # ── Crypto Market ────────────────────────────────────────────────────────

    async def crypto_market_overview(self) -> dict[str, Any]:
        """Global crypto market overview — total market cap, BTC dominance, etc."""
        cached = self._cached("crypto_overview")
        if cached:
            return cached

        if not self.base_url:
            return self._fallback_crypto_overview()

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                r = await client.get(f"{self.base_url}/crypto/overview")
                r.raise_for_status()
                data = r.json()
                self._set_cache("crypto_overview", data)
                return data
        except Exception as e:
            logger.warning("openbb_crypto_error", error=str(e))
            return self._fallback_crypto_overview()

    def _fallback_crypto_overview(self) -> dict[str, Any]:
        return {
            "source": "fallback",
            "note": "Configure OpenBB base URL for live data",
            "total_market_cap_usd": 0,
            "btc_dominance_pct": 0,
            "eth_dominance_pct": 0,
            "fear_greed_index": 50,
        }

    async def crypto_price(self, symbol: str) -> dict[str, Any]:
        """Fetch crypto price data from OpenBB."""
        if not self.base_url:
            return {"symbol": symbol, "source": "fallback", "price": 0}

        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.get(f"{self.base_url}/crypto/price/{symbol}")
            r.raise_for_status()
            return r.json()

    # ── Macro Indicators ─────────────────────────────────────────────────────

    async def macro_cpi(self, country: str = "united_states") -> dict[str, Any]:
        """Consumer Price Index — inflation indicator."""
        cached = self._cached(f"cpi_{country}")
        if cached:
            return cached

        if not self.base_url:
            return {"indicator": "CPI", "country": country, "source": "fallback"}

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                r = await client.get(
                    f"{self.base_url}/economy/cpi",
                    params={"country": country},
                )
                r.raise_for_status()
                data = r.json()
                self._set_cache(f"cpi_{country}", data)
                return data
        except Exception as e:
            logger.warning("openbb_cpi_error", error=str(e))
            return {"indicator": "CPI", "country": country, "error": str(e)}

    async def macro_fed_rate(self) -> dict[str, Any]:
        """Federal Reserve interest rate decisions."""
        cached = self._cached("fed_rate")
        if cached:
            return cached

        if not self.base_url:
            return {"indicator": "fed_rate", "source": "fallback"}

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                r = await client.get(f"{self.base_url}/economy/fred_rate")
                r.raise_for_status()
                data = r.json()
                self._set_cache("fed_rate", data)
                return data
        except Exception as e:
            logger.warning("openbb_fed_error", error=str(e))
            return {"indicator": "fed_rate", "error": str(e)}

    async def macro_calendar(self, days_ahead: int = 7) -> list[dict[str, Any]]:
        """Economic calendar — upcoming macro events."""
        if not self.base_url:
            return [{"note": "Configure OpenBB for live macro calendar"}]

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                r = await client.get(
                    f"{self.base_url}/economy/calendar",
                    params={"days_ahead": days_ahead},
                )
                r.raise_for_status()
                return r.json()
        except Exception as e:
            logger.warning("openbb_calendar_error", error=str(e))
            return []

    # ── Equity / Cross-Market ────────────────────────────────────────────────

    async def fetch_equity(self, symbol: str) -> dict[str, Any]:
        """Fetch equity price/fundamentals for cross-market correlation."""
        if not self.base_url:
            return {"symbol": symbol, "source": "fallback"}

        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.get(f"{self.base_url}/equity/price/{symbol}")
            r.raise_for_status()
            return r.json()

    async def etf_flows(self, symbol: str = "BITO") -> dict[str, Any]:
        """ETF fund flows — institutional crypto sentiment."""
        if not self.base_url:
            return {"symbol": symbol, "source": "fallback"}

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                r = await client.get(
                    f"{self.base_url}/etf/holdings",
                    params={"symbol": symbol},
                )
                r.raise_for_status()
                return r.json()
        except Exception as e:
            logger.warning("openbb_etf_error", error=str(e))
            return {"symbol": symbol, "error": str(e)}

    # ── Research Context for Agents ──────────────────────────────────────────

    async def build_macro_context(self) -> dict[str, Any]:
        """
        Build comprehensive macro context for DeepResearch agent.
        Combines crypto overview, CPI, fed rate, and calendar.
        """
        import asyncio
        results = await asyncio.gather(
            self.crypto_market_overview(),
            self.macro_cpi(),
            self.macro_fed_rate(),
            self.macro_calendar(days_ahead=3),
            return_exceptions=True,
        )
        return {
            "crypto_overview": results[0] if not isinstance(results[0], Exception) else {},
            "cpi": results[1] if not isinstance(results[1], Exception) else {},
            "fed_rate": results[2] if not isinstance(results[2], Exception) else {},
            "upcoming_events": results[3] if not isinstance(results[3], Exception) else [],
            "ts": time.time(),
        }


def openbb_mcp_launch_hint() -> str | None:
    """Return MCP launch command if configured."""
    return get_settings().openbb_mcp_command
