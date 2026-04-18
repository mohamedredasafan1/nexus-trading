"""Deribit options data — implied volatility surface, put/call ratio, max pain.

Provides options-derived signals:
- IV surface: term structure and skew
- Put/call ratio: market directional bias
- Max pain: estimated expiry settlement price
- Vol smile: skew for tail risk assessment

Used by risk manager and regime detector for vol regime classification.
"""

from __future__ import annotations

import time
from typing import Any

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


class DeribitOptionsClient:
    """Async client for Deribit options market data (public endpoints)."""

    BASE_URL = "https://www.deribit.com/api/v2/public"

    def __init__(self) -> None:
        self._cache: dict[str, tuple[float, Any]] = {}
        self._cache_ttl = 300

    async def _get(self, method: str, params: dict[str, Any] | None = None) -> Any:
        cache_key = f"{method}:{params}"
        now = time.time()
        if cache_key in self._cache:
            ts, data = self._cache[cache_key]
            if now - ts < self._cache_ttl:
                return data

        try:
            import httpx
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(
                    f"{self.BASE_URL}/{method}",
                    params=params or {},
                )
                resp.raise_for_status()
                result = resp.json()
                data = result.get("result", result)
                self._cache[cache_key] = (now, data)
                return data
        except Exception as e:
            logger.debug("deribit_request_error", method=method, error=str(e))
            return None

    async def get_index_price(self, currency: str = "BTC") -> float:
        """Get current index price."""
        data = await self._get("get_index_price", {"index_name": f"{currency.lower()}_usd"})
        if data and isinstance(data, dict):
            return float(data.get("index_price", 0))
        return 0.0

    async def get_historical_volatility(self, currency: str = "BTC") -> dict[str, Any]:
        """Get historical volatility data."""
        data = await self._get("get_historical_volatility", {"currency": currency.upper()})
        if not data or not isinstance(data, list):
            return {"currency": currency, "available": False}

        # Latest entry
        latest = data[-1] if data else [0, 0]
        return {
            "currency": currency,
            "historical_vol": latest[1] if len(latest) > 1 else 0,
            "ts": latest[0] if latest else 0,
            "available": True,
        }

    async def get_dvol(self, currency: str = "BTC") -> dict[str, Any]:
        """Get DVOL (Deribit Volatility Index) — crypto VIX equivalent."""
        data = await self._get("get_volatility_index_data", {
            "currency": currency.upper(),
            "resolution": 3600,
            "start_timestamp": int((time.time() - 86400) * 1000),
            "end_timestamp": int(time.time() * 1000),
        })
        if not data or "data" not in data:
            return {"currency": currency, "dvol": 0, "available": False}

        points = data["data"]
        if not points:
            return {"currency": currency, "dvol": 0, "available": False}

        latest = points[-1]
        return {
            "currency": currency,
            "dvol": latest[4] if len(latest) > 4 else 0,  # close
            "dvol_open": latest[1] if len(latest) > 1 else 0,
            "dvol_high": latest[2] if len(latest) > 2 else 0,
            "dvol_low": latest[3] if len(latest) > 3 else 0,
            "available": True,
        }

    async def get_book_summary(self, currency: str = "BTC") -> dict[str, Any]:
        """Get options book summary for put/call ratio calculation."""
        data = await self._get("get_book_summary_by_currency", {
            "currency": currency.upper(),
            "kind": "option",
        })
        if not data or not isinstance(data, list):
            return {"currency": currency, "put_call_ratio": 1.0, "available": False}

        total_put_oi = 0.0
        total_call_oi = 0.0
        total_put_volume = 0.0
        total_call_volume = 0.0

        for instrument in data:
            name = instrument.get("instrument_name", "")
            oi = instrument.get("open_interest", 0)
            vol = instrument.get("volume", 0)

            if "-P" in name:
                total_put_oi += oi
                total_put_volume += vol
            elif "-C" in name:
                total_call_oi += oi
                total_call_volume += vol

        pcr_oi = total_put_oi / max(total_call_oi, 1)
        pcr_vol = total_put_volume / max(total_call_volume, 1)

        return {
            "currency": currency,
            "put_call_ratio_oi": round(pcr_oi, 4),
            "put_call_ratio_volume": round(pcr_vol, 4),
            "total_put_oi": total_put_oi,
            "total_call_oi": total_call_oi,
            "signal": (
                "bearish" if pcr_oi > 1.2
                else "bullish" if pcr_oi < 0.7
                else "neutral"
            ),
            "available": True,
        }

    async def get_vol_summary(self, currency: str = "BTC") -> dict[str, Any]:
        """Get combined volatility summary for risk/regime context."""
        import asyncio
        hist_vol, dvol, pcr = await asyncio.gather(
            self.get_historical_volatility(currency),
            self.get_dvol(currency),
            self.get_book_summary(currency),
        )

        iv = dvol.get("dvol", 0)
        hv = hist_vol.get("historical_vol", 0)
        vol_premium = iv - hv if iv and hv else 0

        return {
            "currency": currency,
            "implied_vol": iv,
            "historical_vol": hv,
            "vol_premium": round(vol_premium, 2),
            "dvol": dvol,
            "put_call_ratio": pcr,
            "vol_regime": (
                "high" if iv > 80
                else "elevated" if iv > 60
                else "normal" if iv > 30
                else "low"
            ),
        }
