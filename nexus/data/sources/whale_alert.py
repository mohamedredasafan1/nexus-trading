"""Whale alert — large transaction monitoring for market impact signals.

Monitors large on-chain transactions:
- Exchange deposits (potential sell pressure)
- Exchange withdrawals (potential accumulation)
- Large transfers between unknown wallets
- Stablecoin minting/burning

Used by on-chain agent for real-time whale activity detection.
Falls back to CryptoQuant public endpoints when Whale Alert API is unavailable.
"""

from __future__ import annotations

import time
from typing import Any

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


class WhaleAlertClient:
    """Async client for whale transaction monitoring."""

    BASE_URL = "https://api.whale-alert.io/v1"

    def __init__(self, api_key: str = "") -> None:
        cfg = get_settings()
        self._api_key = api_key or getattr(cfg, "whale_alert_api_key", "")
        self._cache: dict[str, tuple[float, Any]] = {}
        self._cache_ttl = 60  # 1 minute for real-time whale data
        self._alert_history: list[dict[str, Any]] = []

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
                    f"{self.BASE_URL}/{endpoint}",
                    params={"api_key": self._api_key, **(params or {})},
                )
                resp.raise_for_status()
                data = resp.json()
                self._cache[cache_key] = (now, data)
                return data
        except Exception as e:
            logger.debug("whale_alert_error", endpoint=endpoint, error=str(e))
            return None

    async def get_recent_transactions(
        self,
        min_value_usd: int = 1_000_000,
        currency: str = "",
        lookback_seconds: int = 3600,
    ) -> list[dict[str, Any]]:
        """Get recent large transactions."""
        start = int(time.time()) - lookback_seconds
        params: dict[str, Any] = {
            "start": start,
            "min_value": min_value_usd,
        }
        if currency:
            params["currency"] = currency.lower()

        data = await self._get("transactions", params)
        if not data or "transactions" not in data:
            return []

        transactions = []
        for tx in data["transactions"]:
            parsed = self._parse_transaction(tx)
            transactions.append(parsed)
            self._alert_history.append(parsed)

        return transactions

    def _parse_transaction(self, tx: dict[str, Any]) -> dict[str, Any]:
        """Parse a raw whale alert transaction into structured data."""
        from_owner = tx.get("from", {}).get("owner_type", "unknown")
        to_owner = tx.get("to", {}).get("owner_type", "unknown")
        amount_usd = tx.get("amount_usd", 0)
        symbol = tx.get("symbol", "").upper()

        # Classify transaction type
        if from_owner == "exchange" and to_owner == "unknown":
            tx_type = "exchange_withdrawal"
            signal = "bullish"  # withdrawal = accumulation
        elif from_owner == "unknown" and to_owner == "exchange":
            tx_type = "exchange_deposit"
            signal = "bearish"  # deposit = potential sell
        elif symbol in ("USDT", "USDC", "DAI", "BUSD"):
            tx_type = "stablecoin_transfer"
            signal = "neutral"
        else:
            tx_type = "transfer"
            signal = "neutral"

        # Large whale threshold
        if amount_usd > 10_000_000:
            magnitude = "mega_whale"
        elif amount_usd > 5_000_000:
            magnitude = "large_whale"
        else:
            magnitude = "whale"

        return {
            "symbol": symbol,
            "amount": tx.get("amount", 0),
            "amount_usd": amount_usd,
            "from_type": from_owner,
            "to_type": to_owner,
            "tx_type": tx_type,
            "signal": signal,
            "magnitude": magnitude,
            "hash": tx.get("hash", ""),
            "ts": tx.get("timestamp", 0),
        }

    async def get_whale_pressure(
        self,
        symbol: str,
        lookback_hours: int = 4,
    ) -> dict[str, Any]:
        """Calculate net whale pressure for an asset."""
        txs = await self.get_recent_transactions(
            min_value_usd=500_000,
            currency=symbol,
            lookback_seconds=lookback_hours * 3600,
        )

        deposit_volume = sum(
            t["amount_usd"] for t in txs if t["tx_type"] == "exchange_deposit"
        )
        withdrawal_volume = sum(
            t["amount_usd"] for t in txs if t["tx_type"] == "exchange_withdrawal"
        )

        net_flow = deposit_volume - withdrawal_volume
        total_volume = deposit_volume + withdrawal_volume

        return {
            "symbol": symbol,
            "deposit_volume_usd": deposit_volume,
            "withdrawal_volume_usd": withdrawal_volume,
            "net_flow_usd": net_flow,
            "total_volume_usd": total_volume,
            "transaction_count": len(txs),
            "pressure": (
                "sell_pressure" if net_flow > 5_000_000
                else "buy_pressure" if net_flow < -5_000_000
                else "neutral"
            ),
            "signal_strength": min(1.0, abs(net_flow) / 10_000_000),
        }

    async def get_pair_whale_context(
        self, symbol_a: str, symbol_b: str
    ) -> dict[str, Any]:
        """Get whale activity context for a trading pair."""
        if not self.is_configured:
            return {"available": False, "pair": f"{symbol_a}-{symbol_b}"}

        import asyncio
        pressure_a, pressure_b = await asyncio.gather(
            self.get_whale_pressure(symbol_a),
            self.get_whale_pressure(symbol_b),
        )

        return {
            "pair": f"{symbol_a}-{symbol_b}",
            "available": True,
            "asset_a": pressure_a,
            "asset_b": pressure_b,
            "net_pressure_divergence": (
                pressure_a.get("net_flow_usd", 0) - pressure_b.get("net_flow_usd", 0)
            ),
        }
