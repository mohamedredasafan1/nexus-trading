"""CCXT secondary venue adapter — unified exchange access for fallback data and cross-venue arb."""

from __future__ import annotations

import asyncio
from typing import Any

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


class CCXTVenueAdapter:
    """
    Wraps `ccxt.pro` async interface for secondary venue data and order routing.
    Primary venue is Hyperliquid (native adapter); CCXT covers Binance, OKX, Bybit, etc.

    Usage:
        adapter = CCXTVenueAdapter(exchange_id="binance")
        await adapter.connect()
        ticker = await adapter.fetch_ticker("BTC/USDT:USDT")
        book = await adapter.fetch_order_book("ETH/USDT:USDT", limit=20)
        funding = await adapter.fetch_funding_rate("BTC/USDT:USDT")
    """

    def __init__(
        self,
        exchange_id: str = "binance",
        *,
        api_key: str = "",
        secret: str = "",
        sandbox: bool = False,
    ) -> None:
        self.exchange_id = exchange_id
        self._api_key = api_key
        self._secret = secret
        self._sandbox = sandbox
        self._exchange: Any = None

    async def connect(self) -> None:
        """Initialize CCXT pro exchange connection."""
        try:
            import ccxt.pro as ccxtpro
        except ImportError:
            import ccxt as ccxtpro  # type: ignore[no-redef]
            logger.warning("ccxt.pro not installed, using sync ccxt fallback")

        exchange_class = getattr(ccxtpro, self.exchange_id, None)
        if exchange_class is None:
            raise ValueError(f"Unknown exchange: {self.exchange_id}")

        config: dict[str, Any] = {
            "enableRateLimit": True,
            "options": {"defaultType": "swap"},  # perpetual futures
        }
        if self._api_key:
            config["apiKey"] = self._api_key
            config["secret"] = self._secret
        if self._sandbox:
            config["sandbox"] = True

        self._exchange = exchange_class(config)
        await self._exchange.load_markets()
        logger.info(
            "ccxt_connected",
            exchange=self.exchange_id,
            markets=len(self._exchange.markets),
        )

    async def close(self) -> None:
        if self._exchange:
            await self._exchange.close()
            self._exchange = None

    # ── Market Data ──────────────────────────────────────────────────────────

    async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        """Fetch latest ticker for a symbol (e.g., 'BTC/USDT:USDT')."""
        assert self._exchange, "Call connect() first"
        return await self._exchange.fetch_ticker(symbol)

    async def fetch_order_book(
        self, symbol: str, limit: int = 20
    ) -> dict[str, Any]:
        """Fetch L2 order book snapshot."""
        assert self._exchange, "Call connect() first"
        return await self._exchange.fetch_order_book(symbol, limit=limit)

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1h",
        limit: int = 500,
        since: int | None = None,
    ) -> list[list[float]]:
        """Fetch OHLCV candles: [[timestamp, O, H, L, C, V], ...]."""
        assert self._exchange, "Call connect() first"
        return await self._exchange.fetch_ohlcv(
            symbol, timeframe=timeframe, limit=limit, since=since
        )

    async def fetch_funding_rate(self, symbol: str) -> dict[str, Any]:
        """Fetch current funding rate for a perp."""
        assert self._exchange, "Call connect() first"
        return await self._exchange.fetch_funding_rate(symbol)

    async def fetch_funding_rate_history(
        self, symbol: str, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Fetch historical funding rates."""
        assert self._exchange, "Call connect() first"
        return await self._exchange.fetch_funding_rate_history(
            symbol, limit=limit
        )

    # ── Cross-Venue Spread ───────────────────────────────────────────────────

    async def fetch_cross_venue_funding(
        self, symbols: list[str]
    ) -> dict[str, dict[str, float]]:
        """
        Fetch funding rates for multiple symbols to detect cross-venue divergence.
        Returns {symbol: {rate, predicted_rate, timestamp}}.
        """
        results: dict[str, dict[str, float]] = {}
        for sym in symbols:
            try:
                fr = await self.fetch_funding_rate(sym)
                results[sym] = {
                    "rate": float(fr.get("fundingRate", 0) or 0),
                    "predicted_rate": float(
                        fr.get("nextFundingRate", 0) or 0
                    ),
                    "timestamp": float(fr.get("fundingTimestamp", 0) or 0),
                }
            except Exception as e:
                logger.warning("ccxt_funding_error", symbol=sym, error=str(e))
        return results

    async def watch_order_book(self, symbol: str, limit: int = 20) -> dict[str, Any]:
        """Watch order book via WebSocket (ccxt.pro only)."""
        assert self._exchange, "Call connect() first"
        if hasattr(self._exchange, "watch_order_book"):
            return await self._exchange.watch_order_book(symbol, limit=limit)
        # Fallback to REST polling
        return await self.fetch_order_book(symbol, limit=limit)

    async def watch_ticker(self, symbol: str) -> dict[str, Any]:
        """Watch ticker via WebSocket (ccxt.pro only)."""
        assert self._exchange, "Call connect() first"
        if hasattr(self._exchange, "watch_ticker"):
            return await self._exchange.watch_ticker(symbol)
        return await self.fetch_ticker(symbol)

    # ── Order Routing (for secondary venue execution) ────────────────────────

    async def create_limit_order(
        self,
        symbol: str,
        side: str,
        amount: float,
        price: float,
        *,
        reduce_only: bool = False,
        post_only: bool = True,
    ) -> dict[str, Any]:
        """Place a limit order on the secondary venue."""
        assert self._exchange, "Call connect() first"
        params: dict[str, Any] = {}
        if reduce_only:
            params["reduceOnly"] = True
        if post_only:
            params["postOnly"] = True
        return await self._exchange.create_limit_order(
            symbol, side, amount, price, params=params
        )

    async def create_market_order(
        self,
        symbol: str,
        side: str,
        amount: float,
        *,
        reduce_only: bool = False,
    ) -> dict[str, Any]:
        """Place a market order on the secondary venue."""
        assert self._exchange, "Call connect() first"
        params: dict[str, Any] = {}
        if reduce_only:
            params["reduceOnly"] = True
        return await self._exchange.create_market_order(
            symbol, side, amount, params=params
        )

    async def cancel_order(self, order_id: str, symbol: str) -> dict[str, Any]:
        """Cancel an open order."""
        assert self._exchange, "Call connect() first"
        return await self._exchange.cancel_order(order_id, symbol)

    async def fetch_positions(self, symbols: list[str] | None = None) -> list[dict[str, Any]]:
        """Fetch open positions."""
        assert self._exchange, "Call connect() first"
        return await self._exchange.fetch_positions(symbols)

    # ── Utilities ────────────────────────────────────────────────────────────

    def normalize_symbol(self, base: str, quote: str = "USDT") -> str:
        """Convert NEXUS pair format to CCXT symbol: 'BTC' -> 'BTC/USDT:USDT'."""
        return f"{base}/{quote}:{quote}"

    def available_markets(self) -> list[str]:
        """List all available perpetual futures markets."""
        if not self._exchange:
            return []
        return [
            s for s, m in self._exchange.markets.items()
            if m.get("swap", False) and m.get("active", True)
        ]
