"""CCXT multi-venue router — secondary venue routing via CCXT unified API.

Provides failover and venue arbitrage across Binance, Bybit, OKX, and others.
Primary venue (Hyperliquid) uses the native adapter; this handles all secondaries.

Reference: CCXT (30+ venues unified API)
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


@dataclass
class VenueConfig:
    """Configuration for a secondary trading venue."""
    name: str
    exchange_id: str  # CCXT exchange identifier
    api_key: str = ""
    secret: str = ""
    testnet: bool = False
    enabled: bool = True
    priority: int = 10  # Lower = higher priority
    max_leverage: float = 20.0
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0


@dataclass
class RouteResult:
    """Result of a routed order or data request."""
    venue: str
    success: bool
    data: Any = None
    error: str = ""
    latency_ms: float = 0.0


class CCXTRouter:
    """
    Multi-venue order routing and data fetching via CCXT.

    Features:
    - Automatic failover: if primary venue fails, routes to secondary
    - Best-price routing: compare prices across venues before execution
    - Venue arbitrage detection: identify cross-venue price discrepancies
    - Funding rate comparison: fetch rates from all venues for carry analysis
    - OHLCV data aggregation: backfill from secondary venues when primary gaps
    """

    def __init__(self, venues: list[VenueConfig] | None = None) -> None:
        self._exchanges: dict[str, Any] = {}
        self._venues = venues or self._default_venues()
        self._ccxt_available = False

        try:
            import ccxt
            self._ccxt = ccxt
            self._ccxt_available = True
        except ImportError:
            logger.info("ccxt_not_installed", hint="pip install ccxt")
            return

        for v in sorted(self._venues, key=lambda x: x.priority):
            if not v.enabled:
                continue
            try:
                exchange_class = getattr(self._ccxt, v.exchange_id)
                config: dict[str, Any] = {
                    "apiKey": v.api_key,
                    "secret": v.secret,
                    "enableRateLimit": True,
                    "options": {"defaultType": "swap"},  # Perpetual futures
                }
                if v.testnet:
                    config["sandbox"] = True
                exchange = exchange_class(config)
                self._exchanges[v.name] = exchange
                logger.info("ccxt_venue_connected", venue=v.name, exchange=v.exchange_id)
            except Exception as e:
                logger.warning("ccxt_venue_error", venue=v.name, error=str(e))

    def _default_venues(self) -> list[VenueConfig]:
        cfg = get_settings()
        venues = []
        # Binance Futures
        binance_key = getattr(cfg, "binance_api_key", "")
        if binance_key:
            venues.append(VenueConfig(
                name="binance",
                exchange_id="binance",
                api_key=binance_key,
                secret=getattr(cfg, "binance_secret", ""),
                priority=1,
                maker_fee_bps=2.0,
                taker_fee_bps=4.0,
            ))
        # Bybit
        bybit_key = getattr(cfg, "bybit_api_key", "")
        if bybit_key:
            venues.append(VenueConfig(
                name="bybit",
                exchange_id="bybit",
                api_key=bybit_key,
                secret=getattr(cfg, "bybit_secret", ""),
                priority=2,
                maker_fee_bps=1.0,
                taker_fee_bps=6.0,
            ))
        # OKX
        okx_key = getattr(cfg, "okx_api_key", "")
        if okx_key:
            venues.append(VenueConfig(
                name="okx",
                exchange_id="okx",
                api_key=okx_key,
                secret=getattr(cfg, "okx_secret", ""),
                priority=3,
            ))
        # Public-only venues (no key needed for data)
        venues.append(VenueConfig(name="binance_pub", exchange_id="binance", priority=5))
        venues.append(VenueConfig(name="bybit_pub", exchange_id="bybit", priority=6))
        return venues

    # ── Data Fetching ────────────────────────────────────────────────────────

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1h",
        limit: int = 500,
        venue: str | None = None,
    ) -> RouteResult:
        """Fetch OHLCV data from best available venue."""
        for name, exchange in self._get_ordered_exchanges(venue):
            try:
                t0 = time.time()
                data = await asyncio.to_thread(exchange.fetch_ohlcv, symbol, timeframe, None, limit)
                return RouteResult(
                    venue=name,
                    success=True,
                    data=data,
                    latency_ms=(time.time() - t0) * 1000,
                )
            except Exception as e:
                logger.debug("ccxt_ohlcv_failover", venue=name, error=str(e))
                continue
        return RouteResult(venue="none", success=False, error="All venues failed")

    async def fetch_ticker(
        self, symbol: str, venue: str | None = None
    ) -> RouteResult:
        """Fetch current ticker from best available venue."""
        for name, exchange in self._get_ordered_exchanges(venue):
            try:
                t0 = time.time()
                data = await asyncio.to_thread(exchange.fetch_ticker, symbol)
                return RouteResult(
                    venue=name,
                    success=True,
                    data=data,
                    latency_ms=(time.time() - t0) * 1000,
                )
            except Exception as e:
                logger.debug("ccxt_ticker_failover", venue=name, error=str(e))
                continue
        return RouteResult(venue="none", success=False, error="All venues failed")

    async def fetch_funding_rates(
        self, symbols: list[str]
    ) -> dict[str, dict[str, float]]:
        """Fetch funding rates from all venues for comparison."""
        results: dict[str, dict[str, float]] = {}
        for name, exchange in self._exchanges.items():
            rates: dict[str, float] = {}
            for symbol in symbols:
                try:
                    info = await asyncio.to_thread(exchange.fetch_funding_rate, symbol)
                    rates[symbol] = float(info.get("fundingRate", 0))
                except Exception:
                    continue
            if rates:
                results[name] = rates
        return results

    async def fetch_order_book(
        self, symbol: str, limit: int = 20, venue: str | None = None
    ) -> RouteResult:
        """Fetch order book from best available venue."""
        for name, exchange in self._get_ordered_exchanges(venue):
            try:
                t0 = time.time()
                data = await asyncio.to_thread(exchange.fetch_order_book, symbol, limit)
                return RouteResult(
                    venue=name,
                    success=True,
                    data=data,
                    latency_ms=(time.time() - t0) * 1000,
                )
            except Exception as e:
                logger.debug("ccxt_ob_failover", venue=name, error=str(e))
                continue
        return RouteResult(venue="none", success=False, error="All venues failed")

    # ── Order Execution ──────────────────────────────────────────────────────

    async def submit_order(
        self,
        symbol: str,
        side: str,
        amount: float,
        price: float | None = None,
        order_type: str = "limit",
        venue: str | None = None,
        leverage: float = 1.0,
    ) -> RouteResult:
        """Submit an order to the specified or best venue."""
        for name, exchange in self._get_ordered_exchanges(venue):
            try:
                # Set leverage first
                try:
                    exchange.set_leverage(int(leverage), symbol)
                except Exception:
                    pass  # Not all exchanges support this

                t0 = time.time()
                if order_type == "market":
                    order = await asyncio.to_thread(exchange.create_order, symbol, "market", side, amount)
                else:
                    if price is None:
                        raise ValueError("Price required for limit orders")
                    order = await asyncio.to_thread(exchange.create_order, symbol, "limit", side, amount, price)

                logger.info(
                    "ccxt_order_submitted",
                    venue=name,
                    symbol=symbol,
                    side=side,
                    amount=amount,
                    latency_ms=round((time.time() - t0) * 1000, 1),
                )
                return RouteResult(
                    venue=name,
                    success=True,
                    data=order,
                    latency_ms=(time.time() - t0) * 1000,
                )
            except Exception as e:
                logger.warning("ccxt_order_failover", venue=name, error=str(e))
                continue
        return RouteResult(venue="none", success=False, error="All venues failed for order")

    async def cancel_order(
        self, order_id: str, symbol: str, venue: str
    ) -> RouteResult:
        """Cancel an order on a specific venue."""
        exchange = self._exchanges.get(venue)
        if not exchange:
            return RouteResult(venue=venue, success=False, error=f"Unknown venue: {venue}")
        try:
            result = await asyncio.to_thread(exchange.cancel_order, order_id, symbol)
            return RouteResult(venue=venue, success=True, data=result)
        except Exception as e:
            return RouteResult(venue=venue, success=False, error=str(e))

    async def fetch_positions(self, venue: str | None = None) -> RouteResult:
        """Fetch open positions from venue."""
        for name, exchange in self._get_ordered_exchanges(venue):
            try:
                positions = await asyncio.to_thread(exchange.fetch_positions)
                active = [p for p in positions if float(p.get("contracts", 0)) > 0]
                return RouteResult(venue=name, success=True, data=active)
            except Exception as e:
                logger.debug("ccxt_positions_failover", venue=name, error=str(e))
                continue
        return RouteResult(venue="none", success=False, error="All venues failed")

    # ── Venue Arbitrage ──────────────────────────────────────────────────────

    async def check_venue_arb(
        self, symbol: str, min_spread_bps: float = 5.0
    ) -> dict[str, Any] | None:
        """Check for price arbitrage opportunities across venues."""
        prices: dict[str, dict[str, float]] = {}
        for name, exchange in self._exchanges.items():
            try:
                ticker = exchange.fetch_ticker(symbol)
                prices[name] = {
                    "bid": float(ticker.get("bid", 0)),
                    "ask": float(ticker.get("ask", 0)),
                }
            except Exception:
                continue

        if len(prices) < 2:
            return None

        # Find best bid (highest) and best ask (lowest)
        best_bid_venue = max(prices, key=lambda v: prices[v]["bid"])
        best_ask_venue = min(prices, key=lambda v: prices[v]["ask"])

        best_bid = prices[best_bid_venue]["bid"]
        best_ask = prices[best_ask_venue]["ask"]

        if best_ask == 0:
            return None

        spread_bps = (best_bid - best_ask) / best_ask * 10000

        if spread_bps >= min_spread_bps:
            return {
                "symbol": symbol,
                "buy_venue": best_ask_venue,
                "buy_price": best_ask,
                "sell_venue": best_bid_venue,
                "sell_price": best_bid,
                "spread_bps": round(spread_bps, 2),
                "estimated_profit_pct": round((best_bid - best_ask) / best_ask * 100, 4),
                "all_prices": prices,
            }
        return None

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _get_ordered_exchanges(
        self, preferred: str | None = None
    ) -> list[tuple[str, Any]]:
        """Get exchanges in priority order, with preferred venue first."""
        if preferred and preferred in self._exchanges:
            result = [(preferred, self._exchanges[preferred])]
            result.extend(
                (n, e) for n, e in self._exchanges.items() if n != preferred
            )
            return result
        return list(self._exchanges.items())

    def available_venues(self) -> list[str]:
        return list(self._exchanges.keys())

    def summary(self) -> dict[str, Any]:
        return {
            "ccxt_available": self._ccxt_available,
            "venues": self.available_venues(),
            "venue_count": len(self._exchanges),
        }
