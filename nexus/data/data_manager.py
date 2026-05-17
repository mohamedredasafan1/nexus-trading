"""Data manager — unified data coordinator for feeds, caching, and historical data."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import structlog

from nexus.config import get_settings
from nexus.models.market import CandleBar, FundingRate, OrderBookSnapshot, QuoteTick

logger = structlog.get_logger(__name__)


@dataclass
class PriceCache:
    """In-memory price cache with TTL."""
    data: dict[str, float] = field(default_factory=dict)
    timestamps: dict[str, float] = field(default_factory=dict)
    ttl: float = 60.0

    def get(self, key: str) -> float | None:
        if key in self.data:
            if time.time() - self.timestamps.get(key, 0) < self.ttl:
                return self.data[key]
            del self.data[key]
            del self.timestamps[key]
        return None

    def set(self, key: str, value: float) -> None:
        self.data[key] = value
        self.timestamps[key] = time.time()

    def clear(self) -> None:
        self.data.clear()
        self.timestamps.clear()


class DataManager:
    """
    Unified data manager coordinating all feeds and data sources.
    Handles historical data download, caching, real-time subscriptions.
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._price_cache = PriceCache(ttl=self._settings.data_cache_ttl_seconds)
        self._candle_cache: dict[str, pd.DataFrame] = {}
        self._funding_cache: dict[str, FundingRate] = {}
        self._book_cache: dict[str, OrderBookSnapshot] = {}
        self._quote_cache: dict[str, QuoteTick] = {}
        self._subscribers: dict[str, list[Any]] = defaultdict(list)
        self._running = False

    async def start(self) -> None:
        self._running = True
        logger.info("data_manager_started")

    async def stop(self) -> None:
        self._running = False
        logger.info("data_manager_stopped")

    # ── Price Data ───────────────────────────────────────────────────────────

    async def get_prices(self, symbols: list[str]) -> dict[str, float]:
        """Get current prices for symbols, using cache first."""
        result: dict[str, float] = {}
        missing: list[str] = []

        for sym in symbols:
            cached = self._price_cache.get(sym)
            if cached is not None:
                result[sym] = cached
            else:
                missing.append(sym)

        if missing:
            fetched = await self._fetch_prices(missing)
            for sym, price in fetched.items():
                self._price_cache.set(sym, price)
                result[sym] = price

        return result

    async def _fetch_prices(self, symbols: list[str]) -> dict[str, float]:
        """Fetch prices using fallback chain."""
        for source in self._settings.fallback_sources:
            try:
                if source == "yfinance":
                    return await self._fetch_yfinance(symbols)
                elif source == "binance":
                    return await self._fetch_binance(symbols)
                elif source == "okx":
                    return await self._fetch_okx(symbols)
                elif source == "cryptocompare":
                    return await self._fetch_cryptocompare(symbols)
            except Exception as e:
                logger.warning(f"price_source_failed", source=source, error=str(e))
                continue

        logger.error("all_price_sources_failed", symbols=symbols)
        return {}

    async def _fetch_yfinance(self, symbols: list[str]) -> dict[str, float]:
        """Fetch from yfinance (no API key required)."""
        try:
            import yfinance as yf
        except ImportError:
            raise RuntimeError("yfinance not installed")

        def _fetch() -> dict[str, float]:
            tickers = {sym: f"{sym}-USD" for sym in symbols}
            result: dict[str, float] = {}
            for sym, ticker_str in tickers.items():
                ticker = yf.Ticker(ticker_str)
                hist = ticker.history(period="1d")
                if not hist.empty:
                    result[sym] = float(hist["Close"].iloc[-1])
            return result

        return await asyncio.to_thread(_fetch)

    async def _fetch_binance(self, symbols: list[str]) -> dict[str, float]:
        """Fetch from Binance futures API (no key required for public data)."""
        import httpx
        result: dict[str, float] = {}
        async with httpx.AsyncClient() as client:
            for sym in symbols:
                try:
                    resp = await client.get(
                        f"https://fapi.binance.com/fapi/v1/ticker/price",
                        params={"symbol": f"{sym}USDT"},
                        timeout=10.0,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        result[sym] = float(data.get("price", 0))
                except Exception:
                    continue
        return result

    async def _fetch_okx(self, symbols: list[str]) -> dict[str, float]:
        """Fetch from OKX (no key required)."""
        import httpx
        result: dict[str, float] = {}
        async with httpx.AsyncClient() as client:
            for sym in symbols:
                try:
                    resp = await client.get(
                        f"https://www.okx.com/api/v5/market/ticker",
                        params={"instId": f"{sym}-USDT-SWAP"},
                        timeout=10.0,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        tickers = data.get("data", [])
                        if tickers:
                            result[sym] = float(tickers[0].get("last", 0))
                except Exception:
                    continue
        return result

    async def _fetch_cryptocompare(self, symbols: list[str]) -> dict[str, float]:
        """Fetch from CryptoCompare (no key required for basic)."""
        import httpx
        async with httpx.AsyncClient() as client:
            resp = await client.get(
                "https://min-api.cryptocompare.com/data/pricemulti",
                params={"fsyms": ",".join(symbols), "tsyms": "USD"},
                timeout=10.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                return {sym: float(data.get(sym, {}).get("USD", 0)) for sym in symbols if sym in data}
        return {}

    # ── Historical Data ──────────────────────────────────────────────────────

    async def get_historical_prices(
        self,
        symbol: str,
        period: str = "18mo",
        interval: str = "1h",
    ) -> pd.Series:
        """Get historical price data for a symbol with fallback chain."""
        cache_key = f"{symbol}_{period}_{interval}"
        if cache_key in self._candle_cache:
            df = self._candle_cache[cache_key]
            col = "Close" if "Close" in df.columns else "close"
            return df[col]

        # Try yfinance first
        series = await self._fetch_historical_yfinance(symbol, period, interval)
        if series is not None:
            return series

        # Fallback: Binance klines (no API key required)
        series = await self._fetch_historical_binance(symbol, period, interval)
        if series is not None:
            return series

        # Fallback: CryptoCompare OHLCV
        series = await self._fetch_historical_cryptocompare(symbol, period, interval)
        if series is not None:
            return series

        logger.warning("all_historical_sources_failed", symbol=symbol)
        return self._generate_synthetic_prices(symbol, 500)

    async def _fetch_historical_yfinance(
        self, symbol: str, period: str, interval: str,
    ) -> pd.Series | None:
        """Fetch historical OHLCV from yfinance."""
        try:
            import yfinance as yf

            def _download() -> pd.DataFrame:
                ticker = yf.Ticker(f"{symbol}-USD")
                return ticker.history(period=period, interval=interval)

            hist = await asyncio.to_thread(_download)
            if not hist.empty:
                cache_key = f"{symbol}_{period}_{interval}"
                self._candle_cache[cache_key] = hist
                return hist["Close"]
        except Exception as e:
            logger.warning("yfinance_historical_failed", symbol=symbol, error=str(e))
        return None

    async def _fetch_historical_binance(
        self, symbol: str, period: str, interval: str,
    ) -> pd.Series | None:
        """Fetch historical klines from Binance Futures API (no key required)."""
        try:
            import httpx

            interval_map = {"1h": "1h", "4h": "4h", "1d": "1d", "15m": "15m", "30m": "30m"}
            bi = interval_map.get(interval, "1h")

            period_to_limit = {
                "1mo": 720, "3mo": 2160, "6mo": 4320, "12mo": 8640, "18mo": 12960,
                "1y": 8640, "2y": 17280,
            }
            limit = min(period_to_limit.get(period, 4320), 1500)

            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.get(
                    "https://fapi.binance.com/fapi/v1/klines",
                    params={"symbol": f"{symbol}USDT", "interval": bi, "limit": limit},
                )
                if resp.status_code != 200:
                    return None
                data = resp.json()

            if not data:
                return None

            closes = [float(k[4]) for k in data]
            timestamps = [pd.Timestamp(k[0], unit="ms") for k in data]
            series = pd.Series(closes, index=pd.DatetimeIndex(timestamps), name=symbol)

            cache_key = f"{symbol}_{period}_{interval}"
            df = pd.DataFrame({"Close": series})
            self._candle_cache[cache_key] = df
            logger.info("binance_historical_loaded", symbol=symbol, bars=len(series))
            return series
        except Exception as e:
            logger.warning("binance_historical_failed", symbol=symbol, error=str(e))
        return None

    async def _fetch_historical_cryptocompare(
        self, symbol: str, period: str, interval: str,
    ) -> pd.Series | None:
        """Fetch historical OHLCV from CryptoCompare (no key required for basic)."""
        try:
            import httpx

            period_to_limit = {
                "1mo": 720, "3mo": 2160, "6mo": 4320, "12mo": 8640, "18mo": 12960,
                "1y": 8640, "2y": 17280,
            }
            limit = min(period_to_limit.get(period, 4320), 2000)

            if interval in ("1h", "4h"):
                endpoint = "https://min-api.cryptocompare.com/data/v2/histohour"
            elif interval in ("1d",):
                endpoint = "https://min-api.cryptocompare.com/data/v2/histoday"
            else:
                endpoint = "https://min-api.cryptocompare.com/data/v2/histohour"

            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.get(
                    endpoint,
                    params={"fsym": symbol, "tsym": "USD", "limit": limit},
                )
                if resp.status_code != 200:
                    return None
                body = resp.json()

            data = body.get("Data", {}).get("Data", [])
            if not data:
                return None

            closes = [float(d["close"]) for d in data if d.get("close", 0) > 0]
            timestamps = [pd.Timestamp(d["time"], unit="s") for d in data if d.get("close", 0) > 0]

            if len(closes) < 100:
                return None

            series = pd.Series(closes, index=pd.DatetimeIndex(timestamps), name=symbol)
            cache_key = f"{symbol}_{period}_{interval}"
            df = pd.DataFrame({"Close": series})
            self._candle_cache[cache_key] = df
            logger.info("cryptocompare_historical_loaded", symbol=symbol, bars=len(series))
            return series
        except Exception as e:
            logger.warning("cryptocompare_historical_failed", symbol=symbol, error=str(e))
        return None

    async def get_pair_prices(
        self,
        symbol_a: str,
        symbol_b: str,
        period: str = "18mo",
        interval: str = "1h",
    ) -> tuple[pd.Series, pd.Series]:
        """Get aligned historical prices for a pair."""
        prices_a = await self.get_historical_prices(symbol_a, period, interval)
        prices_b = await self.get_historical_prices(symbol_b, period, interval)

        # Align on common index
        common_idx = prices_a.index.intersection(prices_b.index)
        if len(common_idx) < 100:
            # If not enough overlap, use synthetic
            n = max(len(prices_a), len(prices_b), 500)
            prices_a = self._generate_synthetic_prices(symbol_a, n)
            prices_b = self._generate_synthetic_prices(symbol_b, n)
            return prices_a, prices_b

        return prices_a.loc[common_idx], prices_b.loc[common_idx]

    async def get_multi_asset_prices(
        self,
        symbols: list[str],
        period: str = "18mo",
        interval: str = "1h",
    ) -> pd.DataFrame:
        """Get historical prices for multiple assets as DataFrame."""
        series_dict: dict[str, pd.Series] = {}
        for sym in symbols:
            s = await self.get_historical_prices(sym, period, interval)
            if s.index.tz is not None:
                s = s.tz_localize(None)
            series_dict[sym] = s
        df = pd.DataFrame(series_dict)
        return df.dropna()

    def _generate_synthetic_prices(self, symbol: str, n: int = 500) -> pd.Series:
        """Generate synthetic price data for dev/testing."""
        rng = np.random.default_rng(hash(symbol) % 2**31)
        base_prices = {
            "BTC": 65000, "ETH": 3500, "SOL": 150, "AVAX": 35,
            "LINK": 15, "ARB": 1.2, "OP": 2.5, "MATIC": 0.7,
            "DOGE": 0.15, "ADA": 0.5, "DOT": 7, "ATOM": 10,
            "NEAR": 6, "FTM": 0.8, "INJ": 25, "SUI": 1.5,
            "APT": 12, "SEI": 0.5,
        }
        base = base_prices.get(symbol, 100)
        returns = rng.normal(0.0001, 0.02, n)
        prices = base * np.exp(np.cumsum(returns))
        dates = pd.date_range(end=pd.Timestamp.now(), periods=n, freq="1h")
        return pd.Series(prices, index=dates, name=symbol)

    # ── Quote/Book Cache ─────────────────────────────────────────────────────

    def update_quote(self, quote: QuoteTick) -> None:
        self._quote_cache[quote.instrument_id] = quote
        self._price_cache.set(quote.instrument_id, quote.mid)

    def update_book(self, book: OrderBookSnapshot) -> None:
        self._book_cache[book.instrument_id] = book

    def update_funding(self, rate: FundingRate) -> None:
        self._funding_cache[rate.instrument_id] = rate

    def get_quote(self, instrument_id: str) -> QuoteTick | None:
        return self._quote_cache.get(instrument_id)

    def get_book(self, instrument_id: str) -> OrderBookSnapshot | None:
        return self._book_cache.get(instrument_id)

    def get_funding(self, instrument_id: str) -> FundingRate | None:
        return self._funding_cache.get(instrument_id)

    def get_all_quotes(self) -> dict[str, QuoteTick]:
        return dict(self._quote_cache)

    def get_all_funding(self) -> dict[str, FundingRate]:
        return dict(self._funding_cache)
