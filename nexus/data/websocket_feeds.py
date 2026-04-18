"""WebSocket feeds — Hyperliquid L2 + Binance depth with auto-reconnect."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Callable

import structlog

from nexus.config import get_settings
from nexus.models.market import OrderBookLevel, OrderBookSnapshot, QuoteTick

logger = structlog.get_logger(__name__)


class HyperliquidWebSocketFeed:
    """
    Hyperliquid L2 WebSocket consumer with:
    - Multi-symbol subscription
    - Automatic reconnection with exponential backoff
    - Message parsing and normalization
    - Fan-out to registered handlers
    - Heartbeat monitoring
    """

    def __init__(
        self,
        symbols: list[str] | None = None,
        on_quote: Callable[[QuoteTick], Any] | None = None,
        on_book: Callable[[OrderBookSnapshot], Any] | None = None,
    ) -> None:
        settings = get_settings()
        self._ws_url = settings.hl_ws_url
        self._symbols = symbols or settings.pair_symbols[:10]
        self._on_quote = on_quote
        self._on_book = on_book
        self._ws: Any = None
        self._running = False
        self._reconnect_delay = settings.ws_reconnect_delay
        self._max_reconnect_delay = settings.ws_max_reconnect_delay
        self._ping_interval = settings.ws_ping_interval
        self._last_message_ts: float = 0.0
        self._message_count: int = 0

    async def start(self) -> None:
        """Start WebSocket connection with auto-reconnect."""
        self._running = True
        delay = self._reconnect_delay

        while self._running:
            try:
                await self._connect_and_subscribe()
                delay = self._reconnect_delay  # reset on success
            except Exception as e:
                logger.warning("ws_connection_error", error=str(e), retry_in=delay)
                await asyncio.sleep(delay)
                delay = min(delay * 2, self._max_reconnect_delay)

    async def stop(self) -> None:
        self._running = False
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass

    async def _connect_and_subscribe(self) -> None:
        """Connect and subscribe to L2 book updates."""
        try:
            import websockets
        except ImportError:
            logger.error("websockets_not_installed")
            return

        logger.info("ws_connecting", url=self._ws_url, symbols=self._symbols)

        async with websockets.connect(self._ws_url, ping_interval=self._ping_interval) as ws:
            self._ws = ws

            # Subscribe to L2 book for each symbol
            for symbol in self._symbols:
                sub_msg = {
                    "method": "subscribe",
                    "subscription": {"type": "l2Book", "coin": symbol},
                }
                await ws.send(json.dumps(sub_msg))

            logger.info("ws_subscribed", symbols=self._symbols)

            async for message in ws:
                if not self._running:
                    break
                self._last_message_ts = time.time()
                self._message_count += 1
                await self._handle_message(message)

    async def _handle_message(self, raw: str) -> None:
        """Parse and route incoming WebSocket messages."""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return

        channel = data.get("channel")
        msg_data = data.get("data", {})

        if channel == "l2Book":
            book = self._parse_l2_book(msg_data)
            if book:
                if self._on_book:
                    try:
                        result = self._on_book(book)
                        if asyncio.iscoroutine(result):
                            await result
                    except Exception as e:
                        logger.error("book_handler_error", error=str(e))

                quote = book.to_quote_tick()
                if self._on_quote:
                    try:
                        result = self._on_quote(quote)
                        if asyncio.iscoroutine(result):
                            await result
                    except Exception as e:
                        logger.error("quote_handler_error", error=str(e))

    def _parse_l2_book(self, data: dict[str, Any]) -> OrderBookSnapshot | None:
        """Parse Hyperliquid L2 book message."""
        coin = data.get("coin", "")
        if not coin:
            return None

        levels = data.get("levels", [[], []])
        bids: list[OrderBookLevel] = []
        asks: list[OrderBookLevel] = []

        if len(levels) > 0:
            for lvl in levels[0]:
                bids.append(OrderBookLevel(
                    price=float(lvl.get("px", 0)),
                    size=float(lvl.get("sz", 0)),
                    count=int(lvl.get("n", 1)),
                ))
        if len(levels) > 1:
            for lvl in levels[1]:
                asks.append(OrderBookLevel(
                    price=float(lvl.get("px", 0)),
                    size=float(lvl.get("sz", 0)),
                    count=int(lvl.get("n", 1)),
                ))

        return OrderBookSnapshot(
            instrument_id=f"hyperliquid:{coin}-perp",
            bids=bids,
            asks=asks,
            ts_recv=time.time(),
        )

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and self._running

    @property
    def message_count(self) -> int:
        return self._message_count

    @property
    def last_message_age(self) -> float:
        if self._last_message_ts == 0:
            return float("inf")
        return time.time() - self._last_message_ts


class BinanceFuturesFeed:
    """
    Binance Futures WebSocket feed for depth, trades, and funding.
    Used as secondary data source and for cross-venue comparison.
    """

    BASE_WS = "wss://fstream.binance.com/ws"

    def __init__(
        self,
        symbols: list[str] | None = None,
        on_quote: Callable[[QuoteTick], Any] | None = None,
    ) -> None:
        settings = get_settings()
        self._symbols = [s.lower() for s in (symbols or settings.pair_symbols[:10])]
        self._on_quote = on_quote
        self._running = False
        self._ws: Any = None

    async def start(self) -> None:
        self._running = True
        streams = "/".join(f"{s}usdt@bookTicker" for s in self._symbols)
        url = f"{self.BASE_WS}/{streams}"

        while self._running:
            try:
                import websockets
                async with websockets.connect(url, ping_interval=20) as ws:
                    self._ws = ws
                    logger.info("binance_ws_connected", symbols=self._symbols)
                    async for message in ws:
                        if not self._running:
                            break
                        await self._handle_message(message)
            except Exception as e:
                logger.warning("binance_ws_error", error=str(e))
                await asyncio.sleep(2.0)

    async def stop(self) -> None:
        self._running = False
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass

    async def _handle_message(self, raw: str) -> None:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return

        symbol = data.get("s", "")
        if not symbol:
            return

        # Extract base symbol (BTCUSDT -> BTC)
        base = symbol.replace("USDT", "")

        quote = QuoteTick(
            instrument_id=f"binance:{base}-perp",
            bid=float(data.get("b", 0)),
            ask=float(data.get("a", 0)),
            bid_size=float(data.get("B", 0)),
            ask_size=float(data.get("A", 0)),
            ts_recv=time.time(),
        )

        if self._on_quote:
            try:
                result = self._on_quote(quote)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                pass
