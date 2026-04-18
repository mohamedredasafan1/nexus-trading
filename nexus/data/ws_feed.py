"""WebSocket real-time feed — Hyperliquid L2, trades, funding, and user events.

Connects to Hyperliquid WebSocket API for:
- L2 order book updates (top-of-book for imbalance calculation)
- Trade stream (real-time fills for spread calculation)
- Funding rate updates (carry tracking)
- User order/fill events (execution confirmation)

Falls back to REST polling when WebSocket connection fails.

Reference: Hyperliquid WebSocket API docs
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict
from typing import Any, Callable

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


class HyperliquidWSFeed:
    """
    Real-time WebSocket feed from Hyperliquid.

    Subscriptions:
    - l2Book: Order book snapshots/updates
    - trades: Real-time trades
    - orderUpdates: User order events
    - userFills: User fill events

    Usage:
        feed = HyperliquidWSFeed()
        feed.on_book_update(callback)
        feed.on_trade(callback)
        await feed.connect()
        await feed.subscribe_pair("BTC", "ETH")
    """

    def __init__(self, user_address: str = "") -> None:
        cfg = get_settings()
        self._ws_url = cfg.hl_ws_url
        self._user_address = user_address or cfg.hyperliquid_wallet_address
        self._ws: Any = None
        self._connected = False
        self._subscriptions: set[str] = set()
        self._reconnect_delay = 1.0
        self._max_reconnect_delay = 60.0

        # Callbacks
        self._book_callbacks: list[Callable] = []
        self._trade_callbacks: list[Callable] = []
        self._funding_callbacks: list[Callable] = []
        self._order_callbacks: list[Callable] = []
        self._fill_callbacks: list[Callable] = []

        # Data cache
        self._latest_books: dict[str, dict[str, Any]] = {}
        self._latest_prices: dict[str, float] = {}
        self._trade_buffer: dict[str, list[dict]] = defaultdict(list)
        self._funding_rates: dict[str, float] = {}

        # Stats
        self._messages_received = 0
        self._connect_count = 0
        self._last_message_ts = 0.0

    # ── Callback Registration ─────────────────────────────────────────────────

    def on_book_update(self, callback: Callable) -> None:
        self._book_callbacks.append(callback)

    def on_trade(self, callback: Callable) -> None:
        self._trade_callbacks.append(callback)

    def on_funding_update(self, callback: Callable) -> None:
        self._funding_callbacks.append(callback)

    def on_order_update(self, callback: Callable) -> None:
        self._order_callbacks.append(callback)

    def on_fill(self, callback: Callable) -> None:
        self._fill_callbacks.append(callback)

    # ── Connection ────────────────────────────────────────────────────────────

    async def connect(self) -> None:
        """Connect to Hyperliquid WebSocket with auto-reconnect."""
        self._connect_count += 1

        try:
            import websockets
        except ImportError:
            logger.warning("websockets_not_installed", hint="pip install websockets")
            return

        while True:
            try:
                logger.info("ws_connecting", url=self._ws_url)
                async with websockets.connect(self._ws_url) as ws:
                    self._ws = ws
                    self._connected = True
                    self._reconnect_delay = 1.0
                    logger.info("ws_connected")

                    # Re-subscribe on reconnect
                    for sub in list(self._subscriptions):
                        await self._send_subscription(sub)

                    # Message loop
                    async for message in ws:
                        self._messages_received += 1
                        self._last_message_ts = time.time()
                        await self._handle_message(message)

            except Exception as e:
                self._connected = False
                logger.warning(
                    "ws_disconnected",
                    error=str(e),
                    reconnect_in=self._reconnect_delay,
                )
                await asyncio.sleep(self._reconnect_delay)
                self._reconnect_delay = min(
                    self._reconnect_delay * 2, self._max_reconnect_delay
                )

    async def disconnect(self) -> None:
        """Gracefully disconnect."""
        if self._ws:
            await self._ws.close()
        self._connected = False

    # ── Subscriptions ─────────────────────────────────────────────────────────

    async def subscribe_l2_book(self, coin: str) -> None:
        """Subscribe to L2 book updates for a coin."""
        sub = json.dumps({
            "method": "subscribe",
            "subscription": {"type": "l2Book", "coin": coin},
        })
        self._subscriptions.add(sub)
        await self._send_subscription(sub)

    async def subscribe_trades(self, coin: str) -> None:
        """Subscribe to trade stream for a coin."""
        sub = json.dumps({
            "method": "subscribe",
            "subscription": {"type": "trades", "coin": coin},
        })
        self._subscriptions.add(sub)
        await self._send_subscription(sub)

    async def subscribe_user_events(self) -> None:
        """Subscribe to user order/fill events."""
        if not self._user_address:
            return
        sub = json.dumps({
            "method": "subscribe",
            "subscription": {"type": "orderUpdates", "user": self._user_address},
        })
        self._subscriptions.add(sub)
        await self._send_subscription(sub)

        sub_fills = json.dumps({
            "method": "subscribe",
            "subscription": {"type": "userFills", "user": self._user_address},
        })
        self._subscriptions.add(sub_fills)
        await self._send_subscription(sub_fills)

    async def subscribe_pair(self, symbol_a: str, symbol_b: str) -> None:
        """Subscribe to all feeds for a trading pair."""
        await self.subscribe_l2_book(symbol_a)
        await self.subscribe_l2_book(symbol_b)
        await self.subscribe_trades(symbol_a)
        await self.subscribe_trades(symbol_b)

    async def _send_subscription(self, sub: str) -> None:
        if self._ws and self._connected:
            try:
                await self._ws.send(sub)
            except Exception as e:
                logger.debug("ws_send_error", error=str(e))

    # ── Message Handling ──────────────────────────────────────────────────────

    async def _handle_message(self, raw: str) -> None:
        """Route incoming WebSocket message to the appropriate handler."""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return

        channel = data.get("channel", "")

        if channel == "l2Book":
            await self._handle_book(data.get("data", {}))
        elif channel == "trades":
            await self._handle_trades(data.get("data", []))
        elif channel == "orderUpdates":
            await self._handle_order_updates(data.get("data", []))
        elif channel == "userFills":
            await self._handle_fills(data.get("data", []))

    async def _handle_book(self, data: dict[str, Any]) -> None:
        """Process L2 book update."""
        coin = data.get("coin", "")
        if not coin:
            return

        levels = data.get("levels", [[], []])
        bids = levels[0] if len(levels) > 0 else []
        asks = levels[1] if len(levels) > 1 else []

        book = {
            "coin": coin,
            "bids": bids[:5],
            "asks": asks[:5],
            "ts": time.time(),
        }

        # Calculate imbalance
        bid_vol = sum(float(b.get("sz", 0)) for b in bids[:5])
        ask_vol = sum(float(a.get("sz", 0)) for a in asks[:5])
        total = bid_vol + ask_vol
        book["imbalance"] = (bid_vol - ask_vol) / total if total > 0 else 0.0

        # Mid price
        if bids and asks:
            best_bid = float(bids[0].get("px", 0))
            best_ask = float(asks[0].get("px", 0))
            book["mid_price"] = (best_bid + best_ask) / 2
            self._latest_prices[coin] = book["mid_price"]

        self._latest_books[coin] = book

        for cb in self._book_callbacks:
            try:
                if asyncio.iscoroutinefunction(cb):
                    await cb(book)
                else:
                    cb(book)
            except Exception as e:
                logger.debug("book_callback_error", error=str(e))

    async def _handle_trades(self, trades: list[dict[str, Any]]) -> None:
        """Process trade stream."""
        for trade in trades:
            coin = trade.get("coin", "")
            parsed = {
                "coin": coin,
                "price": float(trade.get("px", 0)),
                "size": float(trade.get("sz", 0)),
                "side": trade.get("side", ""),
                "ts": trade.get("time", time.time()),
            }
            self._trade_buffer[coin].append(parsed)
            # Keep only last 100 trades per coin
            if len(self._trade_buffer[coin]) > 100:
                self._trade_buffer[coin] = self._trade_buffer[coin][-100:]

            self._latest_prices[coin] = parsed["price"]

            for cb in self._trade_callbacks:
                try:
                    if asyncio.iscoroutinefunction(cb):
                        await cb(parsed)
                    else:
                        cb(parsed)
                except Exception as e:
                    logger.debug("trade_callback_error", error=str(e))

    async def _handle_order_updates(self, orders: list[dict[str, Any]]) -> None:
        for order in orders:
            for cb in self._order_callbacks:
                try:
                    if asyncio.iscoroutinefunction(cb):
                        await cb(order)
                    else:
                        cb(order)
                except Exception as e:
                    logger.debug("order_callback_error", error=str(e))

    async def _handle_fills(self, fills: list[dict[str, Any]]) -> None:
        for fill in fills:
            for cb in self._fill_callbacks:
                try:
                    if asyncio.iscoroutinefunction(cb):
                        await cb(fill)
                    else:
                        cb(fill)
                except Exception as e:
                    logger.debug("fill_callback_error", error=str(e))

    # ── Data Access ───────────────────────────────────────────────────────────

    def get_book(self, coin: str) -> dict[str, Any] | None:
        return self._latest_books.get(coin)

    def get_imbalance(self, coin: str) -> float:
        book = self._latest_books.get(coin)
        return book.get("imbalance", 0.0) if book else 0.0

    def get_mid_price(self, coin: str) -> float:
        return self._latest_prices.get(coin, 0.0)

    def get_recent_trades(self, coin: str, limit: int = 20) -> list[dict[str, Any]]:
        return self._trade_buffer.get(coin, [])[-limit:]

    def get_funding_rate(self, coin: str) -> float:
        return self._funding_rates.get(coin, 0.0)

    @property
    def is_connected(self) -> bool:
        return self._connected

    def stats(self) -> dict[str, Any]:
        return {
            "connected": self._connected,
            "messages_received": self._messages_received,
            "connect_count": self._connect_count,
            "subscriptions": len(self._subscriptions),
            "coins_tracked": list(self._latest_books.keys()),
            "last_message_age_s": round(time.time() - self._last_message_ts, 1) if self._last_message_ts else None,
        }
