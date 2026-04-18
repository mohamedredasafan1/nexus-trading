"""Hyperliquid REST + WebSocket client — full async integration."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from nexus.config import get_settings
from nexus.models.market import (
    FundingRate, Instrument, InstrumentType, OrderBookLevel,
    OrderBookSnapshot, QuoteTick,
)
from nexus.models.orders import Fill, Order, OrderSide, OrderStatus, OrderType


@dataclass
class HyperliquidConfig:
    """Hyperliquid adapter configuration."""
    network: str = "testnet"
    api_key: str | None = None
    api_secret: str | None = None
    vault_address: str | None = None
    rest_url: str = ""
    ws_url: str = ""
    max_retries: int = 3
    retry_delay: float = 1.0
    rate_limit_per_second: int = 10

    @classmethod
    def from_settings(cls) -> HyperliquidConfig:
        s = get_settings()
        return cls(
            network=s.hyperliquid_network,
            api_key=s.hyperliquid_key,
            api_secret=s.hyperliquid_secret,
            vault_address=s.hyperliquid_vault_address,
            rest_url=s.hl_rest_url,
            ws_url=s.hl_ws_url,
        )


class HyperliquidClient:
    """
    Full async Hyperliquid REST + WebSocket client.
    Handles order placement, position queries, funding rates, and market data.
    """

    def __init__(self, config: HyperliquidConfig | None = None) -> None:
        self.config = config or HyperliquidConfig.from_settings()
        self._http: httpx.AsyncClient | None = None
        self._rate_limiter = asyncio.Semaphore(self.config.rate_limit_per_second)
        self._last_request_ts: float = 0.0
        self._signer: Any = None
        self._init_signer()

    def _init_signer(self) -> None:
        """Initialize EIP-712 signer if credentials are available."""
        if self.config.api_secret:
            try:
                from nexus.core.adapters.eip712_signer import EIP712Signer
                self._signer = EIP712Signer(
                    private_key=self.config.api_secret,
                    network=self.config.network,
                )
            except Exception:
                pass

    async def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                base_url=self.config.rest_url,
                timeout=30.0,
                headers={"Content-Type": "application/json"},
            )
        return self._http

    async def close(self) -> None:
        if self._http and not self._http.is_closed:
            await self._http.aclose()

    # ── REST API Methods ─────────────────────────────────────────────────────

    async def _request(
        self,
        method: str,
        path: str,
        data: dict[str, Any] | None = None,
        signed: bool = False,
    ) -> dict[str, Any] | list[Any]:
        """Make rate-limited HTTP request with retry logic."""
        async with self._rate_limiter:
            http = await self._get_http()

            payload = data or {}
            if signed:
                if not self._signer or not self._signer.is_configured:
                    raise RuntimeError(
                        "Signed request requires EIP-712 signer — "
                        "set NEXUS_HYPERLIQUID_SECRET with your private key"
                    )
                from nexus.core.adapters.eip712_signer import EIP712Signer
                signer: EIP712Signer = self._signer
                action = payload
                nonce = signer._next_nonce()
                action_type = action.get("type", "order")
                signature = ""
                if action_type == "order":
                    orders = action.get("orders", [])
                    if orders:
                        o = orders[0]
                        coin = o.get("coin", "")
                        idx = signer.get_asset_index(coin)
                        if idx is not None:
                            signed_action = signer.sign_order(
                                asset_index=idx,
                                is_buy=o.get("is_buy", True),
                                size=o.get("sz", 0),
                                price=o.get("limit_px", 0) or 0,
                                reduce_only=o.get("reduce_only", False),
                            )
                            signature = signed_action.signature
                            nonce = signed_action.nonce
                elif action_type == "cancel":
                    cancels = action.get("cancels", [])
                    if cancels:
                        c = cancels[0]
                        coin = c.get("coin", "")
                        idx = signer.get_asset_index(coin)
                        if idx is not None:
                            signed_action = signer.sign_cancel(idx, c.get("oid", 0))
                            signature = signed_action.signature

                payload = {
                    "action": action,
                    "nonce": nonce,
                    "signature": {"r": signature[:66], "s": "0x" + signature[66:130], "v": int(signature[130:], 16)} if len(signature) >= 130 else {"raw": signature},
                    "vaultAddress": self.config.vault_address,
                } if signature else payload

            for attempt in range(self.config.max_retries):
                try:
                    if method == "POST":
                        resp = await http.post(path, json=payload)
                    else:
                        resp = await http.get(path, params=payload)
                    resp.raise_for_status()
                    return resp.json()
                except httpx.HTTPStatusError as e:
                    if e.response.status_code == 429:
                        await asyncio.sleep(self.config.retry_delay * (attempt + 1))
                        continue
                    raise
                except (httpx.ConnectError, httpx.ReadTimeout):
                    if attempt < self.config.max_retries - 1:
                        await asyncio.sleep(self.config.retry_delay * (attempt + 1))
                        continue
                    raise
        return {}

    async def get_meta(self) -> dict[str, Any]:
        """Get exchange metadata (instruments, fees, etc)."""
        result = await self._request("POST", "/info", {"type": "meta"})
        return result if isinstance(result, dict) else {"data": result}

    async def get_all_mids(self) -> dict[str, float]:
        """Get all mid prices. Returns {symbol: mid_price}."""
        result = await self._request("POST", "/info", {"type": "allMids"})
        if isinstance(result, dict):
            return {k: float(v) for k, v in result.items()}
        return {}

    async def get_l2_book(self, symbol: str, depth: int = 20) -> OrderBookSnapshot:
        """Get L2 order book snapshot."""
        result = await self._request("POST", "/info", {
            "type": "l2Book",
            "coin": symbol,
        })
        bids: list[OrderBookLevel] = []
        asks: list[OrderBookLevel] = []
        if isinstance(result, dict):
            for level in result.get("levels", [[]])[0] if len(result.get("levels", [])) > 0 else []:
                bids.append(OrderBookLevel(
                    price=float(level.get("px", 0)),
                    size=float(level.get("sz", 0)),
                    count=int(level.get("n", 1)),
                ))
            for level in result.get("levels", [[], []])[1] if len(result.get("levels", [])) > 1 else []:
                asks.append(OrderBookLevel(
                    price=float(level.get("px", 0)),
                    size=float(level.get("sz", 0)),
                    count=int(level.get("n", 1)),
                ))
        return OrderBookSnapshot(
            instrument_id=f"hyperliquid:{symbol}-perp",
            bids=bids[:depth],
            asks=asks[:depth],
            ts_recv=time.time(),
        )

    async def get_user_state(self, address: str | None = None) -> dict[str, Any]:
        """Get user account state (positions, balance, etc)."""
        addr = address or self.config.api_key or ""
        result = await self._request("POST", "/info", {
            "type": "clearinghouseState",
            "user": addr,
        })
        return result if isinstance(result, dict) else {}

    async def get_open_orders(self, address: str | None = None) -> list[dict[str, Any]]:
        """Get all open orders."""
        addr = address or self.config.api_key or ""
        result = await self._request("POST", "/info", {
            "type": "openOrders",
            "user": addr,
        })
        return result if isinstance(result, list) else []

    async def get_user_fills(
        self,
        address: str | None = None,
        start_time: int | None = None,
    ) -> list[dict[str, Any]]:
        """Get recent fills."""
        addr = address or self.config.api_key or ""
        payload: dict[str, Any] = {"type": "userFills", "user": addr}
        if start_time:
            payload["startTime"] = start_time
        result = await self._request("POST", "/info", payload)
        return result if isinstance(result, list) else []

    async def get_funding_rates(self) -> list[FundingRate]:
        """Get current funding rates for all instruments."""
        meta = await self.get_meta()
        rates: list[FundingRate] = []
        universe = meta.get("universe", [])
        for asset_info in universe:
            symbol = asset_info.get("name", "")
            funding_str = asset_info.get("funding", "0")
            try:
                rate = float(funding_str)
            except (ValueError, TypeError):
                rate = 0.0
            rates.append(FundingRate(
                instrument_id=f"hyperliquid:{symbol}-perp",
                rate=rate,
                interval_hours=1.0,  # Hyperliquid hourly funding
                venue="hyperliquid",
            ))
        return rates

    async def get_candles(
        self,
        symbol: str,
        interval: str = "1h",
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Get historical candles."""
        result = await self._request("POST", "/info", {
            "type": "candleSnapshot",
            "req": {"coin": symbol, "interval": interval, "startTime": 0},
        })
        return result if isinstance(result, list) else []

    # ── Order Management ─────────────────────────────────────────────────────

    async def place_order(
        self,
        symbol: str,
        side: OrderSide,
        size: float,
        price: float | None = None,
        order_type: OrderType = OrderType.LIMIT,
        reduce_only: bool = False,
        client_id: str | None = None,
    ) -> dict[str, Any]:
        """Place an order on Hyperliquid."""
        is_buy = side == OrderSide.BUY

        order_payload: dict[str, Any] = {
            "coin": symbol,
            "is_buy": is_buy,
            "sz": size,
            "reduce_only": reduce_only,
            "cloid": client_id,
        }

        if order_type == OrderType.MARKET:
            order_payload["order_type"] = {"market": {}}
        elif order_type in (OrderType.ALO, OrderType.POST_ONLY):
            order_payload["order_type"] = {"limit": {"tif": "Alo"}}
            order_payload["limit_px"] = price
        else:
            order_payload["order_type"] = {"limit": {"tif": "Gtc"}}
            order_payload["limit_px"] = price

        payload = {
            "type": "order",
            "orders": [order_payload],
            "grouping": "na",
        }

        result = await self._request("POST", "/exchange", payload, signed=True)
        return result if isinstance(result, dict) else {"response": result}

    async def cancel_order(self, symbol: str, order_id: str) -> dict[str, Any]:
        """Cancel an order."""
        payload = {
            "type": "cancel",
            "cancels": [{"coin": symbol, "oid": int(order_id)}],
        }
        result = await self._request("POST", "/exchange", payload, signed=True)
        return result if isinstance(result, dict) else {"response": result}

    async def cancel_all_orders(self, symbol: str | None = None) -> dict[str, Any]:
        """Cancel all open orders, optionally for a specific symbol."""
        open_orders = await self.get_open_orders()
        cancels = []
        for order in open_orders:
            if symbol and order.get("coin") != symbol:
                continue
            cancels.append({"coin": order["coin"], "oid": order["oid"]})
        if not cancels:
            return {"cancelled": 0}
        payload = {"type": "cancel", "cancels": cancels}
        result = await self._request("POST", "/exchange", payload, signed=True)
        return result if isinstance(result, dict) else {"cancelled": len(cancels)}

    # ── Position Reconciliation ──────────────────────────────────────────────

    async def reconcile_positions(self, address: str | None = None) -> list[dict[str, Any]]:
        """
        Full position reconciliation on connect.
        Queries clearinghouse state and returns normalized position list.
        No ghost positions — this is the ground truth.
        """
        state = await self.get_user_state(address)
        positions: list[dict[str, Any]] = []

        asset_positions = state.get("assetPositions", [])
        for ap in asset_positions:
            pos = ap.get("position", {})
            symbol = pos.get("coin", "")
            size = float(pos.get("szi", 0))
            entry_px = float(pos.get("entryPx", 0))
            unrealized_pnl = float(pos.get("unrealizedPnl", 0))
            leverage_val = float(pos.get("leverage", {}).get("value", 1))
            liq_px = float(pos.get("liquidationPx", 0) or 0)
            margin = float(pos.get("marginUsed", 0))

            if abs(size) < 1e-12:
                continue

            positions.append({
                "instrument_id": f"hyperliquid:{symbol}-perp",
                "symbol": symbol,
                "side": "long" if size > 0 else "short",
                "quantity": abs(size),
                "entry_price": entry_px,
                "unrealized_pnl": unrealized_pnl,
                "leverage": leverage_val,
                "liquidation_price": liq_px,
                "margin_used": margin,
            })

        return positions

    async def get_account_value(self, address: str | None = None) -> dict[str, float]:
        """Get account value breakdown."""
        state = await self.get_user_state(address)
        margin_summary = state.get("marginSummary", {})
        return {
            "account_value": float(margin_summary.get("accountValue", 0)),
            "total_margin_used": float(margin_summary.get("totalMarginUsed", 0)),
            "total_ntl_pos": float(margin_summary.get("totalNtlPos", 0)),
            "total_raw_usd": float(margin_summary.get("totalRawUsd", 0)),
        }

    # ── Instrument Discovery ─────────────────────────────────────────────────

    async def get_instruments(self) -> list[Instrument]:
        """Get all available perpetual instruments."""
        meta = await self.get_meta()
        instruments: list[Instrument] = []
        for asset in meta.get("universe", []):
            name = asset.get("name", "")
            sz_decimals = int(asset.get("szDecimals", 3))
            instruments.append(Instrument(
                symbol=name,
                venue="hyperliquid",
                instrument_type=InstrumentType.PERP,
                quote_currency="USDC",
                lot_size=10 ** (-sz_decimals),
                maker_fee=-0.0002,
                taker_fee=0.0005,
            ))
        return instruments
