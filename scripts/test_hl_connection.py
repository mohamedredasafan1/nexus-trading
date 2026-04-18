#!/usr/bin/env python3
"""Hyperliquid testnet connection validation script.

Tests:
    1. REST API: fetch exchange metadata + instrument list
    2. REST API: fetch L2 order book for ETH
    3. REST API: fetch all mid prices
    4. WebSocket: connect, subscribe to ETH L2 book, receive one update
    5. (Optional) EIP-712: sign a test order if private key is configured

Usage:
    python scripts/test_hl_connection.py
    python scripts/test_hl_connection.py --mainnet
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

# Add project root to path
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


TESTNET_REST = "https://api.hyperliquid-testnet.xyz"
MAINNET_REST = "https://api.hyperliquid.xyz"
TESTNET_WS = "wss://api.hyperliquid-testnet.xyz/ws"
MAINNET_WS = "wss://api.hyperliquid.xyz/ws"


async def test_rest_meta(base_url: str) -> dict:
    """Test 1: Fetch exchange metadata."""
    import httpx
    print("\n[1/5] Fetching exchange metadata...")
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(f"{base_url}/info", json={"type": "meta"})
        resp.raise_for_status()
        data = resp.json()

    universe = data.get("universe", [])
    print(f"  OK — {len(universe)} perpetual instruments available")
    if universe:
        sample = [a.get("name", "?") for a in universe[:10]]
        print(f"  Sample: {', '.join(sample)}...")
    return data


async def test_rest_l2_book(base_url: str, symbol: str = "ETH") -> dict:
    """Test 2: Fetch L2 order book."""
    import httpx
    print(f"\n[2/5] Fetching L2 order book for {symbol}...")
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(f"{base_url}/info", json={
            "type": "l2Book",
            "coin": symbol,
        })
        resp.raise_for_status()
        data = resp.json()

    levels = data.get("levels", [[], []])
    n_bids = len(levels[0]) if len(levels) > 0 else 0
    n_asks = len(levels[1]) if len(levels) > 1 else 0

    best_bid = float(levels[0][0]["px"]) if n_bids > 0 else 0
    best_ask = float(levels[1][0]["px"]) if n_asks > 0 else 0
    spread_bps = ((best_ask - best_bid) / best_bid * 10000) if best_bid > 0 else 0

    print(f"  OK — {n_bids} bids, {n_asks} asks")
    print(f"  Best bid: ${best_bid:,.2f}  |  Best ask: ${best_ask:,.2f}  |  Spread: {spread_bps:.1f} bps")
    return data


async def test_rest_all_mids(base_url: str) -> dict:
    """Test 3: Fetch all mid prices."""
    import httpx
    print("\n[3/5] Fetching all mid prices...")
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(f"{base_url}/info", json={"type": "allMids"})
        resp.raise_for_status()
        data = resp.json()

    print(f"  OK — {len(data)} instruments with mid prices")
    for sym in ["BTC", "ETH", "SOL"]:
        if sym in data:
            print(f"  {sym}: ${float(data[sym]):,.2f}")
    return data


async def test_websocket(ws_url: str, symbol: str = "ETH", timeout: float = 15.0) -> bool:
    """Test 4: WebSocket connection and L2 book subscription."""
    print(f"\n[4/5] Testing WebSocket connection to {ws_url}...")
    try:
        import websockets
    except ImportError:
        print("  SKIP — websockets package not installed (pip install websockets)")
        return False

    try:
        async with websockets.connect(ws_url, ping_interval=20) as ws:
            sub_msg = {
                "method": "subscribe",
                "subscription": {"type": "l2Book", "coin": symbol},
            }
            await ws.send(json.dumps(sub_msg))
            print(f"  Connected + subscribed to {symbol} L2 book")

            msg = await asyncio.wait_for(ws.recv(), timeout=timeout)
            data = json.loads(msg)
            channel = data.get("channel", "unknown")
            print(f"  OK — received message on channel: {channel}")

            if channel == "l2Book":
                coin = data.get("data", {}).get("coin", "?")
                levels = data.get("data", {}).get("levels", [])
                n_bids = len(levels[0]) if len(levels) > 0 else 0
                print(f"  Book update: {coin}, {n_bids} bid levels")

            return True

    except asyncio.TimeoutError:
        print(f"  TIMEOUT — no message received in {timeout}s")
        return False
    except Exception as e:
        print(f"  FAILED — {e}")
        return False


def test_eip712_signing(network: str) -> bool:
    """Test 5: EIP-712 order signing (offline, no exchange submission)."""
    print("\n[5/5] Testing EIP-712 signing...")
    try:
        from nexus.core.adapters.eip712_signer import EIP712Signer
    except ImportError:
        print("  SKIP — nexus package not importable")
        return False

    import os
    private_key = os.environ.get("NEXUS_HYPERLIQUID_SECRET", "")
    if not private_key:
        print("  SKIP — NEXUS_HYPERLIQUID_SECRET not set (signing test requires private key)")
        return False

    try:
        signer = EIP712Signer(private_key=private_key, network=network)
        if not signer.is_configured:
            print("  FAILED — signer not configured (is eth-account installed?)")
            return False

        signed = signer.sign_order(
            asset_index=1,
            is_buy=True,
            size=0.001,
            price=3000.0,
        )

        print(f"  OK — signed order for ETH (asset=1)")
        print(f"  Wallet: {signer.address[:12]}...")
        print(f"  Nonce: {signed.nonce}")
        print(f"  Signature: {signed.signature[:20]}...")
        return True

    except Exception as e:
        print(f"  FAILED — {e}")
        return False


async def main() -> None:
    parser = argparse.ArgumentParser(description="Test Hyperliquid connectivity")
    parser.add_argument("--mainnet", action="store_true", help="Test mainnet instead of testnet")
    args = parser.parse_args()

    network = "mainnet" if args.mainnet else "testnet"
    base_url = MAINNET_REST if args.mainnet else TESTNET_REST
    ws_url = MAINNET_WS if args.mainnet else TESTNET_WS

    print("=" * 60)
    print(f"  Hyperliquid Connection Test — {network.upper()}")
    print(f"  REST: {base_url}")
    print(f"  WS:   {ws_url}")
    print("=" * 60)

    results = {}
    t0 = time.time()

    try:
        await test_rest_meta(base_url)
        results["rest_meta"] = True
    except Exception as e:
        print(f"  FAILED — {e}")
        results["rest_meta"] = False

    try:
        await test_rest_l2_book(base_url)
        results["rest_l2_book"] = True
    except Exception as e:
        print(f"  FAILED — {e}")
        results["rest_l2_book"] = False

    try:
        await test_rest_all_mids(base_url)
        results["rest_all_mids"] = True
    except Exception as e:
        print(f"  FAILED — {e}")
        results["rest_all_mids"] = False

    results["websocket"] = await test_websocket(ws_url)
    results["eip712"] = test_eip712_signing(network)

    elapsed = time.time() - t0

    print("\n" + "=" * 60)
    print(f"  Results ({elapsed:.1f}s):")
    for test, passed in results.items():
        status = "PASS" if passed else ("SKIP" if passed is None else "FAIL")
        print(f"    {test:20s}  {status}")

    all_critical = results["rest_meta"] and results["rest_l2_book"] and results["rest_all_mids"]
    if all_critical:
        print(f"\n  All critical tests PASSED — {network} REST API is reachable")
        if results["websocket"]:
            print("  WebSocket streaming is working")
        if results["eip712"]:
            print("  EIP-712 signing is working — ready for order submission")
    else:
        print("\n  CRITICAL FAILURES — check network connectivity and API URLs")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
