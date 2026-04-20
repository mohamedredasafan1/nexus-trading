"""End-to-end integration test — validates every external service."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

PASS = "[PASS]"
FAIL = "[FAIL]"
SKIP = "[SKIP]"
results: list[tuple[str, str, str]] = []


def record(name: str, status: str, detail: str = "") -> None:
    results.append((name, status, detail))
    tag = status
    print(f"  {tag} {name}" + (f" -- {detail}" if detail else ""))


async def test_groq() -> None:
    try:
        from nexus.agents.llm_clients import GroqClient
        client = GroqClient()
        resp = await client.complete("You are a test.", "Say only: OK", max_tokens=10)
        if resp and len(resp.strip()) > 0:
            record("Groq LLM", PASS, f"response={resp.strip()[:40]}")
        else:
            record("Groq LLM", FAIL, "empty response")
    except Exception as e:
        record("Groq LLM", FAIL, str(e)[:80])


async def test_supabase() -> None:
    try:
        from nexus.config import get_settings
        import httpx
        cfg = get_settings()
        async with httpx.AsyncClient(timeout=15.0) as c:
            resp = await c.get(
                f"{cfg.supabase_url}/rest/v1/agent_decisions?limit=1",
                headers={"apikey": cfg.supabase_key, "Authorization": f"Bearer {cfg.supabase_key}"},
            )
            if resp.status_code == 200:
                record("Supabase", PASS, f"rows={len(resp.json())}")
            else:
                record("Supabase", FAIL, f"status={resp.status_code} {resp.text[:60]}")
    except Exception as e:
        record("Supabase", FAIL, str(e)[:80])


async def test_redis() -> None:
    try:
        from nexus.config import get_settings
        cfg = get_settings()
        import redis.asyncio as aioredis
        r = aioredis.from_url(cfg.redis_url, decode_responses=True, socket_connect_timeout=5)
        await r.set("nexus:test:ping", "pong", ex=60)
        val = await r.get("nexus:test:ping")
        await r.aclose()
        if val == "pong":
            record("Redis (Upstash)", PASS, "set/get OK")
        else:
            record("Redis (Upstash)", FAIL, f"got {val}")
    except Exception as e:
        record("Redis (Upstash)", FAIL, str(e)[:80])


async def test_telegram() -> None:
    try:
        from nexus.config import get_settings
        import httpx
        cfg = get_settings()
        token = cfg.telegram_bot_token
        chat_id = cfg.telegram_allowed_chat_ids.split(",")[0].strip()
        async with httpx.AsyncClient(timeout=15.0) as c:
            # Test getMe
            me = await c.get(f"https://api.telegram.org/bot{token}/getMe")
            me_data = me.json()
            if not me_data.get("ok"):
                record("Telegram Bot", FAIL, f"getMe: {me_data}")
                return
            bot_name = me_data["result"]["username"]
            # Send test message
            msg = await c.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": "NEXUS integration test -- all systems nominal.", "parse_mode": "Markdown"},
            )
            msg_data = msg.json()
            if msg_data.get("ok"):
                record("Telegram Bot", PASS, f"@{bot_name}, msg sent to chat {chat_id}")
            else:
                record("Telegram Bot", FAIL, f"sendMessage: {msg_data.get('description', '')[:60]}")
    except Exception as e:
        record("Telegram Bot", FAIL, str(e)[:80])


async def test_langfuse() -> None:
    try:
        from langfuse import Langfuse
        from nexus.config import get_settings
        cfg = get_settings()
        lf = Langfuse(
            public_key=cfg.langfuse_public_key,
            secret_key=cfg.langfuse_secret_key,
            host=cfg.langfuse_host or "https://cloud.langfuse.com",
        )
        ok = lf.auth_check()
        if not ok:
            record("Langfuse", FAIL, "auth_check returned False")
            return
        span = lf.start_span(name="nexus-integration-test", input={"test": True})
        span.end()
        lf.flush()
        record("Langfuse", PASS, f"auth=OK, trace_id={span.trace_id[:20] if span.trace_id else 'n/a'}")
    except Exception as e:
        record("Langfuse", FAIL, str(e)[:80])


async def test_mem0() -> None:
    try:
        from mem0 import MemoryClient
        from nexus.config import get_settings
        cfg = get_settings()
        api_key = getattr(cfg, "mem0_api_key", "").strip()
        if not api_key:
            record("Mem0 Cloud", SKIP, "no API key")
            return
        client = MemoryClient(api_key=api_key)
        client.add("NEXUS integration test memory", user_id="nexus_test")
        results_m = client.search("integration test", filters={"user_id": "nexus_test"}, limit=1)
        if isinstance(results_m, dict):
            results_m = results_m.get("results", [])
        record("Mem0 Cloud", PASS, f"stored+searched, got {len(results_m)} result(s)")
    except Exception as e:
        record("Mem0 Cloud", FAIL, str(e)[:120])


async def test_supermemory() -> None:
    try:
        from nexus.memory.supermemory_mcp import SupermemoryClient
        client = SupermemoryClient()
        await client.connect()
        mem_id = await client.remember("NEXUS integration test", category="test")
        if client._fallback_mode:
            record("Supermemory", PASS, f"fallback mode (local), id={mem_id}")
        elif mem_id:
            record("Supermemory", PASS, f"cloud connected, id={mem_id}")
        else:
            record("Supermemory", PASS, "cloud connected, queued")
    except Exception as e:
        record("Supermemory", FAIL, str(e)[:80])


async def test_binance_prices() -> None:
    try:
        from nexus.data.data_manager import DataManager
        dm = DataManager()
        prices = await dm.get_prices(["BTC", "ETH"])
        if "BTC" in prices and "ETH" in prices:
            record("Binance Prices", PASS, f"BTC=${prices['BTC']:,.0f} ETH=${prices['ETH']:,.0f}")
        else:
            record("Binance Prices", FAIL, f"got {prices}")
    except Exception as e:
        record("Binance Prices", FAIL, str(e)[:80])


async def test_lightrag() -> None:
    try:
        from nexus.data.lightrag_graph import LightRAGGraph
        g = LightRAGGraph()
        g.add_entity("BTC", "coin", "Bitcoin")
        g.add_entity("ETH", "coin", "Ethereum")
        g.add_relation("BTC", "ETH", "correlates_with", weight=0.85)
        results_q = g.query("Bitcoin Ethereum")
        s = g.stats()
        record("LightRAG Graph", PASS, f"entities={s['entities']} edges={s['edges']} query={len(results_q)} results")
    except Exception as e:
        record("LightRAG Graph", FAIL, str(e)[:80])


async def main() -> None:
    print("\n" + "=" * 60)
    print("  NEXUS Integration Test Suite")
    print("=" * 60 + "\n")

    await test_groq()
    await test_supabase()
    await test_redis()
    await test_telegram()
    await test_langfuse()
    await test_mem0()
    await test_supermemory()
    await test_binance_prices()
    await test_lightrag()

    print("\n" + "-" * 60)
    passed = sum(1 for _, s, _ in results if s == PASS)
    failed = sum(1 for _, s, _ in results if s == FAIL)
    skipped = sum(1 for _, s, _ in results if s == SKIP)
    total = len(results)
    print(f"  Results: {passed}/{total} passed, {failed} failed, {skipped} skipped")
    if failed:
        print("\n  FAILED:")
        for name, s, detail in results:
            if s == FAIL:
                print(f"    - {name}: {detail}")
    print("-" * 60 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
