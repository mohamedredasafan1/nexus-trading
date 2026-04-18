"""Supabase timeseries — store and query OHLCV, spreads, and agent decisions."""

from __future__ import annotations

import time
from typing import Any

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


class SupabaseTimeseriesStore:
    """
    Persistent timeseries storage in Supabase (Postgres + pgvector).
    Tables:
        - ohlcv_1h: OHLCV candles for all tracked instruments
        - spread_snapshots: spread, z-score, hedge ratio per pair per tick
        - agent_decisions: full swarm decision records with embeddings
        - trade_log: completed trade records with P&L
        - equity_snapshots: periodic equity curve checkpoints

    Falls back to local SQLite when Supabase is not configured.
    """

    def __init__(self, url: str = "", key: str = "") -> None:
        cfg = get_settings()
        self._url = url or getattr(cfg, "supabase_url", "")
        self._key = key or getattr(cfg, "supabase_key", "")
        self._client: Any = None
        self._fallback_mode = False

    async def connect(self) -> None:
        """Initialize Supabase client or fall back to local storage."""
        if not self._url or not self._key:
            logger.info("supabase_fallback", reason="no credentials, using local SQLite")
            self._fallback_mode = True
            await self._init_sqlite()
            return

        try:
            from supabase import create_client, Client
            self._client = create_client(self._url, self._key)
            logger.info("supabase_connected", url=self._url[:30] + "...")
        except ImportError:
            logger.warning("supabase_sdk_missing", fallback="sqlite")
            self._fallback_mode = True
            await self._init_sqlite()
        except Exception as e:
            logger.error("supabase_connect_error", error=str(e))
            self._fallback_mode = True
            await self._init_sqlite()

    async def _init_sqlite(self) -> None:
        """Initialize local SQLite fallback."""
        import aiosqlite
        self._sqlite_path = "nexus_timeseries.db"
        async with aiosqlite.connect(self._sqlite_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS ohlcv (
                    instrument_id TEXT, ts REAL, open REAL, high REAL,
                    low REAL, close REAL, volume REAL, interval TEXT,
                    PRIMARY KEY (instrument_id, ts, interval)
                )
            """)
            await db.execute("""
                CREATE TABLE IF NOT EXISTS spread_snapshots (
                    pair_id TEXT, ts REAL, z_score REAL, spread_value REAL,
                    hedge_ratio REAL, half_life REAL, regime TEXT,
                    PRIMARY KEY (pair_id, ts)
                )
            """)
            await db.execute("""
                CREATE TABLE IF NOT EXISTS agent_decisions (
                    decision_id TEXT PRIMARY KEY, ts REAL, pair_id TEXT,
                    action TEXT, confidence TEXT, risk_vetoed INTEGER,
                    z_score REAL, data_json TEXT
                )
            """)
            await db.execute("""
                CREATE TABLE IF NOT EXISTS trade_log (
                    trade_id TEXT PRIMARY KEY, pair_id TEXT, direction TEXT,
                    entry_z REAL, exit_z REAL, pnl_usd REAL, pnl_pct REAL,
                    duration_hours REAL, ts_entry REAL, ts_exit REAL
                )
            """)
            await db.execute("""
                CREATE TABLE IF NOT EXISTS equity_snapshots (
                    ts REAL PRIMARY KEY, equity_usd REAL,
                    drawdown_pct REAL, open_pairs INTEGER
                )
            """)
            await db.commit()

    # ── OHLCV ────────────────────────────────────────────────────────────────

    async def insert_ohlcv(
        self,
        instrument_id: str,
        candles: list[dict[str, float]],
        interval: str = "1h",
    ) -> int:
        """Insert OHLCV candles. Returns count inserted."""
        if self._fallback_mode:
            return await self._insert_ohlcv_sqlite(instrument_id, candles, interval)
        rows = [
            {
                "instrument_id": instrument_id,
                "ts": c["ts"],
                "open": c["open"],
                "high": c["high"],
                "low": c["low"],
                "close": c["close"],
                "volume": c.get("volume", 0),
                "interval": interval,
            }
            for c in candles
        ]
        self._client.table("ohlcv_1h").upsert(rows).execute()
        return len(rows)

    async def _insert_ohlcv_sqlite(
        self, instrument_id: str, candles: list[dict[str, float]], interval: str
    ) -> int:
        import aiosqlite
        async with aiosqlite.connect(self._sqlite_path) as db:
            for c in candles:
                await db.execute(
                    "INSERT OR REPLACE INTO ohlcv VALUES (?,?,?,?,?,?,?,?)",
                    (instrument_id, c["ts"], c["open"], c["high"],
                     c["low"], c["close"], c.get("volume", 0), interval),
                )
            await db.commit()
        return len(candles)

    async def query_ohlcv(
        self,
        instrument_id: str,
        since: float | None = None,
        until: float | None = None,
        interval: str = "1h",
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Query OHLCV candles for an instrument."""
        if self._fallback_mode:
            return await self._query_ohlcv_sqlite(instrument_id, since, until, interval, limit)
        q = (
            self._client.table("ohlcv_1h")
            .select("*")
            .eq("instrument_id", instrument_id)
            .eq("interval", interval)
            .order("ts", desc=False)
            .limit(limit)
        )
        if since:
            q = q.gte("ts", since)
        if until:
            q = q.lte("ts", until)
        resp = q.execute()
        return resp.data

    async def _query_ohlcv_sqlite(
        self, instrument_id: str, since: float | None, until: float | None,
        interval: str, limit: int
    ) -> list[dict[str, Any]]:
        import aiosqlite
        sql = "SELECT * FROM ohlcv WHERE instrument_id=? AND interval=?"
        params: list[Any] = [instrument_id, interval]
        if since:
            sql += " AND ts>=?"
            params.append(since)
        if until:
            sql += " AND ts<=?"
            params.append(until)
        sql += f" ORDER BY ts ASC LIMIT {limit}"
        async with aiosqlite.connect(self._sqlite_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(sql, params) as cursor:
                rows = await cursor.fetchall()
                return [dict(r) for r in rows]

    # ── Spread Snapshots ─────────────────────────────────────────────────────

    async def insert_spread_snapshot(
        self,
        pair_id: str,
        z_score: float,
        spread_value: float,
        hedge_ratio: float,
        half_life: float = 0.0,
        regime: str = "unknown",
    ) -> None:
        ts = time.time()
        if self._fallback_mode:
            import aiosqlite
            async with aiosqlite.connect(self._sqlite_path) as db:
                await db.execute(
                    "INSERT OR REPLACE INTO spread_snapshots VALUES (?,?,?,?,?,?,?)",
                    (pair_id, ts, z_score, spread_value, hedge_ratio, half_life, regime),
                )
                await db.commit()
            return
        self._client.table("spread_snapshots").insert({
            "pair_id": pair_id, "ts": ts, "z_score": z_score,
            "spread_value": spread_value, "hedge_ratio": hedge_ratio,
            "half_life": half_life, "regime": regime,
        }).execute()

    # ── Agent Decisions ──────────────────────────────────────────────────────

    async def insert_decision(self, decision: dict[str, Any]) -> None:
        """Store an agent swarm decision."""
        import json
        if self._fallback_mode:
            import aiosqlite
            async with aiosqlite.connect(self._sqlite_path) as db:
                await db.execute(
                    "INSERT OR REPLACE INTO agent_decisions VALUES (?,?,?,?,?,?,?,?)",
                    (
                        decision.get("decision_id", ""),
                        decision.get("ts", time.time()),
                        decision.get("pair_id", ""),
                        decision.get("action", ""),
                        decision.get("confidence", ""),
                        int(decision.get("risk_vetoed", False)),
                        decision.get("z_score", 0.0),
                        json.dumps(decision),
                    ),
                )
                await db.commit()
            return
        self._client.table("agent_decisions").insert(decision).execute()

    # ── Trade Log ────────────────────────────────────────────────────────────

    async def insert_trade(self, trade: dict[str, Any]) -> None:
        """Log a completed trade."""
        if self._fallback_mode:
            import aiosqlite
            async with aiosqlite.connect(self._sqlite_path) as db:
                await db.execute(
                    "INSERT OR REPLACE INTO trade_log VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        trade.get("trade_id", ""),
                        trade.get("pair_id", ""),
                        trade.get("direction", ""),
                        trade.get("entry_z", 0.0),
                        trade.get("exit_z", 0.0),
                        trade.get("pnl_usd", 0.0),
                        trade.get("pnl_pct", 0.0),
                        trade.get("duration_hours", 0.0),
                        trade.get("ts_entry", 0.0),
                        trade.get("ts_exit", time.time()),
                    ),
                )
                await db.commit()
            return
        self._client.table("trade_log").insert(trade).execute()

    # ── Equity Snapshots ─────────────────────────────────────────────────────

    async def insert_equity_snapshot(
        self, equity_usd: float, drawdown_pct: float, open_pairs: int
    ) -> None:
        ts = time.time()
        if self._fallback_mode:
            import aiosqlite
            async with aiosqlite.connect(self._sqlite_path) as db:
                await db.execute(
                    "INSERT OR REPLACE INTO equity_snapshots VALUES (?,?,?,?)",
                    (ts, equity_usd, drawdown_pct, open_pairs),
                )
                await db.commit()
            return
        self._client.table("equity_snapshots").insert({
            "ts": ts, "equity_usd": equity_usd,
            "drawdown_pct": drawdown_pct, "open_pairs": open_pairs,
        }).execute()

    async def query_equity_curve(
        self, since: float | None = None, limit: int = 500
    ) -> list[dict[str, Any]]:
        """Query equity snapshots for charting."""
        if self._fallback_mode:
            import aiosqlite
            sql = "SELECT * FROM equity_snapshots"
            params: list[Any] = []
            if since:
                sql += " WHERE ts>=?"
                params.append(since)
            sql += f" ORDER BY ts ASC LIMIT {limit}"
            async with aiosqlite.connect(self._sqlite_path) as db:
                db.row_factory = aiosqlite.Row
                async with db.execute(sql, params) as cursor:
                    return [dict(r) for r in await cursor.fetchall()]
        q = (
            self._client.table("equity_snapshots")
            .select("*")
            .order("ts", desc=False)
            .limit(limit)
        )
        if since:
            q = q.gte("ts", since)
        return q.execute().data
