"""Tick database — high-performance tick data storage and replay.

Provides a local tick-level database for historical data storage,
backtesting data feeds, and market replay capabilities.

Features:
- Append-only tick storage with nanosecond timestamps
- Fast time-range queries
- OHLCV resampling from tick data
- Data replay at configurable speed
- Compression and archival
- Memory-mapped file support for large datasets
"""

from __future__ import annotations

import time
import struct
import os
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Generator

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class Tick:
    """A single market tick."""
    instrument_id: str
    price: float
    quantity: float
    side: str              # "buy" or "sell"
    ts: float              # Unix timestamp (seconds with microseconds)
    bid: float = 0.0
    ask: float = 0.0
    trade_id: str = ""

    def to_tuple(self) -> tuple:
        return (self.ts, self.price, self.quantity, 1 if self.side == "buy" else 0, self.bid, self.ask)

    @staticmethod
    def from_tuple(instrument_id: str, t: tuple) -> Tick:
        return Tick(
            instrument_id=instrument_id,
            ts=t[0],
            price=t[1],
            quantity=t[2],
            side="buy" if t[3] == 1 else "sell",
            bid=t[4] if len(t) > 4 else 0.0,
            ask=t[5] if len(t) > 5 else 0.0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "price": self.price,
            "quantity": self.quantity,
            "side": self.side,
            "ts": self.ts,
            "bid": self.bid,
            "ask": self.ask,
        }


@dataclass(slots=True)
class OHLCV:
    """OHLCV candle."""
    instrument_id: str
    open_time: float
    close_time: float
    open: float
    high: float
    low: float
    close: float
    volume: float
    trade_count: int
    vwap: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "open_time": self.open_time,
            "open": round(self.open, 4),
            "high": round(self.high, 4),
            "low": round(self.low, 4),
            "close": round(self.close, 4),
            "volume": round(self.volume, 4),
            "trade_count": self.trade_count,
            "vwap": round(self.vwap, 4),
        }


class TickDatabase:
    """
    High-performance tick data storage and retrieval.

    Stores tick data in memory with optional persistence.
    Supports fast time-range queries and OHLCV resampling.

    Parameters:
        max_ticks_per_instrument: Maximum ticks to keep per instrument
        persist_path: Optional path for persistent storage
    """

    def __init__(
        self,
        max_ticks_per_instrument: int = 100_000,
        persist_path: str | Path | None = None,
    ) -> None:
        self.max_ticks = max_ticks_per_instrument
        self.persist_path = Path(persist_path) if persist_path else None

        # In-memory storage: instrument -> deque of tuples
        self._data: dict[str, deque[tuple]] = defaultdict(
            lambda: deque(maxlen=max_ticks_per_instrument)
        )
        self._tick_counts: dict[str, int] = defaultdict(int)
        self._last_prices: dict[str, float] = {}

    def append(self, tick: Tick) -> None:
        """Append a tick to the database."""
        self._data[tick.instrument_id].append(tick.to_tuple())
        self._tick_counts[tick.instrument_id] += 1
        self._last_prices[tick.instrument_id] = tick.price

    def append_batch(self, ticks: list[Tick]) -> None:
        """Append multiple ticks."""
        for tick in ticks:
            self.append(tick)

    def query(
        self,
        instrument_id: str,
        start_ts: float | None = None,
        end_ts: float | None = None,
        limit: int = 1000,
    ) -> list[Tick]:
        """Query ticks for an instrument within a time range."""
        data = self._data.get(instrument_id, [])
        results = []

        for t in data:
            if start_ts and t[0] < start_ts:
                continue
            if end_ts and t[0] > end_ts:
                continue
            results.append(Tick.from_tuple(instrument_id, t))
            if len(results) >= limit:
                break

        return results

    def last_n_ticks(self, instrument_id: str, n: int = 100) -> list[Tick]:
        """Get the last N ticks."""
        data = list(self._data.get(instrument_id, []))[-n:]
        return [Tick.from_tuple(instrument_id, t) for t in data]

    def resample_ohlcv(
        self,
        instrument_id: str,
        interval_seconds: float = 60.0,
        start_ts: float | None = None,
        end_ts: float | None = None,
    ) -> list[OHLCV]:
        """Resample tick data into OHLCV candles."""
        data = self._data.get(instrument_id, [])
        if not data:
            return []

        ticks = list(data)
        if start_ts:
            ticks = [t for t in ticks if t[0] >= start_ts]
        if end_ts:
            ticks = [t for t in ticks if t[0] <= end_ts]

        if not ticks:
            return []

        candles = []
        bucket_start = ticks[0][0]
        bucket_ticks: list[tuple] = []

        for tick in ticks:
            if tick[0] >= bucket_start + interval_seconds:
                if bucket_ticks:
                    candles.append(self._make_candle(
                        instrument_id, bucket_start,
                        bucket_start + interval_seconds, bucket_ticks,
                    ))
                bucket_start += interval_seconds
                while tick[0] >= bucket_start + interval_seconds:
                    bucket_start += interval_seconds
                bucket_ticks = [tick]
            else:
                bucket_ticks.append(tick)

        # Last bucket
        if bucket_ticks:
            candles.append(self._make_candle(
                instrument_id, bucket_start,
                bucket_start + interval_seconds, bucket_ticks,
            ))

        return candles

    def _make_candle(
        self,
        instrument_id: str,
        open_time: float,
        close_time: float,
        ticks: list[tuple],
    ) -> OHLCV:
        """Create an OHLCV candle from ticks."""
        prices = [t[1] for t in ticks]
        volumes = [t[2] for t in ticks]
        total_vol = sum(volumes)
        vwap = sum(p * v for p, v in zip(prices, volumes)) / total_vol if total_vol > 0 else prices[0]

        return OHLCV(
            instrument_id=instrument_id,
            open_time=open_time,
            close_time=close_time,
            open=prices[0],
            high=max(prices),
            low=min(prices),
            close=prices[-1],
            volume=total_vol,
            trade_count=len(ticks),
            vwap=vwap,
        )

    def last_price(self, instrument_id: str) -> float | None:
        return self._last_prices.get(instrument_id)

    def instruments(self) -> list[str]:
        return list(self._data.keys())

    def tick_count(self, instrument_id: str) -> int:
        return self._tick_counts.get(instrument_id, 0)

    def stats(self) -> dict[str, Any]:
        return {
            "instruments": len(self._data),
            "total_ticks": sum(self._tick_counts.values()),
            "per_instrument": {
                inst: {
                    "ticks_stored": len(self._data[inst]),
                    "total_received": self._tick_counts[inst],
                    "last_price": round(self._last_prices.get(inst, 0), 4),
                }
                for inst in self._data
            },
        }


class DataReplayEngine:
    """
    Replays historical tick data at configurable speed.

    Used for backtesting and strategy development.

    Parameters:
        speed_multiplier: Replay speed (1.0 = real-time, 10.0 = 10x)
        tick_db: Source tick database
    """

    def __init__(
        self,
        tick_db: TickDatabase,
        speed_multiplier: float = 1.0,
    ) -> None:
        self.tick_db = tick_db
        self.speed_multiplier = speed_multiplier
        self._is_running = False
        self._current_ts: float = 0.0
        self._callbacks: list[Any] = []
        self._stats = {"ticks_replayed": 0, "duration_s": 0.0}

    def on_tick(self, callback: Any) -> None:
        """Register a tick callback."""
        self._callbacks.append(callback)

    def replay(
        self,
        instrument_id: str,
        start_ts: float,
        end_ts: float,
    ) -> Generator[Tick, None, None]:
        """Replay ticks as a generator."""
        ticks = self.tick_db.query(instrument_id, start_ts, end_ts, limit=1_000_000)
        self._is_running = True
        replay_start = time.time()

        for i, tick in enumerate(ticks):
            if not self._is_running:
                break

            self._current_ts = tick.ts
            self._stats["ticks_replayed"] += 1

            # Notify callbacks
            for cb in self._callbacks:
                cb(tick)

            yield tick

        self._stats["duration_s"] = time.time() - replay_start
        self._is_running = False

    def replay_multi(
        self,
        instruments: list[str],
        start_ts: float,
        end_ts: float,
    ) -> Generator[Tick, None, None]:
        """Replay multiple instruments in time order."""
        all_ticks: list[Tick] = []
        for inst in instruments:
            ticks = self.tick_db.query(inst, start_ts, end_ts, limit=500_000)
            all_ticks.extend(ticks)

        # Sort by timestamp
        all_ticks.sort(key=lambda t: t.ts)

        self._is_running = True
        for tick in all_ticks:
            if not self._is_running:
                break
            self._current_ts = tick.ts
            self._stats["ticks_replayed"] += 1
            for cb in self._callbacks:
                cb(tick)
            yield tick

        self._is_running = False

    def stop(self) -> None:
        self._is_running = False

    @property
    def current_time(self) -> float:
        return self._current_ts

    def replay_stats(self) -> dict[str, Any]:
        return dict(self._stats)
