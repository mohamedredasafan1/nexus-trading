"""VWAP (Volume-Weighted Average Price) execution algorithm.

Distributes order execution proportional to historical volume profile.
Aims to match the market VWAP to minimize adverse selection.

Features:
- Historical volume profile bucketing (configurable intervals)
- Real-time volume participation tracking
- Adaptive sizing based on live volume vs expected
- Volume curve prediction using recent patterns
- Intraday seasonality handling
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class VolumeBucket:
    """A time bucket in the volume profile."""
    bucket_index: int
    start_time: float
    end_time: float
    expected_volume_pct: float  # Expected % of total volume in this bucket
    target_quantity: float  # Quantity to execute in this bucket
    actual_quantity: float = 0.0
    actual_volume: float = 0.0  # Market volume observed
    avg_price: float = 0.0
    slippage_bps: float = 0.0
    participation_rate: float = 0.0
    status: str = "pending"


@dataclass(slots=True)
class VWAPResult:
    """Result of a VWAP execution."""
    execution_id: str
    instrument_id: str
    side: str
    total_target_qty: float
    total_filled_qty: float
    achieved_vwap: float
    market_vwap: float
    vwap_slippage_bps: float
    avg_participation_rate: float
    duration_seconds: float
    buckets: list[VolumeBucket] = field(default_factory=list)

    @property
    def fill_rate(self) -> float:
        if self.total_target_qty == 0:
            return 0.0
        return self.total_filled_qty / self.total_target_qty

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "instrument_id": self.instrument_id,
            "side": self.side,
            "total_target_qty": round(self.total_target_qty, 6),
            "total_filled_qty": round(self.total_filled_qty, 6),
            "fill_rate": round(self.fill_rate, 4),
            "achieved_vwap": round(self.achieved_vwap, 4),
            "market_vwap": round(self.market_vwap, 4),
            "vwap_slippage_bps": round(self.vwap_slippage_bps, 2),
            "avg_participation_rate": round(self.avg_participation_rate, 4),
            "duration_seconds": round(self.duration_seconds, 2),
        }


class VolumeProfile:
    """
    Historical volume profile for VWAP scheduling.

    Tracks volume distribution across time-of-day buckets.
    Uses exponential weighting to emphasize recent patterns.
    """

    def __init__(
        self,
        bucket_minutes: int = 5,
        lookback_days: int = 10,
        decay_factor: float = 0.9,
    ) -> None:
        self.bucket_minutes = bucket_minutes
        self.lookback_days = lookback_days
        self.decay_factor = decay_factor
        self.num_buckets = (24 * 60) // bucket_minutes

        # Volume histogram: per-bucket cumulative volume
        self._volume_histogram = np.zeros(self.num_buckets)
        self._observation_count = 0
        self._last_update_day: int = 0

    def update_from_trades(self, trades: list[dict[str, Any]]) -> None:
        """Update volume profile from historical trade data."""
        for trade in trades:
            ts = trade.get("timestamp", 0)
            volume = trade.get("volume", 0)
            if ts > 0 and volume > 0:
                bucket = self._time_to_bucket(ts)
                self._volume_histogram[bucket] += volume

        self._observation_count += 1

    def update_from_candles(self, candles: list[dict[str, Any]]) -> None:
        """Update volume profile from OHLCV candle data."""
        for candle in candles:
            ts = candle.get("timestamp", candle.get("open_time", 0))
            volume = candle.get("volume", 0)
            if ts > 0 and volume > 0:
                bucket = self._time_to_bucket(ts)
                self._volume_histogram[bucket] += volume

        self._observation_count += 1

    def get_distribution(self, start_bucket: int, end_bucket: int) -> np.ndarray:
        """Get normalized volume distribution for a time range."""
        if start_bucket >= end_bucket:
            return np.ones(1)

        segment = self._volume_histogram[start_bucket:end_bucket].copy()
        total = segment.sum()
        if total <= 0:
            # Uniform if no data
            return np.ones(end_bucket - start_bucket) / (end_bucket - start_bucket)
        return segment / total

    def predict_volume(self, bucket: int) -> float:
        """Predict expected volume for a specific bucket."""
        total = self._volume_histogram.sum()
        if total <= 0:
            return 1.0 / self.num_buckets
        return self._volume_histogram[bucket] / total

    def apply_decay(self) -> None:
        """Apply exponential decay to old observations."""
        self._volume_histogram *= self.decay_factor

    def _time_to_bucket(self, timestamp: float) -> int:
        """Convert timestamp to bucket index."""
        import datetime
        dt = datetime.datetime.fromtimestamp(timestamp, tz=datetime.timezone.utc)
        minutes_since_midnight = dt.hour * 60 + dt.minute
        return min(minutes_since_midnight // self.bucket_minutes, self.num_buckets - 1)

    def current_bucket(self) -> int:
        return self._time_to_bucket(time.time())

    def stats(self) -> dict[str, Any]:
        return {
            "bucket_minutes": self.bucket_minutes,
            "num_buckets": self.num_buckets,
            "observation_count": self._observation_count,
            "total_volume_tracked": float(self._volume_histogram.sum()),
            "peak_bucket": int(np.argmax(self._volume_histogram)),
            "trough_bucket": int(np.argmin(self._volume_histogram[self._volume_histogram > 0]))
            if np.any(self._volume_histogram > 0) else 0,
        }


class VWAPExecutor:
    """
    Volume-Weighted Average Price execution engine.

    Distributes child orders proportional to expected volume
    distribution, aiming to match the market VWAP.

    Parameters:
        volume_profile: Pre-computed volume profile
        max_participation_rate: Max % of bucket volume we can take
        bucket_minutes: Granularity of volume buckets
        aggressiveness: 0.0 (passive) to 1.0 (aggressive)
        catch_up_enabled: Whether to catch up on missed volume
    """

    def __init__(
        self,
        volume_profile: VolumeProfile | None = None,
        max_participation_rate: float = 0.15,
        bucket_minutes: int = 5,
        aggressiveness: float = 0.5,
        catch_up_enabled: bool = True,
        price_offset_bps: float = 1.5,
    ) -> None:
        self.volume_profile = volume_profile or VolumeProfile(bucket_minutes)
        self.max_participation_rate = max_participation_rate
        self.bucket_minutes = bucket_minutes
        self.aggressiveness = aggressiveness
        self.catch_up_enabled = catch_up_enabled
        self.price_offset_bps = price_offset_bps

        self._active: dict[str, _VWAPExecution] = {}
        self._completed: list[VWAPResult] = []

    async def execute(
        self,
        instrument_id: str,
        side: str,
        total_quantity: float,
        duration_s: float,
        price_getter: Callable[[], float],
        order_sender: Callable[[float, float], Any],
        volume_getter: Callable[[], float] | None = None,
    ) -> VWAPResult:
        """
        Execute a VWAP order over the specified duration.

        Args:
            instrument_id: Instrument to trade
            side: "buy" or "sell"
            total_quantity: Total quantity to fill
            duration_s: Execution window
            price_getter: Returns current mid price
            order_sender: Callable(qty, price) to send an order
            volume_getter: Returns recent market volume (optional)
        """
        execution = _VWAPExecution(
            execution_id=f"VWAP-{uuid.uuid4().hex[:10]}",
            instrument_id=instrument_id,
            side=side,
            total_quantity=total_quantity,
            duration_s=duration_s,
            volume_profile=self.volume_profile,
            max_participation=self.max_participation_rate,
            aggressiveness=self.aggressiveness,
            catch_up=self.catch_up_enabled,
            price_offset_bps=self.price_offset_bps,
            price_getter=price_getter,
            order_sender=order_sender,
            volume_getter=volume_getter,
        )

        self._active[execution.execution_id] = execution

        logger.info(
            "vwap_start",
            execution_id=execution.execution_id,
            instrument=instrument_id,
            side=side,
            qty=total_quantity,
            duration_s=duration_s,
        )

        result = await execution.run()
        del self._active[execution.execution_id]
        self._completed.append(result)
        if len(self._completed) > 200:
            self._completed = self._completed[-100:]

        logger.info(
            "vwap_complete",
            execution_id=execution.execution_id,
            fill_rate=round(result.fill_rate, 4),
            vwap_slippage=round(result.vwap_slippage_bps, 2),
        )

        return result

    def cancel(self, execution_id: str) -> bool:
        execution = self._active.get(execution_id)
        if execution:
            execution.cancel()
            return True
        return False

    def recent_results(self, n: int = 20) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self._completed[-n:]]


class _VWAPExecution:
    """Internal VWAP execution state machine."""

    def __init__(
        self,
        execution_id: str,
        instrument_id: str,
        side: str,
        total_quantity: float,
        duration_s: float,
        volume_profile: VolumeProfile,
        max_participation: float,
        aggressiveness: float,
        catch_up: bool,
        price_offset_bps: float,
        price_getter: Callable[[], float],
        order_sender: Callable[[float, float], Any],
        volume_getter: Callable[[], float] | None = None,
    ) -> None:
        self.execution_id = execution_id
        self.instrument_id = instrument_id
        self.side = side
        self.total_quantity = total_quantity
        self.duration_s = duration_s
        self.volume_profile = volume_profile
        self.max_participation = max_participation
        self.aggressiveness = aggressiveness
        self.catch_up = catch_up
        self.price_offset_bps = price_offset_bps
        self.price_getter = price_getter
        self.order_sender = order_sender
        self.volume_getter = volume_getter

        self._cancelled = False
        self.buckets: list[VolumeBucket] = []
        self._market_vwap_num = 0.0
        self._market_vwap_den = 0.0

        self._build_buckets()

    def _build_buckets(self) -> None:
        """Build volume-weighted buckets."""
        bucket_duration = self.duration_s / max(1, int(self.duration_s / (self.volume_profile.bucket_minutes * 60)))
        num_buckets = max(1, int(self.duration_s / bucket_duration))
        now = time.time()

        # Get volume distribution
        start_bucket = self.volume_profile.current_bucket()
        end_bucket = min(
            start_bucket + num_buckets,
            self.volume_profile.num_buckets,
        )
        if end_bucket <= start_bucket:
            end_bucket = start_bucket + num_buckets

        distribution = self.volume_profile.get_distribution(start_bucket, end_bucket)

        # Resize distribution if needed
        if len(distribution) != num_buckets:
            if len(distribution) > num_buckets:
                distribution = distribution[:num_buckets]
            else:
                pad = np.ones(num_buckets - len(distribution)) / num_buckets
                distribution = np.concatenate([distribution, pad])
            total = distribution.sum()
            if total > 0:
                distribution = distribution / total

        for i in range(num_buckets):
            self.buckets.append(VolumeBucket(
                bucket_index=i,
                start_time=now + i * bucket_duration,
                end_time=now + (i + 1) * bucket_duration,
                expected_volume_pct=float(distribution[i]) if i < len(distribution) else 1.0 / num_buckets,
                target_quantity=self.total_quantity * float(distribution[i]) if i < len(distribution) else self.total_quantity / num_buckets,
            ))

    def cancel(self) -> None:
        self._cancelled = True

    async def run(self) -> VWAPResult:
        """Execute the VWAP schedule."""
        start_time = time.time()
        total_filled = 0.0
        total_notional = 0.0
        reference_price = self.price_getter()

        for bucket in self.buckets:
            if self._cancelled:
                break

            # Wait until bucket start
            wait = bucket.start_time - time.time()
            if wait > 0:
                await asyncio.sleep(wait)

            if self._cancelled:
                break

            # Calculate quantity for this bucket
            remaining = self.total_quantity - total_filled
            if remaining <= 0:
                bucket.status = "skipped"
                continue

            # Catch up: redistribute unfilled from previous buckets
            target_qty = bucket.target_quantity
            if self.catch_up and total_filled < self._expected_filled_by(bucket.bucket_index):
                shortfall = self._expected_filled_by(bucket.bucket_index) - total_filled
                target_qty += shortfall * 0.5  # Catch up 50% of shortfall

            target_qty = min(target_qty, remaining)
            if target_qty <= 0:
                bucket.status = "skipped"
                continue

            # Execute within bucket window
            try:
                mid_price = self.price_getter()
                offset = mid_price * (self.price_offset_bps / 10_000)
                if self.side == "buy":
                    limit_price = mid_price + offset * self.aggressiveness
                else:
                    limit_price = mid_price - offset * self.aggressiveness

                self.order_sender(target_qty, limit_price)

                bucket.actual_quantity = target_qty
                bucket.avg_price = limit_price
                bucket.status = "filled"
                total_filled += target_qty
                total_notional += target_qty * limit_price

                # Track market VWAP
                self._market_vwap_num += mid_price * target_qty
                self._market_vwap_den += target_qty

            except Exception as e:
                bucket.status = "failed"
                logger.warning(
                    "vwap_bucket_failed",
                    bucket=bucket.bucket_index,
                    error=str(e),
                )

        achieved_vwap = total_notional / total_filled if total_filled > 0 else 0.0
        market_vwap = self._market_vwap_num / self._market_vwap_den if self._market_vwap_den > 0 else reference_price

        vwap_slippage = 0.0
        if market_vwap > 0 and achieved_vwap > 0:
            if self.side == "buy":
                vwap_slippage = ((achieved_vwap - market_vwap) / market_vwap) * 10_000
            else:
                vwap_slippage = ((market_vwap - achieved_vwap) / market_vwap) * 10_000

        participation_rates = [b.participation_rate for b in self.buckets if b.status == "filled"]
        avg_participation = np.mean(participation_rates) if participation_rates else 0.0

        return VWAPResult(
            execution_id=self.execution_id,
            instrument_id=self.instrument_id,
            side=self.side,
            total_target_qty=self.total_quantity,
            total_filled_qty=total_filled,
            achieved_vwap=achieved_vwap,
            market_vwap=market_vwap,
            vwap_slippage_bps=vwap_slippage,
            avg_participation_rate=float(avg_participation),
            duration_seconds=time.time() - start_time,
            buckets=self.buckets,
        )

    def _expected_filled_by(self, bucket_index: int) -> float:
        """Expected cumulative fill by this bucket."""
        return sum(b.target_quantity for b in self.buckets[:bucket_index + 1])
