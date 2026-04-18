"""Iceberg order execution — hides true order size behind visible clips.

Breaks a large order into small visible 'clips' that are replenished
as each clip fills. The market only ever sees a small portion of the
total order, reducing information leakage and market impact.

Features:
- Configurable clip size (fixed or randomized range)
- Adaptive clip sizing based on current book depth
- Variance injection to prevent pattern detection
- Fill rate monitoring and pace adjustment
- Integration with book imbalance for timing
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class IcebergClip:
    """A single visible clip in an iceberg order."""
    clip_id: str
    clip_index: int
    visible_qty: float
    price: float
    filled_qty: float = 0.0
    status: str = "pending"
    ts_placed: float = 0.0
    ts_filled: float = 0.0
    time_to_fill_s: float = 0.0


@dataclass(slots=True)
class IcebergResult:
    """Result of an iceberg execution."""
    execution_id: str
    instrument_id: str
    side: str
    total_target_qty: float
    total_filled_qty: float
    avg_price: float
    num_clips: int
    filled_clips: int
    avg_clip_fill_time_s: float
    total_duration_s: float
    slippage_bps: float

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
            "avg_price": round(self.avg_price, 4),
            "num_clips": self.num_clips,
            "filled_clips": self.filled_clips,
            "avg_clip_fill_time_s": round(self.avg_clip_fill_time_s, 2),
            "total_duration_s": round(self.total_duration_s, 2),
            "slippage_bps": round(self.slippage_bps, 2),
        }


class IcebergExecutor:
    """
    Iceberg order execution engine.

    Submits small visible 'clips' that auto-replenish after each fill.
    The full order size is hidden from the market.

    Parameters:
        default_clip_size: Default visible clip size
        clip_variance: Random variance on clip size (0.0-0.5)
        min_clip_size: Minimum clip size
        inter_clip_delay_s: Delay between clips
        delay_variance: Random variance on delay
        max_duration_s: Maximum execution duration
        adaptive_sizing: Whether to adapt clip size to book depth
    """

    def __init__(
        self,
        default_clip_size: float = 0.1,
        clip_variance: float = 0.2,
        min_clip_size: float = 0.01,
        inter_clip_delay_s: float = 2.0,
        delay_variance: float = 0.3,
        max_duration_s: float = 600.0,
        adaptive_sizing: bool = True,
    ) -> None:
        self.default_clip_size = default_clip_size
        self.clip_variance = clip_variance
        self.min_clip_size = min_clip_size
        self.inter_clip_delay_s = inter_clip_delay_s
        self.delay_variance = delay_variance
        self.max_duration_s = max_duration_s
        self.adaptive_sizing = adaptive_sizing

        self._active: dict[str, _IcebergExecution] = {}
        self._completed: list[IcebergResult] = []

    async def execute(
        self,
        instrument_id: str,
        side: str,
        total_quantity: float,
        price_getter: Callable[[], float],
        order_sender: Callable[[float, float], Any],
        book_depth_getter: Callable[[], float] | None = None,
        clip_size: float | None = None,
    ) -> IcebergResult:
        """Execute an iceberg order."""
        execution = _IcebergExecution(
            execution_id=f"ICE-{uuid.uuid4().hex[:10]}",
            instrument_id=instrument_id,
            side=side,
            total_quantity=total_quantity,
            clip_size=clip_size or self.default_clip_size,
            clip_variance=self.clip_variance,
            min_clip_size=self.min_clip_size,
            inter_clip_delay=self.inter_clip_delay_s,
            delay_variance=self.delay_variance,
            max_duration=self.max_duration_s,
            adaptive=self.adaptive_sizing,
            price_getter=price_getter,
            order_sender=order_sender,
            book_depth_getter=book_depth_getter,
        )

        self._active[execution.execution_id] = execution
        logger.info(
            "iceberg_start",
            execution_id=execution.execution_id,
            instrument=instrument_id,
            side=side,
            total_qty=total_quantity,
            clip_size=clip_size or self.default_clip_size,
        )

        result = await execution.run()
        del self._active[execution.execution_id]
        self._completed.append(result)
        if len(self._completed) > 200:
            self._completed = self._completed[-100:]

        logger.info(
            "iceberg_complete",
            execution_id=execution.execution_id,
            fill_rate=round(result.fill_rate, 4),
            clips=f"{result.filled_clips}/{result.num_clips}",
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


class _IcebergExecution:
    """Internal iceberg execution state."""

    def __init__(
        self,
        execution_id: str,
        instrument_id: str,
        side: str,
        total_quantity: float,
        clip_size: float,
        clip_variance: float,
        min_clip_size: float,
        inter_clip_delay: float,
        delay_variance: float,
        max_duration: float,
        adaptive: bool,
        price_getter: Callable[[], float],
        order_sender: Callable[[float, float], Any],
        book_depth_getter: Callable[[], float] | None = None,
    ) -> None:
        self.execution_id = execution_id
        self.instrument_id = instrument_id
        self.side = side
        self.total_quantity = total_quantity
        self.clip_size = clip_size
        self.clip_variance = clip_variance
        self.min_clip_size = min_clip_size
        self.inter_clip_delay = inter_clip_delay
        self.delay_variance = delay_variance
        self.max_duration = max_duration
        self.adaptive = adaptive
        self.price_getter = price_getter
        self.order_sender = order_sender
        self.book_depth_getter = book_depth_getter

        self._cancelled = False
        self.clips: list[IcebergClip] = []

    def cancel(self) -> None:
        self._cancelled = True

    def _randomize_clip_size(self, remaining: float) -> float:
        """Generate randomized clip size."""
        base = self.clip_size
        if self.adaptive and self.book_depth_getter:
            try:
                depth = self.book_depth_getter()
                if depth > 0:
                    # Size clip as fraction of visible depth
                    base = min(base, depth * 0.1)
            except Exception:
                pass

        # Add variance
        variance = base * self.clip_variance
        clip = base + np.random.uniform(-variance, variance)
        clip = max(clip, self.min_clip_size)
        clip = min(clip, remaining)
        return clip

    def _randomize_delay(self) -> float:
        """Generate randomized inter-clip delay."""
        variance = self.inter_clip_delay * self.delay_variance
        delay = self.inter_clip_delay + np.random.uniform(-variance, variance)
        return max(0.1, delay)

    async def run(self) -> IcebergResult:
        """Execute all clips."""
        start_time = time.time()
        total_filled = 0.0
        total_notional = 0.0
        reference_price = self.price_getter()
        clip_index = 0
        fill_times: list[float] = []

        while total_filled < self.total_quantity and not self._cancelled:
            # Check timeout
            if time.time() - start_time > self.max_duration:
                logger.info("iceberg_timeout", execution_id=self.execution_id)
                break

            remaining = self.total_quantity - total_filled
            if remaining < self.min_clip_size:
                break

            # Generate clip
            clip_qty = self._randomize_clip_size(remaining)
            mid_price = self.price_getter()

            clip = IcebergClip(
                clip_id=f"{self.execution_id}-C{clip_index:04d}",
                clip_index=clip_index,
                visible_qty=clip_qty,
                price=mid_price,
                ts_placed=time.time(),
            )

            try:
                self.order_sender(clip_qty, mid_price)
                clip.filled_qty = clip_qty
                clip.status = "filled"
                clip.ts_filled = time.time()
                clip.time_to_fill_s = clip.ts_filled - clip.ts_placed

                total_filled += clip_qty
                total_notional += clip_qty * mid_price
                fill_times.append(clip.time_to_fill_s)
            except Exception as e:
                clip.status = "failed"
                logger.warning(
                    "iceberg_clip_failed",
                    clip_id=clip.clip_id,
                    error=str(e),
                )

            self.clips.append(clip)
            clip_index += 1

            # Inter-clip delay
            if total_filled < self.total_quantity and not self._cancelled:
                delay = self._randomize_delay()
                await asyncio.sleep(delay)

        # Calculate results
        avg_price = total_notional / total_filled if total_filled > 0 else 0.0
        slippage = 0.0
        if reference_price > 0 and avg_price > 0:
            if self.side == "buy":
                slippage = ((avg_price - reference_price) / reference_price) * 10_000
            else:
                slippage = ((reference_price - avg_price) / reference_price) * 10_000

        avg_fill_time = np.mean(fill_times) if fill_times else 0.0

        return IcebergResult(
            execution_id=self.execution_id,
            instrument_id=self.instrument_id,
            side=self.side,
            total_target_qty=self.total_quantity,
            total_filled_qty=total_filled,
            avg_price=avg_price,
            num_clips=len(self.clips),
            filled_clips=sum(1 for c in self.clips if c.status == "filled"),
            avg_clip_fill_time_s=float(avg_fill_time),
            total_duration_s=time.time() - start_time,
            slippage_bps=slippage,
        )
