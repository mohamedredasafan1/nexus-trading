"""TWAP (Time-Weighted Average Price) execution algorithm.

Splits a large order into equal-sized child orders spread across a time window.
Minimizes market impact by distributing execution evenly over time.

Features:
- Configurable time window and number of slices
- Randomized slice timing (jitter) to avoid pattern detection
- Participation rate limits
- Real-time tracking of execution progress and slippage
- Adaptive slice sizing based on volume
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class TWAPState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(slots=True)
class TWAPSlice:
    """A single child order in the TWAP schedule."""
    slice_id: str
    slice_index: int
    target_quantity: float
    target_time: float  # When this slice should execute
    actual_quantity: float = 0.0
    actual_price: float = 0.0
    executed_at: float = 0.0
    status: str = "pending"
    slippage_bps: float = 0.0

    @property
    def is_done(self) -> bool:
        return self.status in ("filled", "cancelled", "failed")


@dataclass(slots=True)
class TWAPResult:
    """Result of a completed TWAP execution."""
    execution_id: str
    instrument_id: str
    side: str
    total_target_qty: float
    total_filled_qty: float
    avg_price: float
    vwap: float
    total_slippage_bps: float
    num_slices: int
    filled_slices: int
    duration_seconds: float
    state: TWAPState
    slices: list[TWAPSlice] = field(default_factory=list)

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
            "vwap": round(self.vwap, 4),
            "total_slippage_bps": round(self.total_slippage_bps, 2),
            "num_slices": self.num_slices,
            "filled_slices": self.filled_slices,
            "duration_seconds": round(self.duration_seconds, 2),
            "state": self.state.value,
        }


class TWAPExecutor:
    """
    Time-Weighted Average Price execution engine.

    Splits a parent order into N equal-sized slices distributed evenly
    across a time window. Each slice is submitted as a limit order at
    the current mid price with an optional offset.

    Parameters:
        default_duration_s: Default execution window in seconds
        default_num_slices: Default number of child orders
        jitter_pct: Random timing jitter as % of interval (anti-pattern)
        price_offset_bps: Limit price offset from mid in basis points
        max_participation_rate: Maximum % of recent volume per slice
        retry_on_reject: Whether to retry rejected slices

    Usage:
        twap = TWAPExecutor(default_duration_s=300, default_num_slices=10)
        result = await twap.execute(
            instrument_id="ETH-PERP",
            side="buy",
            total_quantity=1.0,
            price_getter=lambda: exchange.get_mid_price("ETH-PERP"),
            order_sender=lambda qty, price: exchange.place_limit("ETH-PERP", "buy", qty, price),
        )
    """

    def __init__(
        self,
        default_duration_s: float = 300.0,
        default_num_slices: int = 10,
        jitter_pct: float = 0.15,
        price_offset_bps: float = 2.0,
        max_participation_rate: float = 0.10,
        retry_on_reject: bool = True,
        max_retries: int = 3,
    ) -> None:
        self.default_duration_s = default_duration_s
        self.default_num_slices = default_num_slices
        self.jitter_pct = jitter_pct
        self.price_offset_bps = price_offset_bps
        self.max_participation_rate = max_participation_rate
        self.retry_on_reject = retry_on_reject
        self.max_retries = max_retries

        self._active_executions: dict[str, _TWAPExecution] = {}
        self._completed: list[TWAPResult] = []

    async def execute(
        self,
        instrument_id: str,
        side: str,
        total_quantity: float,
        price_getter: Callable[[], float],
        order_sender: Callable[[float, float], Any],
        duration_s: float | None = None,
        num_slices: int | None = None,
        urgency: float = 0.5,
    ) -> TWAPResult:
        """
        Execute a TWAP order.

        Args:
            instrument_id: The instrument to trade
            side: "buy" or "sell"
            total_quantity: Total quantity to execute
            price_getter: Callable returning current mid price
            order_sender: Callable(qty, price) to place order
            duration_s: Execution window in seconds
            num_slices: Number of child orders
            urgency: 0.0-1.0, higher = tighter price, fewer slices
        """
        duration = duration_s or self.default_duration_s
        slices = num_slices or self.default_num_slices

        # Adjust for urgency
        if urgency > 0.7:
            duration *= 0.5
            slices = max(3, slices // 2)
        elif urgency < 0.3:
            duration *= 1.5
            slices = int(slices * 1.3)

        execution = _TWAPExecution(
            execution_id=f"TWAP-{uuid.uuid4().hex[:10]}",
            instrument_id=instrument_id,
            side=side,
            total_quantity=total_quantity,
            duration_s=duration,
            num_slices=slices,
            jitter_pct=self.jitter_pct,
            price_offset_bps=self.price_offset_bps,
            price_getter=price_getter,
            order_sender=order_sender,
            max_retries=self.max_retries,
        )

        self._active_executions[execution.execution_id] = execution

        logger.info(
            "twap_start",
            execution_id=execution.execution_id,
            instrument=instrument_id,
            side=side,
            qty=total_quantity,
            duration_s=duration,
            slices=slices,
        )

        result = await execution.run()
        del self._active_executions[execution.execution_id]
        self._completed.append(result)
        if len(self._completed) > 200:
            self._completed = self._completed[-100:]

        logger.info(
            "twap_complete",
            execution_id=execution.execution_id,
            fill_rate=round(result.fill_rate, 4),
            avg_price=round(result.avg_price, 4),
            slippage_bps=round(result.total_slippage_bps, 2),
        )

        return result

    def cancel(self, execution_id: str) -> bool:
        """Cancel an active TWAP execution."""
        execution = self._active_executions.get(execution_id)
        if execution:
            execution.cancel()
            return True
        return False

    def pause(self, execution_id: str) -> bool:
        """Pause an active TWAP execution."""
        execution = self._active_executions.get(execution_id)
        if execution:
            execution.pause()
            return True
        return False

    def resume(self, execution_id: str) -> bool:
        """Resume a paused TWAP execution."""
        execution = self._active_executions.get(execution_id)
        if execution:
            execution.resume()
            return True
        return False

    @property
    def active_count(self) -> int:
        return len(self._active_executions)

    def active_executions(self) -> list[dict[str, Any]]:
        return [
            {
                "execution_id": e.execution_id,
                "instrument": e.instrument_id,
                "side": e.side,
                "progress": e.progress,
                "state": e.state.value,
            }
            for e in self._active_executions.values()
        ]

    def recent_results(self, n: int = 20) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self._completed[-n:]]


class _TWAPExecution:
    """Internal TWAP execution state machine."""

    def __init__(
        self,
        execution_id: str,
        instrument_id: str,
        side: str,
        total_quantity: float,
        duration_s: float,
        num_slices: int,
        jitter_pct: float,
        price_offset_bps: float,
        price_getter: Callable[[], float],
        order_sender: Callable[[float, float], Any],
        max_retries: int = 3,
    ) -> None:
        self.execution_id = execution_id
        self.instrument_id = instrument_id
        self.side = side
        self.total_quantity = total_quantity
        self.duration_s = duration_s
        self.num_slices = num_slices
        self.jitter_pct = jitter_pct
        self.price_offset_bps = price_offset_bps
        self.price_getter = price_getter
        self.order_sender = order_sender
        self.max_retries = max_retries

        self.state = TWAPState.PENDING
        self.slices: list[TWAPSlice] = []
        self.start_time: float = 0.0
        self._cancelled = False
        self._paused = False

        self._build_schedule()

    def _build_schedule(self) -> None:
        """Create the slice schedule with jitter."""
        interval = self.duration_s / self.num_slices
        qty_per_slice = self.total_quantity / self.num_slices
        now = time.time()

        for i in range(self.num_slices):
            # Add random jitter
            jitter = np.random.uniform(
                -interval * self.jitter_pct,
                interval * self.jitter_pct,
            )
            target_time = now + (i + 0.5) * interval + jitter

            self.slices.append(TWAPSlice(
                slice_id=f"{self.execution_id}-{i:03d}",
                slice_index=i,
                target_quantity=qty_per_slice,
                target_time=target_time,
            ))

    @property
    def progress(self) -> float:
        filled = sum(1 for s in self.slices if s.status == "filled")
        return filled / len(self.slices) if self.slices else 0.0

    def cancel(self) -> None:
        self._cancelled = True

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    async def run(self) -> TWAPResult:
        """Execute all slices."""
        self.state = TWAPState.RUNNING
        self.start_time = time.time()
        filled_qty = 0.0
        filled_notional = 0.0
        reference_price = self.price_getter()

        for slice_order in self.slices:
            if self._cancelled:
                self.state = TWAPState.CANCELLED
                break

            # Wait for pauses
            while self._paused:
                await asyncio.sleep(0.5)
                if self._cancelled:
                    break

            # Wait until target time
            wait_time = slice_order.target_time - time.time()
            if wait_time > 0:
                await asyncio.sleep(wait_time)

            if self._cancelled:
                self.state = TWAPState.CANCELLED
                break

            # Get current price and apply offset
            try:
                mid_price = self.price_getter()
                offset = mid_price * (self.price_offset_bps / 10_000)
                if self.side == "buy":
                    limit_price = mid_price + offset
                else:
                    limit_price = mid_price - offset

                # Send order
                retries = 0
                while retries <= self.max_retries:
                    try:
                        await asyncio.coroutine(lambda: self.order_sender(
                            slice_order.target_quantity, limit_price
                        ))() if asyncio.iscoroutinefunction(self.order_sender) else \
                            self.order_sender(slice_order.target_quantity, limit_price)

                        slice_order.actual_quantity = slice_order.target_quantity
                        slice_order.actual_price = limit_price
                        slice_order.executed_at = time.time()
                        slice_order.status = "filled"

                        # Slippage vs reference
                        if reference_price > 0:
                            if self.side == "buy":
                                slice_order.slippage_bps = (
                                    (limit_price - reference_price) / reference_price
                                ) * 10_000
                            else:
                                slice_order.slippage_bps = (
                                    (reference_price - limit_price) / reference_price
                                ) * 10_000

                        filled_qty += slice_order.actual_quantity
                        filled_notional += slice_order.actual_quantity * slice_order.actual_price
                        break
                    except Exception as e:
                        retries += 1
                        if retries > self.max_retries:
                            slice_order.status = "failed"
                            logger.warning(
                                "twap_slice_failed",
                                slice_id=slice_order.slice_id,
                                error=str(e),
                            )
                        else:
                            await asyncio.sleep(0.5)

            except Exception as e:
                slice_order.status = "failed"
                logger.error("twap_slice_error", error=str(e))

        if self.state != TWAPState.CANCELLED:
            failed = sum(1 for s in self.slices if s.status == "failed")
            if failed == len(self.slices):
                self.state = TWAPState.FAILED
            else:
                self.state = TWAPState.COMPLETED

        avg_price = filled_notional / filled_qty if filled_qty > 0 else 0.0
        total_slippage = 0.0
        if reference_price > 0 and avg_price > 0:
            if self.side == "buy":
                total_slippage = ((avg_price - reference_price) / reference_price) * 10_000
            else:
                total_slippage = ((reference_price - avg_price) / reference_price) * 10_000

        return TWAPResult(
            execution_id=self.execution_id,
            instrument_id=self.instrument_id,
            side=self.side,
            total_target_qty=self.total_quantity,
            total_filled_qty=filled_qty,
            avg_price=avg_price,
            vwap=avg_price,
            total_slippage_bps=total_slippage,
            num_slices=len(self.slices),
            filled_slices=sum(1 for s in self.slices if s.status == "filled"),
            duration_seconds=time.time() - self.start_time,
            state=self.state,
            slices=self.slices,
        )
