"""Execution analytics — post-trade analysis and performance attribution.

Provides comprehensive execution quality metrics, benchmarking,
and performance attribution for the execution engine.

Features:
- Fill rate and time-to-fill tracking
- Maker/taker ratio optimization
- Execution cost attribution
- Strategy performance comparison
- Venue performance comparison
- Daily execution report generation
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class ExecutionPeriodStats:
    """Statistics for a specific time period."""
    period: str  # "1h", "4h", "24h"
    total_orders: int = 0
    filled_orders: int = 0
    cancelled_orders: int = 0
    rejected_orders: int = 0
    total_notional_usd: float = 0.0
    avg_slippage_bps: float = 0.0
    avg_fill_time_ms: float = 0.0
    maker_rate: float = 0.0
    total_fees_usd: float = 0.0
    total_rebates_usd: float = 0.0
    net_fee_cost_usd: float = 0.0
    avg_quality_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


@dataclass(slots=True)
class VenuePerformance:
    """Execution performance for a specific venue."""
    venue: str
    total_orders: int = 0
    fill_rate: float = 0.0
    avg_slippage_bps: float = 0.0
    avg_latency_ms: float = 0.0
    maker_rate: float = 0.0
    avg_fee_bps: float = 0.0
    reject_rate: float = 0.0
    reliability_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


@dataclass(slots=True)
class StrategyPerformance:
    """Execution performance for a specific strategy type."""
    strategy: str
    total_executions: int = 0
    avg_fill_rate: float = 0.0
    avg_slippage_bps: float = 0.0
    avg_duration_s: float = 0.0
    total_notional_usd: float = 0.0
    avg_cost_bps: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


@dataclass
class ExecutionRecord:
    """A single execution record for analytics."""
    execution_id: str
    instrument_id: str
    side: str
    venue: str
    strategy: str
    quantity: float
    notional_usd: float
    avg_price: float
    slippage_bps: float
    fee_bps: float
    fill_time_ms: float
    was_maker: bool
    quality_score: float
    status: str
    ts: float = 0.0

    def __post_init__(self) -> None:
        if self.ts == 0.0:
            self.ts = time.time()


class ExecutionAnalytics:
    """
    Comprehensive execution quality analytics.

    Tracks and analyzes all executions to provide:
    - Real-time execution quality metrics
    - Venue comparison and optimization
    - Strategy performance benchmarking
    - Fee optimization recommendations
    - Daily execution reports
    """

    def __init__(
        self,
        history_limit: int = 5000,
        report_interval_hours: float = 24.0,
    ) -> None:
        self.history_limit = history_limit
        self.report_interval_hours = report_interval_hours

        self._records: list[ExecutionRecord] = []
        self._last_report_ts: float = 0.0

        # Aggregated counters
        self._total_orders: int = 0
        self._total_filled: int = 0
        self._total_notional: float = 0.0
        self._total_fees: float = 0.0
        self._total_rebates: float = 0.0
        self._maker_count: int = 0
        self._taker_count: int = 0

    def record_execution(
        self,
        execution_id: str,
        instrument_id: str,
        side: str,
        venue: str,
        strategy: str,
        quantity: float,
        price: float,
        slippage_bps: float,
        fee_bps: float,
        fill_time_ms: float,
        was_maker: bool,
        quality_score: float = 0.0,
        status: str = "filled",
    ) -> None:
        """Record an execution for analytics."""
        notional = quantity * price

        record = ExecutionRecord(
            execution_id=execution_id,
            instrument_id=instrument_id,
            side=side,
            venue=venue,
            strategy=strategy,
            quantity=quantity,
            notional_usd=notional,
            avg_price=price,
            slippage_bps=slippage_bps,
            fee_bps=fee_bps,
            fill_time_ms=fill_time_ms,
            was_maker=was_maker,
            quality_score=quality_score,
            status=status,
        )

        self._records.append(record)
        if len(self._records) > self.history_limit:
            self._records = self._records[-(self.history_limit // 2):]

        # Update counters
        self._total_orders += 1
        if status == "filled":
            self._total_filled += 1
            self._total_notional += notional
            fee_usd = notional * (fee_bps / 10_000)
            if fee_bps < 0:
                self._total_rebates += abs(fee_usd)
            else:
                self._total_fees += fee_usd
            if was_maker:
                self._maker_count += 1
            else:
                self._taker_count += 1

    def period_stats(self, hours: float = 24.0) -> ExecutionPeriodStats:
        """Get statistics for a time period."""
        cutoff = time.time() - (hours * 3600)
        records = [r for r in self._records if r.ts >= cutoff]

        if not records:
            return ExecutionPeriodStats(period=f"{hours}h")

        filled = [r for r in records if r.status == "filled"]
        cancelled = [r for r in records if r.status == "cancelled"]
        rejected = [r for r in records if r.status == "rejected"]

        slippages = [r.slippage_bps for r in filled] if filled else [0]
        fill_times = [r.fill_time_ms for r in filled] if filled else [0]
        qualities = [r.quality_score for r in filled] if filled else [0]
        maker_count = sum(1 for r in filled if r.was_maker)

        total_fees = sum(r.notional_usd * (r.fee_bps / 10_000) for r in filled if r.fee_bps > 0)
        total_rebates = sum(r.notional_usd * abs(r.fee_bps / 10_000) for r in filled if r.fee_bps < 0)

        return ExecutionPeriodStats(
            period=f"{hours}h",
            total_orders=len(records),
            filled_orders=len(filled),
            cancelled_orders=len(cancelled),
            rejected_orders=len(rejected),
            total_notional_usd=sum(r.notional_usd for r in filled),
            avg_slippage_bps=float(np.mean(slippages)),
            avg_fill_time_ms=float(np.mean(fill_times)),
            maker_rate=maker_count / len(filled) if filled else 0.0,
            total_fees_usd=total_fees,
            total_rebates_usd=total_rebates,
            net_fee_cost_usd=total_fees - total_rebates,
            avg_quality_score=float(np.mean(qualities)),
        )

    def venue_performance(self) -> list[VenuePerformance]:
        """Get execution performance breakdown by venue."""
        venue_records: dict[str, list[ExecutionRecord]] = defaultdict(list)
        for r in self._records:
            venue_records[r.venue].append(r)

        results = []
        for venue, records in venue_records.items():
            filled = [r for r in records if r.status == "filled"]
            rejected = [r for r in records if r.status == "rejected"]

            if not records:
                continue

            slippages = [r.slippage_bps for r in filled] if filled else [0]
            latencies = [r.fill_time_ms for r in filled] if filled else [0]
            fees = [r.fee_bps for r in filled] if filled else [0]
            maker_count = sum(1 for r in filled if r.was_maker)

            results.append(VenuePerformance(
                venue=venue,
                total_orders=len(records),
                fill_rate=len(filled) / len(records),
                avg_slippage_bps=float(np.mean(slippages)),
                avg_latency_ms=float(np.mean(latencies)),
                maker_rate=maker_count / len(filled) if filled else 0.0,
                avg_fee_bps=float(np.mean(fees)),
                reject_rate=len(rejected) / len(records),
                reliability_score=len(filled) / len(records) if records else 0.0,
            ))

        return sorted(results, key=lambda x: -x.total_orders)

    def strategy_performance(self) -> list[StrategyPerformance]:
        """Get execution performance breakdown by strategy."""
        strat_records: dict[str, list[ExecutionRecord]] = defaultdict(list)
        for r in self._records:
            strat_records[r.strategy].append(r)

        results = []
        for strategy, records in strat_records.items():
            filled = [r for r in records if r.status == "filled"]
            if not filled:
                continue

            results.append(StrategyPerformance(
                strategy=strategy,
                total_executions=len(records),
                avg_fill_rate=len(filled) / len(records),
                avg_slippage_bps=float(np.mean([r.slippage_bps for r in filled])),
                avg_duration_s=float(np.mean([r.fill_time_ms / 1000 for r in filled])),
                total_notional_usd=sum(r.notional_usd for r in filled),
                avg_cost_bps=float(np.mean([r.fee_bps + r.slippage_bps for r in filled])),
            ))

        return sorted(results, key=lambda x: -x.total_executions)

    def instrument_stats(self) -> dict[str, dict[str, Any]]:
        """Per-instrument execution statistics."""
        instrument_records: dict[str, list[ExecutionRecord]] = defaultdict(list)
        for r in self._records:
            if r.status == "filled":
                instrument_records[r.instrument_id].append(r)

        result = {}
        for inst, records in instrument_records.items():
            slippages = [r.slippage_bps for r in records]
            result[inst] = {
                "total_fills": len(records),
                "total_notional_usd": round(sum(r.notional_usd for r in records), 2),
                "avg_slippage_bps": round(float(np.mean(slippages)), 2),
                "p95_slippage_bps": round(float(np.percentile(slippages, 95)), 2),
                "maker_rate": round(sum(1 for r in records if r.was_maker) / len(records), 4),
            }

        return result

    def fee_optimization_report(self) -> dict[str, Any]:
        """Generate fee optimization recommendations."""
        filled = [r for r in self._records if r.status == "filled"]
        if not filled:
            return {"recommendation": "No data yet"}

        maker_fills = [r for r in filled if r.was_maker]
        taker_fills = [r for r in filled if not r.was_maker]

        maker_rate = len(maker_fills) / len(filled) if filled else 0.0
        maker_savings = sum(
            r.notional_usd * abs(r.fee_bps / 10_000)
            for r in maker_fills if r.fee_bps < 0
        )
        taker_costs = sum(
            r.notional_usd * (r.fee_bps / 10_000)
            for r in taker_fills if r.fee_bps > 0
        )

        # Recommendation
        recommendations = []
        if maker_rate < 0.5:
            recommendations.append(
                f"Maker rate is {maker_rate*100:.1f}%. "
                f"Increasing to 70%+ could save ~${(taker_costs * 0.3):.2f} in fees."
            )
        if maker_savings > 0:
            recommendations.append(
                f"Maker rebates earned: ${maker_savings:.2f}. "
                f"ALO orders are performing well."
            )

        return {
            "maker_rate": round(maker_rate, 4),
            "total_fees_paid_usd": round(taker_costs, 2),
            "total_rebates_earned_usd": round(maker_savings, 2),
            "net_fee_cost_usd": round(taker_costs - maker_savings, 2),
            "potential_savings_usd": round(taker_costs * max(0, 0.7 - maker_rate), 2),
            "recommendations": recommendations,
        }

    def daily_report(self) -> dict[str, Any]:
        """Generate a comprehensive daily execution report."""
        stats_24h = self.period_stats(24.0)
        stats_1h = self.period_stats(1.0)
        venues = self.venue_performance()
        strategies = self.strategy_performance()
        fee_report = self.fee_optimization_report()

        return {
            "report_time": time.time(),
            "summary_24h": stats_24h.to_dict(),
            "summary_1h": stats_1h.to_dict(),
            "venue_performance": [v.to_dict() for v in venues],
            "strategy_performance": [s.to_dict() for s in strategies],
            "instrument_stats": self.instrument_stats(),
            "fee_optimization": fee_report,
            "totals": {
                "lifetime_orders": self._total_orders,
                "lifetime_filled": self._total_filled,
                "lifetime_notional_usd": round(self._total_notional, 2),
                "lifetime_fees_usd": round(self._total_fees, 2),
                "lifetime_rebates_usd": round(self._total_rebates, 2),
                "lifetime_maker_rate": round(
                    self._maker_count / (self._maker_count + self._taker_count), 4
                ) if (self._maker_count + self._taker_count) > 0 else 0.0,
            },
        }

    def overall_stats(self) -> dict[str, Any]:
        """Quick summary of all-time execution stats."""
        return {
            "total_orders": self._total_orders,
            "total_filled": self._total_filled,
            "fill_rate": round(self._total_filled / self._total_orders, 4) if self._total_orders > 0 else 0.0,
            "total_notional_usd": round(self._total_notional, 2),
            "net_fees_usd": round(self._total_fees - self._total_rebates, 2),
            "maker_rate": round(
                self._maker_count / (self._maker_count + self._taker_count), 4
            ) if (self._maker_count + self._taker_count) > 0 else 0.0,
        }
