"""Position limits — exposure management, concentration limits, and breach handling.

Provides a layered position limit framework for delta-neutral trading:
  - Per-instrument notional and quantity limits
  - Sector/asset-class concentration limits
  - Portfolio-level gross/net exposure limits
  - Correlation-aware concentration (adjusted limits when correlation spikes)
  - Rate limiters (max orders per second, max position changes per minute)
  - Breach detection with severity levels and automated response
  - Pre-trade limit checks with detailed rejection reasons
"""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


# ── Enums and Data Structures ─────────────────────────────────────────────


class LimitType(str, Enum):
    INSTRUMENT = "instrument"
    SECTOR = "sector"
    PORTFOLIO = "portfolio"
    RATE = "rate"
    DRAWDOWN = "drawdown"
    CORRELATION = "correlation"


class BreachSeverity(str, Enum):
    SOFT = "soft"  # Log warning, allow
    HARD = "hard"  # Reject order
    CRITICAL = "critical"  # Reject + flatten


class BreachAction(str, Enum):
    LOG = "log"
    REJECT = "reject"
    REDUCE = "reduce"
    FLATTEN = "flatten"
    HALT = "halt"


@dataclass
class LimitConfig:
    """Configuration for a single position limit."""

    name: str
    limit_type: LimitType
    max_value: float
    soft_threshold: float = 0.8  # Fraction of max for soft warning
    instruments: Optional[Set[str]] = None  # None means applies to all
    sector: Optional[str] = None
    enabled: bool = True
    breach_action: BreachAction = BreachAction.REJECT
    cooldown_seconds: float = 60.0

    @property
    def soft_limit(self) -> float:
        return self.max_value * self.soft_threshold


@dataclass
class PositionState:
    """Current state of a position for limit checking."""

    instrument: str
    quantity: float
    notional: float
    side: str  # "long" or "short"
    sector: str = "default"
    entry_time: float = 0.0
    unrealized_pnl: float = 0.0
    mark_price: float = 0.0

    @property
    def abs_notional(self) -> float:
        return abs(self.notional)


@dataclass
class LimitCheckResult:
    """Result of a pre-trade limit check."""

    allowed: bool
    breaches: List[LimitBreach] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    max_allowed_quantity: Optional[float] = None
    max_allowed_notional: Optional[float] = None
    checked_at: float = field(default_factory=time.time)

    @property
    def has_hard_breach(self) -> bool:
        return any(b.severity in (BreachSeverity.HARD, BreachSeverity.CRITICAL) for b in self.breaches)

    @property
    def has_critical_breach(self) -> bool:
        return any(b.severity == BreachSeverity.CRITICAL for b in self.breaches)


@dataclass
class LimitBreach:
    """A limit breach event."""

    limit_name: str
    limit_type: LimitType
    severity: BreachSeverity
    current_value: float
    limit_value: float
    utilization: float  # current / limit
    instrument: Optional[str] = None
    sector: Optional[str] = None
    message: str = ""
    action: BreachAction = BreachAction.REJECT
    timestamp: float = field(default_factory=time.time)


@dataclass
class OrderRequest:
    """Incoming order request to check against limits."""

    instrument: str
    side: str  # "buy" or "sell"
    quantity: float
    notional: float
    order_type: str = "market"
    sector: str = "default"
    price: float = 0.0
    reduce_only: bool = False


# ── Instrument Limits ─────────────────────────────────────────────────────


class InstrumentLimitChecker:
    """Per-instrument position limits."""

    def __init__(self):
        self._limits: Dict[str, LimitConfig] = {}
        self._default_max_notional: float = 100_000.0
        self._default_max_quantity: float = 100.0
        self._default_max_concentration: float = 0.25  # 25% of portfolio

    def set_limit(
        self,
        instrument: str,
        max_notional: Optional[float] = None,
        max_quantity: Optional[float] = None,
    ) -> None:
        """Set instrument-specific limits."""
        if max_notional is not None:
            self._limits[f"{instrument}_notional"] = LimitConfig(
                name=f"{instrument}_max_notional",
                limit_type=LimitType.INSTRUMENT,
                max_value=max_notional,
                instruments={instrument},
            )
        if max_quantity is not None:
            self._limits[f"{instrument}_quantity"] = LimitConfig(
                name=f"{instrument}_max_quantity",
                limit_type=LimitType.INSTRUMENT,
                max_value=max_quantity,
                instruments={instrument},
            )

    def check(
        self,
        order: OrderRequest,
        current_position: Optional[PositionState],
        portfolio_notional: float,
    ) -> List[LimitBreach]:
        """Check instrument-level limits."""
        breaches: list[LimitBreach] = []

        # Current exposure after proposed trade
        current_qty = current_position.quantity if current_position else 0.0
        current_notional = current_position.abs_notional if current_position else 0.0

        if order.side == "buy":
            new_qty = current_qty + order.quantity
        else:
            new_qty = current_qty - order.quantity

        new_notional = current_notional + order.notional

        # Check quantity limit
        qty_key = f"{order.instrument}_quantity"
        if qty_key in self._limits:
            limit = self._limits[qty_key]
            if limit.enabled and abs(new_qty) > limit.max_value:
                severity = BreachSeverity.HARD
                if abs(new_qty) > limit.max_value * 1.5:
                    severity = BreachSeverity.CRITICAL
                breaches.append(LimitBreach(
                    limit_name=limit.name,
                    limit_type=LimitType.INSTRUMENT,
                    severity=severity,
                    current_value=abs(new_qty),
                    limit_value=limit.max_value,
                    utilization=abs(new_qty) / limit.max_value,
                    instrument=order.instrument,
                    message=f"Quantity {abs(new_qty):.4f} exceeds limit {limit.max_value:.4f} for {order.instrument}",
                    action=limit.breach_action,
                ))

        # Check notional limit
        notional_key = f"{order.instrument}_notional"
        if notional_key in self._limits:
            limit = self._limits[notional_key]
            if limit.enabled and new_notional > limit.max_value:
                breaches.append(LimitBreach(
                    limit_name=limit.name,
                    limit_type=LimitType.INSTRUMENT,
                    severity=BreachSeverity.HARD,
                    current_value=new_notional,
                    limit_value=limit.max_value,
                    utilization=new_notional / limit.max_value,
                    instrument=order.instrument,
                    message=f"Notional {new_notional:.2f} exceeds limit {limit.max_value:.2f} for {order.instrument}",
                    action=limit.breach_action,
                ))
        elif new_notional > self._default_max_notional:
            breaches.append(LimitBreach(
                limit_name=f"{order.instrument}_default_notional",
                limit_type=LimitType.INSTRUMENT,
                severity=BreachSeverity.HARD,
                current_value=new_notional,
                limit_value=self._default_max_notional,
                utilization=new_notional / self._default_max_notional,
                instrument=order.instrument,
                message=f"Notional {new_notional:.2f} exceeds default limit {self._default_max_notional:.2f}",
            ))

        # Check concentration
        if portfolio_notional > 0:
            concentration = new_notional / portfolio_notional
            if concentration > self._default_max_concentration:
                breaches.append(LimitBreach(
                    limit_name=f"{order.instrument}_concentration",
                    limit_type=LimitType.INSTRUMENT,
                    severity=BreachSeverity.SOFT,
                    current_value=concentration,
                    limit_value=self._default_max_concentration,
                    utilization=concentration / self._default_max_concentration,
                    instrument=order.instrument,
                    message=f"Concentration {concentration:.1%} exceeds {self._default_max_concentration:.1%}",
                    action=BreachAction.LOG,
                ))

        return breaches


# ── Sector Limits ─────────────────────────────────────────────────────────


class SectorLimitChecker:
    """Sector/asset-class concentration limits."""

    def __init__(self):
        self._sector_limits: Dict[str, float] = {}
        self._default_sector_limit: float = 0.40  # 40% per sector

    def set_limit(self, sector: str, max_exposure_pct: float) -> None:
        self._sector_limits[sector] = max_exposure_pct

    def check(
        self,
        order: OrderRequest,
        positions: List[PositionState],
        portfolio_notional: float,
    ) -> List[LimitBreach]:
        breaches: list[LimitBreach] = []
        if portfolio_notional <= 0:
            return breaches

        # Current sector exposure
        sector_notional: Dict[str, float] = defaultdict(float)
        for pos in positions:
            sector_notional[pos.sector] += pos.abs_notional

        # Add proposed order
        sector_notional[order.sector] += order.notional

        sector_limit = self._sector_limits.get(order.sector, self._default_sector_limit)
        sector_pct = sector_notional[order.sector] / portfolio_notional

        if sector_pct > sector_limit:
            breaches.append(LimitBreach(
                limit_name=f"sector_{order.sector}_limit",
                limit_type=LimitType.SECTOR,
                severity=BreachSeverity.HARD if sector_pct > sector_limit * 1.2 else BreachSeverity.SOFT,
                current_value=sector_pct,
                limit_value=sector_limit,
                utilization=sector_pct / sector_limit,
                sector=order.sector,
                message=f"Sector {order.sector} exposure {sector_pct:.1%} exceeds {sector_limit:.1%}",
                action=BreachAction.REJECT if sector_pct > sector_limit * 1.2 else BreachAction.LOG,
            ))

        return breaches


# ── Portfolio Limits ──────────────────────────────────────────────────────


class PortfolioLimitChecker:
    """Portfolio-wide exposure and risk limits."""

    def __init__(
        self,
        max_gross_exposure: float = 2.0,
        max_net_exposure: float = 0.10,
        max_leverage: float = 3.0,
        max_positions: int = 50,
        max_drawdown_pct: float = 15.0,
        min_free_margin_pct: float = 20.0,
    ):
        self.max_gross = max_gross_exposure
        self.max_net = max_net_exposure
        self.max_leverage = max_leverage
        self.max_positions = max_positions
        self.max_drawdown = max_drawdown_pct
        self.min_free_margin = min_free_margin_pct

    def check(
        self,
        order: OrderRequest,
        positions: List[PositionState],
        equity: float,
        current_drawdown_pct: float = 0.0,
        margin_used_pct: float = 0.0,
    ) -> List[LimitBreach]:
        breaches: list[LimitBreach] = []
        if equity <= 0:
            breaches.append(LimitBreach(
                limit_name="equity_check",
                limit_type=LimitType.PORTFOLIO,
                severity=BreachSeverity.CRITICAL,
                current_value=equity,
                limit_value=0,
                utilization=0,
                message="Equity is zero or negative",
                action=BreachAction.HALT,
            ))
            return breaches

        # Gross exposure
        long_notional = sum(p.abs_notional for p in positions if p.side == "long")
        short_notional = sum(p.abs_notional for p in positions if p.side == "short")

        if order.side == "buy":
            long_notional += order.notional
        else:
            short_notional += order.notional

        gross = (long_notional + short_notional) / equity
        if gross > self.max_gross:
            breaches.append(LimitBreach(
                limit_name="max_gross_exposure",
                limit_type=LimitType.PORTFOLIO,
                severity=BreachSeverity.HARD,
                current_value=gross,
                limit_value=self.max_gross,
                utilization=gross / self.max_gross,
                message=f"Gross exposure {gross:.2f}x exceeds {self.max_gross:.2f}x",
                action=BreachAction.REJECT,
            ))

        # Net exposure (delta-neutral check)
        net = abs(long_notional - short_notional) / equity
        if net > self.max_net:
            severity = BreachSeverity.HARD if net > self.max_net * 2 else BreachSeverity.SOFT
            breaches.append(LimitBreach(
                limit_name="max_net_exposure",
                limit_type=LimitType.PORTFOLIO,
                severity=severity,
                current_value=net,
                limit_value=self.max_net,
                utilization=net / self.max_net,
                message=f"Net exposure {net:.4f} exceeds delta-neutral threshold {self.max_net:.4f}",
                action=BreachAction.REJECT if severity == BreachSeverity.HARD else BreachAction.LOG,
            ))

        # Position count
        n_positions = len([p for p in positions if abs(p.quantity) > 1e-12])
        if not order.reduce_only:
            n_positions += 1  # New position
        if n_positions > self.max_positions:
            breaches.append(LimitBreach(
                limit_name="max_positions",
                limit_type=LimitType.PORTFOLIO,
                severity=BreachSeverity.HARD,
                current_value=n_positions,
                limit_value=self.max_positions,
                utilization=n_positions / self.max_positions,
                message=f"Position count {n_positions} exceeds limit {self.max_positions}",
                action=BreachAction.REJECT,
            ))

        # Drawdown
        if current_drawdown_pct > self.max_drawdown:
            severity = BreachSeverity.CRITICAL if current_drawdown_pct > self.max_drawdown * 1.5 else BreachSeverity.HARD
            breaches.append(LimitBreach(
                limit_name="max_drawdown",
                limit_type=LimitType.DRAWDOWN,
                severity=severity,
                current_value=current_drawdown_pct,
                limit_value=self.max_drawdown,
                utilization=current_drawdown_pct / self.max_drawdown,
                message=f"Drawdown {current_drawdown_pct:.1f}% exceeds {self.max_drawdown:.1f}%",
                action=BreachAction.FLATTEN if severity == BreachSeverity.CRITICAL else BreachAction.REJECT,
            ))

        # Margin
        if margin_used_pct > (100 - self.min_free_margin):
            breaches.append(LimitBreach(
                limit_name="margin_check",
                limit_type=LimitType.PORTFOLIO,
                severity=BreachSeverity.CRITICAL,
                current_value=margin_used_pct,
                limit_value=100 - self.min_free_margin,
                utilization=margin_used_pct / (100 - self.min_free_margin),
                message=f"Margin usage {margin_used_pct:.1f}% — free margin below {self.min_free_margin:.1f}%",
                action=BreachAction.REJECT,
            ))

        return breaches


# ── Rate Limiter ──────────────────────────────────────────────────────────


class RateLimiter:
    """Token bucket rate limiter for order submission."""

    def __init__(
        self,
        max_orders_per_second: float = 10.0,
        max_orders_per_minute: float = 100.0,
        max_position_changes_per_minute: float = 20.0,
    ):
        self._max_per_sec = max_orders_per_second
        self._max_per_min = max_orders_per_minute
        self._max_changes_per_min = max_position_changes_per_minute
        self._order_times: deque[float] = deque(maxlen=10000)
        self._position_change_times: deque[float] = deque(maxlen=10000)

    def check_order_rate(self) -> List[LimitBreach]:
        breaches: list[LimitBreach] = []
        now = time.time()

        # Per-second check
        recent_1s = sum(1 for t in self._order_times if now - t < 1.0)
        if recent_1s >= self._max_per_sec:
            breaches.append(LimitBreach(
                limit_name="order_rate_per_second",
                limit_type=LimitType.RATE,
                severity=BreachSeverity.HARD,
                current_value=recent_1s,
                limit_value=self._max_per_sec,
                utilization=recent_1s / self._max_per_sec,
                message=f"Order rate {recent_1s}/s exceeds {self._max_per_sec}/s",
                action=BreachAction.REJECT,
            ))

        # Per-minute check
        recent_1m = sum(1 for t in self._order_times if now - t < 60.0)
        if recent_1m >= self._max_per_min:
            breaches.append(LimitBreach(
                limit_name="order_rate_per_minute",
                limit_type=LimitType.RATE,
                severity=BreachSeverity.HARD,
                current_value=recent_1m,
                limit_value=self._max_per_min,
                utilization=recent_1m / self._max_per_min,
                message=f"Order rate {recent_1m}/min exceeds {self._max_per_min}/min",
                action=BreachAction.REJECT,
            ))

        return breaches

    def record_order(self) -> None:
        self._order_times.append(time.time())

    def record_position_change(self) -> None:
        self._position_change_times.append(time.time())

    def check_position_change_rate(self) -> List[LimitBreach]:
        breaches: list[LimitBreach] = []
        now = time.time()
        recent = sum(1 for t in self._position_change_times if now - t < 60.0)
        if recent >= self._max_changes_per_min:
            breaches.append(LimitBreach(
                limit_name="position_change_rate",
                limit_type=LimitType.RATE,
                severity=BreachSeverity.HARD,
                current_value=recent,
                limit_value=self._max_changes_per_min,
                utilization=recent / self._max_changes_per_min,
                message=f"Position changes {recent}/min exceeds {self._max_changes_per_min}/min",
                action=BreachAction.REJECT,
            ))
        return breaches


# ── Correlation-Aware Limits ─────────────────────────────────────────────


class CorrelationAwareLimiter:
    """Adjusts position limits based on inter-asset correlation.

    When correlations increase, effective diversification decreases,
    so position limits should tighten to maintain the same risk level.
    """

    def __init__(
        self,
        base_limit_multiplier: float = 1.0,
        high_corr_threshold: float = 0.7,
        reduction_factor: float = 0.5,
    ):
        self.base_multiplier = base_limit_multiplier
        self.high_corr_threshold = high_corr_threshold
        self.reduction_factor = reduction_factor
        self._correlation_matrix: Dict[Tuple[str, str], float] = {}

    def update_correlations(self, corr_map: Dict[Tuple[str, str], float]) -> None:
        self._correlation_matrix.update(corr_map)

    def get_correlation(self, inst_a: str, inst_b: str) -> float:
        return self._correlation_matrix.get(
            (inst_a, inst_b),
            self._correlation_matrix.get((inst_b, inst_a), 0.0)
        )

    def adjusted_limit(
        self,
        instrument: str,
        base_limit: float,
        current_positions: List[PositionState],
    ) -> float:
        """Compute adjusted position limit accounting for correlation with existing positions."""
        if not current_positions:
            return base_limit * self.base_multiplier

        # Find max correlation with existing positions
        max_corr = 0.0
        total_corr_exposure = 0.0

        for pos in current_positions:
            if pos.instrument == instrument:
                continue
            corr = abs(self.get_correlation(instrument, pos.instrument))
            max_corr = max(max_corr, corr)
            total_corr_exposure += corr * pos.abs_notional

        # Reduce limit if high correlation detected
        if max_corr > self.high_corr_threshold:
            reduction = 1.0 - self.reduction_factor * (max_corr - self.high_corr_threshold) / (1 - self.high_corr_threshold)
            return base_limit * max(0.3, reduction)

        return base_limit * self.base_multiplier

    def check(
        self,
        order: OrderRequest,
        positions: List[PositionState],
    ) -> List[LimitBreach]:
        breaches: list[LimitBreach] = []

        # Check portfolio-level correlation risk
        if len(positions) < 2:
            return breaches

        # Compute average pairwise correlation
        pair_corrs = []
        instruments = [p.instrument for p in positions]
        for i in range(len(instruments)):
            for j in range(i + 1, len(instruments)):
                corr = abs(self.get_correlation(instruments[i], instruments[j]))
                pair_corrs.append(corr)

        if pair_corrs:
            avg_corr = sum(pair_corrs) / len(pair_corrs)
            if avg_corr > self.high_corr_threshold:
                breaches.append(LimitBreach(
                    limit_name="portfolio_correlation_risk",
                    limit_type=LimitType.CORRELATION,
                    severity=BreachSeverity.SOFT,
                    current_value=avg_corr,
                    limit_value=self.high_corr_threshold,
                    utilization=avg_corr / self.high_corr_threshold,
                    message=f"Average portfolio correlation {avg_corr:.2f} exceeds {self.high_corr_threshold:.2f}",
                    action=BreachAction.LOG,
                ))

        return breaches


# ── Breach History ────────────────────────────────────────────────────────


class BreachHistory:
    """Track and analyze limit breach history."""

    def __init__(self, max_history: int = 10000):
        self._breaches: deque[LimitBreach] = deque(maxlen=max_history)
        self._breach_counts: Dict[str, int] = defaultdict(int)

    def record(self, breach: LimitBreach) -> None:
        self._breaches.append(breach)
        self._breach_counts[breach.limit_name] += 1

    def recent(self, limit: int = 50) -> List[LimitBreach]:
        return list(self._breaches)[-limit:]

    def count_by_type(self, window_seconds: float = 3600) -> Dict[str, int]:
        cutoff = time.time() - window_seconds
        counts: Dict[str, int] = defaultdict(int)
        for b in self._breaches:
            if b.timestamp >= cutoff:
                counts[b.limit_type.value] += 1
        return dict(counts)

    def count_by_severity(self, window_seconds: float = 3600) -> Dict[str, int]:
        cutoff = time.time() - window_seconds
        counts: Dict[str, int] = defaultdict(int)
        for b in self._breaches:
            if b.timestamp >= cutoff:
                counts[b.severity.value] += 1
        return dict(counts)

    def most_frequent(self, top_n: int = 5) -> List[Tuple[str, int]]:
        sorted_counts = sorted(self._breach_counts.items(), key=lambda x: x[1], reverse=True)
        return sorted_counts[:top_n]

    def summary(self) -> Dict[str, Any]:
        return {
            "total_breaches": len(self._breaches),
            "by_type": self.count_by_type(),
            "by_severity": self.count_by_severity(),
            "most_frequent": self.most_frequent(),
        }


# ── Unified Position Limit Manager ───────────────────────────────────────


class PositionLimitManager:
    """Unified facade for all position limit checks.

    Runs all limit checkers in sequence and aggregates results.
    Provides pre-trade validation and post-trade breach monitoring.
    """

    def __init__(
        self,
        equity: float = 100_000.0,
        max_gross_exposure: float = 2.0,
        max_net_exposure: float = 0.10,
        max_drawdown_pct: float = 15.0,
    ):
        self.equity = equity
        self.instrument_checker = InstrumentLimitChecker()
        self.sector_checker = SectorLimitChecker()
        self.portfolio_checker = PortfolioLimitChecker(
            max_gross_exposure=max_gross_exposure,
            max_net_exposure=max_net_exposure,
            max_drawdown_pct=max_drawdown_pct,
        )
        self.rate_limiter = RateLimiter()
        self.correlation_limiter = CorrelationAwareLimiter()
        self.breach_history = BreachHistory()

        self._positions: Dict[str, PositionState] = {}
        self._current_drawdown: float = 0.0
        self._margin_used_pct: float = 0.0
        self._callbacks: List[Callable[[LimitBreach], None]] = []

    def set_equity(self, equity: float) -> None:
        self.equity = equity

    def update_drawdown(self, drawdown_pct: float) -> None:
        self._current_drawdown = drawdown_pct

    def update_margin(self, margin_pct: float) -> None:
        self._margin_used_pct = margin_pct

    def update_position(self, position: PositionState) -> None:
        self._positions[position.instrument] = position

    def remove_position(self, instrument: str) -> None:
        self._positions.pop(instrument, None)

    def on_breach(self, callback: Callable[[LimitBreach], None]) -> None:
        """Register a breach callback."""
        self._callbacks.append(callback)

    def pre_trade_check(self, order: OrderRequest) -> LimitCheckResult:
        """Run all pre-trade limit checks."""
        all_breaches: list[LimitBreach] = []
        warnings: list[str] = []
        positions_list = list(self._positions.values())
        portfolio_notional = sum(p.abs_notional for p in positions_list) + order.notional

        # 1. Rate limits
        rate_breaches = self.rate_limiter.check_order_rate()
        all_breaches.extend(rate_breaches)

        # 2. Instrument limits
        current_pos = self._positions.get(order.instrument)
        inst_breaches = self.instrument_checker.check(order, current_pos, portfolio_notional)
        all_breaches.extend(inst_breaches)

        # 3. Sector limits
        sector_breaches = self.sector_checker.check(order, positions_list, portfolio_notional)
        all_breaches.extend(sector_breaches)

        # 4. Portfolio limits
        port_breaches = self.portfolio_checker.check(
            order, positions_list, self.equity,
            self._current_drawdown, self._margin_used_pct,
        )
        all_breaches.extend(port_breaches)

        # 5. Correlation limits
        corr_breaches = self.correlation_limiter.check(order, positions_list)
        all_breaches.extend(corr_breaches)

        # Separate soft from hard
        for breach in all_breaches:
            self.breach_history.record(breach)
            for cb in self._callbacks:
                cb(breach)
            if breach.severity == BreachSeverity.SOFT:
                warnings.append(breach.message)

        has_hard = any(b.severity in (BreachSeverity.HARD, BreachSeverity.CRITICAL) for b in all_breaches)

        return LimitCheckResult(
            allowed=not has_hard and not order.reduce_only,
            breaches=all_breaches,
            warnings=warnings,
        )

    def post_trade_update(self, order: OrderRequest) -> None:
        """Update state after a trade executes."""
        self.rate_limiter.record_order()
        if not order.reduce_only:
            self.rate_limiter.record_position_change()

    def utilization_report(self) -> Dict[str, Any]:
        """Current utilization across all limit categories."""
        positions = list(self._positions.values())
        total_notional = sum(p.abs_notional for p in positions)
        long_notional = sum(p.abs_notional for p in positions if p.side == "long")
        short_notional = sum(p.abs_notional for p in positions if p.side == "short")

        gross = total_notional / (self.equity + 1e-12)
        net = abs(long_notional - short_notional) / (self.equity + 1e-12)

        # Sector breakdown
        sector_exposure: Dict[str, float] = defaultdict(float)
        for p in positions:
            sector_exposure[p.sector] += p.abs_notional

        return {
            "equity": self.equity,
            "gross_exposure": round(gross, 4),
            "gross_limit": self.portfolio_checker.max_gross,
            "gross_utilization_pct": round(gross / self.portfolio_checker.max_gross * 100, 1),
            "net_exposure": round(net, 4),
            "net_limit": self.portfolio_checker.max_net,
            "net_utilization_pct": round(net / self.portfolio_checker.max_net * 100, 1) if self.portfolio_checker.max_net > 0 else 0,
            "position_count": len(positions),
            "max_positions": self.portfolio_checker.max_positions,
            "drawdown_pct": round(self._current_drawdown, 2),
            "max_drawdown_pct": self.portfolio_checker.max_drawdown,
            "margin_used_pct": round(self._margin_used_pct, 1),
            "sector_exposure": {k: round(v / (self.equity + 1e-12), 4) for k, v in sector_exposure.items()},
            "breach_summary": self.breach_history.summary(),
        }
