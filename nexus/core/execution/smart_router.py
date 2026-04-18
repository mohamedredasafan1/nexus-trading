"""Smart Order Router — intelligent venue selection and execution routing.

Selects the optimal execution strategy (TWAP, VWAP, Iceberg, direct)
based on order characteristics, market conditions, and venue liquidity.

Features:
- Multi-venue fee comparison (maker/taker rates)
- Liquidity scoring per venue
- Adaptive strategy selection based on order size vs depth
- Cross-venue best-execution analysis
- Execution cost prediction
- Post-trade TCA (Transaction Cost Analysis)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class ExecutionStrategy(str, Enum):
    DIRECT = "direct"           # Single limit/market order
    TWAP = "twap"               # Time-weighted
    VWAP = "vwap"               # Volume-weighted
    ICEBERG = "iceberg"         # Hidden size
    AGGRESSIVE = "aggressive"   # Market order, immediate
    PASSIVE = "passive"         # Post-only, wait for fill
    PAIRS = "pairs"             # Stat-arb pair entry


class VenueID(str, Enum):
    HYPERLIQUID = "hyperliquid"
    BINANCE = "binance"
    BYBIT = "bybit"
    OKX = "okx"
    DERIBIT = "deribit"


@dataclass(slots=True)
class VenueConfig:
    """Configuration for an exchange venue."""
    venue_id: VenueID
    maker_fee_bps: float         # Maker fee in basis points (negative = rebate)
    taker_fee_bps: float         # Taker fee in basis points
    min_order_size: float = 0.001
    max_leverage: float = 50.0
    supports_alo: bool = False   # Add-Liquidity-Only
    supports_reduce_only: bool = True
    avg_latency_ms: float = 50.0
    reliability_score: float = 0.95
    available: bool = True

    @property
    def net_maker_cost_bps(self) -> float:
        return self.maker_fee_bps

    @property
    def net_taker_cost_bps(self) -> float:
        return self.taker_fee_bps


# Default venue configs
DEFAULT_VENUES: dict[VenueID, VenueConfig] = {
    VenueID.HYPERLIQUID: VenueConfig(
        venue_id=VenueID.HYPERLIQUID,
        maker_fee_bps=-0.2,       # -0.02% rebate
        taker_fee_bps=3.5,        # 0.035%
        supports_alo=True,
        avg_latency_ms=30,
        reliability_score=0.97,
    ),
    VenueID.BINANCE: VenueConfig(
        venue_id=VenueID.BINANCE,
        maker_fee_bps=1.0,
        taker_fee_bps=5.0,
        avg_latency_ms=50,
        reliability_score=0.99,
    ),
    VenueID.BYBIT: VenueConfig(
        venue_id=VenueID.BYBIT,
        maker_fee_bps=1.0,
        taker_fee_bps=6.0,
        avg_latency_ms=45,
        reliability_score=0.96,
    ),
    VenueID.OKX: VenueConfig(
        venue_id=VenueID.OKX,
        maker_fee_bps=0.8,
        taker_fee_bps=5.0,
        avg_latency_ms=55,
        reliability_score=0.95,
    ),
    VenueID.DERIBIT: VenueConfig(
        venue_id=VenueID.DERIBIT,
        maker_fee_bps=0.0,
        taker_fee_bps=5.0,
        avg_latency_ms=40,
        reliability_score=0.94,
    ),
}


@dataclass(slots=True)
class RoutingDecision:
    """Result of the routing decision engine."""
    order_id: str
    instrument_id: str
    side: str
    quantity: float
    recommended_venue: VenueID
    recommended_strategy: ExecutionStrategy
    estimated_cost_bps: float
    estimated_slippage_bps: float
    estimated_total_cost_bps: float
    reasons: list[str] = field(default_factory=list)
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    urgency: float = 0.5
    market_impact_estimate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "instrument_id": self.instrument_id,
            "side": self.side,
            "quantity": round(self.quantity, 6),
            "venue": self.recommended_venue.value,
            "strategy": self.recommended_strategy.value,
            "estimated_cost_bps": round(self.estimated_cost_bps, 2),
            "estimated_slippage_bps": round(self.estimated_slippage_bps, 2),
            "estimated_total_cost_bps": round(self.estimated_total_cost_bps, 2),
            "urgency": round(self.urgency, 2),
            "reasons": self.reasons,
        }


@dataclass(slots=True)
class VenueLiquidity:
    """Live liquidity snapshot for a venue."""
    venue_id: VenueID
    instrument_id: str
    bid_depth_usd: float = 0.0
    ask_depth_usd: float = 0.0
    spread_bps: float = 0.0
    recent_volume_usd: float = 0.0
    ts: float = 0.0

    @property
    def total_depth(self) -> float:
        return self.bid_depth_usd + self.ask_depth_usd

    @property
    def liquidity_score(self) -> float:
        """0-100 score combining depth, spread, and volume."""
        depth_score = min(self.total_depth / 100_000, 1.0) * 40
        spread_score = max(0, (10 - self.spread_bps) / 10) * 30
        volume_score = min(self.recent_volume_usd / 1_000_000, 1.0) * 30
        return depth_score + spread_score + volume_score


@dataclass
class TCAReport:
    """Transaction Cost Analysis for post-trade review."""
    execution_id: str
    instrument_id: str
    side: str
    venue: VenueID
    strategy: ExecutionStrategy
    target_qty: float
    filled_qty: float
    arrival_price: float          # Price when order was submitted
    decision_price: float         # Price when decision was made
    achieved_vwap: float
    market_vwap: float
    implementation_shortfall_bps: float  # Total cost vs arrival price
    timing_cost_bps: float        # Cost due to market movement during execution
    market_impact_bps: float      # Permanent price impact
    fee_cost_bps: float           # Exchange fees
    spread_cost_bps: float        # Bid-ask spread cost
    total_cost_bps: float
    duration_s: float
    ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "instrument_id": self.instrument_id,
            "side": self.side,
            "venue": self.venue.value,
            "strategy": self.strategy.value,
            "target_qty": round(self.target_qty, 6),
            "filled_qty": round(self.filled_qty, 6),
            "arrival_price": round(self.arrival_price, 4),
            "achieved_vwap": round(self.achieved_vwap, 4),
            "implementation_shortfall_bps": round(self.implementation_shortfall_bps, 2),
            "timing_cost_bps": round(self.timing_cost_bps, 2),
            "market_impact_bps": round(self.market_impact_bps, 2),
            "fee_cost_bps": round(self.fee_cost_bps, 2),
            "spread_cost_bps": round(self.spread_cost_bps, 2),
            "total_cost_bps": round(self.total_cost_bps, 2),
            "duration_s": round(self.duration_s, 2),
        }


class SmartOrderRouter:
    """
    Intelligent order routing and execution strategy selection.

    Decision flow:
    1. Assess order characteristics (size, urgency)
    2. Score available venues (fees, liquidity, reliability)
    3. Select execution strategy (TWAP, VWAP, Iceberg, direct)
    4. Route to optimal venue
    5. Post-trade TCA analysis

    For stat-arb, both legs are routed together to minimize
    execution risk (leg risk).
    """

    def __init__(
        self,
        venues: dict[VenueID, VenueConfig] | None = None,
        primary_venue: VenueID = VenueID.HYPERLIQUID,
        prefer_maker: bool = True,
        max_spread_bps: float = 10.0,
        small_order_threshold_usd: float = 500.0,
        large_order_threshold_usd: float = 10_000.0,
    ) -> None:
        self.venues = venues or dict(DEFAULT_VENUES)
        self.primary_venue = primary_venue
        self.prefer_maker = prefer_maker
        self.max_spread_bps = max_spread_bps
        self.small_order_threshold_usd = small_order_threshold_usd
        self.large_order_threshold_usd = large_order_threshold_usd

        self._liquidity_cache: dict[str, VenueLiquidity] = {}
        self._tca_history: list[TCAReport] = []
        self._routing_history: list[RoutingDecision] = []

    def route(
        self,
        instrument_id: str,
        side: str,
        quantity: float,
        price: float,
        urgency: float = 0.5,
        is_reduce_only: bool = False,
        strategy_hint: ExecutionStrategy | None = None,
    ) -> RoutingDecision:
        """
        Make a routing decision for an order.

        Args:
            instrument_id: Instrument to trade
            side: "buy" or "sell"
            quantity: Order quantity
            price: Current price
            urgency: 0.0 (patient) to 1.0 (immediate)
            is_reduce_only: Whether this is closing a position
            strategy_hint: Suggested strategy (can be overridden)
        """
        notional_usd = quantity * price
        order_id = f"R-{int(time.time()*1000) % 10000000}"

        # 1. Score venues
        venue_scores = self._score_venues(instrument_id, side, notional_usd)

        # 2. Select venue
        best_venue = self._select_venue(venue_scores, urgency)

        # 3. Select strategy
        strategy = strategy_hint or self._select_strategy(
            notional_usd, urgency, is_reduce_only, best_venue,
        )

        # 4. Estimate costs
        venue_config = self.venues[best_venue]
        fee_bps = venue_config.taker_fee_bps if urgency > 0.7 else venue_config.maker_fee_bps
        slippage = self._estimate_slippage(instrument_id, notional_usd, best_venue)
        market_impact = self._estimate_market_impact(notional_usd, instrument_id)

        reasons = self._build_reasons(
            best_venue, strategy, notional_usd, urgency, fee_bps, slippage,
        )

        # Build alternatives
        alternatives = []
        for vid, score in sorted(venue_scores.items(), key=lambda x: -x[1])[:3]:
            if vid != best_venue:
                vc = self.venues[vid]
                alternatives.append({
                    "venue": vid.value,
                    "score": round(score, 2),
                    "maker_fee_bps": vc.maker_fee_bps,
                    "taker_fee_bps": vc.taker_fee_bps,
                })

        decision = RoutingDecision(
            order_id=order_id,
            instrument_id=instrument_id,
            side=side,
            quantity=quantity,
            recommended_venue=best_venue,
            recommended_strategy=strategy,
            estimated_cost_bps=fee_bps,
            estimated_slippage_bps=slippage,
            estimated_total_cost_bps=fee_bps + slippage + market_impact,
            reasons=reasons,
            alternatives=alternatives,
            urgency=urgency,
            market_impact_estimate=market_impact,
        )

        self._routing_history.append(decision)
        if len(self._routing_history) > 500:
            self._routing_history = self._routing_history[-300:]

        logger.info(
            "smart_route",
            order_id=order_id,
            instrument=instrument_id,
            venue=best_venue.value,
            strategy=strategy.value,
            notional_usd=round(notional_usd, 2),
            total_cost_bps=round(decision.estimated_total_cost_bps, 2),
        )

        return decision

    def route_pair(
        self,
        leg_a_instrument: str,
        leg_b_instrument: str,
        leg_a_qty: float,
        leg_b_qty: float,
        price_a: float,
        price_b: float,
        direction: str = "long_spread",
        urgency: float = 0.5,
    ) -> tuple[RoutingDecision, RoutingDecision]:
        """Route both legs of a stat-arb pair."""
        if direction == "long_spread":
            side_a, side_b = "buy", "sell"
        else:
            side_a, side_b = "sell", "buy"

        decision_a = self.route(
            leg_a_instrument, side_a, leg_a_qty, price_a, urgency,
        )
        decision_b = self.route(
            leg_b_instrument, side_b, leg_b_qty, price_b, urgency,
        )

        return decision_a, decision_b

    def update_liquidity(
        self,
        venue_id: VenueID,
        instrument_id: str,
        bid_depth_usd: float,
        ask_depth_usd: float,
        spread_bps: float,
        volume_usd: float,
    ) -> None:
        """Update liquidity snapshot for a venue."""
        key = f"{venue_id.value}:{instrument_id}"
        self._liquidity_cache[key] = VenueLiquidity(
            venue_id=venue_id,
            instrument_id=instrument_id,
            bid_depth_usd=bid_depth_usd,
            ask_depth_usd=ask_depth_usd,
            spread_bps=spread_bps,
            recent_volume_usd=volume_usd,
            ts=time.time(),
        )

    def record_tca(
        self,
        execution_id: str,
        instrument_id: str,
        side: str,
        venue: VenueID,
        strategy: ExecutionStrategy,
        target_qty: float,
        filled_qty: float,
        arrival_price: float,
        achieved_vwap: float,
        market_vwap: float,
        fee_cost_bps: float,
        duration_s: float,
    ) -> TCAReport:
        """Record post-trade Transaction Cost Analysis."""
        implementation_shortfall = 0.0
        if arrival_price > 0 and achieved_vwap > 0:
            if side == "buy":
                implementation_shortfall = (
                    (achieved_vwap - arrival_price) / arrival_price
                ) * 10_000
            else:
                implementation_shortfall = (
                    (arrival_price - achieved_vwap) / arrival_price
                ) * 10_000

        timing_cost = 0.0
        if arrival_price > 0 and market_vwap > 0:
            timing_cost = abs(
                (market_vwap - arrival_price) / arrival_price
            ) * 10_000

        market_impact = max(0, implementation_shortfall - timing_cost - fee_cost_bps)

        liq = self._get_liquidity(venue, instrument_id)
        spread_cost = liq.spread_bps / 2 if liq else 1.0

        report = TCAReport(
            execution_id=execution_id,
            instrument_id=instrument_id,
            side=side,
            venue=venue,
            strategy=strategy,
            target_qty=target_qty,
            filled_qty=filled_qty,
            arrival_price=arrival_price,
            decision_price=arrival_price,
            achieved_vwap=achieved_vwap,
            market_vwap=market_vwap,
            implementation_shortfall_bps=implementation_shortfall,
            timing_cost_bps=timing_cost,
            market_impact_bps=market_impact,
            fee_cost_bps=fee_cost_bps,
            spread_cost_bps=spread_cost,
            total_cost_bps=implementation_shortfall + fee_cost_bps,
            duration_s=duration_s,
            ts=time.time(),
        )

        self._tca_history.append(report)
        if len(self._tca_history) > 500:
            self._tca_history = self._tca_history[-300:]

        return report

    # ── Private helpers ───────────────────────────────────────────────────

    def _score_venues(
        self, instrument_id: str, side: str, notional_usd: float,
    ) -> dict[VenueID, float]:
        """Score all available venues for this order."""
        scores: dict[VenueID, float] = {}
        for vid, vc in self.venues.items():
            if not vc.available:
                continue

            score = 0.0

            # Fee score (40% weight)
            if self.prefer_maker and vc.supports_alo:
                fee = vc.maker_fee_bps
            else:
                fee = vc.taker_fee_bps
            # Lower fee = higher score
            fee_score = max(0, 10 - fee) * 4
            score += fee_score

            # Liquidity score (30% weight)
            liq = self._get_liquidity(vid, instrument_id)
            if liq:
                score += liq.liquidity_score * 0.3
            else:
                score += 15  # Default if no data

            # Reliability score (20% weight)
            score += vc.reliability_score * 20

            # Latency score (10% weight)
            latency_score = max(0, (100 - vc.avg_latency_ms) / 100) * 10
            score += latency_score

            # Primary venue bonus
            if vid == self.primary_venue:
                score += 5

            scores[vid] = score

        return scores

    def _select_venue(
        self, scores: dict[VenueID, float], urgency: float,
    ) -> VenueID:
        """Select the best venue from scores."""
        if not scores:
            return self.primary_venue

        if urgency > 0.9:
            # High urgency: prefer primary venue for speed
            if self.primary_venue in scores:
                return self.primary_venue

        return max(scores, key=scores.get)  # type: ignore

    def _select_strategy(
        self,
        notional_usd: float,
        urgency: float,
        is_reduce_only: bool,
        venue: VenueID,
    ) -> ExecutionStrategy:
        """Select optimal execution strategy."""
        vc = self.venues.get(venue)

        # Small orders: direct execution
        if notional_usd < self.small_order_threshold_usd:
            if urgency > 0.7:
                return ExecutionStrategy.AGGRESSIVE
            if self.prefer_maker and vc and vc.supports_alo:
                return ExecutionStrategy.PASSIVE
            return ExecutionStrategy.DIRECT

        # Large orders: algorithmic execution
        if notional_usd > self.large_order_threshold_usd:
            if urgency > 0.8:
                return ExecutionStrategy.TWAP  # Fast TWAP
            if is_reduce_only:
                return ExecutionStrategy.ICEBERG  # Hide exit size
            return ExecutionStrategy.VWAP  # Minimize impact

        # Medium orders
        if urgency > 0.6:
            return ExecutionStrategy.DIRECT
        if self.prefer_maker and vc and vc.supports_alo:
            return ExecutionStrategy.PASSIVE
        return ExecutionStrategy.TWAP

    def _estimate_slippage(
        self, instrument_id: str, notional_usd: float, venue: VenueID,
    ) -> float:
        """Estimate expected slippage in basis points."""
        liq = self._get_liquidity(venue, instrument_id)
        if liq and liq.total_depth > 0:
            # Simple model: slippage proportional to order/depth ratio
            ratio = notional_usd / liq.total_depth
            return ratio * 100  # bps
        # Default estimate based on order size
        if notional_usd < 1000:
            return 0.5
        elif notional_usd < 10000:
            return 2.0
        else:
            return 5.0

    def _estimate_market_impact(
        self, notional_usd: float, instrument_id: str,
    ) -> float:
        """Estimate permanent market impact in bps."""
        # Square-root impact model: impact ~ sqrt(size / ADV)
        # Simplified for now
        if notional_usd < 1000:
            return 0.1
        elif notional_usd < 10000:
            return 0.5
        else:
            return np.sqrt(notional_usd / 100000) * 2.0

    def _get_liquidity(
        self, venue: VenueID, instrument_id: str,
    ) -> VenueLiquidity | None:
        key = f"{venue.value}:{instrument_id}"
        liq = self._liquidity_cache.get(key)
        if liq and (time.time() - liq.ts) < 60:
            return liq
        return None

    def _build_reasons(
        self,
        venue: VenueID,
        strategy: ExecutionStrategy,
        notional: float,
        urgency: float,
        fee: float,
        slippage: float,
    ) -> list[str]:
        reasons = []
        vc = self.venues[venue]
        reasons.append(f"Venue {venue.value}: fee={fee:.1f}bps, latency={vc.avg_latency_ms:.0f}ms")
        reasons.append(f"Strategy {strategy.value}: notional=${notional:.0f}, urgency={urgency:.1f}")
        reasons.append(f"Est slippage={slippage:.1f}bps")
        if vc.supports_alo and self.prefer_maker:
            reasons.append("ALO enabled for maker rebates")
        return reasons

    # ── Analytics ──────────────────────────────────────────────────────────

    def tca_summary(self, n: int = 50) -> dict[str, Any]:
        """Aggregate TCA statistics."""
        reports = self._tca_history[-n:]
        if not reports:
            return {"total_trades": 0}

        costs = [r.total_cost_bps for r in reports]
        impacts = [r.market_impact_bps for r in reports]
        fees = [r.fee_cost_bps for r in reports]

        return {
            "total_trades": len(reports),
            "avg_total_cost_bps": round(float(np.mean(costs)), 2),
            "median_total_cost_bps": round(float(np.median(costs)), 2),
            "avg_market_impact_bps": round(float(np.mean(impacts)), 2),
            "avg_fee_cost_bps": round(float(np.mean(fees)), 2),
            "worst_cost_bps": round(max(costs), 2),
            "best_cost_bps": round(min(costs), 2),
            "venue_breakdown": self._venue_tca_breakdown(reports),
            "strategy_breakdown": self._strategy_tca_breakdown(reports),
        }

    def _venue_tca_breakdown(self, reports: list[TCAReport]) -> dict[str, Any]:
        from collections import defaultdict
        venue_costs: dict[str, list[float]] = defaultdict(list)
        for r in reports:
            venue_costs[r.venue.value].append(r.total_cost_bps)
        return {
            v: {"avg_cost_bps": round(float(np.mean(costs)), 2), "count": len(costs)}
            for v, costs in venue_costs.items()
        }

    def _strategy_tca_breakdown(self, reports: list[TCAReport]) -> dict[str, Any]:
        from collections import defaultdict
        strat_costs: dict[str, list[float]] = defaultdict(list)
        for r in reports:
            strat_costs[r.strategy.value].append(r.total_cost_bps)
        return {
            s: {"avg_cost_bps": round(float(np.mean(costs)), 2), "count": len(costs)}
            for s, costs in strat_costs.items()
        }

    def routing_stats(self) -> dict[str, Any]:
        """Routing decision statistics."""
        if not self._routing_history:
            return {"total_decisions": 0}

        venue_counts: dict[str, int] = {}
        strategy_counts: dict[str, int] = {}
        for d in self._routing_history:
            venue_counts[d.recommended_venue.value] = venue_counts.get(d.recommended_venue.value, 0) + 1
            strategy_counts[d.recommended_strategy.value] = strategy_counts.get(d.recommended_strategy.value, 0) + 1

        return {
            "total_decisions": len(self._routing_history),
            "venue_distribution": venue_counts,
            "strategy_distribution": strategy_counts,
            "avg_estimated_cost_bps": round(
                float(np.mean([d.estimated_total_cost_bps for d in self._routing_history])), 2
            ),
        }
