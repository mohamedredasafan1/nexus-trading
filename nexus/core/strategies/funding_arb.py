"""Funding rate arbitrage strategy — systematic carry harvesting.

Captures funding rate differentials between instruments and venues.
When one instrument pays high funding, the strategy goes short
(receiving funding) while hedging with a delta-neutral long elsewhere.

Features:
- Cross-venue funding rate monitoring
- Optimal carry leg selection
- Carry P&L tracking and attribution
- Funding rate prediction model
- Dynamic entry/exit based on carry attractiveness
- Risk-adjusted carry scoring
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class FundingOpportunity:
    """A detected funding rate arbitrage opportunity."""
    opportunity_id: str
    instrument_a: str           # High-funding leg
    instrument_b: str           # Low-funding/hedge leg
    venue_a: str
    venue_b: str
    funding_rate_a: float       # Per-period rate
    funding_rate_b: float
    spread_rate: float          # Rate differential
    annualized_carry_pct: float
    direction: str              # "short_a_long_b" or "long_a_short_b"
    estimated_entry_cost_bps: float
    breakeven_hours: float      # Hours to recoup entry costs from carry
    score: float                # 0-100 attractiveness
    ts: float = 0.0

    def __post_init__(self) -> None:
        if self.ts == 0.0:
            self.ts = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "opportunity_id": self.opportunity_id,
            "instrument_a": self.instrument_a,
            "instrument_b": self.instrument_b,
            "funding_rate_a": round(self.funding_rate_a, 6),
            "funding_rate_b": round(self.funding_rate_b, 6),
            "spread_rate": round(self.spread_rate, 6),
            "annualized_carry_pct": round(self.annualized_carry_pct, 2),
            "direction": self.direction,
            "breakeven_hours": round(self.breakeven_hours, 1),
            "score": round(self.score, 2),
        }


@dataclass(slots=True)
class CarryPosition:
    """An active carry trade position."""
    position_id: str
    instrument_a: str
    instrument_b: str
    side_a: str                  # "long" or "short"
    side_b: str
    size_usd: float
    entry_funding_spread: float
    current_funding_spread: float
    accumulated_carry_pnl: float = 0.0
    accumulated_price_pnl: float = 0.0
    entry_ts: float = 0.0
    last_funding_ts: float = 0.0
    funding_periods_collected: int = 0

    @property
    def total_pnl(self) -> float:
        return self.accumulated_carry_pnl + self.accumulated_price_pnl

    @property
    def hold_hours(self) -> float:
        if self.entry_ts <= 0:
            return 0.0
        return (time.time() - self.entry_ts) / 3600

    def to_dict(self) -> dict[str, Any]:
        return {
            "position_id": self.position_id,
            "instrument_a": self.instrument_a,
            "instrument_b": self.instrument_b,
            "size_usd": round(self.size_usd, 2),
            "carry_pnl": round(self.accumulated_carry_pnl, 4),
            "price_pnl": round(self.accumulated_price_pnl, 4),
            "total_pnl": round(self.total_pnl, 4),
            "hold_hours": round(self.hold_hours, 2),
            "funding_periods": self.funding_periods_collected,
            "entry_spread": round(self.entry_funding_spread, 6),
            "current_spread": round(self.current_funding_spread, 6),
        }


class FundingArbStrategy:
    """
    Systematic funding rate arbitrage strategy.

    Monitors funding rates across instruments and venues,
    identifies carry opportunities, and manages positions
    to harvest the funding differential.

    Parameters:
        min_carry_annualized: Minimum annualized carry to enter (default 10%)
        max_positions: Maximum concurrent carry positions
        max_position_usd: Maximum per-position notional
        entry_cost_budget_bps: Maximum entry cost in bps
        exit_threshold_pct: Exit when carry drops below this
        funding_periods_per_day: Funding settlements per day (3 for 8h)
    """

    def __init__(
        self,
        min_carry_annualized: float = 0.10,
        max_positions: int = 5,
        max_position_usd: float = 5000.0,
        entry_cost_budget_bps: float = 15.0,
        exit_threshold_pct: float = 0.03,
        funding_periods_per_day: float = 3.0,
    ) -> None:
        self.min_carry = min_carry_annualized
        self.max_positions = max_positions
        self.max_position_usd = max_position_usd
        self.entry_cost_budget = entry_cost_budget_bps
        self.exit_threshold = exit_threshold_pct
        self.funding_periods = funding_periods_per_day

        # State
        self._funding_rates: dict[str, deque[tuple[float, float]]] = {}  # inst -> [(ts, rate)]
        self._opportunities: list[FundingOpportunity] = []
        self._positions: dict[str, CarryPosition] = {}
        self._closed_trades: list[dict[str, Any]] = []

    def update_funding_rate(self, instrument_id: str, rate: float, venue: str = "hyperliquid") -> None:
        """Update funding rate for an instrument."""
        key = f"{instrument_id}@{venue}"
        if key not in self._funding_rates:
            self._funding_rates[key] = deque(maxlen=500)
        self._funding_rates[key].append((time.time(), rate))

    def scan_opportunities(
        self,
        instruments: list[str],
        venues: list[str] | None = None,
    ) -> list[FundingOpportunity]:
        """Scan for funding arbitrage opportunities."""
        venues = venues or ["hyperliquid"]
        opportunities = []
        opp_id = 0

        for i, inst_a in enumerate(instruments):
            for inst_b in instruments[i + 1:]:
                for venue_a in venues:
                    for venue_b in venues:
                        rate_a = self._latest_rate(f"{inst_a}@{venue_a}")
                        rate_b = self._latest_rate(f"{inst_b}@{venue_b}")

                        if rate_a is None or rate_b is None:
                            continue

                        spread = abs(rate_a - rate_b)
                        if spread <= 0:
                            continue

                        # Annualize
                        annualized = spread * self.funding_periods * 365

                        if annualized < self.min_carry:
                            continue

                        # Direction: short the higher-paying, long the lower
                        if rate_a > rate_b:
                            direction = "short_a_long_b"
                        else:
                            direction = "long_a_short_b"

                        # Estimate entry cost
                        entry_cost = 5.0  # Default 5 bps per leg

                        # Breakeven
                        carry_per_period = spread * self.max_position_usd
                        if carry_per_period > 0:
                            breakeven = (entry_cost * 2 * self.max_position_usd / 10_000) / carry_per_period * 8
                        else:
                            breakeven = 9999.0

                        # Score
                        score = min(100, annualized * 200)
                        if breakeven < 24:
                            score += 20
                        score = min(100, score)

                        opp = FundingOpportunity(
                            opportunity_id=f"FO-{opp_id:04d}",
                            instrument_a=inst_a,
                            instrument_b=inst_b,
                            venue_a=venue_a,
                            venue_b=venue_b,
                            funding_rate_a=rate_a,
                            funding_rate_b=rate_b,
                            spread_rate=spread,
                            annualized_carry_pct=annualized * 100,
                            direction=direction,
                            estimated_entry_cost_bps=entry_cost * 2,
                            breakeven_hours=breakeven,
                            score=score,
                        )
                        opportunities.append(opp)
                        opp_id += 1

        opportunities.sort(key=lambda o: o.score, reverse=True)
        self._opportunities = opportunities[:20]

        return self._opportunities

    def apply_funding_payment(
        self,
        position_id: str,
        rate_a: float,
        rate_b: float,
    ) -> float:
        """Apply a funding payment to a carry position."""
        pos = self._positions.get(position_id)
        if not pos:
            return 0.0

        # Calculate carry PnL
        if pos.side_a == "short":
            carry = pos.size_usd * rate_a  # Receive funding when short
        else:
            carry = -pos.size_usd * rate_a  # Pay funding when long

        if pos.side_b == "short":
            carry += pos.size_usd * rate_b
        else:
            carry -= pos.size_usd * rate_b

        pos.accumulated_carry_pnl += carry
        pos.current_funding_spread = abs(rate_a - rate_b)
        pos.last_funding_ts = time.time()
        pos.funding_periods_collected += 1

        return carry

    def check_exits(self) -> list[str]:
        """Check which carry positions should be closed."""
        exits = []
        for pos_id, pos in self._positions.items():
            # Exit if funding spread has collapsed
            if pos.current_funding_spread > 0:
                current_annual = pos.current_funding_spread * self.funding_periods * 365
                if current_annual < self.exit_threshold:
                    exits.append(pos_id)
                    continue

            # Exit if total PnL is very negative (carry not covering costs)
            if pos.hold_hours > 48 and pos.total_pnl < 0:
                exits.append(pos_id)

        return exits

    def close_position(self, position_id: str, reason: str = "") -> dict[str, Any]:
        """Close a carry position."""
        pos = self._positions.get(position_id)
        if not pos:
            return {"error": "Position not found"}

        result = {
            "position_id": position_id,
            "carry_pnl": round(pos.accumulated_carry_pnl, 4),
            "price_pnl": round(pos.accumulated_price_pnl, 4),
            "total_pnl": round(pos.total_pnl, 4),
            "hold_hours": round(pos.hold_hours, 2),
            "funding_periods": pos.funding_periods_collected,
            "reason": reason,
            "ts": time.time(),
        }
        self._closed_trades.append(result)
        del self._positions[position_id]

        logger.info("carry_closed", **result)
        return result

    def _latest_rate(self, key: str) -> float | None:
        history = self._funding_rates.get(key)
        if not history:
            return None
        ts, rate = history[-1]
        if time.time() - ts > 3600:
            return None
        return rate

    def predict_funding(self, instrument_id: str, venue: str = "hyperliquid") -> dict[str, Any]:
        """Simple funding rate prediction using EMA."""
        key = f"{instrument_id}@{venue}"
        history = self._funding_rates.get(key)
        if not history or len(history) < 5:
            return {"predicted_rate": 0.0, "confidence": 0.0}

        rates = np.array([r for _, r in history])
        # EMA prediction
        weights = np.exp(np.linspace(-1, 0, len(rates)))
        weights /= weights.sum()
        predicted = float(np.sum(rates * weights))

        # Confidence based on stability
        std = float(np.std(rates[-20:])) if len(rates) >= 20 else float(np.std(rates))
        mean = float(np.mean(rates[-20:])) if len(rates) >= 20 else float(np.mean(rates))
        cv = std / abs(mean) if abs(mean) > 1e-10 else 10.0
        confidence = max(0, min(1, 1 - cv))

        return {
            "instrument": instrument_id,
            "venue": venue,
            "predicted_rate": round(predicted, 8),
            "current_rate": round(float(rates[-1]), 8),
            "confidence": round(confidence, 4),
            "annualized_pct": round(predicted * self.funding_periods * 365 * 100, 2),
        }

    def performance_summary(self) -> dict[str, Any]:
        """Overall carry strategy performance."""
        all_trades = self._closed_trades
        if not all_trades:
            return {"total_trades": 0, "active_positions": len(self._positions)}

        carry_pnls = [t["carry_pnl"] for t in all_trades]
        total_pnls = [t["total_pnl"] for t in all_trades]
        hold_hours = [t["hold_hours"] for t in all_trades]

        return {
            "total_trades": len(all_trades),
            "active_positions": len(self._positions),
            "total_carry_pnl": round(sum(carry_pnls), 4),
            "total_pnl": round(sum(total_pnls), 4),
            "avg_carry_pnl": round(float(np.mean(carry_pnls)), 4),
            "avg_hold_hours": round(float(np.mean(hold_hours)), 2),
            "win_rate": round(
                sum(1 for p in total_pnls if p > 0) / len(total_pnls), 4
            ),
            "opportunities_detected": len(self._opportunities),
        }
