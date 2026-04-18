"""Funding rate carry harvester — passive income from funding rate differentials.

When stat-arb z-score is neutral and no entry signal, this strategy:
- Identifies pairs where funding rates diverge between legs
- Goes long the leg paying negative funding (you receive)
- Goes short the leg paying positive funding (you receive)
- Earns 8-hourly funding payments as passive income
- Exits when funding rate flips or z-score breaks out

Revenue source: Hyperliquid funding rates (every 8 hours)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class CarryPosition:
    """Active funding rate carry position."""
    pair_id: str
    long_instrument: str
    short_instrument: str
    size_usd: float
    entry_funding_spread: float
    cumulative_carry_usd: float = 0.0
    payments_received: int = 0
    entry_ts: float = field(default_factory=time.time)
    last_payment_ts: float = 0.0

    @property
    def hold_hours(self) -> float:
        return (time.time() - self.entry_ts) / 3600

    @property
    def annualized_yield(self) -> float:
        if self.hold_hours < 1:
            return 0.0
        hourly_yield = self.cumulative_carry_usd / max(self.size_usd, 1) / max(self.hold_hours, 1)
        return hourly_yield * 8760 * 100  # annualized %


@dataclass
class CarryConfig:
    """Configuration for carry harvesting strategy."""
    min_funding_spread: float = 0.0003   # 0.03% per 8h minimum
    max_carry_allocation_pct: float = 0.30  # Max 30% of equity
    exit_on_z_breakout: float = 1.5      # Exit carry if z-score breaks out
    exit_on_funding_flip: bool = True     # Exit if funding differential flips
    max_positions: int = 3
    recheck_interval_hours: float = 4.0


class CarryHarvester:
    """
    Passive funding rate carry strategy.

    Activates when stat-arb z-score is in the neutral zone (<1.0σ).
    Identifies funding rate differentials between pair legs and
    captures 8-hourly funding payments as passive income.

    Key metrics:
    - Hyperliquid average funding: ~0.01-0.05% per 8h
    - At $1000 notional: $0.10-$0.50 per 8h per leg
    - Annualized: 13-65% APY on carry alone
    """

    def __init__(self, config: CarryConfig | None = None) -> None:
        self.config = config or CarryConfig()
        self._positions: dict[str, CarryPosition] = {}
        self._funding_rates: dict[str, float] = {}
        self._total_carry_usd: float = 0.0

    def update_funding_rate(self, instrument: str, rate: float) -> None:
        """Update latest funding rate for an instrument."""
        self._funding_rates[instrument] = rate

    def evaluate_carry_opportunity(
        self,
        pair_id: str,
        leg_a: str,
        leg_b: str,
        z_score: float,
        equity_usd: float,
    ) -> dict[str, Any] | None:
        """
        Evaluate if carry trade is profitable for this pair.
        Returns entry recommendation or None.
        """
        # Only enter carry in neutral zone
        if abs(z_score) > self.config.exit_on_z_breakout:
            return None

        rate_a = self._funding_rates.get(leg_a, 0.0)
        rate_b = self._funding_rates.get(leg_b, 0.0)
        spread = abs(rate_a - rate_b)

        if spread < self.config.min_funding_spread:
            return None

        if len(self._positions) >= self.config.max_positions:
            return None

        # Determine which leg to long/short for carry
        if rate_a > rate_b:
            # Short A (receive positive funding), Long B
            long_leg, short_leg = leg_b, leg_a
        else:
            long_leg, short_leg = leg_a, leg_b

        max_size = equity_usd * self.config.max_carry_allocation_pct
        recommended_size = min(max_size, equity_usd * 0.15)

        return {
            "pair_id": pair_id,
            "long_leg": long_leg,
            "short_leg": short_leg,
            "funding_spread": round(spread, 6),
            "funding_spread_pct": f"{spread*100:.4f}%",
            "annualized_carry_pct": f"{spread * 3 * 365 * 100:.1f}%",
            "recommended_size_usd": round(recommended_size, 2),
            "rate_a": round(rate_a, 8),
            "rate_b": round(rate_b, 8),
        }

    def open_carry(
        self,
        pair_id: str,
        long_instrument: str,
        short_instrument: str,
        size_usd: float,
    ) -> CarryPosition:
        """Open a carry position."""
        rate_long = self._funding_rates.get(long_instrument, 0.0)
        rate_short = self._funding_rates.get(short_instrument, 0.0)
        spread = rate_short - rate_long  # Positive = earning carry

        pos = CarryPosition(
            pair_id=pair_id,
            long_instrument=long_instrument,
            short_instrument=short_instrument,
            size_usd=size_usd,
            entry_funding_spread=spread,
        )
        self._positions[pair_id] = pos
        logger.info(
            "carry_opened",
            pair=pair_id,
            long=long_instrument,
            short=short_instrument,
            size=size_usd,
            funding_spread=round(spread, 6),
        )
        return pos

    def process_funding_payment(
        self, pair_id: str, payment_usd: float
    ) -> None:
        """Record a funding payment for an active carry position."""
        pos = self._positions.get(pair_id)
        if not pos:
            return
        pos.cumulative_carry_usd += payment_usd
        pos.payments_received += 1
        pos.last_payment_ts = time.time()
        self._total_carry_usd += payment_usd

        logger.info(
            "carry_payment",
            pair=pair_id,
            payment=round(payment_usd, 4),
            cumulative=round(pos.cumulative_carry_usd, 4),
        )

    def should_exit(self, pair_id: str, z_score: float) -> tuple[bool, str]:
        """Check if carry position should be exited."""
        pos = self._positions.get(pair_id)
        if not pos:
            return False, ""

        # Z-score breakout → stat-arb takes priority
        if abs(z_score) > self.config.exit_on_z_breakout:
            return True, "z_score_breakout"

        # Funding flip
        if self.config.exit_on_funding_flip:
            rate_long = self._funding_rates.get(pos.long_instrument, 0.0)
            rate_short = self._funding_rates.get(pos.short_instrument, 0.0)
            current_spread = rate_short - rate_long
            if current_spread < 0:
                return True, "funding_flipped"

        return False, ""

    def close_carry(self, pair_id: str, reason: str) -> dict[str, Any] | None:
        """Close a carry position."""
        pos = self._positions.pop(pair_id, None)
        if not pos:
            return None

        result = {
            "pair_id": pair_id,
            "reason": reason,
            "carry_pnl_usd": round(pos.cumulative_carry_usd, 4),
            "payments": pos.payments_received,
            "hold_hours": round(pos.hold_hours, 2),
            "annualized_yield": round(pos.annualized_yield, 2),
        }
        logger.info("carry_closed", **result)
        return result

    def summary(self) -> dict[str, Any]:
        return {
            "active_positions": len(self._positions),
            "total_carry_usd": round(self._total_carry_usd, 4),
            "positions": [
                {
                    "pair_id": p.pair_id,
                    "carry_usd": round(p.cumulative_carry_usd, 4),
                    "payments": p.payments_received,
                    "hold_hours": round(p.hold_hours, 2),
                    "annualized_yield": round(p.annualized_yield, 2),
                }
                for p in self._positions.values()
            ],
        }
