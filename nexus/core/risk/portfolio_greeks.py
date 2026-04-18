"""Portfolio Greeks — delta, gamma, vega, theta for perpetual futures portfolio.

Tracks portfolio-level sensitivities for risk management:
- Delta: directional exposure
- Gamma: convexity/curvature of delta
- Vega: sensitivity to volatility changes
- Theta: time decay (funding-driven for perps)
- Cross-gamma: sensitivity between correlated positions

For perpetual futures (no expiry), Greeks are adapted:
- Theta comes from funding payments
- Gamma is approximated from position convexity
- Vega from implied volatility changes affecting spread dynamics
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
class PositionGreek:
    """Greeks for a single position."""
    instrument_id: str
    side: str
    notional_usd: float
    delta: float               # Dollar delta (directional exposure)
    gamma: float               # Dollar gamma (delta sensitivity)
    vega: float                # Dollar vega (vol sensitivity)
    theta: float               # Dollar theta (daily funding cost)
    funding_rate: float        # Current funding rate

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


@dataclass(slots=True)
class PortfolioGreekSummary:
    """Aggregated portfolio-level Greeks."""
    net_delta_usd: float           # Net directional exposure
    gross_delta_usd: float         # Gross directional exposure
    delta_neutral_deviation: float  # How far from perfect hedge
    total_gamma: float
    total_vega: float
    total_theta_daily: float       # Daily theta (funding costs)
    total_theta_annual: float
    position_count: int
    funding_pnl_estimate_daily: float
    is_delta_neutral: bool
    ts: float = 0.0

    def __post_init__(self) -> None:
        if self.ts == 0.0:
            self.ts = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "net_delta_usd": round(self.net_delta_usd, 2),
            "gross_delta_usd": round(self.gross_delta_usd, 2),
            "delta_neutral_deviation": round(self.delta_neutral_deviation, 4),
            "total_gamma": round(self.total_gamma, 4),
            "total_vega": round(self.total_vega, 4),
            "total_theta_daily": round(self.total_theta_daily, 4),
            "total_theta_annual": round(self.total_theta_annual, 2),
            "position_count": self.position_count,
            "funding_pnl_estimate_daily": round(self.funding_pnl_estimate_daily, 4),
            "is_delta_neutral": self.is_delta_neutral,
        }


class PortfolioGreeks:
    """
    Calculates and monitors portfolio-level Greeks for perpetual futures.

    For a delta-neutral stat-arb portfolio:
    - Net delta should be ~0 (long + short legs cancel)
    - Theta is dominated by funding payments
    - Gamma captures convexity from Kalman hedge ratio changes
    - Vega matters when vol changes affect spread behavior

    Parameters:
        delta_neutral_threshold_usd: Max net delta for "neutral" status
        funding_periods_per_day: Funding payment frequency (default 3 for 8h)
        vol_sensitivity_window: Window for vega estimation
    """

    def __init__(
        self,
        delta_neutral_threshold_usd: float = 100.0,
        funding_periods_per_day: float = 3.0,
        vol_sensitivity_window: int = 30,
        gamma_bump_pct: float = 0.01,
    ) -> None:
        self.delta_neutral_threshold = delta_neutral_threshold_usd
        self.funding_periods_per_day = funding_periods_per_day
        self.vol_window = vol_sensitivity_window
        self.gamma_bump = gamma_bump_pct

        self._positions: dict[str, dict[str, Any]] = {}
        self._funding_rates: dict[str, float] = {}
        self._volatilities: dict[str, deque[float]] = {}
        self._price_history: dict[str, deque[float]] = {}
        self._greek_history: deque[PortfolioGreekSummary] = deque(maxlen=500)

    def update_position(
        self,
        instrument_id: str,
        side: str,
        quantity: float,
        current_price: float,
        entry_price: float = 0.0,
    ) -> None:
        """Update a position for Greek calculation."""
        self._positions[instrument_id] = {
            "side": side,
            "quantity": quantity,
            "current_price": current_price,
            "entry_price": entry_price or current_price,
            "notional": quantity * current_price,
        }

        # Track price history for gamma/vega
        if instrument_id not in self._price_history:
            self._price_history[instrument_id] = deque(maxlen=500)
        self._price_history[instrument_id].append(current_price)

    def update_funding_rate(self, instrument_id: str, rate: float) -> None:
        """Update funding rate for theta calculation."""
        self._funding_rates[instrument_id] = rate

    def remove_position(self, instrument_id: str) -> None:
        self._positions.pop(instrument_id, None)

    def compute_position_greeks(self, instrument_id: str) -> PositionGreek | None:
        """Compute Greeks for a single position."""
        pos = self._positions.get(instrument_id)
        if not pos:
            return None

        side = pos["side"]
        notional = pos["notional"]
        sign = 1.0 if side == "long" else -1.0
        funding = self._funding_rates.get(instrument_id, 0.0)

        # Delta: signed notional exposure
        delta = sign * notional

        # Gamma: estimated from price history curvature
        gamma = self._estimate_gamma(instrument_id, notional)

        # Vega: estimated from vol-PnL sensitivity
        vega = self._estimate_vega(instrument_id, notional)

        # Theta: daily funding cost
        # Long pays positive funding, short receives
        theta_per_period = -sign * notional * funding
        theta_daily = theta_per_period * self.funding_periods_per_day

        return PositionGreek(
            instrument_id=instrument_id,
            side=side,
            notional_usd=notional,
            delta=delta,
            gamma=gamma,
            vega=vega,
            theta=theta_daily,
            funding_rate=funding,
        )

    def compute_portfolio_greeks(self) -> PortfolioGreekSummary:
        """Compute aggregated portfolio Greeks."""
        if not self._positions:
            return self._empty_summary()

        greeks = []
        for inst_id in self._positions:
            g = self.compute_position_greeks(inst_id)
            if g:
                greeks.append(g)

        net_delta = sum(g.delta for g in greeks)
        gross_delta = sum(abs(g.delta) for g in greeks)
        total_gamma = sum(g.gamma for g in greeks)
        total_vega = sum(g.vega for g in greeks)
        total_theta = sum(g.theta for g in greeks)
        funding_daily = sum(g.theta for g in greeks)

        # Delta neutral deviation
        deviation = abs(net_delta) / gross_delta if gross_delta > 0 else 0.0

        summary = PortfolioGreekSummary(
            net_delta_usd=net_delta,
            gross_delta_usd=gross_delta,
            delta_neutral_deviation=deviation,
            total_gamma=total_gamma,
            total_vega=total_vega,
            total_theta_daily=total_theta,
            total_theta_annual=total_theta * 365,
            position_count=len(greeks),
            funding_pnl_estimate_daily=funding_daily,
            is_delta_neutral=abs(net_delta) < self.delta_neutral_threshold,
        )

        self._greek_history.append(summary)
        return summary

    def delta_hedge_recommendation(self) -> dict[str, Any]:
        """
        Recommend trades to restore delta neutrality.

        Returns adjustment needed per instrument.
        """
        summary = self.compute_portfolio_greeks()

        if summary.is_delta_neutral:
            return {
                "action": "none",
                "net_delta": round(summary.net_delta_usd, 2),
                "adjustments": [],
            }

        # Find the largest delta contributor
        adjustments = []
        for inst_id, pos in self._positions.items():
            g = self.compute_position_greeks(inst_id)
            if g:
                # How much this position contributes to net delta
                contribution = g.delta / summary.net_delta_usd if summary.net_delta_usd != 0 else 0.0
                if abs(contribution) > 0.3:
                    # Significant contributor
                    hedge_qty = abs(summary.net_delta_usd / pos["current_price"])
                    hedge_side = "sell" if g.delta > 0 else "buy"
                    adjustments.append({
                        "instrument_id": inst_id,
                        "action": hedge_side,
                        "quantity": round(hedge_qty, 6),
                        "current_delta": round(g.delta, 2),
                        "contribution_pct": round(contribution * 100, 1),
                    })

        return {
            "action": "rebalance",
            "net_delta": round(summary.net_delta_usd, 2),
            "adjustments": adjustments,
        }

    def funding_forecast(self, hours: float = 24.0) -> dict[str, Any]:
        """Forecast funding costs over a time horizon."""
        periods = hours / (24 / self.funding_periods_per_day)
        position_forecasts = []
        total_cost = 0.0

        for inst_id, pos in self._positions.items():
            rate = self._funding_rates.get(inst_id, 0.0)
            sign = 1.0 if pos["side"] == "long" else -1.0
            cost_per_period = -sign * pos["notional"] * rate
            total_period_cost = cost_per_period * periods

            position_forecasts.append({
                "instrument_id": inst_id,
                "side": pos["side"],
                "notional": round(pos["notional"], 2),
                "funding_rate": round(rate, 6),
                "cost_per_period": round(cost_per_period, 4),
                "total_cost": round(total_period_cost, 4),
            })
            total_cost += total_period_cost

        return {
            "horizon_hours": hours,
            "num_periods": round(periods, 1),
            "total_funding_cost": round(total_cost, 4),
            "annualized_cost": round(total_cost * (365 * 24 / hours), 2),
            "positions": position_forecasts,
        }

    def _estimate_gamma(self, instrument_id: str, notional: float) -> float:
        """Estimate position gamma from price history."""
        prices = self._price_history.get(instrument_id)
        if not prices or len(prices) < 10:
            return 0.0

        p = np.array(list(prices))
        returns = np.diff(np.log(p))
        if len(returns) < 5:
            return 0.0

        # Second derivative of PnL w.r.t. price
        # For linear positions, gamma is small
        # For positions with non-linear payoff (e.g., due to leverage)
        second_diff = np.diff(returns)
        gamma = float(np.std(second_diff)) * notional * 100
        return gamma

    def _estimate_vega(self, instrument_id: str, notional: float) -> float:
        """Estimate vega from vol sensitivity."""
        prices = self._price_history.get(instrument_id)
        if not prices or len(prices) < 20:
            return 0.0

        p = np.array(list(prices))
        returns = np.diff(np.log(p))

        # Rolling vol
        if len(returns) < self.vol_window:
            return 0.0

        vol = np.std(returns[-self.vol_window:])
        vol_prev = np.std(returns[-self.vol_window * 2:-self.vol_window]) \
            if len(returns) >= self.vol_window * 2 else vol

        # Vega = sensitivity of position value to vol change
        vol_change = vol - vol_prev if vol_prev > 0 else 0.0
        vega = notional * vol_change * 100
        return float(vega)

    def _empty_summary(self) -> PortfolioGreekSummary:
        return PortfolioGreekSummary(
            net_delta_usd=0.0,
            gross_delta_usd=0.0,
            delta_neutral_deviation=0.0,
            total_gamma=0.0,
            total_vega=0.0,
            total_theta_daily=0.0,
            total_theta_annual=0.0,
            position_count=0,
            funding_pnl_estimate_daily=0.0,
            is_delta_neutral=True,
        )

    def greek_history(self, n: int = 50) -> list[dict[str, Any]]:
        return [g.to_dict() for g in list(self._greek_history)[-n:]]

    def status(self) -> dict[str, Any]:
        summary = self.compute_portfolio_greeks()
        return {
            **summary.to_dict(),
            "funding_forecast_24h": self.funding_forecast(24.0),
            "delta_hedge": self.delta_hedge_recommendation(),
        }
