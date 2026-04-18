"""Funding rate tracker — monitors and records funding payments across venues.

Tracks 8-hourly funding rate payments on Hyperliquid/Binance/Bybit.
Identifies carry opportunities and funding divergence between venues.
Feeds FundingRateUpdate events to the carry harvester strategy.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass
class FundingRateUpdate:
    """Funding rate update event from an exchange."""
    instrument_id: str
    venue: str
    rate: float                  # Current funding rate (e.g., 0.0001 = 0.01%)
    predicted_rate: float = 0.0  # Next predicted rate
    ts: float = field(default_factory=time.time)
    payment_interval_hours: float = 8.0

    @property
    def annualized_rate(self) -> float:
        """Annualized funding rate (365 days × 3 payments/day for 8h interval)."""
        payments_per_year = (365 * 24) / self.payment_interval_hours
        return self.rate * payments_per_year

    @property
    def daily_rate(self) -> float:
        """Daily funding rate."""
        payments_per_day = 24 / self.payment_interval_hours
        return self.rate * payments_per_day


@dataclass
class FundingHistory:
    """Historical funding rates for an instrument."""
    instrument_id: str
    rates: list[FundingRateUpdate] = field(default_factory=list)
    max_history: int = 500

    def add(self, update: FundingRateUpdate) -> None:
        self.rates.append(update)
        if len(self.rates) > self.max_history:
            self.rates = self.rates[-self.max_history // 2:]

    @property
    def mean_rate(self) -> float:
        if not self.rates:
            return 0.0
        return float(np.mean([r.rate for r in self.rates]))

    @property
    def std_rate(self) -> float:
        if len(self.rates) < 2:
            return 0.0
        return float(np.std([r.rate for r in self.rates]))

    @property
    def latest(self) -> FundingRateUpdate | None:
        return self.rates[-1] if self.rates else None

    def rate_percentile(self, rate: float) -> float:
        """Where does this rate fall in the historical distribution?"""
        if len(self.rates) < 10:
            return 50.0
        all_rates = sorted(r.rate for r in self.rates)
        rank = sum(1 for r in all_rates if r <= rate)
        return (rank / len(all_rates)) * 100


class FundingTracker:
    """
    Real-time funding rate monitoring and carry analysis.

    Features:
    - Track funding rates across multiple venues (Hyperliquid, Binance, Bybit)
    - Detect funding rate divergence between venues (venue arb opportunity)
    - Calculate carry P&L attribution for each leg
    - Alert when funding spikes (potential liquidation cascade indicator)
    - Historical funding rate analysis for regime detection
    """

    def __init__(self) -> None:
        self._histories: dict[str, FundingHistory] = {}
        self._venue_rates: dict[str, dict[str, FundingRateUpdate]] = {}
        self._callbacks: list[Any] = []
        self._cumulative_carry: dict[str, float] = {}

    def update(self, event: FundingRateUpdate) -> dict[str, Any] | None:
        """
        Process a funding rate update. Returns alert dict if anomaly detected.
        """
        key = f"{event.venue}:{event.instrument_id}"

        # Store in history
        if key not in self._histories:
            self._histories[key] = FundingHistory(instrument_id=key)
        self._histories[key].add(event)

        # Store latest by venue
        if event.venue not in self._venue_rates:
            self._venue_rates[event.venue] = {}
        self._venue_rates[event.venue][event.instrument_id] = event

        # Check for anomalies
        alert = self._check_anomalies(event)

        logger.debug(
            "funding_update",
            instrument=event.instrument_id,
            venue=event.venue,
            rate=f"{event.rate*100:.4f}%",
            annualized=f"{event.annualized_rate*100:.1f}%",
        )

        # Notify callbacks
        for cb in self._callbacks:
            try:
                cb(event)
            except Exception as e:
                logger.warning("funding_callback_error", error=str(e))

        return alert

    def on_update(self, callback: Any) -> None:
        """Register a callback for funding rate updates."""
        self._callbacks.append(callback)

    def _check_anomalies(self, event: FundingRateUpdate) -> dict[str, Any] | None:
        """Check for funding rate anomalies that warrant alerts."""
        key = f"{event.venue}:{event.instrument_id}"
        history = self._histories.get(key)
        if not history or len(history.rates) < 20:
            return None

        # Spike detection: rate is >3 std devs from mean
        z_score = (event.rate - history.mean_rate) / (history.std_rate + 1e-12)
        if abs(z_score) > 3.0:
            alert = {
                "type": "funding_spike",
                "instrument": event.instrument_id,
                "venue": event.venue,
                "rate": event.rate,
                "z_score": round(z_score, 2),
                "mean_rate": round(history.mean_rate, 6),
                "percentile": round(history.rate_percentile(event.rate), 1),
                "ts": event.ts,
                "severity": "high" if abs(z_score) > 5 else "medium",
            }
            logger.warning("funding_spike_detected", **alert)
            return alert

        return None

    def get_cross_venue_divergence(
        self, instrument_id: str
    ) -> dict[str, Any] | None:
        """
        Detect funding rate divergence between venues for the same instrument.
        Divergence > 0.05% per 8h is a venue arbitrage signal.
        """
        rates_by_venue: dict[str, float] = {}
        for venue, instruments in self._venue_rates.items():
            if instrument_id in instruments:
                rates_by_venue[venue] = instruments[instrument_id].rate

        if len(rates_by_venue) < 2:
            return None

        venues = list(rates_by_venue.keys())
        max_venue = max(rates_by_venue, key=rates_by_venue.get)  # type: ignore
        min_venue = min(rates_by_venue, key=rates_by_venue.get)  # type: ignore
        divergence = rates_by_venue[max_venue] - rates_by_venue[min_venue]

        if abs(divergence) > 0.0005:  # >0.05% per 8h
            return {
                "instrument": instrument_id,
                "long_venue": min_venue,  # Go long where funding is lowest
                "short_venue": max_venue,  # Go short where funding is highest
                "divergence": round(divergence, 6),
                "divergence_pct": f"{divergence*100:.3f}%",
                "annualized_arb": f"{divergence * 3 * 365 * 100:.1f}%",
                "rates": rates_by_venue,
            }
        return None

    def calculate_carry_pnl(
        self,
        instrument_id: str,
        position_size: float,
        venue: str = "hyperliquid",
    ) -> dict[str, float]:
        """
        Calculate cumulative carry P&L for a position.
        Positive position = long (pays positive funding, receives negative funding).
        """
        key = f"{venue}:{instrument_id}"
        history = self._histories.get(key)
        if not history or not history.rates:
            return {"carry_pnl": 0.0, "payments": 0}

        total_carry = 0.0
        for rate_update in history.rates:
            # Long pays positive funding, receives negative funding
            payment = -position_size * rate_update.rate
            total_carry += payment

        return {
            "carry_pnl": round(total_carry, 6),
            "payments": len(history.rates),
            "avg_rate": round(history.mean_rate, 8),
            "latest_rate": round(history.latest.rate if history.latest else 0, 8),
        }

    def get_carry_summary(self) -> dict[str, Any]:
        """Summary of all tracked funding rates."""
        summary: dict[str, Any] = {"instruments": {}}
        for key, history in self._histories.items():
            if history.latest:
                summary["instruments"][key] = {
                    "latest_rate": round(history.latest.rate, 8),
                    "annualized": f"{history.latest.annualized_rate*100:.1f}%",
                    "mean_rate": round(history.mean_rate, 8),
                    "observations": len(history.rates),
                }
        summary["venues"] = list(self._venue_rates.keys())
        return summary

    def optimal_carry_leg(
        self, pair: tuple[str, str], venue: str = "hyperliquid"
    ) -> dict[str, Any]:
        """
        For a stat-arb pair, determine which leg should be long vs short
        to maximize carry (funding rate income).
        """
        key_a = f"{venue}:{pair[0]}"
        key_b = f"{venue}:{pair[1]}"

        rate_a = self._histories.get(key_a)
        rate_b = self._histories.get(key_b)

        r_a = rate_a.latest.rate if rate_a and rate_a.latest else 0.0
        r_b = rate_b.latest.rate if rate_b and rate_b.latest else 0.0

        # Long the instrument with LOWER funding (you receive payment)
        # Short the instrument with HIGHER funding (you receive payment)
        if r_a > r_b:
            return {
                "long_leg": pair[1],
                "short_leg": pair[0],
                "carry_advantage": round(abs(r_a - r_b), 8),
                "funding_a": round(r_a, 8),
                "funding_b": round(r_b, 8),
            }
        else:
            return {
                "long_leg": pair[0],
                "short_leg": pair[1],
                "carry_advantage": round(abs(r_b - r_a), 8),
                "funding_a": round(r_a, 8),
                "funding_b": round(r_b, 8),
            }
