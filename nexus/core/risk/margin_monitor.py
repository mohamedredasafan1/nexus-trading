"""Margin monitor — real-time margin utilization and health tracking.

Monitors cross-margin and isolated margin accounts, tracks utilization,
and prevents margin calls before they happen.

Features:
- Real-time margin utilization tracking
- Cross-margin portfolio margin calculation
- Margin efficiency optimization
- Auto-deleverage risk detection
- Margin call prevention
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
class MarginSnapshot:
    """Point-in-time margin account state."""
    total_equity_usd: float
    total_margin_used_usd: float
    available_margin_usd: float
    margin_utilization_pct: float
    unrealized_pnl_usd: float
    maintenance_margin_usd: float
    margin_level: float  # equity / maint_margin (> 1 = safe)
    auto_deleverage_risk: float  # 0-1, higher = more at risk
    ts: float = 0.0

    def __post_init__(self) -> None:
        if self.ts == 0.0:
            self.ts = time.time()

    @property
    def is_healthy(self) -> bool:
        return self.margin_level > 1.5 and self.margin_utilization_pct < 0.80

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_equity_usd": round(self.total_equity_usd, 2),
            "total_margin_used_usd": round(self.total_margin_used_usd, 2),
            "available_margin_usd": round(self.available_margin_usd, 2),
            "margin_utilization_pct": round(self.margin_utilization_pct, 4),
            "unrealized_pnl_usd": round(self.unrealized_pnl_usd, 2),
            "maintenance_margin_usd": round(self.maintenance_margin_usd, 2),
            "margin_level": round(self.margin_level, 4),
            "auto_deleverage_risk": round(self.auto_deleverage_risk, 4),
            "is_healthy": self.is_healthy,
        }


@dataclass(slots=True)
class PositionMargin:
    """Margin details for a single position."""
    instrument_id: str
    notional_usd: float
    initial_margin_usd: float
    maintenance_margin_usd: float
    leverage: float
    margin_contribution_pct: float  # % of total margin used
    cross_margin_benefit: float  # Reduction from portfolio margining

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


class MarginMonitor:
    """
    Real-time margin utilization monitor.

    Tracks margin health across all positions and provides
    early warning when margin utilization approaches dangerous levels.

    Parameters:
        warning_utilization: Margin utilization warning threshold
        critical_utilization: Critical utilization (reduce positions)
        target_margin_level: Target margin level (equity / maint_margin)
        initial_margin_pct: Default initial margin requirement
        maintenance_margin_pct: Default maintenance margin
    """

    def __init__(
        self,
        warning_utilization: float = 0.70,
        critical_utilization: float = 0.85,
        target_margin_level: float = 3.0,
        initial_margin_pct: float = 0.10,
        maintenance_margin_pct: float = 0.005,
        history_limit: int = 1000,
    ) -> None:
        self.warning_utilization = warning_utilization
        self.critical_utilization = critical_utilization
        self.target_margin_level = target_margin_level
        self.initial_margin_pct = initial_margin_pct
        self.maintenance_margin_pct = maintenance_margin_pct

        self._equity: float = 0.0
        self._positions: dict[str, dict[str, float]] = {}
        self._snapshot_history: deque[MarginSnapshot] = deque(maxlen=history_limit)
        self._alerts: list[dict[str, Any]] = []

    def update_equity(self, equity_usd: float) -> None:
        """Update total account equity."""
        self._equity = equity_usd

    def update_position(
        self,
        instrument_id: str,
        notional_usd: float,
        leverage: float,
        unrealized_pnl: float = 0.0,
    ) -> None:
        """Update a position for margin tracking."""
        self._positions[instrument_id] = {
            "notional": notional_usd,
            "leverage": leverage,
            "initial_margin": notional_usd / leverage if leverage > 0 else notional_usd,
            "maintenance_margin": notional_usd * self.maintenance_margin_pct,
            "unrealized_pnl": unrealized_pnl,
        }

    def remove_position(self, instrument_id: str) -> None:
        self._positions.pop(instrument_id, None)

    def snapshot(self) -> MarginSnapshot:
        """Take a margin snapshot."""
        total_margin_used = sum(p["initial_margin"] for p in self._positions.values())
        total_maint = sum(p["maintenance_margin"] for p in self._positions.values())
        total_pnl = sum(p["unrealized_pnl"] for p in self._positions.values())

        effective_equity = self._equity + total_pnl
        available = max(0, effective_equity - total_margin_used)
        utilization = total_margin_used / effective_equity if effective_equity > 0 else 1.0
        margin_level = effective_equity / total_maint if total_maint > 0 else 999.0

        # ADL risk: higher when more leveraged with lower PnL
        total_notional = sum(p["notional"] for p in self._positions.values())
        adl_risk = 0.0
        if total_notional > 0 and effective_equity > 0:
            avg_leverage = total_notional / effective_equity
            pnl_ratio = total_pnl / effective_equity
            adl_risk = min(1.0, max(0.0, (avg_leverage / 20) * (1 - pnl_ratio)))

        snap = MarginSnapshot(
            total_equity_usd=effective_equity,
            total_margin_used_usd=total_margin_used,
            available_margin_usd=available,
            margin_utilization_pct=utilization,
            unrealized_pnl_usd=total_pnl,
            maintenance_margin_usd=total_maint,
            margin_level=margin_level,
            auto_deleverage_risk=adl_risk,
        )

        self._snapshot_history.append(snap)
        self._check_alerts(snap)

        return snap

    def position_margins(self) -> list[PositionMargin]:
        """Get margin breakdown per position."""
        total_margin = sum(p["initial_margin"] for p in self._positions.values())
        results = []

        for inst_id, pos in self._positions.items():
            # Simplified cross-margin benefit (would use proper correlation in production)
            cross_benefit = 0.0
            if len(self._positions) > 1:
                cross_benefit = pos["initial_margin"] * 0.10  # ~10% benefit from diversification

            results.append(PositionMargin(
                instrument_id=inst_id,
                notional_usd=pos["notional"],
                initial_margin_usd=pos["initial_margin"],
                maintenance_margin_usd=pos["maintenance_margin"],
                leverage=pos["leverage"],
                margin_contribution_pct=pos["initial_margin"] / total_margin if total_margin > 0 else 0.0,
                cross_margin_benefit=cross_benefit,
            ))

        return results

    def max_additional_notional(self, leverage: float = 5.0) -> float:
        """Calculate maximum additional notional that can be opened."""
        snap = self.snapshot()
        margin_per_dollar = 1.0 / leverage
        return snap.available_margin_usd / margin_per_dollar if margin_per_dollar > 0 else 0.0

    def can_open_position(
        self, notional_usd: float, leverage: float,
    ) -> tuple[bool, str]:
        """Check if there's enough margin to open a position."""
        required_margin = notional_usd / leverage if leverage > 0 else notional_usd
        snap = self.snapshot()

        if required_margin > snap.available_margin_usd:
            return False, f"Insufficient margin: need ${required_margin:.2f}, have ${snap.available_margin_usd:.2f}"

        new_utilization = (snap.total_margin_used_usd + required_margin) / snap.total_equity_usd \
            if snap.total_equity_usd > 0 else 1.0

        if new_utilization > self.critical_utilization:
            return False, f"Would exceed critical margin utilization: {new_utilization*100:.1f}%"

        return True, "OK"

    def margin_efficiency(self) -> dict[str, Any]:
        """Analyze margin efficiency."""
        if not self._positions:
            return {"status": "no_positions"}

        total_notional = sum(p["notional"] for p in self._positions.values())
        total_margin = sum(p["initial_margin"] for p in self._positions.values())
        effective_leverage = total_notional / self._equity if self._equity > 0 else 0.0

        # Ideal margin with portfolio margining
        position_count = len(self._positions)
        diversification_benefit = min(0.25, position_count * 0.05)
        ideal_margin = total_margin * (1 - diversification_benefit)

        return {
            "total_notional_usd": round(total_notional, 2),
            "total_margin_used_usd": round(total_margin, 2),
            "effective_leverage": round(effective_leverage, 2),
            "position_count": position_count,
            "avg_leverage": round(
                total_notional / total_margin if total_margin > 0 else 0, 2
            ),
            "diversification_benefit_pct": round(diversification_benefit * 100, 1),
            "ideal_margin_usd": round(ideal_margin, 2),
            "margin_waste_usd": round(total_margin - ideal_margin, 2),
        }

    def _check_alerts(self, snap: MarginSnapshot) -> None:
        """Check for margin alerts."""
        if snap.margin_utilization_pct > self.critical_utilization:
            alert = {
                "level": "critical",
                "message": f"Margin utilization CRITICAL: {snap.margin_utilization_pct*100:.1f}%",
                "utilization": snap.margin_utilization_pct,
                "ts": time.time(),
            }
            self._alerts.append(alert)
            logger.critical("margin_critical", utilization=round(snap.margin_utilization_pct * 100, 1))

        elif snap.margin_utilization_pct > self.warning_utilization:
            alert = {
                "level": "warning",
                "message": f"Margin utilization WARNING: {snap.margin_utilization_pct*100:.1f}%",
                "utilization": snap.margin_utilization_pct,
                "ts": time.time(),
            }
            self._alerts.append(alert)
            logger.warning("margin_warning", utilization=round(snap.margin_utilization_pct * 100, 1))

        if len(self._alerts) > 200:
            self._alerts = self._alerts[-100:]

    def recent_alerts(self, n: int = 20) -> list[dict[str, Any]]:
        return self._alerts[-n:]

    def history(self, n: int = 100) -> list[dict[str, Any]]:
        return [s.to_dict() for s in list(self._snapshot_history)[-n:]]

    def status(self) -> dict[str, Any]:
        snap = self.snapshot()
        return {
            **snap.to_dict(),
            "position_count": len(self._positions),
            "total_alerts": len(self._alerts),
            **self.margin_efficiency(),
        }
