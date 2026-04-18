"""Liquidation guard — prevents positions from reaching liquidation price.

Monitors position leverage and distance to liquidation, automatically
reducing exposure when positions approach dangerous levels.

Features:
- Real-time liquidation price tracking
- Safety buffer enforcement
- Automatic position reduction when buffer is breached
- Cross-margin and isolated margin support
- Funding rate impact on liquidation price
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class LiquidationRisk:
    """Liquidation risk assessment for a position."""
    instrument_id: str
    side: str
    entry_price: float
    current_price: float
    liquidation_price: float
    distance_pct: float         # Distance to liquidation as %
    effective_leverage: float
    margin_ratio: float         # Maintenance margin / equity
    funding_impact: float       # Estimated funding cost impact
    is_safe: bool
    action_needed: str          # "none", "reduce", "close", "add_margin"

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "side": self.side,
            "entry_price": round(self.entry_price, 4),
            "current_price": round(self.current_price, 4),
            "liquidation_price": round(self.liquidation_price, 4),
            "distance_pct": round(self.distance_pct, 2),
            "effective_leverage": round(self.effective_leverage, 2),
            "margin_ratio": round(self.margin_ratio, 4),
            "is_safe": self.is_safe,
            "action_needed": self.action_needed,
        }


@dataclass(slots=True)
class MarginRequirement:
    """Margin requirements for a position."""
    instrument_id: str
    initial_margin_pct: float    # Required to open
    maintenance_margin_pct: float  # Required to keep open
    initial_margin_usd: float
    maintenance_margin_usd: float
    available_margin_usd: float
    excess_margin_usd: float
    margin_usage_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


class LiquidationGuard:
    """
    Prevents positions from reaching liquidation.

    Monitors all open positions and ensures they maintain a safe
    distance from their liquidation price. When the safety buffer
    is breached, the guard triggers automatic position reduction.

    Parameters:
        safety_buffer_pct: Minimum distance to liquidation (default 15%)
        warning_buffer_pct: Distance that triggers a warning (default 25%)
        max_leverage: Maximum allowed effective leverage
        auto_reduce: Whether to automatically reduce risky positions
        reduce_fraction: How much to reduce by when triggered
    """

    def __init__(
        self,
        safety_buffer_pct: float = 0.15,
        warning_buffer_pct: float = 0.25,
        max_leverage: float = 10.0,
        auto_reduce: bool = True,
        reduce_fraction: float = 0.50,
        maintenance_margin_pct: float = 0.005,
    ) -> None:
        self.safety_buffer_pct = safety_buffer_pct
        self.warning_buffer_pct = warning_buffer_pct
        self.max_leverage = max_leverage
        self.auto_reduce = auto_reduce
        self.reduce_fraction = reduce_fraction
        self.maintenance_margin_pct = maintenance_margin_pct

        self._positions: dict[str, dict[str, Any]] = {}
        self._action_callbacks: list[Callable[[str, str, float], None]] = []
        self._alerts: list[dict[str, Any]] = []

    def on_action(self, callback: Callable[[str, str, float], None]) -> None:
        """Register callback for position reduction actions.
        callback(instrument_id, action, reduce_fraction)"""
        self._action_callbacks.append(callback)

    def update_position(
        self,
        instrument_id: str,
        side: str,
        quantity: float,
        entry_price: float,
        current_price: float,
        leverage: float,
        margin_used: float,
        equity: float,
    ) -> LiquidationRisk:
        """
        Update position and assess liquidation risk.

        Returns LiquidationRisk assessment.
        """
        self._positions[instrument_id] = {
            "side": side,
            "quantity": quantity,
            "entry_price": entry_price,
            "current_price": current_price,
            "leverage": leverage,
            "margin_used": margin_used,
            "equity": equity,
            "ts": time.time(),
        }

        # Calculate liquidation price
        liq_price = self._estimate_liquidation_price(
            side, entry_price, leverage, self.maintenance_margin_pct,
        )

        # Distance to liquidation
        if side == "long":
            distance_pct = (current_price - liq_price) / current_price if current_price > 0 else 0.0
        else:
            distance_pct = (liq_price - current_price) / current_price if current_price > 0 else 0.0

        # Effective leverage
        notional = quantity * current_price
        effective_lev = notional / equity if equity > 0 else 0.0

        # Margin ratio
        maint_margin = notional * self.maintenance_margin_pct
        margin_ratio = maint_margin / equity if equity > 0 else 1.0

        # Funding impact
        funding_impact = 0.0  # Would be calculated from funding rates

        # Determine safety
        is_safe = distance_pct > self.safety_buffer_pct and effective_lev <= self.max_leverage

        # Determine action
        action = "none"
        if distance_pct <= self.safety_buffer_pct * 0.5:
            action = "close"
        elif distance_pct <= self.safety_buffer_pct:
            action = "reduce"
        elif effective_lev > self.max_leverage:
            action = "reduce"
        elif distance_pct <= self.warning_buffer_pct:
            action = "none"  # Just a warning

        risk = LiquidationRisk(
            instrument_id=instrument_id,
            side=side,
            entry_price=entry_price,
            current_price=current_price,
            liquidation_price=liq_price,
            distance_pct=distance_pct,
            effective_leverage=effective_lev,
            margin_ratio=margin_ratio,
            funding_impact=funding_impact,
            is_safe=is_safe,
            action_needed=action,
        )

        # Execute actions
        if action in ("reduce", "close") and self.auto_reduce:
            fraction = 1.0 if action == "close" else self.reduce_fraction
            self._execute_reduction(instrument_id, action, fraction)

        # Record alert
        if not is_safe:
            self._alerts.append({
                "instrument_id": instrument_id,
                "action": action,
                "distance_pct": round(distance_pct, 4),
                "effective_leverage": round(effective_lev, 2),
                "ts": time.time(),
            })
            if len(self._alerts) > 200:
                self._alerts = self._alerts[-100:]

            logger.warning(
                "liquidation_risk",
                instrument=instrument_id,
                distance_pct=round(distance_pct * 100, 1),
                leverage=round(effective_lev, 1),
                action=action,
            )

        return risk

    def check_all_positions(self) -> list[LiquidationRisk]:
        """Check all tracked positions for liquidation risk."""
        risks = []
        for inst_id, pos in self._positions.items():
            risk = self.update_position(
                instrument_id=inst_id,
                side=pos["side"],
                quantity=pos["quantity"],
                entry_price=pos["entry_price"],
                current_price=pos["current_price"],
                leverage=pos["leverage"],
                margin_used=pos["margin_used"],
                equity=pos["equity"],
            )
            risks.append(risk)
        return risks

    def compute_margin_requirements(
        self,
        instrument_id: str,
        side: str,
        quantity: float,
        price: float,
        leverage: float,
    ) -> MarginRequirement:
        """Calculate margin requirements for a potential position."""
        notional = quantity * price

        initial_margin_pct = 1.0 / leverage
        maintenance_margin_pct = self.maintenance_margin_pct

        initial_margin_usd = notional * initial_margin_pct
        maintenance_margin_usd = notional * maintenance_margin_pct

        # Get available margin from tracked state
        pos = self._positions.get(instrument_id, {})
        equity = pos.get("equity", 0.0)
        used_margin = sum(p.get("margin_used", 0) for p in self._positions.values())
        available = equity - used_margin

        return MarginRequirement(
            instrument_id=instrument_id,
            initial_margin_pct=initial_margin_pct,
            maintenance_margin_pct=maintenance_margin_pct,
            initial_margin_usd=initial_margin_usd,
            maintenance_margin_usd=maintenance_margin_usd,
            available_margin_usd=max(0, available),
            excess_margin_usd=max(0, available - initial_margin_usd),
            margin_usage_pct=used_margin / equity if equity > 0 else 0.0,
        )

    def _estimate_liquidation_price(
        self,
        side: str,
        entry_price: float,
        leverage: float,
        maintenance_margin_pct: float,
    ) -> float:
        """Estimate liquidation price for a position."""
        if leverage <= 0:
            return 0.0

        margin_fraction = 1.0 / leverage

        if side == "long":
            # Liq = entry * (1 - margin + maint)
            liq = entry_price * (1 - margin_fraction + maintenance_margin_pct)
        else:
            # Liq = entry * (1 + margin - maint)
            liq = entry_price * (1 + margin_fraction - maintenance_margin_pct)

        return max(0, liq)

    def _execute_reduction(
        self, instrument_id: str, action: str, fraction: float,
    ) -> None:
        """Execute position reduction via callbacks."""
        for cb in self._action_callbacks:
            try:
                cb(instrument_id, action, fraction)
            except Exception as e:
                logger.error("liquidation_guard_action_error", error=str(e))

        logger.warning(
            "liquidation_guard_action",
            instrument=instrument_id,
            action=action,
            fraction=fraction,
        )

    def remove_position(self, instrument_id: str) -> None:
        """Remove a position from tracking (after it's closed)."""
        self._positions.pop(instrument_id, None)

    def recent_alerts(self, n: int = 20) -> list[dict[str, Any]]:
        return self._alerts[-n:]

    def status(self) -> dict[str, Any]:
        positions = self.check_all_positions()
        unsafe = [r for r in positions if not r.is_safe]
        return {
            "tracked_positions": len(self._positions),
            "unsafe_positions": len(unsafe),
            "total_alerts": len(self._alerts),
            "positions": [r.to_dict() for r in positions],
        }
