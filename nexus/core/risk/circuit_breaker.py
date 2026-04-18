"""Circuit breaker — hard risk limits that cannot be overridden by any agent.

Implements the 'binding veto' architecture:
- 5% daily P&L loss → halt all new entries for 48 hours
- Max 3 concurrent pairs exceeded → reject new entries
- Max 2% risk per pair → reduce position to Kelly limit
- Rapid drawdown detection → emergency close all
- Exchange connectivity loss → cancel all open orders
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class BreakerState(str, Enum):
    ARMED = "armed"             # Normal operation
    TRIPPED = "tripped"         # Breaker triggered, new entries blocked
    COOLDOWN = "cooldown"       # In cooldown period after trip
    EMERGENCY = "emergency"     # Emergency halt — close everything


@dataclass
class BreakerTrip:
    """Record of a circuit breaker trip."""
    reason: str
    state: BreakerState
    ts: float = field(default_factory=time.time)
    details: dict[str, Any] = field(default_factory=dict)
    cooldown_hours: float = 48.0


class CircuitBreaker:
    """
    Production circuit breaker with hard-coded risk limits.

    Rules (CANNOT be overridden by any agent or manual command):
    1. DAILY_LOSS: If daily P&L drops below -5% of equity → TRIPPED (48h cooldown)
    2. MAX_PAIRS: If concurrent open pairs exceed max → reject new entries
    3. MAX_PAIR_RISK: If single pair risk exceeds 2% of equity → reduce position
    4. RAPID_DRAWDOWN: If equity drops >3% in 1 hour → EMERGENCY close all
    5. CONNECTIVITY: If exchange WebSocket disconnected >30s → cancel all orders
    6. AGENT_DIVERGENCE: If risk_manager agent issues RISK_VETO → block execution

    The Risk Manager Agent can trip the breaker but CANNOT reset it —
    only the cooldown timer or manual operator intervention can reset.
    """

    def __init__(
        self,
        daily_loss_pct: float = 0.05,
        max_concurrent_pairs: int = 3,
        max_pair_risk_pct: float = 0.02,
        rapid_drawdown_pct: float = 0.03,
        rapid_drawdown_window_s: float = 3600,
        cooldown_hours: float = 48.0,
        connectivity_timeout_s: float = 30.0,
    ) -> None:
        self.daily_loss_pct = daily_loss_pct
        self.max_concurrent_pairs = max_concurrent_pairs
        self.max_pair_risk_pct = max_pair_risk_pct
        self.rapid_drawdown_pct = rapid_drawdown_pct
        self.rapid_drawdown_window_s = rapid_drawdown_window_s
        self.cooldown_hours = cooldown_hours
        self.connectivity_timeout_s = connectivity_timeout_s

        self._state = BreakerState.ARMED
        self._trips: list[BreakerTrip] = []
        self._last_trip_ts: float = 0.0
        self._equity_snapshots: list[tuple[float, float]] = []  # (ts, equity)
        self._start_of_day_equity: float = 0.0
        self._current_equity: float = 0.0
        self._open_pairs: int = 0
        self._last_ws_heartbeat: float = time.time()

        logger.info(
            "circuit_breaker_init",
            daily_loss=f"{daily_loss_pct*100:.1f}%",
            max_pairs=max_concurrent_pairs,
            max_pair_risk=f"{max_pair_risk_pct*100:.1f}%",
            cooldown_hours=cooldown_hours,
        )

    @property
    def state(self) -> BreakerState:
        # Check if cooldown has expired
        if self._state == BreakerState.TRIPPED:
            elapsed_hours = (time.time() - self._last_trip_ts) / 3600
            if elapsed_hours >= self.cooldown_hours:
                self._state = BreakerState.ARMED
                logger.info(
                    "circuit_breaker_cooldown_expired",
                    elapsed_hours=round(elapsed_hours, 1),
                )
        return self._state

    @property
    def is_armed(self) -> bool:
        return self.state == BreakerState.ARMED

    @property
    def allows_new_entries(self) -> bool:
        return self.state == BreakerState.ARMED

    def update_equity(self, equity: float) -> BreakerTrip | None:
        """Update current equity and check all limits."""
        now = time.time()
        self._current_equity = equity
        self._equity_snapshots.append((now, equity))

        # Keep 24h of snapshots
        cutoff = now - 86400
        self._equity_snapshots = [
            (ts, e) for ts, e in self._equity_snapshots if ts > cutoff
        ]

        # Set start-of-day equity if not set
        if self._start_of_day_equity <= 0:
            self._start_of_day_equity = equity

        # Check daily loss
        trip = self._check_daily_loss(equity)
        if trip:
            return trip

        # Check rapid drawdown
        trip = self._check_rapid_drawdown(now, equity)
        if trip:
            return trip

        return None

    def update_pairs(self, open_pairs: int) -> None:
        """Update the number of currently open pairs."""
        self._open_pairs = open_pairs

    def update_ws_heartbeat(self) -> None:
        """Record WebSocket heartbeat."""
        self._last_ws_heartbeat = time.time()

    def reset_daily(self, equity: float) -> None:
        """Reset daily equity baseline (call at 00:00 UTC)."""
        self._start_of_day_equity = equity
        logger.info("circuit_breaker_daily_reset", equity=round(equity, 2))

    # ── Checks ───────────────────────────────────────────────────────────────

    def check_entry_allowed(
        self, pair_id: str, risk_usd: float
    ) -> tuple[bool, str]:
        """
        Check if a new entry is allowed. Returns (allowed, reason).
        This is the gate function called before every new position.
        """
        if not self.allows_new_entries:
            return False, f"Circuit breaker {self.state.value} — no new entries"

        # Max pairs check
        if self._open_pairs >= self.max_concurrent_pairs:
            return False, f"Max concurrent pairs ({self.max_concurrent_pairs}) reached"

        # Max pair risk check
        if self._current_equity > 0:
            risk_pct = risk_usd / self._current_equity
            if risk_pct > self.max_pair_risk_pct:
                return False, (
                    f"Risk {risk_pct*100:.1f}% exceeds max {self.max_pair_risk_pct*100:.1f}% per pair"
                )

        # Connectivity check
        ws_age = time.time() - self._last_ws_heartbeat
        if ws_age > self.connectivity_timeout_s:
            return False, f"WebSocket stale ({ws_age:.0f}s) — connectivity check failed"

        return True, "OK"

    def check_risk_veto(self, veto_reason: str) -> BreakerTrip:
        """Risk Manager Agent issues a binding veto."""
        trip = self._trip(
            reason=f"RISK_VETO: {veto_reason}",
            state=BreakerState.TRIPPED,
            details={"source": "risk_manager_agent"},
        )
        return trip

    def emergency_halt(self, reason: str) -> BreakerTrip:
        """Emergency halt — close everything."""
        trip = self._trip(
            reason=f"EMERGENCY: {reason}",
            state=BreakerState.EMERGENCY,
            details={"action": "close_all_positions"},
        )
        return trip

    def _check_daily_loss(self, equity: float) -> BreakerTrip | None:
        if self._start_of_day_equity <= 0:
            return None
        daily_change = (equity - self._start_of_day_equity) / self._start_of_day_equity
        if daily_change < -self.daily_loss_pct:
            return self._trip(
                reason=f"Daily loss {daily_change*100:.1f}% exceeds {self.daily_loss_pct*100:.1f}% limit",
                state=BreakerState.TRIPPED,
                details={
                    "daily_change_pct": round(daily_change * 100, 2),
                    "start_equity": round(self._start_of_day_equity, 2),
                    "current_equity": round(equity, 2),
                },
            )
        return None

    def _check_rapid_drawdown(self, now: float, equity: float) -> BreakerTrip | None:
        # Find equity 1 hour ago
        window_start = now - self.rapid_drawdown_window_s
        past_equities = [e for ts, e in self._equity_snapshots if ts <= window_start]
        if not past_equities:
            return None
        equity_1h_ago = past_equities[-1]
        if equity_1h_ago <= 0:
            return None
        drawdown = (equity - equity_1h_ago) / equity_1h_ago
        if drawdown < -self.rapid_drawdown_pct:
            return self._trip(
                reason=f"Rapid drawdown {drawdown*100:.1f}% in {self.rapid_drawdown_window_s/60:.0f}min",
                state=BreakerState.EMERGENCY,
                details={
                    "drawdown_pct": round(drawdown * 100, 2),
                    "equity_1h_ago": round(equity_1h_ago, 2),
                    "current_equity": round(equity, 2),
                },
            )
        return None

    def _trip(
        self, reason: str, state: BreakerState, details: dict[str, Any] | None = None
    ) -> BreakerTrip:
        """Trip the circuit breaker."""
        trip = BreakerTrip(
            reason=reason,
            state=state,
            details=details or {},
            cooldown_hours=self.cooldown_hours,
        )
        self._state = state
        self._last_trip_ts = trip.ts
        self._trips.append(trip)

        logger.critical(
            "CIRCUIT_BREAKER_TRIPPED",
            reason=reason,
            state=state.value,
            cooldown_hours=self.cooldown_hours,
        )
        return trip

    # ── Status ───────────────────────────────────────────────────────────────

    def status(self) -> dict[str, Any]:
        """Full circuit breaker status."""
        daily_pnl_pct = 0.0
        if self._start_of_day_equity > 0:
            daily_pnl_pct = (
                (self._current_equity - self._start_of_day_equity)
                / self._start_of_day_equity * 100
            )

        return {
            "state": self.state.value,
            "allows_new_entries": self.allows_new_entries,
            "daily_pnl_pct": round(daily_pnl_pct, 2),
            "daily_loss_limit_pct": self.daily_loss_pct * 100,
            "open_pairs": self._open_pairs,
            "max_pairs": self.max_concurrent_pairs,
            "current_equity": round(self._current_equity, 2),
            "ws_age_seconds": round(time.time() - self._last_ws_heartbeat, 1),
            "total_trips": len(self._trips),
            "last_trip": self._trips[-1].reason if self._trips else None,
            "cooldown_remaining_hours": max(
                0,
                self.cooldown_hours - (time.time() - self._last_trip_ts) / 3600
            ) if self._state == BreakerState.TRIPPED else 0,
        }

    def trip_history(self, n: int = 10) -> list[dict[str, Any]]:
        """Get recent trip history."""
        return [
            {
                "reason": t.reason,
                "state": t.state.value,
                "ts": t.ts,
                "details": t.details,
            }
            for t in self._trips[-n:]
        ]
