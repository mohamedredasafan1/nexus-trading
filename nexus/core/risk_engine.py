"""Risk engine — pre-trade checks, circuit breakers, Kelly sizing, correlation limits."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

from nexus.config import get_settings
from nexus.models.events import CircuitBreakerEvent, EventBus, EventType
from nexus.models.portfolio import KellyResult, LeverageProfile, RiskMetrics
from nexus.models.signals import AgentDecision, ConfidenceRating, RegimeState

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class RiskCheckResult:
    """Result of a pre-trade risk check."""
    approved: bool = True
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    max_position_usd: float = 0.0
    recommended_size_pct: float = 0.0
    kelly_fraction: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "reasons": self.reasons,
            "warnings": self.warnings,
            "max_position_usd": round(self.max_position_usd, 2),
            "recommended_size_pct": round(self.recommended_size_pct, 4),
        }


class RiskEngine:
    """
    Pre-trade risk checks and circuit breaker management.
    Cannot be overridden — this is the final gate before execution.
    """

    def __init__(self, event_bus: EventBus | None = None) -> None:
        self._event_bus = event_bus
        self._settings = get_settings()
        self._circuit_breaker_active = False
        self._circuit_breaker_until: float = 0.0
        self._circuit_breaker_reason: str = ""
        self._daily_loss_halt = False
        self._daily_pnl_usd: float = 0.0
        self._daily_reset_ts: float = time.time()
        self._trade_history: list[dict[str, Any]] = []

    @property
    def is_halted(self) -> bool:
        if self._circuit_breaker_active:
            if time.time() >= self._circuit_breaker_until:
                self._circuit_breaker_active = False
                self._circuit_breaker_reason = ""
                logger.info("circuit_breaker_reset")
                return False
            return True
        return self._daily_loss_halt

    def pre_trade_check(
        self,
        decision: AgentDecision,
        risk_metrics: RiskMetrics,
        pair_correlation: float = 0.0,
    ) -> RiskCheckResult:
        """
        Full pre-trade risk check. Returns approval with sizing recommendation.
        This check CANNOT be overridden.
        """
        result = RiskCheckResult()
        settings = self._settings

        # 1. Circuit breaker check
        if self.is_halted:
            result.approved = False
            result.reasons.append(f"circuit_breaker_active: {self._circuit_breaker_reason}")
            return result

        # 2. Risk veto from agent debate
        if decision.risk_vetoed:
            result.approved = False
            result.reasons.append(f"agent_risk_veto: {decision.veto_reason}")
            return result

        # 3. Daily loss circuit breaker (5% default)
        if risk_metrics.daily_pnl_pct <= -settings.daily_loss_halt_pct:
            result.approved = False
            result.reasons.append(
                f"daily_loss_halt: {risk_metrics.daily_pnl_pct:.2%} "
                f"exceeds limit {-settings.daily_loss_halt_pct:.2%}"
            )
            self._trigger_circuit_breaker("daily_loss", cooldown=3600)
            return result

        # 4. Max drawdown circuit breaker
        if risk_metrics.max_drawdown_pct >= settings.max_drawdown_pct:
            result.approved = False
            result.reasons.append(
                f"max_drawdown: {risk_metrics.max_drawdown_pct:.2%} "
                f"exceeds limit {settings.max_drawdown_pct:.2%}"
            )
            self._trigger_circuit_breaker("max_drawdown", cooldown=7200)
            return result

        # 5. Max concurrent pairs
        if risk_metrics.open_pairs >= settings.max_concurrent_pairs:
            regime_override = RegimeState(decision.regime.value if isinstance(decision.regime, RegimeState) else decision.regime)
            max_override = regime_override.max_pairs_override
            effective_max = max_override if max_override is not None else settings.max_concurrent_pairs
            if risk_metrics.open_pairs >= effective_max:
                result.approved = False
                result.reasons.append(
                    f"max_pairs: {risk_metrics.open_pairs} >= {effective_max}"
                )
                return result

        # 6. Regime check — no trading in chaotic regime
        if decision.regime == RegimeState.CHAOTIC:
            result.approved = False
            result.reasons.append("regime_chaotic: no entries permitted")
            return result

        # 7. Pair correlation check
        if pair_correlation > settings.max_pair_correlation:
            result.warnings.append(
                f"high_correlation: {pair_correlation:.3f} > {settings.max_pair_correlation}"
            )
            # Don't block, but warn

        if pair_correlation < settings.min_pair_correlation:
            result.approved = False
            result.reasons.append(
                f"low_correlation: {pair_correlation:.3f} < {settings.min_pair_correlation}"
            )
            return result

        # 8. Confidence check — very low confidence = skip
        if decision.confidence.tier <= 1:
            result.approved = False
            result.reasons.append("confidence_too_low: tier 1")
            return result

        # 9. LLM budget check
        if risk_metrics.llm_cost_daily_usd >= settings.llm_daily_budget_usd:
            result.warnings.append("llm_budget_exceeded")

        # 10. Position sizing via Kelly criterion
        kelly = self._compute_kelly_sizing(
            decision=decision,
            risk_metrics=risk_metrics,
        )
        result.kelly_fraction = kelly.recommended_fraction
        result.recommended_size_pct = kelly.recommended_fraction * decision.confidence.size_multiplier
        result.max_position_usd = risk_metrics.equity_usd * result.recommended_size_pct

        # Apply regime multiplier
        regime_mult = 1.0
        if isinstance(decision.regime, RegimeState):
            regime_mult = decision.regime.position_size_multiplier
        elif isinstance(decision.regime, str):
            try:
                regime_mult = RegimeState(decision.regime).position_size_multiplier
            except ValueError:
                regime_mult = 0.5
        result.max_position_usd *= regime_mult
        result.recommended_size_pct *= regime_mult

        logger.info(
            "risk_check_passed",
            pair=decision.pair,
            confidence=decision.confidence.value,
            kelly=round(kelly.kelly_fraction, 4),
            recommended_size=round(result.recommended_size_pct, 4),
            max_usd=round(result.max_position_usd, 2),
        )

        return result

    def update_daily_pnl(self, pnl_usd: float) -> None:
        """Update daily P&L tracker. Reset at midnight UTC."""
        now = time.time()
        # Check if we need to reset (new day)
        from datetime import datetime, timezone
        current_day = datetime.fromtimestamp(now, tz=timezone.utc).date()
        reset_day = datetime.fromtimestamp(self._daily_reset_ts, tz=timezone.utc).date()
        if current_day != reset_day:
            self._daily_pnl_usd = 0.0
            self._daily_loss_halt = False
            self._daily_reset_ts = now
        self._daily_pnl_usd = pnl_usd

    def record_trade(self, trade: dict[str, Any]) -> None:
        """Record completed trade for Kelly computation."""
        self._trade_history.append(trade)
        if len(self._trade_history) > 500:
            self._trade_history = self._trade_history[-300:]

    def _compute_kelly_sizing(
        self,
        decision: AgentDecision,
        risk_metrics: RiskMetrics,
    ) -> KellyResult:
        """Compute Kelly criterion position sizing based on trade history."""
        pair_id = f"{decision.pair[0]}-{decision.pair[1]}" if decision.pair else "unknown"

        # Get trade history for this pair (or all if insufficient)
        pair_trades = [t for t in self._trade_history if t.get("pair_id") == pair_id]
        if len(pair_trades) < 10:
            pair_trades = self._trade_history

        if len(pair_trades) < 5:
            # Not enough history, use conservative default
            return KellyResult.compute(
                pair_id=pair_id,
                win_rate=0.55,
                avg_win=0.003,
                avg_loss=0.003,
                max_risk_pct=self._settings.max_risk_per_pair_pct,
            )

        wins = [t["pnl"] for t in pair_trades if t.get("pnl", 0) > 0]
        losses = [abs(t["pnl"]) for t in pair_trades if t.get("pnl", 0) < 0]

        win_rate = len(wins) / len(pair_trades) if pair_trades else 0.5
        avg_win = np.mean(wins) if wins else 0.003
        avg_loss = np.mean(losses) if losses else 0.003

        return KellyResult.compute(
            pair_id=pair_id,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            max_risk_pct=self._settings.max_risk_per_pair_pct,
        )

    def _trigger_circuit_breaker(self, reason: str, cooldown: float = 3600.0) -> None:
        """Trigger circuit breaker with cooldown period."""
        self._circuit_breaker_active = True
        self._circuit_breaker_until = time.time() + cooldown
        self._circuit_breaker_reason = reason

        if reason == "daily_loss":
            self._daily_loss_halt = True

        logger.warning(
            "circuit_breaker_triggered",
            reason=reason,
            cooldown_seconds=cooldown,
        )

        if self._event_bus:
            event = CircuitBreakerEvent(
                source="risk_engine",
                reason=reason,
                cooldown_seconds=cooldown,
            )
            self._event_bus.emit_sync(event)

    def force_halt(self, reason: str = "manual", cooldown: float = 3600.0) -> None:
        """Force halt — e.g. from Telegram emergency command."""
        self._trigger_circuit_breaker(reason, cooldown)

    def reset_circuit_breaker(self) -> None:
        """Manual reset of circuit breaker."""
        self._circuit_breaker_active = False
        self._circuit_breaker_reason = ""
        self._daily_loss_halt = False
        logger.info("circuit_breaker_manually_reset")

    def status(self) -> dict[str, Any]:
        return {
            "is_halted": self.is_halted,
            "circuit_breaker_active": self._circuit_breaker_active,
            "circuit_breaker_reason": self._circuit_breaker_reason,
            "daily_loss_halt": self._daily_loss_halt,
            "daily_pnl_usd": round(self._daily_pnl_usd, 2),
            "trade_history_count": len(self._trade_history),
        }
