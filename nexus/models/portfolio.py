"""Portfolio models — allocations, risk metrics, performance tracking."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Strategy Mode
# ---------------------------------------------------------------------------

class StrategyMode(str, Enum):
    """Active strategy mode — determines capital allocation."""
    STAT_ARB = "stat_arb"              # Primary: spread convergence
    MARKET_MAKING = "market_making"     # Fallback when z-score neutral
    CARRY = "carry"                     # Funding rate harvesting
    MIXED = "mixed"                     # All strategies active
    IDLE = "idle"                       # No active trades


class LeverageProfile(str, Enum):
    """Leverage scenarios from the spec."""
    CONSERVATIVE = "conservative"       # 3-5x, DD<10%, Sharpe>1.8
    MODERATE = "moderate"               # 5-8x, DD<15%, Sharpe 1.5-1.8
    AGGRESSIVE = "aggressive"           # 8-12x, DD 15-25%, Sharpe 1.2-1.6

    @property
    def leverage_range(self) -> tuple[float, float]:
        return {
            LeverageProfile.CONSERVATIVE: (3.0, 5.0),
            LeverageProfile.MODERATE: (5.0, 8.0),
            LeverageProfile.AGGRESSIVE: (8.0, 12.0),
        }[self]

    @property
    def max_drawdown_pct(self) -> float:
        return {
            LeverageProfile.CONSERVATIVE: 0.10,
            LeverageProfile.MODERATE: 0.15,
            LeverageProfile.AGGRESSIVE: 0.25,
        }[self]

    @property
    def entry_z_threshold(self) -> float:
        return {
            LeverageProfile.CONSERVATIVE: 2.0,
            LeverageProfile.MODERATE: 1.75,
            LeverageProfile.AGGRESSIVE: 1.5,
        }[self]

    @property
    def max_concurrent_pairs(self) -> int:
        return {
            LeverageProfile.CONSERVATIVE: 3,
            LeverageProfile.MODERATE: 5,
            LeverageProfile.AGGRESSIVE: 8,
        }[self]

    @property
    def daily_loss_halt_pct(self) -> float:
        return {
            LeverageProfile.CONSERVATIVE: 0.03,
            LeverageProfile.MODERATE: 0.05,
            LeverageProfile.AGGRESSIVE: 0.07,
        }[self]


# ---------------------------------------------------------------------------
# Pair Allocation
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class PairAllocation:
    """Capital allocation for a single pair within the portfolio."""
    pair: tuple[str, str]
    weight: float = 0.0                    # 0-1, portfolio weight
    capital_usd: float = 0.0               # allocated capital
    leverage: float = 1.0
    effective_notional: float = 0.0        # capital * leverage
    strategy_mode: StrategyMode = StrategyMode.STAT_ARB
    is_active: bool = True
    sharpe_estimate: float = 0.0
    half_life: float = 0.0
    cointegration_pvalue: float = 1.0
    kelly_fraction: float = 0.0            # Kelly criterion optimal fraction
    ts_last_rebalance: float = 0.0

    @property
    def pair_id(self) -> str:
        return f"{self.pair[0]}-{self.pair[1]}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair": list(self.pair),
            "pair_id": self.pair_id,
            "weight": round(self.weight, 4),
            "capital_usd": round(self.capital_usd, 2),
            "leverage": self.leverage,
            "effective_notional": round(self.effective_notional, 2),
            "strategy_mode": self.strategy_mode.value,
            "sharpe_estimate": round(self.sharpe_estimate, 3),
            "kelly_fraction": round(self.kelly_fraction, 4),
            "is_active": self.is_active,
        }


# ---------------------------------------------------------------------------
# Pair Performance
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class PairPerformance:
    """Performance metrics for a single pair."""
    pair: tuple[str, str]
    total_pnl_usd: float = 0.0
    total_pnl_pct: float = 0.0
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    funding_pnl: float = 0.0
    mm_pnl: float = 0.0                   # market making P&L
    commission_total: float = 0.0
    trade_count: int = 0
    win_count: int = 0
    loss_count: int = 0
    sharpe_realized: float = 0.0
    sortino_realized: float = 0.0
    max_drawdown_pct: float = 0.0
    max_drawdown_usd: float = 0.0
    avg_trade_duration_hours: float = 0.0
    avg_win_pct: float = 0.0
    avg_loss_pct: float = 0.0
    profit_factor: float = 0.0
    ts_first_trade: float = 0.0
    ts_last_trade: float = 0.0

    @property
    def pair_id(self) -> str:
        return f"{self.pair[0]}-{self.pair[1]}"

    @property
    def win_rate(self) -> float:
        total = self.win_count + self.loss_count
        if total == 0:
            return 0.0
        return self.win_count / total

    @property
    def net_pnl(self) -> float:
        return self.total_pnl_usd - self.commission_total

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "total_pnl_usd": round(self.total_pnl_usd, 2),
            "realized_pnl": round(self.realized_pnl, 2),
            "unrealized_pnl": round(self.unrealized_pnl, 2),
            "funding_pnl": round(self.funding_pnl, 2),
            "mm_pnl": round(self.mm_pnl, 2),
            "trade_count": self.trade_count,
            "win_rate": round(self.win_rate, 3),
            "sharpe_realized": round(self.sharpe_realized, 3),
            "max_drawdown_pct": round(self.max_drawdown_pct, 4),
            "profit_factor": round(self.profit_factor, 3),
        }


# ---------------------------------------------------------------------------
# Risk Metrics
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class RiskMetrics:
    """Portfolio-level risk metrics — computed continuously."""
    # Capital
    total_capital_usd: float = 1000.0      # initial capital
    available_capital_usd: float = 1000.0
    deployed_capital_usd: float = 0.0
    total_notional: float = 0.0            # sum of effective notional across pairs
    leverage_used: float = 0.0             # total_notional / total_capital

    # P&L
    daily_pnl_usd: float = 0.0
    daily_pnl_pct: float = 0.0
    weekly_pnl_usd: float = 0.0
    monthly_pnl_usd: float = 0.0
    total_pnl_usd: float = 0.0
    total_pnl_pct: float = 0.0

    # Risk
    max_drawdown_usd: float = 0.0
    max_drawdown_pct: float = 0.0
    current_drawdown_pct: float = 0.0
    equity_peak_usd: float = 0.0

    # Position metrics
    open_pairs: int = 0
    max_pairs: int = 5
    total_positions: int = 0
    cross_pair_correlation: float = 0.0

    # Sharpe & ratios
    sharpe_30d: float = 0.0
    sortino_30d: float = 0.0
    calmar_ratio: float = 0.0

    # Circuit breaker state
    circuit_breaker_active: bool = False
    circuit_breaker_reason: str = ""
    circuit_breaker_until: float = 0.0
    daily_loss_halt: bool = False
    cooldown_remaining_seconds: float = 0.0

    # Cost tracking
    llm_cost_daily_usd: float = 0.0
    total_commission_usd: float = 0.0
    infrastructure_cost_monthly: float = 0.0

    ts: float = 0.0

    def __post_init__(self) -> None:
        if self.ts == 0.0:
            self.ts = time.time()

    @property
    def equity_usd(self) -> float:
        return self.total_capital_usd + self.total_pnl_usd

    @property
    def is_trading_allowed(self) -> bool:
        return not self.circuit_breaker_active and not self.daily_loss_halt

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_capital_usd": round(self.total_capital_usd, 2),
            "equity_usd": round(self.equity_usd, 2),
            "deployed_capital_usd": round(self.deployed_capital_usd, 2),
            "leverage_used": round(self.leverage_used, 2),
            "daily_pnl_usd": round(self.daily_pnl_usd, 2),
            "daily_pnl_pct": round(self.daily_pnl_pct, 4),
            "total_pnl_usd": round(self.total_pnl_usd, 2),
            "max_drawdown_pct": round(self.max_drawdown_pct, 4),
            "current_drawdown_pct": round(self.current_drawdown_pct, 4),
            "open_pairs": self.open_pairs,
            "sharpe_30d": round(self.sharpe_30d, 3),
            "circuit_breaker_active": self.circuit_breaker_active,
            "is_trading_allowed": self.is_trading_allowed,
            "llm_cost_daily_usd": round(self.llm_cost_daily_usd, 2),
        }


# ---------------------------------------------------------------------------
# Portfolio Snapshot
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class PortfolioSnapshot:
    """Full portfolio state at a point in time."""
    allocations: list[PairAllocation] = field(default_factory=list)
    pair_performances: list[PairPerformance] = field(default_factory=list)
    risk_metrics: RiskMetrics = field(default_factory=RiskMetrics)
    strategy_mode: StrategyMode = StrategyMode.MIXED
    leverage_profile: LeverageProfile = LeverageProfile.MODERATE
    ts: float = 0.0

    def __post_init__(self) -> None:
        if self.ts == 0.0:
            self.ts = time.time()

    @property
    def active_pairs(self) -> list[PairAllocation]:
        return [a for a in self.allocations if a.is_active]

    @property
    def total_weight(self) -> float:
        return sum(a.weight for a in self.allocations)

    def get_pair_performance(self, pair_id: str) -> PairPerformance | None:
        for pp in self.pair_performances:
            if pp.pair_id == pair_id:
                return pp
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "allocations": [a.to_dict() for a in self.allocations],
            "pair_performances": [p.to_dict() for p in self.pair_performances],
            "risk_metrics": self.risk_metrics.to_dict(),
            "strategy_mode": self.strategy_mode.value,
            "leverage_profile": self.leverage_profile.value,
            "active_pairs_count": len(self.active_pairs),
            "ts": self.ts,
        }


# ---------------------------------------------------------------------------
# Kelly Criterion
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class KellyResult:
    """Kelly criterion position sizing result."""
    pair_id: str
    win_rate: float
    avg_win: float
    avg_loss: float
    kelly_fraction: float              # raw Kelly %
    half_kelly: float                  # conservative: half Kelly
    quarter_kelly: float               # very conservative
    max_risk_pct: float = 0.02         # hard cap per pair
    recommended_fraction: float = 0.0

    def __post_init__(self) -> None:
        self.recommended_fraction = min(self.half_kelly, self.max_risk_pct)

    @classmethod
    def compute(
        cls,
        pair_id: str,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        max_risk_pct: float = 0.02,
    ) -> KellyResult:
        """Compute Kelly criterion for a pair."""
        if avg_loss == 0 or win_rate <= 0:
            return cls(
                pair_id=pair_id,
                win_rate=win_rate,
                avg_win=avg_win,
                avg_loss=avg_loss,
                kelly_fraction=0.0,
                half_kelly=0.0,
                quarter_kelly=0.0,
                max_risk_pct=max_risk_pct,
            )
        odds = avg_win / abs(avg_loss)
        kelly = win_rate - (1 - win_rate) / odds
        kelly = max(0.0, kelly)
        return cls(
            pair_id=pair_id,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            kelly_fraction=kelly,
            half_kelly=kelly / 2,
            quarter_kelly=kelly / 4,
            max_risk_pct=max_risk_pct,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "win_rate": round(self.win_rate, 3),
            "kelly_fraction": round(self.kelly_fraction, 4),
            "half_kelly": round(self.half_kelly, 4),
            "recommended_fraction": round(self.recommended_fraction, 4),
        }
