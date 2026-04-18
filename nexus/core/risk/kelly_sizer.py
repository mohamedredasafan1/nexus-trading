"""Kelly Criterion position sizing — mathematically optimal risk allocation.

Implements fractional Kelly sizing with adjustable fraction:
- Full Kelly: maximizes long-term growth rate (too aggressive for real trading)
- Half Kelly: industry standard balance of growth vs drawdown
- Quarter Kelly: conservative for early-stage deployment

Inputs come from backtest statistics and real-time agent confidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass
class KellySizing:
    """Result of Kelly position sizing calculation."""
    pair_id: str
    kelly_fraction: float        # Raw Kelly fraction (can be >1 with leverage)
    adjusted_fraction: float     # After fractional Kelly + confidence scaling
    position_size_usd: float     # Dollar amount to risk
    position_size_pct: float     # As percentage of equity
    max_loss_usd: float          # Maximum loss at stop-loss
    leverage_used: float
    confidence_multiplier: float
    method: str = "kelly"

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "kelly_fraction": round(self.kelly_fraction, 6),
            "adjusted_fraction": round(self.adjusted_fraction, 6),
            "position_size_usd": round(self.position_size_usd, 2),
            "position_size_pct": round(self.position_size_pct, 4),
            "max_loss_usd": round(self.max_loss_usd, 2),
            "leverage_used": round(self.leverage_used, 2),
            "confidence_multiplier": round(self.confidence_multiplier, 4),
            "method": self.method,
        }


class KellySizer:
    """
    Kelly Criterion-based position sizing for stat-arb pairs.

    Parameters:
        kelly_multiplier: Fraction of Kelly to use (0.25 = quarter, 0.5 = half)
        max_risk_per_pair: Hard cap on per-pair risk as % of equity
        max_leverage: Maximum leverage allowed
        min_position_usd: Minimum position size (below this, skip the trade)

    Usage:
        sizer = KellySizer(kelly_multiplier=0.5, max_risk_per_pair=0.02)
        sizing = sizer.compute(
            pair_id="ETH-BTC",
            win_rate=0.62,
            avg_win=0.015,
            avg_loss=0.008,
            equity_usd=1000,
            agent_confidence=0.75,
        )
    """

    def __init__(
        self,
        kelly_multiplier: float = 0.50,
        max_risk_per_pair: float = 0.02,
        max_leverage: float = 10.0,
        min_position_usd: float = 10.0,
        max_position_pct: float = 0.40,
    ) -> None:
        self.kelly_multiplier = kelly_multiplier
        self.max_risk_per_pair = max_risk_per_pair
        self.max_leverage = max_leverage
        self.min_position_usd = min_position_usd
        self.max_position_pct = max_position_pct

    def compute(
        self,
        pair_id: str,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        equity_usd: float,
        agent_confidence: float = 1.0,
        current_drawdown_pct: float = 0.0,
        regime: str = "mean_reverting",
    ) -> KellySizing:
        """
        Compute Kelly-optimal position size.

        Args:
            pair_id: Pair identifier
            win_rate: Historical win rate (0-1)
            avg_win: Average winning trade return (e.g., 0.015 = 1.5%)
            avg_loss: Average losing trade return (positive, e.g., 0.008 = 0.8%)
            equity_usd: Current account equity
            agent_confidence: Swarm confidence multiplier (0-1)
            current_drawdown_pct: Current portfolio drawdown
            regime: Market regime
        """
        # 1. Raw Kelly fraction
        # Kelly% = W - (1-W)/R where W = win_rate, R = win/loss ratio
        if avg_loss <= 0 or avg_win <= 0:
            return self._zero_sizing(pair_id, equity_usd, "Invalid win/loss stats")

        win_loss_ratio = avg_win / avg_loss
        kelly_raw = win_rate - (1 - win_rate) / win_loss_ratio

        if kelly_raw <= 0:
            return self._zero_sizing(pair_id, equity_usd, f"Negative Kelly ({kelly_raw:.4f}) — no edge")

        # 2. Apply fractional Kelly
        kelly_adjusted = kelly_raw * self.kelly_multiplier

        # 3. Confidence scaling (agent swarm output)
        confidence_mult = self._confidence_multiplier(agent_confidence)
        kelly_adjusted *= confidence_mult

        # 4. Regime adjustment
        regime_mult = self._regime_multiplier(regime)
        kelly_adjusted *= regime_mult

        # 5. Drawdown scaling (reduce size during drawdowns)
        dd_mult = self._drawdown_multiplier(current_drawdown_pct)
        kelly_adjusted *= dd_mult

        # 6. Apply hard caps
        kelly_adjusted = min(kelly_adjusted, self.max_risk_per_pair)
        kelly_adjusted = min(kelly_adjusted, self.max_position_pct)
        kelly_adjusted = max(kelly_adjusted, 0.0)

        # 7. Compute dollar amounts
        position_usd = equity_usd * kelly_adjusted
        leverage = min(kelly_adjusted / self.max_risk_per_pair, self.max_leverage)
        max_loss = position_usd * avg_loss

        # 8. Minimum size check
        if position_usd < self.min_position_usd:
            return self._zero_sizing(pair_id, equity_usd, f"Position too small (${position_usd:.2f})")

        sizing = KellySizing(
            pair_id=pair_id,
            kelly_fraction=kelly_raw,
            adjusted_fraction=kelly_adjusted,
            position_size_usd=position_usd,
            position_size_pct=kelly_adjusted,
            max_loss_usd=max_loss,
            leverage_used=leverage,
            confidence_multiplier=confidence_mult,
        )

        logger.info(
            "kelly_sizing",
            pair=pair_id,
            raw=round(kelly_raw, 4),
            adjusted=round(kelly_adjusted, 4),
            position_usd=round(position_usd, 2),
            confidence=round(confidence_mult, 3),
        )

        return sizing

    def compute_from_backtest(
        self,
        pair_id: str,
        returns: np.ndarray,
        equity_usd: float,
        agent_confidence: float = 1.0,
        regime: str = "mean_reverting",
    ) -> KellySizing:
        """Compute Kelly sizing from a backtest returns array."""
        if len(returns) < 10:
            return self._zero_sizing(pair_id, equity_usd, "Insufficient backtest data")

        wins = returns[returns > 0]
        losses = returns[returns < 0]

        if len(wins) == 0 or len(losses) == 0:
            return self._zero_sizing(pair_id, equity_usd, "No wins or no losses in backtest")

        win_rate = len(wins) / len(returns)
        avg_win = float(np.mean(wins))
        avg_loss = float(np.mean(np.abs(losses)))

        return self.compute(
            pair_id=pair_id,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            equity_usd=equity_usd,
            agent_confidence=agent_confidence,
            regime=regime,
        )

    def _confidence_multiplier(self, confidence: float) -> float:
        """Scale position size by agent swarm confidence."""
        # STRONG_BUY (>0.8) → 1.0x, BUY (0.6-0.8) → 0.75x, HOLD → 0.5x
        if confidence >= 0.8:
            return 1.0
        elif confidence >= 0.6:
            return 0.75
        elif confidence >= 0.4:
            return 0.50
        else:
            return 0.25

    def _regime_multiplier(self, regime: str) -> float:
        """Adjust size based on market regime."""
        multipliers = {
            "mean_reverting": 1.0,
            "trending": 0.5,
            "chaotic": 0.0,
            "unknown": 0.5,
        }
        return multipliers.get(regime, 0.5)

    def _drawdown_multiplier(self, drawdown_pct: float) -> float:
        """Reduce size during drawdowns (anti-martingale)."""
        if drawdown_pct > 0.10:  # >10% DD
            return 0.25
        elif drawdown_pct > 0.05:  # >5% DD
            return 0.50
        elif drawdown_pct > 0.02:  # >2% DD
            return 0.75
        return 1.0

    def _zero_sizing(self, pair_id: str, equity_usd: float, reason: str) -> KellySizing:
        """Return zero sizing when no trade is warranted."""
        logger.debug("kelly_zero_sizing", pair=pair_id, reason=reason)
        return KellySizing(
            pair_id=pair_id,
            kelly_fraction=0.0,
            adjusted_fraction=0.0,
            position_size_usd=0.0,
            position_size_pct=0.0,
            max_loss_usd=0.0,
            leverage_used=0.0,
            confidence_multiplier=0.0,
            method=f"zero: {reason}",
        )

    def optimal_leverage(
        self,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
    ) -> float:
        """Calculate the optimal leverage that maximizes growth rate."""
        if avg_loss <= 0:
            return 1.0
        win_loss_ratio = avg_win / avg_loss
        kelly = win_rate - (1 - win_rate) / win_loss_ratio
        if kelly <= 0:
            return 0.0
        # Optimal leverage = kelly / expected_loss
        opt_lev = kelly / avg_loss
        return min(opt_lev * self.kelly_multiplier, self.max_leverage)
