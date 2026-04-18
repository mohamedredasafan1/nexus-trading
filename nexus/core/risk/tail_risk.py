"""Tail risk analyzer — extreme event detection and hedging recommendations.

Analyzes the tail distribution of returns to detect fat tails,
regime shifts, and provide hedging recommendations for extreme events.

Features:
- EVT (Extreme Value Theory) tail estimation
- Drawdown analysis and statistics
- Return distribution analysis (kurtosis, skewness)
- Black swan probability estimation
- Tail hedging recommendations
- Historical drawdown comparison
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
class TailRiskReport:
    """Comprehensive tail risk analysis."""
    kurtosis: float              # Excess kurtosis (>0 = fat tails)
    skewness: float              # Negative = left-skewed (bad for longs)
    max_drawdown_pct: float
    current_drawdown_pct: float
    var_99_pct: float            # 99% VaR
    cvar_99_pct: float           # 99% CVaR
    tail_index: float            # Power law exponent (lower = fatter tails)
    black_swan_probability: float  # Estimated prob of >5% daily loss
    stress_loss_5pct: float      # Expected loss in 5th percentile
    num_observations: int
    tail_regime: str             # "normal", "fat", "extreme"
    ts: float = 0.0

    def __post_init__(self) -> None:
        if self.ts == 0.0:
            self.ts = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kurtosis": round(self.kurtosis, 4),
            "skewness": round(self.skewness, 4),
            "max_drawdown_pct": round(self.max_drawdown_pct, 4),
            "current_drawdown_pct": round(self.current_drawdown_pct, 4),
            "var_99_pct": round(self.var_99_pct, 4),
            "cvar_99_pct": round(self.cvar_99_pct, 4),
            "tail_index": round(self.tail_index, 4),
            "black_swan_probability": round(self.black_swan_probability, 6),
            "stress_loss_5pct": round(self.stress_loss_5pct, 4),
            "num_observations": self.num_observations,
            "tail_regime": self.tail_regime,
        }


@dataclass(slots=True)
class DrawdownEvent:
    """A recorded drawdown event."""
    start_ts: float
    end_ts: float
    peak_value: float
    trough_value: float
    drawdown_pct: float
    duration_hours: float
    recovery_hours: float
    recovered: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "drawdown_pct": round(self.drawdown_pct, 4),
            "duration_hours": round(self.duration_hours, 2),
            "recovery_hours": round(self.recovery_hours, 2),
            "recovered": self.recovered,
            "peak_value": round(self.peak_value, 2),
            "trough_value": round(self.trough_value, 2),
        }


class TailRiskAnalyzer:
    """
    Analyzes and monitors tail risk for the trading portfolio.

    Uses statistical methods to detect fat tails, estimate
    extreme event probabilities, and provide hedging recommendations.

    Parameters:
        lookback: Number of return observations to analyze
        drawdown_threshold: Minimum drawdown to record as event
        extreme_return_threshold: Return magnitude for extreme event
        update_interval_s: Minimum seconds between full analyses
    """

    def __init__(
        self,
        lookback: int = 1000,
        drawdown_threshold: float = 0.02,
        extreme_return_threshold: float = 0.03,
        update_interval_s: float = 300.0,
    ) -> None:
        self.lookback = lookback
        self.drawdown_threshold = drawdown_threshold
        self.extreme_return_threshold = extreme_return_threshold
        self.update_interval_s = update_interval_s

        self._returns: deque[float] = deque(maxlen=lookback)
        self._equity_curve: deque[tuple[float, float]] = deque(maxlen=lookback)
        self._drawdown_events: list[DrawdownEvent] = []
        self._last_analysis_ts: float = 0.0
        self._cached_report: TailRiskReport | None = None

        # Drawdown tracking state
        self._peak_equity: float = 0.0
        self._peak_ts: float = 0.0
        self._trough_equity: float = float("inf")
        self._in_drawdown: bool = False
        self._dd_start_ts: float = 0.0

    def add_return(self, log_return: float) -> None:
        """Add a return observation."""
        self._returns.append(log_return)

    def add_equity_point(self, equity: float) -> None:
        """Add an equity curve point for drawdown tracking."""
        now = time.time()
        self._equity_curve.append((now, equity))

        # Update drawdown state
        if equity > self._peak_equity:
            if self._in_drawdown:
                # Recovery from drawdown
                self._record_drawdown(recovered=True, recovery_ts=now)
            self._peak_equity = equity
            self._peak_ts = now
            self._trough_equity = equity
            self._in_drawdown = False

        elif equity < self._trough_equity:
            self._trough_equity = equity
            dd_pct = (self._peak_equity - equity) / self._peak_equity if self._peak_equity > 0 else 0.0

            if dd_pct > self.drawdown_threshold and not self._in_drawdown:
                self._in_drawdown = True
                self._dd_start_ts = now

    def analyze(self, force: bool = False) -> TailRiskReport:
        """
        Run full tail risk analysis.

        Caches results and only recomputes at update_interval_s.
        """
        now = time.time()
        if (
            not force
            and self._cached_report
            and now - self._last_analysis_ts < self.update_interval_s
        ):
            return self._cached_report

        returns = np.array(list(self._returns))
        n = len(returns)

        if n < 20:
            return self._empty_report()

        # Distribution statistics
        kurtosis = float(self._excess_kurtosis(returns))
        skewness = float(self._skewness(returns))

        # Drawdown stats
        max_dd = self._max_drawdown(returns)
        current_dd = 0.0
        if self._peak_equity > 0:
            current_dd = (self._peak_equity - self._trough_equity) / self._peak_equity

        # VaR and CVaR
        var_99 = -float(np.percentile(returns, 1))
        tail_returns = returns[returns <= np.percentile(returns, 1)]
        cvar_99 = -float(np.mean(tail_returns)) if len(tail_returns) > 0 else var_99

        # Tail index (Hill estimator)
        tail_index = self._hill_estimator(returns)

        # Black swan probability
        bs_prob = self._black_swan_probability(returns, threshold=0.05)

        # Stress loss (5th percentile)
        stress_loss = -float(np.percentile(returns, 5))

        # Tail regime
        if kurtosis > 6:
            tail_regime = "extreme"
        elif kurtosis > 3:
            tail_regime = "fat"
        else:
            tail_regime = "normal"

        report = TailRiskReport(
            kurtosis=kurtosis,
            skewness=skewness,
            max_drawdown_pct=max_dd,
            current_drawdown_pct=current_dd,
            var_99_pct=var_99,
            cvar_99_pct=cvar_99,
            tail_index=tail_index,
            black_swan_probability=bs_prob,
            stress_loss_5pct=stress_loss,
            num_observations=n,
            tail_regime=tail_regime,
        )

        self._cached_report = report
        self._last_analysis_ts = now
        return report

    def hedging_recommendations(self) -> list[dict[str, Any]]:
        """Generate tail risk hedging recommendations."""
        report = self.analyze()
        recommendations = []

        if report.tail_regime == "extreme":
            recommendations.append({
                "priority": "high",
                "action": "reduce_leverage",
                "reason": f"Extreme fat tails detected (kurtosis={report.kurtosis:.1f})",
                "suggested_reduction": 0.50,
            })

        if report.current_drawdown_pct > 0.05:
            recommendations.append({
                "priority": "high",
                "action": "reduce_exposure",
                "reason": f"In significant drawdown ({report.current_drawdown_pct*100:.1f}%)",
                "suggested_reduction": 0.30,
            })

        if report.skewness < -1.0:
            recommendations.append({
                "priority": "medium",
                "action": "add_tail_hedge",
                "reason": f"Strong negative skew ({report.skewness:.2f}) — left tail risk elevated",
                "suggested_hedge": "OTM puts or vol-long position",
            })

        if report.black_swan_probability > 0.01:
            recommendations.append({
                "priority": "medium",
                "action": "review_stop_losses",
                "reason": f"Black swan probability elevated ({report.black_swan_probability*100:.2f}%)",
                "suggested_action": "Tighten stops and reduce max position size",
            })

        if report.cvar_99_pct > 0.10:
            recommendations.append({
                "priority": "high",
                "action": "reduce_position_sizes",
                "reason": f"99% CVaR is {report.cvar_99_pct*100:.1f}% — extreme tail losses likely",
                "suggested_reduction": 0.40,
            })

        if not recommendations:
            recommendations.append({
                "priority": "low",
                "action": "none",
                "reason": "Tail risk within acceptable bounds",
            })

        return recommendations

    def drawdown_stats(self) -> dict[str, Any]:
        """Get drawdown statistics."""
        if not self._drawdown_events:
            return {
                "total_drawdowns": 0,
                "current_drawdown_pct": round(
                    (self._peak_equity - self._trough_equity) / self._peak_equity * 100
                    if self._peak_equity > 0 else 0.0, 2
                ),
            }

        durations = [d.duration_hours for d in self._drawdown_events]
        magnitudes = [d.drawdown_pct for d in self._drawdown_events]
        recoveries = [d.recovery_hours for d in self._drawdown_events if d.recovered]

        return {
            "total_drawdowns": len(self._drawdown_events),
            "max_drawdown_pct": round(max(magnitudes), 4),
            "avg_drawdown_pct": round(float(np.mean(magnitudes)), 4),
            "avg_duration_hours": round(float(np.mean(durations)), 2),
            "avg_recovery_hours": round(float(np.mean(recoveries)), 2) if recoveries else 0.0,
            "recovery_rate": round(
                sum(1 for d in self._drawdown_events if d.recovered) / len(self._drawdown_events), 4
            ),
            "in_drawdown": self._in_drawdown,
            "current_drawdown_pct": round(
                (self._peak_equity - self._trough_equity) / self._peak_equity * 100
                if self._peak_equity > 0 else 0.0, 2
            ),
        }

    # ── Private methods ───────────────────────────────────────────

    def _excess_kurtosis(self, returns: np.ndarray) -> float:
        """Compute excess kurtosis (normal distribution = 0)."""
        n = len(returns)
        if n < 4:
            return 0.0
        mean = np.mean(returns)
        std = np.std(returns, ddof=1)
        if std == 0:
            return 0.0
        m4 = np.mean((returns - mean) ** 4)
        return m4 / (std ** 4) - 3.0

    def _skewness(self, returns: np.ndarray) -> float:
        """Compute skewness."""
        n = len(returns)
        if n < 3:
            return 0.0
        mean = np.mean(returns)
        std = np.std(returns, ddof=1)
        if std == 0:
            return 0.0
        m3 = np.mean((returns - mean) ** 3)
        return m3 / (std ** 3)

    def _max_drawdown(self, returns: np.ndarray) -> float:
        """Compute maximum drawdown from return series."""
        cumulative = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdowns = (cumulative - running_max) / running_max
        return float(-np.min(drawdowns)) if len(drawdowns) > 0 else 0.0

    def _hill_estimator(self, returns: np.ndarray, k: int | None = None) -> float:
        """
        Hill estimator for tail index.

        Lower tail index = fatter tails.
        Normal distribution ~ 3.0, heavy tails < 2.0.
        """
        abs_returns = np.abs(returns)
        abs_returns = abs_returns[abs_returns > 0]
        n = len(abs_returns)

        if n < 20:
            return 3.0  # Default to normal

        if k is None:
            k = max(10, int(np.sqrt(n)))

        sorted_returns = np.sort(abs_returns)[::-1]
        if k >= n:
            k = n - 1

        threshold = sorted_returns[k]
        if threshold <= 0:
            return 3.0

        log_ratios = np.log(sorted_returns[:k] / threshold)
        hill = 1.0 / np.mean(log_ratios) if np.mean(log_ratios) > 0 else 3.0

        return float(hill)

    def _black_swan_probability(
        self, returns: np.ndarray, threshold: float = 0.05,
    ) -> float:
        """Estimate probability of a return exceeding threshold."""
        extreme_count = np.sum(np.abs(returns) > threshold)
        n = len(returns)
        if n == 0:
            return 0.0

        # Empirical probability with Bayesian correction
        return float((extreme_count + 0.5) / (n + 1))

    def _record_drawdown(
        self, recovered: bool = True, recovery_ts: float = 0.0,
    ) -> None:
        """Record a completed drawdown event."""
        if self._peak_equity <= 0:
            return

        dd_pct = (self._peak_equity - self._trough_equity) / self._peak_equity
        if dd_pct < self.drawdown_threshold:
            return

        now = recovery_ts or time.time()
        event = DrawdownEvent(
            start_ts=self._dd_start_ts,
            end_ts=now,
            peak_value=self._peak_equity,
            trough_value=self._trough_equity,
            drawdown_pct=dd_pct,
            duration_hours=(now - self._dd_start_ts) / 3600,
            recovery_hours=(now - self._dd_start_ts) / 3600 if recovered else 0.0,
            recovered=recovered,
        )
        self._drawdown_events.append(event)
        if len(self._drawdown_events) > 100:
            self._drawdown_events = self._drawdown_events[-50:]

        self._in_drawdown = False

    def _empty_report(self) -> TailRiskReport:
        return TailRiskReport(
            kurtosis=0.0,
            skewness=0.0,
            max_drawdown_pct=0.0,
            current_drawdown_pct=0.0,
            var_99_pct=0.0,
            cvar_99_pct=0.0,
            tail_index=3.0,
            black_swan_probability=0.0,
            stress_loss_5pct=0.0,
            num_observations=0,
            tail_regime="normal",
        )
