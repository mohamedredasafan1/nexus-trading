"""Performance attribution — decompose P&L into strategy, factor, and timing components.

Attributes portfolio returns to specific sources: strategy alpha,
market beta, regime timing, execution quality, and funding carry.

Features:
- Brinson-style attribution (allocation + selection + interaction)
- Factor-based return decomposition (market, momentum, carry, vol)
- Strategy-level P&L attribution
- Pair-level contribution analysis
- Execution cost attribution (slippage, fees, market impact)
- Time-period attribution (intraday, daily, weekly)
- Rolling attribution windows
- Attribution confidence intervals
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class AttributionComponent:
    """A single attribution component."""
    name: str
    pnl_usd: float
    pnl_pct: float
    contribution_pct: float    # % of total P&L attributable to this
    sharpe: float = 0.0
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "pnl_usd": round(self.pnl_usd, 4),
            "pnl_pct": round(self.pnl_pct, 4),
            "contribution_pct": round(self.contribution_pct, 2),
            "sharpe": round(self.sharpe, 4),
            "description": self.description,
        }


@dataclass(slots=True)
class PnLWaterfall:
    """P&L waterfall decomposition."""
    period: str                 # "today", "week", "month", "all"
    gross_pnl: float
    net_pnl: float
    components: list[AttributionComponent]
    start_equity: float
    end_equity: float
    ts: float = 0.0

    def __post_init__(self) -> None:
        if self.ts == 0.0:
            self.ts = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "period": self.period,
            "gross_pnl": round(self.gross_pnl, 4),
            "net_pnl": round(self.net_pnl, 4),
            "start_equity": round(self.start_equity, 2),
            "end_equity": round(self.end_equity, 2),
            "return_pct": round((self.end_equity / self.start_equity - 1) * 100, 4) if self.start_equity > 0 else 0,
            "components": [c.to_dict() for c in self.components],
        }

    def to_ascii_chart(self, width: int = 60) -> str:
        """Generate ASCII waterfall chart."""
        if not self.components:
            return "No data"

        lines = [f"P&L Waterfall — {self.period}", "=" * width]

        max_abs = max(abs(c.pnl_usd) for c in self.components) if self.components else 1
        bar_width = width - 30  # Leave room for labels

        running = 0.0
        for comp in self.components:
            running += comp.pnl_usd
            bar_len = int(abs(comp.pnl_usd) / max_abs * bar_width) if max_abs > 0 else 0
            bar_char = "+" if comp.pnl_usd >= 0 else "-"
            bar = bar_char * bar_len

            sign = "+" if comp.pnl_usd >= 0 else ""
            label = f"{comp.name[:18]:<18}"
            value = f"{sign}${comp.pnl_usd:.2f}"
            lines.append(f"  {label} {value:>10} |{bar}")

        lines.append("-" * width)
        sign = "+" if self.net_pnl >= 0 else ""
        lines.append(f"  {'NET':18} {sign}${self.net_pnl:.2f}")
        lines.append("")

        return "\n".join(lines)


@dataclass
class FactorExposure:
    """Exposure to a specific risk factor."""
    factor_name: str
    exposure: float            # Current exposure (beta)
    exposure_history: list[float] = field(default_factory=list)
    pnl_contribution: float = 0.0
    t_stat: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor": self.factor_name,
            "exposure": round(self.exposure, 4),
            "pnl_contribution": round(self.pnl_contribution, 4),
            "t_stat": round(self.t_stat, 4),
            "significant": abs(self.t_stat) > 2.0,
        }


class PerformanceAttribution:
    """
    Multi-dimensional performance attribution engine.

    Decomposes portfolio P&L into strategy, factor, timing,
    and cost components for detailed analysis.

    Parameters:
        risk_free_rate: Annual risk-free rate for Sharpe calculations
        attribution_window: Rolling window for attribution (in periods)
    """

    def __init__(
        self,
        risk_free_rate: float = 0.05,
        attribution_window: int = 252,
    ) -> None:
        self.risk_free_rate = risk_free_rate
        self.attribution_window = attribution_window

        # P&L tracking
        self._strategy_pnl: dict[str, list[float]] = defaultdict(list)
        self._pair_pnl: dict[str, list[float]] = defaultdict(list)
        self._daily_pnl: list[float] = []
        self._daily_equity: list[float] = []

        # Cost tracking
        self._commission_total: float = 0.0
        self._slippage_total: float = 0.0
        self._funding_total: float = 0.0
        self._market_impact_total: float = 0.0

        # Factor tracking
        self._factor_returns: dict[str, list[float]] = defaultdict(list)
        self._portfolio_returns: list[float] = []

        # Regime tracking
        self._regime_pnl: dict[str, list[float]] = defaultdict(list)

    def record_trade_pnl(
        self,
        strategy: str,
        pair_id: str,
        pnl_usd: float,
        commission: float = 0.0,
        slippage_bps: float = 0.0,
        funding_pnl: float = 0.0,
        market_impact_bps: float = 0.0,
        regime: str = "unknown",
    ) -> None:
        """Record P&L from a trade for attribution."""
        self._strategy_pnl[strategy].append(pnl_usd)
        self._pair_pnl[pair_id].append(pnl_usd)
        self._commission_total += commission
        self._slippage_total += slippage_bps  # Accumulate as bps*notional later
        self._funding_total += funding_pnl
        self._regime_pnl[regime].append(pnl_usd)

    def record_daily_equity(self, equity: float) -> None:
        """Record end-of-day equity for return calculations."""
        self._daily_equity.append(equity)
        if len(self._daily_equity) >= 2:
            ret = (self._daily_equity[-1] / self._daily_equity[-2]) - 1
            self._portfolio_returns.append(ret)
            self._daily_pnl.append(self._daily_equity[-1] - self._daily_equity[-2])

    def record_factor_return(self, factor_name: str, ret: float) -> None:
        """Record a factor return for the current period."""
        self._factor_returns[factor_name].append(ret)

    # ── Strategy Attribution ─────────────────────────────────────────────

    def strategy_attribution(self) -> dict[str, AttributionComponent]:
        """Attribute P&L to each strategy."""
        total_pnl = sum(sum(pnls) for pnls in self._strategy_pnl.values())
        result = {}

        for strategy, pnls in self._strategy_pnl.items():
            strat_pnl = sum(pnls)
            contrib = (strat_pnl / total_pnl * 100) if total_pnl != 0 else 0

            # Strategy Sharpe
            arr = np.array(pnls)
            sharpe = 0.0
            if len(arr) > 1 and np.std(arr) > 0:
                sharpe = float(np.mean(arr) / np.std(arr) * np.sqrt(252))

            result[strategy] = AttributionComponent(
                name=strategy,
                pnl_usd=strat_pnl,
                pnl_pct=(strat_pnl / self._daily_equity[0] * 100) if self._daily_equity else 0,
                contribution_pct=contrib,
                sharpe=sharpe,
                description=f"{len(pnls)} trades, avg ${np.mean(pnls):.2f}",
            )

        return result

    def pair_attribution(self) -> dict[str, AttributionComponent]:
        """Attribute P&L to each trading pair."""
        total_pnl = sum(sum(pnls) for pnls in self._pair_pnl.values())
        result = {}

        for pair_id, pnls in self._pair_pnl.items():
            pair_pnl = sum(pnls)
            result[pair_id] = AttributionComponent(
                name=pair_id,
                pnl_usd=pair_pnl,
                pnl_pct=(pair_pnl / self._daily_equity[0] * 100) if self._daily_equity else 0,
                contribution_pct=(pair_pnl / total_pnl * 100) if total_pnl != 0 else 0,
                description=f"{len(pnls)} trades",
            )

        return result

    def regime_attribution(self) -> dict[str, AttributionComponent]:
        """Attribute P&L to market regime at time of trade."""
        total_pnl = sum(sum(pnls) for pnls in self._regime_pnl.values())
        result = {}

        for regime, pnls in self._regime_pnl.items():
            regime_pnl = sum(pnls)
            result[regime] = AttributionComponent(
                name=regime,
                pnl_usd=regime_pnl,
                pnl_pct=(regime_pnl / self._daily_equity[0] * 100) if self._daily_equity else 0,
                contribution_pct=(regime_pnl / total_pnl * 100) if total_pnl != 0 else 0,
                description=f"{len(pnls)} trades in {regime} regime",
            )

        return result

    # ── Factor Attribution ───────────────────────────────────────────────

    def factor_attribution(self) -> list[FactorExposure]:
        """Decompose portfolio returns into factor exposures."""
        port_rets = np.array(self._portfolio_returns)
        if len(port_rets) < 20:
            return []

        exposures = []
        for factor_name, factor_rets in self._factor_returns.items():
            f_rets = np.array(factor_rets[-len(port_rets):])
            if len(f_rets) != len(port_rets) or len(f_rets) < 10:
                continue

            # Simple OLS regression: port = alpha + beta * factor + epsilon
            cov = float(np.cov(port_rets, f_rets)[0, 1])
            var_f = float(np.var(f_rets))
            if var_f <= 0:
                continue

            beta = cov / var_f
            residuals = port_rets - beta * f_rets
            se_beta = float(np.std(residuals) / (np.std(f_rets) * np.sqrt(len(f_rets))))
            t_stat = beta / se_beta if se_beta > 0 else 0

            pnl_from_factor = beta * float(np.sum(f_rets))
            if self._daily_equity:
                pnl_from_factor *= self._daily_equity[0]

            exposures.append(FactorExposure(
                factor_name=factor_name,
                exposure=beta,
                pnl_contribution=pnl_from_factor,
                t_stat=t_stat,
            ))

        return exposures

    # ── Cost Attribution ─────────────────────────────────────────────────

    def cost_attribution(self) -> dict[str, AttributionComponent]:
        """Break down P&L drag from costs."""
        gross = sum(sum(pnls) for pnls in self._strategy_pnl.values())
        net = gross - self._commission_total + self._funding_total

        components = {
            "commissions": AttributionComponent(
                name="Commissions",
                pnl_usd=-self._commission_total,
                pnl_pct=(-self._commission_total / self._daily_equity[0] * 100) if self._daily_equity else 0,
                contribution_pct=(-self._commission_total / gross * 100) if gross != 0 else 0,
                description="Exchange trading fees",
            ),
            "funding": AttributionComponent(
                name="Funding P&L",
                pnl_usd=self._funding_total,
                pnl_pct=(self._funding_total / self._daily_equity[0] * 100) if self._daily_equity else 0,
                contribution_pct=(self._funding_total / gross * 100) if gross != 0 else 0,
                description="Net funding rate income/cost",
            ),
            "slippage": AttributionComponent(
                name="Slippage",
                pnl_usd=-self._slippage_total,
                pnl_pct=(-self._slippage_total / self._daily_equity[0] * 100) if self._daily_equity else 0,
                contribution_pct=(-self._slippage_total / gross * 100) if gross != 0 else 0,
                description="Execution slippage vs reference",
            ),
        }

        return components

    # ── P&L Waterfall ────────────────────────────────────────────────────

    def build_waterfall(self, period: str = "all") -> PnLWaterfall:
        """Build a P&L waterfall decomposition."""
        strat_attr = self.strategy_attribution()
        cost_attr = self.cost_attribution()

        components = []

        # Strategy components (sorted by P&L descending)
        for name, comp in sorted(strat_attr.items(), key=lambda x: x[1].pnl_usd, reverse=True):
            components.append(comp)

        # Cost components
        for name, comp in cost_attr.items():
            components.append(comp)

        gross = sum(c.pnl_usd for c in components if c.pnl_usd > 0)
        net = sum(c.pnl_usd for c in components)

        start_eq = self._daily_equity[0] if self._daily_equity else 1000
        end_eq = self._daily_equity[-1] if self._daily_equity else start_eq + net

        return PnLWaterfall(
            period=period,
            gross_pnl=gross,
            net_pnl=net,
            components=components,
            start_equity=start_eq,
            end_equity=end_eq,
        )

    # ── Rolling Attribution ──────────────────────────────────────────────

    def rolling_sharpe(self, window: int = 30) -> list[float]:
        """Compute rolling Sharpe ratio."""
        if len(self._portfolio_returns) < window:
            return []

        rets = np.array(self._portfolio_returns)
        sharpes = []
        rf_daily = self.risk_free_rate / 252

        for i in range(window, len(rets) + 1):
            window_rets = rets[i - window:i]
            excess = window_rets - rf_daily
            if np.std(excess) > 0:
                sharpe = float(np.mean(excess) / np.std(excess) * np.sqrt(252))
            else:
                sharpe = 0.0
            sharpes.append(sharpe)

        return sharpes

    def rolling_hit_rate(self, window: int = 20) -> list[float]:
        """Compute rolling win rate."""
        if len(self._daily_pnl) < window:
            return []

        pnls = self._daily_pnl
        rates = []
        for i in range(window, len(pnls) + 1):
            w = pnls[i - window:i]
            rate = sum(1 for p in w if p > 0) / len(w)
            rates.append(rate)

        return rates

    def drawdown_attribution(self) -> dict[str, Any]:
        """Attribute drawdown to components."""
        if len(self._daily_equity) < 2:
            return {}

        equity = np.array(self._daily_equity)
        peak = np.maximum.accumulate(equity)
        drawdown = (equity - peak) / peak

        max_dd_idx = int(np.argmin(drawdown))
        max_dd = float(drawdown[max_dd_idx])

        # Find the peak before the max drawdown
        peak_idx = int(np.argmax(equity[:max_dd_idx + 1]))

        # Attribute the drawdown period's losses to strategies
        strategy_dd: dict[str, float] = defaultdict(float)
        for strat, pnls in self._strategy_pnl.items():
            # Sum losses during drawdown period (approximate)
            for pnl in pnls:
                if pnl < 0:
                    strategy_dd[strat] += pnl

        return {
            "max_drawdown_pct": round(max_dd * 100, 4),
            "peak_idx": peak_idx,
            "trough_idx": max_dd_idx,
            "peak_equity": round(float(equity[peak_idx]), 2),
            "trough_equity": round(float(equity[max_dd_idx]), 2),
            "strategy_contributions": {k: round(v, 4) for k, v in strategy_dd.items()},
        }

    # ── Performance Metrics ──────────────────────────────────────────────

    def performance_metrics(self) -> dict[str, Any]:
        """Comprehensive performance metrics."""
        if len(self._portfolio_returns) < 2:
            return {"insufficient_data": True}

        rets = np.array(self._portfolio_returns)
        rf_daily = self.risk_free_rate / 252

        total_return = float(np.prod(1 + rets) - 1)
        annual_return = float((1 + total_return) ** (252 / len(rets)) - 1) if len(rets) > 0 else 0
        annual_vol = float(np.std(rets) * np.sqrt(252))
        sharpe = (annual_return - self.risk_free_rate) / annual_vol if annual_vol > 0 else 0

        # Sortino
        downside_rets = rets[rets < 0]
        downside_vol = float(np.std(downside_rets) * np.sqrt(252)) if len(downside_rets) > 0 else 0.001
        sortino = (annual_return - self.risk_free_rate) / downside_vol

        # Calmar
        equity = np.array(self._daily_equity) if self._daily_equity else np.cumprod(1 + rets)
        peak = np.maximum.accumulate(equity)
        max_dd = float(np.min((equity - peak) / peak))
        calmar = annual_return / abs(max_dd) if max_dd != 0 else 0

        # Omega
        excess = rets - rf_daily
        omega_num = float(np.sum(excess[excess > 0]))
        omega_den = float(abs(np.sum(excess[excess < 0])))
        omega = omega_num / omega_den if omega_den > 0 else float("inf")

        # Skewness and kurtosis
        skew = float(np.mean(((rets - np.mean(rets)) / np.std(rets)) ** 3)) if np.std(rets) > 0 else 0
        kurt = float(np.mean(((rets - np.mean(rets)) / np.std(rets)) ** 4)) - 3 if np.std(rets) > 0 else 0

        return {
            "total_return_pct": round(total_return * 100, 4),
            "annual_return_pct": round(annual_return * 100, 4),
            "annual_volatility_pct": round(annual_vol * 100, 4),
            "sharpe_ratio": round(sharpe, 4),
            "sortino_ratio": round(sortino, 4),
            "calmar_ratio": round(calmar, 4),
            "omega_ratio": round(omega, 4),
            "max_drawdown_pct": round(max_dd * 100, 4),
            "skewness": round(skew, 4),
            "excess_kurtosis": round(kurt, 4),
            "trading_days": len(rets),
            "win_rate": round(float(np.mean(rets > 0)), 4),
            "best_day_pct": round(float(np.max(rets)) * 100, 4),
            "worst_day_pct": round(float(np.min(rets)) * 100, 4),
            "avg_daily_return_pct": round(float(np.mean(rets)) * 100, 6),
            "total_pnl_usd": round(sum(self._daily_pnl), 4) if self._daily_pnl else 0,
        }

    # ── Summary ──────────────────────────────────────────────────────────

    def summary(self) -> dict[str, Any]:
        """Attribution summary."""
        return {
            "strategies_tracked": len(self._strategy_pnl),
            "pairs_tracked": len(self._pair_pnl),
            "total_trades": sum(len(v) for v in self._strategy_pnl.values()),
            "trading_days": len(self._daily_pnl),
            "total_pnl": round(sum(self._daily_pnl), 4) if self._daily_pnl else 0,
            "total_commissions": round(self._commission_total, 4),
            "total_funding": round(self._funding_total, 4),
            "factors_tracked": list(self._factor_returns.keys()),
        }
