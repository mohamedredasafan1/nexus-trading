"""Risk analytics — advanced risk measurement and scenario analysis.

Provides comprehensive risk analytics for portfolio monitoring,
including Monte Carlo VaR, stress testing, Greeks computation,
and tail risk analysis.

Features:
- Historical and Monte Carlo VaR/CVaR computation
- Parametric VaR with Cornish-Fisher expansion
- Stress scenario testing (historical and hypothetical)
- Marginal and component VaR decomposition
- Expected shortfall analysis
- Risk factor sensitivity analysis
- Maximum drawdown distribution estimation
- Risk-adjusted return metrics
- Position-level risk attribution
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class VaRResult:
    """Value-at-Risk computation result."""
    var_95: float                    # 95% VaR (loss amount)
    var_99: float                    # 99% VaR
    cvar_95: float                   # Conditional VaR (Expected Shortfall)
    cvar_99: float
    method: str                      # "historical", "parametric", "monte_carlo"
    lookback_days: int = 252
    confidence_interval: tuple[float, float] = (0.0, 0.0)
    portfolio_value: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "var_95": round(self.var_95, 4),
            "var_99": round(self.var_99, 4),
            "cvar_95": round(self.cvar_95, 4),
            "cvar_99": round(self.cvar_99, 4),
            "method": self.method,
            "lookback": self.lookback_days,
        }


@dataclass(slots=True)
class StressTestResult:
    """Result from a stress test scenario."""
    scenario_name: str
    portfolio_impact: float          # P&L impact
    portfolio_impact_pct: float      # Impact as % of portfolio
    position_impacts: dict[str, float] = field(default_factory=dict)
    max_drawdown: float = 0.0
    recovery_days: int = 0
    risk_metrics_post: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario_name,
            "impact": round(self.portfolio_impact, 2),
            "impact_pct": round(self.portfolio_impact_pct, 2),
            "max_drawdown": round(self.max_drawdown, 4),
            "positions_affected": len(self.position_impacts),
        }


@dataclass
class StressScenario:
    """Definition of a stress test scenario."""
    name: str
    description: str
    # Factor shocks: factor_name -> shock_magnitude
    factor_shocks: dict[str, float] = field(default_factory=dict)
    # Direct price shocks: instrument_id -> price_change_pct
    price_shocks: dict[str, float] = field(default_factory=dict)
    # Volatility shock multiplier
    volatility_multiplier: float = 1.0
    # Correlation shock (move toward 1)
    correlation_shock: float = 0.0
    # Spread widening multiplier
    spread_multiplier: float = 1.0


# Predefined stress scenarios
STRESS_SCENARIOS = {
    "crypto_crash_30": StressScenario(
        name="Crypto Crash 30%",
        description="Broad crypto market crash of 30%",
        price_shocks={"*": -0.30},
        volatility_multiplier=3.0,
        correlation_shock=0.3,
        spread_multiplier=5.0,
    ),
    "flash_crash": StressScenario(
        name="Flash Crash",
        description="Rapid 15% drop and partial recovery",
        price_shocks={"*": -0.15},
        volatility_multiplier=5.0,
        spread_multiplier=10.0,
    ),
    "defi_contagion": StressScenario(
        name="DeFi Contagion",
        description="DeFi protocol failure cascading",
        price_shocks={"ETH-PERP": -0.25, "SOL-PERP": -0.35, "AVAX-PERP": -0.40},
        volatility_multiplier=4.0,
        correlation_shock=0.5,
    ),
    "funding_spike": StressScenario(
        name="Funding Rate Spike",
        description="Extreme funding rates across venues",
        factor_shocks={"funding": 0.01},  # 1% funding rate
        volatility_multiplier=2.0,
    ),
    "spread_blowout": StressScenario(
        name="Spread Blowout",
        description="Pair spreads blow out beyond stop levels",
        factor_shocks={"spread": 5.0},  # 5x normal spread
        volatility_multiplier=3.0,
        spread_multiplier=8.0,
    ),
    "correlation_breakdown": StressScenario(
        name="Correlation Breakdown",
        description="Correlations between pairs break down",
        correlation_shock=-0.5,  # Correlations drop
        volatility_multiplier=2.5,
    ),
    "black_swan": StressScenario(
        name="Black Swan",
        description="Extreme tail event, 50% crash",
        price_shocks={"*": -0.50},
        volatility_multiplier=10.0,
        correlation_shock=0.8,
        spread_multiplier=20.0,
    ),
    "gradual_regime_change": StressScenario(
        name="Regime Change",
        description="Gradual shift from mean-reverting to trending",
        factor_shocks={"mean_reversion_speed": -0.5},
        volatility_multiplier=1.5,
    ),
}


class HistoricalVaR:
    """Historical simulation VaR computation."""

    @staticmethod
    def compute(
        returns: np.ndarray,
        portfolio_value: float = 1.0,
        lookback: int = 252,
    ) -> VaRResult:
        """Compute VaR from historical return distribution."""
        if len(returns) < 20:
            return VaRResult(
                var_95=0, var_99=0, cvar_95=0, cvar_99=0,
                method="historical", lookback_days=lookback,
            )

        window = returns[-lookback:] if len(returns) > lookback else returns
        sorted_returns = np.sort(window)

        n = len(sorted_returns)
        var_95_idx = int(n * 0.05)
        var_99_idx = int(n * 0.01)

        var_95 = -float(sorted_returns[var_95_idx]) * portfolio_value
        var_99 = -float(sorted_returns[var_99_idx]) * portfolio_value

        # Conditional VaR (Expected Shortfall)
        cvar_95 = -float(np.mean(sorted_returns[:var_95_idx + 1])) * portfolio_value
        cvar_99 = -float(np.mean(sorted_returns[:var_99_idx + 1])) * portfolio_value

        return VaRResult(
            var_95=var_95, var_99=var_99,
            cvar_95=cvar_95, cvar_99=cvar_99,
            method="historical",
            lookback_days=min(lookback, len(returns)),
            portfolio_value=portfolio_value,
        )


class ParametricVaR:
    """Parametric VaR with Cornish-Fisher expansion for non-normal distributions."""

    @staticmethod
    def compute(
        returns: np.ndarray,
        portfolio_value: float = 1.0,
    ) -> VaRResult:
        """Compute parametric VaR with skewness/kurtosis adjustment."""
        if len(returns) < 20:
            return VaRResult(
                var_95=0, var_99=0, cvar_95=0, cvar_99=0,
                method="parametric",
            )

        mu = float(np.mean(returns))
        sigma = float(np.std(returns))
        skew = float(_skewness(returns))
        kurt = float(_excess_kurtosis(returns))

        # Cornish-Fisher adjusted z-scores
        z_95 = _cornish_fisher_z(1.645, skew, kurt)
        z_99 = _cornish_fisher_z(2.326, skew, kurt)

        var_95 = (mu - z_95 * sigma) * portfolio_value
        var_99 = (mu - z_99 * sigma) * portfolio_value

        # CVaR approximation for non-normal
        pdf_95 = math.exp(-z_95 ** 2 / 2) / math.sqrt(2 * math.pi)
        pdf_99 = math.exp(-z_99 ** 2 / 2) / math.sqrt(2 * math.pi)

        cvar_95 = abs(mu * portfolio_value) + sigma * portfolio_value * pdf_95 / 0.05
        cvar_99 = abs(mu * portfolio_value) + sigma * portfolio_value * pdf_99 / 0.01

        return VaRResult(
            var_95=abs(var_95), var_99=abs(var_99),
            cvar_95=cvar_95, cvar_99=cvar_99,
            method="parametric",
            portfolio_value=portfolio_value,
        )


class MonteCarloVaR:
    """Monte Carlo simulation VaR."""

    def __init__(self, n_simulations: int = 10000, seed: int = 42) -> None:
        self.n_sims = n_simulations
        self.rng = np.random.RandomState(seed)

    def compute(
        self,
        returns: np.ndarray,
        portfolio_value: float = 1.0,
        horizon_days: int = 1,
    ) -> VaRResult:
        """Compute VaR via Monte Carlo simulation."""
        if len(returns) < 20:
            return VaRResult(
                var_95=0, var_99=0, cvar_95=0, cvar_99=0,
                method="monte_carlo",
            )

        mu = float(np.mean(returns))
        sigma = float(np.std(returns))

        # Generate simulated returns
        sim_returns = self.rng.normal(mu, sigma, (self.n_sims, horizon_days))
        sim_cumulative = np.prod(1 + sim_returns, axis=1) - 1

        # Sort simulated P&L
        sim_pnl = sim_cumulative * portfolio_value
        sorted_pnl = np.sort(sim_pnl)

        var_95 = -float(np.percentile(sorted_pnl, 5))
        var_99 = -float(np.percentile(sorted_pnl, 1))

        idx_95 = int(self.n_sims * 0.05)
        idx_99 = int(self.n_sims * 0.01)
        cvar_95 = -float(np.mean(sorted_pnl[:idx_95]))
        cvar_99 = -float(np.mean(sorted_pnl[:idx_99]))

        return VaRResult(
            var_95=var_95, var_99=var_99,
            cvar_95=cvar_95, cvar_99=cvar_99,
            method="monte_carlo",
            portfolio_value=portfolio_value,
        )


class StressTester:
    """Applies stress scenarios to portfolio positions."""

    def __init__(self) -> None:
        self.scenarios = dict(STRESS_SCENARIOS)

    def add_scenario(self, scenario: StressScenario) -> None:
        self.scenarios[scenario.name] = scenario

    def run_scenario(
        self,
        scenario_name: str,
        positions: dict[str, dict[str, float]],
        portfolio_value: float,
    ) -> StressTestResult:
        """Run a single stress scenario.

        Args:
            scenario_name: Name of predefined or custom scenario
            positions: Dict of instrument_id -> {"quantity": float, "price": float}
            portfolio_value: Current portfolio value
        """
        scenario = self.scenarios.get(scenario_name)
        if not scenario:
            return StressTestResult(
                scenario_name=scenario_name,
                portfolio_impact=0,
                portfolio_impact_pct=0,
            )

        total_impact = 0.0
        position_impacts: dict[str, float] = {}

        for inst_id, pos in positions.items():
            qty = pos.get("quantity", 0)
            price = pos.get("price", 0)

            if qty == 0 or price == 0:
                continue

            # Apply price shock
            shock = scenario.price_shocks.get(inst_id, scenario.price_shocks.get("*", 0))
            position_pnl = qty * price * shock

            # Apply volatility impact (positions lose more in high vol)
            vol_impact = abs(qty * price) * 0.01 * (scenario.volatility_multiplier - 1)

            # Apply spread widening cost
            spread_cost = abs(qty * price) * 0.0002 * scenario.spread_multiplier

            total_position_impact = position_pnl - vol_impact - spread_cost
            position_impacts[inst_id] = total_position_impact
            total_impact += total_position_impact

        return StressTestResult(
            scenario_name=scenario_name,
            portfolio_impact=total_impact,
            portfolio_impact_pct=total_impact / max(portfolio_value, 1) * 100,
            position_impacts=position_impacts,
            max_drawdown=abs(min(0, total_impact)) / max(portfolio_value, 1),
        )

    def run_all_scenarios(
        self,
        positions: dict[str, dict[str, float]],
        portfolio_value: float,
    ) -> list[StressTestResult]:
        """Run all predefined stress scenarios."""
        results = []
        for name in self.scenarios:
            result = self.run_scenario(name, positions, portfolio_value)
            results.append(result)

        results.sort(key=lambda r: r.portfolio_impact)
        return results


class DrawdownAnalyzer:
    """Analyzes drawdown patterns and distribution."""

    @staticmethod
    def compute_drawdowns(equity_curve: np.ndarray) -> dict[str, Any]:
        """Compute comprehensive drawdown analysis."""
        if len(equity_curve) < 10:
            return {}

        # Running maximum
        running_max = np.maximum.accumulate(equity_curve)
        drawdowns = (running_max - equity_curve) / running_max

        max_dd = float(np.max(drawdowns))

        # Identify drawdown periods
        in_drawdown = drawdowns > 0.001
        dd_starts = []
        dd_ends = []
        dd_depths = []

        i = 0
        while i < len(in_drawdown):
            if in_drawdown[i]:
                start = i
                depth = 0
                while i < len(in_drawdown) and in_drawdown[i]:
                    depth = max(depth, drawdowns[i])
                    i += 1
                dd_starts.append(start)
                dd_ends.append(i)
                dd_depths.append(depth)
            else:
                i += 1

        # Duration analysis
        dd_durations = [e - s for s, e in zip(dd_starts, dd_ends)]

        # Recovery analysis (time from trough to new high)
        recovery_times = []
        for start_idx, end_idx in zip(dd_starts, dd_ends):
            peak_val = running_max[start_idx]
            recovery_idx = end_idx
            while recovery_idx < len(equity_curve) and equity_curve[recovery_idx] < peak_val:
                recovery_idx += 1
            if recovery_idx < len(equity_curve):
                recovery_times.append(recovery_idx - start_idx)

        return {
            "max_drawdown": round(max_dd, 4),
            "avg_drawdown": round(float(np.mean(dd_depths)), 4) if dd_depths else 0,
            "drawdown_count": len(dd_depths),
            "avg_duration": round(float(np.mean(dd_durations)), 1) if dd_durations else 0,
            "max_duration": max(dd_durations) if dd_durations else 0,
            "avg_recovery": round(float(np.mean(recovery_times)), 1) if recovery_times else 0,
            "max_recovery": max(recovery_times) if recovery_times else 0,
            "current_drawdown": round(float(drawdowns[-1]), 4),
            "underwater_pct": round(float(np.mean(in_drawdown)) * 100, 1),
        }

    @staticmethod
    def estimate_max_dd_distribution(
        returns: np.ndarray,
        n_simulations: int = 5000,
        horizon: int = 252,
        seed: int = 42,
    ) -> dict[str, float]:
        """Estimate distribution of maximum drawdowns via Monte Carlo."""
        rng = np.random.RandomState(seed)
        mu = float(np.mean(returns))
        sigma = float(np.std(returns))

        max_dds = []
        for _ in range(n_simulations):
            sim_returns = rng.normal(mu, sigma, horizon)
            equity = np.cumprod(1 + sim_returns)
            running_max = np.maximum.accumulate(equity)
            dd = (running_max - equity) / running_max
            max_dds.append(float(np.max(dd)))

        max_dds_arr = np.array(max_dds)

        return {
            "expected_max_dd": round(float(np.mean(max_dds_arr)), 4),
            "median_max_dd": round(float(np.median(max_dds_arr)), 4),
            "max_dd_95": round(float(np.percentile(max_dds_arr, 95)), 4),
            "max_dd_99": round(float(np.percentile(max_dds_arr, 99)), 4),
            "max_dd_std": round(float(np.std(max_dds_arr)), 4),
            "prob_dd_gt_10pct": round(float(np.mean(max_dds_arr > 0.10)), 4),
            "prob_dd_gt_20pct": round(float(np.mean(max_dds_arr > 0.20)), 4),
            "prob_dd_gt_50pct": round(float(np.mean(max_dds_arr > 0.50)), 4),
        }


class RiskDecomposer:
    """Decomposes portfolio risk into components."""

    @staticmethod
    def marginal_var(
        position_returns: dict[str, np.ndarray],
        weights: dict[str, float],
        portfolio_value: float,
        confidence: float = 0.95,
    ) -> dict[str, float]:
        """Compute marginal VaR for each position.

        Marginal VaR = how much VaR increases when adding $1 to a position.
        """
        instruments = list(position_returns.keys())
        n = len(instruments)
        if n == 0:
            return {}

        # Align return series
        min_len = min(len(r) for r in position_returns.values())
        returns_matrix = np.column_stack([
            position_returns[inst][-min_len:] for inst in instruments
        ])

        # Covariance matrix
        cov = np.cov(returns_matrix, rowvar=False)

        # Portfolio variance
        w = np.array([weights.get(inst, 0) for inst in instruments])
        w_norm = w / max(np.sum(np.abs(w)), 1e-10)

        port_var = float(w_norm @ cov @ w_norm)
        port_std = math.sqrt(max(port_var, 0))

        # Z-score for confidence level
        z = 1.645 if confidence == 0.95 else 2.326

        # Marginal VaR for each position
        marginal = {}
        for i, inst in enumerate(instruments):
            # Marginal VaR = z * cov(i, portfolio) / portfolio_std
            cov_with_port = float(cov[i] @ w_norm)
            if port_std > 0:
                mvar = z * cov_with_port / port_std * portfolio_value
            else:
                mvar = 0.0
            marginal[inst] = round(mvar, 4)

        return marginal

    @staticmethod
    def component_var(
        position_returns: dict[str, np.ndarray],
        weights: dict[str, float],
        portfolio_value: float,
    ) -> dict[str, dict[str, float]]:
        """Compute component VaR (contribution of each position to total VaR)."""
        instruments = list(position_returns.keys())
        if not instruments:
            return {}

        min_len = min(len(r) for r in position_returns.values())
        returns_matrix = np.column_stack([
            position_returns[inst][-min_len:] for inst in instruments
        ])

        cov = np.cov(returns_matrix, rowvar=False)
        w = np.array([weights.get(inst, 0) for inst in instruments])
        w_norm = w / max(np.sum(np.abs(w)), 1e-10)

        port_var = float(w_norm @ cov @ w_norm)
        port_std = math.sqrt(max(port_var, 0))
        z = 1.645

        total_var = z * port_std * portfolio_value

        components = {}
        for i, inst in enumerate(instruments):
            # Component VaR = weight_i * marginal_VaR_i
            cov_with_port = float(cov[i] @ w_norm)
            if port_std > 0:
                comp_var = z * w_norm[i] * cov_with_port / port_std * portfolio_value
            else:
                comp_var = 0.0

            contribution_pct = comp_var / max(total_var, 1e-10) * 100

            components[inst] = {
                "component_var": round(comp_var, 4),
                "contribution_pct": round(contribution_pct, 1),
                "weight": round(float(w_norm[i]), 4),
            }

        return components


class RiskAnalytics:
    """
    Comprehensive risk analytics engine.

    Provides unified access to VaR computation, stress testing,
    drawdown analysis, and risk decomposition.

    Parameters:
        mc_simulations: Number of Monte Carlo simulations
    """

    def __init__(self, mc_simulations: int = 10000) -> None:
        self._historical_var = HistoricalVaR()
        self._parametric_var = ParametricVaR()
        self._mc_var = MonteCarloVaR(mc_simulations)
        self._stress_tester = StressTester()
        self._drawdown_analyzer = DrawdownAnalyzer()
        self._decomposer = RiskDecomposer()

    def compute_var(
        self,
        returns: np.ndarray,
        portfolio_value: float = 1.0,
        method: str = "all",
    ) -> dict[str, VaRResult]:
        """Compute VaR using specified method(s)."""
        results = {}

        if method in ("all", "historical"):
            results["historical"] = self._historical_var.compute(returns, portfolio_value)

        if method in ("all", "parametric"):
            results["parametric"] = self._parametric_var.compute(returns, portfolio_value)

        if method in ("all", "monte_carlo"):
            results["monte_carlo"] = self._mc_var.compute(returns, portfolio_value)

        return results

    def run_stress_tests(
        self,
        positions: dict[str, dict[str, float]],
        portfolio_value: float,
        scenarios: list[str] | None = None,
    ) -> list[StressTestResult]:
        """Run stress test scenarios."""
        if scenarios:
            results = []
            for name in scenarios:
                results.append(
                    self._stress_tester.run_scenario(name, positions, portfolio_value)
                )
            return results

        return self._stress_tester.run_all_scenarios(positions, portfolio_value)

    def drawdown_analysis(
        self,
        equity_curve: np.ndarray,
    ) -> dict[str, Any]:
        """Analyze drawdown patterns."""
        return self._drawdown_analyzer.compute_drawdowns(equity_curve)

    def max_drawdown_forecast(
        self,
        returns: np.ndarray,
        horizon: int = 252,
    ) -> dict[str, float]:
        """Forecast expected maximum drawdown distribution."""
        return self._drawdown_analyzer.estimate_max_dd_distribution(
            returns, horizon=horizon,
        )

    def risk_decomposition(
        self,
        position_returns: dict[str, np.ndarray],
        weights: dict[str, float],
        portfolio_value: float,
    ) -> dict[str, Any]:
        """Full risk decomposition."""
        marginal = self._decomposer.marginal_var(
            position_returns, weights, portfolio_value,
        )
        component = self._decomposer.component_var(
            position_returns, weights, portfolio_value,
        )

        return {
            "marginal_var": marginal,
            "component_var": component,
        }

    def comprehensive_report(
        self,
        returns: np.ndarray,
        equity_curve: np.ndarray,
        portfolio_value: float,
        positions: dict[str, dict[str, float]] | None = None,
    ) -> dict[str, Any]:
        """Generate comprehensive risk report."""
        var_results = self.compute_var(returns, portfolio_value)
        dd_analysis = self.drawdown_analysis(equity_curve)
        dd_forecast = self.max_drawdown_forecast(returns)

        report = {
            "var": {
                method: result.to_dict()
                for method, result in var_results.items()
            },
            "drawdowns": dd_analysis,
            "max_dd_forecast": dd_forecast,
            "return_stats": {
                "mean_daily": round(float(np.mean(returns)), 6),
                "std_daily": round(float(np.std(returns)), 6),
                "skewness": round(float(_skewness(returns)), 4),
                "kurtosis": round(float(_excess_kurtosis(returns)) + 3, 4),
                "min_return": round(float(np.min(returns)), 6),
                "max_return": round(float(np.max(returns)), 6),
            },
        }

        if positions:
            stress = self.run_stress_tests(positions, portfolio_value)
            report["stress_tests"] = [s.to_dict() for s in stress]

        return report


# ── Utility Functions ──────────────────────────────────────────────────────


def _skewness(arr: np.ndarray) -> float:
    n = len(arr)
    if n < 3:
        return 0.0
    mean = np.mean(arr)
    std = np.std(arr)
    if std == 0:
        return 0.0
    return float(np.mean(((arr - mean) / std) ** 3))


def _excess_kurtosis(arr: np.ndarray) -> float:
    n = len(arr)
    if n < 4:
        return 0.0
    mean = np.mean(arr)
    std = np.std(arr)
    if std == 0:
        return 0.0
    return float(np.mean(((arr - mean) / std) ** 4)) - 3


def _cornish_fisher_z(z_normal: float, skew: float, kurt: float) -> float:
    """Cornish-Fisher expansion for non-normal quantile adjustment."""
    z = z_normal
    z += (z ** 2 - 1) * skew / 6
    z += (z ** 3 - 3 * z) * kurt / 24
    z -= (2 * z ** 3 - 5 * z) * skew ** 2 / 36
    return z
