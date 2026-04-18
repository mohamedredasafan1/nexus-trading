"""Value at Risk (VaR) calculator — parametric, historical, and Monte Carlo methods.

Implements multiple VaR methodologies for portfolio risk measurement:
- Parametric (variance-covariance) VaR
- Historical simulation VaR
- Monte Carlo simulation VaR
- Conditional VaR (Expected Shortfall / CVaR)

All methods support per-position and portfolio-level calculations.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class VaRMethod(str, Enum):
    PARAMETRIC = "parametric"
    HISTORICAL = "historical"
    MONTE_CARLO = "monte_carlo"


@dataclass(slots=True)
class VaRResult:
    """Result of a VaR calculation."""
    method: VaRMethod
    confidence_level: float  # e.g., 0.95 or 0.99
    horizon_hours: float
    var_usd: float           # Value at Risk in USD (positive = loss)
    cvar_usd: float          # Conditional VaR (Expected Shortfall)
    var_pct: float           # VaR as % of portfolio
    cvar_pct: float
    portfolio_value_usd: float
    num_positions: int
    ts: float = 0.0

    def __post_init__(self) -> None:
        if self.ts == 0.0:
            self.ts = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method.value,
            "confidence_level": self.confidence_level,
            "horizon_hours": self.horizon_hours,
            "var_usd": round(self.var_usd, 2),
            "cvar_usd": round(self.cvar_usd, 2),
            "var_pct": round(self.var_pct, 4),
            "cvar_pct": round(self.cvar_pct, 4),
            "portfolio_value_usd": round(self.portfolio_value_usd, 2),
            "num_positions": self.num_positions,
        }


@dataclass(slots=True)
class PositionVaR:
    """Per-position VaR contribution."""
    instrument_id: str
    position_usd: float
    var_usd: float
    var_pct: float
    marginal_var: float  # Additional VaR from this position
    component_var: float  # Contribution to portfolio VaR
    beta: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "position_usd": round(self.position_usd, 2),
            "var_usd": round(self.var_usd, 2),
            "var_pct": round(self.var_pct, 4),
            "marginal_var": round(self.marginal_var, 2),
            "component_var": round(self.component_var, 2),
            "beta": round(self.beta, 4),
        }


class VaRCalculator:
    """
    Multi-method Value at Risk calculator.

    Provides portfolio and per-position VaR using parametric,
    historical, and Monte Carlo simulation methods.

    Parameters:
        confidence_level: VaR confidence level (default 0.99 = 99%)
        horizon_hours: Risk horizon in hours (default 24)
        lookback_periods: Number of historical periods for estimation
        mc_simulations: Number of Monte Carlo simulations
        decay_factor: Exponential decay for weighting recent observations
    """

    def __init__(
        self,
        confidence_level: float = 0.99,
        horizon_hours: float = 24.0,
        lookback_periods: int = 252,
        mc_simulations: int = 10_000,
        decay_factor: float = 0.94,
    ) -> None:
        self.confidence_level = confidence_level
        self.horizon_hours = horizon_hours
        self.lookback_periods = lookback_periods
        self.mc_simulations = mc_simulations
        self.decay_factor = decay_factor

        # Per-instrument return histories
        self._returns: dict[str, deque[float]] = {}
        self._var_history: list[VaRResult] = []

    def add_return(self, instrument_id: str, log_return: float) -> None:
        """Add a log return observation for an instrument."""
        if instrument_id not in self._returns:
            self._returns[instrument_id] = deque(maxlen=self.lookback_periods)
        self._returns[instrument_id].append(log_return)

    def add_returns_batch(
        self, instrument_id: str, returns: list[float] | np.ndarray,
    ) -> None:
        """Add multiple returns at once."""
        if instrument_id not in self._returns:
            self._returns[instrument_id] = deque(maxlen=self.lookback_periods)
        for r in returns:
            self._returns[instrument_id].append(r)

    def compute_parametric(
        self,
        positions: dict[str, float],
        confidence: float | None = None,
        horizon_hours: float | None = None,
    ) -> VaRResult:
        """
        Parametric (variance-covariance) VaR.

        Assumes returns are normally distributed. Fast but may
        underestimate tail risk.
        """
        conf = confidence or self.confidence_level
        horizon = horizon_hours or self.horizon_hours
        z_score = self._z_score(conf)

        instruments = list(positions.keys())
        n = len(instruments)

        if n == 0:
            return self._empty_result(VaRMethod.PARAMETRIC, conf, horizon)

        # Build return vectors
        portfolio_value = sum(abs(v) for v in positions.values())
        weights = np.array([positions.get(inst, 0) / portfolio_value if portfolio_value > 0 else 0
                           for inst in instruments])

        # Covariance matrix
        cov_matrix = self._compute_covariance(instruments)

        # Portfolio variance
        port_var = float(weights @ cov_matrix @ weights.T)
        port_std = np.sqrt(port_var) if port_var > 0 else 0.0

        # Scale for horizon
        hours_scale = np.sqrt(horizon / 8)  # Assuming 8h base period
        scaled_std = port_std * hours_scale

        var_pct = z_score * scaled_std
        var_usd = var_pct * portfolio_value

        # CVaR (Expected Shortfall)
        cvar_multiplier = np.exp(-z_score**2 / 2) / (np.sqrt(2 * np.pi) * (1 - conf))
        cvar_pct = cvar_multiplier * scaled_std
        cvar_usd = cvar_pct * portfolio_value

        result = VaRResult(
            method=VaRMethod.PARAMETRIC,
            confidence_level=conf,
            horizon_hours=horizon,
            var_usd=var_usd,
            cvar_usd=cvar_usd,
            var_pct=var_pct,
            cvar_pct=cvar_pct,
            portfolio_value_usd=portfolio_value,
            num_positions=n,
        )

        self._var_history.append(result)
        return result

    def compute_historical(
        self,
        positions: dict[str, float],
        confidence: float | None = None,
        horizon_hours: float | None = None,
    ) -> VaRResult:
        """
        Historical simulation VaR.

        Uses actual historical returns — captures fat tails and
        non-normality but requires sufficient data.
        """
        conf = confidence or self.confidence_level
        horizon = horizon_hours or self.horizon_hours

        instruments = list(positions.keys())
        portfolio_value = sum(abs(v) for v in positions.values())

        if not instruments or portfolio_value <= 0:
            return self._empty_result(VaRMethod.HISTORICAL, conf, horizon)

        # Build portfolio return series
        min_len = min(
            len(self._returns.get(inst, [])) for inst in instruments
        )
        if min_len < 10:
            return self._empty_result(VaRMethod.HISTORICAL, conf, horizon)

        portfolio_returns = np.zeros(min_len)
        for inst in instruments:
            weight = positions[inst] / portfolio_value
            returns = list(self._returns[inst])[-min_len:]
            portfolio_returns += weight * np.array(returns)

        # Scale for horizon
        hours_scale = np.sqrt(horizon / 8)
        scaled_returns = portfolio_returns * hours_scale

        # VaR at confidence level
        var_pct = -float(np.percentile(scaled_returns, (1 - conf) * 100))
        var_usd = var_pct * portfolio_value

        # CVaR
        threshold = np.percentile(scaled_returns, (1 - conf) * 100)
        tail_returns = scaled_returns[scaled_returns <= threshold]
        cvar_pct = -float(np.mean(tail_returns)) if len(tail_returns) > 0 else var_pct
        cvar_usd = cvar_pct * portfolio_value

        result = VaRResult(
            method=VaRMethod.HISTORICAL,
            confidence_level=conf,
            horizon_hours=horizon,
            var_usd=var_usd,
            cvar_usd=cvar_usd,
            var_pct=var_pct,
            cvar_pct=cvar_pct,
            portfolio_value_usd=portfolio_value,
            num_positions=len(instruments),
        )

        self._var_history.append(result)
        return result

    def compute_monte_carlo(
        self,
        positions: dict[str, float],
        confidence: float | None = None,
        horizon_hours: float | None = None,
        num_sims: int | None = None,
    ) -> VaRResult:
        """
        Monte Carlo simulation VaR.

        Simulates many scenarios using the estimated covariance
        structure. Most flexible method.
        """
        conf = confidence or self.confidence_level
        horizon = horizon_hours or self.horizon_hours
        sims = num_sims or self.mc_simulations

        instruments = list(positions.keys())
        n = len(instruments)
        portfolio_value = sum(abs(v) for v in positions.values())

        if n == 0 or portfolio_value <= 0:
            return self._empty_result(VaRMethod.MONTE_CARLO, conf, horizon)

        weights = np.array([positions[inst] / portfolio_value for inst in instruments])

        # Get means and covariance
        means = np.array([self._instrument_mean(inst) for inst in instruments])
        cov_matrix = self._compute_covariance(instruments)

        # Scale for horizon
        hours_scale = np.sqrt(horizon / 8)
        scaled_means = means * hours_scale
        scaled_cov = cov_matrix * (horizon / 8)

        # Simulate
        try:
            simulated_returns = np.random.multivariate_normal(
                scaled_means, scaled_cov, size=sims,
            )
        except np.linalg.LinAlgError:
            # Fallback to diagonal covariance
            stds = np.sqrt(np.diag(scaled_cov))
            simulated_returns = np.column_stack([
                np.random.normal(m, s, sims) for m, s in zip(scaled_means, stds)
            ])

        # Portfolio P&L
        portfolio_pnl = (simulated_returns @ weights) * portfolio_value

        # VaR
        var_usd = -float(np.percentile(portfolio_pnl, (1 - conf) * 100))
        var_pct = var_usd / portfolio_value if portfolio_value > 0 else 0.0

        # CVaR
        threshold = np.percentile(portfolio_pnl, (1 - conf) * 100)
        tail = portfolio_pnl[portfolio_pnl <= threshold]
        cvar_usd = -float(np.mean(tail)) if len(tail) > 0 else var_usd
        cvar_pct = cvar_usd / portfolio_value if portfolio_value > 0 else 0.0

        result = VaRResult(
            method=VaRMethod.MONTE_CARLO,
            confidence_level=conf,
            horizon_hours=horizon,
            var_usd=var_usd,
            cvar_usd=cvar_usd,
            var_pct=var_pct,
            cvar_pct=cvar_pct,
            portfolio_value_usd=portfolio_value,
            num_positions=n,
        )

        self._var_history.append(result)
        return result

    def position_var(
        self,
        positions: dict[str, float],
        confidence: float | None = None,
    ) -> list[PositionVaR]:
        """Compute per-position VaR decomposition."""
        conf = confidence or self.confidence_level
        z = self._z_score(conf)
        instruments = list(positions.keys())
        portfolio_value = sum(abs(v) for v in positions.values())

        if not instruments or portfolio_value <= 0:
            return []

        weights = np.array([positions[inst] / portfolio_value for inst in instruments])
        cov = self._compute_covariance(instruments)
        port_var = float(weights @ cov @ weights.T)
        port_std = np.sqrt(port_var) if port_var > 0 else 1e-10

        results = []
        for i, inst in enumerate(instruments):
            pos_val = abs(positions[inst])
            inst_std = np.sqrt(cov[i, i]) if cov[i, i] > 0 else 0.0

            # Individual VaR
            ind_var = z * inst_std * pos_val

            # Marginal VaR (change in portfolio VaR from adding this position)
            marginal = (cov[i, :] @ weights) / port_std * z * pos_val if port_std > 0 else 0.0

            # Component VaR (position's contribution to total VaR)
            component = float(marginal * weights[i]) * portfolio_value

            # Beta to portfolio
            beta = float(cov[i, :] @ weights) / port_var if port_var > 0 else 0.0

            results.append(PositionVaR(
                instrument_id=inst,
                position_usd=pos_val,
                var_usd=ind_var,
                var_pct=ind_var / pos_val if pos_val > 0 else 0.0,
                marginal_var=float(marginal),
                component_var=component,
                beta=beta,
            ))

        return results

    def stress_test(
        self,
        positions: dict[str, float],
        scenarios: dict[str, dict[str, float]],
    ) -> dict[str, dict[str, Any]]:
        """
        Run stress test scenarios.

        Args:
            positions: Current positions {instrument: notional_usd}
            scenarios: Named scenarios {name: {instrument: return_pct}}
        """
        results = {}
        portfolio_value = sum(abs(v) for v in positions.values())

        for name, shocks in scenarios.items():
            pnl = 0.0
            for inst, pos_val in positions.items():
                shock = shocks.get(inst, 0.0)
                pnl += pos_val * shock

            results[name] = {
                "pnl_usd": round(pnl, 2),
                "pnl_pct": round(pnl / portfolio_value * 100, 2) if portfolio_value > 0 else 0.0,
                "surviving": pnl > -portfolio_value * 0.5,
            }

        return results

    # ── Private helpers ───────────────────────────────────────────

    def _compute_covariance(self, instruments: list[str]) -> np.ndarray:
        """Compute covariance matrix from return histories."""
        n = len(instruments)
        min_len = min(
            len(self._returns.get(inst, [0])) for inst in instruments
        )
        min_len = max(min_len, 2)

        returns_matrix = np.zeros((min_len, n))
        for i, inst in enumerate(instruments):
            hist = list(self._returns.get(inst, [0.0] * min_len))[-min_len:]
            returns_matrix[:, i] = hist[:min_len] if len(hist) >= min_len else hist + [0.0] * (min_len - len(hist))

        # Exponentially weighted covariance
        weights = np.array([self.decay_factor ** i for i in range(min_len - 1, -1, -1)])
        weights /= weights.sum()

        weighted_returns = returns_matrix * np.sqrt(weights)[:, None]
        cov = np.cov(weighted_returns.T)

        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        elif cov.ndim == 1:
            cov = np.diag(cov)

        # Ensure positive semi-definite
        eigenvalues = np.linalg.eigvalsh(cov)
        if np.any(eigenvalues < 0):
            cov += np.eye(n) * abs(min(eigenvalues)) * 1.01

        return cov

    def _instrument_mean(self, instrument_id: str) -> float:
        hist = self._returns.get(instrument_id, [])
        if not hist:
            return 0.0
        return float(np.mean(list(hist)))

    def _z_score(self, confidence: float) -> float:
        """Get z-score for confidence level."""
        from scipy.stats import norm
        try:
            return float(norm.ppf(confidence))
        except Exception:
            # Fallback lookup
            z_table = {0.90: 1.282, 0.95: 1.645, 0.99: 2.326, 0.995: 2.576}
            return z_table.get(confidence, 2.326)

    def _empty_result(
        self, method: VaRMethod, conf: float, horizon: float,
    ) -> VaRResult:
        return VaRResult(
            method=method,
            confidence_level=conf,
            horizon_hours=horizon,
            var_usd=0.0,
            cvar_usd=0.0,
            var_pct=0.0,
            cvar_pct=0.0,
            portfolio_value_usd=0.0,
            num_positions=0,
        )

    def recent_var(self, n: int = 10) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self._var_history[-n:]]
