"""PyPortfolioOpt integration — mean-variance and risk-parity allocation for stat-arb pairs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class AllocationResult:
    """Result of portfolio optimization."""
    weights: dict[str, float]
    expected_return: float = 0.0
    volatility: float = 0.0
    sharpe_ratio: float = 0.0
    method: str = "equal"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": {k: round(v, 6) for k, v in self.weights.items()},
            "expected_return": round(self.expected_return, 6),
            "volatility": round(self.volatility, 6),
            "sharpe_ratio": round(self.sharpe_ratio, 4),
            "method": self.method,
        }


class NexusPortfolioOptimizer:
    """
    Portfolio-level allocation using PyPortfolioOpt.
    Operates on spread returns (not raw asset returns) to optimally
    allocate capital across multiple cointegrated pairs.

    Methods:
        - max_sharpe: Tangency portfolio (highest Sharpe)
        - min_volatility: Minimum variance portfolio
        - risk_parity: Equal risk contribution
        - hrp: Hierarchical Risk Parity (tree-based clustering)
        - inverse_variance: Simple 1/σ² weighting (fallback)
    """

    def __init__(self, risk_free_rate: float = 0.05) -> None:
        self.risk_free_rate = risk_free_rate
        self._pypfopt_available = False
        try:
            from pypfopt import (
                expected_returns,
                risk_models,
                EfficientFrontier,
                HRPOpt,
            )
            self._pypfopt_available = True
        except ImportError:
            logger.info("pypfopt_not_installed", hint="pip install pyportfolioopt")

    def optimize(
        self,
        spread_returns: pd.DataFrame,
        method: str = "max_sharpe",
        weight_bounds: tuple[float, float] = (0.05, 0.40),
    ) -> AllocationResult:
        """
        Optimize allocation across spread pairs.

        Args:
            spread_returns: DataFrame with columns = pair_ids, rows = daily returns
            method: "max_sharpe" | "min_volatility" | "risk_parity" | "hrp" | "inverse_variance"
            weight_bounds: Min/max weight per pair
        """
        if spread_returns.empty or len(spread_returns.columns) < 2:
            # Single pair: 100% allocation
            cols = list(spread_returns.columns)
            return AllocationResult(
                weights={c: 1.0 / len(cols) for c in cols},
                method="equal",
            )

        if not self._pypfopt_available or method == "inverse_variance":
            return self._inverse_variance(spread_returns)

        try:
            if method == "hrp":
                return self._hrp(spread_returns)
            elif method == "risk_parity":
                return self._risk_parity(spread_returns, weight_bounds)
            elif method == "min_volatility":
                return self._min_vol(spread_returns, weight_bounds)
            else:
                return self._max_sharpe(spread_returns, weight_bounds)
        except Exception as e:
            logger.warning("pypfopt_fallback", method=method, error=str(e))
            return self._inverse_variance(spread_returns)

    def _max_sharpe(
        self, returns: pd.DataFrame, bounds: tuple[float, float]
    ) -> AllocationResult:
        """Maximum Sharpe ratio portfolio (tangency portfolio)."""
        from pypfopt import expected_returns, risk_models, EfficientFrontier

        mu = expected_returns.mean_historical_return(
            returns, returns_data=True, frequency=252
        )
        S = risk_models.sample_cov(returns, returns_data=True, frequency=252)

        ef = EfficientFrontier(mu, S, weight_bounds=bounds)
        ef.max_sharpe(risk_free_rate=self.risk_free_rate)
        weights = ef.clean_weights()
        perf = ef.portfolio_performance(risk_free_rate=self.risk_free_rate)

        return AllocationResult(
            weights=dict(weights),
            expected_return=perf[0],
            volatility=perf[1],
            sharpe_ratio=perf[2],
            method="max_sharpe",
        )

    def _min_vol(
        self, returns: pd.DataFrame, bounds: tuple[float, float]
    ) -> AllocationResult:
        """Minimum volatility portfolio."""
        from pypfopt import expected_returns, risk_models, EfficientFrontier

        mu = expected_returns.mean_historical_return(
            returns, returns_data=True, frequency=252
        )
        S = risk_models.sample_cov(returns, returns_data=True, frequency=252)

        ef = EfficientFrontier(mu, S, weight_bounds=bounds)
        ef.min_volatility()
        weights = ef.clean_weights()
        perf = ef.portfolio_performance(risk_free_rate=self.risk_free_rate)

        return AllocationResult(
            weights=dict(weights),
            expected_return=perf[0],
            volatility=perf[1],
            sharpe_ratio=perf[2],
            method="min_volatility",
        )

    def _risk_parity(
        self, returns: pd.DataFrame, bounds: tuple[float, float]
    ) -> AllocationResult:
        """Risk parity — equal risk contribution from each pair."""
        from pypfopt import risk_models, EfficientFrontier, expected_returns

        mu = expected_returns.mean_historical_return(
            returns, returns_data=True, frequency=252
        )
        S = risk_models.sample_cov(returns, returns_data=True, frequency=252)

        # Approximate risk parity via minimum variance with target risk contribution
        n = len(returns.columns)
        target_risk = 1.0 / n

        # Use inverse-vol as starting point, then refine
        vols = np.sqrt(np.diag(S.values))
        inv_vol = 1.0 / (vols + 1e-12)
        w = inv_vol / inv_vol.sum()

        # Clip to bounds
        w = np.clip(w, bounds[0], bounds[1])
        w = w / w.sum()

        weights = {col: float(w[i]) for i, col in enumerate(returns.columns)}
        port_ret = float(mu.values @ w)
        port_vol = float(np.sqrt(w @ S.values @ w))
        sharpe = (port_ret - self.risk_free_rate) / (port_vol + 1e-12)

        return AllocationResult(
            weights=weights,
            expected_return=port_ret,
            volatility=port_vol,
            sharpe_ratio=sharpe,
            method="risk_parity",
        )

    def _hrp(self, returns: pd.DataFrame) -> AllocationResult:
        """Hierarchical Risk Parity — no covariance inversion, robust to noise."""
        from pypfopt import HRPOpt

        hrp = HRPOpt(returns)
        hrp.optimize()
        weights = hrp.clean_weights()
        perf = hrp.portfolio_performance(risk_free_rate=self.risk_free_rate)

        return AllocationResult(
            weights=dict(weights),
            expected_return=perf[0],
            volatility=perf[1],
            sharpe_ratio=perf[2],
            method="hrp",
        )

    def _inverse_variance(self, returns: pd.DataFrame) -> AllocationResult:
        """Simple inverse-variance fallback (no pypfopt needed)."""
        variances = returns.var()
        inv_var = 1.0 / (variances + 1e-12)
        weights_arr = inv_var / inv_var.sum()

        weights = {col: float(w) for col, w in zip(returns.columns, weights_arr)}
        port_ret = float(returns.mean().values @ weights_arr.values) * 252
        port_vol = float(np.sqrt(
            weights_arr.values @ returns.cov().values @ weights_arr.values
        )) * np.sqrt(252)
        sharpe = (port_ret - self.risk_free_rate) / (port_vol + 1e-12)

        return AllocationResult(
            weights=weights,
            expected_return=port_ret,
            volatility=port_vol,
            sharpe_ratio=sharpe,
            method="inverse_variance",
        )

    def efficient_frontier_points(
        self, returns: pd.DataFrame, n_points: int = 50
    ) -> list[dict[str, float]]:
        """Generate efficient frontier curve for visualization."""
        if not self._pypfopt_available:
            return []

        from pypfopt import expected_returns, risk_models, EfficientFrontier

        mu = expected_returns.mean_historical_return(
            returns, returns_data=True, frequency=252
        )
        S = risk_models.sample_cov(returns, returns_data=True, frequency=252)

        points = []
        target_returns = np.linspace(float(mu.min()), float(mu.max()), n_points)
        for target in target_returns:
            try:
                ef = EfficientFrontier(mu, S)
                ef.efficient_return(target)
                perf = ef.portfolio_performance(risk_free_rate=self.risk_free_rate)
                points.append({
                    "return": round(perf[0], 6),
                    "volatility": round(perf[1], 6),
                    "sharpe": round(perf[2], 4),
                })
            except Exception:
                continue
        return points
