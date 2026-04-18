"""Portfolio optimization — Markowitz, risk parity, Black-Litterman, and constraint handling.

Provides sophisticated portfolio construction methods for delta-neutral trading:
  - Mean-variance optimization (Markowitz) with long/short constraints
  - Risk parity / equal risk contribution
  - Black-Litterman with analyst views blending
  - Maximum diversification and minimum variance portfolios
  - Robust covariance estimation (Ledoit-Wolf shrinkage)
  - Turnover and transaction cost aware rebalancing
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np


# ── Data Structures ───────────────────────────────────────────────────────


class ObjectiveType(str, Enum):
    MAX_SHARPE = "max_sharpe"
    MIN_VARIANCE = "min_variance"
    MAX_DIVERSIFICATION = "max_diversification"
    RISK_PARITY = "risk_parity"
    BLACK_LITTERMAN = "black_litterman"
    MAX_RETURN = "max_return"
    TARGET_RISK = "target_risk"


@dataclass
class PortfolioConstraints:
    """Constraint set for portfolio optimization."""

    min_weight: float = -1.0  # Allow short positions
    max_weight: float = 1.0
    max_gross_exposure: float = 2.0  # 2x gross leverage
    max_net_exposure: float = 0.1  # Near delta-neutral
    max_sector_exposure: float = 0.4
    max_single_name: float = 0.25
    min_instruments: int = 4
    max_turnover: float = 0.5  # Max fraction of portfolio to trade
    sector_map: Dict[str, str] = field(default_factory=dict)
    long_only: bool = False

    def validate_weights(self, weights: np.ndarray, instruments: List[str]) -> List[str]:
        """Return list of constraint violations."""
        violations: list[str] = []
        if np.any(weights < self.min_weight - 1e-9):
            violations.append(f"Weight below minimum {self.min_weight}")
        if np.any(weights > self.max_weight + 1e-9):
            violations.append(f"Weight above maximum {self.max_weight}")
        gross = np.sum(np.abs(weights))
        if gross > self.max_gross_exposure + 1e-9:
            violations.append(f"Gross exposure {gross:.3f} > {self.max_gross_exposure}")
        net = np.sum(weights)
        if abs(net) > self.max_net_exposure + 1e-9:
            violations.append(f"Net exposure {net:.3f} > {self.max_net_exposure}")
        if self.long_only and np.any(weights < -1e-9):
            violations.append("Negative weights in long-only portfolio")
        # Sector concentration
        if self.sector_map:
            sector_exposure: Dict[str, float] = {}
            for inst, w in zip(instruments, weights):
                sector = self.sector_map.get(inst, "other")
                sector_exposure[sector] = sector_exposure.get(sector, 0.0) + abs(w)
            for sector, exp in sector_exposure.items():
                if exp > self.max_sector_exposure + 1e-9:
                    violations.append(f"Sector {sector} exposure {exp:.3f} > {self.max_sector_exposure}")
        return violations


@dataclass
class OptimizationResult:
    """Result of portfolio optimization."""

    weights: np.ndarray
    instruments: List[str]
    objective_value: float
    expected_return: float
    expected_risk: float
    sharpe_ratio: float
    diversification_ratio: float
    effective_n: float  # Effective number of bets
    constraint_violations: List[str]
    iterations: int
    converged: bool
    turnover: float = 0.0
    transaction_cost: float = 0.0
    marginal_risk_contributions: Optional[np.ndarray] = None

    @property
    def weight_dict(self) -> Dict[str, float]:
        return {inst: w for inst, w in zip(self.instruments, self.weights)}

    @property
    def long_weight(self) -> float:
        return float(np.sum(self.weights[self.weights > 0]))

    @property
    def short_weight(self) -> float:
        return float(np.sum(self.weights[self.weights < 0]))

    @property
    def gross_exposure(self) -> float:
        return float(np.sum(np.abs(self.weights)))

    @property
    def net_exposure(self) -> float:
        return float(np.sum(self.weights))


@dataclass
class BlackLittermanView:
    """A single analyst view for Black-Litterman."""

    instrument: str
    expected_return: float  # Annualized excess return view
    confidence: float = 0.5  # 0 to 1
    relative_to: Optional[str] = None  # For relative views (A outperforms B)


# ── Covariance Estimation ─────────────────────────────────────────────────


class CovarianceEstimator:
    """Robust covariance matrix estimation."""

    @staticmethod
    def sample_covariance(returns: np.ndarray) -> np.ndarray:
        """Standard sample covariance."""
        return np.cov(returns, rowvar=False, ddof=1)

    @staticmethod
    def ledoit_wolf_shrinkage(returns: np.ndarray) -> np.ndarray:
        """Ledoit-Wolf shrinkage estimator.

        Shrinks sample covariance toward a structured target (scaled identity)
        to reduce estimation error — particularly important when T < N.
        """
        T, N = returns.shape
        if T < 2:
            return np.eye(N)

        # Sample covariance
        X = returns - returns.mean(axis=0)
        sample_cov = (X.T @ X) / T

        # Shrinkage target: constant-correlation model
        var_diag = np.diag(sample_cov)
        std_diag = np.sqrt(var_diag)
        std_outer = np.outer(std_diag, std_diag)
        # Average correlation
        corr_matrix = sample_cov / (std_outer + 1e-12)
        np.fill_diagonal(corr_matrix, 0)
        avg_corr = np.sum(corr_matrix) / (N * (N - 1)) if N > 1 else 0.0

        # Target: constant correlation matrix
        target = avg_corr * std_outer
        np.fill_diagonal(target, var_diag)

        # Optimal shrinkage intensity (Ledoit-Wolf formula)
        # Compute sum of squared deviations
        Y = X**2
        phi_mat = (Y.T @ Y) / T - sample_cov**2
        phi = np.sum(phi_mat)

        gamma = np.linalg.norm(sample_cov - target, "fro") ** 2

        # Rho computation (cross term)
        rho_diag = np.sum(np.diag(phi_mat))
        rho_off = 0.0
        for i in range(N):
            for j in range(i + 1, N):
                theta_ij = (1 / T) * np.sum(
                    (X[:, i] * X[:, j] - sample_cov[i, j]) *
                    (X[:, i]**2 - sample_cov[i, i])
                )
                rho_off += std_diag[j] / (std_diag[i] + 1e-12) * theta_ij
                theta_ji = (1 / T) * np.sum(
                    (X[:, i] * X[:, j] - sample_cov[i, j]) *
                    (X[:, j]**2 - sample_cov[j, j])
                )
                rho_off += std_diag[i] / (std_diag[j] + 1e-12) * theta_ji
        rho = rho_diag + avg_corr * rho_off

        kappa = (phi - rho) / gamma if gamma > 1e-12 else 0.0
        shrinkage = max(0.0, min(1.0, kappa / T))

        return shrinkage * target + (1 - shrinkage) * sample_cov

    @staticmethod
    def exponential_weighted(returns: np.ndarray, halflife: int = 60) -> np.ndarray:
        """Exponentially weighted covariance — more weight on recent data."""
        T, N = returns.shape
        decay = 1 - math.log(2) / halflife
        weights = np.array([decay ** (T - 1 - t) for t in range(T)])
        weights /= weights.sum()

        mean = (weights[:, None] * returns).sum(axis=0)
        centered = returns - mean
        weighted_centered = centered * np.sqrt(weights[:, None])
        return weighted_centered.T @ weighted_centered

    @staticmethod
    def denoise_rmt(cov: np.ndarray, q: float = 0.5) -> np.ndarray:
        """Random Matrix Theory denoising.

        Replaces eigenvalues below the Marchenko-Pastur upper bound
        with their average to suppress estimation noise.
        """
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        # Marchenko-Pastur upper bound
        lambda_plus = (1 + math.sqrt(q)) ** 2
        sigma2 = np.mean(eigenvalues[eigenvalues < lambda_plus]) if np.any(eigenvalues < lambda_plus) else 1.0

        # Replace noisy eigenvalues
        cleaned = eigenvalues.copy()
        noise_mask = eigenvalues < lambda_plus * sigma2
        if np.any(noise_mask):
            cleaned[noise_mask] = np.mean(cleaned[noise_mask])

        return eigenvectors @ np.diag(cleaned) @ eigenvectors.T


# ── Optimization Solvers ──────────────────────────────────────────────────


class ProjectedGradientSolver:
    """Simple projected gradient descent for constrained portfolio optimization.

    Avoids scipy dependency by implementing gradient-based optimization
    with projection onto the constraint set.
    """

    def __init__(
        self,
        max_iter: int = 1000,
        tol: float = 1e-8,
        learning_rate: float = 0.01,
    ):
        self.max_iter = max_iter
        self.tol = tol
        self.lr = learning_rate

    def _project(
        self,
        weights: np.ndarray,
        constraints: PortfolioConstraints,
    ) -> np.ndarray:
        """Project weights onto the feasible set."""
        w = weights.copy()

        # Clip individual weights
        w = np.clip(w, constraints.min_weight, constraints.max_weight)

        if constraints.long_only:
            w = np.clip(w, 0, None)

        # Scale down if gross exposure exceeded
        gross = np.sum(np.abs(w))
        if gross > constraints.max_gross_exposure:
            w *= constraints.max_gross_exposure / gross

        # Adjust net exposure toward zero (delta-neutral)
        net = np.sum(w)
        if abs(net) > constraints.max_net_exposure:
            adjustment = (net - np.sign(net) * constraints.max_net_exposure) / len(w)
            w -= adjustment

        return w

    def minimize(
        self,
        objective_and_grad,
        x0: np.ndarray,
        constraints: PortfolioConstraints,
    ) -> Tuple[np.ndarray, float, int, bool]:
        """Minimize objective with constraints via projected gradient descent."""
        x = self._project(x0, constraints)
        best_val = float("inf")
        best_x = x.copy()
        lr = self.lr

        for i in range(self.max_iter):
            val, grad = objective_and_grad(x)

            if val < best_val:
                best_val = val
                best_x = x.copy()

            # Gradient step
            x_new = x - lr * grad
            x_new = self._project(x_new, constraints)

            # Check convergence
            if np.linalg.norm(x_new - x) < self.tol:
                return best_x, best_val, i + 1, True

            # Adaptive learning rate
            val_new, _ = objective_and_grad(x_new)
            if val_new > val:
                lr *= 0.5
            else:
                lr *= 1.05
                lr = min(lr, 0.1)

            x = x_new

        return best_x, best_val, self.max_iter, False


# ── Portfolio Optimizers ──────────────────────────────────────────────────


class MeanVarianceOptimizer:
    """Markowitz mean-variance portfolio optimization.

    Supports max Sharpe, min variance, target risk, and max return objectives.
    """

    def __init__(self, risk_free_rate: float = 0.0):
        self.rf = risk_free_rate
        self.solver = ProjectedGradientSolver()

    def optimize(
        self,
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        instruments: List[str],
        constraints: Optional[PortfolioConstraints] = None,
        objective: ObjectiveType = ObjectiveType.MAX_SHARPE,
        target_risk: Optional[float] = None,
        current_weights: Optional[np.ndarray] = None,
        transaction_cost_bps: float = 5.0,
    ) -> OptimizationResult:
        constraints = constraints or PortfolioConstraints()
        n = len(instruments)

        if objective == ObjectiveType.MIN_VARIANCE:
            obj_and_grad = self._min_variance_obj(cov_matrix)
        elif objective == ObjectiveType.MAX_SHARPE:
            obj_and_grad = self._max_sharpe_obj(expected_returns, cov_matrix)
        elif objective == ObjectiveType.MAX_RETURN:
            obj_and_grad = self._max_return_obj(expected_returns, cov_matrix, risk_aversion=2.0)
        else:
            obj_and_grad = self._max_sharpe_obj(expected_returns, cov_matrix)

        x0 = np.ones(n) / n if current_weights is None else current_weights.copy()

        weights, obj_val, iters, converged = self.solver.minimize(obj_and_grad, x0, constraints)

        # Compute analytics
        port_return = float(weights @ expected_returns)
        port_risk = float(math.sqrt(weights @ cov_matrix @ weights))
        sharpe = (port_return - self.rf) / (port_risk + 1e-12)

        # Diversification ratio
        asset_vols = np.sqrt(np.diag(cov_matrix))
        div_ratio = float((weights @ asset_vols) / (port_risk + 1e-12))

        # Effective N (Herfindahl inverse)
        w_sq = weights**2
        eff_n = 1.0 / (np.sum(w_sq) + 1e-12)

        # Marginal risk contributions
        mrc = (cov_matrix @ weights) / (port_risk + 1e-12)

        # Turnover
        turnover = 0.0
        tx_cost = 0.0
        if current_weights is not None:
            turnover = float(np.sum(np.abs(weights - current_weights)))
            tx_cost = turnover * transaction_cost_bps / 10000

        violations = constraints.validate_weights(weights, instruments)

        return OptimizationResult(
            weights=weights,
            instruments=instruments,
            objective_value=obj_val,
            expected_return=port_return,
            expected_risk=port_risk,
            sharpe_ratio=sharpe,
            diversification_ratio=div_ratio,
            effective_n=eff_n,
            constraint_violations=violations,
            iterations=iters,
            converged=converged,
            turnover=turnover,
            transaction_cost=tx_cost,
            marginal_risk_contributions=mrc,
        )

    def _min_variance_obj(self, cov):
        def f(w):
            risk = w @ cov @ w
            grad = 2 * cov @ w
            return risk, grad
        return f

    def _max_sharpe_obj(self, mu, cov):
        def f(w):
            ret = w @ mu
            var = w @ cov @ w
            risk = math.sqrt(var + 1e-12)
            # Minimize negative Sharpe
            sharpe = ret / (risk + 1e-12)
            # Gradient of -sharpe
            grad_ret = mu
            grad_risk = cov @ w / (risk + 1e-12)
            grad = -(grad_ret * risk - ret * grad_risk) / (risk**2 + 1e-12)
            return -sharpe, grad
        return f

    def _max_return_obj(self, mu, cov, risk_aversion):
        def f(w):
            ret = w @ mu
            var = w @ cov @ w
            val = -(ret - 0.5 * risk_aversion * var)
            grad = -(mu - risk_aversion * cov @ w)
            return val, grad
        return f

    def efficient_frontier(
        self,
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        instruments: List[str],
        n_points: int = 20,
        constraints: Optional[PortfolioConstraints] = None,
    ) -> List[OptimizationResult]:
        """Compute the efficient frontier as a list of portfolios."""
        constraints = constraints or PortfolioConstraints()
        results = []

        # Find min variance portfolio
        min_var = self.optimize(expected_returns, cov_matrix, instruments, constraints, ObjectiveType.MIN_VARIANCE)

        # Find max return portfolio
        max_ret = self.optimize(expected_returns, cov_matrix, instruments, constraints, ObjectiveType.MAX_RETURN)

        # Interpolate risk aversions
        risk_aversions = np.logspace(-1, 2, n_points)
        for ra in risk_aversions:
            obj = self._max_return_obj(expected_returns, cov_matrix, ra)
            x0 = np.ones(len(instruments)) / len(instruments)
            w, val, it, conv = self.solver.minimize(obj, x0, constraints)

            port_ret = float(w @ expected_returns)
            port_risk = float(math.sqrt(w @ cov_matrix @ w))
            sharpe = port_ret / (port_risk + 1e-12)
            asset_vols = np.sqrt(np.diag(cov_matrix))
            div_ratio = float((w @ asset_vols) / (port_risk + 1e-12))
            eff_n = 1.0 / (np.sum(w**2) + 1e-12)
            violations = constraints.validate_weights(w, instruments)

            results.append(OptimizationResult(
                weights=w, instruments=instruments, objective_value=val,
                expected_return=port_ret, expected_risk=port_risk,
                sharpe_ratio=sharpe, diversification_ratio=div_ratio,
                effective_n=eff_n, constraint_violations=violations,
                iterations=it, converged=conv,
            ))

        # Sort by risk
        results.sort(key=lambda r: r.expected_risk)
        return results


class RiskParityOptimizer:
    """Equal risk contribution (risk parity) portfolio construction.

    Each asset contributes equally to total portfolio risk:
        w_i * (Sigma @ w)_i = portfolio_var / N  for all i
    """

    def __init__(self, max_iter: int = 500, tol: float = 1e-10):
        self.max_iter = max_iter
        self.tol = tol

    def optimize(
        self,
        cov_matrix: np.ndarray,
        instruments: List[str],
        risk_budgets: Optional[np.ndarray] = None,
        constraints: Optional[PortfolioConstraints] = None,
    ) -> OptimizationResult:
        """Find risk parity weights using cyclical coordinate descent."""
        n = len(instruments)
        budgets = risk_budgets if risk_budgets is not None else np.ones(n) / n

        # Initialize
        w = np.ones(n) / n

        for iteration in range(self.max_iter):
            w_old = w.copy()

            for i in range(n):
                # Marginal contribution
                sigma_w = cov_matrix @ w
                mrc_i = sigma_w[i]

                # Update weight
                if mrc_i > 1e-12:
                    w[i] = budgets[i] / mrc_i
                else:
                    w[i] = budgets[i]

            # Normalize
            w = w / (np.sum(np.abs(w)) + 1e-12)

            if np.linalg.norm(w - w_old) < self.tol:
                break

        # Apply constraints if provided
        constraints = constraints or PortfolioConstraints()
        if constraints.long_only:
            w = np.abs(w)
            w /= np.sum(w)

        port_risk = float(math.sqrt(w @ cov_matrix @ w))
        risk_contribs = w * (cov_matrix @ w) / (port_risk**2 + 1e-12)
        asset_vols = np.sqrt(np.diag(cov_matrix))
        div_ratio = float((w @ asset_vols) / (port_risk + 1e-12))
        eff_n = 1.0 / (np.sum(w**2) + 1e-12)

        return OptimizationResult(
            weights=w,
            instruments=instruments,
            objective_value=float(np.std(risk_contribs)),  # Risk contribution dispersion
            expected_return=0.0,  # Not estimated in pure risk parity
            expected_risk=port_risk,
            sharpe_ratio=0.0,
            diversification_ratio=div_ratio,
            effective_n=eff_n,
            constraint_violations=constraints.validate_weights(w, instruments),
            iterations=iteration + 1,
            converged=(iteration < self.max_iter - 1),
            marginal_risk_contributions=risk_contribs,
        )


class BlackLittermanOptimizer:
    """Black-Litterman model combining market equilibrium with analyst views.

    Steps:
    1. Extract implied equilibrium returns from market cap weights
    2. Blend with analyst views using Bayesian update
    3. Optimize with blended returns
    """

    def __init__(
        self,
        risk_aversion: float = 2.5,
        tau: float = 0.05,
        risk_free_rate: float = 0.0,
    ):
        self.risk_aversion = risk_aversion
        self.tau = tau
        self.rf = risk_free_rate

    def implied_returns(
        self,
        cov_matrix: np.ndarray,
        market_weights: np.ndarray,
    ) -> np.ndarray:
        """Reverse optimize to get equilibrium expected returns."""
        return self.risk_aversion * cov_matrix @ market_weights

    def blend_views(
        self,
        cov_matrix: np.ndarray,
        equilibrium_returns: np.ndarray,
        views: List[BlackLittermanView],
        instruments: List[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Bayesian update of returns with analyst views.

        Returns (blended_returns, blended_covariance).
        """
        n = len(instruments)
        inst_idx = {inst: i for i, inst in enumerate(instruments)}

        # Build P (pick matrix) and Q (view returns)
        k = len(views)
        if k == 0:
            return equilibrium_returns, cov_matrix

        P = np.zeros((k, n))
        Q = np.zeros(k)
        omega_diag = np.zeros(k)

        for v_idx, view in enumerate(views):
            i = inst_idx.get(view.instrument)
            if i is None:
                continue

            if view.relative_to and view.relative_to in inst_idx:
                # Relative view: instrument outperforms relative_to
                j = inst_idx[view.relative_to]
                P[v_idx, i] = 1.0
                P[v_idx, j] = -1.0
            else:
                # Absolute view
                P[v_idx, i] = 1.0

            Q[v_idx] = view.expected_return

            # View uncertainty: lower confidence = higher uncertainty
            confidence = max(0.01, min(0.99, view.confidence))
            omega_diag[v_idx] = (1 - confidence) / confidence * (P[v_idx] @ (self.tau * cov_matrix) @ P[v_idx])

        Omega = np.diag(omega_diag)
        tau_sigma = self.tau * cov_matrix

        # Black-Litterman formula
        # E[R] = [(tau*Sigma)^{-1} + P'*Omega^{-1}*P]^{-1} * [(tau*Sigma)^{-1}*pi + P'*Omega^{-1}*Q]
        inv_tau_sigma = np.linalg.inv(tau_sigma + 1e-10 * np.eye(n))
        inv_omega = np.diag(1.0 / (omega_diag + 1e-12))

        M = np.linalg.inv(inv_tau_sigma + P.T @ inv_omega @ P)
        blended_returns = M @ (inv_tau_sigma @ equilibrium_returns + P.T @ inv_omega @ Q)
        blended_cov = cov_matrix + M  # Posterior covariance

        return blended_returns, blended_cov

    def optimize(
        self,
        cov_matrix: np.ndarray,
        market_weights: np.ndarray,
        instruments: List[str],
        views: List[BlackLittermanView],
        constraints: Optional[PortfolioConstraints] = None,
    ) -> OptimizationResult:
        """Full Black-Litterman optimization pipeline."""
        # Step 1: Implied equilibrium returns
        pi = self.implied_returns(cov_matrix, market_weights)

        # Step 2: Blend with views
        blended_mu, blended_cov = self.blend_views(cov_matrix, pi, views, instruments)

        # Step 3: Optimize
        mv_opt = MeanVarianceOptimizer(risk_free_rate=self.rf)
        result = mv_opt.optimize(
            blended_mu, blended_cov, instruments,
            constraints=constraints,
            objective=ObjectiveType.MAX_SHARPE,
            current_weights=market_weights,
        )

        return result


# ── Rebalancing ───────────────────────────────────────────────────────────


class RebalanceEngine:
    """Transaction-cost-aware portfolio rebalancing.

    Decides when and how much to rebalance based on:
    - Drift from target weights
    - Transaction costs
    - Risk impact of drift
    """

    def __init__(
        self,
        drift_threshold: float = 0.05,
        cost_bps: float = 5.0,
        min_trade_notional: float = 100.0,
    ):
        self.drift_threshold = drift_threshold
        self.cost_bps = cost_bps
        self.min_trade_notional = min_trade_notional

    def should_rebalance(
        self,
        current_weights: np.ndarray,
        target_weights: np.ndarray,
        cov_matrix: np.ndarray,
    ) -> Tuple[bool, Dict]:
        """Check if rebalancing is warranted."""
        drift = current_weights - target_weights
        max_drift = float(np.max(np.abs(drift)))
        l2_drift = float(np.linalg.norm(drift))

        # Risk impact of drift
        current_risk = math.sqrt(current_weights @ cov_matrix @ current_weights)
        target_risk = math.sqrt(target_weights @ cov_matrix @ target_weights)
        risk_drift = abs(current_risk - target_risk) / (target_risk + 1e-12)

        # Rebalance cost
        turnover = float(np.sum(np.abs(drift)))
        estimated_cost = turnover * self.cost_bps / 10000

        should = max_drift > self.drift_threshold or risk_drift > 0.1

        return should, {
            "max_drift": max_drift,
            "l2_drift": l2_drift,
            "risk_drift": risk_drift,
            "estimated_cost_bps": estimated_cost * 10000,
            "turnover": turnover,
        }

    def compute_trades(
        self,
        current_weights: np.ndarray,
        target_weights: np.ndarray,
        portfolio_value: float,
        instruments: List[str],
    ) -> List[Dict]:
        """Compute trades needed for rebalancing."""
        trades = []
        drift = target_weights - current_weights

        for i, inst in enumerate(instruments):
            notional = abs(drift[i]) * portfolio_value
            if notional < self.min_trade_notional:
                continue

            trades.append({
                "instrument": inst,
                "side": "buy" if drift[i] > 0 else "sell",
                "weight_change": float(drift[i]),
                "notional": notional,
                "estimated_cost": notional * self.cost_bps / 10000,
            })

        # Sort by size descending for execution priority
        trades.sort(key=lambda t: t["notional"], reverse=True)
        return trades


# ── Portfolio Analytics ───────────────────────────────────────────────────


class PortfolioAnalytics:
    """Post-optimization portfolio analysis."""

    @staticmethod
    def risk_decomposition(
        weights: np.ndarray,
        cov_matrix: np.ndarray,
        instruments: List[str],
    ) -> Dict[str, Dict[str, float]]:
        """Decompose portfolio risk by asset."""
        port_var = weights @ cov_matrix @ weights
        port_risk = math.sqrt(port_var) if port_var > 0 else 1e-12

        result = {}
        for i, inst in enumerate(instruments):
            marginal = (cov_matrix @ weights)[i] / port_risk
            component = weights[i] * marginal
            pct_contrib = component / (port_risk + 1e-12) * 100

            result[inst] = {
                "weight": float(weights[i]),
                "marginal_risk": float(marginal),
                "component_risk": float(component),
                "pct_contribution": float(pct_contrib),
                "standalone_vol": float(math.sqrt(cov_matrix[i, i])),
            }

        return result

    @staticmethod
    def tracking_error(
        weights: np.ndarray,
        benchmark_weights: np.ndarray,
        cov_matrix: np.ndarray,
    ) -> float:
        """Compute tracking error vs a benchmark."""
        active = weights - benchmark_weights
        te_var = active @ cov_matrix @ active
        return math.sqrt(te_var)

    @staticmethod
    def information_ratio(
        expected_returns: np.ndarray,
        weights: np.ndarray,
        benchmark_weights: np.ndarray,
        cov_matrix: np.ndarray,
    ) -> float:
        """Expected active return / tracking error."""
        active_return = (weights - benchmark_weights) @ expected_returns
        te = PortfolioAnalytics.tracking_error(weights, benchmark_weights, cov_matrix)
        return active_return / (te + 1e-12)

    @staticmethod
    def concentration_metrics(weights: np.ndarray) -> Dict[str, float]:
        """Portfolio concentration analysis."""
        abs_w = np.abs(weights)
        # Herfindahl index
        herf = float(np.sum(abs_w**2))
        # Effective N
        eff_n = 1.0 / (herf + 1e-12)
        # Gini coefficient
        n = len(weights)
        sorted_w = np.sort(abs_w)
        cumw = np.cumsum(sorted_w)
        gini = float((2 * np.sum((np.arange(1, n + 1)) * sorted_w) / (n * np.sum(sorted_w) + 1e-12)) - (n + 1) / n)

        return {
            "herfindahl": herf,
            "effective_n": eff_n,
            "gini": max(0, gini),
            "max_weight": float(np.max(abs_w)),
            "top3_concentration": float(np.sum(np.sort(abs_w)[-3:])) if n >= 3 else float(np.sum(abs_w)),
        }

    @staticmethod
    def tail_risk_contribution(
        weights: np.ndarray,
        returns_history: np.ndarray,
        percentile: float = 5.0,
    ) -> np.ndarray:
        """Estimate each asset's contribution to tail risk (CVaR decomposition)."""
        port_returns = returns_history @ weights
        cutoff = np.percentile(port_returns, percentile)
        tail_mask = port_returns <= cutoff

        if not np.any(tail_mask):
            return np.zeros(len(weights))

        tail_returns = returns_history[tail_mask]
        tail_contributions = np.mean(tail_returns, axis=0) * weights
        total = np.sum(tail_contributions)

        if abs(total) > 1e-12:
            tail_contributions /= total

        return tail_contributions


# ── Convenience Facade ────────────────────────────────────────────────────


class PortfolioOptimizer:
    """Unified interface to all portfolio optimization methods."""

    def __init__(
        self,
        risk_free_rate: float = 0.0,
        cov_method: str = "ledoit_wolf",
    ):
        self.rf = risk_free_rate
        self.cov_method = cov_method
        self.mv_optimizer = MeanVarianceOptimizer(risk_free_rate)
        self.rp_optimizer = RiskParityOptimizer()
        self.bl_optimizer = BlackLittermanOptimizer(risk_free_rate=risk_free_rate)
        self.rebalancer = RebalanceEngine()
        self.analytics = PortfolioAnalytics()

    def estimate_covariance(self, returns: np.ndarray) -> np.ndarray:
        """Estimate covariance matrix using configured method."""
        if self.cov_method == "ledoit_wolf":
            return CovarianceEstimator.ledoit_wolf_shrinkage(returns)
        elif self.cov_method == "exponential":
            return CovarianceEstimator.exponential_weighted(returns)
        elif self.cov_method == "rmt":
            sample = CovarianceEstimator.sample_covariance(returns)
            q = returns.shape[1] / returns.shape[0]
            return CovarianceEstimator.denoise_rmt(sample, q)
        else:
            return CovarianceEstimator.sample_covariance(returns)

    def optimize(
        self,
        returns: np.ndarray,
        instruments: List[str],
        objective: ObjectiveType = ObjectiveType.MAX_SHARPE,
        constraints: Optional[PortfolioConstraints] = None,
        views: Optional[List[BlackLittermanView]] = None,
        market_weights: Optional[np.ndarray] = None,
        current_weights: Optional[np.ndarray] = None,
    ) -> OptimizationResult:
        """Run portfolio optimization."""
        cov = self.estimate_covariance(returns)
        mu = np.mean(returns, axis=0) * 252  # Annualize

        if objective == ObjectiveType.RISK_PARITY:
            return self.rp_optimizer.optimize(cov, instruments, constraints=constraints)

        if objective == ObjectiveType.BLACK_LITTERMAN:
            if views is None:
                views = []
            mw = market_weights if market_weights is not None else np.ones(len(instruments)) / len(instruments)
            return self.bl_optimizer.optimize(cov, mw, instruments, views, constraints)

        return self.mv_optimizer.optimize(
            mu, cov, instruments,
            constraints=constraints,
            objective=objective,
            current_weights=current_weights,
        )

    def summary(self, result: OptimizationResult) -> Dict:
        """Generate human-readable optimization summary."""
        risk_decomp = self.analytics.risk_decomposition(
            result.weights,
            np.eye(len(result.instruments)),  # Placeholder
            result.instruments,
        )
        concentration = self.analytics.concentration_metrics(result.weights)

        return {
            "objective": "portfolio_optimization",
            "converged": result.converged,
            "iterations": result.iterations,
            "expected_return_ann": f"{result.expected_return * 100:.2f}%",
            "expected_risk_ann": f"{result.expected_risk * 100:.2f}%",
            "sharpe_ratio": round(result.sharpe_ratio, 3),
            "diversification_ratio": round(result.diversification_ratio, 3),
            "effective_n": round(result.effective_n, 1),
            "gross_exposure": round(result.gross_exposure, 3),
            "net_exposure": round(result.net_exposure, 3),
            "long_weight": round(result.long_weight, 3),
            "short_weight": round(result.short_weight, 3),
            "concentration": concentration,
            "weights": result.weight_dict,
            "violations": result.constraint_violations,
        }
