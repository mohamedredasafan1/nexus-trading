"""Statistical factor models — PCA factors, cross-sectional factors, and risk decomposition.

Provides factor-based analysis for the NEXUS trading universe:
  - PCA-based statistical factors from return covariance
  - Cross-sectional factors: momentum, volatility, value, liquidity
  - Factor exposure (beta) estimation with rolling windows
  - Factor return attribution
  - Factor risk decomposition (systematic vs idiosyncratic)
  - Factor-neutral portfolio construction support
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ── Data Structures ───────────────────────────────────────────────────────


class FactorType(str, Enum):
    STATISTICAL = "statistical"  # PCA-derived
    MOMENTUM = "momentum"
    VOLATILITY = "volatility"
    VALUE = "value"
    LIQUIDITY = "liquidity"
    SIZE = "size"
    MEAN_REVERSION = "mean_reversion"
    FUNDING = "funding"
    CUSTOM = "custom"


@dataclass
class Factor:
    """A single factor with loadings and returns."""

    name: str
    factor_type: FactorType
    loadings: np.ndarray  # N instruments
    returns: np.ndarray  # T observations
    description: str = ""
    explained_variance: float = 0.0

    @property
    def sharpe(self) -> float:
        if len(self.returns) < 2:
            return 0.0
        mu = np.mean(self.returns) * 252
        sigma = np.std(self.returns) * math.sqrt(252)
        return mu / (sigma + 1e-12)

    @property
    def annualized_return(self) -> float:
        return float(np.mean(self.returns) * 252) if len(self.returns) > 0 else 0.0

    @property
    def annualized_vol(self) -> float:
        return float(np.std(self.returns) * math.sqrt(252)) if len(self.returns) > 1 else 0.0


@dataclass
class FactorExposure:
    """Factor exposure (beta) for a single instrument."""

    instrument: str
    exposures: Dict[str, float]  # factor_name -> beta
    r_squared: float = 0.0
    specific_risk: float = 0.0  # Idiosyncratic volatility

    @property
    def systematic_risk(self) -> float:
        return 1.0 - self.specific_risk**2 if self.specific_risk < 1 else 0.0


@dataclass
class FactorRiskDecomposition:
    """Decomposition of portfolio risk into factor contributions."""

    total_risk: float
    systematic_risk: float
    idiosyncratic_risk: float
    factor_contributions: Dict[str, float]  # factor_name -> risk contribution
    factor_marginal: Dict[str, float]  # factor_name -> marginal contribution
    r_squared: float


@dataclass
class FactorAttribution:
    """Performance attribution to factors."""

    total_return: float
    factor_returns: Dict[str, float]
    alpha: float  # Unexplained return
    r_squared: float
    period_days: int


# ── PCA Factor Extractor ─────────────────────────────────────────────────


class PCAFactorExtractor:
    """Extract statistical factors via Principal Component Analysis.

    Decomposes the return covariance matrix to find latent risk factors
    that explain the cross-section of returns.
    """

    def __init__(self, n_factors: int = 5, min_variance_explained: float = 0.9):
        self.n_factors = n_factors
        self.min_var_explained = min_variance_explained
        self._eigenvalues: Optional[np.ndarray] = None
        self._eigenvectors: Optional[np.ndarray] = None
        self._mean_returns: Optional[np.ndarray] = None
        self._fitted = False

    def fit(self, returns: np.ndarray) -> List[Factor]:
        """Extract PCA factors from return matrix.

        Args:
            returns: T x N matrix of returns (T timesteps, N instruments)

        Returns:
            List of Factor objects ordered by explained variance.
        """
        T, N = returns.shape
        self._mean_returns = np.mean(returns, axis=0)
        centered = returns - self._mean_returns

        # Covariance matrix
        cov = np.cov(centered, rowvar=False, ddof=1)

        # Eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(cov)

        # Sort descending
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        self._eigenvalues = eigenvalues
        self._eigenvectors = eigenvectors
        self._fitted = True

        # Determine number of factors
        total_var = np.sum(eigenvalues)
        cumulative = np.cumsum(eigenvalues) / total_var

        n_factors = min(self.n_factors, N)
        for i, cum_var in enumerate(cumulative):
            if cum_var >= self.min_var_explained:
                n_factors = min(n_factors, i + 1)
                break

        # Build factor objects
        factors = []
        for i in range(n_factors):
            loadings = eigenvectors[:, i]
            factor_returns = centered @ loadings

            # Normalize factor to unit variance
            fstd = np.std(factor_returns)
            if fstd > 1e-10:
                loadings = loadings / fstd
                factor_returns = factor_returns / fstd

            factors.append(Factor(
                name=f"PC{i + 1}",
                factor_type=FactorType.STATISTICAL,
                loadings=loadings,
                returns=factor_returns,
                description=f"Principal Component {i + 1}",
                explained_variance=float(eigenvalues[i] / total_var),
            ))

        return factors

    def scree_plot_data(self) -> Dict[str, Any]:
        """Data for scree plot (eigenvalue analysis)."""
        if self._eigenvalues is None:
            return {}
        total = np.sum(self._eigenvalues)
        individual = self._eigenvalues / total
        cumulative = np.cumsum(individual)
        return {
            "eigenvalues": self._eigenvalues.tolist(),
            "variance_explained": individual.tolist(),
            "cumulative_variance": cumulative.tolist(),
            "n_significant": int(np.sum(self._eigenvalues > np.mean(self._eigenvalues))),
        }

    def project(self, returns: np.ndarray, n_factors: Optional[int] = None) -> np.ndarray:
        """Project returns onto factor space."""
        if not self._fitted:
            raise ValueError("Must fit before projecting")
        n = n_factors or self.n_factors
        centered = returns - self._mean_returns
        return centered @ self._eigenvectors[:, :n]


# ── Cross-Sectional Factor Builder ────────────────────────────────────────


class CrossSectionalFactors:
    """Build cross-sectional factors from price and volume data.

    Standard crypto factors adapted for delta-neutral trading:
    - Momentum: recent return (various lookbacks)
    - Volatility: realized volatility
    - Mean reversion: deviation from rolling mean
    - Liquidity: volume-based factor
    - Funding: funding rate factor (specific to perps)
    """

    def __init__(self):
        self._factor_configs: Dict[str, Dict] = {
            "momentum_5d": {"type": FactorType.MOMENTUM, "window": 5},
            "momentum_20d": {"type": FactorType.MOMENTUM, "window": 20},
            "momentum_60d": {"type": FactorType.MOMENTUM, "window": 60},
            "volatility_20d": {"type": FactorType.VOLATILITY, "window": 20},
            "mean_reversion_10d": {"type": FactorType.MEAN_REVERSION, "window": 10},
            "mean_reversion_30d": {"type": FactorType.MEAN_REVERSION, "window": 30},
            "liquidity": {"type": FactorType.LIQUIDITY, "window": 20},
        }

    def compute_momentum(self, prices: np.ndarray, window: int) -> np.ndarray:
        """Cross-sectional momentum factor.

        For each date: rank instruments by return over [window] days,
        then standardize to zero-mean, unit-variance cross-sectionally.
        """
        T, N = prices.shape
        factor = np.zeros((T, N))

        for t in range(window, T):
            returns = prices[t] / prices[t - window] - 1
            # Cross-sectional standardize
            mean = np.mean(returns)
            std = np.std(returns)
            if std > 1e-10:
                factor[t] = (returns - mean) / std
            else:
                factor[t] = 0.0

        return factor

    def compute_volatility(self, prices: np.ndarray, window: int) -> np.ndarray:
        """Cross-sectional volatility factor (inverse — low vol preferred)."""
        T, N = prices.shape
        log_returns = np.diff(np.log(prices), axis=0)
        factor = np.zeros((T, N))

        for t in range(window, T - 1):
            vols = np.std(log_returns[t - window:t], axis=0) * math.sqrt(252)
            mean_vol = np.mean(vols)
            std_vol = np.std(vols)
            if std_vol > 1e-10:
                # Negative: low vol = high score
                factor[t + 1] = -(vols - mean_vol) / std_vol
            else:
                factor[t + 1] = 0.0

        return factor

    def compute_mean_reversion(self, prices: np.ndarray, window: int) -> np.ndarray:
        """Mean reversion factor — deviation from rolling mean."""
        T, N = prices.shape
        factor = np.zeros((T, N))

        for t in range(window, T):
            rolling_mean = np.mean(prices[t - window:t], axis=0)
            deviation = (prices[t] - rolling_mean) / (rolling_mean + 1e-10)
            # Cross-sectional standardize
            mean_dev = np.mean(deviation)
            std_dev = np.std(deviation)
            if std_dev > 1e-10:
                # Negative: oversold = high score (expect reversion)
                factor[t] = -(deviation - mean_dev) / std_dev

        return factor

    def compute_liquidity(self, volumes: np.ndarray, window: int) -> np.ndarray:
        """Liquidity factor — rolling average volume rank."""
        T, N = volumes.shape
        factor = np.zeros((T, N))

        for t in range(window, T):
            avg_vol = np.mean(volumes[t - window:t], axis=0)
            mean_v = np.mean(avg_vol)
            std_v = np.std(avg_vol)
            if std_v > 1e-10:
                factor[t] = (avg_vol - mean_v) / std_v

        return factor

    def build_all(
        self,
        prices: np.ndarray,
        instruments: List[str],
        volumes: Optional[np.ndarray] = None,
    ) -> List[Factor]:
        """Build all cross-sectional factors."""
        T, N = prices.shape
        factors = []

        # Momentum factors
        for window in [5, 20, 60]:
            if T > window + 1:
                f_data = self.compute_momentum(prices, window)
                # Factor return: long top quintile, short bottom quintile
                factor_returns = self._long_short_return(f_data, prices)
                factors.append(Factor(
                    name=f"momentum_{window}d",
                    factor_type=FactorType.MOMENTUM,
                    loadings=f_data[-1] if len(f_data) > 0 else np.zeros(N),
                    returns=factor_returns,
                    description=f"{window}-day cross-sectional momentum",
                ))

        # Volatility factor
        if T > 22:
            f_data = self.compute_volatility(prices, 20)
            factor_returns = self._long_short_return(f_data, prices)
            factors.append(Factor(
                name="volatility_20d",
                factor_type=FactorType.VOLATILITY,
                loadings=f_data[-1] if len(f_data) > 0 else np.zeros(N),
                returns=factor_returns,
                description="20-day inverse volatility factor",
            ))

        # Mean reversion factors
        for window in [10, 30]:
            if T > window + 1:
                f_data = self.compute_mean_reversion(prices, window)
                factor_returns = self._long_short_return(f_data, prices)
                factors.append(Factor(
                    name=f"mean_reversion_{window}d",
                    factor_type=FactorType.MEAN_REVERSION,
                    loadings=f_data[-1] if len(f_data) > 0 else np.zeros(N),
                    returns=factor_returns,
                    description=f"{window}-day mean reversion factor",
                ))

        # Liquidity factor
        if volumes is not None and T > 22:
            f_data = self.compute_liquidity(volumes, 20)
            factor_returns = self._long_short_return(f_data, prices)
            factors.append(Factor(
                name="liquidity",
                factor_type=FactorType.LIQUIDITY,
                loadings=f_data[-1] if len(f_data) > 0 else np.zeros(N),
                returns=factor_returns,
                description="20-day rolling liquidity factor",
            ))

        return factors

    def _long_short_return(self, factor_scores: np.ndarray, prices: np.ndarray) -> np.ndarray:
        """Compute long-short factor portfolio returns.

        Long top quintile, short bottom quintile, equal-weighted.
        """
        T, N = prices.shape
        log_returns = np.diff(np.log(prices), axis=0)
        factor_returns = np.zeros(T - 1)

        for t in range(1, T - 1):
            scores = factor_scores[t]
            if np.all(scores == 0):
                continue

            # Top and bottom quintile
            quintile = max(1, N // 5)
            ranked = np.argsort(scores)
            long_idx = ranked[-quintile:]
            short_idx = ranked[:quintile]

            long_ret = np.mean(log_returns[t, long_idx])
            short_ret = np.mean(log_returns[t, short_idx])
            factor_returns[t] = long_ret - short_ret

        return factor_returns


# ── Factor Exposure Estimator ─────────────────────────────────────────────


class FactorExposureEstimator:
    """Estimate factor exposures (betas) via rolling regression."""

    def __init__(self, window: int = 60):
        self.window = window

    def estimate(
        self,
        instrument_returns: np.ndarray,
        factor_returns: np.ndarray,
        factor_names: List[str],
        instrument: str = "",
    ) -> FactorExposure:
        """Estimate factor betas via OLS regression.

        instrument_returns: T-length array
        factor_returns: T x K matrix
        """
        T = len(instrument_returns)
        if factor_returns.ndim == 1:
            factor_returns = factor_returns.reshape(-1, 1)

        # Use recent window
        t_start = max(0, T - self.window)
        y = instrument_returns[t_start:]
        X = factor_returns[t_start:]

        # Add intercept
        X_with_intercept = np.column_stack([np.ones(len(y)), X])

        # OLS: beta = (X'X)^{-1} X'y
        try:
            XtX = X_with_intercept.T @ X_with_intercept
            XtX_inv = np.linalg.inv(XtX + 1e-10 * np.eye(XtX.shape[0]))
            betas = XtX_inv @ X_with_intercept.T @ y
        except np.linalg.LinAlgError:
            betas = np.zeros(len(factor_names) + 1)

        # R-squared
        y_hat = X_with_intercept @ betas
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - ss_res / (ss_tot + 1e-12) if ss_tot > 1e-12 else 0.0

        # Specific risk (idiosyncratic vol)
        residuals = y - y_hat
        specific_risk = float(np.std(residuals) * math.sqrt(252))

        exposures = {name: float(betas[i + 1]) for i, name in enumerate(factor_names)}

        return FactorExposure(
            instrument=instrument,
            exposures=exposures,
            r_squared=max(0, r_squared),
            specific_risk=specific_risk,
        )

    def rolling_betas(
        self,
        instrument_returns: np.ndarray,
        factor_returns: np.ndarray,
        factor_names: List[str],
    ) -> Dict[str, np.ndarray]:
        """Compute rolling factor betas."""
        T = len(instrument_returns)
        if factor_returns.ndim == 1:
            factor_returns = factor_returns.reshape(-1, 1)

        K = len(factor_names)
        betas = {name: np.full(T, np.nan) for name in factor_names}

        for t in range(self.window, T):
            y = instrument_returns[t - self.window:t]
            X = factor_returns[t - self.window:t]
            X_int = np.column_stack([np.ones(self.window), X])

            try:
                XtX_inv = np.linalg.inv(X_int.T @ X_int + 1e-10 * np.eye(K + 1))
                b = XtX_inv @ X_int.T @ y
                for i, name in enumerate(factor_names):
                    betas[name][t] = b[i + 1]
            except np.linalg.LinAlgError:
                pass

        return betas


# ── Factor Risk Decomposer ───────────────────────────────────────────────


class FactorRiskDecomposer:
    """Decompose portfolio risk into factor and idiosyncratic components."""

    def decompose(
        self,
        weights: np.ndarray,
        factor_loadings: np.ndarray,  # N x K
        factor_cov: np.ndarray,  # K x K
        specific_risks: np.ndarray,  # N (idiosyncratic vols)
        factor_names: List[str],
    ) -> FactorRiskDecomposition:
        """Full risk decomposition.

        Args:
            weights: N portfolio weights
            factor_loadings: N x K matrix of factor exposures
            factor_cov: K x K factor return covariance
            specific_risks: N idiosyncratic volatilities
            factor_names: K factor names
        """
        N = len(weights)
        K = len(factor_names)

        # Portfolio factor exposure
        port_factor_exp = weights @ factor_loadings  # K-vector

        # Systematic variance
        systematic_var = port_factor_exp @ factor_cov @ port_factor_exp

        # Idiosyncratic variance
        idio_var = np.sum((weights * specific_risks) ** 2)

        # Total variance
        total_var = systematic_var + idio_var
        total_risk = math.sqrt(total_var) if total_var > 0 else 1e-12

        systematic_risk = math.sqrt(systematic_var) if systematic_var > 0 else 0.0
        idiosyncratic_risk = math.sqrt(idio_var) if idio_var > 0 else 0.0

        # Factor contributions
        factor_contributions = {}
        factor_marginal = {}
        for k, name in enumerate(factor_names):
            # Marginal contribution of factor k
            mc = port_factor_exp[k] * (factor_cov[k] @ port_factor_exp) / (total_risk + 1e-12)
            factor_marginal[name] = float(mc)
            # Component contribution
            factor_contributions[name] = float(port_factor_exp[k] * mc)

        r_squared = systematic_var / (total_var + 1e-12)

        return FactorRiskDecomposition(
            total_risk=float(total_risk),
            systematic_risk=float(systematic_risk),
            idiosyncratic_risk=float(idiosyncratic_risk),
            factor_contributions=factor_contributions,
            factor_marginal=factor_marginal,
            r_squared=float(r_squared),
        )


# ── Factor Model Facade ──────────────────────────────────────────────────


class FactorModel:
    """Unified interface for factor analysis in NEXUS.

    Combines PCA extraction, cross-sectional factors, exposure estimation,
    and risk decomposition into a single pipeline.
    """

    def __init__(
        self,
        n_statistical_factors: int = 3,
        exposure_window: int = 60,
    ):
        self.pca_extractor = PCAFactorExtractor(n_factors=n_statistical_factors)
        self.cs_factors = CrossSectionalFactors()
        self.exposure_estimator = FactorExposureEstimator(window=exposure_window)
        self.risk_decomposer = FactorRiskDecomposer()

        self._factors: List[Factor] = []
        self._instruments: List[str] = []
        self._fitted = False

    def fit(
        self,
        prices: np.ndarray,
        instruments: List[str],
        volumes: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Fit factor model on historical data.

        Args:
            prices: T x N price matrix
            instruments: N instrument names
            volumes: Optional T x N volume matrix
        """
        self._instruments = instruments
        T, N = prices.shape

        # Compute returns
        returns = np.diff(np.log(prices), axis=0)

        # Statistical factors (PCA)
        pca_factors = self.pca_extractor.fit(returns)

        # Cross-sectional factors
        cs_factors = self.cs_factors.build_all(prices, instruments, volumes)

        self._factors = pca_factors + cs_factors
        self._fitted = True

        return {
            "n_statistical_factors": len(pca_factors),
            "n_cross_sectional_factors": len(cs_factors),
            "total_factors": len(self._factors),
            "pca_variance_explained": [f.explained_variance for f in pca_factors],
            "factor_sharpes": {f.name: round(f.sharpe, 3) for f in self._factors},
            "scree": self.pca_extractor.scree_plot_data(),
        }

    def get_exposures(
        self,
        instrument: str,
        returns: np.ndarray,
    ) -> FactorExposure:
        """Get factor exposures for a single instrument."""
        if not self._factors:
            return FactorExposure(instrument=instrument, exposures={})

        # Stack factor returns
        min_len = min(len(f.returns) for f in self._factors)
        min_len = min(min_len, len(returns))

        factor_returns = np.column_stack([f.returns[-min_len:] for f in self._factors])
        factor_names = [f.name for f in self._factors]

        return self.exposure_estimator.estimate(
            returns[-min_len:], factor_returns, factor_names, instrument,
        )

    def decompose_risk(
        self,
        weights: np.ndarray,
        returns: np.ndarray,
    ) -> FactorRiskDecomposition:
        """Decompose portfolio risk into factor components."""
        if not self._factors:
            return FactorRiskDecomposition(
                total_risk=0, systematic_risk=0, idiosyncratic_risk=0,
                factor_contributions={}, factor_marginal={}, r_squared=0,
            )

        N = len(weights)
        K = len(self._factors)

        # Estimate exposures for each instrument
        min_len = min(len(f.returns) for f in self._factors)
        min_len = min(min_len, returns.shape[0])

        factor_returns_matrix = np.column_stack([f.returns[-min_len:] for f in self._factors])
        factor_names = [f.name for f in self._factors]

        # Build loading matrix: N x K
        loadings = np.zeros((N, K))
        specific_risks = np.zeros(N)

        for i in range(N):
            exposure = self.exposure_estimator.estimate(
                returns[-min_len:, i],
                factor_returns_matrix,
                factor_names,
            )
            for k, name in enumerate(factor_names):
                loadings[i, k] = exposure.exposures.get(name, 0.0)
            specific_risks[i] = exposure.specific_risk

        # Factor covariance
        factor_cov = np.cov(factor_returns_matrix, rowvar=False, ddof=1)

        return self.risk_decomposer.decompose(
            weights, loadings, factor_cov, specific_risks, factor_names,
        )

    def attribute_returns(
        self,
        portfolio_returns: np.ndarray,
        weights: np.ndarray,
        returns: np.ndarray,
    ) -> FactorAttribution:
        """Attribute portfolio returns to factor exposures."""
        if not self._factors:
            return FactorAttribution(
                total_return=float(np.sum(portfolio_returns)),
                factor_returns={}, alpha=float(np.sum(portfolio_returns)),
                r_squared=0, period_days=len(portfolio_returns),
            )

        min_len = min(len(f.returns) for f in self._factors)
        min_len = min(min_len, len(portfolio_returns))

        factor_returns_matrix = np.column_stack([f.returns[-min_len:] for f in self._factors])
        factor_names = [f.name for f in self._factors]

        # Regress portfolio returns on factor returns
        y = portfolio_returns[-min_len:]
        X = np.column_stack([np.ones(min_len), factor_returns_matrix])

        try:
            XtX_inv = np.linalg.inv(X.T @ X + 1e-10 * np.eye(X.shape[1]))
            betas = XtX_inv @ X.T @ y
        except np.linalg.LinAlgError:
            betas = np.zeros(len(factor_names) + 1)

        # Attribution
        total_return = float(np.sum(y))
        factor_attributed = {}
        for k, name in enumerate(factor_names):
            factor_attributed[name] = float(betas[k + 1] * np.sum(factor_returns_matrix[:, k]))

        alpha = total_return - sum(factor_attributed.values())

        # R-squared
        y_hat = X @ betas
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - ss_res / (ss_tot + 1e-12) if ss_tot > 1e-12 else 0.0

        return FactorAttribution(
            total_return=total_return,
            factor_returns=factor_attributed,
            alpha=alpha,
            r_squared=max(0, r_squared),
            period_days=min_len,
        )

    @property
    def factors(self) -> List[Factor]:
        return self._factors

    def summary(self) -> Dict[str, Any]:
        """Factor model summary."""
        if not self._fitted:
            return {"fitted": False}

        return {
            "fitted": True,
            "n_factors": len(self._factors),
            "factors": [
                {
                    "name": f.name,
                    "type": f.factor_type.value,
                    "sharpe": round(f.sharpe, 3),
                    "ann_return": f"{f.annualized_return * 100:.2f}%",
                    "ann_vol": f"{f.annualized_vol * 100:.2f}%",
                    "explained_variance": round(f.explained_variance, 4) if f.explained_variance > 0 else None,
                }
                for f in self._factors
            ],
        }
