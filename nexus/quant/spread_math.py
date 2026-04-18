"""Spread mathematics — z-scores, half-life, Hurst exponent, variance ratio tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class SpreadStatistics:
    """Comprehensive statistics for a spread series."""
    mean: float = 0.0
    std: float = 0.0
    z_score: float = 0.0
    half_life: float = 0.0
    hurst_exponent: float = 0.5
    variance_ratio: float = 1.0            # VR(q) test
    adf_pvalue: float = 1.0
    is_mean_reverting: bool = False
    skewness: float = 0.0
    kurtosis: float = 0.0
    min_val: float = 0.0
    max_val: float = 0.0
    current: float = 0.0
    lookback: int = 60

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": round(self.mean, 6),
            "std": round(self.std, 6),
            "z_score": round(self.z_score, 4),
            "half_life": round(self.half_life, 2),
            "hurst_exponent": round(self.hurst_exponent, 4),
            "variance_ratio": round(self.variance_ratio, 4),
            "is_mean_reverting": self.is_mean_reverting,
            "skewness": round(self.skewness, 4),
            "kurtosis": round(self.kurtosis, 4),
        }


def compute_z_score(
    spread: pd.Series | np.ndarray,
    lookback: int = 60,
) -> np.ndarray:
    """Rolling z-score of spread series."""
    s = pd.Series(spread) if isinstance(spread, np.ndarray) else spread
    rolling_mean = s.rolling(lookback, min_periods=max(1, lookback // 2)).mean()
    rolling_std = s.rolling(lookback, min_periods=max(1, lookback // 2)).std()
    z = (s - rolling_mean) / (rolling_std + 1e-12)
    return z.to_numpy(dtype=float, na_value=0.0)


def compute_z_score_ewm(
    spread: pd.Series | np.ndarray,
    halflife: int = 30,
) -> np.ndarray:
    """Exponentially-weighted z-score (more responsive to recent data)."""
    s = pd.Series(spread) if isinstance(spread, np.ndarray) else spread
    ewm_mean = s.ewm(halflife=halflife, min_periods=max(1, halflife // 2)).mean()
    ewm_std = s.ewm(halflife=halflife, min_periods=max(1, halflife // 2)).std()
    z = (s - ewm_mean) / (ewm_std + 1e-12)
    return z.to_numpy(dtype=float, na_value=0.0)


def compute_half_life(spread: pd.Series | np.ndarray) -> float:
    """
    Estimate mean-reversion half-life via OLS on lagged spread.
    spread[t] - spread[t-1] = alpha + beta * spread[t-1] + epsilon
    half_life = -ln(2) / beta
    """
    s = np.asarray(spread, dtype=float)
    s = s[~np.isnan(s)]
    if len(s) < 10:
        return float("inf")

    y = np.diff(s)
    x = s[:-1]

    # OLS regression: y = alpha + beta * x
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    beta = np.sum((x - x_mean) * (y - y_mean)) / (np.sum((x - x_mean) ** 2) + 1e-12)

    if beta >= 0:
        return float("inf")  # not mean-reverting

    half_life = -np.log(2) / beta
    return max(1.0, float(half_life))


def compute_hurst_exponent(
    series: pd.Series | np.ndarray,
    max_lag: int = 100,
) -> float:
    """
    Estimate Hurst exponent using R/S analysis.
    H < 0.5: mean-reverting
    H = 0.5: random walk
    H > 0.5: trending/persistent
    """
    s = np.asarray(series, dtype=float)
    s = s[~np.isnan(s)]
    n = len(s)
    if n < 20:
        return 0.5

    lags = range(2, min(max_lag, n // 2))
    rs_values = []
    lag_values = []

    for lag in lags:
        # Split into sub-series
        num_subs = n // lag
        if num_subs < 1:
            continue
        rs_sub = []
        for i in range(num_subs):
            sub = s[i * lag:(i + 1) * lag]
            mean_sub = np.mean(sub)
            deviations = np.cumsum(sub - mean_sub)
            r = np.max(deviations) - np.min(deviations)
            std_sub = np.std(sub, ddof=1)
            if std_sub > 1e-12:
                rs_sub.append(r / std_sub)
        if rs_sub:
            rs_values.append(np.mean(rs_sub))
            lag_values.append(lag)

    if len(lag_values) < 3:
        return 0.5

    log_lags = np.log(lag_values)
    log_rs = np.log(rs_values)

    # Linear regression in log-log space
    x_mean = np.mean(log_lags)
    y_mean = np.mean(log_rs)
    beta = np.sum((log_lags - x_mean) * (log_rs - y_mean)) / (
        np.sum((log_lags - x_mean) ** 2) + 1e-12
    )

    return float(np.clip(beta, 0.0, 1.0))


def variance_ratio_test(
    series: pd.Series | np.ndarray,
    q: int = 5,
) -> tuple[float, float]:
    """
    Lo-MacKinlay variance ratio test.
    VR(q) = Var(q-period returns) / (q * Var(1-period returns))
    VR ≈ 1: random walk  |  VR < 1: mean-reverting  |  VR > 1: trending
    Returns (VR, z-statistic).
    """
    s = np.asarray(series, dtype=float)
    s = s[~np.isnan(s)]
    n = len(s)
    if n < q + 5:
        return 1.0, 0.0

    returns_1 = np.diff(s)
    returns_q = s[q:] - s[:-q]

    var_1 = np.var(returns_1, ddof=1)
    var_q = np.var(returns_q, ddof=1)

    if var_1 < 1e-12:
        return 1.0, 0.0

    vr = var_q / (q * var_1)

    # Asymptotic z-statistic under IID null
    nq = n - 1
    z_stat = (vr - 1) / np.sqrt(2 * (q - 1) / (3 * nq)) if nq > 0 else 0.0

    return float(vr), float(z_stat)


def compute_spread_statistics(
    spread: pd.Series | np.ndarray,
    lookback: int = 60,
) -> SpreadStatistics:
    """Compute comprehensive spread statistics."""
    s = np.asarray(spread, dtype=float)
    s = s[~np.isnan(s)]

    if len(s) < 10:
        return SpreadStatistics(lookback=lookback)

    tail = s[-lookback:] if len(s) >= lookback else s
    mean = float(np.mean(tail))
    std = float(np.std(tail, ddof=1))
    current = float(s[-1])
    z_score = (current - mean) / (std + 1e-12)

    half_life = compute_half_life(s)
    hurst = compute_hurst_exponent(s)
    vr, _ = variance_ratio_test(s, q=5)

    from scipy import stats as scipy_stats
    skew = float(scipy_stats.skew(tail))
    kurt = float(scipy_stats.kurtosis(tail))

    is_mr = hurst < 0.5 and half_life < 100 and vr < 1.0

    return SpreadStatistics(
        mean=mean,
        std=std,
        z_score=z_score,
        half_life=half_life,
        hurst_exponent=hurst,
        variance_ratio=vr,
        is_mean_reverting=is_mr,
        skewness=skew,
        kurtosis=kurt,
        min_val=float(np.min(s)),
        max_val=float(np.max(s)),
        current=current,
        lookback=lookback,
    )


def compute_spread(
    prices_a: np.ndarray,
    prices_b: np.ndarray,
    hedge_ratio: float = 1.0,
    log_spread: bool = False,
) -> np.ndarray:
    """
    Compute spread between two price series.
    spread = prices_a - hedge_ratio * prices_b   (linear)
    spread = log(prices_a) - hedge_ratio * log(prices_b)   (log)
    """
    a = np.asarray(prices_a, dtype=float)
    b = np.asarray(prices_b, dtype=float)
    n = min(len(a), len(b))
    a, b = a[-n:], b[-n:]

    if log_spread:
        a = np.log(np.maximum(a, 1e-12))
        b = np.log(np.maximum(b, 1e-12))

    return a - hedge_ratio * b


def compute_ratio_spread(
    prices_a: np.ndarray,
    prices_b: np.ndarray,
) -> np.ndarray:
    """Price ratio spread: prices_a / prices_b."""
    a = np.asarray(prices_a, dtype=float)
    b = np.asarray(prices_b, dtype=float)
    n = min(len(a), len(b))
    a, b = a[-n:], b[-n:]
    return a / np.maximum(b, 1e-12)


def rolling_correlation(
    prices_a: pd.Series,
    prices_b: pd.Series,
    window: int = 60,
) -> pd.Series:
    """Rolling Pearson correlation between two price series."""
    returns_a = prices_a.pct_change()
    returns_b = prices_b.pct_change()
    return returns_a.rolling(window).corr(returns_b)


def bollinger_bands(
    spread: pd.Series | np.ndarray,
    lookback: int = 60,
    num_std: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bollinger bands on spread: (upper, middle, lower)."""
    s = pd.Series(spread) if isinstance(spread, np.ndarray) else spread
    middle = s.rolling(lookback).mean().to_numpy(dtype=float, na_value=np.nan)
    std = s.rolling(lookback).std().to_numpy(dtype=float, na_value=np.nan)
    upper = middle + num_std * std
    lower = middle - num_std * std
    return upper, middle, lower
