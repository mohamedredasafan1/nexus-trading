"""Cointegration analysis — ADF, Johansen, pair ranking, rolling monitoring."""

from __future__ import annotations

from itertools import combinations
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint, adfuller

from nexus.quant.kalman_filter import KalmanHedgeRatio
from nexus.quant.spread_math import (
    compute_half_life,
    compute_hurst_exponent,
    variance_ratio_test,
    compute_spread,
    compute_z_score,
)


@dataclass(slots=True)
class PairAnalysis:
    """Complete cointegration analysis for a single pair."""
    pair: tuple[str, str]
    adf_pvalue: float = 1.0
    adf_statistic: float = 0.0
    adf_critical_1pct: float = 0.0
    adf_critical_5pct: float = 0.0
    hedge_ratio: float = 1.0
    intercept: float = 0.0
    half_life: float = float("inf")
    hurst_exponent: float = 0.5
    variance_ratio: float = 1.0
    correlation: float = 0.0
    spread_mean: float = 0.0
    spread_std: float = 0.0
    current_z_score: float = 0.0
    data_points: int = 0
    is_cointegrated: bool = False
    is_mean_reverting: bool = False
    combined_score: float = 0.0           # ranking metric
    johansen_trace_stat: float | None = None
    johansen_eigen_stat: float | None = None

    @property
    def pair_id(self) -> str:
        return f"{self.pair[0]}-{self.pair[1]}"

    @property
    def quality_grade(self) -> str:
        """Grade the pair quality: A/B/C/D/F."""
        if self.combined_score >= 0.8:
            return "A"
        elif self.combined_score >= 0.6:
            return "B"
        elif self.combined_score >= 0.4:
            return "C"
        elif self.combined_score >= 0.2:
            return "D"
        return "F"

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair": list(self.pair),
            "pair_id": self.pair_id,
            "adf_pvalue": round(self.adf_pvalue, 6),
            "hedge_ratio": round(self.hedge_ratio, 6),
            "half_life": round(self.half_life, 2),
            "hurst_exponent": round(self.hurst_exponent, 4),
            "variance_ratio": round(self.variance_ratio, 4),
            "correlation": round(self.correlation, 4),
            "current_z_score": round(self.current_z_score, 4),
            "is_cointegrated": self.is_cointegrated,
            "is_mean_reverting": self.is_mean_reverting,
            "combined_score": round(self.combined_score, 4),
            "quality_grade": self.quality_grade,
            "data_points": self.data_points,
        }


def analyze_pair(
    prices_a: pd.Series | np.ndarray,
    prices_b: pd.Series | np.ndarray,
    symbol_a: str = "A",
    symbol_b: str = "B",
    p_threshold: float = 0.05,
    min_data_points: int = 100,
    kalman_process_var: float = 1e-5,
    kalman_obs_var: float = 1e-3,
) -> PairAnalysis:
    """Full cointegration analysis on a single pair."""
    a = np.asarray(prices_a, dtype=float)
    b = np.asarray(prices_b, dtype=float)

    # Align lengths
    n = min(len(a), len(b))
    a, b = a[-n:], b[-n:]

    # Remove NaN
    valid = ~(np.isnan(a) | np.isnan(b))
    a, b = a[valid], b[valid]

    if len(a) < min_data_points:
        return PairAnalysis(
            pair=(symbol_a, symbol_b),
            data_points=len(a),
        )

    # --- Engle-Granger cointegration test ---
    try:
        coint_stat, pvalue, crit_values = coint(a, b)
    except Exception:
        pvalue = 1.0
        coint_stat = 0.0
        crit_values = [0.0, 0.0, 0.0]

    # --- ADF on spread ---
    # OLS hedge ratio for initial spread
    x_mean = np.mean(b)
    y_mean = np.mean(a)
    ols_beta = np.sum((b - x_mean) * (a - y_mean)) / (np.sum((b - x_mean) ** 2) + 1e-12)
    ols_intercept = y_mean - ols_beta * x_mean
    spread_ols = a - ols_beta * b - ols_intercept

    try:
        adf_result = adfuller(spread_ols, maxlag=20, autolag="AIC")
        adf_stat = float(adf_result[0])
        adf_pval = float(adf_result[1])
        adf_crits = adf_result[4]
    except Exception:
        adf_stat = 0.0
        adf_pval = 1.0
        adf_crits = {"1%": 0.0, "5%": 0.0}

    # --- Kalman filter hedge ratio ---
    kf = KalmanHedgeRatio(
        process_var=kalman_process_var,
        obs_var=kalman_obs_var,
    )
    kf.fit(a, b)
    kalman_beta = kf.beta
    kalman_intercept = kf.intercept

    # Use Kalman spread for further analysis
    spread = a - kalman_beta * b - kalman_intercept

    # --- Half-life of mean reversion ---
    half_life = compute_half_life(spread)

    # --- Hurst exponent ---
    hurst = compute_hurst_exponent(spread)

    # --- Variance ratio test ---
    vr, vr_z = variance_ratio_test(spread, q=5)

    # --- Correlation ---
    if len(a) > 1:
        corr = float(np.corrcoef(np.diff(a), np.diff(b))[0, 1])
    else:
        corr = 0.0

    # --- Spread statistics ---
    spread_mean = float(np.mean(spread[-60:])) if len(spread) >= 60 else float(np.mean(spread))
    spread_std = float(np.std(spread[-60:], ddof=1)) if len(spread) >= 60 else float(np.std(spread, ddof=1))
    current_z = (spread[-1] - spread_mean) / (spread_std + 1e-12) if spread_std > 1e-12 else 0.0

    # --- Combined score (higher = better) ---
    is_coint = pvalue < p_threshold or adf_pval < p_threshold
    is_mr = hurst < 0.5 and half_life < 100 and vr < 1.0

    score = 0.0
    if is_coint:
        score += 0.3 * (1.0 - min(pvalue, adf_pval))  # lower p-value = higher score
    if half_life < 100:
        score += 0.2 * max(0, 1 - half_life / 100)    # shorter half-life = better
    if hurst < 0.5:
        score += 0.2 * (0.5 - hurst) * 2               # lower Hurst = more MR
    if 0.3 < abs(corr) < 0.95:
        score += 0.15                                     # good correlation range
    if vr < 1.0:
        score += 0.15 * (1.0 - vr)                       # VR < 1 = MR

    # --- Johansen test (optional, more robust) ---
    johansen_trace = None
    johansen_eigen = None
    try:
        from statsmodels.tsa.vector_ar.vecm import coint_johansen
        pair_data = np.column_stack([a, b])
        joh = coint_johansen(pair_data, det_order=0, k_ar_diff=1)
        johansen_trace = float(joh.lr1[0])
        johansen_eigen = float(joh.lr2[0])
    except Exception:
        pass

    return PairAnalysis(
        pair=(symbol_a, symbol_b),
        adf_pvalue=min(pvalue, adf_pval),
        adf_statistic=adf_stat,
        adf_critical_1pct=float(adf_crits.get("1%", 0.0)),
        adf_critical_5pct=float(adf_crits.get("5%", 0.0)),
        hedge_ratio=kalman_beta,
        intercept=kalman_intercept,
        half_life=half_life,
        hurst_exponent=hurst,
        variance_ratio=vr,
        correlation=corr,
        spread_mean=spread_mean,
        spread_std=spread_std,
        current_z_score=current_z,
        data_points=len(a),
        is_cointegrated=is_coint,
        is_mean_reverting=is_mr,
        combined_score=score,
        johansen_trace_stat=johansen_trace,
        johansen_eigen_stat=johansen_eigen,
    )


def find_cointegrated_pairs(
    prices: pd.DataFrame,
    *,
    p_threshold: float = 0.05,
    max_pairs: int = 8,
    min_data_points: int = 100,
    kalman_process_var: float = 1e-5,
    kalman_obs_var: float = 1e-3,
    min_correlation: float = 0.3,
    max_correlation: float = 0.95,
) -> list[PairAnalysis]:
    """
    ADF + Johansen cointegration scan across all symbol pairs.
    Returns ranked list of cointegrated pairs sorted by combined score.
    """
    symbols = list(prices.columns)
    results: list[PairAnalysis] = []

    for s1, s2 in combinations(symbols, 2):
        a = prices[s1].dropna()
        b = prices[s2].dropna()
        idx = a.index.intersection(b.index)

        if len(idx) < min_data_points:
            continue

        analysis = analyze_pair(
            prices_a=a.loc[idx].values,
            prices_b=b.loc[idx].values,
            symbol_a=s1,
            symbol_b=s2,
            p_threshold=p_threshold,
            min_data_points=min_data_points,
            kalman_process_var=kalman_process_var,
            kalman_obs_var=kalman_obs_var,
        )

        # Filter by correlation range
        if not (min_correlation < abs(analysis.correlation) < max_correlation):
            continue

        # Only include if cointegrated
        if analysis.is_cointegrated:
            results.append(analysis)

    # Sort by combined score (highest first)
    results.sort(key=lambda x: x.combined_score, reverse=True)
    return results[:max_pairs]


def rolling_cointegration_monitor(
    prices_a: pd.Series,
    prices_b: pd.Series,
    window: int = 252,
    step: int = 20,
) -> pd.DataFrame:
    """
    Monitor cointegration stability over time using rolling windows.
    Returns DataFrame with columns: [start, end, adf_pvalue, hedge_ratio, is_cointegrated]
    """
    n = len(prices_a)
    records: list[dict[str, Any]] = []

    for i in range(0, n - window, step):
        a_window = prices_a.iloc[i:i + window].values
        b_window = prices_b.iloc[i:i + window].values

        try:
            _, pvalue, _ = coint(a_window, b_window)
        except Exception:
            pvalue = 1.0

        # Quick OLS for hedge ratio
        x_mean = np.mean(b_window)
        y_mean = np.mean(a_window)
        beta = np.sum((b_window - x_mean) * (a_window - y_mean)) / (
            np.sum((b_window - x_mean) ** 2) + 1e-12
        )

        records.append({
            "start_idx": i,
            "end_idx": i + window,
            "start_date": str(prices_a.index[i]) if hasattr(prices_a.index[i], "__str__") else i,
            "end_date": str(prices_a.index[i + window - 1]) if hasattr(prices_a.index[i + window - 1], "__str__") else i + window,
            "adf_pvalue": float(pvalue),
            "hedge_ratio": float(beta),
            "is_cointegrated": pvalue < 0.05,
        })

    return pd.DataFrame(records)


def cointegration_breakdown_detector(
    prices_a: pd.Series,
    prices_b: pd.Series,
    lookback: int = 120,
    alert_threshold: float = 0.10,
) -> dict[str, Any]:
    """
    Detect if cointegration relationship is breaking down.
    Compares recent window vs full history p-value.
    """
    a = prices_a.values
    b = prices_b.values

    # Full history
    try:
        _, full_pvalue, _ = coint(a, b)
    except Exception:
        full_pvalue = 1.0

    # Recent window
    recent_a = a[-lookback:]
    recent_b = b[-lookback:]
    try:
        _, recent_pvalue, _ = coint(recent_a, recent_b)
    except Exception:
        recent_pvalue = 1.0

    breakdown = recent_pvalue > alert_threshold and full_pvalue < 0.05

    return {
        "full_pvalue": float(full_pvalue),
        "recent_pvalue": float(recent_pvalue),
        "is_breaking_down": breakdown,
        "alert": breakdown,
        "message": f"Cointegration weakening: full={full_pvalue:.4f} → recent={recent_pvalue:.4f}"
        if breakdown else "Cointegration stable",
    }
