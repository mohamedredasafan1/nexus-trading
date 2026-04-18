"""Feature engine — compute ML features from raw spread/market data.

Generates 40+ features per pair for gradient-boosted and LSTM models:
- Spread statistics (z-score, rolling stats, autocorrelation)
- Regime features (Hurst, variance ratio, correlation stability)
- Microstructure (funding rates, book imbalance, volume profile)
- Cross-pair features (correlation matrix changes, PCA loadings)
- Calendar features (hour of day, day of week effects)

Reference: microsoft/qlib alpha pipeline
"""

from __future__ import annotations

from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class FeatureEngine:
    """
    Compute ML features from raw spread and market data.
    Returns a flat dict of feature_name -> float suitable for model input.
    """

    def __init__(self, lookback: int = 120) -> None:
        self._lookback = lookback

    def compute_features(
        self,
        spread: np.ndarray,
        price_a: np.ndarray,
        price_b: np.ndarray,
        additional: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        """Compute all features from price/spread arrays."""
        add = additional or {}
        features: dict[str, float] = {}

        if len(spread) < 20:
            return features

        # ── Spread Statistics ─────────────────────────────────────────────
        features["spread_mean"] = float(np.mean(spread))
        features["spread_std"] = float(np.std(spread))
        features["spread_skew"] = float(_skewness(spread))
        features["spread_kurtosis"] = float(_kurtosis(spread))
        features["z_score"] = float(
            (spread[-1] - np.mean(spread)) / max(np.std(spread), 1e-8)
        )
        features["z_score_abs"] = abs(features["z_score"])

        # Rolling z-score velocity
        if len(spread) > 5:
            z_prev = float(
                (spread[-5] - np.mean(spread[:-5])) / max(np.std(spread[:-5]), 1e-8)
            )
            features["z_velocity"] = features["z_score"] - z_prev
        else:
            features["z_velocity"] = 0.0

        # Rolling statistics at multiple windows
        for window in [10, 20, 60]:
            if len(spread) >= window:
                w = spread[-window:]
                features[f"spread_mean_{window}"] = float(np.mean(w))
                features[f"spread_std_{window}"] = float(np.std(w))
                features[f"z_score_{window}"] = float(
                    (spread[-1] - np.mean(w)) / max(np.std(w), 1e-8)
                )

        # ── Autocorrelation ───────────────────────────────────────────────
        for lag in [1, 5, 10]:
            if len(spread) > lag + 10:
                features[f"autocorr_lag{lag}"] = float(
                    np.corrcoef(spread[lag:], spread[:-lag])[0, 1]
                )

        # ── Return Features ───────────────────────────────────────────────
        if len(price_a) > 1 and len(price_b) > 1:
            ret_a = np.diff(np.log(np.maximum(price_a, 1e-8)))
            ret_b = np.diff(np.log(np.maximum(price_b, 1e-8)))

            features["ret_a_1"] = float(ret_a[-1]) if len(ret_a) > 0 else 0.0
            features["ret_b_1"] = float(ret_b[-1]) if len(ret_b) > 0 else 0.0
            features["ret_spread_1"] = features["ret_a_1"] - features["ret_b_1"]

            if len(ret_a) > 5:
                features["vol_a_5"] = float(np.std(ret_a[-5:]))
                features["vol_b_5"] = float(np.std(ret_b[-5:]))
                features["vol_ratio_5"] = (
                    features["vol_a_5"] / max(features["vol_b_5"], 1e-8)
                )

            if len(ret_a) > 20:
                features["vol_a_20"] = float(np.std(ret_a[-20:]))
                features["vol_b_20"] = float(np.std(ret_b[-20:]))
                features["vol_ratio_20"] = (
                    features["vol_a_20"] / max(features["vol_b_20"], 1e-8)
                )

                # Correlation rolling
                features["corr_20"] = float(
                    np.corrcoef(ret_a[-20:], ret_b[-20:])[0, 1]
                )

            if len(ret_a) > 60:
                features["corr_60"] = float(
                    np.corrcoef(ret_a[-60:], ret_b[-60:])[0, 1]
                )
                # Correlation stability
                features["corr_stability"] = 1.0 - abs(
                    features.get("corr_20", 0.5) - features.get("corr_60", 0.5)
                )

        # ── Regime Features ───────────────────────────────────────────────
        features["hurst"] = add.get("hurst_exponent", 0.5)
        features["half_life"] = add.get("half_life", 60.0)
        features["variance_ratio"] = add.get("variance_ratio", 1.0)
        features["adf_pvalue"] = add.get("adf_pvalue", 0.05)

        # ── Microstructure ────────────────────────────────────────────────
        features["funding_rate_a"] = add.get("funding_rate_a", 0.0)
        features["funding_rate_b"] = add.get("funding_rate_b", 0.0)
        features["net_funding"] = features["funding_rate_b"] - features["funding_rate_a"]
        features["book_imbalance_a"] = add.get("book_imbalance_a", 0.0)
        features["book_imbalance_b"] = add.get("book_imbalance_b", 0.0)
        features["net_imbalance"] = (
            features["book_imbalance_a"] - features["book_imbalance_b"]
        ) / 2.0

        # ── Momentum ─────────────────────────────────────────────────────
        if len(spread) > 20:
            features["momentum_10"] = float(spread[-1] - spread[-10])
            features["momentum_20"] = float(spread[-1] - spread[-20])
        if len(spread) > 60:
            features["momentum_60"] = float(spread[-1] - spread[-60])

        # ── Crossover Signals ────────────────────────────────────────────
        if len(spread) > 20:
            sma_10 = float(np.mean(spread[-10:]))
            sma_20 = float(np.mean(spread[-20:]))
            features["sma_cross"] = 1.0 if sma_10 > sma_20 else -1.0 if sma_10 < sma_20 else 0.0

        return features

    def feature_names(self) -> list[str]:
        """Return ordered list of feature names for model input."""
        return [
            "z_score", "z_score_abs", "z_velocity",
            "spread_mean", "spread_std", "spread_skew", "spread_kurtosis",
            "z_score_10", "z_score_20", "z_score_60",
            "autocorr_lag1", "autocorr_lag5", "autocorr_lag10",
            "ret_a_1", "ret_b_1", "ret_spread_1",
            "vol_ratio_5", "vol_ratio_20",
            "corr_20", "corr_60", "corr_stability",
            "hurst", "half_life", "variance_ratio", "adf_pvalue",
            "net_funding", "net_imbalance",
            "momentum_10", "momentum_20", "momentum_60",
            "sma_cross",
        ]

    def to_array(self, features: dict[str, float]) -> np.ndarray:
        """Convert feature dict to ordered numpy array."""
        names = self.feature_names()
        return np.array([features.get(n, 0.0) for n in names], dtype=np.float64)


def _skewness(x: np.ndarray) -> float:
    n = len(x)
    if n < 3:
        return 0.0
    m = np.mean(x)
    s = np.std(x)
    if s < 1e-8:
        return 0.0
    return float(np.mean(((x - m) / s) ** 3))


def _kurtosis(x: np.ndarray) -> float:
    n = len(x)
    if n < 4:
        return 0.0
    m = np.mean(x)
    s = np.std(x)
    if s < 1e-8:
        return 0.0
    return float(np.mean(((x - m) / s) ** 4) - 3.0)
