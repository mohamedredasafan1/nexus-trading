"""Factor engine — Qlib-style factor computation for ML signal generation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class FactorValues:
    """Computed factors for a single pair at a point in time."""
    pair_id: str = ""
    ts: float = 0.0

    # Spread factors
    z_score: float = 0.0
    z_score_ewm: float = 0.0
    spread_momentum: float = 0.0          # rate of change of spread
    spread_acceleration: float = 0.0      # 2nd derivative
    spread_velocity: float = 0.0          # abs rate of change
    mean_reversion_strength: float = 0.0  # how quickly spread reverts

    # Volatility factors
    spread_volatility: float = 0.0
    spread_volatility_regime: float = 0.0  # ratio of recent vol to long-term
    price_a_volatility: float = 0.0
    price_b_volatility: float = 0.0
    relative_volatility: float = 0.0      # vol_a / vol_b

    # Correlation factors
    rolling_correlation: float = 0.0
    correlation_change: float = 0.0       # change in correlation
    beta_stability: float = 0.0           # std of rolling hedge ratio

    # Order flow factors
    book_imbalance_a: float = 0.0
    book_imbalance_b: float = 0.0
    net_imbalance: float = 0.0
    volume_ratio: float = 0.0             # vol_a / vol_b

    # Funding factors
    funding_spread: float = 0.0           # rate_a - rate_b
    funding_anomaly: float = 0.0          # deviation from mean

    # Technical factors
    rsi_spread: float = 0.0
    bollinger_position: float = 0.0       # between -1 and +1

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 6) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}

    def to_feature_vector(self) -> np.ndarray:
        """Convert to numpy array for ML models."""
        return np.array([
            self.z_score,
            self.z_score_ewm,
            self.spread_momentum,
            self.spread_acceleration,
            self.spread_velocity,
            self.mean_reversion_strength,
            self.spread_volatility,
            self.spread_volatility_regime,
            self.relative_volatility,
            self.rolling_correlation,
            self.correlation_change,
            self.beta_stability,
            self.net_imbalance,
            self.volume_ratio,
            self.funding_spread,
            self.funding_anomaly,
            self.rsi_spread,
            self.bollinger_position,
        ], dtype=float)

    @staticmethod
    def feature_names() -> list[str]:
        return [
            "z_score", "z_score_ewm", "spread_momentum", "spread_acceleration",
            "spread_velocity", "mean_reversion_strength", "spread_volatility",
            "spread_volatility_regime", "relative_volatility", "rolling_correlation",
            "correlation_change", "beta_stability", "net_imbalance", "volume_ratio",
            "funding_spread", "funding_anomaly", "rsi_spread", "bollinger_position",
        ]


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index of a series."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100 - (100 / (1 + rs))


def compute_bollinger_position(
    series: pd.Series,
    lookback: int = 60,
    num_std: float = 2.0,
) -> pd.Series:
    """Position within Bollinger bands: -1 (at lower) to +1 (at upper)."""
    middle = series.rolling(lookback).mean()
    std = series.rolling(lookback).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    band_width = upper - lower
    position = 2 * (series - lower) / (band_width + 1e-12) - 1
    return position.clip(-1, 1)


class FactorEngine:
    """
    Qlib-style factor computation engine.
    Computes technical and fundamental factors for ML signal generation.
    """

    def __init__(
        self,
        z_lookback: int = 60,
        vol_lookback: int = 30,
        corr_lookback: int = 60,
        momentum_lookback: int = 10,
    ) -> None:
        self.z_lookback = z_lookback
        self.vol_lookback = vol_lookback
        self.corr_lookback = corr_lookback
        self.momentum_lookback = momentum_lookback

    def compute_factors(
        self,
        prices_a: pd.Series,
        prices_b: pd.Series,
        hedge_ratio: float = 1.0,
        pair_id: str = "",
        funding_a: float = 0.0,
        funding_b: float = 0.0,
        book_imbalance_a: float = 0.0,
        book_imbalance_b: float = 0.0,
        volume_a: float = 0.0,
        volume_b: float = 0.0,
    ) -> FactorValues:
        """Compute all factors for a pair at the current point."""
        n = min(len(prices_a), len(prices_b))
        if n < self.z_lookback:
            return FactorValues(pair_id=pair_id)

        a = prices_a.iloc[-n:]
        b = prices_b.iloc[-n:]
        spread = a - hedge_ratio * b

        # Z-score (rolling)
        z_roll_mean = spread.rolling(self.z_lookback).mean()
        z_roll_std = spread.rolling(self.z_lookback).std()
        z_score = float((spread.iloc[-1] - z_roll_mean.iloc[-1]) / (z_roll_std.iloc[-1] + 1e-12))

        # Z-score (EWM)
        ewm_mean = spread.ewm(halflife=self.z_lookback // 2).mean()
        ewm_std = spread.ewm(halflife=self.z_lookback // 2).std()
        z_ewm = float((spread.iloc[-1] - ewm_mean.iloc[-1]) / (ewm_std.iloc[-1] + 1e-12))

        # Spread momentum (rate of change)
        spread_diff = spread.diff()
        momentum = float(spread_diff.iloc[-self.momentum_lookback:].mean())
        velocity = float(spread_diff.abs().iloc[-self.momentum_lookback:].mean())

        # Acceleration (change in momentum)
        if len(spread_diff) >= self.momentum_lookback * 2:
            recent_mom = spread_diff.iloc[-self.momentum_lookback:].mean()
            prev_mom = spread_diff.iloc[-self.momentum_lookback * 2:-self.momentum_lookback].mean()
            acceleration = float(recent_mom - prev_mom)
        else:
            acceleration = 0.0

        # Mean reversion strength
        if len(spread) > 1:
            lag_corr = float(np.corrcoef(spread.iloc[:-1], spread.iloc[1:])[0, 1])
            mr_strength = max(0.0, -lag_corr)  # negative autocorrelation = MR
        else:
            mr_strength = 0.0
            lag_corr = 0.0

        # Volatility
        ret_a = a.pct_change()
        ret_b = b.pct_change()
        spread_vol = float(spread_diff.iloc[-self.vol_lookback:].std()) if len(spread_diff) >= self.vol_lookback else 0.0
        long_vol = float(spread_diff.std()) if len(spread_diff) > 1 else 1e-6
        vol_regime = spread_vol / (long_vol + 1e-12)
        vol_a = float(ret_a.iloc[-self.vol_lookback:].std()) if len(ret_a) >= self.vol_lookback else 0.0
        vol_b = float(ret_b.iloc[-self.vol_lookback:].std()) if len(ret_b) >= self.vol_lookback else 0.0
        rel_vol = vol_a / (vol_b + 1e-12)

        # Correlation
        if len(ret_a) >= self.corr_lookback:
            roll_corr = float(ret_a.iloc[-self.corr_lookback:].corr(ret_b.iloc[-self.corr_lookback:]))
        else:
            roll_corr = 0.0

        # Correlation change
        if len(ret_a) >= self.corr_lookback * 2:
            prev_corr = float(ret_a.iloc[-self.corr_lookback * 2:-self.corr_lookback].corr(
                ret_b.iloc[-self.corr_lookback * 2:-self.corr_lookback]
            ))
            corr_change = roll_corr - prev_corr
        else:
            corr_change = 0.0

        # RSI of spread
        rsi_series = compute_rsi(spread, period=14)
        rsi_val = float(rsi_series.iloc[-1]) if not pd.isna(rsi_series.iloc[-1]) else 50.0

        # Bollinger position
        bb_pos = compute_bollinger_position(spread, lookback=self.z_lookback)
        bb_val = float(bb_pos.iloc[-1]) if not pd.isna(bb_pos.iloc[-1]) else 0.0

        # Funding
        funding_spread = funding_a - funding_b
        avg_funding = (abs(funding_a) + abs(funding_b)) / 2
        funding_anom = abs(funding_spread) / (avg_funding + 1e-8) if avg_funding > 1e-8 else 0.0

        return FactorValues(
            pair_id=pair_id,
            z_score=z_score,
            z_score_ewm=z_ewm,
            spread_momentum=momentum,
            spread_acceleration=acceleration,
            spread_velocity=velocity,
            mean_reversion_strength=mr_strength,
            spread_volatility=spread_vol,
            spread_volatility_regime=vol_regime,
            price_a_volatility=vol_a,
            price_b_volatility=vol_b,
            relative_volatility=rel_vol,
            rolling_correlation=roll_corr,
            correlation_change=corr_change,
            beta_stability=0.0,
            book_imbalance_a=book_imbalance_a,
            book_imbalance_b=book_imbalance_b,
            net_imbalance=(book_imbalance_a - book_imbalance_b) / 2.0,
            volume_ratio=volume_a / (volume_b + 1e-12) if volume_b > 0 else 0.0,
            funding_spread=funding_spread,
            funding_anomaly=funding_anom,
            rsi_spread=rsi_val,
            bollinger_position=bb_val,
        )

    def compute_factor_matrix(
        self,
        prices_a: pd.Series,
        prices_b: pd.Series,
        hedge_ratio: float = 1.0,
        pair_id: str = "",
    ) -> pd.DataFrame:
        """Compute rolling factor matrix for backtesting/ML training."""
        n = min(len(prices_a), len(prices_b))
        if n < self.z_lookback + 10:
            return pd.DataFrame()

        a = prices_a.iloc[-n:]
        b = prices_b.iloc[-n:]
        spread = a - hedge_ratio * b

        # Pre-compute rolling statistics
        z_mean = spread.rolling(self.z_lookback).mean()
        z_std = spread.rolling(self.z_lookback).std()
        z_scores = (spread - z_mean) / (z_std + 1e-12)

        ewm_mean = spread.ewm(halflife=self.z_lookback // 2).mean()
        ewm_std = spread.ewm(halflife=self.z_lookback // 2).std()
        z_ewm = (spread - ewm_mean) / (ewm_std + 1e-12)

        spread_diff = spread.diff()
        momentum = spread_diff.rolling(self.momentum_lookback).mean()
        velocity = spread_diff.abs().rolling(self.momentum_lookback).mean()

        ret_a = a.pct_change()
        ret_b = b.pct_change()
        vol_spread = spread_diff.rolling(self.vol_lookback).std()
        vol_long = spread_diff.expanding().std()
        vol_regime = vol_spread / (vol_long + 1e-12)

        corr = ret_a.rolling(self.corr_lookback).corr(ret_b)

        rsi = compute_rsi(spread, period=14)
        bb_pos = compute_bollinger_position(spread, lookback=self.z_lookback)

        df = pd.DataFrame({
            "z_score": z_scores,
            "z_score_ewm": z_ewm,
            "spread_momentum": momentum,
            "spread_velocity": velocity,
            "spread_volatility": vol_spread,
            "vol_regime": vol_regime,
            "rolling_correlation": corr,
            "rsi_spread": rsi,
            "bollinger_position": bb_pos,
        }, index=spread.index)

        return df.dropna()
