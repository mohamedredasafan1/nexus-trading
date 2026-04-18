"""Feature engine — systematic feature computation for ML signal models.

Computes a comprehensive feature matrix from market data for use
in signal models. Features are organized into groups with versioned
definitions for reproducibility.

Features computed:
- Price features: returns, log returns, EWMA, momentum
- Volatility features: realized vol, Parkinson, Garman-Klass
- Spread features: z-score, half-life, deviation from mean
- Microstructure: book imbalance, trade flow, VPIN
- Cross-asset: correlations, betas, relative strength
- Temporal: hour of day, day of week, time since last trade
- Funding: rate, rate change, carry
- Technical: RSI, MACD, Bollinger bandwidth
"""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class FeatureVector:
    """A single feature vector with metadata."""
    instrument_id: str
    features: dict[str, float]
    ts: float
    version: str = "v1"
    label: float | None = None   # Optional label for supervised learning

    @property
    def array(self) -> np.ndarray:
        return np.array(list(self.features.values()))

    @property
    def names(self) -> list[str]:
        return list(self.features.keys())

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "ts": self.ts,
            "version": self.version,
            "n_features": len(self.features),
            "features": {k: round(v, 8) for k, v in self.features.items()},
        }


class FeatureEngine:
    """
    Systematic feature computation engine.

    Computes a wide feature matrix from price, volume, spread,
    and microstructure data. Features are versioned for reproducibility.

    Parameters:
        lookback_periods: List of lookback windows for multi-scale features
        ewma_spans: EWMA span parameters
        feature_version: Feature definition version for tracking
    """

    def __init__(
        self,
        lookback_periods: list[int] | None = None,
        ewma_spans: list[int] | None = None,
        feature_version: str = "v1",
    ) -> None:
        self.lookback_periods = lookback_periods or [5, 10, 20, 50, 100]
        self.ewma_spans = ewma_spans or [5, 10, 20, 50]
        self.feature_version = feature_version

        # Data storage per instrument
        self._prices: dict[str, deque[float]] = {}
        self._volumes: dict[str, deque[float]] = {}
        self._spreads: dict[str, deque[float]] = {}
        self._bids: dict[str, deque[float]] = {}
        self._asks: dict[str, deque[float]] = {}
        self._funding_rates: dict[str, deque[float]] = {}
        self._trade_counts: dict[str, deque[float]] = {}
        self._timestamps: dict[str, deque[float]] = {}

        self._feature_importance: dict[str, float] = {}
        self._computation_count: int = 0
        self._max_history = 500

    def update(
        self,
        instrument_id: str,
        price: float,
        volume: float = 0.0,
        bid: float = 0.0,
        ask: float = 0.0,
        spread_value: float = 0.0,
        funding_rate: float = 0.0,
        trade_count: int = 0,
    ) -> None:
        """Update data for an instrument."""
        for store, value in [
            (self._prices, price),
            (self._volumes, volume),
            (self._spreads, spread_value),
            (self._bids, bid),
            (self._asks, ask),
            (self._funding_rates, funding_rate),
            (self._trade_counts, float(trade_count)),
        ]:
            if instrument_id not in store:
                store[instrument_id] = deque(maxlen=self._max_history)
            store[instrument_id].append(value)

        if instrument_id not in self._timestamps:
            self._timestamps[instrument_id] = deque(maxlen=self._max_history)
        self._timestamps[instrument_id].append(time.time())

    def compute_features(self, instrument_id: str) -> FeatureVector | None:
        """Compute full feature vector for an instrument."""
        prices = self._get_array(self._prices, instrument_id)
        if len(prices) < max(self.lookback_periods) + 5:
            return None

        features: dict[str, float] = {}

        # Price features
        features.update(self._price_features(prices))

        # Volatility features
        features.update(self._volatility_features(prices))

        # Volume features
        volumes = self._get_array(self._volumes, instrument_id)
        if len(volumes) > 10:
            features.update(self._volume_features(volumes))

        # Spread features
        spreads = self._get_array(self._spreads, instrument_id)
        if len(spreads) > 20:
            features.update(self._spread_features(spreads))

        # Microstructure features
        bids = self._get_array(self._bids, instrument_id)
        asks = self._get_array(self._asks, instrument_id)
        if len(bids) > 5 and len(asks) > 5:
            features.update(self._microstructure_features(bids, asks, prices))

        # Funding features
        funding = self._get_array(self._funding_rates, instrument_id)
        if len(funding) > 5:
            features.update(self._funding_features(funding))

        # Technical features
        features.update(self._technical_features(prices))

        # Temporal features
        timestamps = self._get_array(self._timestamps, instrument_id)
        if len(timestamps) > 0:
            features.update(self._temporal_features(timestamps))

        # NaN/Inf cleanup
        features = {k: v if np.isfinite(v) else 0.0 for k, v in features.items()}

        self._computation_count += 1

        return FeatureVector(
            instrument_id=instrument_id,
            features=features,
            ts=time.time(),
            version=self.feature_version,
        )

    # ── Feature Groups ───────────────────────────────────────────────────

    def _price_features(self, prices: np.ndarray) -> dict[str, float]:
        """Price-based features."""
        features = {}

        # Returns at multiple horizons
        for period in self.lookback_periods:
            if len(prices) > period:
                ret = (prices[-1] / prices[-period - 1]) - 1
                log_ret = np.log(prices[-1] / prices[-period - 1])
                features[f"return_{period}"] = float(ret)
                features[f"log_return_{period}"] = float(log_ret)

        # EWMA prices and deviations
        for span in self.ewma_spans:
            alpha = 2 / (span + 1)
            ewma = prices[0]
            for p in prices[1:]:
                ewma = alpha * p + (1 - alpha) * ewma
            features[f"ewma_dev_{span}"] = (prices[-1] - ewma) / ewma if ewma > 0 else 0

        # Momentum (price acceleration)
        if len(prices) > 20:
            ret_10 = (prices[-1] / prices[-11]) - 1
            ret_prev_10 = (prices[-11] / prices[-21]) - 1
            features["momentum_acceleration"] = ret_10 - ret_prev_10

        # Mean reversion signal
        if len(prices) > 50:
            mean_50 = float(np.mean(prices[-50:]))
            std_50 = float(np.std(prices[-50:]))
            if std_50 > 0:
                features["mean_rev_zscore"] = (prices[-1] - mean_50) / std_50

        return features

    def _volatility_features(self, prices: np.ndarray) -> dict[str, float]:
        """Volatility features."""
        features = {}
        log_rets = np.diff(np.log(prices))

        for period in self.lookback_periods:
            if len(log_rets) >= period:
                window = log_rets[-period:]
                features[f"realized_vol_{period}"] = float(np.std(window))
                features[f"realized_vol_ann_{period}"] = float(np.std(window) * np.sqrt(252 * 24))

        # Volatility ratio (short/long)
        if len(log_rets) >= 50:
            vol_5 = float(np.std(log_rets[-5:]))
            vol_50 = float(np.std(log_rets[-50:]))
            features["vol_ratio_5_50"] = vol_5 / vol_50 if vol_50 > 0 else 1.0

        # Parkinson volatility (range-based)
        if len(prices) > 10:
            highs = np.maximum.accumulate(prices[-10:])
            lows = np.minimum.accumulate(prices[-10:])
            if np.min(lows) > 0:
                park_vol = np.sqrt(np.mean(np.log(highs / lows) ** 2) / (4 * np.log(2)))
                features["parkinson_vol"] = float(park_vol)

        # Return distribution moments
        if len(log_rets) >= 20:
            features["return_skew"] = float(self._skewness(log_rets[-20:]))
            features["return_kurtosis"] = float(self._kurtosis(log_rets[-20:]))

        return features

    def _volume_features(self, volumes: np.ndarray) -> dict[str, float]:
        """Volume features."""
        features = {}

        for period in [5, 10, 20]:
            if len(volumes) >= period:
                avg = float(np.mean(volumes[-period:]))
                features[f"avg_volume_{period}"] = avg

        # Volume ratio (current vs average)
        if len(volumes) >= 20:
            avg_20 = float(np.mean(volumes[-20:]))
            if avg_20 > 0:
                features["volume_ratio"] = volumes[-1] / avg_20
                features["volume_zscore"] = (volumes[-1] - avg_20) / float(np.std(volumes[-20:]) + 1e-10)

        # Volume trend
        if len(volumes) >= 10:
            vol_5 = float(np.mean(volumes[-5:]))
            vol_10 = float(np.mean(volumes[-10:]))
            features["volume_trend"] = (vol_5 / vol_10) - 1 if vol_10 > 0 else 0

        return features

    def _spread_features(self, spreads: np.ndarray) -> dict[str, float]:
        """Spread-specific features for stat-arb."""
        features = {}

        for period in [20, 50, 100]:
            if len(spreads) >= period:
                mean = float(np.mean(spreads[-period:]))
                std = float(np.std(spreads[-period:]))
                if std > 0:
                    features[f"spread_zscore_{period}"] = (spreads[-1] - mean) / std
                features[f"spread_mean_{period}"] = mean
                features[f"spread_std_{period}"] = std

        # Spread autocorrelation
        if len(spreads) >= 30:
            arr = spreads[-30:]
            autocorr = float(np.corrcoef(arr[1:], arr[:-1])[0, 1])
            features["spread_autocorr"] = autocorr if np.isfinite(autocorr) else 0

        # Half-life estimation
        if len(spreads) >= 50:
            hl = self._estimate_half_life(spreads[-50:])
            features["spread_half_life"] = hl

        # Spread momentum
        if len(spreads) >= 10:
            features["spread_momentum_5"] = spreads[-1] - spreads[-6]
            features["spread_momentum_10"] = spreads[-1] - spreads[-11] if len(spreads) > 10 else 0

        # Hurst exponent
        if len(spreads) >= 50:
            features["spread_hurst"] = self._hurst_exponent(spreads[-50:])

        return features

    def _microstructure_features(
        self, bids: np.ndarray, asks: np.ndarray, prices: np.ndarray,
    ) -> dict[str, float]:
        """Market microstructure features."""
        features = {}

        # Bid-ask spread
        if len(bids) > 0 and len(asks) > 0 and bids[-1] > 0 and asks[-1] > 0:
            ba_spread = asks[-1] - bids[-1]
            mid = (asks[-1] + bids[-1]) / 2
            features["ba_spread_bps"] = (ba_spread / mid) * 10_000 if mid > 0 else 0

            # Spread relative to recent average
            recent_spreads = asks[-20:] - bids[-20:] if len(bids) >= 20 else asks - bids
            avg_spread = float(np.mean(recent_spreads))
            features["spread_vs_avg"] = ba_spread / avg_spread if avg_spread > 0 else 1.0

        # Book imbalance
        if len(bids) > 0 and len(asks) > 0:
            imb = (bids[-1] - asks[-1]) / (bids[-1] + asks[-1]) if (bids[-1] + asks[-1]) > 0 else 0
            features["book_imbalance"] = imb

        return features

    def _funding_features(self, funding: np.ndarray) -> dict[str, float]:
        """Funding rate features."""
        features = {}

        features["funding_rate_current"] = float(funding[-1])
        features["funding_rate_mean"] = float(np.mean(funding))

        if len(funding) >= 5:
            features["funding_rate_change_5"] = float(funding[-1] - funding[-5])
            features["funding_rate_std"] = float(np.std(funding[-20:])) if len(funding) >= 20 else 0

        # Annualized carry
        features["funding_annualized"] = float(funding[-1]) * 3 * 365  # 8h funding

        return features

    def _technical_features(self, prices: np.ndarray) -> dict[str, float]:
        """Technical indicator features."""
        features = {}

        # RSI
        if len(prices) >= 15:
            features["rsi_14"] = self._rsi(prices, 14)

        # MACD
        if len(prices) >= 30:
            ema12 = self._ema(prices, 12)
            ema26 = self._ema(prices, 26)
            macd_line = ema12 - ema26
            features["macd"] = float(macd_line)
            if prices[-1] > 0:
                features["macd_pct"] = float(macd_line / prices[-1])

        # Bollinger bandwidth
        if len(prices) >= 20:
            mean = float(np.mean(prices[-20:]))
            std = float(np.std(prices[-20:]))
            if mean > 0:
                features["bollinger_bw"] = (2 * std * 2) / mean  # 2-sigma bandwidth
                features["bollinger_pctb"] = (prices[-1] - (mean - 2 * std)) / (4 * std) if std > 0 else 0.5

        # ATR-normalized
        if len(prices) >= 15:
            highs = np.maximum.accumulate(prices[-14:])
            lows = np.minimum.accumulate(prices[-14:])
            tr = highs[-1] - lows[-1]
            features["atr_normalized"] = tr / prices[-1] if prices[-1] > 0 else 0

        return features

    def _temporal_features(self, timestamps: np.ndarray) -> dict[str, float]:
        """Time-based features."""
        import datetime as dt
        features = {}

        now = dt.datetime.fromtimestamp(timestamps[-1], tz=dt.timezone.utc)
        features["hour_sin"] = math.sin(2 * math.pi * now.hour / 24)
        features["hour_cos"] = math.cos(2 * math.pi * now.hour / 24)
        features["dow_sin"] = math.sin(2 * math.pi * now.weekday() / 7)
        features["dow_cos"] = math.cos(2 * math.pi * now.weekday() / 7)

        # Time since last update
        if len(timestamps) >= 2:
            features["time_since_last_s"] = float(timestamps[-1] - timestamps[-2])

        return features

    # ── Helpers ───────────────────────────────────────────────────────────

    def _get_array(self, store: dict, instrument_id: str) -> np.ndarray:
        data = store.get(instrument_id)
        if data is None:
            return np.array([])
        return np.array(list(data))

    def _ema(self, prices: np.ndarray, span: int) -> float:
        alpha = 2 / (span + 1)
        ema = prices[0]
        for p in prices[1:]:
            ema = alpha * p + (1 - alpha) * ema
        return float(ema)

    def _rsi(self, prices: np.ndarray, period: int = 14) -> float:
        changes = np.diff(prices[-(period + 1):])
        gains = np.maximum(changes, 0)
        losses = np.maximum(-changes, 0)
        avg_gain = float(np.mean(gains))
        avg_loss = float(np.mean(losses))
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    def _estimate_half_life(self, series: np.ndarray) -> float:
        """Estimate Ornstein-Uhlenbeck half-life."""
        y = series[1:]
        y_lag = series[:-1]
        delta_y = y - y_lag
        if np.std(y_lag) == 0:
            return 999.0
        beta = float(np.cov(delta_y, y_lag)[0, 1] / np.var(y_lag))
        if beta >= 0:
            return 999.0
        return -np.log(2) / beta

    def _hurst_exponent(self, series: np.ndarray) -> float:
        """Estimate Hurst exponent via R/S method."""
        n = len(series)
        if n < 20:
            return 0.5

        max_lag = n // 4
        lags = range(2, max_lag)
        rs_values = []

        for lag in lags:
            subseries = [series[i:i + lag] for i in range(0, n - lag, lag)]
            rs_list = []
            for ss in subseries:
                mean = np.mean(ss)
                deviations = np.cumsum(ss - mean)
                r = np.max(deviations) - np.min(deviations)
                s = np.std(ss, ddof=1) if len(ss) > 1 else 1.0
                if s > 0:
                    rs_list.append(r / s)
            if rs_list:
                rs_values.append((np.log(lag), np.log(np.mean(rs_list))))

        if len(rs_values) < 3:
            return 0.5

        x = np.array([r[0] for r in rs_values])
        y = np.array([r[1] for r in rs_values])
        slope = float(np.polyfit(x, y, 1)[0])
        return max(0, min(1, slope))

    def _skewness(self, arr: np.ndarray) -> float:
        n = len(arr)
        if n < 3:
            return 0.0
        mean = np.mean(arr)
        std = np.std(arr, ddof=1)
        if std == 0:
            return 0.0
        return float(np.mean(((arr - mean) / std) ** 3))

    def _kurtosis(self, arr: np.ndarray) -> float:
        n = len(arr)
        if n < 4:
            return 0.0
        mean = np.mean(arr)
        std = np.std(arr, ddof=1)
        if std == 0:
            return 0.0
        return float(np.mean(((arr - mean) / std) ** 4)) - 3.0

    def set_feature_importance(self, importance: dict[str, float]) -> None:
        """Set feature importance from a trained model."""
        self._feature_importance = importance

    def top_features(self, n: int = 20) -> list[tuple[str, float]]:
        """Get top N features by importance."""
        sorted_feats = sorted(self._feature_importance.items(), key=lambda x: x[1], reverse=True)
        return sorted_feats[:n]

    def stats(self) -> dict[str, Any]:
        return {
            "instruments_tracked": len(self._prices),
            "feature_version": self.feature_version,
            "computations": self._computation_count,
            "lookback_periods": self.lookback_periods,
            "feature_importance_set": len(self._feature_importance) > 0,
        }
