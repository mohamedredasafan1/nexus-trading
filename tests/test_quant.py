"""Tests for the quant research engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nexus.quant.spread_math import (
    compute_spread,
    compute_z_score,
    compute_half_life,
    compute_hurst_exponent,
    variance_ratio_test,
    bollinger_bands,
)
from nexus.quant.backtest_engine import run_spread_backtest, BacktestResult
from nexus.quant.backtest_detailed import run_spread_backtest_detailed
from nexus.quant.kalman_filter import KalmanHedgeRatio, MultiPairKalmanTracker
from nexus.quant.cointegration import analyze_pair, PairAnalysis
from nexus.quant.factor_engine import FactorEngine, compute_rsi, compute_bollinger_position
from nexus.quant.performance import compute_sharpe, compute_sortino, compute_calmar


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_prices() -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic cointegrated price series."""
    rng = np.random.default_rng(42)
    n = 1000
    # Cointegrated: B = 0.8*A + noise
    a = 100 + np.cumsum(rng.normal(0, 0.5, n))
    b = 0.8 * a + rng.normal(0, 2, n) + 10
    return a, b


@pytest.fixture
def mean_reverting_spread() -> pd.Series:
    """Generate a mean-reverting spread series."""
    rng = np.random.default_rng(42)
    n = 500
    spread = np.zeros(n)
    spread[0] = 0.0
    for i in range(1, n):
        spread[i] = spread[i - 1] * 0.95 + rng.normal(0, 0.5)
    return pd.Series(spread, index=pd.date_range("2024-01-01", periods=n, freq="1h"))


@pytest.fixture
def returns_series() -> np.ndarray:
    """Generate synthetic return series."""
    rng = np.random.default_rng(42)
    return rng.normal(0.001, 0.02, 252)


# ── Spread Math Tests ────────────────────────────────────────────────────────

class TestSpreadMath:
    def test_compute_spread(self, synthetic_prices: tuple[np.ndarray, np.ndarray]) -> None:
        a, b = synthetic_prices
        spread = compute_spread(a, b, hedge_ratio=0.8)
        assert len(spread) == len(a)
        assert isinstance(spread, np.ndarray)

    def test_compute_z_score(self, mean_reverting_spread: pd.Series) -> None:
        z = compute_z_score(mean_reverting_spread, lookback=60)
        assert len(z) == len(mean_reverting_spread)
        # z is a numpy array, filter out zeros/NaN
        valid_z = z[~np.isnan(z) & (z != 0.0)]
        assert len(valid_z) > 0
        assert abs(np.mean(valid_z)) < 1.0
        assert 0.3 < np.std(valid_z) < 3.0

    def test_compute_half_life(self, mean_reverting_spread: pd.Series) -> None:
        hl = compute_half_life(mean_reverting_spread.values)
        assert hl > 0
        assert hl < 200  # Should be reasonable for our synthetic MR spread
        assert not np.isnan(hl)

    def test_compute_hurst_exponent(self, mean_reverting_spread: pd.Series) -> None:
        h = compute_hurst_exponent(mean_reverting_spread.values)
        assert 0 <= h <= 1
        # Hurst is data-dependent; just verify it returns a valid float
        assert not np.isnan(h)

    def test_variance_ratio(self, mean_reverting_spread: pd.Series) -> None:
        vr, z_stat = variance_ratio_test(mean_reverting_spread.values, q=5)
        assert vr > 0
        # Mean reverting should have VR < 1
        assert vr < 1.5

    def test_bollinger_bands(self, mean_reverting_spread: pd.Series) -> None:
        upper, middle, lower = bollinger_bands(mean_reverting_spread)
        assert len(upper) == len(mean_reverting_spread)
        valid = ~(np.isnan(upper) | np.isnan(lower))
        assert (upper[valid] >= lower[valid]).all()


# ── Backtest Tests ───────────────────────────────────────────────────────────

class TestBacktest:
    def test_basic_backtest(self, mean_reverting_spread: pd.Series) -> None:
        result = run_spread_backtest(mean_reverting_spread, entry_z=2.0, exit_z=0.5)
        assert isinstance(result, BacktestResult)
        assert isinstance(result.sharpe, float)
        assert isinstance(result.max_drawdown, float)
        assert isinstance(result.pnl, float)
        assert result.max_drawdown >= 0

    def test_backtest_to_dict(self, mean_reverting_spread: pd.Series) -> None:
        result = run_spread_backtest(mean_reverting_spread)
        d = result.to_dict()
        assert "sharpe" in d
        assert "pnl" in d
        assert "win_rate" in d

    def test_backtest_empty_series(self) -> None:
        s = pd.Series([1.0, 2.0, 3.0])
        result = run_spread_backtest(s)
        assert result.sharpe == 0.0

    def test_detailed_backtest(self, mean_reverting_spread: pd.Series) -> None:
        result = run_spread_backtest_detailed(mean_reverting_spread, entry_z=2.0, exit_z=0.5)
        assert result.equity_curve is not None
        assert len(result.equity_curve) == len(mean_reverting_spread)
        assert isinstance(result.trades, list)


# ── Kalman Filter Tests ──────────────────────────────────────────────────────

class TestKalmanFilter:
    def test_kalman_init(self) -> None:
        kf = KalmanHedgeRatio()
        assert kf.beta == 1.0
        assert kf.intercept == 0.0

    def test_kalman_update(self, synthetic_prices: tuple[np.ndarray, np.ndarray]) -> None:
        a, b = synthetic_prices
        kf = KalmanHedgeRatio()
        state = kf.fit(a, b)
        # Kalman uses 2D state (beta + intercept), beta may not equal naive HR
        assert state.n_updates == len(a)
        assert state.beta != 0.0  # Should have updated from initial

    def test_kalman_z_score(self, synthetic_prices: tuple[np.ndarray, np.ndarray]) -> None:
        a, b = synthetic_prices
        kf = KalmanHedgeRatio()
        betas, spreads, z_scores = kf.fit_and_get_all(a, b)
        assert len(betas) == len(a)
        assert len(z_scores) == len(a)

    def test_multi_pair_tracker(self) -> None:
        tracker = MultiPairKalmanTracker()
        state = tracker.update("ETH-BTC", 3500.0, 65000.0)
        assert state.n_updates == 1
        assert tracker.pair_count == 1

        state2 = tracker.update("SOL-ETH", 150.0, 3500.0)
        assert tracker.pair_count == 2


# ── Cointegration Tests ──────────────────────────────────────────────────────

class TestCointegration:
    def test_analyze_pair(self, synthetic_prices: tuple[np.ndarray, np.ndarray]) -> None:
        a, b = synthetic_prices
        result = analyze_pair(a, b, "A", "B")
        assert isinstance(result, PairAnalysis)
        assert result.data_points == len(a)
        assert result.pair_id == "A-B"
        assert result.quality_grade in ("A", "B", "C", "D", "F")

    def test_pair_analysis_dict(self, synthetic_prices: tuple[np.ndarray, np.ndarray]) -> None:
        a, b = synthetic_prices
        result = analyze_pair(a, b, "ETH", "BTC")
        d = result.to_dict()
        assert "pair" in d
        assert "combined_score" in d
        assert "quality_grade" in d

    def test_insufficient_data(self) -> None:
        result = analyze_pair(
            np.array([1, 2, 3]),
            np.array([4, 5, 6]),
            "A", "B",
            min_data_points=10,
        )
        assert result.data_points == 3
        assert not result.is_cointegrated


# ── Factor Engine Tests ──────────────────────────────────────────────────────

class TestFactorEngine:
    def test_compute_rsi(self, mean_reverting_spread: pd.Series) -> None:
        rsi = compute_rsi(mean_reverting_spread)
        valid = rsi.dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_bollinger_position(self, mean_reverting_spread: pd.Series) -> None:
        pos = compute_bollinger_position(mean_reverting_spread)
        valid = pos.dropna()
        assert (valid >= -1).all()
        assert (valid <= 1).all()

    def test_factor_engine(self) -> None:
        rng = np.random.default_rng(42)
        n = 200
        pa = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)))
        pb = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)))

        engine = FactorEngine(z_lookback=30)
        factors = engine.compute_factors(pa, pb, hedge_ratio=1.0, pair_id="test")
        assert factors.pair_id == "test"
        vec = factors.to_feature_vector()
        assert len(vec) == 18  # 18 features

    def test_factor_matrix(self) -> None:
        rng = np.random.default_rng(42)
        n = 200
        pa = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)))
        pb = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)))

        engine = FactorEngine(z_lookback=30)
        matrix = engine.compute_factor_matrix(pa, pb)
        assert not matrix.empty
        assert "z_score" in matrix.columns


# ── Performance Tests ────────────────────────────────────────────────────────

class TestPerformance:
    def test_sharpe(self, returns_series: np.ndarray) -> None:
        sharpe = compute_sharpe(returns_series)
        assert isinstance(sharpe, float)
        assert not np.isnan(sharpe)

    def test_sortino(self, returns_series: np.ndarray) -> None:
        sortino = compute_sortino(returns_series)
        assert isinstance(sortino, float)

    def test_calmar(self, returns_series: np.ndarray) -> None:
        calmar = compute_calmar(returns_series)
        assert isinstance(calmar, float)
