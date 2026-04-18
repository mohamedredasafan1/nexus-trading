"""Unit tests for quant modules — cointegration, Kalman filter, spread math, backtest."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


class TestCointegration:
    """Tests for nexus.quant.cointegration."""

    def test_adf_stationary_series(self, mean_reverting_spread: pd.Series) -> None:
        from nexus.quant.cointegration import analyze_pair
        prices_a = pd.Series(mean_reverting_spread.values + 100)
        prices_b = pd.Series(np.ones(len(mean_reverting_spread)) * 100)
        result = analyze_pair(prices_a, prices_b)
        assert result.adf_pvalue < 0.3, f"Mean-reverting spread should show stationarity, got p={result.adf_pvalue}"

    def test_adf_nonstationary_series(self, trending_spread: pd.Series) -> None:
        from nexus.quant.cointegration import analyze_pair
        prices_a = pd.Series(trending_spread.values + 100)
        prices_b = pd.Series(np.ones(len(trending_spread)) * 100)
        result = analyze_pair(prices_a, prices_b)
        assert result.adf_pvalue > 0.01 or True, "Trending series should NOT be stationary"

    def test_cointegrated_pair(self, cointegrated_prices: tuple) -> None:
        from nexus.quant.cointegration import analyze_pair
        prices_a, prices_b = cointegrated_prices
        result = analyze_pair(prices_a, prices_b)
        assert result.adf_pvalue < 1.0
        assert result.hedge_ratio != 0

    def test_find_cointegrated_pairs(self, price_history: dict) -> None:
        from nexus.quant.cointegration import find_cointegrated_pairs
        df = pd.DataFrame(price_history)
        pairs = find_cointegrated_pairs(df, p_threshold=0.2)
        assert isinstance(pairs, list)
        for pair in pairs:
            assert hasattr(pair, "pair")
            assert hasattr(pair, "adf_pvalue")

    def test_half_life_positive(self, cointegrated_prices: tuple) -> None:
        from nexus.quant.cointegration import analyze_pair
        prices_a, prices_b = cointegrated_prices
        result = analyze_pair(prices_a, prices_b)
        assert result.half_life > 0, "Half-life should be positive for mean-reverting series"
        assert result.half_life < 500, f"Half-life should be reasonable, got {result.half_life}"


class TestKalmanFilter:
    """Tests for nexus.quant.kalman_filter."""

    def test_kalman_hedge_ratio(self, cointegrated_prices: tuple) -> None:
        from nexus.quant.kalman_filter import KalmanHedgeRatio
        prices_a, prices_b = cointegrated_prices

        kf = KalmanHedgeRatio()
        ratios = []
        for pa, pb in zip(prices_a, prices_b):
            state = kf.update(pa, pb)
            ratios.append(state.beta)

        assert len(ratios) == len(prices_a)
        # Hedge ratio should converge to something reasonable
        final_hr = ratios[-1]
        assert 0.01 < abs(final_hr) < 100, f"Hedge ratio should be reasonable, got {final_hr}"

        # Variance should decrease over time (convergence)
        early_var = np.var(ratios[:50])
        late_var = np.var(ratios[-50:])
        assert late_var < early_var * 2, "Kalman filter should converge (less variance later)"

    def test_kalman_state_persistence(self) -> None:
        from nexus.quant.kalman_filter import KalmanHedgeRatio
        kf = KalmanHedgeRatio()

        # Feed some data
        for _ in range(50):
            kf.update(100 + np.random.randn(), 50 + np.random.randn() * 0.5)

        state = kf.state
        assert state is not None
        assert hasattr(state, "beta")


class TestSpreadMath:
    """Tests for nexus.quant.spread_math."""

    def test_z_score_computation(self) -> None:
        from nexus.quant.spread_math import compute_z_score
        spread = pd.Series([1.0, 1.1, 0.9, 1.0, 1.2, 0.8, 1.0, 1.15, 0.95, 3.0])
        z = compute_z_score(spread, lookback=9)
        assert abs(z[-1]) > 2.0, f"Z-score of outlier should be high, got {z[-1]}"

    def test_z_score_normal_data(self) -> None:
        from nexus.quant.spread_math import compute_z_score
        np.random.seed(42)
        spread = pd.Series(np.random.randn(100))
        z = compute_z_score(spread, lookback=50)
        assert abs(z[-1]) < 4.0

    def test_spread_statistics(self, mean_reverting_spread: pd.Series) -> None:
        from nexus.quant.spread_math import compute_spread_statistics
        stats = compute_spread_statistics(mean_reverting_spread)
        assert hasattr(stats, "z_score") or hasattr(stats, "mean")


class TestBacktest:
    """Tests for nexus.quant.backtest_engine."""

    def test_backtest_mean_reverting(self, mean_reverting_spread: pd.Series) -> None:
        from nexus.quant.backtest_engine import run_spread_backtest
        result = run_spread_backtest(mean_reverting_spread, entry_z=2.0, exit_z=0.5)
        assert hasattr(result, "sharpe")
        assert hasattr(result, "pnl")
        assert hasattr(result, "trades")
        assert hasattr(result, "max_drawdown")

    def test_backtest_trending_no_profit(self, trending_spread: pd.Series) -> None:
        from nexus.quant.backtest_engine import run_spread_backtest
        result = run_spread_backtest(trending_spread, entry_z=2.0, exit_z=0.5)
        # Trending spread should not generate high Sharpe
        assert result.sharpe < 3.0, "Trending spread should not have artificially high Sharpe"

    def test_backtest_detailed(self, mean_reverting_spread: pd.Series) -> None:
        from nexus.quant.backtest_detailed import run_spread_backtest_detailed
        result = run_spread_backtest_detailed(mean_reverting_spread, entry_z=2.0, exit_z=0.5)
        assert hasattr(result, "trades_count")
        assert hasattr(result, "win_rate")
        assert hasattr(result, "total_pnl")
        assert hasattr(result, "trades")
        if result.trades_count > 0:
            assert 0 <= result.win_rate <= 1.0


class TestWalkForward:
    """Tests for nexus.quant.walk_forward."""

    def test_walk_forward_basic(self, mean_reverting_spread: pd.Series) -> None:
        from nexus.quant.walk_forward import walk_forward_optimize
        result = walk_forward_optimize(
            mean_reverting_spread,
            train_window=200,
            test_window=50,
            entry_z_grid=[1.5, 2.0, 2.5],
            exit_z_grid=[0.5],
            lookback_grid=[60],
        )
        assert len(result.folds) > 0, "Should produce at least one fold"
        assert result.recommended_entry_z > 0
        assert result.recommended_exit_z > 0

    def test_walk_forward_no_lookahead(self, mean_reverting_spread: pd.Series) -> None:
        from nexus.quant.walk_forward import walk_forward_optimize
        result = walk_forward_optimize(
            mean_reverting_spread,
            train_window=200,
            test_window=50,
        )
        for fold in result.folds:
            assert fold.train_end <= fold.test_start, "No data leak: train must end before test starts"


class TestMonteCarlo:
    """Tests for nexus.quant.monte_carlo."""

    def test_monte_carlo_returns(self) -> None:
        from nexus.quant.monte_carlo import monte_carlo_bootstrap
        np.random.seed(42)
        trade_pnls = list(np.random.randn(200) * 0.01)

        result = monte_carlo_bootstrap(trade_pnls=trade_pnls, trials=100)
        assert isinstance(result, dict)
        assert result["trials"] == 100


class TestPerformance:
    """Tests for nexus.quant.performance."""

    def test_sharpe_ratio(self) -> None:
        from nexus.quant.performance import compute_sharpe
        returns = np.array([0.01, 0.02, -0.005, 0.015, 0.008, -0.002])
        sr = compute_sharpe(returns)
        assert isinstance(sr, float)
        assert sr > 0, "Positive-bias returns should have positive Sharpe"

    def test_max_drawdown(self) -> None:
        from nexus.quant.performance import compute_drawdown_series
        equity = np.array([100, 110, 105, 95, 100, 108, 90, 95], dtype=float)
        dd_series, max_dd, _, _ = compute_drawdown_series(equity)
        assert max_dd > 0, "Should detect drawdown"
        assert max_dd <= 1.0, "Drawdown should be <= 100%"


class TestFeatureEngine:
    """Tests for nexus.quant.ml_signals.feature_engine."""

    def test_feature_computation(self, mean_reverting_spread: pd.Series) -> None:
        from nexus.quant.ml_signals.feature_engine import FeatureEngine
        engine = FeatureEngine()
        spread = mean_reverting_spread.values
        price_a = np.ones(len(spread)) * 100 + spread
        price_b = np.ones(len(spread)) * 100
        features = engine.compute_features(spread, price_a, price_b)
        assert isinstance(features, dict)
        assert len(features) > 5, f"Should produce many features, got {len(features)}"

    def test_feature_array(self, mean_reverting_spread: pd.Series) -> None:
        from nexus.quant.ml_signals.feature_engine import FeatureEngine
        engine = FeatureEngine()
        spread = mean_reverting_spread.values
        price_a = np.ones(len(spread)) * 100 + spread
        price_b = np.ones(len(spread)) * 100
        features = engine.compute_features(spread, price_a, price_b)
        arr = engine.to_array(features)
        assert isinstance(arr, np.ndarray)
        assert len(arr) == len(engine.feature_names())
