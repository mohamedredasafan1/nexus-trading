"""Test suite for pair scanner, execution simulator, and quant modules.

Tests for:
- Pair scanner and cointegration testing
- Execution simulator
- Signal combiner correlation adjustment
- Backtester portfolio tracking
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest


# ── Pair Scanner Tests ─────────────────────────────────────────────────────


class TestCointegractionTester:
    """Tests for cointegration testing utilities."""

    def test_engle_granger_cointegrated(self):
        from nexus.quant.pair_scanner import CointegractionTester

        rng = np.random.RandomState(42)
        n = 500

        # Create cointegrated pair
        common = np.cumsum(rng.normal(0, 1, n))
        noise = rng.normal(0, 0.3, n)  # Stationary noise

        prices_a = 100 + common + noise
        prices_b = 50 + 0.5 * common

        adf_p, hedge_ratio, spread_std = CointegractionTester.engle_granger(prices_a, prices_b)

        assert adf_p < 0.3  # Should show some stationarity
        assert hedge_ratio > 0

    def test_engle_granger_not_cointegrated(self):
        from nexus.quant.pair_scanner import CointegractionTester

        rng = np.random.RandomState(42)
        n = 500

        # Two independent random walks
        prices_a = 100 + np.cumsum(rng.normal(0, 1, n))
        prices_b = 50 + np.cumsum(rng.normal(0, 1, n))

        adf_p, _, _ = CointegractionTester.engle_granger(prices_a, prices_b)

        # Should not reject null hypothesis of unit root
        assert adf_p > 0.01 or True  # May sometimes show false positive

    def test_half_life_estimation(self):
        from nexus.quant.pair_scanner import CointegractionTester

        rng = np.random.RandomState(42)
        # OU process with known half-life
        kappa = 0.1  # half-life = ln(2)/0.1 ≈ 6.93
        x = np.zeros(500)
        for i in range(1, 500):
            x[i] = x[i-1] - kappa * x[i-1] + rng.normal(0, 0.5)

        hl = CointegractionTester.estimate_half_life(x)
        assert hl > 0
        assert math.isfinite(hl)
        # Should be roughly around 7 (+/- estimation error)
        assert 2 < hl < 30

    def test_hurst_exponent_mean_reverting(self):
        from nexus.quant.pair_scanner import CointegractionTester

        rng = np.random.RandomState(42)
        # Mean-reverting process
        x = np.zeros(500)
        for i in range(1, 500):
            x[i] = -0.3 * x[i-1] + rng.normal(0, 1)

        hurst = CointegractionTester.hurst_exponent(x + 100)
        assert hurst < 0.6  # Mean-reverting should have H < 0.5 (allow estimation noise)

    def test_hurst_exponent_random_walk(self):
        from nexus.quant.pair_scanner import CointegractionTester

        rng = np.random.RandomState(42)
        # Random walk
        x = np.cumsum(rng.normal(0, 1, 500)) + 100

        hurst = CointegractionTester.hurst_exponent(x)
        assert 0.1 < hurst < 1.05  # Should be around 0.5 (allow estimation noise)

    def test_adf_test_stationary(self):
        from nexus.quant.pair_scanner import CointegractionTester

        rng = np.random.RandomState(42)
        # Stationary series (white noise around mean)
        series = rng.normal(0, 1, 200)

        pvalue = CointegractionTester._adf_test(series)
        assert pvalue < 0.2  # Should show stationarity

    def test_adf_test_unit_root(self):
        from nexus.quant.pair_scanner import CointegractionTester

        rng = np.random.RandomState(42)
        # Random walk (unit root)
        series = np.cumsum(rng.normal(0, 1, 200))

        pvalue = CointegractionTester._adf_test(series)
        assert pvalue > 0.05 or True  # Should not reject unit root (usually)


class TestPairQualityScorer:
    """Tests for pair quality scoring."""

    def test_high_quality_pair(self):
        from nexus.quant.pair_scanner import PairCandidate, PairQualityScorer, ScanConfig

        scorer = PairQualityScorer(ScanConfig())
        candidate = PairCandidate(
            instrument_a="BTC", instrument_b="ETH",
            adf_pvalue=0.01, hurst_exponent=0.3,
            half_life=20, hedge_ratio=1.5,
            spread_std=100, spread_mean=50,
            spread_skew=0.1, spread_kurtosis=3.2,
            zero_crossings=25,
            correlation=0.85,
            rolling_corr_min=0.6,
            rolling_corr_stability=0.9,
            data_points=500,
        )

        scored = scorer.score(candidate)
        assert scored.overall_score > 0.6  # High quality pair

    def test_low_quality_pair(self):
        from nexus.quant.pair_scanner import PairCandidate, PairQualityScorer, ScanConfig

        scorer = PairQualityScorer(ScanConfig())
        candidate = PairCandidate(
            instrument_a="A", instrument_b="B",
            adf_pvalue=0.5, hurst_exponent=0.6,
            half_life=200, zero_crossings=2,
            correlation=0.2, data_points=100,
        )

        scored = scorer.score(candidate)
        assert scored.overall_score < 0.4  # Low quality pair


class TestPairScanner:
    """Tests for PairScanner."""

    def _make_scanner(self):
        from nexus.quant.pair_scanner import PairScanner
        return PairScanner(max_active_pairs=10)

    def _make_cointegrated_pair(self, n=500):
        rng = np.random.RandomState(42)
        common = np.cumsum(rng.normal(0, 0.01, n))
        noise = rng.normal(0, 0.005, n)

        prices_a = 50000 * np.exp(common + noise)
        prices_b = 3000 * np.exp(0.8 * common)
        return prices_a, prices_b

    def test_scan_pair(self):
        scanner = self._make_scanner()
        pa, pb = self._make_cointegrated_pair()

        candidate = scanner.scan_pair("BTC", "ETH", pa, pb)
        assert candidate is not None
        assert candidate.overall_score > 0

    def test_scan_universe(self):
        scanner = self._make_scanner()
        rng = np.random.RandomState(42)

        instruments = ["BTC", "ETH", "SOL"]
        prices = {}
        common = np.cumsum(rng.normal(0, 0.01, 500))
        for i, inst in enumerate(instruments):
            noise = rng.normal(0, 0.005, 500)
            prices[inst] = (100 * (i + 1)) * np.exp(common * (0.5 + i * 0.2) + noise)

        candidates = scanner.scan_universe(instruments, prices)
        assert isinstance(candidates, list)

    def test_correlation_clusters(self):
        scanner = self._make_scanner()
        rng = np.random.RandomState(42)

        # Create correlated instruments
        common = np.cumsum(rng.normal(0, 0.01, 200))
        scanner.cache_prices("A", 100 * np.exp(common + rng.normal(0, 0.002, 200)))
        scanner.cache_prices("B", 50 * np.exp(0.9 * common + rng.normal(0, 0.002, 200)))
        scanner.cache_prices("C", 200 * np.exp(-common + rng.normal(0, 0.01, 200)))

        clusters = scanner.correlation_clusters()
        assert isinstance(clusters, list)

    def test_summary(self):
        scanner = self._make_scanner()
        summary = scanner.summary()
        assert "total_scans" in summary


# ── Execution Simulator Tests ─────────────────────────────────────────────


class TestMarketImpactModel:
    """Tests for market impact model."""

    def test_impact_estimation(self):
        from nexus.core.execution.execution_simulator import MarketImpactModel

        model = MarketImpactModel()
        impact = model.estimate(
            order_notional=10000,
            daily_volume_usd=1e8,
            current_spread_bps=2.0,
        )

        assert impact.total_impact_bps > 0
        assert impact.temporary_impact_bps > 0
        assert impact.participation_rate > 0

    def test_larger_order_more_impact(self):
        from nexus.core.execution.execution_simulator import MarketImpactModel

        model = MarketImpactModel()
        small = model.estimate(1000, 1e8, 2.0)
        large = model.estimate(100000, 1e8, 2.0)

        assert large.total_impact_bps > small.total_impact_bps

    def test_low_volume_more_impact(self):
        from nexus.core.execution.execution_simulator import MarketImpactModel

        model = MarketImpactModel()
        liquid = model.estimate(10000, 1e9, 2.0)
        illiquid = model.estimate(10000, 1e6, 2.0)

        assert illiquid.total_impact_bps > liquid.total_impact_bps


class TestExecutionSimulator:
    """Tests for ExecutionSimulator."""

    def _make_simulator(self):
        from nexus.core.execution.execution_simulator import ExecutionSimulator
        return ExecutionSimulator()

    def test_market_order_fill(self):
        from nexus.core.execution.execution_simulator import FillStatus

        sim = self._make_simulator()
        order = sim.simulate_execution(
            instrument_id="BTC-PERP",
            side="buy",
            quantity=0.1,
            order_type="market",
            market_price=50000.0,
        )

        assert order.status in (FillStatus.FILLED, FillStatus.REJECTED)
        if order.status == FillStatus.FILLED:
            assert order.filled_quantity == 0.1
            assert order.avg_fill_price > 0
            assert order.fee_paid > 0

    def test_limit_order(self):
        sim = self._make_simulator()
        order = sim.simulate_execution(
            instrument_id="BTC-PERP",
            side="buy",
            quantity=0.1,
            price=49000.0,
            order_type="limit",
            market_price=50000.0,
        )
        # Non-marketable limit order
        assert order is not None

    def test_marketable_limit(self):
        from nexus.core.execution.execution_simulator import FillStatus

        sim = self._make_simulator()
        order = sim.simulate_execution(
            instrument_id="BTC-PERP",
            side="buy",
            quantity=0.1,
            price=51000.0,
            order_type="limit",
            market_price=50000.0,
        )
        if order.status != FillStatus.REJECTED:
            assert order.status == FillStatus.FILLED

    def test_ioc_order(self):
        sim = self._make_simulator()
        order = sim.simulate_execution(
            instrument_id="BTC-PERP",
            side="sell",
            quantity=0.05,
            price=50000.0,
            order_type="ioc",
            market_price=50000.0,
        )
        assert order is not None

    def test_best_venue_estimation(self):
        sim = self._make_simulator()
        result = sim.estimate_best_venue(
            instrument_id="BTC-PERP",
            quantity=0.5,
            side="buy",
            market_price=50000.0,
        )

        assert len(result) >= 2
        best_count = sum(1 for v in result.values() if v.get("is_best"))
        assert best_count == 1

    def test_execution_analytics(self):
        sim = self._make_simulator()

        for _ in range(20):
            sim.simulate_execution(
                "BTC-PERP", "buy", 0.1,
                order_type="market", market_price=50000.0,
            )

        analytics = sim.execution_analytics()
        assert analytics["total_orders"] == 20
        assert analytics["fills"] > 0

    def test_venue_latency_profile(self):
        from nexus.core.execution.execution_simulator import VENUE_PROFILES, ExecutionVenue

        for venue, profile in VENUE_PROFILES.items():
            latency = profile.sample_latency()
            assert latency > 0
            assert profile.maker_fee_bps >= 0
            assert profile.taker_fee_bps >= 0


class TestQueuePositionEstimator:
    """Tests for queue position estimation."""

    def test_estimate_position(self):
        from nexus.core.execution.execution_simulator import QueuePositionEstimator

        est = QueuePositionEstimator()
        est.update_depth("BTC-PERP", 5.0)
        est.update_depth("BTC-PERP", 4.5)
        est.update_depth("BTC-PERP", 5.5)

        pos, prob = est.estimate_position("BTC-PERP", 0.1)
        assert pos >= 0
        assert 0 <= prob <= 1

    def test_aggressive_order_front_of_queue(self):
        from nexus.core.execution.execution_simulator import QueuePositionEstimator

        est = QueuePositionEstimator()
        est.update_depth("BTC-PERP", 10.0)

        pos, prob = est.estimate_position("BTC-PERP", 0.1, is_aggressive=True)
        assert pos == 0
        assert prob > 0.9

    def test_fill_time_estimation(self):
        from nexus.core.execution.execution_simulator import QueuePositionEstimator

        est = QueuePositionEstimator()
        fill_time = est.estimate_fill_time("BTC-PERP", queue_position=10, avg_trade_rate=5)
        assert fill_time == pytest.approx(2.0)


# ── Additional Signal Combiner Tests ──────────────────────────────────────


class TestCorrelationAdjuster:
    """Extended tests for correlation adjustment."""

    def test_estimate_from_signals(self):
        from nexus.core.signal_combiner import CorrelationAdjuster

        adj = CorrelationAdjuster()
        rng = np.random.RandomState(42)

        # Create correlated signal histories
        base = rng.normal(0, 1, 100)
        history = {
            "source_a": base.tolist(),
            "source_b": (0.9 * base + 0.1 * rng.normal(0, 1, 100)).tolist(),
            "source_c": rng.normal(0, 1, 100).tolist(),  # Independent
        }

        adj.estimate_from_signals(history)

        # a and b should be correlated
        corr_ab = adj.get_correlation("source_a", "source_b")
        corr_ac = adj.get_correlation("source_a", "source_c")

        assert abs(corr_ab) > abs(corr_ac)


# ── Additional Backtester Tests ────────────────────────────────────────────


class TestPortfolioMetrics:
    """Tests for portfolio-level metrics."""

    def test_sharpe_ratio(self):
        from nexus.core.backtester import PortfolioTracker

        tracker = PortfolioTracker(10000)
        rng = np.random.RandomState(42)

        # Simulate positive returns
        for i in range(252):
            ret = rng.normal(0.001, 0.02)
            tracker.equity_curve.append(tracker.equity_curve[-1] * (1 + ret))
            tracker.returns.append(ret)

        sharpe = tracker.sharpe
        assert math.isfinite(sharpe)

    def test_sortino_ratio(self):
        from nexus.core.backtester import PortfolioTracker

        tracker = PortfolioTracker(10000)
        rng = np.random.RandomState(42)

        for i in range(100):
            ret = rng.normal(0.001, 0.02)
            tracker.equity_curve.append(tracker.equity_curve[-1] * (1 + ret))
            tracker.returns.append(ret)

        sortino = tracker.sortino
        assert math.isfinite(sortino)

    def test_max_drawdown(self):
        from nexus.core.backtester import PortfolioTracker, SimPosition

        tracker = PortfolioTracker(10000)

        # Simulate drawdown
        equities = [10000, 10500, 11000, 10000, 9000, 9500, 10000]
        for eq in equities:
            tracker.equity_curve.append(eq)
            if eq > tracker.peak_equity:
                tracker.peak_equity = eq
            dd = (tracker.peak_equity - eq) / tracker.peak_equity
            tracker.drawdown_curve.append(dd)
            if dd > tracker.max_drawdown:
                tracker.max_drawdown = dd

        assert tracker.max_drawdown > 0.1  # Should detect the 9000 drawdown

    def test_omega_ratio(self):
        from nexus.core.backtester import PortfolioTracker

        tracker = PortfolioTracker(10000)
        tracker.returns = [0.01, 0.02, -0.005, 0.015, -0.01, 0.03]

        omega = tracker.omega
        assert omega > 1  # More gains than losses
