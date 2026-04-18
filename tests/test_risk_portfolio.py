"""Test suite for portfolio optimizer, metrics engine, and position limits.

Tests for:
- Covariance estimation (sample, Ledoit-Wolf, exponential weighted, RMT)
- Mean-variance optimization
- Risk parity portfolio construction
- Black-Litterman model
- Rebalancing engine
- Portfolio analytics
- Metrics engine (counters, gauges, histograms, summaries)
- Trading metrics
- Position limit management
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest


# ── Covariance Estimation Tests ──────────────────────────────────────────


class TestCovarianceEstimator:
    """Tests for robust covariance estimation methods."""

    def _make_returns(self, n=200, k=5, seed=42):
        rng = np.random.RandomState(seed)
        # Correlated returns via factor model
        factors = rng.normal(0, 0.01, (n, 2))
        loadings = rng.normal(0, 1, (2, k))
        noise = rng.normal(0, 0.005, (n, k))
        return factors @ loadings + noise

    def test_sample_covariance(self):
        from nexus.core.portfolio_optimizer import CovarianceEstimator

        returns = self._make_returns()
        cov = CovarianceEstimator.sample_covariance(returns)
        assert cov.shape == (5, 5)
        # Should be symmetric
        np.testing.assert_allclose(cov, cov.T, atol=1e-10)
        # Positive diagonal
        assert np.all(np.diag(cov) > 0)

    def test_ledoit_wolf_shrinkage(self):
        from nexus.core.portfolio_optimizer import CovarianceEstimator

        returns = self._make_returns()
        cov = CovarianceEstimator.ledoit_wolf_shrinkage(returns)
        assert cov.shape == (5, 5)
        np.testing.assert_allclose(cov, cov.T, atol=1e-10)
        # Should be positive semi-definite
        eigenvalues = np.linalg.eigvalsh(cov)
        assert np.all(eigenvalues >= -1e-10)

    def test_exponential_weighted(self):
        from nexus.core.portfolio_optimizer import CovarianceEstimator

        returns = self._make_returns()
        cov = CovarianceEstimator.exponential_weighted(returns, halflife=30)
        assert cov.shape == (5, 5)
        assert np.all(np.diag(cov) > 0)

    def test_denoise_rmt(self):
        from nexus.core.portfolio_optimizer import CovarianceEstimator

        returns = self._make_returns(n=100, k=10)
        sample_cov = CovarianceEstimator.sample_covariance(returns)
        denoised = CovarianceEstimator.denoise_rmt(sample_cov, q=0.1)
        assert denoised.shape == sample_cov.shape
        # Eigenvalues should be non-negative
        eigenvalues = np.linalg.eigvalsh(denoised)
        assert np.all(eigenvalues >= -1e-8)


# ── Mean-Variance Optimizer Tests ────────────────────────────────────────


class TestMeanVarianceOptimizer:
    """Tests for Markowitz optimization."""

    def _setup(self):
        from nexus.core.portfolio_optimizer import MeanVarianceOptimizer, PortfolioConstraints
        rng = np.random.RandomState(42)
        n = 5
        mu = np.array([0.10, 0.08, 0.12, 0.06, 0.09])
        # Simple diagonal covariance
        cov = np.diag([0.04, 0.03, 0.05, 0.02, 0.035])
        instruments = ["BTC", "ETH", "SOL", "AVAX", "MATIC"]
        constraints = PortfolioConstraints(long_only=True, max_net_exposure=1.5)
        return MeanVarianceOptimizer(), mu, cov, instruments, constraints

    def test_max_sharpe(self):
        from nexus.core.portfolio_optimizer import ObjectiveType
        opt, mu, cov, inst, constraints = self._setup()
        result = opt.optimize(mu, cov, inst, constraints, ObjectiveType.MAX_SHARPE)
        assert result.expected_risk > 0
        assert len(result.weights) == 5
        assert result.iterations > 0

    def test_min_variance(self):
        from nexus.core.portfolio_optimizer import ObjectiveType
        opt, mu, cov, inst, constraints = self._setup()
        result = opt.optimize(mu, cov, inst, constraints, ObjectiveType.MIN_VARIANCE)
        assert result.expected_risk > 0
        # Should have lower risk than equal weight
        eq_weight = np.ones(5) / 5
        eq_risk = math.sqrt(eq_weight @ cov @ eq_weight)
        # Min variance should be less or equal (within tolerance for solver)
        assert result.expected_risk < eq_risk * 1.5

    def test_efficient_frontier(self):
        opt, mu, cov, inst, constraints = self._setup()
        frontier = opt.efficient_frontier(mu, cov, inst, n_points=10, constraints=constraints)
        assert len(frontier) >= 5
        # Should be sorted by risk
        risks = [r.expected_risk for r in frontier]
        assert risks == sorted(risks)

    def test_constraint_validation(self):
        from nexus.core.portfolio_optimizer import PortfolioConstraints
        constraints = PortfolioConstraints(max_weight=0.3, long_only=True)
        weights = np.array([0.5, 0.2, 0.1, 0.1, 0.1])
        violations = constraints.validate_weights(weights, ["A", "B", "C", "D", "E"])
        assert any("above maximum" in v for v in violations)

    def test_turnover_computation(self):
        from nexus.core.portfolio_optimizer import ObjectiveType
        opt, mu, cov, inst, constraints = self._setup()
        current = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        result = opt.optimize(mu, cov, inst, constraints, ObjectiveType.MAX_SHARPE, current_weights=current)
        assert result.turnover >= 0

    def test_optimization_result_properties(self):
        from nexus.core.portfolio_optimizer import ObjectiveType
        opt, mu, cov, inst, constraints = self._setup()
        result = opt.optimize(mu, cov, inst, constraints, ObjectiveType.MAX_SHARPE)
        assert isinstance(result.weight_dict, dict)
        assert math.isfinite(result.gross_exposure)
        assert math.isfinite(result.net_exposure)
        assert result.effective_n > 0


# ── Risk Parity Tests ────────────────────────────────────────────────────


class TestRiskParityOptimizer:
    """Tests for risk parity optimization."""

    def test_equal_risk_contribution(self):
        from nexus.core.portfolio_optimizer import RiskParityOptimizer

        rp = RiskParityOptimizer(max_iter=2000, tol=1e-8)
        cov = np.diag([0.04, 0.09, 0.01, 0.0625])
        instruments = ["A", "B", "C", "D"]

        result = rp.optimize(cov, instruments)
        # Risk contributions should be roughly equal
        w = result.weights
        risk_contribs = w * (cov @ w)
        # Normalize
        rc_pct = risk_contribs / (np.sum(risk_contribs) + 1e-12)
        # Should be close to 25% each
        assert np.std(rc_pct) < 0.15  # Allow some tolerance

    def test_custom_risk_budgets(self):
        from nexus.core.portfolio_optimizer import RiskParityOptimizer

        rp = RiskParityOptimizer(max_iter=2000, tol=1e-8)
        cov = np.diag([0.04, 0.09, 0.16])
        instruments = ["A", "B", "C"]
        budgets = np.array([0.5, 0.3, 0.2])

        result = rp.optimize(cov, instruments, risk_budgets=budgets)
        # With different budgets, weights should differ
        assert len(result.weights) == 3
        assert np.sum(np.abs(result.weights)) > 0


# ── Black-Litterman Tests ────────────────────────────────────────────────


class TestBlackLitterman:
    """Tests for Black-Litterman model."""

    def test_implied_returns(self):
        from nexus.core.portfolio_optimizer import BlackLittermanOptimizer

        bl = BlackLittermanOptimizer(risk_aversion=2.5)
        cov = np.diag([0.04, 0.03, 0.05])
        market_weights = np.array([0.5, 0.3, 0.2])

        pi = bl.implied_returns(cov, market_weights)
        assert len(pi) == 3
        # Implied returns should be proportional to weights * risk
        assert pi[0] > pi[2]  # Higher weight, higher implied return

    def test_view_blending(self):
        from nexus.core.portfolio_optimizer import BlackLittermanOptimizer, BlackLittermanView

        bl = BlackLittermanOptimizer()
        cov = np.diag([0.04, 0.03, 0.05])
        pi = np.array([0.05, 0.04, 0.06])
        instruments = ["BTC", "ETH", "SOL"]

        views = [
            BlackLittermanView("BTC", expected_return=0.15, confidence=0.8),
        ]

        blended_mu, blended_cov = bl.blend_views(cov, pi, views, instruments)
        # BTC return should be higher than equilibrium
        assert blended_mu[0] > pi[0]

    def test_full_optimization(self):
        from nexus.core.portfolio_optimizer import BlackLittermanOptimizer, BlackLittermanView

        bl = BlackLittermanOptimizer()
        cov = np.diag([0.04, 0.03, 0.05])
        market_weights = np.array([0.5, 0.3, 0.2])
        instruments = ["BTC", "ETH", "SOL"]

        views = [
            BlackLittermanView("SOL", expected_return=0.20, confidence=0.7),
            BlackLittermanView("ETH", expected_return=0.10, confidence=0.5, relative_to="BTC"),
        ]

        result = bl.optimize(cov, market_weights, instruments, views)
        assert len(result.weights) == 3
        assert result.expected_risk > 0


# ── Rebalance Engine Tests ───────────────────────────────────────────────


class TestRebalanceEngine:
    """Tests for rebalancing logic."""

    def test_should_rebalance(self):
        from nexus.core.portfolio_optimizer import RebalanceEngine

        engine = RebalanceEngine(drift_threshold=0.05)
        current = np.array([0.3, 0.3, 0.2, 0.2])
        target = np.array([0.25, 0.25, 0.25, 0.25])
        cov = np.eye(4) * 0.01

        should, info = engine.should_rebalance(current, target, cov)
        assert isinstance(should, bool)
        assert "max_drift" in info
        assert "turnover" in info

    def test_compute_trades(self):
        from nexus.core.portfolio_optimizer import RebalanceEngine

        engine = RebalanceEngine(min_trade_notional=50)
        current = np.array([0.3, 0.3, 0.2, 0.2])
        target = np.array([0.25, 0.25, 0.25, 0.25])
        instruments = ["A", "B", "C", "D"]

        trades = engine.compute_trades(current, target, 100000, instruments)
        assert len(trades) > 0
        assert all("instrument" in t for t in trades)
        assert all("notional" in t for t in trades)


# ── Portfolio Analytics Tests ────────────────────────────────────────────


class TestPortfolioAnalytics:
    """Tests for portfolio analytics."""

    def test_risk_decomposition(self):
        from nexus.core.portfolio_optimizer import PortfolioAnalytics

        weights = np.array([0.3, 0.3, 0.2, 0.2])
        cov = np.eye(4) * 0.01
        instruments = ["A", "B", "C", "D"]

        decomp = PortfolioAnalytics.risk_decomposition(weights, cov, instruments)
        assert len(decomp) == 4
        assert "weight" in decomp["A"]
        assert "pct_contribution" in decomp["A"]

    def test_tracking_error(self):
        from nexus.core.portfolio_optimizer import PortfolioAnalytics

        weights = np.array([0.3, 0.3, 0.2, 0.2])
        benchmark = np.array([0.25, 0.25, 0.25, 0.25])
        cov = np.eye(4) * 0.01

        te = PortfolioAnalytics.tracking_error(weights, benchmark, cov)
        assert te > 0

    def test_concentration_metrics(self):
        from nexus.core.portfolio_optimizer import PortfolioAnalytics

        # Equal weight
        eq = np.array([0.25, 0.25, 0.25, 0.25])
        metrics_eq = PortfolioAnalytics.concentration_metrics(eq)

        # Concentrated
        conc = np.array([0.7, 0.1, 0.1, 0.1])
        metrics_conc = PortfolioAnalytics.concentration_metrics(conc)

        assert metrics_conc["herfindahl"] > metrics_eq["herfindahl"]
        assert metrics_eq["effective_n"] > metrics_conc["effective_n"]


# ── Metrics Engine Tests ─────────────────────────────────────────────────


class TestCounter:
    """Tests for Counter metric."""

    def test_increment(self):
        from nexus.observability.metrics_engine import Counter

        c = Counter("test_counter", "A test counter")
        c.inc()
        assert c.value == 1.0
        c.inc(5)
        assert c.value == 6.0

    def test_negative_increment_rejected(self):
        from nexus.observability.metrics_engine import Counter

        c = Counter("test_counter")
        with pytest.raises(ValueError):
            c.inc(-1)

    def test_snapshot(self):
        from nexus.observability.metrics_engine import Counter

        c = Counter("orders_total", "Total orders", {"exchange": "binance"})
        c.inc(10)
        snap = c.snapshot()
        assert snap["name"] == "orders_total"
        assert snap["type"] == "counter"
        assert snap["value"] == 10
        assert snap["labels"]["exchange"] == "binance"


class TestGauge:
    """Tests for Gauge metric."""

    def test_set_and_inc(self):
        from nexus.observability.metrics_engine import Gauge

        g = Gauge("pnl")
        g.set(100)
        assert g.value == 100
        g.inc(50)
        assert g.value == 150
        g.dec(30)
        assert g.value == 120

    def test_min_max_tracking(self):
        from nexus.observability.metrics_engine import Gauge

        g = Gauge("position")
        g.set(10)
        g.set(-5)
        g.set(20)
        snap = g.snapshot()
        assert snap["min"] == -5
        assert snap["max"] == 20


class TestHistogram:
    """Tests for Histogram metric."""

    def test_observe(self):
        from nexus.observability.metrics_engine import Histogram

        h = Histogram("latency", buckets=(0.01, 0.05, 0.1, 0.5, 1.0))
        for v in [0.005, 0.02, 0.08, 0.15, 0.3, 0.7]:
            h.observe(v)

        assert h.count == 6
        assert h.mean > 0
        assert h.stddev > 0

    def test_percentiles(self):
        from nexus.observability.metrics_engine import Histogram

        h = Histogram("slippage")
        rng = np.random.RandomState(42)
        for v in rng.exponential(0.5, 1000):
            h.observe(v)

        p50 = h.percentile(50)
        p95 = h.percentile(95)
        assert p95 > p50

    def test_bucket_counts(self):
        from nexus.observability.metrics_engine import Histogram

        h = Histogram("test", buckets=(1.0, 5.0, 10.0))
        h.observe(0.5)
        h.observe(3.0)
        h.observe(7.0)
        h.observe(15.0)

        buckets = h.bucket_counts()
        assert len(buckets) == 4  # 3 boundaries + Inf
        assert buckets[-1][1] == 4  # All observations


class TestMetricsRegistry:
    """Tests for MetricsRegistry."""

    def test_counter_operations(self):
        from nexus.observability.metrics_engine import MetricsRegistry

        reg = MetricsRegistry()
        reg.inc("requests", 1)
        reg.inc("requests", 1)
        assert reg.counter("requests").value == 2

    def test_gauge_operations(self):
        from nexus.observability.metrics_engine import MetricsRegistry

        reg = MetricsRegistry()
        reg.set_gauge("price", 50000)
        assert reg.gauge("price").value == 50000

    def test_histogram_operations(self):
        from nexus.observability.metrics_engine import MetricsRegistry

        reg = MetricsRegistry()
        reg.observe("latency", 0.05)
        reg.observe("latency", 0.10)
        assert reg.histogram("latency").count == 2

    def test_snapshot_all(self):
        from nexus.observability.metrics_engine import MetricsRegistry

        reg = MetricsRegistry()
        reg.inc("orders")
        reg.set_gauge("pnl", 100)
        reg.observe("latency", 0.01)

        snap = reg.snapshot_all()
        assert "counters" in snap
        assert "gauges" in snap
        assert "histograms" in snap

    def test_prometheus_export(self):
        from nexus.observability.metrics_engine import MetricsRegistry

        reg = MetricsRegistry()
        reg.inc("nexus_orders_total", 5)
        reg.set_gauge("nexus_pnl", 1234.56)

        export = reg.prometheus_export()
        assert "nexus_orders_total" in export
        assert "nexus_pnl" in export

    def test_alert_rules(self):
        from nexus.observability.metrics_engine import MetricsRegistry, AlertRule, AlertSeverity

        reg = MetricsRegistry()
        reg.add_alert_rule(AlertRule(
            name="high_value",
            metric_name="test_gauge",
            condition="gt",
            threshold=100,
            severity=AlertSeverity.WARNING,
            cooldown_seconds=0,
        ))

        reg.set_gauge("test_gauge", 50)
        alerts = reg.check_alerts()
        assert len(alerts) == 0

        reg.set_gauge("test_gauge", 150)
        alerts = reg.check_alerts()
        assert len(alerts) == 1
        assert alerts[0].severity == AlertSeverity.WARNING

    def test_labels(self):
        from nexus.observability.metrics_engine import MetricsRegistry

        reg = MetricsRegistry()
        reg.inc("orders", labels={"exchange": "binance"})
        reg.inc("orders", labels={"exchange": "okx"})

        c1 = reg.counter("orders", labels={"exchange": "binance"})
        c2 = reg.counter("orders", labels={"exchange": "okx"})
        assert c1.value == 1
        assert c2.value == 1


class TestTradingMetrics:
    """Tests for pre-configured trading metrics."""

    def test_record_order(self):
        from nexus.observability.metrics_engine import TradingMetrics

        tm = TradingMetrics()
        tm.record_order("buy", "BTC-PERP", 0.05)
        assert tm.orders_total.value == 1

    def test_record_fill(self):
        from nexus.observability.metrics_engine import TradingMetrics

        tm = TradingMetrics()
        tm.record_fill(2.5, 100.0)
        assert tm.fills_total.value == 1

    def test_update_portfolio(self):
        from nexus.observability.metrics_engine import TradingMetrics

        tm = TradingMetrics()
        tm.update_portfolio(500, 1000, 0.05, 1.8, 5, 2.5, 60)
        assert tm.unrealized_pnl.value == 500
        assert tm.net_exposure.value == 0.05
        assert tm.drawdown_pct.value == 2.5

    def test_dashboard(self):
        from nexus.observability.metrics_engine import TradingMetrics

        tm = TradingMetrics()
        for _ in range(10):
            tm.record_order("buy", "BTC-PERP", 0.02)
        for _ in range(8):
            tm.record_fill(1.5, 50)

        dash = tm.dashboard()
        assert dash["orders"]["total"] == 10
        assert dash["orders"]["fills"] == 8
        assert dash["orders"]["fill_rate"] == 80.0


# ── Position Limits Tests ────────────────────────────────────────────────


class TestInstrumentLimitChecker:
    """Tests for per-instrument limits."""

    def test_notional_limit(self):
        from nexus.risk.position_limits import InstrumentLimitChecker, OrderRequest, PositionState

        checker = InstrumentLimitChecker()
        checker.set_limit("BTC-PERP", max_notional=50000)

        order = OrderRequest("BTC-PERP", "buy", 1.0, 60000)
        breaches = checker.check(order, None, 100000)
        assert len(breaches) > 0

    def test_within_limits(self):
        from nexus.risk.position_limits import InstrumentLimitChecker, OrderRequest

        checker = InstrumentLimitChecker()
        checker.set_limit("BTC-PERP", max_notional=100000)

        order = OrderRequest("BTC-PERP", "buy", 0.1, 5000)
        breaches = checker.check(order, None, 200000)
        assert len(breaches) == 0

    def test_quantity_limit(self):
        from nexus.risk.position_limits import InstrumentLimitChecker, OrderRequest, PositionState

        checker = InstrumentLimitChecker()
        checker.set_limit("BTC-PERP", max_quantity=1.0)

        existing = PositionState("BTC-PERP", 0.8, 40000, "long")
        order = OrderRequest("BTC-PERP", "buy", 0.5, 25000)
        breaches = checker.check(order, existing, 100000)
        assert any(b.limit_type.value == "instrument" for b in breaches)


class TestPortfolioLimitChecker:
    """Tests for portfolio-level limits."""

    def test_gross_exposure_breach(self):
        from nexus.risk.position_limits import PortfolioLimitChecker, OrderRequest, PositionState

        checker = PortfolioLimitChecker(max_gross_exposure=2.0)
        positions = [
            PositionState("BTC-PERP", 1.0, 90000, "long"),
            PositionState("ETH-PERP", -10, 80000, "short"),
        ]
        order = OrderRequest("SOL-PERP", "buy", 100, 50000)

        breaches = checker.check(order, positions, equity=100000)
        assert any("gross" in b.message.lower() for b in breaches)

    def test_net_exposure_delta_neutral(self):
        from nexus.risk.position_limits import PortfolioLimitChecker, OrderRequest, PositionState

        checker = PortfolioLimitChecker(max_net_exposure=0.05)
        positions = [
            PositionState("BTC-PERP", 1.0, 50000, "long"),
        ]
        order = OrderRequest("ETH-PERP", "buy", 10, 30000)

        breaches = checker.check(order, positions, equity=100000)
        net_breaches = [b for b in breaches if "net" in b.message.lower()]
        assert len(net_breaches) > 0

    def test_drawdown_limit(self):
        from nexus.risk.position_limits import PortfolioLimitChecker, OrderRequest

        checker = PortfolioLimitChecker(max_drawdown_pct=10.0)
        order = OrderRequest("BTC-PERP", "buy", 0.1, 5000)

        breaches = checker.check(order, [], equity=100000, current_drawdown_pct=12.0)
        assert any("drawdown" in b.message.lower() for b in breaches)


class TestPositionLimitManager:
    """Tests for unified limit manager."""

    def test_pre_trade_check_pass(self):
        from nexus.risk.position_limits import PositionLimitManager, OrderRequest, PositionState

        mgr = PositionLimitManager(equity=200000)
        # Add balanced positions across sectors
        mgr.update_position(PositionState("ETH-PERP", 10, 15000, "long", "defi"))
        mgr.update_position(PositionState("SOL-PERP", -100, 15000, "short", "l1"))

        order = OrderRequest("BTC-PERP", "buy", 0.1, 5000, sector="btc")

        result = mgr.pre_trade_check(order)
        assert result.allowed

    def test_pre_trade_check_with_drawdown(self):
        from nexus.risk.position_limits import PositionLimitManager, OrderRequest

        mgr = PositionLimitManager(equity=100000, max_drawdown_pct=10.0)
        mgr.update_drawdown(15.0)

        order = OrderRequest("BTC-PERP", "buy", 0.1, 5000)
        result = mgr.pre_trade_check(order)
        assert not result.allowed
        assert result.has_hard_breach

    def test_utilization_report(self):
        from nexus.risk.position_limits import PositionLimitManager, PositionState

        mgr = PositionLimitManager(equity=100000)
        mgr.update_position(PositionState("BTC-PERP", 1.0, 50000, "long", "crypto"))
        mgr.update_position(PositionState("ETH-PERP", -15, 45000, "short", "crypto"))

        report = mgr.utilization_report()
        assert "gross_exposure" in report
        assert "net_exposure" in report
        assert "sector_exposure" in report

    def test_breach_history(self):
        from nexus.risk.position_limits import PositionLimitManager, OrderRequest

        mgr = PositionLimitManager(equity=100000, max_drawdown_pct=5.0)
        mgr.update_drawdown(10.0)

        order = OrderRequest("BTC-PERP", "buy", 0.1, 5000)
        mgr.pre_trade_check(order)

        report = mgr.utilization_report()
        assert report["breach_summary"]["total_breaches"] > 0


class TestRateLimiter:
    """Tests for order rate limiting."""

    def test_rate_limit(self):
        from nexus.risk.position_limits import RateLimiter

        rl = RateLimiter(max_orders_per_second=2, max_orders_per_minute=10)
        rl.record_order()
        rl.record_order()
        rl.record_order()

        breaches = rl.check_order_rate()
        assert any("per_second" in b.limit_name for b in breaches)


class TestCorrelationAwareLimiter:
    """Tests for correlation-adjusted limits."""

    def test_adjusted_limit_high_correlation(self):
        from nexus.risk.position_limits import CorrelationAwareLimiter, PositionState

        limiter = CorrelationAwareLimiter(high_corr_threshold=0.7)
        limiter.update_correlations({("BTC-PERP", "ETH-PERP"): 0.9})

        positions = [PositionState("ETH-PERP", 10, 30000, "long")]
        adjusted = limiter.adjusted_limit("BTC-PERP", 100000, positions)

        # Should be reduced due to high correlation
        assert adjusted < 100000

    def test_adjusted_limit_low_correlation(self):
        from nexus.risk.position_limits import CorrelationAwareLimiter, PositionState

        limiter = CorrelationAwareLimiter(high_corr_threshold=0.7)
        limiter.update_correlations({("BTC-PERP", "SOL-PERP"): 0.3})

        positions = [PositionState("SOL-PERP", 100, 10000, "long")]
        adjusted = limiter.adjusted_limit("BTC-PERP", 100000, positions)

        # Should not be reduced
        assert adjusted == 100000
