"""Test suite for market regime detection, factor models, and advanced analytics.

Tests for:
- Gaussian HMM (fitting, prediction, filtering)
- Regime detection and feature extraction
- Regime adapter for strategy parameter adjustment
- PCA factor extraction
- Cross-sectional factor construction
- Factor exposure estimation
- Factor risk decomposition
- Factor return attribution
"""

from __future__ import annotations

import math

import numpy as np
import pytest


# ── Gaussian HMM Tests ───────────────────────────────────────────────────


class TestGaussianHMM:
    """Tests for Hidden Markov Model implementation."""

    def _make_regime_data(self, n=500, seed=42):
        """Generate synthetic regime-switching data."""
        rng = np.random.RandomState(seed)
        states = []
        returns = []
        state = 0
        means = [0.001, -0.001, 0.0]
        vols = [0.01, 0.02, 0.005]

        for _ in range(n):
            states.append(state)
            returns.append(rng.normal(means[state], vols[state]))
            # Transition
            r = rng.random()
            if r < 0.95:
                pass  # Stay
            elif r < 0.975:
                state = (state + 1) % 3
            else:
                state = (state + 2) % 3

        return np.array(returns), np.array(states)

    def test_fit(self):
        from nexus.data.market_regime import GaussianHMM

        returns, _ = self._make_regime_data()
        hmm = GaussianHMM(n_states=3, n_features=1)
        ll = hmm.fit(returns, max_iter=50)
        assert math.isfinite(ll)

    def test_predict(self):
        from nexus.data.market_regime import GaussianHMM

        returns, true_states = self._make_regime_data()
        hmm = GaussianHMM(n_states=3, n_features=1)
        hmm.fit(returns, max_iter=50)

        predicted = hmm.predict(returns)
        assert len(predicted) == len(returns)
        assert set(predicted).issubset({0, 1, 2})

    def test_filter(self):
        from nexus.data.market_regime import GaussianHMM

        returns, _ = self._make_regime_data()
        hmm = GaussianHMM(n_states=3, n_features=1)
        hmm.fit(returns, max_iter=30)

        probs = hmm.filter(returns)
        assert probs.shape == (len(returns), 3)
        # Probabilities should sum to ~1
        sums = probs.sum(axis=1)
        np.testing.assert_allclose(sums, 1.0, atol=0.01)

    def test_predict_next_state(self):
        from nexus.data.market_regime import GaussianHMM

        hmm = GaussianHMM(n_states=3, n_features=1)
        current = np.array([0.8, 0.1, 0.1])
        predicted = hmm.predict_next_state(current)
        assert len(predicted) == 3
        assert abs(sum(predicted) - 1.0) < 0.01

    def test_multivariate(self):
        from nexus.data.market_regime import GaussianHMM

        rng = np.random.RandomState(42)
        n = 200
        features = rng.normal(0, 1, (n, 3))
        hmm = GaussianHMM(n_states=2, n_features=3)
        ll = hmm.fit(features, max_iter=30)
        assert math.isfinite(ll)

        states = hmm.predict(features)
        assert len(states) == n


# ── Feature Extraction Tests ─────────────────────────────────────────────


class TestRegimeFeatureExtractor:
    """Tests for regime feature extraction."""

    def test_extract(self):
        from nexus.data.market_regime import RegimeFeatureExtractor

        rng = np.random.RandomState(42)
        prices = 100 * np.exp(np.cumsum(rng.normal(0.0001, 0.01, 200)))
        extractor = RegimeFeatureExtractor(return_window=20, vol_window=20)

        features = extractor.extract(prices)
        assert features.ndim == 2
        assert features.shape[1] == 5
        assert len(features) > 0

    def test_extract_single(self):
        from nexus.data.market_regime import RegimeFeatureExtractor

        rng = np.random.RandomState(42)
        returns = rng.normal(0.001, 0.02, 50)
        extractor = RegimeFeatureExtractor()

        features = extractor.extract_single(returns)
        assert len(features) == 5
        assert all(math.isfinite(f) for f in features)


# ── Regime Detector Tests ────────────────────────────────────────────────


class TestRegimeDetector:
    """Tests for full regime detection pipeline."""

    def _make_prices(self, n=500, seed=42):
        rng = np.random.RandomState(seed)
        # Multi-regime price series
        returns = np.zeros(n)
        state = 0
        for i in range(n):
            if state == 0:  # Trending up
                returns[i] = rng.normal(0.001, 0.01)
            elif state == 1:  # High vol
                returns[i] = rng.normal(0, 0.03)
            else:  # Mean reverting
                returns[i] = rng.normal(0, 0.005)
            # Transitions
            if rng.random() < 0.02:
                state = rng.randint(0, 3)

        return 100 * np.exp(np.cumsum(returns))

    def test_fit(self):
        from nexus.data.market_regime import RegimeDetector

        prices = self._make_prices()
        detector = RegimeDetector(n_regimes=3)
        ll = detector.fit(prices, max_iter=30)
        assert math.isfinite(ll)

    def test_update(self):
        from nexus.data.market_regime import RegimeDetector

        prices = self._make_prices()
        detector = RegimeDetector(n_regimes=3)
        detector.fit(prices, max_iter=20)

        rng = np.random.RandomState(123)
        recent_returns = rng.normal(0.001, 0.01, 30)
        state = detector.update(recent_returns)

        assert state.confidence > 0
        assert state.confidence <= 1
        assert len(state.probabilities) == 3
        assert state.duration >= 0

    def test_regime_statistics(self):
        from nexus.data.market_regime import RegimeDetector

        prices = self._make_prices()
        detector = RegimeDetector(n_regimes=3)
        detector.fit(prices, max_iter=20)

        stats = detector.regime_statistics(prices)
        assert len(stats) == 3
        for s in stats:
            assert math.isfinite(s.mean_return)
            assert s.volatility >= 0

    def test_summary(self):
        from nexus.data.market_regime import RegimeDetector

        detector = RegimeDetector(n_regimes=3)
        summary = detector.summary()
        assert "fitted" in summary
        assert summary["fitted"] is False

    def test_current_regime(self):
        from nexus.data.market_regime import RegimeDetector

        prices = self._make_prices()
        detector = RegimeDetector(n_regimes=3)
        detector.fit(prices, max_iter=20)

        state = detector.current_regime
        assert 0 <= state.most_likely.value < 5


# ── Regime Adapter Tests ─────────────────────────────────────────────────


class TestRegimeAdapter:
    """Tests for regime-conditional parameter adaptation."""

    def test_get_params(self):
        from nexus.data.market_regime import RegimeAdapter, RegimeState, RegimeLabel

        adapter = RegimeAdapter()
        state = RegimeState(
            probabilities=np.array([0.8, 0.05, 0.05, 0.05, 0.05]),
            most_likely=RegimeLabel.TRENDING_UP,
            confidence=0.8,
            duration=10,
            transition_probability=0.1,
        )

        params = adapter.get_params(state)
        assert "position_scale" in params
        assert "entry_threshold" in params
        # Should be close to trending_up parameters
        assert params["position_scale"] > 1.0

    def test_adapt_position_size(self):
        from nexus.data.market_regime import RegimeAdapter, RegimeState, RegimeLabel

        adapter = RegimeAdapter()
        # High volatility regime should reduce position size
        state = RegimeState(
            probabilities=np.array([0.0, 0.0, 0.0, 0.9, 0.1]),
            most_likely=RegimeLabel.HIGH_VOLATILITY,
            confidence=0.9,
            duration=5,
            transition_probability=0.05,
        )

        adapted_size = adapter.adapt_position_size(1.0, state)
        assert adapted_size < 1.0  # Should reduce in high vol

    def test_strategy_weights(self):
        from nexus.data.market_regime import RegimeAdapter, RegimeState, RegimeLabel

        adapter = RegimeAdapter()
        # Mean-reverting regime should favor mean reversion
        state = RegimeState(
            probabilities=np.array([0.0, 0.0, 0.9, 0.05, 0.05]),
            most_likely=RegimeLabel.MEAN_REVERTING,
            confidence=0.9,
            duration=20,
            transition_probability=0.1,
        )

        weights = adapter.strategy_weights(state)
        assert weights["mean_reversion"] > weights["momentum"]


# ── PCA Factor Tests ─────────────────────────────────────────────────────


class TestPCAFactorExtractor:
    """Tests for PCA-based statistical factors."""

    def _make_returns(self, T=200, N=10, seed=42):
        rng = np.random.RandomState(seed)
        # Factor model: 3 factors
        factors = rng.normal(0, 0.01, (T, 3))
        loadings = rng.normal(0, 1, (3, N))
        noise = rng.normal(0, 0.003, (T, N))
        return factors @ loadings + noise

    def test_fit(self):
        from nexus.quant.factor_models import PCAFactorExtractor

        returns = self._make_returns()
        extractor = PCAFactorExtractor(n_factors=3)
        factors = extractor.fit(returns)

        assert len(factors) >= 1
        assert len(factors) <= 3
        # First factor should explain most variance
        assert factors[0].explained_variance > factors[-1].explained_variance

    def test_explained_variance(self):
        from nexus.quant.factor_models import PCAFactorExtractor

        returns = self._make_returns()
        extractor = PCAFactorExtractor(n_factors=5)
        factors = extractor.fit(returns)

        total_var = sum(f.explained_variance for f in factors)
        assert total_var > 0.5  # Should explain substantial variance

    def test_scree_plot_data(self):
        from nexus.quant.factor_models import PCAFactorExtractor

        returns = self._make_returns()
        extractor = PCAFactorExtractor(n_factors=5)
        extractor.fit(returns)

        scree = extractor.scree_plot_data()
        assert "eigenvalues" in scree
        assert "variance_explained" in scree
        assert "cumulative_variance" in scree
        assert scree["cumulative_variance"][-1] == pytest.approx(1.0, abs=0.01)

    def test_project(self):
        from nexus.quant.factor_models import PCAFactorExtractor

        returns = self._make_returns()
        extractor = PCAFactorExtractor(n_factors=3)
        extractor.fit(returns)

        projected = extractor.project(returns[:50])
        assert projected.shape == (50, 3)


# ── Cross-Sectional Factor Tests ─────────────────────────────────────────


class TestCrossSectionalFactors:
    """Tests for cross-sectional factor construction."""

    def _make_prices(self, T=200, N=5, seed=42):
        rng = np.random.RandomState(seed)
        returns = rng.normal(0.0001, 0.01, (T, N))
        prices = 100 * np.exp(np.cumsum(returns, axis=0))
        return prices

    def test_momentum_factor(self):
        from nexus.quant.factor_models import CrossSectionalFactors

        prices = self._make_prices()
        cs = CrossSectionalFactors()
        momentum = cs.compute_momentum(prices, 20)

        assert momentum.shape == prices.shape
        # Cross-sectional standardization: each row should be ~zero mean
        for t in range(30, len(momentum)):
            if np.any(momentum[t] != 0):
                assert abs(np.mean(momentum[t])) < 0.1

    def test_volatility_factor(self):
        from nexus.quant.factor_models import CrossSectionalFactors

        prices = self._make_prices()
        cs = CrossSectionalFactors()
        vol = cs.compute_volatility(prices, 20)
        assert vol.shape == prices.shape

    def test_mean_reversion_factor(self):
        from nexus.quant.factor_models import CrossSectionalFactors

        prices = self._make_prices()
        cs = CrossSectionalFactors()
        mr = cs.compute_mean_reversion(prices, 10)
        assert mr.shape == prices.shape

    def test_build_all(self):
        from nexus.quant.factor_models import CrossSectionalFactors

        prices = self._make_prices(T=100, N=5)
        instruments = ["BTC", "ETH", "SOL", "AVAX", "MATIC"]
        cs = CrossSectionalFactors()
        factors = cs.build_all(prices, instruments)

        assert len(factors) >= 3  # At least momentum + vol + mean reversion
        for f in factors:
            assert len(f.returns) > 0


# ── Factor Exposure Tests ────────────────────────────────────────────────


class TestFactorExposureEstimator:
    """Tests for factor beta estimation."""

    def test_estimate_exposure(self):
        from nexus.quant.factor_models import FactorExposureEstimator

        rng = np.random.RandomState(42)
        T = 100
        factor_returns = rng.normal(0, 0.01, (T, 2))
        # Instrument with known betas
        betas = np.array([1.5, -0.5])
        inst_returns = factor_returns @ betas + rng.normal(0, 0.002, T)

        est = FactorExposureEstimator(window=80)
        exposure = est.estimate(inst_returns, factor_returns, ["market", "momentum"])

        assert abs(exposure.exposures["market"] - 1.5) < 0.5
        assert abs(exposure.exposures["momentum"] - (-0.5)) < 0.5
        assert exposure.r_squared > 0.5

    def test_rolling_betas(self):
        from nexus.quant.factor_models import FactorExposureEstimator

        rng = np.random.RandomState(42)
        T = 200
        factor_returns = rng.normal(0, 0.01, (T, 1))
        inst_returns = 1.0 * factor_returns.flatten() + rng.normal(0, 0.005, T)

        est = FactorExposureEstimator(window=60)
        betas = est.rolling_betas(inst_returns, factor_returns, ["market"])

        assert "market" in betas
        assert len(betas["market"]) == T
        # Check later values are close to true beta of 1.0
        valid_betas = betas["market"][~np.isnan(betas["market"])]
        assert abs(np.mean(valid_betas) - 1.0) < 0.3


# ── Factor Risk Decomposer Tests ─────────────────────────────────────────


class TestFactorRiskDecomposer:
    """Tests for factor risk decomposition."""

    def test_decompose(self):
        from nexus.quant.factor_models import FactorRiskDecomposer

        decomposer = FactorRiskDecomposer()
        weights = np.array([0.3, 0.3, 0.2, 0.2])
        loadings = np.array([
            [1.0, 0.5],
            [0.8, -0.3],
            [1.2, 0.1],
            [0.6, 0.7],
        ])
        factor_cov = np.array([
            [0.01, 0.002],
            [0.002, 0.005],
        ])
        specific_risks = np.array([0.05, 0.04, 0.06, 0.03])

        result = decomposer.decompose(weights, loadings, factor_cov, specific_risks, ["market", "momentum"])

        assert result.total_risk > 0
        assert result.systematic_risk >= 0
        assert result.idiosyncratic_risk >= 0
        assert 0 <= result.r_squared <= 1
        assert "market" in result.factor_contributions


# ── Factor Model Facade Tests ────────────────────────────────────────────


class TestFactorModel:
    """Tests for the unified FactorModel interface."""

    def _make_data(self, T=200, N=5, seed=42):
        rng = np.random.RandomState(seed)
        returns = rng.normal(0.0001, 0.01, (T, N))
        prices = 100 * np.exp(np.cumsum(returns, axis=0))
        instruments = [f"ASSET_{i}" for i in range(N)]
        return prices, instruments

    def test_fit(self):
        from nexus.quant.factor_models import FactorModel

        prices, instruments = self._make_data()
        model = FactorModel(n_statistical_factors=2)

        result = model.fit(prices, instruments)
        assert result["total_factors"] >= 2
        assert "factor_sharpes" in result

    def test_get_exposures(self):
        from nexus.quant.factor_models import FactorModel

        prices, instruments = self._make_data()
        model = FactorModel(n_statistical_factors=2)
        model.fit(prices, instruments)

        returns = np.diff(np.log(prices[:, 0]))
        exposure = model.get_exposures("ASSET_0", returns)
        assert len(exposure.exposures) > 0
        assert exposure.r_squared >= 0

    def test_decompose_risk(self):
        from nexus.quant.factor_models import FactorModel

        prices, instruments = self._make_data()
        model = FactorModel(n_statistical_factors=2)
        model.fit(prices, instruments)

        returns = np.diff(np.log(prices), axis=0)
        weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])

        decomp = model.decompose_risk(weights, returns)
        assert decomp.total_risk > 0
        assert len(decomp.factor_contributions) > 0

    def test_attribute_returns(self):
        from nexus.quant.factor_models import FactorModel

        prices, instruments = self._make_data()
        model = FactorModel(n_statistical_factors=2)
        model.fit(prices, instruments)

        returns = np.diff(np.log(prices), axis=0)
        weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        port_returns = returns @ weights

        attribution = model.attribute_returns(port_returns, weights, returns)
        assert math.isfinite(attribution.total_return)
        assert math.isfinite(attribution.alpha)
        assert len(attribution.factor_returns) > 0

    def test_summary(self):
        from nexus.quant.factor_models import FactorModel

        model = FactorModel()
        summary = model.summary()
        assert summary["fitted"] is False

        prices, instruments = self._make_data()
        model.fit(prices, instruments)
        summary = model.summary()
        assert summary["fitted"] is True
        assert summary["n_factors"] > 0
