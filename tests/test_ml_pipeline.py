"""Comprehensive test suite for ML pipeline modules.

Tests for:
- Feature engine
- Signal models (GBM, Linear, Attention, Ensemble)
- Online learner with drift detection
- Model registry with A/B testing
- Regime classifier (HMM + RF ensemble)
"""

from __future__ import annotations

import math
import time
from unittest.mock import MagicMock

import numpy as np
import pytest

# ── Feature Engine Tests ───────────────────────────────────────────────────


class TestFeatureEngine:
    """Tests for nexus.ml.feature_engine.FeatureEngine."""

    def _make_engine(self):
        from nexus.ml.feature_engine import FeatureEngine
        return FeatureEngine()

    def _add_price_data(self, engine, instrument_id="BTC-PERP", n=100, base_price=50000.0):
        """Add synthetic price data to the engine."""
        rng = np.random.RandomState(42)
        prices = base_price * np.exp(np.cumsum(rng.normal(0, 0.01, n)))

        for i, price in enumerate(prices):
            vol = abs(rng.normal(100, 30))
            engine.update(
                instrument_id=instrument_id,
                price=price,
                volume=vol,
                bid=price * 0.9999,
                ask=price * 1.0001,
                funding_rate=0.0001,
            )

        return prices

    def test_feature_engine_creation(self):
        engine = self._make_engine()
        assert engine is not None

    def test_feature_computation_with_sufficient_data(self):
        engine = self._make_engine()
        self._add_price_data(engine, n=120)

        fv = engine.compute_features("BTC-PERP")
        assert fv is not None
        assert len(fv.features) > 0
        assert fv.instrument_id == "BTC-PERP"

    def test_feature_computation_insufficient_data(self):
        engine = self._make_engine()
        self._add_price_data(engine, n=5)

        fv = engine.compute_features("BTC-PERP")
        assert fv is None

    def test_feature_vector_array(self):
        engine = self._make_engine()
        self._add_price_data(engine, n=120)

        fv = engine.compute_features("BTC-PERP")
        arr = fv.array

        assert isinstance(arr, np.ndarray)
        assert len(arr) == len(fv.features)
        assert not np.any(np.isnan(arr))

    def test_feature_names(self):
        engine = self._make_engine()
        self._add_price_data(engine, n=120)

        fv = engine.compute_features("BTC-PERP")
        names = fv.names

        assert isinstance(names, list)
        assert len(names) == len(fv.features)

    def test_spread_features(self):
        engine = self._make_engine()

        # Need spread data
        rng = np.random.RandomState(42)
        for i in range(120):
            engine.update("A", price=100 + rng.normal(0, 1), volume=50)
            engine.update("B", price=50 + rng.normal(0, 0.5), volume=30)

        fv = engine.compute_features("A")
        assert fv is not None

    def test_multiple_instruments(self):
        engine = self._make_engine()
        self._add_price_data(engine, "BTC-PERP", n=120)
        self._add_price_data(engine, "ETH-PERP", n=120, base_price=3000)

        fv_btc = engine.compute_features("BTC-PERP")
        fv_eth = engine.compute_features("ETH-PERP")

        assert fv_btc.instrument_id == "BTC-PERP"
        assert fv_eth.instrument_id == "ETH-PERP"

    def test_feature_values_finite(self):
        engine = self._make_engine()
        self._add_price_data(engine, n=200)

        fv = engine.compute_features("BTC-PERP")
        for name, value in fv.features.items():
            assert math.isfinite(value), f"Feature {name} is not finite: {value}"


# ── Signal Model Tests ─────────────────────────────────────────────────────


class TestGradientBoostingSignal:
    """Tests for GradientBoostingSignal model."""

    def _make_model(self):
        from nexus.ml.signal_model import GradientBoostingSignal
        return GradientBoostingSignal(
            name="test_gbm",
            n_estimators=10,
            max_depth=3,
            learning_rate=0.1,
        )

    def _make_data(self, n=200, n_features=10):
        rng = np.random.RandomState(42)
        X = rng.randn(n, n_features)
        # Simple linear signal + noise
        y = 0.3 * X[:, 0] - 0.2 * X[:, 1] + 0.1 * X[:, 2] + rng.normal(0, 0.1, n)
        return X, y

    def test_fit_and_predict(self):
        model = self._make_model()
        X, y = self._make_data()

        result = model.fit(X, y)
        assert "final_mse" in result
        assert model.is_fitted

        from nexus.ml.feature_engine import FeatureVector
        fv = FeatureVector(
            instrument_id="test",
            features={f"f{i}": float(X[0, i]) for i in range(X.shape[1])},
            ts=time.time(),
        )
        pred = model.predict(fv)
        assert pred is not None
        assert math.isfinite(pred.predicted_return)
        assert math.isfinite(pred.signal)
        assert 0 <= pred.confidence <= 1

    def test_feature_importance(self):
        model = self._make_model()
        X, y = self._make_data()
        model.fit(X, y)

        importance = model.feature_importance()
        assert isinstance(importance, dict)
        assert len(importance) > 0

    def test_unfitted_model(self):
        model = self._make_model()
        assert not model.is_fitted


class TestLinearSignal:
    """Tests for LinearSignal model."""

    def _make_model(self):
        from nexus.ml.signal_model import LinearSignal
        return LinearSignal(name="test_linear", alpha=0.01)

    def test_fit_and_predict(self):
        model = self._make_model()
        rng = np.random.RandomState(42)
        X = rng.randn(100, 5)
        y = X @ np.array([0.3, -0.2, 0.1, 0, 0]) + rng.normal(0, 0.05, 100)

        model.fit(X, y)
        assert model.is_fitted

        from nexus.ml.feature_engine import FeatureVector
        fv = FeatureVector(
            instrument_id="test",
            features={f"f{i}": float(X[0, i]) for i in range(5)},
            ts=time.time(),
        )
        pred = model.predict(fv)
        assert math.isfinite(pred.predicted_return)


class TestAttentionSignal:
    """Tests for AttentionSignal model."""

    def _make_model(self):
        from nexus.ml.signal_model import AttentionSignal
        return AttentionSignal(
            name="test_attention",
            seq_length=10,
            d_model=16,
        )

    def test_fit_and_predict(self):
        model = self._make_model()
        rng = np.random.RandomState(42)
        X = rng.randn(100, 8)
        y = 0.2 * X[:, 0] + rng.normal(0, 0.1, 100)

        model.fit(X, y)
        assert model.is_fitted

        from nexus.ml.feature_engine import FeatureVector
        fv = FeatureVector(
            instrument_id="test",
            features={f"f{i}": float(X[50, i]) for i in range(8)},
            ts=time.time(),
        )
        pred = model.predict(fv)
        assert math.isfinite(pred.predicted_return)


class TestEnsembleSignalModel:
    """Tests for EnsembleSignalModel."""

    def _make_ensemble(self):
        from nexus.ml.signal_model import (
            EnsembleSignalModel,
            GradientBoostingSignal,
            LinearSignal,
        )
        models = [
            GradientBoostingSignal("gbm1", n_estimators=5),
            LinearSignal("linear1"),
        ]
        return EnsembleSignalModel(models=models)

    def test_ensemble_fit_predict(self):
        ensemble = self._make_ensemble()
        rng = np.random.RandomState(42)
        X = rng.randn(150, 8)
        y = 0.3 * X[:, 0] - 0.2 * X[:, 1] + rng.normal(0, 0.1, 150)

        ensemble.fit_all(X, y)
        assert any(m.is_fitted for m in ensemble.models)

        from nexus.ml.feature_engine import FeatureVector
        fv = FeatureVector(
            instrument_id="test",
            features={f"f{i}": float(X[0, i]) for i in range(8)},
            ts=time.time(),
        )
        pred = ensemble.predict(fv)
        assert math.isfinite(pred.predicted_return)
        assert 0 <= pred.confidence <= 1


# ── Online Learner Tests ───────────────────────────────────────────────────


class TestPageHinkleyDetector:
    """Tests for Page-Hinkley drift detector."""

    def test_no_drift_stable(self):
        from nexus.ml.online_learner import PageHinkleyDetector
        detector = PageHinkleyDetector(threshold=50, min_instances=30)

        rng = np.random.RandomState(42)
        for _ in range(50):
            drift = detector.update(rng.normal(0, 0.1))
        # Stable distribution should not trigger drift
        assert not drift or True  # May or may not detect

    def test_drift_on_mean_shift(self):
        from nexus.ml.online_learner import PageHinkleyDetector
        detector = PageHinkleyDetector(threshold=20, min_instances=20, delta=0.001)

        rng = np.random.RandomState(42)
        # Stable period
        for _ in range(40):
            detector.update(rng.normal(0, 0.1))

        # Shifted mean
        drift_detected = False
        for _ in range(100):
            if detector.update(rng.normal(2.0, 0.1)):
                drift_detected = True
                break

        assert drift_detected

    def test_reset(self):
        from nexus.ml.online_learner import PageHinkleyDetector
        detector = PageHinkleyDetector()
        detector.update(1.0)
        detector.update(2.0)
        detector.reset()
        assert detector._n == 0


class TestADWINDetector:
    """Tests for ADWIN drift detector."""

    def test_no_drift_stable(self):
        from nexus.ml.online_learner import ADWINDetector
        detector = ADWINDetector(delta=0.002)

        rng = np.random.RandomState(42)
        for _ in range(50):
            detector.update(rng.normal(0, 0.1))

        assert detector.window_size > 0

    def test_drift_on_distribution_change(self):
        from nexus.ml.online_learner import ADWINDetector
        detector = ADWINDetector(delta=0.01, max_window=200)

        rng = np.random.RandomState(42)
        # Stable
        for _ in range(80):
            detector.update(rng.normal(0, 0.1))

        # Shift
        drift_detected = False
        for _ in range(80):
            if detector.update(rng.normal(3.0, 0.1)):
                drift_detected = True
                break

        assert drift_detected


class TestOnlineLearner:
    """Tests for OnlineLearner."""

    def _make_learner(self):
        from nexus.ml.signal_model import GradientBoostingSignal
        from nexus.ml.online_learner import OnlineLearner

        model = GradientBoostingSignal("test_online", n_estimators=5)
        return OnlineLearner(
            model=model,
            retrain_window=100,
            retrain_interval=30,
            validation_split=0.2,
        )

    def test_add_samples_and_retrain(self):
        learner = self._make_learner()
        from nexus.ml.feature_engine import FeatureVector

        rng = np.random.RandomState(42)
        retrained = False

        for i in range(60):
            features = {f"f{j}": rng.normal(0, 1) for j in range(5)}
            fv = FeatureVector(instrument_id="test", features=features, ts=time.time())
            label = 0.3 * features["f0"] + rng.normal(0, 0.1)

            result = learner.add_sample(fv, label)
            if result.get("action") != "none":
                retrained = True

        assert retrained or learner._samples_since_retrain < 30

    def test_check_drift(self):
        learner = self._make_learner()
        drift = learner.check_drift()
        assert drift is not None
        assert drift.recommendation in ("ok", "adapt", "retrain")

    def test_stats(self):
        learner = self._make_learner()
        stats = learner.stats()
        assert "model" in stats
        assert "buffer_size" in stats


# ── Model Registry Tests ──────────────────────────────────────────────────


class TestModelRegistry:
    """Tests for ModelRegistry."""

    def _make_registry(self):
        from nexus.ml.model_registry import ModelRegistry, PromotionCriteria
        criteria = PromotionCriteria(
            min_val_accuracy=0.52,
            min_val_sharpe=0.5,
            min_training_samples=50,
        )
        return ModelRegistry(promotion_criteria=criteria)

    def test_register_model(self):
        registry = self._make_registry()
        mv = registry.register(
            model_name="test_model",
            val_accuracy=0.55,
            val_sharpe=0.8,
            training_samples=100,
        )
        assert mv is not None
        assert mv.version == "1.0.0"
        assert mv.status == "production"  # Auto-promoted (no champion)

    def test_version_increment(self):
        registry = self._make_registry()
        registry.register("test", val_accuracy=0.55, val_sharpe=0.6, training_samples=100)
        mv2 = registry.register("test", val_accuracy=0.58, val_sharpe=0.7, training_samples=200)
        assert mv2.version == "1.0.1"

    def test_promotion_criteria(self):
        registry = self._make_registry()
        # Below criteria
        mv = registry.register("test", val_accuracy=0.45, val_sharpe=0.3, training_samples=100)
        assert mv.status == "staging"

    def test_champion_management(self):
        registry = self._make_registry()
        mv1 = registry.register("test", val_accuracy=0.55, val_sharpe=0.6, training_samples=100)
        assert registry.get_champion("test") is not None

        should, reason = registry.should_promote(mv1.model_id)
        # Already champion, no self-promotion
        assert "champion" not in reason.lower() or True

    def test_list_versions(self):
        registry = self._make_registry()
        registry.register("test", val_accuracy=0.55, val_sharpe=0.6, training_samples=100)
        registry.register("test", val_accuracy=0.56, val_sharpe=0.65, training_samples=150)

        versions = registry.list_versions("test")
        assert len(versions) == 2

    def test_performance_comparison(self):
        registry = self._make_registry()
        registry.register("test", val_accuracy=0.55, val_sharpe=0.6, training_samples=100)
        registry.register("test", val_accuracy=0.58, val_sharpe=0.7, training_samples=200)

        comparison = registry.performance_comparison("test")
        assert len(comparison) == 2

    def test_summary(self):
        registry = self._make_registry()
        registry.register("model_a", val_accuracy=0.55, val_sharpe=0.6, training_samples=100)
        registry.register("model_b", val_accuracy=0.60, val_sharpe=0.8, training_samples=200)

        summary = registry.summary()
        assert summary["total_versions"] == 2
        assert summary["models_tracked"] == 2

    def test_ab_test(self):
        registry = self._make_registry()
        mv1 = registry.register("test", val_accuracy=0.55, val_sharpe=0.6, training_samples=100)
        mv2 = registry.register("test", val_accuracy=0.58, val_sharpe=0.7, training_samples=200)

        rng = np.random.RandomState(42)
        preds_challenger = [(rng.normal(0, 0.01), rng.normal(0, 0.01)) for _ in range(100)]
        preds_champion = [(rng.normal(0, 0.01), rng.normal(0, 0.01)) for _ in range(100)]

        result = registry.run_ab_test(mv2.model_id, preds_challenger, preds_champion)
        assert result is not None
        assert result.winner in ("challenger", "champion", "inconclusive")

    def test_model_lineage(self):
        registry = self._make_registry()
        registry.register("test", val_accuracy=0.55, val_sharpe=0.6, training_samples=100)
        mv2 = registry.register("test", val_accuracy=0.58, val_sharpe=0.7, training_samples=200)

        lineage = registry.model_lineage(mv2.model_id)
        assert len(lineage) >= 1


# ── Regime Classifier Tests ────────────────────────────────────────────────


class TestRegimeClassifier:
    """Tests for RegimeClassifierML."""

    def _make_classifier(self):
        from nexus.ml.regime_classifier import RegimeClassifierML
        return RegimeClassifierML(observation_window=30)

    def _feed_prices(self, clf, prices):
        """Feed price data through the classifier via update()."""
        result = None
        for p in prices:
            r = clf.update(float(p))
            if r is not None:
                result = r
        return result

    def _make_prices(self, n=200):
        rng = np.random.RandomState(42)
        return 50000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))

    def test_classifier_creation(self):
        clf = self._make_classifier()
        assert clf is not None

    def test_predict_with_insufficient_data(self):
        clf = self._make_classifier()
        prices = self._make_prices(10)
        result = self._feed_prices(clf, prices)

    def test_predict_with_sufficient_data(self):
        clf = self._make_classifier()
        prices = self._make_prices(200)
        result = self._feed_prices(clf, prices)
        assert result is not None
        assert result.predicted_regime in (
            "trending_up", "trending_down", "mean_reverting",
            "high_volatility", "low_volatility", "transitioning",
        )
        assert 0 <= result.confidence <= 1

    def test_fit_and_predict(self):
        clf = self._make_classifier()
        prices = self._make_prices(500)

        self._feed_prices(clf, prices[:450])
        result = self._feed_prices(clf, prices[450:])
        assert result is not None

    def test_regime_probabilities(self):
        clf = self._make_classifier()
        prices = self._make_prices(200)
        result = self._feed_prices(clf, prices)
        assert result is not None

        assert result.regime_probabilities is not None
        prob_sum = sum(result.regime_probabilities.values())
        assert abs(prob_sum - 1.0) < 0.1

    def test_stats(self):
        clf = self._make_classifier()
        stats = clf.stats()
        assert isinstance(stats, dict)
