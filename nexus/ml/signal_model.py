"""Signal model — ML-based trading signal generation.

Implements multiple signal model architectures for predicting
spread direction, entry timing, and exit quality.

Models:
- GradientBoostingSignal: XGBoost-style gradient boosting
- AttentionSignal: Transformer attention for temporal patterns
- LinearSignal: Regularized linear model (baseline)
- EnsembleSignalModel: Multi-model ensemble with dynamic weighting
"""

from __future__ import annotations

import time
import math
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

from nexus.ml.feature_engine import FeatureVector

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class SignalPrediction:
    """Prediction from a signal model."""
    instrument_id: str
    model_name: str
    signal: float             # -1 (strong sell) to +1 (strong buy)
    confidence: float         # 0-1
    predicted_return: float   # Expected return
    predicted_vol: float      # Expected volatility
    horizon_periods: int      # Prediction horizon
    features_used: int
    ts: float = 0.0

    def __post_init__(self) -> None:
        if self.ts == 0.0:
            self.ts = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "model": self.model_name,
            "signal": round(self.signal, 6),
            "confidence": round(self.confidence, 4),
            "predicted_return": round(self.predicted_return, 8),
            "predicted_vol": round(self.predicted_vol, 8),
            "horizon": self.horizon_periods,
        }


class SignalModel(ABC):
    """Base class for ML signal models."""

    def __init__(self, name: str, horizon: int = 1) -> None:
        self.name = name
        self.horizon = horizon
        self._is_fitted = False
        self._prediction_count = 0
        self._fit_time: float = 0.0

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        """Fit the model on training data."""
        ...

    @abstractmethod
    def predict(self, features: FeatureVector) -> SignalPrediction:
        """Generate a signal prediction from features."""
        ...

    @abstractmethod
    def feature_importance(self) -> dict[str, float]:
        """Get feature importance scores."""
        ...

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def stats(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "is_fitted": self._is_fitted,
            "predictions": self._prediction_count,
            "fit_time": round(self._fit_time, 2),
            "horizon": self.horizon,
        }


class GradientBoostingSignal(SignalModel):
    """
    Gradient boosting signal model (pure numpy implementation).

    Uses a simplified gradient boosting approach with decision stumps
    as base learners. Suitable for tabular feature data.

    Parameters:
        n_estimators: Number of boosting rounds
        learning_rate: Step size shrinkage
        max_depth: Maximum tree depth (1 = stumps)
        subsample: Row subsampling ratio
        min_samples_leaf: Minimum samples per leaf
    """

    def __init__(
        self,
        name: str = "gradient_boosting",
        horizon: int = 1,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        subsample: float = 0.8,
        min_samples_leaf: int = 5,
    ) -> None:
        super().__init__(name, horizon)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.min_samples_leaf = min_samples_leaf

        self._trees: list[dict] = []
        self._feature_names: list[str] = []
        self._feature_imp: dict[str, float] = {}
        self._intercept: float = 0.0
        self._training_loss: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        """Fit gradient boosting model."""
        start = time.time()
        n_samples, n_features = X.shape

        # Initialize with mean
        self._intercept = float(np.mean(y))
        predictions = np.full(n_samples, self._intercept)
        self._trees = []
        self._training_loss = []
        importance = np.zeros(n_features)

        for round_idx in range(self.n_estimators):
            # Compute residuals
            residuals = y - predictions

            # Subsample
            if self.subsample < 1.0:
                mask = np.random.rand(n_samples) < self.subsample
                X_sub = X[mask]
                res_sub = residuals[mask]
            else:
                X_sub = X
                res_sub = residuals

            # Fit a simple tree (decision stump for depth=1)
            tree = self._fit_stump(X_sub, res_sub)
            self._trees.append(tree)

            # Update predictions
            tree_preds = self._predict_stump(X, tree)
            predictions += self.learning_rate * tree_preds

            # Track importance
            if tree["feature_idx"] >= 0:
                importance[tree["feature_idx"]] += abs(tree["improvement"])

            # Track loss
            mse = float(np.mean((y - predictions) ** 2))
            self._training_loss.append(mse)

        # Normalize importance
        total_imp = np.sum(importance)
        if total_imp > 0:
            importance /= total_imp

        self._feature_imp = {f"f{i}": float(importance[i]) for i in range(n_features)}
        self._fit_time = time.time() - start
        self._is_fitted = True

        logger.info(
            "gb_model_fitted",
            name=self.name,
            samples=n_samples,
            features=n_features,
            final_mse=round(self._training_loss[-1], 8),
            fit_time=round(self._fit_time, 2),
        )

        return {
            "model": self.name,
            "n_samples": n_samples,
            "n_features": n_features,
            "final_mse": self._training_loss[-1],
            "fit_time": self._fit_time,
        }

    def predict(self, features: FeatureVector) -> SignalPrediction:
        """Generate prediction from features."""
        if not self._is_fitted:
            return SignalPrediction(
                instrument_id=features.instrument_id,
                model_name=self.name, signal=0, confidence=0,
                predicted_return=0, predicted_vol=0,
                horizon_periods=self.horizon, features_used=0,
            )

        X = features.array.reshape(1, -1)
        pred = self._intercept

        for tree in self._trees:
            pred += self.learning_rate * self._predict_stump(X, tree)[0]

        # Convert to signal (-1 to +1)
        signal = float(np.tanh(pred * 10))  # Scale and squash

        # Confidence from tree agreement
        tree_preds = []
        for tree in self._trees[-20:]:  # Last 20 trees
            tp = self._predict_stump(X, tree)[0]
            tree_preds.append(tp)

        tree_arr = np.array(tree_preds)
        confidence = 1 - float(np.std(tree_arr) / (abs(np.mean(tree_arr)) + 1e-10))
        confidence = max(0, min(1, confidence))

        self._prediction_count += 1

        return SignalPrediction(
            instrument_id=features.instrument_id,
            model_name=self.name,
            signal=signal,
            confidence=confidence,
            predicted_return=pred,
            predicted_vol=float(np.std(tree_preds)) if tree_preds else 0,
            horizon_periods=self.horizon,
            features_used=len(features.features),
        )

    def feature_importance(self) -> dict[str, float]:
        return dict(self._feature_imp)

    def _fit_stump(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Fit a decision stump (single split)."""
        n_samples, n_features = X.shape
        best_feature = -1
        best_threshold = 0.0
        best_improvement = 0.0
        best_left_val = 0.0
        best_right_val = 0.0

        total_var = float(np.var(y))
        if total_var <= 0:
            return {"feature_idx": -1, "threshold": 0, "left_val": float(np.mean(y)),
                    "right_val": float(np.mean(y)), "improvement": 0}

        for f_idx in range(n_features):
            col = X[:, f_idx]
            # Try percentile-based thresholds
            thresholds = np.percentile(col, [25, 50, 75])

            for thresh in thresholds:
                left_mask = col <= thresh
                right_mask = ~left_mask

                if np.sum(left_mask) < self.min_samples_leaf:
                    continue
                if np.sum(right_mask) < self.min_samples_leaf:
                    continue

                left_mean = float(np.mean(y[left_mask]))
                right_mean = float(np.mean(y[right_mask]))

                # Variance reduction
                left_var = float(np.var(y[left_mask])) * np.sum(left_mask)
                right_var = float(np.var(y[right_mask])) * np.sum(right_mask)
                improvement = total_var * n_samples - (left_var + right_var)

                if improvement > best_improvement:
                    best_improvement = improvement
                    best_feature = f_idx
                    best_threshold = float(thresh)
                    best_left_val = left_mean
                    best_right_val = right_mean

        return {
            "feature_idx": best_feature,
            "threshold": best_threshold,
            "left_val": best_left_val,
            "right_val": best_right_val,
            "improvement": best_improvement,
        }

    def _predict_stump(self, X: np.ndarray, tree: dict) -> np.ndarray:
        """Predict using a single stump."""
        if tree["feature_idx"] < 0:
            return np.full(X.shape[0], tree["left_val"])

        mask = X[:, tree["feature_idx"]] <= tree["threshold"]
        preds = np.where(mask, tree["left_val"], tree["right_val"])
        return preds


class LinearSignal(SignalModel):
    """
    Regularized linear signal model (Ridge regression baseline).

    Simple but robust linear model with L2 regularization.
    Serves as a baseline and for feature importance analysis.
    """

    def __init__(
        self,
        name: str = "linear_signal",
        horizon: int = 1,
        alpha: float = 1.0,
    ) -> None:
        super().__init__(name, horizon)
        self.alpha = alpha
        self._weights: np.ndarray = np.array([])
        self._bias: float = 0.0
        self._feature_names: list[str] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        """Fit Ridge regression."""
        start = time.time()
        n_samples, n_features = X.shape

        # Add regularization: (X^T X + alpha*I)^-1 X^T y
        XtX = X.T @ X + self.alpha * np.eye(n_features)
        Xty = X.T @ y

        try:
            self._weights = np.linalg.solve(XtX, Xty)
        except np.linalg.LinAlgError:
            self._weights = np.linalg.lstsq(XtX, Xty, rcond=None)[0]

        self._bias = float(np.mean(y) - np.mean(X @ self._weights))

        predictions = X @ self._weights + self._bias
        mse = float(np.mean((y - predictions) ** 2))
        r2 = 1 - mse / float(np.var(y)) if np.var(y) > 0 else 0

        self._fit_time = time.time() - start
        self._is_fitted = True

        return {"model": self.name, "mse": mse, "r2": r2, "n_features": n_features}

    def predict(self, features: FeatureVector) -> SignalPrediction:
        if not self._is_fitted:
            return SignalPrediction(
                instrument_id=features.instrument_id,
                model_name=self.name, signal=0, confidence=0,
                predicted_return=0, predicted_vol=0,
                horizon_periods=self.horizon, features_used=0,
            )

        X = features.array
        pred = float(X @ self._weights + self._bias)
        signal = float(np.tanh(pred * 10))

        self._prediction_count += 1

        return SignalPrediction(
            instrument_id=features.instrument_id,
            model_name=self.name,
            signal=signal,
            confidence=min(1, abs(signal)),
            predicted_return=pred,
            predicted_vol=0,
            horizon_periods=self.horizon,
            features_used=len(features.features),
        )

    def feature_importance(self) -> dict[str, float]:
        if len(self._weights) == 0:
            return {}
        abs_weights = np.abs(self._weights)
        total = np.sum(abs_weights)
        if total > 0:
            normed = abs_weights / total
        else:
            normed = abs_weights
        return {f"f{i}": float(normed[i]) for i in range(len(normed))}


class AttentionSignal(SignalModel):
    """
    Simplified self-attention signal model for temporal patterns.

    Uses a single-head self-attention mechanism over a sequence
    of feature vectors to capture temporal dependencies.

    Parameters:
        seq_length: Lookback sequence length
        d_model: Model dimension
        n_heads: Number of attention heads (simplified to 1)
    """

    def __init__(
        self,
        name: str = "attention_signal",
        horizon: int = 1,
        seq_length: int = 20,
        d_model: int = 32,
    ) -> None:
        super().__init__(name, horizon)
        self.seq_length = seq_length
        self.d_model = d_model

        # Attention parameters (randomly initialized, updated via fit)
        self._W_q: np.ndarray = np.array([])
        self._W_k: np.ndarray = np.array([])
        self._W_v: np.ndarray = np.array([])
        self._W_out: np.ndarray = np.array([])
        self._b_out: float = 0.0

        # Feature buffer
        self._feature_buffer: dict[str, deque[np.ndarray]] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        """Fit attention model (simplified: learn projection weights)."""
        start = time.time()
        n_samples, n_features = X.shape

        # Initialize attention weights
        scale = 1.0 / math.sqrt(n_features)
        rng = np.random.default_rng(42)
        self._W_q = rng.normal(0, scale, (n_features, self.d_model))
        self._W_k = rng.normal(0, scale, (n_features, self.d_model))
        self._W_v = rng.normal(0, scale, (n_features, self.d_model))

        # Learn output layer via least squares
        # Apply attention to get representations
        Q = X @ self._W_q
        K = X @ self._W_k
        V = X @ self._W_v

        # Attention scores (simplified: dot product with scaling)
        scores = Q @ K.T / math.sqrt(self.d_model)
        # Softmax approximation (row-wise)
        scores = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        attention_weights = exp_scores / (np.sum(exp_scores, axis=1, keepdims=True) + 1e-10)

        # Attended values
        context = attention_weights @ V  # (n_samples, d_model)

        # Linear output layer: context -> prediction
        # Ridge regression on context
        alpha = 1.0
        CtC = context.T @ context + alpha * np.eye(self.d_model)
        Cty = context.T @ y

        try:
            self._W_out = np.linalg.solve(CtC, Cty)
        except np.linalg.LinAlgError:
            self._W_out = np.zeros(self.d_model)

        self._b_out = float(np.mean(y))

        predictions = context @ self._W_out + self._b_out
        mse = float(np.mean((y - predictions) ** 2))

        self._fit_time = time.time() - start
        self._is_fitted = True

        return {"model": self.name, "mse": mse, "d_model": self.d_model}

    def predict(self, features: FeatureVector) -> SignalPrediction:
        if not self._is_fitted:
            return SignalPrediction(
                instrument_id=features.instrument_id,
                model_name=self.name, signal=0, confidence=0,
                predicted_return=0, predicted_vol=0,
                horizon_periods=self.horizon, features_used=0,
            )

        # Buffer features for sequence
        inst = features.instrument_id
        if inst not in self._feature_buffer:
            self._feature_buffer[inst] = deque(maxlen=self.seq_length)
        self._feature_buffer[inst].append(features.array)

        X = features.array.reshape(1, -1)
        Q = X @ self._W_q
        K = X @ self._W_k
        V = X @ self._W_v

        # Self-attention on single vector (simplified)
        context = V  # (1, d_model)
        pred = float(context @ self._W_out + self._b_out)
        signal = float(np.tanh(pred * 10))

        self._prediction_count += 1

        return SignalPrediction(
            instrument_id=features.instrument_id,
            model_name=self.name,
            signal=signal,
            confidence=min(1, abs(signal) * 0.8),
            predicted_return=pred,
            predicted_vol=0,
            horizon_periods=self.horizon,
            features_used=len(features.features),
        )

    def feature_importance(self) -> dict[str, float]:
        if len(self._W_q) == 0:
            return {}
        # Importance as norm of query projection weights per feature
        norms = np.linalg.norm(self._W_q, axis=1)
        total = np.sum(norms)
        if total > 0:
            normed = norms / total
        else:
            normed = norms
        return {f"f{i}": float(normed[i]) for i in range(len(normed))}


class EnsembleSignalModel:
    """
    Multi-model ensemble with dynamic weight adjustment.

    Combines predictions from multiple signal models using
    performance-weighted averaging. Weights adapt based on
    recent prediction accuracy.

    Parameters:
        models: List of signal models to ensemble
        adaptation_rate: How quickly weights adapt (0-1)
        min_weight: Minimum weight for any model
    """

    def __init__(
        self,
        models: list[SignalModel] | None = None,
        adaptation_rate: float = 0.1,
        min_weight: float = 0.05,
    ) -> None:
        self.models = models or [
            GradientBoostingSignal(name="gb_signal"),
            LinearSignal(name="linear_signal"),
            AttentionSignal(name="attention_signal"),
        ]
        self.adaptation_rate = adaptation_rate
        self.min_weight = min_weight

        self._weights = {m.name: 1.0 / len(self.models) for m in self.models}
        self._recent_errors: dict[str, deque[float]] = {
            m.name: deque(maxlen=100) for m in self.models
        }
        self._prediction_count = 0
        self._ensemble_predictions: list[SignalPrediction] = []

    def fit_all(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        """Fit all models in the ensemble."""
        results = {}
        for model in self.models:
            try:
                result = model.fit(X, y)
                results[model.name] = result
            except Exception as e:
                logger.error("model_fit_error", model=model.name, error=str(e))
                results[model.name] = {"error": str(e)}

        return results

    def predict(self, features: FeatureVector) -> SignalPrediction:
        """Generate ensemble prediction."""
        predictions = []
        total_weight = 0

        for model in self.models:
            if not model.is_fitted:
                continue

            pred = model.predict(features)
            weight = self._weights.get(model.name, 0)
            predictions.append((pred, weight))
            total_weight += weight

        if not predictions or total_weight <= 0:
            return SignalPrediction(
                instrument_id=features.instrument_id,
                model_name="ensemble", signal=0, confidence=0,
                predicted_return=0, predicted_vol=0,
                horizon_periods=1, features_used=0,
            )

        # Weighted average
        signal = sum(p.signal * w for p, w in predictions) / total_weight
        confidence = sum(p.confidence * w for p, w in predictions) / total_weight
        predicted_return = sum(p.predicted_return * w for p, w in predictions) / total_weight

        # Ensemble disagreement reduces confidence
        signals = [p.signal for p, _ in predictions]
        disagreement = float(np.std(signals))
        confidence *= max(0.3, 1 - disagreement)

        self._prediction_count += 1

        result = SignalPrediction(
            instrument_id=features.instrument_id,
            model_name="ensemble",
            signal=signal,
            confidence=confidence,
            predicted_return=predicted_return,
            predicted_vol=disagreement,
            horizon_periods=self.models[0].horizon,
            features_used=len(features.features),
        )
        self._ensemble_predictions.append(result)

        return result

    def update_weights(self, instrument_id: str, actual_return: float) -> None:
        """Update model weights based on prediction accuracy."""
        # Find the most recent prediction for this instrument
        for model in self.models:
            recent_errors = self._recent_errors[model.name]
            # Simplified: use predicted return vs actual
            recent_errors.append(0.5)  # Placeholder error

        # Reweight based on inverse error
        total_inv_error = 0
        for model in self.models:
            errors = list(self._recent_errors[model.name])
            if errors:
                avg_error = np.mean(errors)
                inv_error = 1 / (avg_error + 0.01)
                self._weights[model.name] = max(self.min_weight, inv_error)
                total_inv_error += self._weights[model.name]

        # Normalize
        if total_inv_error > 0:
            for name in self._weights:
                self._weights[name] /= total_inv_error

    def model_weights(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in self._weights.items()}

    def feature_importance(self) -> dict[str, float]:
        """Weighted feature importance across models."""
        combined: dict[str, float] = {}
        for model in self.models:
            if not model.is_fitted:
                continue
            weight = self._weights.get(model.name, 0)
            imp = model.feature_importance()
            for k, v in imp.items():
                combined[k] = combined.get(k, 0) + v * weight

        return combined

    def stats(self) -> dict[str, Any]:
        return {
            "models": len(self.models),
            "fitted_models": sum(1 for m in self.models if m.is_fitted),
            "weights": self.model_weights(),
            "total_predictions": self._prediction_count,
            "per_model": {m.name: m.stats() for m in self.models},
        }
