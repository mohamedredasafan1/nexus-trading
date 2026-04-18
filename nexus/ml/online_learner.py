"""Online learner — incremental model updates from streaming data.

Provides online learning capabilities for signal models, allowing
them to adapt to changing market conditions without full retraining.

Features:
- Sliding window incremental fitting
- Concept drift detection (ADWIN, Page-Hinkley)
- Automatic model refresh on drift detection
- Learning rate scheduling
- Validation on held-out recent data
- Model performance tracking over time
- A/B testing between model versions
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

from nexus.ml.signal_model import SignalModel, SignalPrediction
from nexus.ml.feature_engine import FeatureVector

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class DriftDetection:
    """Result from concept drift detection."""
    drift_detected: bool
    drift_score: float          # 0-1 severity
    detector_name: str
    current_error: float
    baseline_error: float
    samples_since_last_drift: int
    recommendation: str         # "retrain", "adapt", "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "drift_detected": self.drift_detected,
            "drift_score": round(self.drift_score, 4),
            "detector": self.detector_name,
            "current_error": round(self.current_error, 6),
            "baseline_error": round(self.baseline_error, 6),
            "recommendation": self.recommendation,
        }


@dataclass(slots=True)
class ModelPerformanceSnapshot:
    """Point-in-time model performance."""
    model_name: str
    ts: float
    mse: float
    directional_accuracy: float
    sharpe_of_signals: float
    n_predictions: int
    drift_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "mse": round(self.mse, 8),
            "directional_accuracy": round(self.directional_accuracy, 4),
            "sharpe": round(self.sharpe_of_signals, 4),
            "predictions": self.n_predictions,
            "drift": round(self.drift_score, 4),
        }


class PageHinkleyDetector:
    """Page-Hinkley concept drift detector.

    Detects changes in the mean of a sequence by monitoring
    cumulative deviations from the running mean.
    """

    def __init__(
        self,
        delta: float = 0.005,
        threshold: float = 50.0,
        min_instances: int = 30,
    ) -> None:
        self.delta = delta
        self.threshold = threshold
        self.min_instances = min_instances

        self._n: int = 0
        self._sum: float = 0.0
        self._x_mean: float = 0.0
        self._cumulative_sum: float = 0.0
        self._min_cumulative: float = float("inf")

    def update(self, value: float) -> bool:
        """Update with new value. Returns True if drift detected."""
        self._n += 1
        self._sum += value
        self._x_mean = self._sum / self._n

        self._cumulative_sum += value - self._x_mean - self.delta
        self._min_cumulative = min(self._min_cumulative, self._cumulative_sum)

        if self._n < self.min_instances:
            return False

        page_hinkley = self._cumulative_sum - self._min_cumulative
        return page_hinkley > self.threshold

    def reset(self) -> None:
        self._n = 0
        self._sum = 0.0
        self._x_mean = 0.0
        self._cumulative_sum = 0.0
        self._min_cumulative = float("inf")

    @property
    def statistic(self) -> float:
        return self._cumulative_sum - self._min_cumulative


class ADWINDetector:
    """Adaptive Windowing (ADWIN) concept drift detector.

    Maintains a variable-length window and detects distribution
    changes by comparing sub-windows.
    """

    def __init__(self, delta: float = 0.002, max_window: int = 1000) -> None:
        self.delta = delta
        self.max_window = max_window
        self._window: deque[float] = deque(maxlen=max_window)
        self._total: float = 0.0
        self._variance: float = 0.0
        self._width: int = 0

    def update(self, value: float) -> bool:
        """Update with new value. Returns True if drift detected."""
        self._window.append(value)
        self._width = len(self._window)

        if self._width < 10:
            return False

        # Check for drift by comparing window halves
        arr = np.array(self._window)
        best_cut = -1
        max_diff = 0.0

        for cut_point in range(max(5, self._width // 4), min(self._width - 5, 3 * self._width // 4)):
            left = arr[:cut_point]
            right = arr[cut_point:]

            mean_diff = abs(np.mean(left) - np.mean(right))
            n_left = len(left)
            n_right = len(right)

            # Hoeffding bound
            eps = math.sqrt(
                (1 / (2 * n_left) + 1 / (2 * n_right)) *
                math.log(4 / self.delta)
            )

            if mean_diff > eps and mean_diff > max_diff:
                max_diff = mean_diff
                best_cut = cut_point

        if best_cut > 0:
            # Shrink window to remove old data
            for _ in range(best_cut):
                if self._window:
                    self._window.popleft()
            return True

        return False

    def reset(self) -> None:
        self._window.clear()
        self._width = 0

    @property
    def window_size(self) -> int:
        return len(self._window)


class OnlineLearner:
    """
    Online learning manager for signal models.

    Manages incremental model updates, concept drift detection,
    and model versioning for streaming market data.

    Parameters:
        model: The signal model to manage
        retrain_window: Number of samples for retraining
        retrain_interval: Minimum samples between retrains
        validation_split: Fraction of recent data for validation
        drift_detector: Drift detection method
    """

    def __init__(
        self,
        model: SignalModel,
        retrain_window: int = 1000,
        retrain_interval: int = 200,
        validation_split: float = 0.2,
        drift_detector: str = "page_hinkley",
    ) -> None:
        self.model = model
        self.retrain_window = retrain_window
        self.retrain_interval = retrain_interval
        self.validation_split = validation_split

        # Data buffer
        self._feature_buffer: deque[np.ndarray] = deque(maxlen=retrain_window)
        self._label_buffer: deque[float] = deque(maxlen=retrain_window)
        self._prediction_buffer: deque[tuple[float, float]] = deque(maxlen=500)  # (predicted, actual)

        # Drift detection
        if drift_detector == "adwin":
            self._drift_detector = ADWINDetector()
            self._drift_name = "adwin"
        else:
            self._drift_detector = PageHinkleyDetector()
            self._drift_name = "page_hinkley"

        self._samples_since_retrain: int = 0
        self._samples_since_drift: int = 0
        self._total_retrains: int = 0
        self._drift_events: int = 0
        self._performance_history: list[ModelPerformanceSnapshot] = []

        # Learning rate schedule
        self._base_lr: float = 1.0
        self._current_lr: float = 1.0
        self._lr_decay: float = 0.999

    def add_sample(
        self,
        features: FeatureVector,
        label: float,
    ) -> dict[str, Any]:
        """Add a labeled sample and check for updates."""
        self._feature_buffer.append(features.array)
        self._label_buffer.append(label)
        self._samples_since_retrain += 1
        self._samples_since_drift += 1

        result: dict[str, Any] = {"action": "none"}

        # Generate prediction if model is fitted
        if self.model.is_fitted:
            pred = self.model.predict(features)
            self._prediction_buffer.append((pred.predicted_return, label))

            # Update drift detector with prediction error
            error = abs(pred.predicted_return - label)
            drift = self._drift_detector.update(error)

            if drift:
                self._drift_events += 1
                self._samples_since_drift = 0
                result["drift_detected"] = True

                # Force retrain on drift
                if len(self._feature_buffer) >= 50:
                    retrain_result = self._retrain()
                    result.update(retrain_result)
                    result["action"] = "retrain_on_drift"
                    self._drift_detector.reset()

                    logger.info("drift_retrain", model=self.model.name, drifts=self._drift_events)

        # Periodic retrain
        if (self._samples_since_retrain >= self.retrain_interval and
                len(self._feature_buffer) >= 50):
            if result["action"] == "none":
                retrain_result = self._retrain()
                result.update(retrain_result)
                result["action"] = "periodic_retrain"

        return result

    def _retrain(self) -> dict[str, Any]:
        """Retrain the model on buffered data."""
        X = np.array(list(self._feature_buffer))
        y = np.array(list(self._label_buffer))

        # Train/validation split (use most recent for validation)
        n_val = max(10, int(len(X) * self.validation_split))
        X_train, X_val = X[:-n_val], X[-n_val:]
        y_train, y_val = y[:-n_val], y[-n_val:]

        # Fit on training data
        fit_result = self.model.fit(X_train, y_train)
        self._samples_since_retrain = 0
        self._total_retrains += 1

        # Validate
        val_mse = 0.0
        val_correct = 0
        for i in range(len(X_val)):
            fv = FeatureVector(
                instrument_id="validation",
                features={f"f{j}": float(X_val[i, j]) for j in range(X_val.shape[1])},
                ts=time.time(),
            )
            pred = self.model.predict(fv)
            val_mse += (pred.predicted_return - y_val[i]) ** 2
            if (pred.signal > 0) == (y_val[i] > 0):
                val_correct += 1

        val_mse /= max(len(X_val), 1)
        val_accuracy = val_correct / max(len(X_val), 1)

        # Record performance snapshot
        snapshot = ModelPerformanceSnapshot(
            model_name=self.model.name,
            ts=time.time(),
            mse=val_mse,
            directional_accuracy=val_accuracy,
            sharpe_of_signals=self._compute_signal_sharpe(),
            n_predictions=len(self._prediction_buffer),
            drift_score=self._drift_detector.statistic if hasattr(self._drift_detector, 'statistic') else 0,
        )
        self._performance_history.append(snapshot)
        if len(self._performance_history) > 500:
            self._performance_history = self._performance_history[-250:]

        # Update learning rate
        self._current_lr *= self._lr_decay

        return {
            "retrain": True,
            "train_samples": len(X_train),
            "val_mse": round(val_mse, 8),
            "val_accuracy": round(val_accuracy, 4),
            "total_retrains": self._total_retrains,
        }

    def check_drift(self) -> DriftDetection:
        """Check for concept drift without adding a sample."""
        if not self._prediction_buffer:
            return DriftDetection(
                drift_detected=False, drift_score=0,
                detector_name=self._drift_name,
                current_error=0, baseline_error=0,
                samples_since_last_drift=self._samples_since_drift,
                recommendation="ok",
            )

        recent_errors = [abs(p - a) for p, a in list(self._prediction_buffer)[-50:]]
        baseline_errors = [abs(p - a) for p, a in list(self._prediction_buffer)[:50]]

        current_error = float(np.mean(recent_errors)) if recent_errors else 0
        baseline_error = float(np.mean(baseline_errors)) if baseline_errors else current_error

        drift_score = 0.0
        if baseline_error > 0:
            drift_score = max(0, (current_error / baseline_error) - 1)

        drift_detected = drift_score > 0.5

        if drift_detected:
            recommendation = "retrain"
        elif drift_score > 0.2:
            recommendation = "adapt"
        else:
            recommendation = "ok"

        return DriftDetection(
            drift_detected=drift_detected,
            drift_score=drift_score,
            detector_name=self._drift_name,
            current_error=current_error,
            baseline_error=baseline_error,
            samples_since_last_drift=self._samples_since_drift,
            recommendation=recommendation,
        )

    def _compute_signal_sharpe(self) -> float:
        """Compute Sharpe ratio of signal returns."""
        if len(self._prediction_buffer) < 10:
            return 0.0

        # Signal return: predicted direction * actual return
        signal_returns = []
        for pred, actual in self._prediction_buffer:
            direction = 1 if pred > 0 else -1
            signal_returns.append(direction * actual)

        arr = np.array(signal_returns)
        if np.std(arr) == 0:
            return 0.0
        return float(np.mean(arr) / np.std(arr) * np.sqrt(252))

    def performance_trend(self, window: int = 10) -> dict[str, Any]:
        """Get recent performance trend."""
        if len(self._performance_history) < 2:
            return {}

        recent = self._performance_history[-window:]
        mses = [s.mse for s in recent]
        accuracies = [s.directional_accuracy for s in recent]

        return {
            "recent_mse": round(float(np.mean(mses)), 8),
            "mse_trend": "improving" if len(mses) > 1 and mses[-1] < mses[0] else "degrading",
            "recent_accuracy": round(float(np.mean(accuracies)), 4),
            "accuracy_trend": "improving" if len(accuracies) > 1 and accuracies[-1] > accuracies[0] else "degrading",
            "retrains": self._total_retrains,
            "drift_events": self._drift_events,
            "learning_rate": round(self._current_lr, 6),
        }

    def stats(self) -> dict[str, Any]:
        return {
            "model": self.model.name,
            "model_fitted": self.model.is_fitted,
            "buffer_size": len(self._feature_buffer),
            "samples_since_retrain": self._samples_since_retrain,
            "total_retrains": self._total_retrains,
            "drift_events": self._drift_events,
            "predictions_tracked": len(self._prediction_buffer),
            "drift_check": self.check_drift().to_dict(),
            "performance": self.performance_trend(),
        }
