"""LightGBM signal model — gradient-boosted spread direction classifier.

Predicts spread mean-reversion probability at the next step:
- P(spread reverts toward mean within N bars)
- Used to augment z-score signals with ML confidence

Training data: historical spread snapshots with known outcomes.
Features: from FeatureEngine (40+ features).

Reference: microsoft/qlib LightGBM alpha model
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import structlog

from nexus.quant.ml_signals.feature_engine import FeatureEngine

logger = structlog.get_logger(__name__)


class LGBMSignalModel:
    """
    LightGBM-based signal augmentation model.

    Predicts mean-reversion probability given current features.
    Integrates with the agent pipeline as an additional signal.
    """

    def __init__(self, model_path: str | Path | None = None) -> None:
        self._model: Any = None
        self._feature_engine = FeatureEngine()
        self._model_path = Path(model_path) if model_path else None
        self._is_fitted = False
        self._train_count = 0
        self._last_train_ts = 0.0

    def load(self, path: str | Path | None = None) -> bool:
        """Load a pre-trained model from disk."""
        load_path = Path(path) if path else self._model_path
        if not load_path or not load_path.exists():
            return False
        try:
            with open(load_path, "rb") as f:
                self._model = pickle.load(f)
            self._is_fitted = True
            logger.info("lgbm_model_loaded", path=str(load_path))
            return True
        except Exception as e:
            logger.warning("lgbm_load_error", error=str(e))
            return False

    def save(self, path: str | Path | None = None) -> None:
        """Save the trained model to disk."""
        save_path = Path(path) if path else self._model_path
        if not save_path or not self._model:
            return
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(self._model, f)
        logger.info("lgbm_model_saved", path=str(save_path))

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        val_X: np.ndarray | None = None,
        val_y: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Train the LightGBM model on labeled data."""
        try:
            import lightgbm as lgb
        except ImportError:
            logger.warning("lightgbm_not_installed", hint="pip install lightgbm")
            return {"error": "lightgbm not installed"}

        params = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": 6,
            "min_child_samples": 20,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
            "verbose": -1,
        }

        train_data = lgb.Dataset(X, label=y)
        val_data = lgb.Dataset(val_X, label=val_y) if val_X is not None else None
        valid_sets = [train_data] + ([val_data] if val_data else [])

        callbacks = [lgb.log_evaluation(period=50)]
        if val_data:
            callbacks.append(lgb.early_stopping(stopping_rounds=20))

        self._model = lgb.train(
            params,
            train_data,
            num_boost_round=500,
            valid_sets=valid_sets,
            callbacks=callbacks,
        )

        self._is_fitted = True
        self._train_count += 1
        self._last_train_ts = time.time()

        # Feature importance
        importance = dict(
            zip(
                self._feature_engine.feature_names()[:X.shape[1]],
                self._model.feature_importance(importance_type="gain").tolist(),
            )
        )
        top_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]

        result = {
            "train_samples": len(y),
            "positive_rate": float(np.mean(y)),
            "num_iterations": self._model.num_trees(),
            "top_features": top_features,
        }

        if val_X is not None:
            val_pred = self._model.predict(val_X)
            from sklearn.metrics import roc_auc_score, accuracy_score
            result["val_auc"] = float(roc_auc_score(val_y, val_pred))
            result["val_accuracy"] = float(accuracy_score(val_y, (val_pred > 0.5).astype(int)))

        logger.info("lgbm_trained", **result)
        return result

    def predict_proba(self, features: dict[str, float]) -> float:
        """Predict mean-reversion probability from feature dict."""
        if not self._is_fitted or self._model is None:
            return 0.5  # neutral when no model

        x = self._feature_engine.to_array(features).reshape(1, -1)
        return float(self._model.predict(x)[0])

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities for a batch of feature arrays."""
        if not self._is_fitted or self._model is None:
            return np.full(len(X), 0.5)
        return self._model.predict(X)

    def augment_signal(
        self,
        z_score: float,
        ml_proba: float,
        ml_weight: float = 0.3,
    ) -> dict[str, float]:
        """Combine z-score signal with ML probability for augmented signal."""
        # Z-score component: normalize to 0-1 range
        z_signal = min(1.0, abs(z_score) / 3.0)

        # Combined signal
        combined = (1.0 - ml_weight) * z_signal + ml_weight * ml_proba

        # Direction from z-score
        direction = -1.0 if z_score > 0 else 1.0 if z_score < 0 else 0.0

        return {
            "z_signal": z_signal,
            "ml_proba": ml_proba,
            "combined_signal": combined,
            "direction": direction,
            "ml_boost": ml_proba - 0.5,  # how much ML shifts the signal
            "confidence_tier": (
                "high" if combined > 0.7
                else "medium" if combined > 0.5
                else "low"
            ),
        }

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def stats(self) -> dict[str, Any]:
        return {
            "fitted": self._is_fitted,
            "train_count": self._train_count,
            "last_train_ts": self._last_train_ts,
            "num_trees": self._model.num_trees() if self._model and hasattr(self._model, "num_trees") else 0,
        }
