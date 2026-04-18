"""Regime classifier ML — machine learning enhanced regime detection.

Uses multiple ML approaches to classify market regimes with
higher accuracy than traditional statistical methods.

Models:
- Hidden Markov Model (HMM) for regime state transitions
- Random Forest classifier for regime feature detection
- Online logistic regression for adaptive classification
- Ensemble voting across multiple classifiers

Regimes detected:
- trending_up: Sustained upward movement
- trending_down: Sustained downward movement
- mean_reverting: Oscillating around a mean
- high_volatility: Elevated volatility without clear direction
- low_volatility: Compressed range with low activity
- transitioning: Regime change in progress
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


REGIMES = [
    "trending_up",
    "trending_down",
    "mean_reverting",
    "high_volatility",
    "low_volatility",
    "transitioning",
]

REGIME_TO_IDX = {r: i for i, r in enumerate(REGIMES)}
IDX_TO_REGIME = {i: r for i, r in enumerate(REGIMES)}


@dataclass(slots=True)
class RegimePrediction:
    """ML-based regime prediction."""
    predicted_regime: str
    regime_probabilities: dict[str, float]
    confidence: float
    model_agreement: float         # How much models agree (0-1)
    transition_probability: float  # Probability of regime change
    expected_duration_periods: float
    features_used: int
    ts: float = 0.0

    def __post_init__(self) -> None:
        if self.ts == 0.0:
            self.ts = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.predicted_regime,
            "probabilities": {k: round(v, 4) for k, v in self.regime_probabilities.items()},
            "confidence": round(self.confidence, 4),
            "agreement": round(self.model_agreement, 4),
            "transition_prob": round(self.transition_probability, 4),
            "expected_duration": round(self.expected_duration_periods, 1),
        }


class HMMRegimeModel:
    """
    Hidden Markov Model for regime detection.

    Models regime transitions as a Markov chain with
    Gaussian emission distributions per state.
    """

    def __init__(self, n_states: int = 6) -> None:
        self.n_states = n_states
        self._is_fitted = False

        # Transition matrix (n_states x n_states)
        # Initialize with slight diagonal dominance (regimes tend to persist)
        self._transition = np.ones((n_states, n_states)) / n_states
        for i in range(n_states):
            self._transition[i, i] = 0.7
            off_diag = 0.3 / (n_states - 1)
            for j in range(n_states):
                if j != i:
                    self._transition[i, j] = off_diag

        # Emission parameters (mean, std per state per feature)
        self._emission_means: np.ndarray = np.zeros((n_states, 1))
        self._emission_stds: np.ndarray = np.ones((n_states, 1))

        # State prior
        self._prior = np.ones(n_states) / n_states

        # Current state beliefs
        self._belief = np.ones(n_states) / n_states

    def fit(self, observations: np.ndarray) -> dict[str, Any]:
        """Fit HMM using Baum-Welch (simplified EM)."""
        if observations.ndim == 1:
            observations = observations.reshape(-1, 1)

        n_obs, n_features = observations.shape
        if n_obs < 20:
            return {"error": "insufficient data"}

        # K-means initialization for emission parameters
        self._emission_means = np.zeros((self.n_states, n_features))
        self._emission_stds = np.ones((self.n_states, n_features))

        # Simple k-means-like initialization
        sorted_obs = np.sort(observations, axis=0)
        chunk = n_obs // self.n_states
        for k in range(self.n_states):
            start = k * chunk
            end = min((k + 1) * chunk, n_obs)
            self._emission_means[k] = np.mean(sorted_obs[start:end], axis=0)
            self._emission_stds[k] = np.std(sorted_obs[start:end], axis=0) + 1e-6

        # Simplified EM iterations
        for iteration in range(20):
            # E-step: forward pass to get state responsibilities
            responsibilities = self._forward(observations)

            # M-step: update parameters
            for k in range(self.n_states):
                weights = responsibilities[:, k]
                total_weight = np.sum(weights) + 1e-10

                self._emission_means[k] = np.average(observations, axis=0, weights=weights)
                diff = observations - self._emission_means[k]
                self._emission_stds[k] = np.sqrt(
                    np.average(diff ** 2, axis=0, weights=weights)
                ) + 1e-6

                # Update transition probabilities
                if n_obs > 1:
                    for j in range(self.n_states):
                        self._transition[k, j] = (
                            np.sum(responsibilities[:-1, k] * responsibilities[1:, j]) /
                            (np.sum(responsibilities[:-1, k]) + 1e-10)
                        )

            # Normalize transitions
            row_sums = self._transition.sum(axis=1, keepdims=True)
            self._transition = self._transition / (row_sums + 1e-10)

        self._is_fitted = True

        return {
            "fitted": True,
            "n_observations": n_obs,
            "n_features": n_features,
            "n_states": self.n_states,
        }

    def predict(self, observation: np.ndarray) -> np.ndarray:
        """Predict regime probabilities for a single observation."""
        if observation.ndim == 1:
            observation = observation.reshape(1, -1)

        # Emission probabilities
        emission_probs = self._emission_probability(observation[0])

        # Bayesian update: P(state | obs) ∝ P(obs | state) * P(state)
        posterior = emission_probs * self._belief
        total = np.sum(posterior)
        if total > 0:
            posterior /= total

        # Update belief for next step: marginalize over transitions
        self._belief = self._transition.T @ posterior

        return posterior

    def transition_probability(self) -> float:
        """Probability that the current regime will change next period."""
        current_state = np.argmax(self._belief)
        return 1.0 - float(self._transition[current_state, current_state])

    def expected_duration(self) -> float:
        """Expected duration of current regime in periods."""
        current_state = np.argmax(self._belief)
        self_transition = self._transition[current_state, current_state]
        if self_transition >= 1.0:
            return float("inf")
        return 1.0 / (1.0 - self_transition)

    def _forward(self, observations: np.ndarray) -> np.ndarray:
        """Forward algorithm to compute state responsibilities."""
        n_obs = len(observations)
        responsibilities = np.zeros((n_obs, self.n_states))

        # Initial
        emission = self._emission_probability(observations[0])
        responsibilities[0] = self._prior * emission
        total = np.sum(responsibilities[0])
        if total > 0:
            responsibilities[0] /= total

        # Forward pass
        for t in range(1, n_obs):
            emission = self._emission_probability(observations[t])
            for k in range(self.n_states):
                responsibilities[t, k] = emission[k] * np.sum(
                    responsibilities[t - 1] * self._transition[:, k]
                )
            total = np.sum(responsibilities[t])
            if total > 0:
                responsibilities[t] /= total

        return responsibilities

    def _emission_probability(self, obs: np.ndarray) -> np.ndarray:
        """Compute Gaussian emission probability for each state."""
        probs = np.zeros(self.n_states)
        for k in range(self.n_states):
            diff = obs - self._emission_means[k]
            std = self._emission_stds[k]
            log_prob = -0.5 * np.sum((diff / std) ** 2) - np.sum(np.log(std))
            probs[k] = np.exp(log_prob)
        return probs + 1e-300  # Avoid exact zeros


class RandomForestRegime:
    """
    Simplified random forest for regime classification.

    Uses bootstrap aggregation of decision stumps for
    multi-class regime classification.
    """

    def __init__(self, n_estimators: int = 50, max_depth: int = 3) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self._trees: list[dict] = []
        self._n_classes = len(REGIMES)
        self._is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        """Fit random forest."""
        n_samples, n_features = X.shape
        self._trees = []

        rng = np.random.default_rng(42)

        for _ in range(self.n_estimators):
            # Bootstrap sample
            indices = rng.choice(n_samples, size=n_samples, replace=True)
            X_boot = X[indices]
            y_boot = y[indices]

            # Fit a stump
            tree = self._fit_tree(X_boot, y_boot, rng, depth=0)
            self._trees.append(tree)

        self._is_fitted = True
        return {"fitted": True, "n_trees": len(self._trees)}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if X.ndim == 1:
            X = X.reshape(1, -1)

        votes = np.zeros((X.shape[0], self._n_classes))
        for tree in self._trees:
            preds = self._predict_tree(X, tree)
            for i, p in enumerate(preds):
                votes[i, int(p)] += 1

        # Normalize to probabilities
        row_sums = votes.sum(axis=1, keepdims=True)
        return votes / (row_sums + 1e-10)

    def _fit_tree(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator, depth: int) -> dict:
        """Fit a single decision tree (recursive)."""
        n_samples = len(y)

        # Leaf conditions
        if depth >= self.max_depth or n_samples < 10 or len(np.unique(y)) == 1:
            counts = np.bincount(y.astype(int), minlength=self._n_classes)
            return {"leaf": True, "class": int(np.argmax(counts)), "counts": counts.tolist()}

        # Find best split
        best_feature = -1
        best_threshold = 0.0
        best_gini = float("inf")

        n_features = X.shape[1]
        # Random feature subset (sqrt of total)
        n_try = max(1, int(math.sqrt(n_features)))
        feature_indices = rng.choice(n_features, size=n_try, replace=False)

        for f_idx in feature_indices:
            thresholds = np.percentile(X[:, f_idx], [25, 50, 75])
            for thresh in thresholds:
                left_mask = X[:, f_idx] <= thresh
                right_mask = ~left_mask

                if np.sum(left_mask) < 5 or np.sum(right_mask) < 5:
                    continue

                gini = self._gini_impurity(y[left_mask], y[right_mask])
                if gini < best_gini:
                    best_gini = gini
                    best_feature = int(f_idx)
                    best_threshold = float(thresh)

        if best_feature < 0:
            counts = np.bincount(y.astype(int), minlength=self._n_classes)
            return {"leaf": True, "class": int(np.argmax(counts)), "counts": counts.tolist()}

        left_mask = X[:, best_feature] <= best_threshold
        right_mask = ~left_mask

        return {
            "leaf": False,
            "feature": best_feature,
            "threshold": best_threshold,
            "left": self._fit_tree(X[left_mask], y[left_mask], rng, depth + 1),
            "right": self._fit_tree(X[right_mask], y[right_mask], rng, depth + 1),
        }

    def _predict_tree(self, X: np.ndarray, tree: dict) -> np.ndarray:
        """Predict using a single tree."""
        predictions = np.zeros(X.shape[0])
        for i in range(X.shape[0]):
            node = tree
            while not node["leaf"]:
                if X[i, node["feature"]] <= node["threshold"]:
                    node = node["left"]
                else:
                    node = node["right"]
            predictions[i] = node["class"]
        return predictions

    def _gini_impurity(self, left_y: np.ndarray, right_y: np.ndarray) -> float:
        """Compute weighted Gini impurity."""
        n_total = len(left_y) + len(right_y)

        def gini(y: np.ndarray) -> float:
            if len(y) == 0:
                return 0.0
            counts = np.bincount(y.astype(int), minlength=self._n_classes)
            probs = counts / len(y)
            return 1 - float(np.sum(probs ** 2))

        return (len(left_y) / n_total) * gini(left_y) + (len(right_y) / n_total) * gini(right_y)


class RegimeClassifierML:
    """
    ML-enhanced regime classifier with ensemble voting.

    Combines HMM, Random Forest, and statistical methods
    for robust regime detection with confidence estimates.

    Parameters:
        observation_window: Lookback window for features
        retrain_interval: Periods between model retraining
        hmm_states: Number of HMM hidden states
        rf_estimators: Number of random forest trees
    """

    def __init__(
        self,
        observation_window: int = 100,
        retrain_interval: int = 500,
        hmm_states: int = 6,
        rf_estimators: int = 50,
    ) -> None:
        self.observation_window = observation_window
        self.retrain_interval = retrain_interval

        self._hmm = HMMRegimeModel(n_states=hmm_states)
        self._rf = RandomForestRegime(n_estimators=rf_estimators)

        # Data buffers
        self._returns_buffer: deque[float] = deque(maxlen=observation_window * 3)
        self._vol_buffer: deque[float] = deque(maxlen=observation_window)
        self._feature_buffer: deque[np.ndarray] = deque(maxlen=observation_window * 3)

        # State
        self._current_regime: str = "unknown"
        self._regime_history: list[tuple[str, float]] = []
        self._update_count: int = 0
        self._last_retrain: int = 0
        self._predictions: list[RegimePrediction] = []

    def update(self, price: float, volume: float = 0.0) -> RegimePrediction | None:
        """Update with new price and classify regime."""
        self._update_count += 1

        # Compute return
        if len(self._returns_buffer) > 0:
            prev_price = self._returns_buffer[-1]
            if prev_price > 0:
                ret = math.log(price / prev_price) if prev_price != price else 0
            else:
                ret = 0
        else:
            ret = 0

        self._returns_buffer.append(price)  # Store prices

        if len(self._returns_buffer) < 30:
            return None

        # Compute features for this observation
        features = self._compute_regime_features()
        if features is None:
            return None

        self._feature_buffer.append(features)

        # Retrain periodically
        if (self._update_count - self._last_retrain >= self.retrain_interval and
                len(self._feature_buffer) >= 100):
            self._retrain()

        # Predict
        prediction = self._predict(features)
        if prediction:
            self._current_regime = prediction.predicted_regime
            self._regime_history.append((prediction.predicted_regime, time.time()))
            self._predictions.append(prediction)

            if len(self._predictions) > 1000:
                self._predictions = self._predictions[-500:]
            if len(self._regime_history) > 1000:
                self._regime_history = self._regime_history[-500:]

        return prediction

    def _compute_regime_features(self) -> np.ndarray | None:
        """Compute feature vector for regime classification."""
        prices = np.array(list(self._returns_buffer))
        if len(prices) < 30:
            return None

        log_returns = np.diff(np.log(prices[-50:])) if len(prices) >= 50 else np.diff(np.log(prices))

        if len(log_returns) < 10:
            return None

        features = []

        # Return features
        features.append(float(np.mean(log_returns[-5:])))   # Short-term return
        features.append(float(np.mean(log_returns[-20:])) if len(log_returns) >= 20 else 0)  # Medium return
        features.append(float(np.std(log_returns[-5:])))    # Short-term vol
        features.append(float(np.std(log_returns[-20:])) if len(log_returns) >= 20 else 0)  # Medium vol

        # Autocorrelation
        if len(log_returns) >= 10:
            autocorr = float(np.corrcoef(log_returns[1:], log_returns[:-1])[0, 1])
            features.append(autocorr if np.isfinite(autocorr) else 0)
        else:
            features.append(0.0)

        # Skewness
        if len(log_returns) >= 10:
            mean = np.mean(log_returns)
            std = np.std(log_returns)
            if std > 0:
                features.append(float(np.mean(((log_returns - mean) / std) ** 3)))
            else:
                features.append(0.0)
        else:
            features.append(0.0)

        # Kurtosis
        if len(log_returns) >= 10 and np.std(log_returns) > 0:
            mean = np.mean(log_returns)
            std = np.std(log_returns)
            features.append(float(np.mean(((log_returns - mean) / std) ** 4)) - 3)
        else:
            features.append(0.0)

        # Trend strength (absolute mean return / vol)
        vol = float(np.std(log_returns[-20:])) if len(log_returns) >= 20 else float(np.std(log_returns))
        mean_ret = float(np.mean(log_returns[-20:])) if len(log_returns) >= 20 else float(np.mean(log_returns))
        features.append(abs(mean_ret) / (vol + 1e-10))

        # High-low range ratio
        if len(prices) >= 20:
            recent = prices[-20:]
            features.append((np.max(recent) - np.min(recent)) / np.mean(recent))
        else:
            features.append(0.0)

        # Vol of vol
        if len(log_returns) >= 30:
            rolling_vols = [float(np.std(log_returns[i:i+5])) for i in range(0, len(log_returns)-5, 5)]
            if len(rolling_vols) >= 3:
                features.append(float(np.std(rolling_vols)))
            else:
                features.append(0.0)
        else:
            features.append(0.0)

        return np.array(features)

    def _retrain(self) -> None:
        """Retrain models on accumulated data."""
        X = np.array(list(self._feature_buffer))
        if len(X) < 50:
            return

        # Generate pseudo-labels from statistical rules
        y = self._generate_labels(X)

        # Fit HMM
        try:
            self._hmm.fit(X)
        except Exception as e:
            logger.warning("hmm_fit_error", error=str(e))

        # Fit Random Forest
        try:
            self._rf.fit(X, y)
        except Exception as e:
            logger.warning("rf_fit_error", error=str(e))

        self._last_retrain = self._update_count
        logger.info("regime_models_retrained", samples=len(X))

    def _generate_labels(self, X: np.ndarray) -> np.ndarray:
        """Generate regime labels from features using heuristic rules."""
        labels = np.zeros(len(X), dtype=int)

        for i in range(len(X)):
            mean_return = X[i, 0]  # Short-term return
            vol = X[i, 2]         # Short-term vol
            autocorr = X[i, 4]    # Autocorrelation
            trend_str = X[i, 7]   # Trend strength

            if trend_str > 1.5 and mean_return > 0:
                labels[i] = REGIME_TO_IDX["trending_up"]
            elif trend_str > 1.5 and mean_return < 0:
                labels[i] = REGIME_TO_IDX["trending_down"]
            elif autocorr < -0.2 and vol < np.percentile(X[:, 2], 60):
                labels[i] = REGIME_TO_IDX["mean_reverting"]
            elif vol > np.percentile(X[:, 2], 80):
                labels[i] = REGIME_TO_IDX["high_volatility"]
            elif vol < np.percentile(X[:, 2], 20):
                labels[i] = REGIME_TO_IDX["low_volatility"]
            else:
                labels[i] = REGIME_TO_IDX["transitioning"]

        return labels

    def _predict(self, features: np.ndarray) -> RegimePrediction | None:
        """Predict regime using ensemble of models."""
        # Statistical prediction
        stat_probs = self._statistical_prediction(features)

        # HMM prediction
        if self._hmm._is_fitted:
            hmm_probs = self._hmm.predict(features)
            # Map HMM states to regime probabilities
            if len(hmm_probs) == len(REGIMES):
                hmm_regime_probs = hmm_probs
            else:
                hmm_regime_probs = stat_probs  # Fallback
        else:
            hmm_regime_probs = stat_probs

        # RF prediction
        if self._rf._is_fitted:
            rf_probs = self._rf.predict_proba(features.reshape(1, -1))[0]
            if len(rf_probs) == len(REGIMES):
                rf_regime_probs = rf_probs
            else:
                rf_regime_probs = stat_probs
        else:
            rf_regime_probs = stat_probs

        # Ensemble: weighted average
        weights = {"stat": 0.3, "hmm": 0.35, "rf": 0.35}
        ensemble_probs = np.zeros(len(REGIMES))
        ensemble_probs += weights["stat"] * np.array(stat_probs)
        ensemble_probs += weights["hmm"] * np.array(hmm_regime_probs[:len(REGIMES)])
        ensemble_probs += weights["rf"] * np.array(rf_regime_probs[:len(REGIMES)])

        # Normalize
        total = np.sum(ensemble_probs)
        if total > 0:
            ensemble_probs /= total

        # Best regime
        best_idx = int(np.argmax(ensemble_probs))
        predicted_regime = IDX_TO_REGIME.get(best_idx, "unknown")
        confidence = float(ensemble_probs[best_idx])

        # Model agreement
        stat_best = int(np.argmax(stat_probs))
        hmm_best = int(np.argmax(hmm_regime_probs[:len(REGIMES)]))
        rf_best = int(np.argmax(rf_regime_probs[:len(REGIMES)]))
        agreement = sum(1 for x in [stat_best, hmm_best, rf_best] if x == best_idx) / 3

        # Transition probability
        trans_prob = self._hmm.transition_probability() if self._hmm._is_fitted else 0.2

        # Expected duration
        exp_duration = self._hmm.expected_duration() if self._hmm._is_fitted else 10.0

        return RegimePrediction(
            predicted_regime=predicted_regime,
            regime_probabilities={REGIMES[i]: float(ensemble_probs[i]) for i in range(len(REGIMES))},
            confidence=confidence,
            model_agreement=agreement,
            transition_probability=trans_prob,
            expected_duration_periods=exp_duration,
            features_used=len(features),
        )

    def _statistical_prediction(self, features: np.ndarray) -> list[float]:
        """Simple statistical regime classification."""
        probs = np.ones(len(REGIMES)) / len(REGIMES)  # Uniform prior

        if len(features) < 8:
            return probs.tolist()

        mean_ret = features[0]
        vol = features[2]
        autocorr = features[4]
        trend_str = features[7]

        # Adjust probabilities based on features
        if trend_str > 1.5:
            if mean_ret > 0:
                probs[REGIME_TO_IDX["trending_up"]] *= 3
            else:
                probs[REGIME_TO_IDX["trending_down"]] *= 3

        if autocorr < -0.15:
            probs[REGIME_TO_IDX["mean_reverting"]] *= 2.5

        if vol > 0.03:  # High vol threshold
            probs[REGIME_TO_IDX["high_volatility"]] *= 2
        elif vol < 0.005:  # Low vol threshold
            probs[REGIME_TO_IDX["low_volatility"]] *= 2

        # Normalize
        total = np.sum(probs)
        if total > 0:
            probs /= total

        return probs.tolist()

    # ── Public API ───────────────────────────────────────────────────────

    @property
    def current_regime(self) -> str:
        return self._current_regime

    def regime_distribution(self, window: int = 100) -> dict[str, float]:
        """Distribution of regimes in recent history."""
        recent = self._regime_history[-window:]
        if not recent:
            return {}

        counts: dict[str, int] = {}
        for regime, _ in recent:
            counts[regime] = counts.get(regime, 0) + 1

        total = sum(counts.values())
        return {k: round(v / total, 4) for k, v in counts.items()}

    def regime_transitions(self, window: int = 100) -> dict[str, dict[str, float]]:
        """Observed regime transition probabilities."""
        recent = self._regime_history[-window:]
        if len(recent) < 2:
            return {}

        transitions: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for i in range(1, len(recent)):
            from_regime = recent[i - 1][0]
            to_regime = recent[i][0]
            transitions[from_regime][to_regime] += 1

        result = {}
        for from_r, to_counts in transitions.items():
            total = sum(to_counts.values())
            result[from_r] = {to_r: round(c / total, 4) for to_r, c in to_counts.items()}

        return result

    def stats(self) -> dict[str, Any]:
        return {
            "current_regime": self._current_regime,
            "total_updates": self._update_count,
            "hmm_fitted": self._hmm._is_fitted,
            "rf_fitted": self._rf._is_fitted,
            "regime_distribution": self.regime_distribution(),
            "predictions_made": len(self._predictions),
        }
